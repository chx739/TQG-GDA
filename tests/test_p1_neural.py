from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv

from cela import pipeline
from cela.artifacts import digest
from cela.data import load_task
from cela.warmup import SourceClassifier, graph_data
from scripts.run_task import config_from


neural = import_module('experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts.neural')
fixture = import_module('experiments.s1_流程验收_20261126.scripts.synthetic')


class P1NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.cfg = config_from(fixture.make_fixture(cls.root / 'toy'))
        cls.cfg['settings'].update(backbone='pyg_gin_layernorm', hidden=5, epochs=2, inference_orders=2, batch_size=4)
        cls.cfg['gin_ce_epochs'] = 2
        cls.task = load_task(cls.cfg['data'], roles=('train', 'val'))

    def test_backbone_four_independent_node_norms_and_exact_pooling(self):
        pre = self.task.preprocessing
        graph = self.task.graphs['train'][0]
        opts = pipeline.Settings(backbone='pyg_gin_layernorm')
        cela = pipeline.make_model(pre, opts)
        encoders = [cela.encoder]
        degree = torch.bincount(graph.edges.flatten(), minlength=len(graph.x))
        for name, size in [('sum', 128), ('mean_max_concat', 256)]:
            model = SourceClassifier(pre, opts.hidden, opts.backbone, name).eval()
            encoders.append(model.encoder)
            self.assertEqual(model.head.in_features, size)
            layers = model.encoder.layer_nodes(graph.x, degree, graph.edges, graph.edge_type)
            pooled = ([h.sum(0) for h in layers] if name == 'sum' else
                      [v for h in layers for v in (h.mean(0), h.amax(0))])
            with patch.object(model.head, 'forward', wraps=model.head.forward) as head:
                model([graph_data(graph)])
            torch.testing.assert_close(head.call_args.args[0], torch.cat(pooled)[None, :])
            with patch.object(model.encoder.convs[0], 'forward', wraps=model.encoder.convs[0].forward) as conv:
                model([graph_data(graph)])
            x, edges, marks = conv.call_args.args
            torch.testing.assert_close(x[:, -1], degree.float().log1p())
            self.assertEqual(edges.shape[1], 2 * len(graph.edges))
            torch.testing.assert_close(marks[:len(graph.edges)], F.one_hot(graph.edge_type, pre['num_edge_types']).float())

        for encoder in encoders:
            norms = []
            for conv, norm in zip(encoder.convs, encoder.norms, strict=True):
                self.assertIsInstance(conv, GINEConv)
                self.assertEqual(tuple(map(type, conv.nn)), (nn.Linear, nn.LayerNorm, nn.ReLU, nn.Linear))
                self.assertIsInstance(norm, nn.LayerNorm)
                norms.extend([conv.nn[1], norm])
            self.assertEqual(len(set(norms)), 4)
            for norm in norms:
                self.assertEqual(norm.normalized_shape, (64,))
                features = torch.randn(5, 64)
                torch.testing.assert_close(norm(features), torch.cat([norm(row[None]) for row in features]))

        n, m = len(graph.x), len(graph.edges)
        budget = torch.tensor([torch.tensor(n).log1p(), torch.tensor(m).log1p(), m / (n * (n - 1) / 2)])
        with (patch.object(cela, '_scores', wraps=cela._scores) as scores,
              patch.object(cela.prior_head[0], 'forward', wraps=cela.prior_head[0].forward) as prior,
              patch.object(cela.encoder.convs[0], 'forward', wraps=cela.encoder.convs[0].forward) as conv):
            cela.trace(graph, torch.arange(m))
        torch.testing.assert_close(prior.call_args.args[0][-3:], budget)
        self.assertEqual(len(scores.call_args_list), len(conv.call_args_list))
        for step, (scores_args, conv_args) in enumerate(zip(scores.call_args_list, conv.call_args_list)):
            context = scores_args.args[2]
            torch.testing.assert_close(context[-4:-1], budget)
            features, edges, _ = conv_args.args
            prefix = round(float(context[-1]) * m)
            self.assertLess(prefix, m)
            self.assertEqual(step == 0, prefix == 0)
            torch.testing.assert_close(edges[:, :prefix].T, graph.edges[:prefix])
            torch.testing.assert_close(features[:, -1], torch.bincount(edges[0], minlength=n).float().log1p())

    def test_restarts_match_uninterrupted_across_worker_counts_and_source_only_loading(self):
        cfg, identity = self.cfg, dict(split='toy', seed=3405)
        reference, restored = self.root / 'reference', self.root / 'restored'
        neural.train_neural(cfg, reference, identity, 1)
        save = neural.trainer.save
        for method in ('gine_sum', 'gine_meanmax', 'cela'):
            def interrupt(path, payload, **kwargs):
                save(path, payload, **kwargs)
                if path.parent.name == method and path.name == 'latest.pt' and payload['epoch'] == 1:
                    raise InterruptedError('simulated interruption')
            with patch.object(neural.trainer, 'save', side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    neural.train_neural(cfg, restored, identity, 2)
        neural.train_neural(cfg, restored, identity, 2)
        ref_cela, _, ref_sum, ref_mm = neural.load_neural(cfg, reference, identity)
        with patch('cela.data._raw_graphs', side_effect=AssertionError('unexpected source graph access')):
            cela, model, gine_sum, gine_meanmax = neural.load_neural(cfg, restored, identity)
            checksums = [digest(restored / name / 'source.pt') for name in ('gine_sum', 'gine_meanmax', 'cela')]
            neural.train_neural(cfg, restored, identity, 1)
            self.assertEqual(checksums, [digest(restored / name / 'source.pt') for name in ('gine_sum', 'gine_meanmax', 'cela')])
        graphs, labels = self.task.graphs['val'], self.task.labels['val']
        for cp, expected in ((cela, ref_cela), (gine_sum, ref_sum), (gine_meanmax, ref_mm)):
            for name, t in cp['model'].items():
                torch.testing.assert_close(t, expected['model'][name], rtol=0, atol=0)
            self.assertEqual(cp['validation_ce'], expected['validation_ce'])
            self.assertEqual(cp['best_epoch'], 1 + cp['validation_ce'].index(min(cp['validation_ce'])))
            self.assertEqual(cp['source_ids'], [g.id for r in ('train', 'val') for g in self.task.graphs[r]])
            if cp['method'] == 'cela':
                logp = neural.predict_cela_validation(model, graphs, cfg['settings'], 2)
            else:
                logp = neural.predict_gine(cp, graphs)
                torch.testing.assert_close(neural.predict_gine(cp, graphs[::-1]), logp.flip(0), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(logp.logsumexp(1), torch.zeros(len(graphs), dtype=torch.float64))
            self.assertAlmostEqual(float(F.nll_loss(logp, labels)), min(cp['validation_ce']), places=10)
        with self.assertRaisesRegex(ValueError, 'identity'):
            neural.load_neural(cfg, restored, dict(identity, seed=0))
        with self.assertRaisesRegex(ValueError, 'backbone'):
            neural.train_neural(dict(cfg, settings=dict(cfg['settings'], backbone='pyg_gin')), restored, identity, 2)

    def test_earliest_tie_and_recover_final_files(self):
        root = self.root / 'ties'
        with patch.object(torch.optim.Adam, 'step', return_value=None):
            neural.train_neural(self.cfg, root, {}, 1)
        for name in ('gine_sum', 'gine_meanmax', 'cela'):
            (root / name / 'history.json').unlink()
        neural.train_neural(self.cfg, root, {}, 1)
        cela, _, sum_cp, mm_cp = neural.load_neural(self.cfg, root, {})
        for cp in (cela, sum_cp, mm_cp):
            self.assertEqual(cp['validation_ce'][0], cp['validation_ce'][1])
            self.assertEqual(cp['best_epoch'], 1)
