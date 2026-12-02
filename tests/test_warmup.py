from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from cela import pipeline
from cela.artifacts import digest, read_json, write_json
from cela.data import Graph, TaskData, load_task
from cela.model import PrefixGIN, source_loss
from cela.structure import NUM_TOKENS
from cela.warmup import PrefixConvEncoder, encoder_digest, load_warmup_encoder, train_warmup, warmup_predict
from scripts.run_task import config_from


def toy_task(typed):
    def graph(i, n):
        x = F.one_hot((torch.arange(n) + i) % 2, 2).float()
        edges = torch.tensor([(k, k + 1) for k in range(n - 1)], dtype=torch.long).reshape(-1, 2)
        marks = (torch.arange(len(edges)) + i) % (2 if typed else 1)
        return Graph(str(i), x, x.argmax(1), edges, marks)

    pre = dict(input_dim=2, num_classes=2, common_types=[0, 1],
               num_edge_types=2 if typed else 1, typed_edges=typed)
    graphs = dict(train=[graph(i, n) for i, n in enumerate([1, 3, 4, 5, 2])],
                  val=[graph(5, 2), graph(6, 5)])
    return TaskData(graphs, dict(train=torch.tensor([0, 1, 0, 1, 0]), val=torch.tensor([1, 0])), pre)


class WarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_full_graph_ce_selection_roundtrip_and_source_transfer(self):
        cfg = pipeline.Settings(seed=3, hidden=8, batch_size=2, warmup_epochs=3)
        for typed in (True, False):
            with self.subTest(typed=typed):
                task = toy_task(typed)
                ck = train_warmup(task, cfg)
                buf = BytesIO()
                torch.save(ck, buf)
                buf.seek(0)
                ck = torch.load(buf, weights_only=True)
                self.assertEqual(ck['source_ids'], [str(i) for i in range(7)])
                self.assertEqual(len(ck['validation_ce']), cfg.warmup_epochs)
                self.assertEqual(ck['best_epoch'], 1 + ck['validation_ce'].index(min(ck['validation_ce'])))
                logp = warmup_predict(ck, task.graphs['val'])
                self.assertEqual(logp.dtype, torch.float64)
                torch.testing.assert_close(logp.logsumexp(1), torch.zeros(2, dtype=torch.float64))
                self.assertAlmostEqual(F.nll_loss(logp, task.labels['val']).item(), min(ck['validation_ce']))
                individual = torch.cat([warmup_predict(ck, [g]) for g in task.graphs['val']])
                torch.testing.assert_close(logp, individual, atol=2e-6, rtol=2e-6)
                self.assertEqual(warmup_predict(ck, []).shape, (0, 2))

                model = pipeline.make_model(task.preprocessing, cfg)
                self.assertEqual(load_warmup_encoder(model.encoder, ck), ck['encoder_sha256'])
                model.train()
                self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))
                graph = task.graphs['val'][1]
                inputs = []
                def record_input(module, args):
                    inputs.append((args[0].clone(), args[1].clone()))
                hook = model.encoder.convs[0].register_forward_pre_hook(record_input)
                try:
                    trace = model.trace(graph, torch.arange(len(graph.edges)))
                finally:
                    hook.remove()
                self.assertEqual(inputs[0][1].shape[1], 0)
                self.assertTrue(any(edges.numel() for _, edges in inputs))
                for features, edges in inputs:
                    deg = torch.bincount(edges[0], minlength=len(graph.x))
                    torch.testing.assert_close(features[:, -1], deg.float().log1p())
                    torch.testing.assert_close(features[:, :-1], graph.x)
                source_loss(trace, 0, len(graph.edges)).backward()
                grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
                self.assertTrue(all(g.isfinite().all() for g in grads))
                self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
                for name, p in model.encoder.named_parameters():
                    torch.testing.assert_close(p, ck['encoder'][name], atol=0, rtol=0)
                for name, buf in model.encoder.named_buffers():
                    if name.endswith('num_batches_tracked'):
                        self.assertGreater(buf.item(), ck['encoder'][name].item())
                torch.optim.SGD(model.parameters(), lr=.01).step()
                self.assertNotEqual(encoder_digest(model.encoder.state_dict()), ck['encoder_sha256'])

    def test_checkpoint_readout_replays_meanmax_and_legacy_sum(self):
        task = toy_task(True)
        graphs, labels = task.graphs['val'], task.labels['val']
        cfg = pipeline.Settings(seed=3, hidden=8, batch_size=2, warmup_epochs=2)
        meanmax = train_warmup(task, cfg, readout='mean_max_concat')
        self.assertEqual(meanmax['readout'], 'mean_max_concat')
        self.assertEqual(meanmax['head']['weight'].shape[1], 4 * cfg.hidden)
        self.assertAlmostEqual(F.nll_loss(warmup_predict(meanmax, graphs), labels).item(),
                               min(meanmax['validation_ce']))

        sum_ck = train_warmup(task, cfg)
        self.assertEqual(sum_ck['readout'], 'sum')
        expected = warmup_predict(sum_ck, graphs)
        del sum_ck['readout']
        torch.testing.assert_close(warmup_predict(sum_ck, graphs), expected, atol=0, rtol=0)

    def test_earliest_tie_single_node_training_and_invalid_checkpoints(self):
        task = toy_task(True)
        task.graphs['train'] = [task.graphs['train'][0]]
        task.labels['train'] = torch.tensor([0])
        cfg = pipeline.Settings(seed=5, hidden=6, batch_size=1, warmup_epochs=2)
        with patch.object(torch.optim.Adam, 'step', return_value=None):
            ck = train_warmup(task, cfg)
        self.assertEqual(ck['best_epoch'], 1)
        self.assertEqual(ck['validation_ce'][0], ck['validation_ce'][1])
        encoder = pipeline.make_model(task.preprocessing, cfg).encoder
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load_warmup_encoder(encoder, dict(ck, encoder_sha256='0' * 64))
        bad_state = dict(ck['encoder'], extra=torch.tensor([1.]))
        with self.assertRaisesRegex(RuntimeError, 'Unexpected key'):
            load_warmup_encoder(encoder, dict(ck, encoder=bad_state, encoder_sha256=encoder_digest(bad_state)))
        with self.assertRaisesRegex(FloatingPointError, 'head'):
            warmup_predict(dict(ck, head=dict(ck['head'], bias=torch.tensor([0., torch.nan]))), [])
        for wrong in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, 'warmup_epochs'):
                pipeline.Settings(warmup_epochs=wrong)
        self.assertIsInstance(pipeline.make_model(task.preprocessing, pipeline.Settings()).encoder, PrefixConvEncoder)

    def test_backbones_independent_of_pretraining_and_old_checkpoint_loading(self):
        from dataclasses import asdict, replace
        task = toy_task(True)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'legacy.pt'
            for name, cls in [('pyg_gin', PrefixConvEncoder), ('prefix_gin', PrefixGIN)]:
                cfg = pipeline.Settings(hidden=6, backbone=name)
                warm = replace(cfg, warmup_epochs=1)
                cold_model = pipeline.make_model(task.preprocessing, cfg)
                warm_model = pipeline.make_model(task.preprocessing, warm)
                self.assertIsInstance(cold_model.encoder, cls)
                self.assertEqual(type(warm_model.encoder), type(cold_model.encoder))
                warm_ck = train_warmup(task, warm)
                load_warmup_encoder(cold_model.encoder, warm_ck)
                self.assertTrue(torch.isfinite(warmup_predict(warm_ck, task.graphs['val'])).all())
                # Pre-split checkpoints used PyG for positive warmup, PrefixGIN otherwise.
                settings = asdict(warm if name == 'pyg_gin' else cfg)
                settings.pop('backbone')
                torch.save(dict(version=1, kind='cela-source', dataset='toy', settings=settings,
                                preprocessing=task.preprocessing, model=cold_model.state_dict()), path)
                config = dict(data=dict(dataset='toy'), settings=settings)
                _, restored, resolved = pipeline.source_model(path, config)
                self.assertIsInstance(restored.encoder, cls)
                self.assertEqual(resolved.backbone, name)
                other = 'pyg_gin' if name == 'prefix_gin' else 'prefix_gin'
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    pipeline.source_model(path, dict(config, settings=dict(settings, backbone=other)))

    def test_standard_pipeline_native_posterior_and_strict_role_loading(self):
        fixture = import_module('experiments.s1_流程验收_20261126.scripts.synthetic')
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = config_from(fixture.make_fixture(root / 'toy'))
            config['settings'].update(seed=3, hidden=6, epochs=1, warmup_epochs=2, batch_size=4,
                                      inference_orders=1, bootstrap_samples=0)
            (root / 'toy' / 'H-labels.json').unlink()
            cfg = pipeline.Settings(**config['settings'])
            task = load_task(config['data'], roles=('train', 'val'))
            warmup = train_warmup(task, cfg)
            source = root / 'source.pt'
            pipeline.train(config, source)
            cp, model, _ = pipeline.source_model(source, config)
            self.assertEqual(cp['warmup']['encoder_sha256'], warmup['encoder_sha256'])
            self.assertEqual(cp['warmup']['validation_ce'], warmup['validation_ce'])
            self.assertNotIn('head', cp['warmup'])
            for name, value in model.encoder.named_buffers():
                if name.endswith('num_batches_tracked'):
                    self.assertGreater(value.item(), warmup['encoder'][name].item())
            self.assertNotEqual(encoder_digest(model.encoder.state_dict()), warmup['encoder_sha256'])
            self.assertEqual(set(cp['model']), set(model.state_dict()))
            for role in ('train', 'val'):
                (root / 'toy' / f'{role}-labels.json').unlink()
            holdout = load_task(config['data'], roles=('H',), preprocessing=cp['preprocessing']).graphs['H']
            ids = read_json(config['data']['manifest'])['roles']['A']
            mode = dict(eta=[0] * NUM_TOKENS, components=[0] * NUM_TOKENS, nu=[0, 0], class_prior=[.5, .5])
            adaptation = root / 'adaptation.json'
            write_json(adaptation, dict(version=1, kind='cela-adaptation', source_sha256=digest(source),
                                         ids=list(map(str, ids)), modes=dict(zero=mode)))
            pred = root / 'pred.json'
            pipeline.predict(config, source, adaptation, pred)
            records = read_json(pred)['records']
            for graph, record in zip(holdout, records, strict=True):
                order = next(pipeline.orders(graph, cfg.seed, 'predict', 1))
                expected = model(graph, order).log_softmax(0)
                actual = torch.tensor(record['modes']['zero']['log_probability'], dtype=torch.float64)
                torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
