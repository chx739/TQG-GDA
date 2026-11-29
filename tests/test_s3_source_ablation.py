from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cela import pipeline
from cela.artifacts import digest, read_json
from cela.data import load_task
from cela.model import order_logits, source_loss
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import inputs, protocol, smoke_fixture, units
from experiments.s3_共享结构偏移与源损失诊断_20261129.scripts import source_ablation as d2


class SourceAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.s2 = cls.root / 's2'
        cls.setting = 'mutagenicity_node'
        cls.s2.mkdir()
        data = smoke_fixture.make_fixture(cls.root / 'synthetic')
        cls.plan = protocol.registration(cls.s2, data_file=data, smoke=True, create=True)
        inputs.prepare(cls.s2, cls.plan)
        with redirect_stdout(StringIO()):
            units.train(cls.s2, cls.plan, cls.setting, d2.SEED, workers=1)
        cls.frozen = units.source_dir(cls.s2, cls.setting, d2.SEED)
        cls.source_sha = digest(cls.frozen / 'SOURCE.json')
        cls.cfg = inputs.source(cls.s2, cls.plan, cls.setting, d2.SEED, labels=True)

    def test_zero_weight_is_conditional_ce_with_the_same_gradient(self):
        task = load_task(self.cfg['data'], roles=('train', 'val'))
        opts = pipeline.Settings(**dict(self.cfg['settings'], joint_weight=0.))
        model = pipeline.make_model(task.preprocessing, opts)
        graph = task.graphs['train'][0]
        y = int(task.labels['train'][0])
        order = next(pipeline.orders(graph, opts.seed, 'train/0', opts.source_orders))
        trace = model.trace(graph, order)
        expected = -order_logits(trace).log_softmax(0)[y]
        mean_edges = np.mean([len(g.edges) for g in task.graphs['train']])
        ce = source_loss(trace, y, mean_edges, lambda_g=opts.joint_weight)
        torch.testing.assert_close(ce, expected, rtol=1e-12, atol=1e-12)
        self.assertGreater(float((source_loss(trace, y, mean_edges) - ce).detach()), 0.)
        params = list(model.parameters())
        grad = torch.autograd.grad(ce, params, allow_unused=True, retain_graph=True)
        ref = torch.autograd.grad(expected, params, allow_unused=True)
        for actual, wanted in zip(grad, ref, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=1e-6, atol=1e-7)

    def test_scoped_cli_resume_frozen_controls_and_per_graph_pairing(self):
        out = self.root / 's3' / self.setting
        sidecars = Path(self.cfg['data']['manifest']).parent
        opened_labels = set()
        path_open = Path.open

        def scoped_open(path, *args, **kwargs):
            if ('target' in path.parts or 'score' in path.parts or 'directions' in path.parts
                    or 'mutagenicity_edge' in path.parts or path.name.endswith('_graph_labels.txt')):
                self.fail(f'Access outside the selected source setting: {path}')
            if path.name.endswith('-labels.json'):
                self.assertEqual(path.parent, sidecars)
                opened_labels.add(path.name)
            return path_open(path, *args, **kwargs)

        save = d2.trainer.save

        def stop_after_first_epoch(path, payload, **kwargs):
            save(path, payload, **kwargs)
            if path.name == 'latest.pt' and payload['epoch'] == 1:
                raise InterruptedError('simulate restart')

        argv = ['--setting', self.setting, '--workers', '2']
        with (patch.object(d2, 'OUTPUT', out.parent), patch.object(protocol, 'FORMAL', self.s2),
              patch.object(protocol, 'registration', return_value=self.plan),
              patch.dict(d2.SOURCE_SHA256, {self.setting: self.source_sha}), patch.object(Path, 'open', scoped_open),
              redirect_stdout(StringIO())):
            with patch.object(d2.trainer, 'save', side_effect=stop_after_first_epoch):
                with self.assertRaises(InterruptedError):
                    d2.main(argv)
            self.assertFalse((out / 'validation.json').exists())
            d2.main(argv)
            receipt = read_json(out / 'validation.json')
            with patch.object(d2.trainer, 'train', side_effect=AssertionError('redundant training')):
                d2.main(['--setting', self.setting, '--workers', '1'])
            self.assertEqual(read_json(out / 'validation.json'), receipt)
        self.assertEqual(opened_labels, {'train-labels.json', 'val-labels.json'})
        self.assertEqual(digest(self.frozen / 'SOURCE.json'), self.source_sha)
        identity = read_json(out / 'identity.json')
        original_opts = asdict(pipeline.Settings(**self.cfg['settings']))
        self.assertEqual(identity['settings'], original_opts)
        self.assertEqual(identity['ablated_settings'], dict(original_opts, joint_weight=0.))
        original = read_json(self.frozen / 'validation.json')
        ids = receipt['ids']
        self.assertEqual(ids, original['ids'])
        self.assertEqual(receipt['validation_orders'], {'phase': 'validation', 'count': 8})
        self.assertEqual(len(receipt['order_sha256']), len(ids))
        for method, reference in [('cela_lambda1', 'zero'), ('gine_meanmax', 'gine_meanmax')]:
            self.assertEqual(receipt['methods'][method], original['methods'][reference]['overall'])
        labels = load_task(self.cfg['data'], roles=('train', 'val')).labels['val'].numpy()
        self.assertEqual(len(receipt['paired']), 3)
        for row in receipt['paired']:
            decisions = [np.asarray(receipt['log_probability'][row[key]]).argmax(1)
                         for key in ('candidate', 'reference')]
            good, bad = decisions[0] == labels, decisions[1] != labels
            self.assertEqual(row['corrected_ids'], [gid for gid, ok in zip(ids, good & bad, strict=True) if ok])
            self.assertEqual(row['harmed_ids'], [gid for gid, ok in zip(ids, ~good & ~bad, strict=True) if ok])
            self.assertEqual(row['net'], int(good.sum()) - int((~bad).sum()))
        cp = torch.load(out / 'cela/source.pt', map_location='cpu', weights_only=True)
        self.assertEqual(cp['best_epoch'], 1 + cp['validation_ce'].index(min(cp['validation_ce'])))
        self.assertAlmostEqual(receipt['methods']['cela_lambda0']['nll'], min(cp['validation_ce']), places=10)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            d2._run_unit(self.s2, self.plan, out, self.setting, 1,
                         source_sha='0' * 64, s3_plan_sha=digest(d2.PLAN))
