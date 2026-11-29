from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cela import adaptation, data, pipeline, warmup
from cela.artifacts import digest, read_json
from legacy.s2_20261126.scripts import fixed_inputs, fixed_protocol, fixed_run, fixed_smoke


class FixedRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = TemporaryDirectory()
        cls.addClassCleanup(fixture.cleanup)
        root = Path(fixture.name)
        cls.template = root/'prepared'
        cls.config = fixed_smoke.make_fixture(root/'fixture')
        fixed_protocol.register(cls.template, cls.config)
        fixed_inputs.prepare(cls.template, cls.config)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)/'run'
        copytree(self.template, self.run)
        self.setting, self.source, self.target, self.seed = 'mutagenicity_node', 0, 1, 3405
        self.args = self.run, self.config, self.setting, self.source
        self.base = fixed_run.source_dir(self.run, self.setting, self.source, self.seed)
        self.out = fixed_run.direction_dir(self.run, self.setting, self.source, self.target, self.seed)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def test_random_source_initialization_and_epoch_restart(self):
        cfg = fixed_inputs.source_config(*self.args, self.seed)
        manifest = Path(cfg['data']['manifest'])
        open_file = Path.open

        def source_only(path, *args, **kwargs):
            if path.name.endswith('_graph_labels.txt'):
                self.fail('training read raw graph labels')
            if path.name.endswith('-labels.json') and path.parent != manifest.parent:
                self.fail('training opened another source role')
            return open_file(path, *args, **kwargs)

        save = fixed_run.trainer.save
        def interrupt_after_epoch(path, state, **kwargs):
            save(path, state, **kwargs)
            if path.name == 'latest.pt' and state['epoch'] == 1:
                raise InterruptedError

        with patch.object(Path, 'open', source_only), patch.object(warmup, 'load_warmup_encoder',
                side_effect=AssertionError('source encoder was transferred')):
            with patch.object(fixed_run.trainer, 'save', side_effect=interrupt_after_epoch):
                with self.assertRaises(InterruptedError):
                    fixed_run.train_source(*self.args, self.seed, 1)
            stage = self.base.with_name(f'.{self.base.name}.training')
            self.assertFalse(self.base.exists())
            latest = torch.load(stage/'cela/latest.pt', weights_only=True)
            self.assertEqual(latest['epoch'], 1)
            self.assertEqual(latest['identity']['protocol_sha256'], digest(self.run/'protocol.json'))
            self.assertEqual(latest['identity']['initialization'], 'random')
            first_history = latest['history']
            with patch.object(warmup, 'train_warmup', side_effect=AssertionError('GIN was trained twice')):
                evidence = fixed_run.train_source(*self.args, self.seed, 2)
        self.assertFalse(stage.exists())
        self.assertEqual(read_json(self.base/'lineage.json')['origin'], 'trained')
        self.assertEqual(read_json(self.base/'cela/history.json')['history'][:1], first_history)
        self.assertEqual(read_json(self.base/'gin_ce/history.json')['epoch_count'], 2)
        cp = torch.load(self.base/'cela/source.pt', weights_only=True)
        self.assertNotIn('warmup_sha256', cp)
        self.assertEqual(cp['source_ids'], evidence['train_ids'] + evidence['val_ids'])
        self.assertEqual(cp['preprocessing']['fit_ids'], read_json(manifest)['roles']['train'])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            initial = pipeline.make_model(cp['preprocessing'], pipeline.Settings(**cfg['settings']))
        self.assertEqual(cp['initial_encoder_sha256'], warmup.encoder_digest(initial.encoder.state_dict()))
        # A completed source can be verified with the source-label capabilities removed.
        for name in read_json(manifest)['source_labels'].values():
            (manifest.parent/name).unlink()
        with patch.object(fixed_run.trainer, 'train', side_effect=AssertionError('trained again')):
            self.assertEqual(evidence, fixed_run.train_source(*self.args, self.seed, 1))
            self.assertEqual(evidence, fixed_run.verify_source(*self.args, self.seed))
        other = fixed_run.source_dir(self.run, self.setting, self.target, self.seed)
        copytree(self.base, other)
        with self.assertRaisesRegex(ValueError, 'registered inputs'):
            fixed_run.verify_source(self.run, self.config, self.setting, self.target, self.seed)

    def test_holdout_opens_after_fit_freeze_and_resume_uses_same_fit(self):
        fixed_run.train_source(*self.args, self.seed, 1)
        hashes = {name: digest(self.base/name) for name in fixed_run.SOURCE_FILES}
        tcfg = fixed_inputs.target_config(self.run, self.config, self.setting, self.target)
        roles = read_json(tcfg['data']['manifest'])['roles']
        self.assertFalse(set(roles['A']) & set(roles['H']))
        original = data._raw_graphs
        seal = self.out/'adaptation-freeze.json'
        weights = self.out/'adaptation.json'
        stages = []
        interrupt = True

        def gated_graphs(raw, name, schema, ids, index):
            if ids == roles['A']:
                self.assertFalse(seal.exists())
                stages.append('A')
            else:
                self.assertEqual(ids, roles['H'])
                self.assertEqual(read_json(seal)['adaptation_sha256'], digest(weights))
                stages.append('H')
                if interrupt:
                    raise InterruptedError
            return original(raw, name, schema, ids, index)

        open_file = Path.open
        def unlabeled(path, *args, **kwargs):
            if path.name.endswith(('_graph_labels.txt', '-labels.json')) or path.name == 'evaluation-offsets.json':
                self.fail('deployment opened a label capability')
            return open_file(path, *args, **kwargs)

        args = *self.args, self.target, self.seed
        with patch.object(Path, 'open', unlabeled), patch.object(data, '_raw_graphs', side_effect=gated_graphs):
            with self.assertRaises(InterruptedError):
                fixed_run.run_direction(*args, 1)
            self.assertEqual(stages, ['A', 'H'])
            frozen_bytes = weights.read_bytes()
            weights.write_bytes(frozen_bytes+b' ')
            with self.assertRaisesRegex(ValueError, 'differs from the replay'):
                fixed_run.run_direction(*args, 1)
            self.assertEqual(stages, ['A', 'H'])
            weights.write_bytes(frozen_bytes)
            interrupt = False
            with patch.object(adaptation, 'fit_modes', side_effect=AssertionError('held-out resume refitted A')):
                receipt = fixed_run.run_direction(*args, 2)
                self.assertEqual(receipt, fixed_run.run_direction(*args, 1))
            self.assertEqual(stages, ['A', 'H', 'H'])
        self.assertEqual(hashes, {name: digest(self.base/name) for name in fixed_run.SOURCE_FILES})
        fit, pred = read_json(weights), read_json(self.out/'predictions.json')
        self.assertEqual(receipt['ids'], list(map(str, roles['A'])))
        self.assertEqual(receipt['prediction_ids'], list(map(str, roles['H'])))
        self.assertEqual(fit['fit_id'], pred['fit_id'])
        self.assertEqual(receipt['adaptation_sha256'], pred['adaptation_sha256'])
        self.assertEqual(len({r['fit_id'] for r in pred['records']}), 1)
        self.assertEqual([r['id'] for r in pred['records']], pred['prediction_ids'])
        opts = pipeline.Settings(**(read_json(self.config)['cela'] | {'seed': self.seed}))
        structural = fit['diagnostics']['structure']
        self.assertEqual((structural['graphs'], structural['orders'], structural['graph_bootstrap']['samples']),
                         (len(roles['A']), len(roles['A'])*opts.adapt_orders, opts.bootstrap_samples))
        modes = fixed_run.available_modes(fit, opts)
        self.assertEqual(set(modes), {'zero','structural_only','prior_only','prior_calibrated','v2_global'})
        for mode in ('prior_calibrated', 'v2_global'):
            self.assertEqual(fit['modes'][mode]['eta'], fit['modes']['structural_only']['eta'])
        cp = torch.load(self.base/'cela/source.pt', weights_only=True)
        gin = torch.load(self.base/'gin_ce/source.pt', weights_only=True)
        h = data.load_task(tcfg, roles=('H',), preprocessing=cp['preprocessing'],
                           checkpoint_source_ids=cp['source_ids']).graphs['H']
        model = pipeline.make_model(cp['preprocessing'], opts)
        model.load_state_dict(cp['model'])
        model.eval()
        with torch.no_grad():
            baseline = warmup.warmup_predict(gin, h)
            for g, row, gin_logp in zip(h, pred['records'], baseline, strict=True):
                self.assertEqual(set(row['log_probability']), set(modes) | {'gin_ce'})
                torch.testing.assert_close(torch.tensor(row['log_probability']['gin_ce'], dtype=torch.float64), gin_logp)
                orders = list(pipeline.orders(g, opts.seed, 'predict', opts.inference_orders))
                traces = [model.trace(g, order) for order in orders]
                for name, params in fixed_run.full_workers.parameters(fit).items():
                    expected = pipeline.ensemble(traces, *params)[0]
                    torch.testing.assert_close(torch.tensor(row['log_probability'][name], dtype=torch.float64),
                                               expected, atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
