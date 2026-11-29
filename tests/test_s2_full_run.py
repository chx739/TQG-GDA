import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cela import adaptation, pipeline, warmup
from cela.artifacts import digest, read_json
from cela.data import load_task
from legacy.s2_20261126.scripts import full_inputs, full_protocol, full_run, full_smoke


class FullRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root/'run'
        self.config = full_smoke.make_fixture(self.root/'fixture')
        full_protocol.register(self.run, self.config)
        full_inputs.prepare(self.run, self.config)
        self.setting = 'proteins_node'
        self.seed = 3405
        self.args = self.run, self.config, self.setting, 0
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)

    def test_shared_sources_scoped_four_fits_and_resume(self):
        seed, args = self.seed, self.args
        cfg = full_inputs.source_config(*args, seed)
        source_path = Path(cfg['data']['manifest'])
        original_open = Path.open

        def guard(path, *a, **kw):
            if path.name.endswith('_graph_labels.txt'):
                raise AssertionError('stage opened raw truth')
            if path.name in ('train-labels.json','val-labels.json') and path.parent != source_path.parent:
                raise AssertionError('stage opened another source label capability')
            return original_open(path,*a,**kw)

        with patch.object(Path,'open',guard):
            with patch.object(warmup, 'load_warmup_encoder', side_effect=AssertionError('encoder transferred')):
                src = full_run.train_source(*args, seed, 1)
            with patch.object(full_run.trainer, 'train', side_effect=AssertionError('source retrained')):
                self.assertEqual(src, full_run.train_source(*args, seed, 1))
        for name in ('train-labels.json','val-labels.json'):
            (source_path.parent/name).unlink()

        out = full_run.direction_dir(self.run, self.setting, 0, 1, seed)
        real_write = full_run.write_json
        def interrupt(path, record):
            if path == out/'fold-1/adaptation.json':
                raise InterruptedError
            real_write(path, record)
        with patch.object(Path, 'open', guard), patch.object(full_run, 'write_json', side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                full_run.run_direction(*args, 1, seed, 1)
        selected = out/'fold-0/adaptation.json'
        original = selected.read_bytes()
        corrupted = read_json(selected)
        corrupted['modes']['structural_only']['nu'] = [0.25, -0.25]
        selected.write_text(json.dumps(corrupted))
        with self.assertRaisesRegex(ValueError, 'invalid class bias nu for structural_only'):
            full_run.run_direction(*args, 1, seed, 1)
        selected.write_bytes(original)
        first_sha = digest(selected)
        with patch.object(Path, 'open', guard):
            result = full_run.run_direction(*args, 1, seed, 2)
            with patch.object(adaptation, 'fit_modes', side_effect=AssertionError('completed direction refitted')):
                self.assertEqual(result, full_run.run_direction(*args, 1, seed, 1))
                self.assertEqual(first_sha, digest(out/'fold-0/adaptation.json'))
        self.assertFalse((out/'.adapt').exists())
        self.assertFalse((out/'.predict').exists())
        target = full_inputs.target_ids(self.run, self.setting, 1)
        all_ids = set(map(str,target))
        seen = set()
        full = read_json(out/'full/predictions.json')
        full_rows = {row['id']:row for row in full['records']}
        self.assertEqual(full['ids'], list(map(str,target)))
        source_dir = full_run.source_dir(self.run, self.setting, 0, seed)
        ck, model, opts = pipeline.source_model(source_dir/'cela/source.pt', cfg)
        gin = torch.load(source_dir/'gin_ce/source.pt',weights_only=True)
        self.assertEqual(ck['initialization'], 'random')
        self.assertNotIn('warmup_sha256', ck)
        self.assertEqual(src['sources'], {k:digest(source_dir/k/'source.pt') for k in ('gin_ce','cela')})
        with torch.no_grad():
            for fold in range(3):
                tag = f'fold-{fold}'
                fit = read_json(out/tag/'adaptation.json')
                pred = read_json(out/tag/'predictions.json')
                held = set(pred['prediction_ids'])
                self.assertTrue(held.isdisjoint(seen))
                seen |= held
                self.assertEqual(set(fit['ids']), all_ids-held)
                self.assertEqual(fit['sources'], full['sources'])
                self.assertEqual(fit['diagnostics']['structure']['graphs'], len(all_ids-held))
                self.assertEqual(fit['diagnostics']['structure']['graph_bootstrap']['samples'], opts.bootstrap_samples)
                self.assertEqual(pred['adaptation_sha256'], digest(out/tag/'adaptation.json'))
                self.assertNotEqual(pred['fit_id'], full['fit_id'])
                tcfg = full_inputs.target_config(self.run,self.config,self.setting,1,fold)
                gs = load_task(tcfg['data'],roles=('H',),preprocessing=ck['preprocessing'],
                               checkpoint_source_ids=ck['source_ids']).graphs['H']
                for g,row in zip(gs, pred['records'], strict=True):
                    self.assertEqual((row['id'],row['heldout_fold'],row['fit_id']), (g.id,fold,fit['fit_id']))
                    twin = full_rows[g.id]
                    self.assertEqual(row['order_sha256'], twin['order_sha256'])
                    for name in ('zero','gin_ce'):
                        self.assertEqual(row['log_probability'][name], twin['log_probability'][name])
                    for observed, baseline in [(row['log_probability']['gin_ce'], warmup.warmup_predict(gin,[g])[0])]:
                        torch.testing.assert_close(torch.tensor(observed,dtype=torch.float64), baseline,
                                                   atol=1e-5,rtol=1e-5)
                    orders = list(pipeline.orders(g, seed, 'predict', opts.inference_orders))
                    traces = [model.trace(g, order) for order in orders]
                    for name, params in full_run.full_workers.parameters(fit).items():
                        expected = pipeline.ensemble(traces,*params)[0]
                        torch.testing.assert_close(torch.tensor(row['log_probability'][name],dtype=torch.float64),
                                                   expected, atol=1e-12,rtol=0)
        self.assertEqual(seen, all_ids)
        # Complete receipts reject replacement of even an otherwise well-formed file.
        with (out/'fold-1/predictions.json').open('a') as stream:
            stream.write(' ')
        with self.assertRaisesRegex(ValueError, 'completed direction differs'):
            full_run.run_direction(*args, 1, seed, 1)

    def test_mode_semantics_for_resume_and_freeze(self):
        seed, args = self.seed, self.args
        full_run.train_source(*args, seed, 1)
        full_run.run_direction(*args, 1, seed, 1)
        folder = full_run.direction_dir(self.run, self.setting, 0, 1, seed)
        fit = read_json(folder/'full/adaptation.json')
        opts = pipeline.Settings(**full_inputs.source_config(*args, seed)['settings'])
        zeros = [0.] * adaptation.N_TOKENS
        zero_groups = fit['modes']['zero']['components']
        group = next(g for g in fit['diagnostics']['structure']['components'] if len(g) > 1)
        shared = fit['modes']['structural_only']['eta']
        updated = shared.copy()
        updated[group[0]] += 0.1
        updated[group[1]] -= 0.1
        checks = [('structural_only','nu',[0.25, -0.25]),
                  ('zero','nu',[0.25, -0.25]),
                  ('v2_global','components',[1] * len(zero_groups)),
                  ('prior_only','components',[-1] * len(zero_groups)),
                  ('zero','eta',[0.1] + zeros[1:]),
                  ('prior_only','eta',[0.1] + zeros[1:]),
                  ('v2_global','eta',updated),
                  ('prior_calibrated','eta',updated),
                  ('prior_calibrated','nu',[.25, .25]),
                  ('prior_only','eta',[float('nan')] + zeros[1:]),
                  ('prior_only','nu',[0.]),
                  ('prior_only','class_prior',[1., 1.])]
        for mode, field, value in checks:
            with self.subTest(mode=mode, field=field, value=value):
                candidate = copy.deepcopy(fit)
                candidate['modes'][mode][field] = value
                with self.assertRaises(ValueError):
                    full_run.available_modes(candidate, opts)
        uncentered = copy.deepcopy(fit)
        for mode in ('structural_only', 'v2_global', 'prior_calibrated'):
            uncentered['modes'][mode]['eta'][group[0]] += 0.2
        with self.assertRaisesRegex(ValueError, 'uncentered structural eta'):
            full_run.available_modes(uncentered, opts)
        inconsistent = copy.deepcopy(fit)
        inconsistent['diagnostics']['structure']['pair_graph_support'] = [
            [0] * adaptation.N_TOKENS for _ in range(adaptation.N_TOKENS)]
        with self.assertRaisesRegex(ValueError, 'reported components differ'):
            full_run.available_modes(inconsistent, opts)

    def test_source_target_overlap_guard_and_solver_failure(self):
        args, seed = self.args, self.seed
        cfg = full_inputs.source_config(*args, seed)
        task = load_task(cfg, roles=('train','val'))
        target = full_inputs.target_config(self.run,self.config,self.setting,0,0)
        source_ids = [g.id for r in ('train','val') for g in task.graphs[r]]
        with self.assertRaisesRegex(ValueError,'overlaps source'):
            load_task(target, roles=('H',), preprocessing=task.preprocessing,checkpoint_source_ids=source_ids)
        with self.assertRaisesRegex(ValueError,'outside this manifest'):
            load_task(cfg, roles=('A',), preprocessing=task.preprocessing)
        full_run.train_source(*args, seed, 1)
        # A reproducible original-sample structural solver failure still saves each
        # bootstrap result and scores the standalone zero-tilt prior if available.
        original = adaptation._fit_structure
        def stopped(*a, **kw):
            eta, components, diag = original(*a,**kw)
            return eta, components, dict(diag, status='solver_stopped', converged=False)
        with patch.object(adaptation,'_fit_structure', side_effect=stopped):
            full_run.run_direction(*args, 1, seed, 1)
        out = full_run.direction_dir(self.run,self.setting,0,1,seed)
        fit = read_json(out/'full/adaptation.json')
        self.assertEqual(fit['mode_status']['structural_only'], 'fit_failed')
        self.assertEqual(fit['mode_status']['prior_calibrated'], 'fit_failed')
        self.assertIn('prior_only', fit['modes'])
        self.assertGreater(fit['diagnostics']['structure']['graph_bootstrap']['failed_samples'], 0)
        row = read_json(out/'full/predictions.json')['records'][0]
        self.assertEqual(set(row['log_probability']), {'gin_ce','zero','prior_only'})


if __name__ == '__main__':
    unittest.main()
