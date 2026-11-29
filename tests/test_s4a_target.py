from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cela import adaptation, pipeline
from cela.artifacts import digest, read_json, write_json
from cela.model import Trace
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import target


class TestModel(torch.nn.Module):
    def trace(self, graph, order):
        n = len(order)
        steps = torch.arange(n)
        groups = order % 2
        tokens = order % 3
        mass = torch.full((n, 2, 10), -torch.inf, dtype=torch.float64)
        mass[:, 0, 0:3] = torch.stack((order.double() + .3, steps.double(), -.7 * steps), dim=1)
        mass[:, 1, 0:3] = torch.tensor([1., -.3, 0.], dtype=torch.float64)
        scores = torch.tensor([[2., .5], [-1., 1.]], dtype=torch.float64).expand(n, 2, 2)
        prior = torch.tensor([.7, -.2], dtype=torch.float64)
        return Trace(prior, mass, scores, groups, tokens, mass[steps, groups, tokens])


class S4aTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        torch.set_num_threads(1)
        cls.model = TestModel()
        cls.graphs = [SimpleNamespace(id=str(i+8), edges=torch.arange(n)) for i, n in enumerate([3, 2, 0])]
        cls.ids = [g.id for g in cls.graphs]
        cls.opts = pipeline.Settings(seed=3405, joint_weight=.1, bootstrap_samples=3,
                                     adapt_orders=4, inference_orders=8)

    def test_structural_extraction_and_posterior_gradient(self):
        opts = self.opts
        fit = target._new_fit(self.model, self.graphs, opts, 2)
        reference = [[self.model.trace(graph, order) for order in pipeline.orders(graph, opts.seed, 'adapt', 4)]
                     for graph in self.graphs]
        eta, ids, diag = adaptation.fit_structure(reference, opts.ridge, opts.max_iter, opts.tolerance,
                                                  bootstrap_samples=3, seed=opts.seed)
        self.assertEqual(fit['diagnostics'], diag)
        np.testing.assert_array_equal(fit['eta'], eta)
        rows, summary = target._gradients(self.model, self.graphs, opts, fit, 2)
        self.assertEqual([r['graph_id'] for r in rows], self.ids)
        for row, graph in zip(rows[:-1], self.graphs[:-1], strict=True):
            orders = list(pipeline.orders(graph, opts.seed, 'predict', 8))
            traces = [self.model.trace(graph, order) for order in orders]
            point = torch.zeros_like(eta, requires_grad=True)
            logp = pipeline.ensemble(traces, point, ids, None)[0]
            b, = torch.autograd.grad(logp[1] - logp[0], point)
            self.assertAlmostEqual(row['b_l2'], b.norm().item(), places=12)
            cosine = abs((eta @ b) / (eta.norm() * b.norm())).item()
            self.assertAlmostEqual(row['abs_cos_b_eta'], cosine, places=12)
            self.assertEqual(row['order_digest'], target.sha256(torch.stack(orders).numpy().astype('<i8').tobytes()).hexdigest())
        self.assertEqual(rows[2]['b_l2'], 0.)
        self.assertIsNone(rows[2]['abs_cos_b_eta'])
        self.assertEqual(summary['abs_cos_b_eta']['valid_count'], 2)
        self.assertEqual(summary['b_l2']['total_count'], 3)
        bad = target._fit_record(None, ids.numpy(), dict(diag, converged=False, status='solver_stopped'),
                                 opts.seed, 3, 4, 3)
        failed_rows, failed = target._gradients(self.model, self.graphs, opts, bad, 1)
        self.assertIsNone(bad['eta'])
        self.assertIsNone(bad['metrics']['nll_reduction_nat_per_graph'])
        self.assertEqual([r['b_l2'] for r in failed_rows], [r['b_l2'] for r in rows])
        self.assertEqual(failed['abs_cos_b_eta'], dict(mean=None, median=None, valid_count=0, total_count=3))

    def test_historical_seal_without_prediction_files(self):
        opts = self.opts
        fit = target._new_fit(self.model, self.graphs, opts, 1)
        with TemporaryDirectory() as temp:
            s2 = Path(temp)
            setting, seed, domain = 'synthetic', opts.seed, 0
            fit_id = f'{setting}/P1-P0/seed{seed}'
            source_key = f'{setting}/P1-seed{seed}'
            source_identity = dict(setting=setting, seed=seed, source=1)
            source_path = s2 / 'sources' / source_key / 'SOURCE.json'
            write_json(source_path, dict(identity=source_identity, files={'cela/source.pt': 'checkpoint'}))
            inputs = s2 / 'inputs/inputs.json'
            write_json(inputs, dict(files={f'{setting}/target/M0/manifest.json': 'role-seal'}))
            source_sha = digest(source_path)
            identity = dict(source_identity, dataset='Mutagenicity', target=domain, role_sha256='role-seal',
                            source_sha256=source_sha, fit_id=fit_id, protocol='synthetic', ids=self.ids,
                            prediction_ids=['never-load'], adapt_orders=4, inference_orders=8, graph_bootstrap_samples=3)
            out = s2 / 'directions' / fit_id
            fit_path = out / 'adaptation.json'
            mode = {k: fit[k] for k in ('eta', 'components', 'nu')}
            write_json(fit_path, dict(identity, kind='s2-fixed-adaptation', modes=dict(structural_only=mode),
                                      diagnostics=dict(structure=fit['diagnostics']), mode_status=dict(structural_only='fitted')))
            seal_path = out / 'adaptation-freeze.json'
            write_json(seal_path, dict(kind='s2-fixed-fit-freeze', version=1, fit_id=fit_id,
                                       role_sha256='role-seal', adaptation_sha256=digest(fit_path)))
            direction_path = out / 'DIRECTION.json'
            write_json(direction_path, dict(identity=identity, files={'adaptation.json': digest(fit_path),
                                            'adaptation-freeze.json': digest(seal_path), 'predictions.json': 'never-load'}))
            frozen = dict(protocol='synthetic', sources={source_key: source_sha}, inputs_sha256=digest(inputs),
                          directions={fit_id: digest(direction_path)})
            def reuse():
                return target._historical_fit(s2, frozen, setting, seed, domain, self.ids, 'checkpoint', opts)
            self.assertEqual(reuse()['metrics'], fit['metrics'])
            # Even a locally re-signed direction cannot replace a pre-H seal containing the wrong fit hash.
            seal_path.write_text(seal_path.read_text().replace(digest(fit_path), 'invalid'))
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                reuse()
            direction = read_json(direction_path)
            direction['files']['adaptation-freeze.json'] = digest(seal_path)
            direction_path.unlink()
            write_json(direction_path, direction)
            frozen['directions'][fit_id] = digest(direction_path)
            with self.assertRaisesRegex(ValueError, 'Incorrect pre-H fit seal'):
                reuse()

    def test_pending_fit_promotion_checks_identity_digest_and_archived_parameters(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            identity = dict(arm='cela_lambda1', seed=3405, a_manifest_sha256='A')
            fit = dict(eta=[0., 0.], historical={'adaptation_sha256': 'archive'})
            target._commit_fit(out, identity, fit)
            self.assertFalse((out / 'fit.json').exists())
            with self.assertRaisesRegex(ValueError, 'identity or payload'):
                target._restore_fit(out, dict(identity, seed=3406), fit)
            with self.assertRaisesRegex(ValueError, 'historical fit'):
                target._restore_fit(out, identity, dict(fit, eta=[1., -1.]))
            self.assertEqual(target._restore_fit(out, identity, fit), dict(identity, **fit))
            self.assertTrue((out / 'fit.json').exists())
            (out / 'fit.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'identity or payload'):
                target._restore_fit(out, identity, fit)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_json(out / 'fit.json', {})
            with self.assertRaisesRegex(ValueError, 'without an authenticated fit checkpoint'):
                target._restore_fit(out, identity, None)

    def test_target_entrypoint_resumes_after_fit_and_checks_completed_cell_on_retry(self):
        opts = self.opts
        setting, seed, arm, domain = 'synthetic', opts.seed, 'cela_lambda01', 0
        with TemporaryDirectory() as temp:
            run = Path(temp)
            source = target.protocol.source_dir(run, setting, seed, arm)
            source.mkdir(parents=True)
            checkpoint = source / 'source.pt'
            torch.save(dict(kind='cela-source', dataset='Synthetic', settings=asdict(opts),
                            preprocessing={'class_values': [0, 1]}, model={}, source_ids=['1']), checkpoint)
            write_json(source / 'receipt.json', dict(setting=setting, seed=seed, arm=arm, checkpoint=str(checkpoint),
                                                     checkpoint_sha256=digest(checkpoint)))
            manifest = run / 'A/manifest.json'
            write_json(manifest, dict(roles={'A': list(map(int, self.ids))}))
            data = {'manifest': str(manifest)}
            plan = target.protocol.plan()
            plan.update(dataset='Synthetic')
            plan['design'].update(settings=[setting], A_graphs_per_setting_target={'0': 3})
            plan['A_structure']['graph_bootstrap_replicates_per_fit'] = 3
            def load(config, *, roles, preprocessing, checkpoint_source_ids):
                self.assertEqual((config, roles, checkpoint_source_ids), (data, ('A',), ['1']))
                return SimpleNamespace(graphs={'A': self.graphs}, labels={})
            with (patch.object(target.protocol, 'plan', return_value=plan),
                  patch.object(target.protocol, 'a_inputs', return_value=(data, self.ids)),
                  patch.object(target.protocol, 'check_source_seal', return_value='source-decision'),
                  patch.object(pipeline, 'make_model', return_value=self.model),
                  patch.object(target, 'load_task', side_effect=load) as loader):
                # The control shares the exact input seals but writes to a separate output directory.
                with patch.object(target.protocol, 'target_dir', return_value=run / 'control'):
                    expected = target.run_target(run, setting, seed, arm, domain, 1)
                with (patch.object(target, '_gradients', side_effect=InterruptedError('stop before gradient')),
                      self.assertRaises(InterruptedError)):
                    target.run_target(run, setting, seed, arm, domain, 1)
                out = target.protocol.target_dir(run, setting, seed, arm, domain)
                self.assertEqual(digest(out / 'fit.json'), expected['fit_sha256'])
                self.assertFalse((out / 'receipt.json').exists())
                self.assertFalse((out / 'graphs.json').exists())
                with patch.object(target, '_new_fit', side_effect=AssertionError('repeated fit/bootstrap')):
                    receipt = target.run_target(run, setting, seed, arm, domain, 1)
                self.assertEqual(receipt, expected)
                self.assertEqual(read_json(out / 'graphs.json'), read_json(run / 'control/graphs.json'))
                self.assertEqual(receipt['bootstrap_replicates'], 3)
                self.assertEqual(receipt['gradients']['b_l2']['valid_count'], 3)
                self.assertEqual(receipt['source_decision_sha256'], 'source-decision')
                self.assertEqual(target.run_target(run, setting, seed, arm, domain, 1), receipt)
                self.assertEqual(loader.call_count, 3)
                (out / 'graphs.json').write_text('[]')
                with self.assertRaisesRegex(ValueError, 'differs from its seal'):
                    target.run_target(run, setting, seed, arm, domain, 1)
