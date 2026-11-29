"""Synthetic source and A ledgers exercise the exact registered decision and coverage checks."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cela.artifacts import digest, read_json, write_json
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import protocol, report


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.plan = protocol.plan()
        self.design = self.plan['design']
        self.design.update(source_train=1, source_validation=100, A_graphs_per_setting_target={x: 2 for x in ('0', '2', '3')})
        self.plan['expected'].update(A_graph_model_gradient_slots=180, gradient_order_traces=1440)
        # Retain real matrix cardinalities but evaluate synthetic graph summaries.
        patched = patch.object(protocol, 'plan', return_value=self.plan)
        patched.start()
        self.addCleanup(patched.stop)
        write_json(self.run / 'registration.json', {'synthetic': True})
        self.source_fixture()

    def source_fixture(self):
        val_ids = [str(1000+i) for i in range(self.design['source_validation'])]
        for setting in self.design['settings']:
            for seed in self.design['seeds']:
                for arm_spec in self.plan['arms']:
                    arm = arm_spec['id']
                    acc = .75
                    struct = orders = None
                    graphs = []
                    if arm in self.plan['source_validation']['structure_methods']:
                        token = 1.05 if arm == 'cela_lambda01' else 1.
                        edge = 4. if arm == report.BASE else 3.
                        orders = dict(phase='validation', count=8)
                        struct = dict(edge_nll_per_graph=edge, edge_nll_per_step=edge/2, token_nll_per_graph=token,
                                      token_nll_per_step=token/2, edge_count=2*len(val_ids), graph_count=len(val_ids))
                        graphs = [dict(id=gid, edges=2, order_sha256='c'*64, edge_nll=edge, token_nll=token)
                                  for gid in val_ids]
                        if arm == 'cela_lambda01':
                            acc = .99 if seed == 3405 else (.74 if setting.endswith('node') else .76)
                        elif arm == 'cela_lambda0':
                            acc = .77
                    elif arm == report.GINE:
                        acc = .76
                    elif arm == report.WL:
                        acc = .80
                    origin = 'new' if seed in arm_spec['new_seeds'] else ('s3' if arm == 'cela_lambda0' else 's2')
                    row = dict(setting=setting, seed=seed, arm=arm, origin=origin, checkpoint_sha256='b'*64,
                               role='source_validation', registration_sha256=digest(self.run/'registration.json'), validation_orders=orders,
                               source_identity=dict(setting=setting, seed=seed, source=1, train_ids=['10'], val_ids=val_ids),
                               classification=dict(accuracy=acc, balanced_accuracy=.5, auroc=.5, classification_nll=.7),
                               structure=struct, graphs=graphs)
                    write_json(protocol.source_dir(self.run, setting, seed, arm)/'receipt.json', row)

    def target_fixture(self, *, wrong_order=False, omit_last=False):
        source = report.seal_sources(self.run)
        seal = digest(self.run/'source-decision.json')
        write_json(self.run/'A-release.json', dict(source_decision_sha256=seal, registration_sha256=digest(self.run/'registration.json')))
        for setting in self.design['settings']:
            for target in self.design['target_domains']:
                ids = [100*(1+target), 100*(1+target)+1]
                manifest = self.run/'inputs'/setting/f'P{target}'/'manifest.json'
                write_json(manifest, dict(roles={'A': ids}))
                for seed in self.design['seeds']:
                    for arm in self.plan['source_validation']['structure_methods']:
                        if omit_last and (setting, target, seed, arm) == ('mutagenicity_edge', 3, 3409, report.BASE):
                            continue
                        out = protocol.target_dir(self.run, setting, seed, arm, target)
                        success = (setting, target, seed, arm) != ('mutagenicity_node', 0, 3408, 'cela_lambda0')
                        fit = dict(L=2, effective_dimension=8, eta_l2=.5 if success else None, conditional_nll_zero=4.,
                                   conditional_nll_fitted=2. if success else None,
                                   nll_reduction_nat_per_graph=2. if success else None, valid_bootstraps=199)
                        f = protocol.source_dir(self.run, setting, seed, arm)/'receipt.json'
                        fitrow = dict(setting=setting, seed=seed, arm=arm, target=target, checkpoint_sha256='b'*64,
                                      fit_origin='s2' if arm == report.BASE else 'new', fit_status='ok' if success else 'stopped',
                                      success=success, metrics=fit, a_manifest_sha256=digest(manifest), source_decision_sha256=seal,
                                      source_receipt_sha256=source['receipts'][str(f.relative_to(self.run))], fit_orders=4,
                                      gradient_orders=8, bootstrap_replicates=200)
                        write_json(out/'fit.json', fitrow)
                        identity = {k: v for k, v in fitrow.items() if k not in ('metrics', 'success', 'fit_status')}
                        fit_seal = out/'fit-checkpoint/seal.json'
                        write_json(fit_seal, dict(identity=identity, fit_sha256=digest(out/'fit.json')))
                        order = 'd'*64 if wrong_order and (setting, target, seed, arm) == ('mutagenicity_node', 0, 3405, report.BASE) else 'a'*64
                        rows = [dict(graph_id=str(gid), order_digest=order, b_l2=float(i),
                                     abs_cos_b_eta=.4 if success and i else None) for i, gid in enumerate(ids)]
                        write_json(out/'graphs.json', rows)
                        stats = dict(b_l2=dict(mean=.5, median=.5, valid_count=2, total_count=2),
                                     abs_cos_b_eta=dict(mean=.4 if success else None, median=.4 if success else None,
                                                        valid_count=int(success), total_count=2))
                        write_json(out/'receipt.json', dict(fitrow, gradients=stats, graphs_sha256=digest(out/'graphs.json'),
                                                           fit_checkpoint_sha256=digest(fit_seal), fit_sha256=digest(out/'fit.json')))

    def test_screen_without_target_and_seed_sensitivity(self):
        seal = report.seal_sources(self.run)
        self.assertEqual(len(seal['receipts']), 50)
        self.assertEqual(seal['common_candidate'], {'five': 'cela_lambda01', 'four': None})
        self.assertEqual(seal['seed_sensitive'], {'mutagenicity_node': True, 'mutagenicity_edge': False})
        self.assertEqual(seal['selected']['four']['mutagenicity_node'], 'cela_lambda0')
        self.assertFalse((self.run/'targets').exists())
        self.assertEqual(report.seal_sources(self.run), seal)
        with (self.run/'source-summary.csv').open() as f:
            rows = list(csv.DictReader(f))
        picked = next(r for r in rows if r['setting'] == 'mutagenicity_node' and r['arm'] == 'cela_lambda01'
                      and r['cohort'] == 'five' and r['metric'] == 'delta_vs_lambda1_accuracy')
        self.assertAlmostEqual(float(picked['mean']), .04)
        self.assertAlmostEqual(float(picked['sample_sd']), .25/(5**.5))

    def test_gate_boundaries_reference_fallback_and_same_seed_pairs(self):
        _, _, rows = report._source_rows(self.run, self.plan)
        for r in rows:
            if r['arm'] in report.PREFERENCE:
                r['accuracy'] = .75
                r['token_nll_per_graph'] = 1.05
        build = lambda: report._screen(self.plan, report._summaries(
            self.plan, rows, ('setting', 'arm'), report.SOURCE_METRICS))
        screens, decision = build()
        self.assertTrue(all(r['eligible'] for r in screens))
        self.assertEqual(decision['common_candidate']['five'], 'cela_lambda01')
        for r in rows:
            if r['arm'] in report.PREFERENCE:
                r['token_nll_per_graph'] = 1.05000000001
        _, decision = build()
        self.assertTrue(all(a == report.BASE for a in decision['selected']['five'].values()))
        self.assertIsNone(decision['common_candidate']['five'])

    def test_integer_accuracy_tie_across_217_graph_rosters(self):
        _, _, rows = report._source_rows(self.run, self.plan)
        lower_float = [169, 179, 163, 157, 127]
        higher_float = [148, 151, 183, 140, 173]
        self.assertEqual(sum(lower_float), sum(higher_float))
        self.design['source_validation'] = 217
        for row in rows:
            counts = lower_float if row['arm'] in report.PREFERENCE else higher_float
            row['accuracy'] = counts[row['seed']-3405] / 217
        summary = report._summaries(self.plan, rows, ('setting', 'arm'), report.SOURCE_METRICS)
        screens, decision = report._screen(self.plan, summary)
        five = [r for r in screens if r['cohort'] == 'five']
        self.assertTrue(all(r['meets_lambda1'] and r['accuracy_delta_pp_vs_lambda1'] == 0 for r in five))
        self.assertEqual(decision['common_candidate']['five'], 'cela_lambda01')

    def test_fit_checkpoint_identity_and_payload_independently_verified(self):
        self.target_fixture()
        report.finalize(self.run)
        root = protocol.target_dir(self.run, 'mutagenicity_node', 3405, 'cela_lambda0', 0)
        seal_path, receipt_path = root/'fit-checkpoint/seal.json', root/'receipt.json'
        original, receipt = read_json(seal_path), read_json(receipt_path)
        wrong_unit = dict(original, identity=dict(original['identity'], seed=3409))
        seal_path.write_text(report._json(wrong_unit))
        with self.assertRaisesRegex(ValueError, 'seal.json checksum'):
            report.verify(self.run)
        for changed in (wrong_unit, dict(original, fit_sha256='f'*64)):
            with self.subTest(changed=changed):
                seal_path.write_text(report._json(changed))
                receipt_path.write_text(report._json(dict(receipt, fit_checkpoint_sha256=digest(seal_path))))
                with self.assertRaisesRegex(ValueError, 'Fit checkpoint identity or payload'):
                    report.verify(self.run)

    def test_coverage_failures_and_tamper_detection(self):
        self.target_fixture()
        seal = report.finalize(self.run)
        self.assertEqual(seal['status'], 'complete_with_fit_failures')
        counts = seal['coverage']
        self.assertEqual((counts['H_predictions'], counts['H_scores']), (0, 0))
        self.assertEqual({k: counts[k] for k in self.plan['expected']}, self.plan['expected'])
        self.assertEqual((counts['A_cells'], counts['fits_failed'], counts['cosine_valid'], counts['gradient_order_traces']),
                         (90, 1, 89, 1440))
        self.assertEqual(report.verify(self.run), seal)
        with (self.run/'A-paired-summary.csv').open() as f:
            summary = list(csv.DictReader(f))
        row = next(r for r in summary if r['setting'] == 'mutagenicity_node' and r['target'] == '0' and
                   r['arm'] == 'cela_lambda01' and r['reference'] == 'cela_lambda0' and
                   r['metric'] == 'eta_l2' and r['cohort'] == 'five')
        self.assertEqual((row['seeds_valid'], row['seed3408'], row['mean']), ('4', '', '0.0'))
        with (self.run/'A-failures.csv').open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 1)
        (self.run/'A-cells.csv').write_text('altered')
        with self.assertRaisesRegex(ValueError, 'changed report artifact'):
            report.verify(self.run)
        self.assertEqual((self.run/'A-cells.csv').read_text(), 'altered')

    def test_unaccounted_preregistered_endpoint_rejects_final(self):
        self.target_fixture()
        self.plan['expected']['additional_endpoint'] = 0
        with self.assertRaisesRegex(ValueError, 'complete registered expected set'):
            report.finalize(self.run)
        self.assertFalse((self.run/'FINAL.json').exists())

    def test_all_arms_agreeing_on_unregistered_graph_ids_fails(self):
        self.target_fixture()
        setting, target = 'mutagenicity_node', 0
        for seed in self.design['seeds']:
            for arm in self.plan['source_validation']['structure_methods']:
                root = protocol.target_dir(self.run, setting, seed, arm, target)
                graphs = read_json(root/'graphs.json')
                graphs[0]['graph_id'] = '9999'
                (root/'graphs.json').write_text(report._json(graphs))
                receipt = read_json(root/'receipt.json')
                receipt['graphs_sha256'] = digest(root/'graphs.json')
                (root/'receipt.json').write_text(report._json(receipt))
        with self.assertRaisesRegex(ValueError, 'ordered A membership'):
            report.finalize(self.run)
        self.assertFalse((self.run/'FINAL.json').exists())

    def test_incorrect_replay_orders_and_missing_cell_fail_before_publication(self):
        self.target_fixture(wrong_order=True, omit_last=True)
        with self.assertRaisesRegex(ValueError, 'orders differ'):
            report.finalize(self.run)
        self.assertFalse((self.run/'FINAL.json').exists())
        cell = protocol.target_dir(self.run, 'mutagenicity_node', 3405, report.BASE, 0)
        receipt = read_json(cell/'receipt.json')
        graphs = read_json(cell/'graphs.json')
        for r in graphs:
            r['order_digest'] = 'a'*64
        (cell/'graphs.json').write_text(report._json(graphs))
        receipt['graphs_sha256'] = digest(cell/'graphs.json')
        (cell/'receipt.json').write_text(report._json(receipt))
        with self.assertRaises(FileNotFoundError):
            report.finalize(self.run)
        self.assertFalse((self.run/'FINAL.json').exists())


if __name__ == '__main__':
    unittest.main()
