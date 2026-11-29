from copy import deepcopy
from importlib import import_module
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from cela.artifacts import digest, read_json, write_json


scoring = import_module('experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts.scoring')
scientific = read_json(Path(scoring.__file__).resolve().parents[1] / 'configs/plan.json')


def matrix(*, failed=False):
    plan = dict(methods=scientific['methods'], domains=[0, 1, 2, 3], source=1, targets=[0, 2, 3],
                settings={'node': {}, 'edge': {}}, seeds=list(range(3405, 3410)), score_bootstrap_samples=12)
    frozen = dict(methods=plan['methods'], pairs=list(map(list, combinations(plan['methods'], 2))),
                  A={}, H={}, class_values={'node':[0, 1], 'edge':[0, 1]}, applications=[], units=30, fits=30,
                  evaluation_slots=120)
    arrays, labels = {}, {}
    for setting, target, seed in product(plan['settings'], plan['targets'], plan['seeds']):
        grant = f'{setting}/t{target}'
        ids = [10, 2, 30, 11]
        frozen['H'][grant], frozen['A'][grant] = ids, [1, 3, 4]
        labels[grant] = [0, 1, 1, 0] if target != 3 else [1, 1, 1, 1]
        scores, missing = {}, {}
        for i, method in enumerate(plan['methods']):
            direct = method in (*scoring.BASELINES, 'zero')
            status = 'source_only' if direct else 'fitted'
            if failed and setting == 'edge' and target == 0 and seed == 3406 and method == 'prior_calibrated':
                missing[method] = 'fit_failed (solver_stopped)'
                status = 'fit_failed'
            else:
                # The right-side tie is broken by numeric TU ID, so graph 2 precedes graph 10.
                p = np.array([.3, .8, .7, .3]) if i == 0 else np.array([.8, .8, .1, .9])
                scores[method] = np.log(np.column_stack((1-p, p)))
            frozen['applications'].append(dict(setting=setting, source=1, target=target, seed=seed,
                method=method, protocol='fixed_heldout', fit_id=f'{setting}/P1-P{target}/seed{seed}',
                status=status, solver_status='' if direct else 'solver', n_pool=3, n_predict=4,
                n_target_fit=0 if direct else 3))
        arrays[setting,target,seed] = scores, missing
    return plan, frozen, arrays, labels


class P1ScoringTests(unittest.TestCase):
    def test_bootstrap_order_complete_grid_and_missing_macro_cells(self):
        plan, frozen, arrays, labels = matrix(failed=True)
        rows, pairs = scoring._evaluate(plan, frozen, arrays, labels)
        self.assertEqual((len(rows), len(pairs)), (240, 840))
        self.assertEqual([(p['left'], p['right']) for p in pairs[:28]], list(combinations(plan['methods'], 2)))
        pair = next(p for p in pairs if (p['left'], p['right']) == ('structural_only', 'v2_global'))
        self.assertEqual((pair['accuracy_delta'], pair['left_positives'], pair['right_positives']), (75., 2, 3))
        self.assertEqual((pair['corrected'], pair['harmed'], pair['changed']), (3, 0, 3))
        self.assertEqual((pair['same_n_positive'], pair['same_changed'], pair['same_swaps']), (2, 2, 1))
        self.assertEqual((pair['same_corrected'], pair['same_harmed'], pair['same_net']), (2, 0, 2))
        one_class = next(p for p in pairs if p['target'] == 3)
        self.assertEqual(one_class['auroc_valid_draws'], 0)
        self.assertIsNone(one_class['ba_delta'])
        self.assertEqual(one_class['accuracy_valid_draws'], 12)
        failed = [p for p in pairs if p['status'] == 'missing']
        self.assertEqual(len(failed), 7)
        self.assertTrue(all(p['same_swaps'] is None for p in failed))
        summary = scoring.tables.summarize(rows, scoring.tables.METRIC_KEYS, scoring.tables.METRICS,
                                          scoring._table_plan(plan))
        missing = next(r for r in summary if r['level'] == 'directions_then_seeds' and r['setting'] == 'edge'
                       and r['method'] == 'prior_calibrated')
        self.assertEqual((missing['expected'], missing['complete'], missing['accuracy']), (5, 4, None))

    def test_seals_single_h_grant_per_roster_and_verify_without_labels(self):
        plan, frozen, arrays, labels = matrix()
        # Test the whole score transaction with a controlled label-free prediction collector and report.
        def get_labels(run, p, setting, target, sha):
            self.assertEqual(scoring.check_freeze(run, p, sha), frozen)
            return labels[f'{setting}/t{target}']
        report_name = scoring.__package__ + '.p1_report'
        report = ModuleType(report_name)
        report.report_text = lambda *unused: 'controlled report'
        with TemporaryDirectory() as directory, patch.dict('sys.modules', {report_name:report}):
            root = Path(directory)
            with patch.object(scoring, '_collect', return_value=(frozen, arrays)) as collect:
                sealed = scoring.freeze(root, plan)
                self.assertEqual(collect.call_count, 1)
                with patch.object(scoring.inputs, 'held_labels', side_effect=get_labels) as grants:
                    with self.assertRaisesRegex(ValueError, 'digest'):
                        scoring.score(root, plan, '0'*64)
                    grants.assert_not_called()
                    result = scoring.score(root, plan, sealed['freeze_sha256'])
                    self.assertEqual(grants.call_count, 6)
                self.assertEqual(collect.call_count, 3)
                self.assertEqual((result['metrics'], result['contrasts'], result['fit_applications']), (240, 840, 240))
                with patch.object(scoring.inputs, 'held_labels', side_effect=AssertionError('unexpected H label access')):
                    self.assertEqual(scoring.verify(root, plan), result)
                path = root / 'score/paired.csv'
                path.write_text(path.read_text().replace('same_swaps', 'broken_header'))
                with self.assertRaisesRegex(ValueError, 'digest'):
                    scoring.verify(root, plan)

    def test_mutated_prediction_during_label_access_blocks_score_publication(self):
        plan, frozen, arrays, labels = matrix()
        changed = deepcopy(frozen)
        changed['H']['node/t0'] = [9]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/'FROZEN.json', frozen)
            sha = digest(root/'FROZEN.json')
            labels_by_grant = lambda run, plan, s, t, sha: labels[f'{s}/t{t}']
            report = ModuleType(scoring.__package__ + '.p1_report')
            report.report_text = lambda *unused: 'controlled report'
            with (patch.dict('sys.modules', {report.__name__: report}),
                  patch.object(scoring, '_collect', side_effect=[(frozen, arrays), (changed, arrays)]),
                  patch.object(scoring.inputs, 'held_labels', side_effect=labels_by_grant) as grants):
                with self.assertRaisesRegex(ValueError, 'current P1 matrix'):
                    scoring.score(root, plan, sha)
                self.assertEqual(grants.call_count, 6)
            for file in ('score', '.score-commit.json', 'FINAL.json'):
                self.assertFalse((root / file).exists())
