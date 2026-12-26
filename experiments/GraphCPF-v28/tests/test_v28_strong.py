"""Generated graphs only. No benchmark files, scoring, or approval paths."""
import copy
import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import OptimizeResult
from sklearn.model_selection import StratifiedKFold

import strong_fit as fit_impl
from strong_features import Raw, SourceEncoder, SVCHead, gram, structure, views
from strong_fit import Batch, GINE
from v28_strong import fit, predict, split_graphs


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        m = int(rng.integers(4, 10))
        pairs = [(u, (u + 1) % m) for u in range(m)]
        if i % 2:
            pairs.append((0, 2))
        edges = [[a, b] for u, v in pairs for a, b in ((u, v), (v, u))]
        nodes = rng.choice([-19, 7, 41, 108], m).tolist()
        nodes[0] = (7, 41)[i % 2]
        types = rng.choice([-8, 123], len(pairs)).repeat(2).tolist()
        rows.append(dict(gid=i, nodes=nodes, edges=edges,
                         types=types, attr=rng.normal(size=m).tolist()))
    return rows


def fixture(root, rows, fields):
    """Serialize the generated rows in TU order, with only the declared fields."""
    offsets = np.cumsum([0] + [len(r['nodes']) for r in rows[:-1]])
    cols = {
        'graph_indicator': [str(i + 1) for i, r in enumerate(rows) for _ in r['nodes']],
        'node_labels': [str(v) for r in rows for v in r['nodes']],
        'A': [f'{offset + u + 1}, {offset + v + 1}' for offset, r in zip(offsets, rows)
              for u, v in r['edges']],
    }
    optional = {'node_attributes': 'attr', 'edge_labels': 'types'}
    for field in fields:
        cols[field] = [str(v) for r in rows for v in r[optional[field]]]
    pins, shared, extras = {}, {}, []
    for key, column in cols.items():
        name = f'Generated_{key}.txt'
        payload = ('\n'.join(column) + '\n').encode()
        (root / name).write_bytes(payload)
        pins[name] = hashlib.sha256(payload).hexdigest()
        if key in optional:
            extras.append(name)
        else:
            shared[name] = pins[name]
    spec = dict(raw_root=str(root), tu_dataset='Generated', graphs=len(rows),
                node_type_field='Generated_node_labels.txt', raw_sha256=shared)
    return dict(inputs=spec, v19_raw_sha256=pins, v19_only_extra_inputs=extras)


class TestCalibration(unittest.TestCase):
    @staticmethod
    def inputs(seed, n):
        rng = np.random.default_rng(seed)
        y = rng.integers(2, size=n)
        a = rng.normal(size=(n, 2)) * [1., .7] + (y[:, None] - .5) * [1., .7]
        return a, y

    def test_extended_line_search(self):
        # These synthetic cases hit ABNORMAL with SciPy 1.17.1 on the
        # production host. Do not require a particular BLAS to reproduce it.
        for seed, n in [(624, 1200), (1707, 256), (2610, 25), (2788, 841)]:
            a, y = self.inputs(seed, n)
            audit = {}
            beta, steps = fit_impl.calibrate(a, y, audit=audit)
            self.assertIn(audit['calibration_retries'], (0, 1))
            self.assertGreater(steps, 0)
            x = np.column_stack((a, np.ones(n)))
            prob = 1. / (1. + np.exp(-(x @ beta)))
            grad = x.T @ ((prob - y) / (2. * np.bincount(y)[y])) + .01 * beta
            lo, hi = [0., 0., -4.], [8., 8., 4.]
            np.testing.assert_array_equal(beta, np.clip(beta, lo, hi))
            self.assertLess(np.max(np.abs(beta - np.clip(beta - grad, lo, hi))), 1e-7)

    def test_regular_case_matches_original_solver(self):
        original = fit_impl.minimize

        def old_solver(*args, **kwargs):
            kwargs['options'] = {'ftol': 1e-13, 'gtol': 1e-9}
            return original(*args, **kwargs)

        a, y = self.inputs(42, 128)
        with patch.object(fit_impl, 'minimize', old_solver):
            prior, steps = fit_impl.calibrate(a, y)
        current, new_steps = fit_impl.calibrate(a, y)
        np.testing.assert_array_equal(current, prior)
        self.assertEqual(new_steps, steps)

    def test_abnormal_restart_preserves_problem_and_counts_work(self):
        a, y = self.inputs(42, 128)
        fail = OptimizeResult(success=False, status=2, message='ABNORMAL: ', nit=9, nfev=38)
        audit = {}
        original = fit_impl.minimize
        results = []

        def abnormal_once(*args, **kwargs):
            result = original(*args, **kwargs) if results else fail
            results.append(result)
            return result

        with patch.object(fit_impl, 'minimize', side_effect=abnormal_once) as solver:
            beta, steps = fit_impl.calibrate(a, y, audit=audit)
        first, retry = solver.call_args_list
        self.assertIs(first.args[0], retry.args[0])
        for call in (first, retry):
            np.testing.assert_array_equal(call.args[1], np.zeros(3))
        self.assertEqual(first.kwargs, dict(method='L-BFGS-B', jac=True,
                         bounds=[(0, 8), (0, 8), (-4, 4)], options={'ftol': 1e-13, 'gtol': 1e-9}))
        self.assertEqual(retry.kwargs, dict(first.kwargs, options=dict(first.kwargs['options'], maxls=100)))
        np.testing.assert_array_equal(beta, results[1].x)
        self.assertEqual(steps, 9 + results[1].nit)
        self.assertEqual(audit, dict(calibration_retries=1, calibration_evaluations=38 + results[1].nfev))

    def test_failure_still_stops_calibration(self):
        for status, message, calls in [(2, 'ABNORMAL: ', 2), (1, 'ITERATION LIMIT', 1),
                                       (2, 'OTHER', 1)]:
            fail = OptimizeResult(success=False, status=status, message=message)
            with patch.object(fit_impl, 'minimize', return_value=fail) as solver:
                with self.assertRaisesRegex(ValueError, message):
                    fit_impl.calibrate(*self.inputs(42, 128))
                self.assertEqual(solver.call_count, calls)
        with self.assertRaisesRegex(ValueError, 'nonfinite calibration inputs'):
            fit_impl.calibrate(np.full((4, 2), np.nan), np.arange(4) % 2)


class TestStrong(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_schema_order_and_pins(self):
        rows = synthetic(6, 8)
        index = {0: [4, 1], 1: [3], 2: [2, 5], 3: [0]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Previous files remain on disk. Only the registered schema matters.
            for fields in [('node_attributes', 'edge_labels'), ('edge_labels',),
                           ('node_attributes',), ()]:
                reg = fixture(root, rows, fields)
                out = split_graphs(reg, index)
                json.dumps(out, allow_nan=False)
                for d, ids in index.items():
                    expected = [dict(rows[i],
                                     types=rows[i]['types'] if 'edge_labels' in fields else None,
                                     attr=rows[i]['attr'] if 'node_attributes' in fields else None)
                                for i in ids]
                    self.assertEqual(out[d], expected)
                name = (reg['v19_only_extra_inputs'] or ['Generated_A.txt'])[0]
                (root / name).write_bytes(b'bad')
                with self.assertRaisesRegex(ValueError, 'raw pin'):
                    split_graphs(reg, index)
            reg = fixture(root, rows, ())
            reg['v19_raw_sha256']['Generated_graph_labels.txt'] = '0' * 64
            reg['v19_only_extra_inputs'].append('Generated_graph_labels.txt')
            with self.assertRaisesRegex(ValueError, 'schema'):
                split_graphs(reg, index)

    def test_fixed_capacity_masks_unseen(self):
        self.assertEqual((fit_impl.WIDTH, fit_impl.DEPTH, fit_impl.BATCH,
                          fit_impl.EPOCHS, fit_impl.STEPS, fit_impl.CHUNK), (128, 3, 96, 90, 16, 128))
        capacities = set()
        for continuous in (False, True):
            for typed in (False, True):
                for categories in (1, 4, 25):
                    rows = synthetic(6, 21)
                    for i, r in enumerate(rows):
                        r['nodes'] = [(i * 5 + j) % categories for j in range(len(r['nodes']))]
                        if not continuous:
                            r['attr'] = None
                        if not typed:
                            r['types'] = None
                    structures = [structure(Raw(**r)) for r in rows]
                    enc = SourceEncoder.fit(structures)
                    inputs = list(map(enc.transform, structures))
                    batch = Batch.pack(inputs, 'cpu')
                    self.assertEqual(batch.attrs.shape[1], 9)
                    self.assertTrue((batch.attrs[:, 1] == int(continuous)).all())
                    self.assertTrue((batch.attrs[:, 2] == int(typed)).all())
                    net = GINE(enc.sizes, fit_impl.WIDTH)
                    self.assertEqual(fit_impl.architecture(net), [[128, 128]] * 6)
                    self.assertEqual(net(batch).shape, (6, 384))
                    capacities.add(sum(p.numel() for p in net.parameters()) - 128 * sum(enc.sizes))
                    before = copy.deepcopy(enc)
                    query = structure(Raw(80, [10**8, -10**8], [[0, 1], [1, 0]],
                                          [10**8, 10**8], [1e9, -1e9]))
                    oov = enc.transform(query)
                    self.assertTrue((oov.nodes == 0).all() and (oov.types == 0).all())
                    np.testing.assert_array_equal(oov.attrs[:, 0], [4., -4.])
                    self.assertEqual(enc, before)
        self.assertEqual(len(capacities), 1)

    def test_svc_collapse_matches_full_gram(self):
        # Identical dense centers with different WL terms and signed coefficients.
        rows = synthetic(9, 42)
        rows[4] = dict(rows[2], nodes=[71] * len(rows[2]['nodes']))
        src = [structure(Raw(**r)) for r in rows]
        enc = SourceEncoder.fit(src)
        dictionary = {}
        f, p, h = views(list(map(enc.transform, src)), dictionary, fit=True)
        mean, scale = h.mean(0), h.std(0).clip(min=.05)
        train = f, p, np.clip((h - mean) / scale, -4., 4.)
        dual = np.array([.24, 0., .15, -.9, .73, .72, -.22, -.32, -.4])
        head = SVCHead.collapse(dictionary, mean, scale, train, dual, .2)
        self.assertLess(len(head.centers), np.count_nonzero(dual))
        query = [enc.transform(structure(Raw(**r))) for r in synthetic(7, 3)]
        query.append(enc.transform(structure(Raw(100, [10**9], [], None, None))))
        g, q, j = views(query, dictionary)
        test = g, q, np.clip((j - mean) / scale, -4., 4.)
        expected = gram(test, train) @ dual + .2
        np.testing.assert_allclose(head.predict(query), expected, rtol=1e-12, atol=1e-12)

    def test_clean_rebuild_and_relabeling(self):
        # Rebuild from raw TU rows after perturbing and then removing other domains.
        source, target, third = synthetic(24, 11), synthetic(9, 12), synthetic(5, 13)
        source[2]['nodes'][1] = 812345  # held-out-only category in exactly one fold
        target[3]['nodes'][2] = -812345
        y = np.arange(len(source)) % 2
        seed = 3405

        def rebuild(other, recode=False):
            rows = copy.deepcopy(source + target + other)
            if recode:
                for row in rows:
                    row['nodes'] = [100003 - 7 * v for v in row['nodes']]
                    row['types'] = [-8 * v + 1 for v in row['types']]
            split = len(source) + len(target)
            index = {0: list(range(len(source))), 1: list(range(len(source), split))}
            if other:
                index[2] = list(range(split, len(rows)))
            with tempfile.TemporaryDirectory() as tmp:
                reg = fixture(Path(tmp), rows, ('node_attributes', 'edge_labels'))
                domains = split_graphs(reg, index)
            # Synthetic-only runtime reduction. Keep all four folds and all 16 steps.
            with patch.object(fit_impl, 'EPOCHS', 2):
                model, info = fit(domains[0], y, seed, 'cpu')
            json.dumps(info, allow_nan=False)
            restored = pickle.loads(pickle.dumps(model, protocol=5))
            before = pickle.dumps(restored, protocol=5)
            z = predict(restored, domains[1], 'cpu')
            self.assertEqual(pickle.dumps(restored, protocol=5), before)
            self.assertEqual(z.dtype, np.float64)
            self.assertEqual(z.shape, (len(target),))
            self.assertTrue(np.isfinite(z).all())
            return model, info, z

        model, info, z = rebuild(third)
        self.assertEqual(set(model), {'beta', 'folds'})
        self.assertEqual(model['beta'].shape, (3,))
        self.assertEqual(info['cost']['calibrations'], 1)
        self.assertIn(info['cost']['calibration_retries'], (0, 1))
        self.assertGreater(info['cost']['calibration_evaluations'], 0)
        self.assertEqual(info['cost']['ce_steps'], 64)
        self.assertEqual(info['cost']['base_steps'], 8)
        self.assertEqual(info['cost']['target_steps'], 0)
        cv = StratifiedKFold(4, shuffle=True, random_state=seed)
        for i, (learn, held) in enumerate(cv.split(np.zeros(len(y)), y)):
            fold = model['folds'][i]
            self.assertEqual(set(fold), {'encoder', 'svc', 'network', 'mu', 'scale', 'bias', 'w'})
            self.assertEqual(812345 in fold['encoder'].nodes, 2 in learn)
            self.assertNotIn(-812345, fold['encoder'].nodes)
            self.assertFalse({'dual', 'train', 'source', 'support_', 'y'} & vars(fold['svc']).keys())
            stats = info['folds'][i]
            self.assertEqual(stats['seed'], seed + 100 * i)
            self.assertEqual(stats['held']['graphs'], len(held))
            for stage in ('base', 'continuation'):
                usage = stats[stage]
                self.assertEqual(usage['gating'], 'none')
                self.assertEqual(usage['backbone_shape'], [[128, 128]] * 6)
                self.assertGreater(usage['effective_parameters'], 0)
                self.assertLessEqual(usage['effective_parameters'], usage['non_padding_parameters'])
            ce, keep, total = np.array(info['curves'][i]['ce_keep_total']).T
            self.assertEqual(len(ce), 16)
            np.testing.assert_allclose(total, ce + .5 * keep, rtol=1e-6, atol=1e-7)
        third[0]['nodes'][0] = 10**8
        third[1]['types'][:2] = [10**8, 10**8]
        for other, recode in [(third, False), ([], False), ([], True)]:
            replica, audit, scores = rebuild(other, recode)
            np.testing.assert_array_equal(z, scores)
            np.testing.assert_array_equal(model['beta'], replica['beta'])
            self.assertEqual(info['curves'], audit['curves'])
            for base, new in zip(model['folds'], replica['folds'], strict=True):
                if not recode:
                    self.assertEqual(base['encoder'], new['encoder'])
                self.assertEqual(base['svc'].dictionary, new['svc'].dictionary)
                for key, value in base['network'].items():
                    np.testing.assert_array_equal(value, new['network'][key])
                np.testing.assert_array_equal(base['w'], new['w'])

    def test_insufficient_source_classes_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'insufficient source classes'):
            fit(synthetic(7, 4), np.arange(7) % 2, 3405, 'cpu')


if __name__ == '__main__':
    unittest.main()
