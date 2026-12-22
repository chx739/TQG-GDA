"""Synthetic CPU checks only. No benchmark inputs or approval material."""
import copy
import json
import unittest

import numpy as np
from sklearn.model_selection import StratifiedKFold

import curves
from data import Raw
from features import SourceEncoder, structure
import models as vm


def generated():
    rng = np.random.default_rng(731)
    graphs = []
    for i in range(32):
        n = 4 + i % 5
        links = [(j, (j + 1) % n) for j in range(n)]
        edges = [[a, b] for u, v in links for a, b in ((u, v), (v, u))]
        graphs.append(Raw(i, rng.integers(0, 5, n).tolist(), edges,
                          np.repeat(rng.integers(0, 3, n), 2).tolist(),
                          rng.normal(size=n).tolist()))
    return graphs


Y = np.arange(32) % 2


def fit(domains):
    source = list(map(structure, domains[0]))
    return curves.evaluate(source, Y, 3405, 0, 'cpu')


class TestCurves(unittest.TestCase):
    def test_rules(self):
        grid = [dict(epoch=e, fold=j, auroc=80., nll=.8) for j in range(3) for e in curves.EPOCHS]
        self.assertEqual(curves.choose(grid), dict(A=90, B=10, C=10, D=10, E=10, F=10))
        for row in grid:
            e = row['epoch']
            row['auroc'] = {10: 77., 20: 79., 30: 79.5, 45: 80.}.get(e, 75.)
            row['nll'] = e / 100.
        self.assertEqual(curves.choose(grid), dict(A=90, B=45, C=10, D=20, E=30, F=45))
        for row in grid:
            if row['epoch'] == (75, 20, 90)[row['fold']]:
                row['auroc'] = 90.
        self.assertEqual(curves.choose(grid)['F'], 75)
        with self.assertRaises(ValueError):
            curves.choose(grid[:-1])
        with self.assertRaises(ValueError):
            curves.choose(grid + [dict(grid[0], fold=-1)])

    def test_domain_and_id_invariance(self):
        src, other, third = generated(), generated(), generated()
        old = fit([src, other, third])
        json.dumps(old, allow_nan=False)
        self.assertEqual(len(old['inner']), 21)
        self.assertEqual([r['epoch'] for r in old['outer']], list(curves.EPOCHS))
        other[0].nodes[0] = 999999
        third[0].types[0] = 888888
        self.assertEqual(old, fit([src, other, third]))
        self.assertEqual(old, fit([src]))
        recoded = copy.deepcopy(src)
        for g in recoded:
            g.nodes = [(-99, 3, 42, 801, -6)[i] for i in g.nodes]
            g.types = [(9, 88, -50)[i] for i in g.types]
        self.assertEqual(old, fit([recoded]))

    def test_outer_exclusion_and_fold_local_encoder(self):
        src = generated()
        tr, va = next(StratifiedKFold(4, shuffle=True, random_state=3405).split(Y, Y))
        old = fit([src])
        for i in va:
            src[i].nodes = [10**6 + i] * len(src[i].nodes)
            src[i].attr = [1e5] * len(src[i].nodes)
        new = fit([src])
        self.assertEqual(old['inner'], new['inner'])
        self.assertEqual(old['choices'], new['choices'])
        for a, b in zip(old['outer'], new['outer']):
            for key in ('params', 'train_loss', 'train_acc', 'train_abs_logit'):
                self.assertEqual(a[key], b[key])
        enc = SourceEncoder.fit([structure(src[i]) for i in tr])
        self.assertTrue(np.all(enc.transform(structure(src[va[0]])).nodes == 0))
        with self.assertRaises(ValueError):
            curves.evaluate(list(map(structure, src)), np.zeros(32), 3405, 0, 'cpu')

    def test_features_capacity_and_no_gates(self):
        sizes = set()
        cores = set()
        for typed, continuous, categories in [(True, True, 5), (False, True, 1),
                                              (True, False, 2), (False, False, 4)]:
            graphs = generated()
            for g in graphs:
                g.nodes = [x % categories for x in g.nodes]
                if not typed:
                    g.types = None
                if not continuous:
                    g.attr = None
            source = list(map(structure, graphs))
            train, valid = source[:24], source[24:]
            enc = SourceEncoder.fit(train)
            sizes.add(enc.sizes)
            batch = vm.Batch.pack(list(map(enc.transform, valid)), 'cpu')
            self.assertEqual(batch.attrs.shape[1], 9)
            self.assertTrue(bool((batch.attrs[:, 1] == int(continuous)).all()))
            self.assertTrue(bool((batch.attrs[:, 2] == int(typed)).all()))
            rows = curves.trajectory(train, valid, Y[:24], Y[24:], 3405, -1, 'cpu')
            for r in rows:
                cores.add(r['params'] - r['input_embeddings'])
                self.assertEqual((r['depth'], r['width'], r['pool'], r['gates']),
                                 (3, 128, 'sum_sqrt', 0))
        self.assertGreater(len(sizes), 1)
        self.assertEqual(len(cores), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
