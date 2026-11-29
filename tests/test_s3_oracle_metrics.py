from importlib import import_module
import unittest

import numpy as np


m = import_module('experiments.s3_共享结构偏移与源损失诊断_20261129.scripts.oracle_metrics')


class OracleScoreTests(unittest.TestCase):
    def test_shared_graph_bootstrap_and_correction_sign(self):
        rng = np.random.default_rng(21)
        ids = list(range(12))
        y = np.array([0, 1] * 6)
        logs = {}
        for seed in m.SEEDS:
            logits = {key:rng.normal(size=(len(ids),2)) for key in m.METHODS}
            logs[seed] = {key:z-np.logaddexp.reduce(z, axis=1, keepdims=True) for key,z in logits.items()}
        result = m.score(ids, y, logs)
        pooled = next(x for x in result['pooled_paired'] if (x['left'],x['right']) == ('free','zero'))
        graph_gains = np.mean([(logs[s]['free'].argmax(1)==y).astype(float)
                               -(logs[s]['zero'].argmax(1)==y) for s in m.SEEDS], axis=0)
        indices = np.random.default_rng(20261129).integers(len(ids), size=(2000,len(ids)))
        self.assertAlmostEqual(pooled['accuracy'], np.mean(graph_gains))
        self.assertAlmostEqual(pooled['accuracy'] * 5*len(ids), pooled['corrected']-pooled['harmed'])
        np.testing.assert_allclose(pooled['accuracy_ci'], np.quantile(graph_gains[indices].mean(1), [.025,.975]))

    def test_one_class_keeps_accuracy_and_marks_auroc_undefined(self):
        ids = list(range(3))
        logs = {s:{k:np.log(np.full((3,2),.5)) for k in m.METHODS} for s in m.SEEDS}
        out = m.score(ids, np.zeros(3, dtype=int), logs)
        self.assertIsNone(out['methods']['sphere']['auroc'])
        pair = out['pooled_paired'][0]
        self.assertEqual(pair['auroc_ci'], [None,None])
        self.assertEqual(pair['accuracy_ci'], [0.,0.])
