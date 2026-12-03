"""Synthetic preregistration checks. No experiment graph or label is loaded."""
import itertools
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ranking import fit_reference, predict, split_reference, structural_w, topk
from selector import audit, min_frozen_gain, select


class DesignExamples(unittest.TestCase):
    def test_four_graph_ce_and_opposite_equal_budget_accuracy(self):
        ids = range(4)
        s = np.array([-0.2, -1.7, 0.4, 1.9])
        v = np.array([2., 2., -2., -2.])
        for y, accuracy, auc in (([1, 0, 0, 1], 1., (0.75, 1.)), ([0, 1, 1, 0], 0., (0.25, 0.))):
            y = np.asarray(y)
            self.assertEqual(np.mean(v * y), 0.0)
            alpha = brentq(lambda a: np.mean(v * (expit(s + a * v) - y)), 0, 1)
            self.assertAlmostEqual(alpha, 0.525, places=12)
            q = s + alpha * v
            def ce(z):
                return np.mean(np.logaddexp(0, z) - y * z)
            self.assertAlmostEqual(ce(q) - ce(s), -0.11662, places=5)
            for z, acc, roc in zip((s, q), (0.5, accuracy), auc):
                self.assertEqual(np.mean(topk(ids, z, 2) == y), acc)
                self.assertEqual((rankdata(z)[y == 1].sum() - 3) / 4, roc)

    def test_six_graph_middle_ranking_gains_one_true_positive(self):
        ids = ["n1", "p1", "p2", "n3", "n4", "n2"]
        s = np.array([2, 1, -1, -2, -3, -4])
        t = np.array([-4, 1, -1, -3, -2, 2])
        y = np.array([0, 1, 1, 0, 0, 0])
        ref = fit_reference(ids, s, t)
        self.assertEqual(ref["k_r"], 2)
        for lam, tp in ((0, 1), (0.5, 2), (1, 1)):
            score, pred = predict(ref, ids, s, t, lam)
            self.assertEqual(y @ topk(ids, score, 2, secondary=s if lam == .5 else None), tp)
            self.assertEqual(y @ pred, tp)

    def test_drift_identity_and_margin(self):
        ref = fit_reference(["0", "1"], [-1, 1], [-1, 1])
        # U: 7/10 positives; D: 3/10 positives. All four conditional
        # structural means move across domains and all four groups exist.
        y = np.array([0] * 3 + [1] * 7 + [0] * 7 + [1] * 3)
        s = np.r_[np.full(10, -2), np.full(10, 2)]
        stats = []
        for changes in ((0., 0.), (0.08, -0.02)):
            w = np.select([(s < 0) & (y == 0), (s < 0) & (y == 1), y == 0], [.29, .64, .25], default=.65)
            w += np.where(y == 0, changes[0], changes[1])
            obs = audit(ref, dict(ids=range(10, 30), s=s, t=-s, w=w, size=np.ones(20), y=y), 1)
            decomposition = ((1 - obs["pi_U"]) * obs["d_0"] + obs["pi_U"] * obs["d_1"]
                             + obs["g_D"] * obs["pi_diff"])
            self.assertLess(abs(decomposition - obs["J"]), 1e-12)
            stats.append(obs)
        for name in ("d_0", "d_1"):
            self.assertAlmostEqual(stats[0][name], stats[1][name])
        target = stats[1]
        D = max(target["d_0"], target["d_1"])
        self.assertAlmostEqual(target["J"], .125)
        self.assertAlmostEqual(D, .04)
        self.assertAlmostEqual(target["J"] - D, .085)
        self.assertAlmostEqual(target["pi_diff"], .4)


class StructuralAndRankingBoundaries(unittest.TestCase):
    def test_w_no_edges_and_exact_stub_pair_baseline(self):
        self.assertEqual(structural_w([], []), .5)
        self.assertEqual(structural_w([1, 2], []), .5)
        self.assertAlmostEqual(structural_w([0, 1, 0], [(0, 1), (1, 2)]), 2 / 3)
        rng = np.random.default_rng(100)
        for _ in range(25):
            types = rng.integers(0, 5, size=12)
            pairs = list(itertools.combinations(range(len(types)), 2))
            edges = [pairs[i] for i in rng.choice(len(pairs), size=10, replace=False)]
            stubs = [types[node] for edge in edges for node in edge]
            expected_hetero = np.mean([a != b for a, b in itertools.combinations(stubs, 2)])
            observed_hetero = np.mean([types[u] != types[v] for u, v in edges])
            w = structural_w(types, edges)
            self.assertTrue(0 <= w <= 1)
            self.assertAlmostEqual(w, .5 * (1 + observed_hetero - expected_hetero))

    def test_w_single_stream_edge_pass(self):
        class SinglePass:
            def __init__(self, n):
                self.n, self.visited, self.started = n, 0, False
            def __iter__(self):
                if self.started:
                    raise AssertionError("edges iterated twice")
                self.started = True
                for i in range(1, self.n):
                    self.visited += 1
                    yield i - 1, i
        for n in (32, 64, 128):
            edges = SinglePass(n)
            self.assertTrue(0 <= structural_w(np.arange(n) % 3, edges) <= 1)
            self.assertEqual(edges.visited, n - 1)

    def test_endpoints_midpoint_ties_and_inductive_roundtrip(self):
        # The query scores collapse onto identical reference percentiles.
        ref = json.loads(json.dumps(fit_reference([11, 22], [-1, 1], [-1, 1])))
        ids = [10, 2, 3, 9]
        s = [8., 8., 9., 0.]
        t = [9., 8., 7., 0.]
        for lam, expected in ((0, [0, 1, 1, 0]), (1, [1, 1, 0, 0]), (.5, [0, 1, 1, 0])):
            score, natural = predict(ref, ids, s, t, lam)
            np.testing.assert_array_equal(topk(ids, score, 2, s if lam == 0.5 else None), expected)
            if lam == 0:
                np.testing.assert_array_equal(score, s)
                np.testing.assert_array_equal(natural, [1, 1, 1, 0])
            if lam == 1:
                np.testing.assert_array_equal(score, t)
            if lam == .5:
                self.assertEqual(len(set(score[:3])), 1)
            for i in range(len(ids)):
                single_score, single_pred = predict(ref, [ids[i]], [s[i]], [t[i]], lam)
                self.assertEqual((score[i], natural[i]), (single_score[0], single_pred[0]))
        tied = fit_reference([14, 2, 8, 4], [1, -1, 1, -1], [0, 0, 0, 0])
        for lam in (0, .5, 1):
            q, natural = predict(tied, [14, 2, 8, 4], [1, -1, 1, -1], [0] * 4, lam)
            self.assertEqual(natural.sum(), 2)
            np.testing.assert_array_equal(natural, topk([14, 2, 8, 4], q, 2, [1,-1,1,-1] if lam == .5 else None))

    def test_empty_and_full_reference_budgets(self):
        for val in (-1, 1):
            ref = fit_reference(["1", "2"], [val, val], [-1, 1])
            for lam in (.5, 1):
                _, decisions = predict(ref, ["3", "4"], [-3, 3], [3, -3], lam)
                self.assertEqual(decisions.sum(), 2 * int(val > 0))
            np.testing.assert_array_equal(predict(ref, ["3", "4"], [-3, 3], [3, -3], 0)[1], [0, 1])

    def test_hash_membership_is_order_invariant_and_id_unique(self):
        ids = np.array(list(map(str, range(249))))
        for salt in ("primary", "sensitivity"):
            a, j = split_reference(ids, salt)
            self.assertEqual((len(a), len(j)), (124, 125))
            self.assertFalse(set(ids[a]) & set(ids[j]))
            reversed_ids = ids[::-1]
            alt, _ = split_reference(reversed_ids, salt)
            self.assertEqual(list(ids[a]), list(reversed_ids[alt]))
        self.assertNotEqual(set(split_reference(ids, "primary")[0]), set(split_reference(ids, "sensitivity")[0]))
        with self.assertRaises(ValueError):
            split_reference([2, "2"], "primary")

    def test_frozen_bound_for_all_grid_masses_and_rates(self):
        for u, d, pi_u, pi_d in itertools.product(np.linspace(0, 1, 6), repeat=4):
            if u + d <= 1:
                change = u * (2 * pi_u - 1) - d * (2 * pi_d - 1)
                bound = 2 * min(u, d) * (pi_u - pi_d) - abs(u - d)
                self.assertGreaterEqual(change + 1e-14, bound)

    def test_joint_region_bound_matches_grid_minimum(self):
        for u_ci, d_ci in (([.1, .4], [.3, .6]), ([.5, .9], [.05, .45]), ([0., .9], [0., 1.])):
            u, d = np.meshgrid(np.arange(u_ci[0], u_ci[1] + .001, .01), np.arange(d_ci[0], d_ci[1] + .001, .01))
            mask = u + d <= 1 + 1e-12
            for excess in (.125, 0., -.75, -1.5):
                vals = (2 * np.minimum(u, d) * excess - abs(u - d))[mask]
                self.assertAlmostEqual(min_frozen_gain(u_ci, d_ci, excess), vals.min())


class StructuralSelection(unittest.TestCase):
    @staticmethod
    def fixture():
        ref = fit_reference([1, 2, 3, 4], [-2, -1, 1, 2], [-2, -1, 1, 2])
        n = 240
        idx = np.arange(n)
        s = np.where(idx % 2 == 0, -3., 3.)
        y = (idx // 2) % 2
        source = dict(ids=idx + 100, s=s, t=-s, w=y.astype(float), size=(idx // 4) % 2, y=y)
        target = dict(ids=idx + 1000, s=s, t=-s, w=np.where(s < 0, 1., 0.), size=np.ones(n))
        return ref, source, target

    def test_positive_signal_all_scales_and_reverse_orientation(self):
        ref, src, tgt = self.fixture()
        for direction in (1, -1):
            out = select(ref, src, tgt, seed=17, n_boot=2000)
            self.assertEqual(out["selected_lambda"], 1)
            self.assertEqual(out["candidates"]["1"]["orientation"], direction)
            self.assertEqual(out["candidates"]["1"]["epsilon_work"], [0., 0.])
            self.assertEqual(out["candidates"]["1"]["max_extra_drift"], 1.)
            for scale in ("0", "0.5", "1", "2"):
                self.assertGreater(out["by_scale"][scale]["candidates"]["1"]["gain_lower"], 0.)
            json.dumps(out, allow_nan=False)
            src["w"], tgt["w"] = 1 - src["w"], 1 - tgt["w"]

    def test_missing_size_support_and_source_direction_abstention(self):
        ref, src, tgt = self.fixture()
        src["size"] = np.ones_like(src["size"])
        out = select(ref, src, tgt, seed=11, n_boot=2000)
        self.assertEqual(out["candidates"]["1"]["epsilon_work"], [None, None])
        self.assertEqual(out["by_scale"]["0"]["selected_lambda"], 1)
        self.assertEqual(out["selected_lambda"], 0)
        src["w"][:] = .5
        out = select(ref, src, tgt, seed=11, n_boot=2000)
        self.assertFalse(out["candidates"]["1"]["direction_supported"])
        self.assertEqual(out["by_scale"]["0"]["selected_lambda"], 0)

    def test_missing_source_cell_and_target_side(self):
        ref, src, tgt = self.fixture()
        src["y"] = np.where(src["s"] < 0, 0, src["y"])
        tgt["s"] = tgt["t"]
        out = select(ref, src, tgt, seed=33, n_boot=2000)
        alt = out["candidates"]["1"]
        self.assertIsNone(alt["max_extra_drift"])
        self.assertIn("source_exchange_class_sparse", alt["base_reasons"])
        self.assertIn("target_exchange_sparse", alt["base_reasons"])
        self.assertEqual(alt["target_ci"]["J"], [-1, 1])
        for sensitivity in out["by_scale"].values():
            self.assertEqual(sensitivity["selected_lambda"], 0)
        json.dumps(out, allow_nan=False)

    def test_positive_work_drift_sensitivity_scales_the_class_bounds(self):
        ref, src, tgt = self.fixture()
        src["w"] = .1 + .6 * src["y"] + (src["s"] < 0) * src["size"] * (.1 + .1 * src["y"])
        out = select(ref, src, tgt, seed=42, n_boot=2000)
        candidate = out["candidates"]["1"]
        np.testing.assert_allclose(candidate["epsilon_work"], [.1, .2], atol=1e-12)
        previous = None
        for key in ("0", "0.5", "1", "2"):
            row = out["by_scale"][key]["candidates"]["1"]
            np.testing.assert_allclose(row["D"], np.array(candidate["D_source_plus"]) + float(key) * np.array([.1, .2]))
            if previous is not None:
                self.assertLess(row["gain_lower"], previous)
            previous = row["gain_lower"]

    def test_bootstrap_pairs_both_candidates_on_identical_graph_resamples(self):
        from selector import _bootstrap
        n = 75
        idx = np.arange(n)
        exchange = np.sin(idx).round().astype(int)
        shared = {"ids": idx, "0.5": exchange, "1": exchange.copy(), "w": (idx % 11) / 11}
        for data in (shared, dict(shared, y=idx % 2)):
            result = _bootstrap(data, np.random.default_rng(21), 2000)
            for key in result["0.5"]:
                np.testing.assert_array_equal(result["0.5"][key], result["1"][key])

    def test_reject_target_labels_duplicate_graph_and_cross_role_overlap(self):
        ref, src, tgt = self.fixture()
        with self.assertRaises(ValueError):
            select(ref, src, dict(tgt, y=src["y"]))
        with self.assertRaises(ValueError):
            select(ref, src, dict(tgt, ids=src["ids"]))
        bad_ids = tgt["ids"].copy()
        bad_ids[0] = 1
        with self.assertRaises(ValueError):
            select(ref, src, dict(tgt, ids=bad_ids))
        bad_ids[0] = bad_ids[1]
        with self.assertRaises(ValueError):
            select(ref, src, dict(tgt, ids=bad_ids))


if __name__ == "__main__":
    unittest.main(verbosity=2)
