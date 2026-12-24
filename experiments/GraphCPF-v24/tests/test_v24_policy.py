"""Synthetic CPU fixtures for PROTOCOL A1–A6. Run on the approved Linux host."""

import unittest
from unittest.mock import patch

import numpy as np

import v24_policy as policy
import v24_transport as ot


def scores(n):
    f = np.full((n, 7), -1.)
    f[:, 1] = 1.
    return f


def fixture(fs=None, ft=None, ys=None):
    fs = scores(5) if fs is None else fs
    ft = scores(4) if ft is None else ft
    ys = np.ones(len(fs)) if ys is None else ys
    rng = np.random.default_rng(17)
    return dict(fs={r: fs.copy() for r in (.125, .25, .5)},
                ft={r: ft.copy() for r in (.125, .25, .5)}, ys=ys,
                hs=rng.standard_normal((len(fs), 384)), ht=rng.standard_normal((len(ft), 384)))


def engine(**kw):
    return policy.PolicyEngine([fixture(**kw), fixture(**kw)], 3405)


def action(result, k=1, g=0):
    return next(a for a in result["folds"][0]["actions"] if (a["k"], a["g"]) == (k, g))


class TransportTests(unittest.TestCase):
    def test_proposal_examples(self):
        cases = [([.8, .2], [.2, .8], [[0, 1], [1, 0]], 0, [-.300, .600, .578]),
                 ([.5, .5], [.5, .5], [[0, .18], [.05, .08]], 1, [-.381, .175, -.217])]
        for a, b, cost, j, expected in cases:
            for key, truth in zip(("S21", "S20", "S01"), expected):
                with self.subTest(key=key, j=j):
                    plan = ot.solve(key, cost, a, b)
                    value = (plan.real[j] @ [.6, -.6] - plan.null[j]) / a[j]
                    self.assertLessEqual(abs(value - truth), .00051)
                    self.assertGreater(value * truth, 0)
                    self.assertLessEqual(plan.cost["max_residual"], 1e-9)
                    self.assertLessEqual(plan.cost["max_hard_error"], 1e-9)
        a, b = [.8, .2], [.2, .8]
        for key in ("S21", "S22", "S01"):
            cheap = ot.solve(key, [[0, 1], [1, 0]], a, b)
            costly = ot.solve(key, [[2, 3], [1, 0]], a, b)
            if key == "S01":
                self.assertAlmostEqual(costly.null[0] / a[0], .999996, delta=1e-6)
            else:
                np.testing.assert_allclose(cheap.real, costly.real, atol=1e-8, rtol=0)

    def test_balanced_stress_and_margins(self):
        c = np.array([[0, 1], [.81, .01]])
        off = .5 / (1 + np.exp(18))
        p = ot.solve("S21", c, [.5, .5], [.5, .5])
        np.testing.assert_allclose(p.real, [[.5 - off, off], [off, .5 - off]], atol=1e-9, rtol=0)
        self.assertLessEqual(p.cost["max_residual"], 1e-9)
        self.assertLessEqual(p.cost["max_hard_error"], 1e-9)
        # Independently exercise refinement without assuming the native trigger.
        q, res, err, steps, trials = ot._refine(-c / .05, np.zeros(2), np.ones(2) / 2, np.ones(2) / 2)
        self.assertTrue(0 < steps <= 100 and trials >= steps)
        self.assertLessEqual(max(res, err), 1e-9)
        np.testing.assert_allclose(q, p.real, atol=1e-9, rtol=0)

    def test_analytic_prior_and_empty_cases(self):
        cost = np.array([[0., .1], [1000., 2000.]])
        a, b = np.array([.75, .25]), np.array([.3, .7])
        prior = np.r_[b / 2, .5]
        expected = np.exp(-np.column_stack([cost, [.5, .5]]) / .05) * prior
        expected *= (a / expected.sum(1))[:, None]
        for key in ("S01", "S20"):
            p = ot.solve(key, cost, a, b, rho=0)
            np.testing.assert_allclose(np.column_stack([p.real, p.null]), expected, atol=1e-13)
            self.assertEqual(p.cost["iterations"], 1)
        for key in ("S01", "S20", "S21", "S22", "S23", "S24"):
            for shape in ((0, 5), (0, 0), (2, 0)):
                p = ot.action_plan(key, np.zeros(shape), 5)
                self.assertEqual(p.real.shape, shape)
                self.assertEqual(p.cost["skipped"], 1)
                np.testing.assert_array_equal(p.null, np.full(shape[0], .2))

    def test_projection_reverse_and_two_sided(self):
        real, null, deficit, excess = ot.project([[.4], [1.6], [0]], [.2, .4, 0], [1, 1, 1])
        np.testing.assert_allclose(real[:, 0], [.4, .8, 0])
        np.testing.assert_allclose(null, [.6, .2, 1])
        self.assertAlmostEqual(deficit, 1.4)
        self.assertAlmostEqual(excess, 1.)
        c = np.array([[.1, .7, .2], [1.3, .3, .6]])
        fwd = ot.action_plan("S01", c, 4)
        for key in ("S21", "S22", "S23", "S24"):
            p = ot.action_plan(key, c, 4, forward=fwd)
            np.testing.assert_allclose(p.real.sum(1) + p.null, [.25, .25], rtol=1e-9)
            if key in ("S21", "S22"):
                self.assertFalse(p.null.any())
            if key == "S21":
                np.testing.assert_allclose(p.real.sum(0), np.full(3, 1 / 6), rtol=1e-9)
            if key == "S24":
                rev = ot.solve("S01", c.T, np.full(3, 1 / 6), [.25, .25])
                p0, d0, _, _ = ot.project(rev.real.T, [0, 0], [.25, .25])
                np.testing.assert_array_equal(p.real, (fwd.real + p0) / 2)
                np.testing.assert_array_equal(p.null, (fwd.null + d0) / 2)

    def test_feature_controls(self):
        logits = np.array([np.log([.1, .15]), [-10000., -10000.]])
        b = ot.barycentres(logits, np.array([[0.], [5.]]), np.array([0., 1.]))
        np.testing.assert_allclose(b["w"], [.5, 0.])
        np.testing.assert_allclose(b["y"], [.6, 0.])
        np.testing.assert_allclose(b["h"][:, 0], [3., 0.])
        hs, ht = np.array([[0.], [5.]]), np.array([[2.], [3.]])
        a = policy.feature_aux("S26", hs, ht, None, None)
        self.assertNotIn("y", a)
        self.assertEqual(a["scale"], 25.)
        z = policy.feature_aux("S25", hs, ht, [0, 1], [.8, -.8])
        np.testing.assert_allclose(z["h"][:, 0], z["y"] * 5)
        self.assertFalse(np.allclose(z["w"], a["w"]))
        for result in (z, a):
            self.assertTrue(((result["w"] >= 0) & (result["w"] <= 1)).all())
            self.assertLessEqual(result["cost"]["max_residual"], 1e-9)

    def test_fail_closed(self):
        for bad in (np.nan, np.inf, -1.):
            with self.assertRaises(ValueError):
                ot.solve("S01", [[bad]], [1], [1])
        with self.assertRaises(ValueError):
            ot.project([[-.1]], [.2], [.1])
        with patch.object(ot, "_STEPS", 1), self.assertRaises(ArithmeticError):
            ot.solve("S01", [[.1, .3]], [1], [.5, .5])
        with self.assertRaises(ArithmeticError):
            policy._evidence(np.array([.5]), .1, .75, np.array([.5]), False)


class PolicyTests(unittest.TestCase):
    def test_two_fold_plans_before_heldout_labels(self):
        original = policy._events
        calls = []

        def solve(*args, **kwargs):
            result = original(*args, **kwargs)
            calls.append(True)
            return result

        class Labels:
            def __array__(self, dtype=None, copy=None):
                if len(calls) != 2:
                    raise AssertionError("labels used before both plans")
                return np.ones(5, dtype=dtype)

        with patch.object(policy, "_events", solve):
            yes = engine(ys=Labels()).evaluate("S01")
        no = engine(ys=np.zeros(5)).evaluate("S01")
        for f, g in zip(yes["folds"], no["folds"]):
            np.testing.assert_array_equal(f["matched"], g["matched"])
            self.assertEqual(f["rms"], g["rms"])
            self.assertEqual(f["distance_scale"], g["distance_scale"])
        self.assertTrue(yes["w"].all())
        self.assertFalse(no["w"].any())

    def test_groups_zeros_threshold_and_deduction(self):
        f = scores(2)
        f[0, 1] = 0.
        f[0, 3] = -2.
        f[1, 5] = -4.
        np.testing.assert_array_equal(policy._groups(f), [0, 2])
        self.assertEqual(policy._changes(f)[0, 1], 1)
        _, scale, _ = policy._geometry(scores(5), f)
        self.assertEqual(scale, 1.)
        w = np.ones(5) / 5
        for positive in (3, 4):
            e = policy._evidence(w, 0., 1., np.where(np.arange(5) < positive, w, -w), False)
            self.assertAlmostEqual(e["H"], .6)
            self.assertAlmostEqual(e["S"], 2 * (positive - 1) / 5 - 1)
            self.assertEqual(e["S"] > 0, positive == 4)
            result = engine(ys=(np.arange(5) < positive)).evaluate("S01")
            self.assertEqual(result["w"].any(), positive == 4)
        tied = [dict(k=i, F=float(i > 0), score=s) for i, s in enumerate((0., 1e-12, 1e-12))]
        self.assertEqual(policy._rank(tied), 0)
        self.assertEqual(policy._rank(tied, force=True), 1)
        one = engine(fs=scores(1), ys=np.ones(1)).evaluate("S01")
        self.assertLess(action(one)["S"], 0.)
        self.assertFalse(one["w"].any())

    def test_sign_reversal_and_label_transfer(self):
        # Opposite 9:1 and 1:9 mixtures, with identical class-one outcomes.
        fs, ft = scores(10), scores(10)
        fs[-1] *= -1
        ft[:9] *= -1
        e = engine(fs=fs, ft=ft)
        main, label = e.evaluate("S01"), e.evaluate("S15")
        a = action(main)
        self.assertAlmostEqual((a["B"] + a["U"]) / a["R"], .8)
        self.assertAlmostEqual((a["B_label"] + a["U"]) / a["R"], -.8)
        self.assertAlmostEqual(a["S_label"], action(label)["S"])
        self.assertEqual(label["cost"]["cached"], 12)
        self.assertAlmostEqual(a["B"] - a["B_label"], 2 * (a["Gs_mp"] + a["Gs_pm"]))
        same = engine()
        self.assertAlmostEqual(action(same.evaluate("S01"))["S"], action(same.evaluate("S15"))["S"])
        reverse = engine(ft=-scores(4))
        self.assertAlmostEqual(action(reverse.evaluate("S16"))["U"], 1.)
        mixed = scores(4)
        mixed[-1] *= -1
        b = action(engine(ft=mixed).evaluate("S15"))
        self.assertAlmostEqual(b["B"], .5 * b["R"] - b["U"])
        self.assertAlmostEqual(b["S"], b["B"] - 2 * (.5 * b["R"] / 5))

    def test_coverage_and_source_reuse(self):
        fs = scores(5)
        fs[:, 3] = -3.
        ft = fs[:4].copy()
        ft[2:, 3] = -3.001
        r = engine(fs=fs, ft=ft).evaluate("S01")
        f = r["folds"][0]
        self.assertEqual(f["group_sizes"], [2, 2, 0])
        self.assertTrue(f["proposal"].all())
        self.assertAlmostEqual(f["selected_neff"], 5.)
        self.assertAlmostEqual(f["selected_sum"] ** 2 / f["selected_sq"], 5.)
        # Individual null mass is not a second gate.
        ft = scores(10)
        ft[0] = [-100, 1000, -200, -200, -200, -200, -200]
        r = engine(ft=ft).evaluate("S01")
        self.assertGreater(r["folds"][0]["matched"][0, 1, 2] * len(ft), .999)
        self.assertEqual(r["w"][0], 1.)
        self.assertEqual(r["t"][0], 1000.)

    def test_head_breakpoints_and_randomization(self):
        match = policy._match_ray
        self.assertEqual(match(np.array([-1., -1.]), np.array([2., 2.]), 2), .5)
        self.assertEqual(match(np.array([-1., -1.]), np.array([2., 2.]), 1), 0.)
        self.assertEqual(match(np.array([0.]), np.array([-1.]), 1), 1.)
        self.assertEqual(match(np.array([1.]), np.array([0.]), 1), 0.)
        fs = scores(7)
        for k in range(1, 7):
            fs[:, k] = np.where(np.arange(len(fs)) < k, 1, -1)
        shuffled = engine(fs=fs).evaluate("S17")
        for fold in shuffled["folds"]:
            order = fold["source_order"]
            self.assertTrue(all(i != order[i] for i in range(1, 7)))
            self.assertEqual([s["I"] for s in fold["support"]], order)
            self.assertEqual(sorted(order), list(range(7)))
        f = fixture()
        f["ht"].fill(0)
        r = policy.PolicyEngine([f, f], 3405).evaluate("S12")
        self.assertEqual(r["folds"][0]["support"][1]["target_gap_pp"], -100.)

    def test_source_controls_and_shared_kernel(self):
        p = ot.action_plan("S19", np.zeros((1, 1)), 5)
        np.testing.assert_array_equal(p.real, [[0.]])
        self.assertEqual(p.null[0], .2)
        p = ot.action_plan("S19", np.zeros((3, 3)), 5)
        np.testing.assert_array_equal(p.real.diagonal(), np.zeros(3))
        self.assertTrue(np.all(p.real[~np.eye(3, dtype=bool)] > 0))
        e = engine()
        a, b = e.evaluate("S13"), e.evaluate("S14")
        self.assertEqual(b["cost"]["cached"], 12)
        self.assertEqual(action(a)["R"], action(b)["R"])
        self.assertEqual(action(a)["U"], action(b)["U"])
        for key in ("S18", "S19"):
            self.assertTrue(e.evaluate(key)["w"].all())
        ft = scores(4)
        ft[:, 3] = -5.
        self.assertFalse(engine(ft=ft).evaluate("S19")["w"].any())
        self.assertTrue(engine(ft=ft).evaluate("S18")["w"].all())

    def test_fusion_and_forced_empty(self):
        a = scores(4)
        b = scores(4)
        b[:, 1] = [2., 2., 5., -5.]
        b[-1, 0] = 1.
        folds = [dict(logits=a, proposal=np.array([False, True, True, True]),
                      selected=np.array([0, 1, 1, 1])),
                 dict(logits=b, proposal=np.array([False, False, True, True]),
                      selected=np.array([0, 0, 1, 1]))]
        out = policy._fuse(folds)
        np.testing.assert_array_equal(out["w"], [0., .5, 1., 0.])
        np.testing.assert_array_equal(out["t"], [0., 1., 3., 0.])
        np.testing.assert_array_equal(out["teacher"], [-1., 0., 3., 0.])
        e = engine(fs=-np.ones((5, 7)))
        self.assertEqual(action(e.evaluate("S01"))["S"], -1.)
        self.assertTrue(e.evaluate("S08")["w"].all())
        self.assertFalse(engine(ft=-np.ones((4, 7))).evaluate("S08")["w"].any())

    def test_catalog_and_grid_aliases(self):
        e = engine()
        core = {key: e.evaluate(key) for key in sorted(policy._CORE)}
        self.assertEqual(len(core), 19)
        self.assertEqual(len(policy._GRID), 108)
        for key, params in policy._GRID.items():
            r = e.evaluate(key, *params)
            self.assertEqual(r["teacher"].shape, (4,))
            if key in ("P049", "P055"):
                ref = core["S20" if key == "P049" else "S01"]
                for field in ("teacher", "w", "t"):
                    np.testing.assert_array_equal(r[field], ref[field])
                self.assertEqual(r["cost"]["cached"], 12)
        with self.assertRaises(ValueError):
            e.evaluate("P001")
        with self.assertRaises(ValueError):
            e.evaluate("S04")


if __name__ == "__main__":
    unittest.main()
