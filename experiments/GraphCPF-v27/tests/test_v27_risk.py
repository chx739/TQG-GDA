"""Small synthetic enumerations. No real inputs, targets or score production."""

import csv
import json
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v27_risk as risk
import v27_scan as scan


def features(seed=4, n=9):
    rng = np.random.default_rng(seed)
    p, j, m = rng.integers(-4, 5, (3, n)) / 4.
    return dict(p=p, j=j, m=m, g=rng.normal(size=n), a=rng.normal(size=n),
                o=rng.integers(0, 5, n)/4., r_S=-.25,
                r_raw={48: -.2, 96: .9, 192: 2.},
                bf2={48: .3, 96: .5, 192: .6}, events={48: 28, 96: 53, 192: 56})


def simulations():
    rows = []
    for i in range(5):
        pair = [(features(i+1, 7), np.arange(7) % 2)]
        if i:
            pair.append((features(i+9, 8), np.ones(8)))
        rows.append(pair)
    return rows


def actions(score, endpoints=False, floor=5):
    """Explicit classifiers, built by comparing scores, not prefix sums."""
    n = len(score)
    if endpoints:
        yield np.zeros(n, dtype=bool)
    for cutoff in np.unique(score)[::-1]:
        d = score >= cutoff
        if endpoints or floor*n <= 100*d.sum() <= (100-floor)*n:
            yield d


def brute_moments(f, y):
    p, j, m, g, o = (f[k] for k in ("p", "j", "m", "g", "o"))
    f0 = .5*(p+j)
    a = (1-o[:, None]) * np.column_stack((p, j, m, g, o*f0))
    d = np.column_stack((a, 2*y-1-o*np.clip(f["r_raw"][96], -1., 1.)))
    n = len(d)
    q = []
    for w in scan.W:
        c = np.array(list(actions(w @ np.stack([p, j, m]), True)), float) - (f0 >= 0)
        norm = n*np.maximum(1, np.abs(c).sum(axis=1))
        q.append(c.T @ (c / norm[:, None]) / len(c))
    seven = np.mean(q[:7], axis=0)
    return np.stack((d.T @ d / n, d.T @ seven @ d, d.T @ np.diag(np.diag(seven)) @ d,
                     d.T @ np.mean(q, axis=0) @ d))


def brute_solve(episodes, alpha=.9, component=1):
    splits = [np.mean([brute_moments(f, y) for f, y in pair], axis=0)
              for pair in episodes if pair]
    point, dec = np.mean(splits, axis=0)[[0, component]]
    scale = np.diag([1, 1, 1, .4, 1, 1])
    p = scale @ ((1-alpha)*point + alpha*dec) @ scale
    return np.linalg.solve(p[:5, :5]+.002*np.eye(5), p[:5, 5]+.002*risk.BETA0)


class SourceRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = simulations()
        cls.bundle = risk.fit(cls.rows, cls.rows)
        cls.target = features(33, 23)
        cls.block = risk.select(cls.target, dict.fromkeys(risk.REPEATS, cls.bundle))

    def test_frozen_supervision_and_hidden_single_class(self):
        f = features()
        ep = risk.freeze_episode(f)
        before = ep.scores.copy()
        cuts = [r.cuts.copy() for r in ep.ranked]
        f["p"][:] = -222
        y = np.ones(len(ep.g))
        for hidden in (y, 1-y):
            got = risk.fit([[(ep, hidden)]]*5, None, full=False)
            self.assertIsNotNone(got["mix"])
            np.testing.assert_array_equal(ep.scores, before)
            for rank, k in zip(ep.ranked, cuts):
                np.testing.assert_array_equal(rank.cuts, k)
        with self.assertRaises(ValueError):
            ep.scores[0, 0] = 3.
        with self.assertRaises(ValueError):
            risk.fit([[(ep, y+1)]]*5, None)

    def test_full_quadratic_diagonal_and_all_legal_fit_actions(self):
        for f, y in (self.rows[0][0], self.rows[1][1], (features(0, 1), np.array([0]))):
            ep = risk.freeze_episode(f)
            got = risk._moments(ep, 2*y-1, extended=True)
            np.testing.assert_allclose(got, brute_moments(f, y), atol=2e-14)
            for z, rank in zip(ep.scores, ep.ranked):
                np.testing.assert_array_equal(rank.cuts, [d.sum() for d in actions(z, True)])

    def test_split_weights_fits_and_reuse(self):
        b = self.bundle
        for name, alpha, component in (("mix", .9, 1), ("point", 0, 1), ("pure", 1, 1),
                                       ("diagonal", .9, 2), ("wide", .9, 3)):
            np.testing.assert_allclose(b[name], brute_solve(self.rows, alpha, component), atol=2e-12)
        np.testing.assert_array_equal(b["structured"], b["mix"])
        for i, beta in enumerate(b["loo"]):
            np.testing.assert_allclose(beta, brute_solve(self.rows[:i]+self.rows[i+1:]), atol=2e-12)
        self.assertEqual(len(b["diagnostics"]["solves"]), 648 + 5 + 5)
        self.assertTrue(b["valid"].all())
        self.assertTrue(np.all(b["grid"][[a[4] == 0 for a in risk.G_FITS], 3] == 0))
        json.dumps(b["diagnostics"], allow_nan=False)
        small = risk.fit(self.rows, None, full=False)
        for name in ("mix", "point"):
            np.testing.assert_array_equal(b[name], small[name])
        small_block = risk.select(self.target, {"R0": small}, "S000")
        for i, head in enumerate(risk.HEADS):
            j = self.block["keys"].index(head)
            for field in risk.FIELDS:
                self.assertEqual(small_block[field][i], self.block[field][j])

    def test_logistic_gradient_and_fixed_validation_head(self):
        beta = self.bundle["logistic"]
        grad = .004 * (beta-risk.BETA0)
        z, labels = [], []
        for pair in self.rows:
            for f, y in pair:
                ep = risk.freeze_episode(f)
                a = risk._design(ep, ep.o, .4)
                t = 2*y-1
                w = 1./(5*len(pair)*len(y))
                grad += a.T @ (-w*t/(1+np.exp(t*(a @ beta+ep.o*.9))))
                z.append(ep.scores[:7])
                labels.extend(w*t)
        self.assertLessEqual(np.abs(grad).max(), 1.001e-8)
        pooled = np.hstack(z)
        base, best = pooled[0] >= 0, 0.
        expected = (0, 0., 1)
        for j, score in enumerate(pooled):
            values = [(np.dot(d.astype(float)-base, labels), d) for d in actions(score)]
            reward, d = max(values, key=lambda pair: pair[0])
            if reward > best+1e-8:
                best = reward
                expected = (j, (score[d].min()+score[~d].max())/2, 0)
        self.assertEqual(self.bundle["head"], expected)
        index = self.block["keys"].index("R0.A22")
        self.assertEqual(tuple(self.block[k][index] for k in ("rank_ref", "threshold", "fallback")),
                         expected)

    def test_grid_registry_and_aliases(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        for name, fit, widths in (("grid.csv", risk.G_FITS, (1, 7, 15)),
                                  ("grid_fixed.csv", risk.F_FITS, (1, 7, 15))):
            with (root / name).open(newline="", encoding="utf-8") as f:
                records = list(csv.reader(f))[1:]
            rules = product(fit, (0, .5, 1), (.01, .05, .1), widths)
            self.assertEqual(len(records), len(fit)*27)
            for row, (coeff, rho, q, w) in zip(records, rules):
                self.assertEqual(tuple(map(float, row[1:])), (*coeff, rho, q, w))
        b = self.block
        self.assertEqual(len(set(b["keys"])), 52809)
        self.assertEqual(len(b["aliases"]), 24)
        self.assertEqual(len(b["diag"]), 63)
        for a, c in b["aliases"].items():
            i, j = b["keys"].index(a), b["keys"].index(c)
            for field in risk.FIELDS:
                self.assertEqual(b[field][i].tobytes(), b[field][j].tobytes())
        self.assertEqual(risk.check_merge(b, b["scores"][:15]), 0.)
        bad = b["scores"][:15].copy()
        bad[0, 0] = -1. if bad[0, 0] >= 0 else 1.
        with self.assertRaises(ArithmeticError):
            risk.check_merge(b, bad)

    def test_missing_split_rules_and_forced_fallback(self):
        rows = [[], []] + self.rows[2:]
        b = risk.fit(rows, None)
        self.assertFalse(b["valid"][:324].any())
        self.assertTrue(b["valid"][324:].all())
        self.assertIsNone(b["loo"])
        bad = risk.fit([[], [], []]+self.rows[-2:], None)
        block = risk.select(self.target, {"R0": bad, "R1": b, "R2": b})
        self.assertTrue(np.all(block["fallback"][8:30] == 2))
        self.assertFalse(block["estimated"][8:30].any())
        self.assertTrue(block["estimated"][1:4].all())
        self.assertEqual(block["fallback"][block["keys"].index("R1.A21")], 2)
        self.assertEqual(block["fallback"][block["keys"].index("R1.G00000")], 2)
        self.assertTrue(block["estimated"][block["keys"].index("R1.G17495")])


class BlindSelection(unittest.TestCase):
    def test_all_ties_extreme_k_and_adjacent_floats(self):
        low, high = 1., np.nextafter(1., 2.)
        self.assertEqual(float(scan.midpoint(high, low)), high)
        for n in (1, 5, 21):
            f = features(4, n)
            for x in ("p", "j", "m"):
                f[x][:] = 0.
            t = risk._Target(f, "S000")
            t.choose("test", risk.BETA0, lock=True)
            self.assertEqual(t.rows["test"], (0, 0., n, 1, True, 0., 0., 0., 0))
            self.assertEqual(t.ranked[0].cuts.tolist(), [0, n])
        d = np.arange(8) < 4
        _, k, g, u, e = risk.prefix(np.arange(8.), np.ones(8), np.full(8, .7), d, 1, -1, True)
        self.assertEqual(k.tolist(), [4])
        self.assertEqual((g[0], u[0], e[0]), (0., 0., 0.))

    def test_exact_tolerance_duplicate_actions_and_within_direction(self):
        f = features(5, 2)
        f.update(p=np.array([-1., -2.]), j=np.array([-1., -4.]), o=np.zeros(2))
        for value, fb in ((2e-8, 1), (np.nextafter(2e-8, np.inf), 0)):
            f["m"] = np.array([value, 0.])
            t = risk._Target(f, "S000")
            t.choose("test", np.array([0., 0., 1., 0., 0.]))
            self.assertEqual(t.rows["test"][3], fb)
            self.assertEqual(t.rows["test"][0], 0)
            self.assertEqual(t.rows["test"][-1], 7)
        # Difference below EPS inside a direction still chooses its true maximum.
        f = features(4, 3)
        f.update(p=-np.arange(1., 4.), j=-np.arange(1., 4.),
                 m=np.array([1., 1e-9, -1.]), o=np.zeros(3))
        t = risk._Target(f, "S000")
        t.choose("test", np.array([0., 0., 1., 0., 0.]), refs=(0,))
        self.assertEqual(t.rows["test"][2], 2)

    def test_double_saturation_and_protection_reversal(self):
        f = features(7, 4)
        f.update(p=-np.arange(1., 5.), j=-np.arange(1., 5.), o=np.ones(4), r_S=-1.)
        for raw, r, sh in ((3., 1., 1.), (-1., -1., -1.), (.6, .6, -.2)):
            f["r_raw"][96] = raw
            t = risk._Target(f, "S000")
            self.assertEqual(t.r, r)
            self.assertAlmostEqual(t.shrunk, sh)
        t.choose("safe", risk.BETA0)
        t.choose("raw", risk.BETA0, r_sh=t.r)
        self.assertEqual(t.rows["safe"][3], 1)
        self.assertEqual(t.rows["raw"][2], 3)

    def test_all_candidate_projections_and_loo_penalty(self):
        f = features(3, 13)
        ep = risk.freeze_episode(f)
        d0 = ep.scores[0] >= 0
        s = np.random.default_rng(4).uniform(-1, 1, (5, len(d0)))
        for z in ep.scores:
            _, cuts, g, u, e = risk.prefix(z, s, ep.o, d0, .8, -.4)
            dense = np.array(list(actions(z)), float)
            c = dense - d0
            gains, exposure = c @ s.T / len(d0), c @ ep.o / len(d0)
            values = gains + np.minimum(0., -1.2*exposure[:, None])
            np.testing.assert_array_equal(cuts, dense.sum(axis=1))
            np.testing.assert_allclose(g, gains.mean(axis=1), atol=1e-15)
            np.testing.assert_allclose(e, exposure, atol=1e-15)
            np.testing.assert_allclose(u, values.mean(axis=1)-.5*values.std(axis=1, ddof=1), atol=1e-15)

    def test_batched_prefix_vs_exhaustive_27_rules(self):
        f = features(11, 21)
        ep = risk.freeze_episode(f)
        d0 = ep.scores[0] >= 0
        signals = np.random.default_rng(2).uniform(-1., 1., (3, len(d0)))
        coverage = np.stack([ep.o**power for power in risk.POWERS])
        delta = np.array([[0., -.29, -.5], [0., .2, .4], [0., -.1, -.7]])
        got = scan.scan_grid(ep.scores, ep.ranked, signals, coverage, np.arange(3),
                             delta, np.ones(3, bool))
        settings = product(range(3), range(3), (1, 5, 10), (1, 7, 15))
        for i, (b, r, q, width) in enumerate(settings):
            best, count, ref, chosen = 0., 0, 0, d0
            for j, z in enumerate(ep.scores[:width]):
                local = []
                for d in actions(z, floor=q):
                    c = d.astype(float)-d0
                    g, e = c @ signals[b] / len(c), c @ coverage[b] / len(c)
                    local.append((g+min(0., delta[b, r]*e), d))
                count += len(local)
                val, d = max(local, key=lambda row: row[0])
                if val > best + 1e-8:
                    best, ref, chosen = val, j, d
            self.assertEqual(got["candidates"][i], count)
            self.assertEqual(got["rank_ref"][i], ref)
            self.assertAlmostEqual(got["U"][i], best)
            np.testing.assert_array_equal(ep.scores[ref] >= got["threshold"][i], chosen)


if __name__ == "__main__":
    unittest.main()
