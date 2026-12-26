"""Synthetic-only checks of source supervision and label-free count selection."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v27_risk as v27
import v28_risk as risk
import v28_scan as scan


def features(seed, n=11):
    rng = np.random.default_rng(seed)
    p, j, m = rng.integers(-5, 6, size=(3, n))/4.
    return dict(p=p, j=j, m=m, g=rng.normal(size=n), o=rng.random(n),
                a=rng.normal(size=n), r_S=-.3, r_raw={48: -.46, 96: 1.3, 192: .8},
                events={48: 4, 96: 4, 192: 4}, bf2={48: .1, 96: .1, 192: .1})


def episodes(seed=0):
    pairs = []
    for i in range(5):
        pair = [(risk.freeze_episode(features(seed+i)), np.arange(11) % 2)]
        if i != 1:
            # A hidden half with a single class is still a valid direction.
            pair.append((risk.freeze_episode(features(seed+10+i, 8)), np.ones(8)))
        pairs.append(pair)
    return pairs


def brute_moments(ep, y, c):
    f, p, j, m = ep.scores[:4]
    q = np.column_stack((p, j, m, ep.g, ep.o**c*f, 2.*y-1.))
    n = len(q)
    terms = []
    for z in (f, p, j, m, (p+m)/2, (j+m)/2, (f+m)/2):
        decisions = [np.zeros(n)] + [(z >= tau).astype(float) for tau in np.unique(z)]
        delta = np.stack(decisions) - (f >= 0)
        normalizer = n*np.maximum(1., np.abs(delta).sum(1))
        actions = delta @ q
        terms.append(actions.T @ (actions/normalizer[:, None])/len(decisions))
    return np.stack((q.T @ q/n, np.mean(terms, axis=0)))


def fractional(z, k):
    """Assign identical fractional membership to every element in a cut tie."""
    if k == 0:
        return np.zeros(len(z))
    cutoff = np.sort(z)[-k]
    higher, equal = z > cutoff, z == cutoff
    return higher + equal*((k-higher.sum())/equal.sum())


def brute_choice(data, beta, combo, prefix, deployment, anchor):
    _, b, c, cap, rho, _, _, scale, _, q = combo
    p, j, m, g = (data[key] for key in ("p", "j", "m", "g"))
    o = data["o"]**c
    x = np.column_stack((p, j, m, scale*g, o*((p+j)/2)))
    raw = data["r_raw"][cap]
    endpoints = np.clip([raw, (1-rho)*raw + rho*data["r_S"]], -1, 1)
    evidence = (1-o.mean())**b*(1-o)*np.clip(x @ beta, -1, 1) + endpoints[:, None]*o
    d0 = fractional(prefix, anchor)
    values = {}
    for tau in np.unique(deployment)[::-1]:
        k = int((deployment >= tau).sum())
        if round(q*100)*len(p) <= 100*k <= (100-round(q*100))*len(p):
            values[k] = np.min(evidence @ (fractional(prefix, k)-d0))/len(p)
    if values and max(values.values()) > 1e-8:
        return max(values, key=values.get)
    return anchor if anchor in values else -1


class SourceFits(unittest.TestCase):
    def test_quadratic_and_split_weights(self):
        pairs = episodes()
        bundle = risk.fit(pairs, full=True)
        self.assertEqual(bundle["diagnostics"]["fits"], 216)
        self.assertEqual(bundle["diagnostics"]["bridge"], 1)
        self.assertEqual(bundle["diagnostics"]["sides"], [2, 1, 2, 2, 2])
        for c in (.5, 1., 2.):
            forms = []
            for pair in pairs:
                terms = []
                for ep, y in pair:
                    m = brute_moments(ep, y, c)
                    np.testing.assert_allclose(risk._moments(ep, 2.*y-1., c), m, atol=1e-14)
                    terms.append(m)
                forms.append(np.mean(terms, axis=0))
            for i, (power, alpha, ridge, scale, length) in enumerate(risk.FITS):
                if c != power:
                    continue
                point, sets = np.mean(forms[:length], axis=0)
                factor = np.diag([1., 1., 1., scale, 1., 1.])
                mat = factor @ ((1-alpha)*point+alpha*sets) @ factor
                expected = np.linalg.solve(mat[:5, :5] + ridge*np.eye(5),
                                           mat[:5, 5] + ridge*risk.BETA0)
                np.testing.assert_allclose(bundle["beta"][i], expected, atol=1e-11)
        single = risk.fit(pairs)
        np.testing.assert_array_equal(single["beta"][0], bundle["beta"][risk.MAIN_FIT])
        old = v27.fit(pairs, None, full=False)
        np.testing.assert_array_equal(bundle["bridge"], old["mix"])

    def test_frozen_before_labels_and_event_independence(self):
        pairs = episodes()
        ep, _ = pairs[0][0]
        with self.assertRaises(ValueError):
            ep.scores[0, 0] = 5
        first = risk.fit(pairs)
        for pair in pairs:
            for hidden, _ in pair:
                hidden.raw[96] = -8.  # Half-source event shifts belong only to A05.
        np.testing.assert_array_equal(first["beta"], risk.fit(pairs)["beta"])
        pairs[0][0] = (ep, np.zeros(len(ep.o)))
        self.assertFalse(np.array_equal(first["beta"], risk.fit(pairs)["beta"]))
        pairs[0][0] = (ep, np.full(len(ep.o), 2))
        with self.assertRaises(ValueError):
            risk.fit(pairs)

    def test_skipped_splits_keep_their_slots(self):
        pairs = episodes()
        pairs[0] = []
        bundle = risk.fit(pairs, full=True)
        self.assertEqual(bundle["diagnostics"]["skipped"], 108)
        np.testing.assert_array_equal(bundle["valid"], [cfg[-1] == 5 for cfg in risk.FITS])
        pairs[2:4] = [[], []]
        bundle = risk.fit(pairs)
        target = features(3)
        target.update(p=np.arange(11)-5., j=np.arange(11)-5., m=np.arange(11)-5.)
        block = risk.select(target, {"R0": bundle}, "S000")
        self.assertEqual(block["fallback"][-2:].tolist(), [1, 1])
        self.assertEqual(block["rank_ref"][-2:].tolist(), [0, 0])
        self.assertEqual(block["k"][-2:].tolist(), [block["k"][0]]*2)
        self.assertEqual(block["fallback"][2], 0)


class BlindSelection(unittest.TestCase):
    def test_ties_and_anchor_interpolate_at_both_ends(self):
        z = np.array([1., 0., 0., 1., -1.])
        values = np.array([[1., 2., 3., 4., 5.], [3., 0., -1., 2., 2.]])
        for anchor in range(len(z)+1):
            expected = np.column_stack([values @ (fractional(z, k)-fractional(z, anchor))/len(z)
                                        for k in range(len(z)+1)])
            actual = scan.relative_prefix(scan.Head(z).rank, values, anchor)
            np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_epsilon_ties_empty_and_adjacent(self):
        z = np.array([4., 3., 2., 1.])
        head = scan.Head(z)
        def choose(curve, anchor=2, deploy=head):
            return scan.scan(deploy, anchor, (np.array([curve]), np.zeros((1, 5))),
                             [1.], [True], [5]).item()
        self.assertEqual(choose([0., 1e-8, 0., 0., 0.]), 2)
        self.assertEqual(choose([0., .25, 0., .25, 0.]), 1)
        self.assertEqual(choose([0.]*5, 4), -1)
        self.assertEqual(choose([0.]*5, 2, scan.Head(np.ones(4))), -1)
        self.assertEqual(choose([0.]*5, 2, scan.Head(np.array([4., 3., 3., 1.]))), -1)
        high = np.nextafter(1., 2.)
        self.assertEqual(scan.Head(np.array([1., high])).threshold[1], high)

    def test_scenario_minimum_after_anchor_subtraction(self):
        data = features(8)
        self.assertAlmostEqual(risk._endpoints(data, False)[0, 1], .5)
        head = scan.Head(np.array([4., 3., 2., 1.]))
        local = np.zeros((1, 4))
        curves = scan.gains(head, 2, local, np.ones(4), np.array([[-.4, .2]]))
        # To the left, the larger eta gives the smaller relative gain.
        np.testing.assert_allclose(curves[1], [[-.1, -.05, 0., -.1, -.2]])

    def test_full_layout_and_enumerated_counts(self):
        data = features(73, 23)
        bundles = {r: risk.fit(episodes(13*i), full=True, bridge=i == 0)
                   for i, r in enumerate(risk.REPEATS)}
        h = np.random.default_rng(74).normal(size=23)
        block = risk.select(data, bundles, strong=h)
        scores = block["scores"]
        self.assertEqual(scores.shape, (10, 23))
        self.assertEqual(block["k"].shape, (1169115,))
        n = 194400
        fixed = 10 + 6*n
        for key in risk.FIELDS:
            arr = block[key]
            for i, j in ((3, 10+102088), (4, 10+3*n+102088), (-3, fixed+1417),
                         (0, -5), (1, -4), (4, -2), (3, -1)):
                self.assertEqual(arr[i], arr[j])
            for rep in range(3):
                a = 10 + rep*n
                np.testing.assert_array_equal(arr[a:a+n//5], arr[a+3*n:a+3*n+n//5])
        small = risk.select(data, {"R0": risk.fit(episodes())}, "S001")
        for key in risk.FIELDS:
            np.testing.assert_array_equal(block[key][-5:], small[key])
        old = v27._Target(data, "S000")
        old.choose("old", bundles["R0"]["bridge"])
        old_ref, tau, k, fallback = old.rows["old"][:4]
        self.assertEqual(tuple(block[field][7] for field in risk.FIELDS),
                         (risk.BRIDGE[old_ref], tau, k, fallback))
        for row, ref in ((6, 0), (8, 2)):
            self.assertEqual(block["rank_ref"][row], ref)
            self.assertEqual(block["k"][row], block["k"][ref if block["fallback"][row] else 3])

        def check(i, result, ref, backup):
            chosen = backup if result < 0 else ref
            self.assertEqual(block["rank_ref"][i], chosen)
            self.assertEqual(block["fallback"][i], result < 0)
            self.assertEqual(block["k"][i], block["k"][backup] if result < 0 else result)
            self.assertEqual(block["k"][i], int((scores[chosen] >= block["threshold"][i]).sum()))

        axis_values = list(risk.AXES.values())
        shape = tuple(map(len, axis_values))
        ids = [0, 102088, n-1, *np.random.default_rng(77).integers(n, size=48)]
        for index in ids:
            indices = np.unravel_index(index, shape)
            combo = tuple(values[j] for values, j in zip(axis_values, indices))
            a, b, c, cap, rho, alpha, ridge, scale, length, q = combo
            ref = risk.DEPLOY[indices[0]]
            v = scores[ref]
            np.testing.assert_array_equal(v, (1-a)*scores[0]+a*data["m"])
            for rep, r in enumerate(risk.REPEATS):
                beta = bundles[r]["beta"][risk.FITS.index((c, alpha, ridge, scale, length))]
                for grid, prefix in enumerate((scores[0], v)):
                    k = brute_choice(data, beta, combo, prefix, v, block["k"][0])
                    check(10+(grid*3+rep)*n+index, k, ref, 0)
                if rep == 0 and index == 102088:
                    for row, own in ((5, 1), (9, 2)):
                        z = scores[own]
                        check(row, brute_choice(data, beta, combo, z, z, block["k"][own]), own, own)
            frow = np.ravel_multi_index(indices[:5]+indices[-1:], shape[:5]+shape[-1:])
            k = brute_choice(data, risk.BETA0, combo, scores[0], v, block["k"][0])
            check(fixed+frow, k, ref, 0)

    def test_all_tied_and_no_simulations(self):
        x = features(4, 5)
        x.update(p=np.ones(5), j=np.ones(5), m=-np.ones(5), o=np.ones(5))
        b = risk.fit([[] for _ in range(5)], full=True)
        block = risk.select(x, {r: b for r in risk.REPEATS}, strong=-np.ones(5))
        self.assertEqual(block["fallback"][:10].tolist(), [0]*3+[1]*7)
        self.assertEqual(block["k"][:10].tolist(), [5, 5, 0, 5, 5, 5, 5, 5, 0, 0])
        self.assertTrue(block["fallback"][10:-5].all())


if __name__ == "__main__":
    unittest.main()
