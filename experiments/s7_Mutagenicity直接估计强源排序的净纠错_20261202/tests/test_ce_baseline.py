"""Synthetic support, calibration, mixture identification and deployment checks."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ce_baseline import apply_ce, ce_equal_budget, ce_optimum, fit_ce


def fold(prefix, rows):
    ids = [f'{prefix}{i}' for i in range(len(rows))]
    s, t, w, y = np.asarray(rows, dtype=float).T
    return {'ids': ids, 's': s, 't': t, 'w': w}, y.astype(int)


def example():
    rows = []
    for sign in (1, -1):
        for y in (0, 1):
            rows += [(-sign * k, sign * k, 0.15 + y * 0.55, y) for k in range(1, 7)]
    for y in (0, 1):
        rows += [((2*y - 1) * 2, (2*y - 1) * 3, 0.3, y)] * 40
    src, sy = fold('S', rows)
    rows = []
    for sign in (1, -1):
        for i in range(1, 11):
            y = int(i > (2 if sign == 1 else 8))
            rows.append((-sign * 0.5 * i, sign * 0.25 * i, 0.15 + y * 0.55, y))
    rows.extend([(-1., -4., 0.99, 0)] * 10)
    tgt, ty = fold('A', rows)
    return src, sy, tgt, ty


def test_ce_reproduces_four_graph_counterexample():
    model = ce_optimum([-.2, -1.7, .4, 1.9], [2, 2, -2, -2], 0.)
    assert model['alpha'] == pytest.approx(.525, abs=1e-12)
    assert model['estimated_ce_change'] == pytest.approx(-.11662, abs=5e-6)


def test_weighted_source_moments_recover_relative_ce_without_target_labels():
    src, sy, tgt, ty = example()
    model = json.loads(json.dumps(fit_ce(src, sy, tgt)))
    assert model['status'] == 'estimated'
    s, t = tgt['s'], tgt['t']
    v = np.where((s > 0) != (t > 0), t - s, 0.)
    assert model['estimated_ev_y'] == pytest.approx(np.mean(v * ty), abs=1e-12)
    a, b = model['platt']['slope'], model['platt']['intercept']
    def ce(alpha):
        z = a * (s + alpha * v) + b
        return (np.logaddexp(0., z) - ty * z).mean()
    assert ce(model['alpha']) <= min(ce(x) for x in np.linspace(0., 1., 101)) + 1e-12
    assert model['estimated_ce_change'] == pytest.approx(ce(model['alpha']) - ce(0.))
    assert model['groups']['toward_one']['weighted_positive_rate'] > np.mean(ty[v > 0])


def test_disagreement_only_and_true_native_zero_and_one_endpoints():
    target = {'ids': ['3', '2', '4', '1'], 's': [-3., 0., 2., 8.], 't': [-1., 2., -2., 1.]}
    z, decision = apply_ce({'alpha': 0}, target)
    np.testing.assert_array_equal(z, target['s'])
    np.testing.assert_array_equal(decision, [0, 0, 1, 1])
    z, decision = apply_ce({'alpha': 1}, target)
    np.testing.assert_array_equal(z, [-3., 2., -2., 8.])
    np.testing.assert_array_equal(decision, [0, 1, 0, 1])
    budget = ce_equal_budget({'alpha': .5}, target)
    np.testing.assert_array_equal(budget, [0, 1, 0, 1])
    single = {k: [v[1]] for k, v in target.items()}
    assert apply_ce({'alpha': .5}, single)[0][0] == apply_ce({'alpha': .5}, target)[0][1]


def test_fail_closed_and_id_disjointness():
    src, y, tgt, _ = example()
    result = fit_ce(src, None, tgt, independent=False)
    assert result['alpha'] == 0. and result['status'] == 'unsupported'
    assert result['reasons'] == ['nonindependent_source_selection_fold']
    with pytest.raises(ValueError, match='overlap'):
        fit_ce(src, y, src)
    tgt['w'][:] = 1.
    result = fit_ce(src, y, tgt)
    assert result['alpha'] == 0. and result['status'] == 'unsupported'
    assert any('mixture_hull' in reason for reason in result['reasons'])
    src['w'][:] = .5
    tgt['w'][:] = .5
    result = fit_ce(src, y, tgt)
    assert any('indistinguishable' in reason for reason in result['reasons'])
    result = fit_ce(src, y, tgt, min_cell=7)
    assert any('sparse' in reason for reason in result['reasons'])
