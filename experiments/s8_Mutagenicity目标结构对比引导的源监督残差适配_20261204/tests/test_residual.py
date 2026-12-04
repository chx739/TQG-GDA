from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit

import residual
from adapt import auxiliary_weights
from common import EXP, Unit, load, seed_for
from residual import (Objective, Standardizer, endpoint_weights, fit_source, fit_temperature, infer,
                      optimize, order_by, ranking, reference_values, temperature_objective)
from wl_geometry import Geometry

PLAN = load(EXP / 'configs/plan.json')


@pytest.fixture
def sample():
    rng = np.random.default_rng(11)
    z, base = rng.normal(size=(7, 5)), rng.normal(size=7)
    y = np.array([0., 1., 0., 1., 1., 0., 0.])
    pairs = np.array([[0, 1], [0, 2], [3, 6], [4, 5], [4, 6], [5, 6]])
    weights = np.array([.05, .08, .1, .03, .25, .03])
    return z, base, y, pairs, weights


def gradient_check(fun, x):
    delta = np.eye(len(x)) * 1e-5
    numeric_grad = np.asarray([(fun(x + dx)[0] - fun(x - dx)[0]) / 2e-5 for dx in delta])
    assert np.max(np.abs(numeric_grad - fun(x)[1])) < 1e-7


def test_gradient_for_source_temperature_and_auxiliaries(sample):
    z, base, y, pairs, weights = sample
    theta = np.arange(z.shape[1]) * .23
    source = Objective(z, base, y, .02)
    gradient_check(source, theta)
    gradient_check(replace(source, strength=1., pairs=pairs, pair_weights=weights), theta)
    gradient_check(replace(source, strength=1., node_weights=endpoint_weights(len(y), pairs, weights)), theta)
    gradient_check(lambda a: temperature_objective(a, base, y, 1e-4), np.array([1.19]))
    result = fit_temperature(base, y, PLAN['temperature'])
    assert result['alpha'] >= 1e-4 and result['converged']
    bound = fit_temperature(-np.ones(len(y)), np.ones(len(y)), PLAN['temperature'])
    assert bound['alpha'] == 1e-4 and bound['converged']


def test_pair_decomposition_and_matched_masses(sample):
    z, base, y, pairs, weights = sample
    mass = float(weights.sum())
    geometry = Geometry(list(range(len(y))), [], pairs, np.empty((0, 2), int), weights,
                        np.full(len(y), 2 * mass / len(y)), np.empty(0), dict(qbar=mass))
    args, _ = auxiliary_weights(y, geometry, Unit('B', 'node', 'P2', 3405), PLAN)
    theta = np.arange(z.shape[1]) * .14

    def loss(name):
        return Objective(z, base, y, .001, strength=1., **args[name])(theta)[2]

    residual = expit(base + z @ theta) - y
    i, j = pairs.T
    expected = loss('endpoint_brier') - 2 * np.dot(weights, residual[i] * residual[j])
    assert abs(loss('target_contrast') - expected) < 1e-12
    assert abs(loss('target_contrast') - loss('same_class_pair') - loss('diff_class_pair')) < 1e-12
    assert abs(args['uniform_pair']['pair_weights'].sum() - mass) < 1e-12
    assert abs(args['endpoint_brier']['node_weights'].sum() - 2 * mass) < 1e-12
    assert_array_equal(np.sort(args['permuted_weight_pair']['pair_weights']), np.sort(weights))
    with pytest.raises(ValueError, match='nonnegative'):
        Objective(z, base, y, .01, 1., pairs, -weights)


def test_permutation_is_seeded_per_unit(sample):
    _, _, y, _, _ = sample
    pairs = np.array(list(combinations(range(len(y)), 2)))
    w = np.arange(1, len(pairs) + 1, dtype=float)
    w /= 2 * w.sum()
    geometry = Geometry(list(range(len(y))), [], pairs, np.empty((0, 2), int), w,
                        np.full(len(y), 2 * w.sum() / len(y)), np.empty(0), dict(qbar=w.sum()))
    permutations = set()
    for seed in PLAN['seeds']:
        unit = Unit('B', 'node', 'P2', seed)
        first, _ = auxiliary_weights(y, geometry, unit, PLAN)
        second, _ = auxiliary_weights(y, geometry, unit, PLAN)
        permuted = first['permuted_weight_pair']['pair_weights']
        salt = seed_for(PLAN['geometry']['permutation_salt'], *unit.group, unit.seed)
        assert_array_equal(permuted, np.random.default_rng(salt).permutation(w))
        assert_array_equal(permuted, second['permuted_weight_pair']['pair_weights'])
        assert_array_equal(np.sort(permuted), w)
        permutations.add(tuple(permuted))
    assert len(permutations) == len(PLAN['seeds'])


def test_strong_wolfe_full_state_and_determinism(sample):
    z, base, y, pairs, weights = sample
    obj = Objective(z, base, y, .1, 1., pairs, weights)
    initial = np.zeros(z.shape[1])
    cfg = PLAN['optimizer']
    theta, fit = optimize(obj, initial, cfg)
    same, repeat = optimize(obj, initial, cfg)
    assert_array_equal(theta, same)
    assert fit['steps'] == repeat['steps']
    assert_array_equal(fit['gradient'], obj(theta)[1])
    assert fit['nit'] > 0 and fit['converged'] and fit['grad_inf_norm'] < cfg['gtol']
    assert fit['obj_end'] < fit['obj_start'] and fit['history']
    for step in fit['steps']:
        assert step['obj_after'] <= step['obj_before'] + cfg['c1'] * step['step'] * step['derivative_before']
        assert abs(step['derivative_after']) <= cfg['c2'] * abs(step['derivative_before'])
    limited = {**cfg, 'maxiter': 1}
    _, capped = optimize(obj, initial, limited)
    assert capped['nit'] == 1 and capped['status'] == 'iteration_limit'


@pytest.mark.parametrize(('scale', 'initial'), [(1e-16, 1.), (1000., 1e-17)])
def test_tiny_curvature_is_excluded(monkeypatch, scale, initial):
    def quadratic(theta):
        return .5 * scale * (theta @ theta), scale * theta, 0.

    # The exact quadratic minimum passes the Wolfe checks with a tiny curvature pair.
    monkeypatch.setattr(residual, 'line_search', lambda *args, **kwargs: (1 / scale,))
    cfg = dict(PLAN['optimizer'], maxiter=1, gtol=1e-200)
    _, state = optimize(quadratic, [initial], cfg)
    assert state['nit'] == 1 and state['steps']
    assert state['history'] == []


@pytest.mark.parametrize('gine, cutoff', [([-1., -1., -1., -1.], 2.),
                                         ([1., 1., 1., 1.], -1.),
                                         ([1., 1., -1., -1.], .75)])
def test_zero_residual_reference_boundaries(gine, cutoff):
    ids = [10, 2, 3, 4]
    gine, wl = np.asarray(gine), np.array([2., 2., -4., -4.])
    reference = ranking.fit_reference(ids[:3], gine[:3], wl[:3])
    # Reference ranks of the two tied high graphs are 2/3 with three reference graphs.
    rank, action, t0 = reference_values(reference, ids, gine, wl)
    assert t0 == (2 / 3 if cutoff == .75 else cutoff)
    z = np.arange(8).reshape(4, 2)
    score, pred = infer(np.zeros(2), z, 2.63, rank, t0, action)
    assert_array_equal(pred, ranking.predict(reference, ids, gine, wl, .5)[1])
    assert_array_equal(order_by(ids, score, rank=rank, gine=gine), order_by(ids, rank, gine=gine))
    if cutoff == .75:
        assert_array_equal(score[:2], [0., 0.])
        # Rebuild with just one positive reference and an equal-score unseen graph.
        tied = ranking.fit_reference([10, 3], [1., -1.], [2., -4.])
        r, b, t = reference_values(tied, [11, 2], np.ones(2), np.full(2, 2.))
        _, pred = infer(np.zeros(2), z[:2], 1., r, t, b)
        assert_array_equal(pred, [0, 1])


def test_only_source_standardization_and_rho_tie():
    source = np.array([[4., 4., 0.], [6., 4., 1e-10], [8., 4., 0.]])
    fitted = Standardizer.fit(source)
    assert_array_equal(fitted.kept, [True, False, False])
    assert_array_equal(fitted.mean, source.mean(axis=0))
    assert_allclose(fitted.std, source.std(ddof=0, axis=0), rtol=0, atol=0)
    for other in (0., 1e15):
        target = np.full((3, 3), other)
        scaled = fitted.transform(np.vstack([source, target]))
        assert_allclose(scaled[:3].mean(axis=0), [0])
        assert_allclose(scaled[:3].std(axis=0), [1])
    z, y = np.zeros((3, 0)), np.array([0., 1., 0.])
    best, _ = fit_source(z, np.zeros(3), y, z, np.zeros(3), y, PLAN)
    assert best['rho'] == max(PLAN['rho_grid'])
