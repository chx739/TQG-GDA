from pathlib import Path
import subprocess

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from s8b_assets import EXP_B
from s8b_features import pool_nodes
from s8b_pairs import hard_assignment, pair_gradients, scan_weights, sharpness_specs
from s8b_probes import fit_alignment, fit_logit
from common import TORCH_PYTHON, load
from residual import Objective

PLAN = load(EXP_B / 'configs/plan.json')


def test_source_classifier_and_pooling_parity(tmp_path):
    subprocess.run([TORCH_PYTHON, '-B', str(Path(__file__).with_name('pooling_fixture.py'))],
                   cwd=tmp_path, check=True)


def test_copy_invariance_and_exact_numpy_quantile():
    rng = np.random.default_rng(41)
    nodes = rng.normal(size=(32, 64))
    nodes[24:] = 4.
    original = pool_nodes(nodes)
    copied = pool_nodes(np.repeat(nodes, 5, axis=0))
    assert_array_equal(copied['q90'], original['q90'])
    assert_allclose(copied['mean_std'], original['mean_std'], atol=1e-14, rtol=0)
    assert_allclose(copied['sum'], original['sum'] * 5, atol=1e-13, rtol=0)
    assert_allclose(copied['logsumexp'], original['logsumexp'] + np.log(5), atol=1e-14, rtol=0)
    gap = np.array([[0.], [1.]])
    out = pool_nodes(np.repeat(gap, 5, axis=0))
    assert_array_equal(pool_nodes(gap)['q90'], np.quantile(gap, .9, axis=0))
    assert_array_equal(out['q90'], np.quantile(np.repeat(gap, 5, axis=0), .9, axis=0))
    assert not np.array_equal(pool_nodes(gap)['q90'], out['q90'])


def test_alignment_uses_source_and_a_only_and_regularized_coral():
    cfg = PLAN['align']
    rng = np.random.default_rng(83)
    s = rng.normal(size=(120, 5)) * np.arange(1, 6) + 1
    a = rng.normal(size=(75, 5)) @ rng.normal(size=(5, 5)) - 2
    held = rng.normal(size=(20, 5))
    other_held = 100 * held + 533
    stacks = [np.vstack((s, a, x)) for x in (held, other_held)]
    fitted = [fit_alignment(x[:len(s)], x[len(s):len(s)+len(a)], cfg) for x in stacks]
    for key in vars(fitted[0]):
        assert_array_equal(getattr(fitted[0], key), getattr(fitted[1], key))

    result = fitted[0]
    assert_allclose(result.center(a).mean(axis=0), s.mean(axis=0), atol=1e-13, rtol=0)
    assert_allclose(result.zscore(a).mean(axis=0), s.mean(axis=0), atol=1e-13, rtol=0)
    assert_allclose(result.zscore(a).std(axis=0), s.std(axis=0), atol=1e-13, rtol=0)
    assert_allclose(result.whiten_color(a).mean(axis=0), s.mean(axis=0), atol=1e-13, rtol=0)
    ridge = cfg['coral_epsilon'] * np.eye(s.shape[1])
    target_cov = np.cov(result.whiten_color(a), rowvar=False)
    transformed_regularization = result.coral.T @ ridge @ result.coral
    assert_allclose(target_cov + transformed_regularization, np.cov(s, rowvar=False) + ridge,
                    atol=1e-10, rtol=0)


def test_sharpness_ess_mass_boundary_ties_and_underflow():
    rng = np.random.default_rng(501)
    distance = rng.uniform(.1, 2., size=(30, 20))
    specs = sharpness_specs(PLAN)
    s8_mass = np.exp(-distance.min(axis=0) / .4).mean()
    scans = scan_weights(30, 20, lambda block: distance[:, block], .2, s8_mass, specs, 7)
    ess = [scans[name]['col_ess_fraction'] for name, _, k in specs if k is None]
    assert all(a > b for a, b in zip(ess, ess[1:]))
    assert scans['hard_top1']['col_ess_fraction'] == 1 / len(distance)
    assert_allclose(hard_assignment(np.array([[0.], [1.], [1.], [2.]]), 2)[:, 0], [.5, .25, .25, 0.])
    for row in scans.values():
        assert abs(row['matched_mass'].sum() - s8_mass) < 1e-12
        assert abs(row['raw_mass'].sum() - row['qbar']) < 1e-12
    roll = scan_weights(30, 20, lambda block: 1000. + distance[:, block], .2, s8_mass, specs, 7)
    assert_array_equal(roll['gamma_0.01']['raw_mass'], 0.)
    assert abs(roll['gamma_0.01']['matched_mass'].sum() - s8_mass) < 1e-12


def test_single_pair_analytic_gradient_and_exact_sum():
    rng = np.random.default_rng(22)
    z, base, theta = rng.normal(size=(9, 6)), rng.normal(size=9), rng.normal(size=6)
    pairs = np.array([[0, 4], [1, 3], [1, 8], [3, 5], [8, 6]])
    y = np.arange(len(z)) % 2
    w = rng.uniform(size=len(pairs))
    gradients = pair_gradients(z, base, y, theta, pairs)
    none = Objective(z, base, y, .1)
    weighted = Objective(z, base, y, .1, 1., pairs=pairs, pair_weights=w)
    assert_allclose(w @ gradients, weighted(theta)[1] - none(theta)[1], atol=1e-11, rtol=0)
    for i in range(len(pairs)):
        obj = Objective(z, base, y, .1, 1., pairs=pairs[i:i+1], pair_weights=np.ones(1))
        bump = np.eye(len(theta)) * 1e-5
        finite = [(obj(theta + d)[2] - obj(theta - d)[2]) / 2e-5 for d in bump]
        assert_allclose(gradients[i], finite, atol=1e-7, rtol=0)


def test_analytic_logit_uses_no_intercept_penalty():
    from scipy.special import logit

    optimizer = dict(maxiter=100, gtol=1e-10, history_size=10, c1=1e-4, c2=.9, line_search_maxiter=30)
    y = np.array([0., 1., 1., 1., 0.])
    x = np.empty((len(y), 0))
    for rho in (.01, 1000.):
        _, bias, state = fit_logit(x, np.zeros(len(y)), y, rho, True, optimizer)
        assert state['converged']
        assert abs(bias - logit(y.mean())) < 1e-8
