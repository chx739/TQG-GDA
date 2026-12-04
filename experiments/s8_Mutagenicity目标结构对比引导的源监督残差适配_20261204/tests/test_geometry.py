from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from adapt import auxiliary_weights
from common import EXP, Unit, load
from residual import Objective, optimize
from wl_geometry import (build_geometry, graph_distance, local_pairs, pair_bandwidth, pair_distance,
                         positive_neighbors, transfer_weights, wl_features)

PLAN = load(EXP / 'configs/plan.json')


def record(atom, bond):
    return np.asarray(atom), np.array([[0, 1]]), np.asarray([bond]), None


def test_raw_attribute_wl_vocabulary_and_distances():
    graphs = {2: record([0, 1], 0), 11: record([0, 1], 1), 5: record([0, 13], 2), 20: record([0, 1], 2)}
    phi, vocab, overlap = wl_features([2, 11], [5, 20], graphs)
    shuffled, other, _ = wl_features([11, 2], [20, 5], graphs)
    assert vocab == other
    assert phi.dtype == np.float64
    assert_array_equal(phi.toarray(), shuffled[[1, 0, 3, 2]].toarray())
    assert_allclose(np.linalg.norm(phi.toarray(), axis=1), 1., atol=1e-12, rtol=0)
    assert overlap[0]['target_only_colors'] == 1
    assert overlap[0]['target_only_node_mass'] == .25
    source = np.asarray(phi[:2].sum(axis=0)).ravel()
    target = np.asarray(phi[2:].sum(axis=0)).ravel()
    offset = 0
    for layer, colors in enumerate(vocab):
        novel = (source[offset:offset+len(colors)] == 0.) & (target[offset:offset+len(colors)] > 0.)
        assert novel.sum() == overlap[layer]['target_only_colors'] > 0
        offset += len(colors)
    assert vocab[0] == [0, 1, 13]
    assert {signature[1][0][0] for signature in vocab[1]} == {0, 1, 2}
    assert_allclose(graph_distance(phi, phi), cdist(phi.toarray(), phi.toarray(), 'sqeuclidean'),
                    atol=1e-12, rtol=0)


def test_knn_uses_numeric_ids_and_fixed_uniform_subsample():
    ids = np.array([26, 15, 2, 3])
    d = np.zeros((len(ids), len(ids)))
    assert_array_equal(local_pairs(ids, d, 1, 4096, 4), [[2, 3], [1, 2], [0, 2]])
    assert local_pairs(ids[:1], d[:1, :1], 8, 4096, 4).shape == (0, 2)
    ids = np.arange(1200, 0, -1)
    d = np.zeros((len(ids), len(ids)))
    pairs = local_pairs(ids, d, 8, 4096, 1234)
    assert len(pairs) == len({tuple(p) for p in pairs}) == 4096
    assert np.all(pairs[:, 0] < pairs[:, 1])
    assert_array_equal(pairs, local_pairs(ids, d, 8, 4096, 1234))
    assert not np.array_equal(pairs, local_pairs(ids, d, 8, 4096, 1235))
    alternate = local_pairs(ids[::-1], d, 8, 4096, 1234)
    assert_array_equal(np.sort(ids[pairs], axis=1), np.sort(ids[::-1][alternate], axis=1))


def test_pair_endpoint_and_midpoint_distance():
    rng = np.random.default_rng(12)
    s, t = rng.normal(size=(9, 4)), rng.normal(size=(5, 4))
    p, q = np.array([[0, 1], [2, 6], [4, 8]]), np.array([[0, 2], [3, 4]])
    matrix = cdist(s, t, 'sqeuclidean')
    ms, mt = s[p].mean(axis=1), t[q].mean(axis=1)
    ds, dt = (s[p[:, 0]] - s[p[:, 1]]) / 2, (t[q[:, 0]] - t[q[:, 1]]) / 2
    expected = cdist(ms, mt, 'sqeuclidean') + np.minimum(cdist(ds, dt, 'sqeuclidean'),
                                                         cdist(ds, -dt, 'sqeuclidean'))
    assert_allclose(pair_distance(matrix, p, q), expected, atol=1e-12, rtol=0)
    assert_array_equal(pair_distance(matrix, p, q), pair_distance(matrix, p[:, ::-1], q[:, ::-1]))
    assert_array_equal(pair_distance(matrix, p, q), pair_distance(matrix, p, q[:, ::-1]))


def test_positive_neighbor_scale():
    rows = np.array([[0, 1e-12, 2, 2, 3, 4, 5, 6, 7, 8, 9],
                     [0, 0, 8e-13, 4, 3, 0, 0, 0, 0, 1, 2],
                     [0] * 11], dtype=np.float64)
    assert_array_equal(positive_neighbors(rows, 8, 1e-12), [8., 4.])
    nodes = np.array([[0.], [0.], [1.], [4.]])
    gs = cdist(nodes, nodes, 'sqeuclidean')
    pairs = np.array([[0, 1], [0, 2], [1, 2], [2, 3]])
    d = pair_distance(gs, pairs, pairs)
    neighbors = [max(row[row > 1e-12]) for row in d]
    expected = np.median(neighbors), np.median(d[np.triu_indices(len(d), k=1)])
    assert pair_bandwidth(gs, pairs, 8, 1e-12, 2) == expected


def test_blocked_assignment_mass_and_attenuation():
    d = np.random.default_rng(93).uniform(0, 1, size=(17, 83))
    tau2 = .12
    w, q, qbar, median = transfer_weights(*d.shape, lambda sl: d[:, sl], tau2, 3)
    kernel = np.exp(-d / (2 * tau2))
    reference_q = kernel.max(axis=0)
    reference_w = np.mean(kernel / kernel.sum(axis=0) * reference_q, axis=1)
    assert_allclose(w, reference_w, atol=1e-12, rtol=0)
    assert_allclose(q, reference_q, atol=1e-12, rtol=0)
    assert median == np.median(d)
    assert abs(w.sum() - qbar) < 1e-12 and qbar <= 1.
    masses = [transfer_weights(*d.shape, lambda sl: d[:, sl] + excess, tau2, 5)[2]
              for excess in (0, 1, 20, 1e5)]
    assert all(a > b for a, b in zip(masses, masses[1:]))
    assert masses[-1] == 0.


def test_degenerate_and_graph_kernel_mass():
    graphs = {gid: record([0, 1], 0) for gid in range(10)}
    cfg = PLAN['geometry']
    geometry = build_geometry(list(range(5)), list(range(5, 10)), graphs, ('B', 'node', 'P0'), cfg)
    assert geometry.diagnostics['degenerate'] and geometry.diagnostics['tau2'] is None
    assert_array_equal(geometry.weights, 0)
    assert_array_equal(geometry.graph_weights, 0)
    source = np.arange(10, dtype=float).reshape(5, 2)
    y = np.array([0., 1., 0., 1., 0.])
    controls, _ = auxiliary_weights(y, geometry, Unit('B', 'node', 'P0', 3405), PLAN)
    objective = Objective(source, np.zeros(len(y)), y, .1)
    theta_s, _ = optimize(objective, np.zeros(2), PLAN['optimizer'])
    pair_objective = replace(objective, strength=1., **controls['target_contrast'])
    theta, fit = optimize(pair_objective, theta_s, PLAN['optimizer'], inactive_auxiliary=True)
    assert_array_equal(theta, theta_s)
    assert fit['status'] == 'inactive_auxiliary' and fit['nit'] == 0
    graphs[0] = record([2, 1], 2)
    geometry = build_geometry(list(range(5)), list(range(5, 10)), graphs, ('B', 'node', 'P0'), cfg)
    assert not geometry.diagnostics['degenerate']
    assert abs(geometry.graph_weights.sum() - 2 * geometry.diagnostics['qbar']) < 1e-12
