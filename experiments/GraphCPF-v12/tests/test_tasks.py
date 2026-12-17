"""Synthetic task definitions and independent coverage calculations."""

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import aux12 as aux
import source12 as src
from inputs12 import fixture


CFG = json.loads((Path(__file__).resolve().parents[1] / "datasets/PROTEINS/plan.json").read_text())


def test_descriptor_multigraph_disconnected_and_unknown():
    # 0--1 (twice), 1--2 and one isolated vertex
    edge = np.array([[0, 0, 1], [1, 1, 2]])
    graph = dict(
        x=np.array([[0], [0], [1], [2]]),
        continuous=np.arange(4.0)[:, None],
        edge_index=np.hstack((edge, edge[::-1])),
        edge_attr=None,
    )
    seen = dict(x=np.array([True, True, False]))
    comp, degree, local, dist = aux.descriptor(graph, seen)
    assert_allclose(comp, [0.5, 0.25, 0, 0.25, 1.5, np.sqrt(1.25)])
    assert_allclose(degree, [0.25, 0.25, 0.25, 0.25, 0, 0])
    assert_allclose(local, [2 / 3, 1])
    assert_allclose(dist, [2 / 6, 1 / 6, 0, 3 / 6])
    graph.update(continuous=None, edge_attr=np.array([[0], [1], [1]] * 2))
    seen["edge_attr"] = np.array([True, False, True])
    assert_allclose(aux.descriptor(graph, seen)[0][-4:], [1 / 3, 0, 0, 2 / 3])
    graph.update(x=graph["x"][:1], edge_index=edge[:, :0], edge_attr=graph["edge_attr"][:0])
    comp, degree, local, dist = aux.descriptor(graph, seen)
    assert_array_equal(comp[-4:], 0)
    assert_array_equal(degree, [1, 0, 0, 0, 0, 0])
    assert_array_equal(local, 0)
    assert_array_equal(dist, 0)
    assert_allclose(aux.distances(5, np.array([[0, 1, 2, 3], [1, 2, 3, 4]])), [0.4, 0.3, 0.2, 0.1])


def test_threshold_four_value_upper_rounding():
    q = np.array([0.0, 1.0000000000000002, 1.0000000000000004, 2.0])
    assert (q[1] + q[2]) / 2 == q[2]
    cut = aux.threshold(q, 2)
    assert cut == q[1]
    assert_array_equal(q > cut, [False, False, True, True])


def test_threshold_adjacent_signed_scores_and_count_ties():
    for start in (1.0, -1.0):
        middle = np.nextafter(start, np.inf)
        end = np.nextafter(middle, np.inf)
        for lower, upper in ((start, middle), (middle, end)):
            # The two candidate splits give three and one positives. Choose the lower cut.
            q = np.array([upper, lower, 2.0, lower, upper])
            cut = aux.threshold(q, 2)
            assert cut == lower
            assert_array_equal(q > cut, [True, False, True, False, True])
            assert aux.threshold(q, 1) == (upper + 2.0) / 2


def test_threshold_ties_no_split_and_drop_entire_groups():
    q = np.array([0.0, 0.0, 2.0, 2.0, 4.0, 4.0])
    assert aux.threshold(q, 3) == 1.0
    assert_array_equal(q > aux.threshold(q, 2), [0, 0, 0, 0, 1, 1])
    assert aux.threshold(np.ones(5), 3) is None
    a, b, c = np.eye(4, dtype=int)[:3]
    assert_array_equal(
        aux.unique_mask(np.column_stack((a, b, a, c, 1 - b, 1 - a))),
        [False, False, False, True, False, False],
    )
    assert aux.canonical(c) == aux.canonical(1 - c)


def test_source_bank_rule_replay_and_target_independence():
    graphs = fixture(CFG, 0)
    y = np.arange(32) % 2
    bank = src.prepare(CFG, graphs, y, 0)
    x = aux.descriptors(bank, graphs)
    v = src.vS(bank, graphs)
    rng = np.random.default_rng(12026)
    cols = []
    for g in range(1, 13):
        r, t = [rng.choice([-1, 1], size=x.shape[1]) for _ in range(2)]
        c = x @ r + 0.5 * np.tanh(x @ t)
        for b in (-0.5, 0, 0.5):
            q = np.tanh((c - c.mean()) / c.std()) + b * v
            cols.append(q > aux.threshold(q, y.sum()))
    indices = [i for i, row in enumerate(bank["diag"]["columns"]) if row["reason"] is None]
    A = np.column_stack(cols)[:, indices]
    assert A.shape[1] > 1
    for truth in (A[:, 0], ~A[:, 0]):
        refiltered = src.prepare(CFG, graphs, truth, 0)
        assert refiltered["diag"]["columns"][indices[0]]["reason"] == "true_or_complement"
        assert_array_equal(src.labels(refiltered, graphs), A[:, 1:])
    assert_array_equal(A, src.labels(bank, graphs))
    assert_array_equal(A, bank["B"] > 0)
    assert_array_equal(bank["families"], np.array(indices) // 3 + 1)
    assert_array_equal(bank["b"], np.array(indices) % 3 * 0.5 - 0.5)
    assert_array_equal(A.mean(0), bank["a_bar"])
    for seed in range(3):
        target = fixture(CFG, seed + 1)
        assert_array_equal(src.labels(bank, target)[:1], src.labels(bank, target[:1]))
        assert_array_equal(src.labels(bank, graphs), A)
    assert_array_equal(src.labels(bank, [target[0]] * 5).std(0), 0)
    assert bank["diag"]["max_residual"] < 1e-10
    assert_allclose(sum(bank["diag"]["shares"].values()), 1)
    assert_allclose(
        bank["diag"]["R_span"],
        np.linalg.norm(bank["B"] @ np.linalg.pinv(bank["B"], rcond=1e-12) @ bank["b_star"]) ** 2,
    )
    assert_allclose(
        bank["diag"]["R_S"], 1 - np.linalg.norm(bank["B"] @ bank["w_star"] - bank["b_star"]) ** 2
    )
    for g, drop in bank["diag"]["drop_R_S"].items():
        X = bank["B"][:, bank["families"] != int(g)]
        w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ bank["b_star"])
        assert_allclose(
            drop, bank["diag"]["R_S"] - 1 + np.linalg.norm(X @ w - bank["b_star"]) ** 2, atol=1e-14
        )


def test_constant_blocks_and_empty_task_fallback():
    graphs = [fixture(CFG, 0)[0]] * 4
    bank = src.prepare(CFG, graphs, [0, 0, 0, 1], 1)
    assert bank["diag"]["reason"] == "no_columns"
    assert all(row["reason"] == "constant_content" for row in bank["diag"]["columns"])
    assert all(not b["keep"].any() for b in bank["blocks"])
    assert bank["diag"]["R_span"] == bank["diag"]["R_S"] == bank["diag"]["rank"] == 0
    assert bank["diag"]["max_share"] is None
    assert bank["diag"]["permutation"]["upper_tail"] == 1
    assert bank["W"].shape == (0, 0)
    target = fixture(CFG, 3)
    assert src.labels(bank, target).shape == (32, 0)
    assert_array_equal(src.vS(bank, target), 0)
    assert_array_equal(src.static(bank, target)["Descriptor_LR"], 0.25)
    assert src.ensemble_seeds(0, 0) == []
    assert_array_equal(aux.moments(np.array([[0.0, 0.0], [2e-8, 2.1e-8]]))["keep"], [False, True])


def test_task_ridge_signed_equivariance_and_exact_zero():
    B = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [-1, -1, 1, 1]], float).T / 2
    f = np.array([1, 2, 1])
    W = aux.task_matrix(B, f, [])
    b = np.array([1, -1, -1, 1]) / 2
    w = aux.ridge(B, b, [])
    assert_array_equal(w, 0)
    assert_array_equal(W, 0)
    p = np.array([0.7, 0.3])
    assert_array_equal(p + np.ones((2, 3)) @ w, p)
    B[0, 2] = 0.25
    W = aux.task_matrix(B, f, [])
    assert_array_equal(W[f[:, None] == f], 0)
    for j, g in enumerate(f):
        X = B[:, f != g]
        assert_allclose(W[f != g, j], np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ B[:, j]))
    sign = np.array([1, -1, 1])
    E = np.arange(6).reshape(2, 3) / 7
    assert_allclose((E * sign) @ aux.task_matrix(B * sign, f, []), (E @ W) * sign)
    assert_allclose((E * sign) @ aux.ridge(B * sign, b, []), E @ aux.ridge(B, b, []))


def test_permutation_refilters_true_copies_and_complements():
    y = np.array([1, 0, 0, 1, 0, 1])
    A = np.column_stack((y, np.roll(y, 1), np.roll(y, 2)))
    observed = 0.15
    result = aux.permutations(A, y, 2, 3, observed, [])
    rng = np.random.default_rng([12026, 2, 3, 41])
    span, rs = [], []
    for _ in range(1000):
        p = rng.permutation(y)
        X = A[:, np.any(A != p[:, None], 0) & np.any(A == p[:, None], 0)]
        X = (2 * X - 1) / np.sqrt(6)
        b = (2 * p - 1) / np.sqrt(6)
        w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ b)
        rs.append(1 - np.linalg.norm(X @ w - b) ** 2)
        span.append(np.linalg.norm(X @ np.linalg.pinv(X) @ b) ** 2)
    assert_allclose([result["median"], result["p95"]], np.quantile(rs, [0.5, 0.95]))
    assert_allclose([result["span_median"], result["span_p95"]], np.quantile(span, [0.5, 0.95]))
    assert result["upper_tail"] == (1 + sum(np.array(rs) >= observed)) / 1001
