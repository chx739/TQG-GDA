"""Independent dense reference graphs for §4. No task data."""

from itertools import combinations
import numpy as np
import pytest
from ops13 import Geometry, topology


def graph(n, edges):
    return dict(
        x=np.arange(n)[:, None],
        edge_index=np.asarray(edges + [(b, a) for a, b in edges], dtype=np.int64).reshape(-1, 2).T,
    )


chain = [(j, j + 1) for j in range(7)]
graphs = [
    graph(8, chain),
    graph(8, chain + [(0, 7)]),
    graph(8, [(0, j) for j in range(1, 8)]),
    graph(5, list(combinations(range(5), 2))),
    graph(1, []),
    graph(12, chain + [(9, 10), (0, 1), (1, 2), (0, 1)]),
]


def naive(g, depth):
    n = len(g["x"])
    adj = np.zeros((n, n))
    for a, b in g["edge_index"].T:
        adj[b, a] += 1
    dist = np.where(adj > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for k in range(n):
        dist = np.minimum(dist, dist[:, k, None] + dist[k, :])
    overlaps = []
    for a, b in g["edge_index"].T:
        sender = dist[a] < depth
        overlaps.append((sender & (dist[b] < depth)).sum() / sender.sum())
    far = np.isfinite(dist) & (dist > depth)
    rho = far.sum(1) / np.isfinite(dist).sum(1)
    d, simple = np.zeros_like(adj), np.zeros_like(adj)
    for v in range(n):
        if rho[v] > 0:
            d[v] = rho[v] * (adj[v].sum() * far[v] / far[v].sum() - adj[v])
        group = np.isfinite(dist[v])
        simple[v] = adj[v].sum() * group / group.sum() - adj[v]
    return np.asarray(overlaps), rho, d, simple


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("g", graphs)
def test_sparse_vs_dense_and_renaming(g, depth):
    rng = np.random.default_rng(111)
    n = len(g["x"])
    edge = g["edge_index"]
    h = rng.normal(size=(n, 5))
    msg = rng.normal(size=(edge.shape[1], 5))
    geo = Geometry([g], depth)
    actual, diag = geo.directions(h, msg, diagnostics=True)
    omega, rho, d, simple = naive(g, depth)
    np.testing.assert_array_equal(geo.omega.ravel(), omega)
    assert geo.info["rho"][0] == pytest.approx(rho.mean())
    assert geo.info["zeta"][0] == ((omega == 1).mean() if omega.size else 0)
    for k, expect in (("D", d @ h), ("SimpleD", simple @ h)):
        np.testing.assert_allclose(actual[k], expect, atol=1e-12, rtol=0)
    for k, weights in (("R", omega), ("SimpleR", np.ones_like(omega))):
        ref = np.zeros_like(h)
        for j, b in enumerate(edge[1]):
            ref[b] -= weights[j] * msg[j]
        np.testing.assert_allclose(actual[k], ref, rtol=0, atol=1e-12)
    assert (actual["D"][rho == 0] == 0).all()
    for k in "RD":
        assert np.linalg.norm(actual[k]) == pytest.approx(np.linalg.norm(actual["Matched" + k]))
    for k, a, b in (("D", d, simple), ("R", omega, np.ones_like(omega))):
        den = (a * a).sum() * (b * b).sum()
        assert bool(geo.info["valid_" + k][0]) == bool(den)
        if den:
            assert geo.info["cos2_" + k][0] == pytest.approx((a * b).sum() ** 2 / den)
    rename = rng.permutation(n)
    h2 = np.zeros_like(h)
    h2[rename] = h
    renamed = Geometry([dict(g, edge_index=rename[edge])], depth)
    other, _ = renamed.directions(h2, msg)
    for k in actual:
        np.testing.assert_allclose(actual[k], other[k][rename], rtol=0, atol=1e-12)


def test_components_direction_sign_and_denominator():
    geo = Geometry([graphs[-1]], 2)
    h = np.arange(12.0)[:, None]
    msg = -np.ones((geo.omega.size, 1))
    ops, _ = geo.directions(h, msg)
    assert geo.omega[0, 0] == 1.0 and geo.omega[len(msg) // 2, 0] == 2 / 3
    assert ops["R"][0] > 0
    h[8:] += 1e6
    other, _ = geo.directions(h, msg)
    for k in ops:
        np.testing.assert_array_equal(ops[k][:8], other[k][:8])
    assert geo.info["components"][0] == 4
    assert topology(graphs, 3)["covered"].tolist() == [False, False, True, True, True, False]


def test_zero_simple_direction_and_invalid_edges():
    geo = Geometry([graphs[0]], 2)
    h = np.ones((8, 2))
    msg = np.zeros((14, 2))
    msg[0], msg[8] = 1.0, -1.0
    ops, d = geo.directions(h, msg, diagnostics=True)
    assert d["failed_R"][0] and d["failed_D"][0]
    assert np.linalg.norm(ops["R"]) > 0
    for k in ("D", "MatchedR", "MatchedD"):
        assert not ops[k].any()
    for e in ([[0], [1]], [[0], [0]], [[0], [8]]):
        with pytest.raises(ValueError):
            Geometry([dict(graphs[0], edge_index=np.array(e))], 3)
