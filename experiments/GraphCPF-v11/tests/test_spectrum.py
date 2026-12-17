"""Independent small-graph and dense-operator checks. CPU only."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import spectrum11 as s


def graph(gid, n, pairs):
    edges = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return dict(
        id=gid,
        x=np.zeros((n, 1), np.int64),
        continuous=None,
        edge_index=np.vstack((edges, edges[:, ::-1])).T,
        edge_attr=None,
    )


PATH = graph(0, 3, [(0, 1), (1, 2)])
TRI = graph(1, 3, [(0, 1), (1, 2), (0, 2)])
CYCLE = graph(2, 4, [(0, 1), (1, 2), (2, 3), (3, 0)])
EMPTY = graph(3, 2, [])
MULTI = graph(4, 6, [(0, 1), (0, 1), (1, 2), (3, 4)])
BANK = [PATH, TRI, CYCLE, EMPTY, MULTI]


def test_spectra_components_multiplicity_and_summary():
    rows = s.spectra(BANK)
    for g, r, expected, c in zip(
        BANK, rows, ([1, 2], [1.5, 1.5], [1, 1, 2], [], [1, 2, 2]), (1, 1, 1, 2, 3)
    ):
        assert r["c"] == c and np.allclose(r["positive"], expected, atol=1e-13, rtol=0)
        if len(expected):
            assert r["positive"].mean() == pytest.approx((r["n"] - r["isolates"]) / len(expected))
        edges = g["edge_index"]
        a = np.zeros((r["n"], r["n"]))
        for i, j in edges.T:
            a[i, j] += 1
        d = a.sum(1)
        lap = (np.diag(d) - a) / np.sqrt(np.outer(np.maximum(d, 1), np.maximum(d, 1)))
        assert np.max(abs(lap - (r["u"] * np.r_[np.zeros(c), r["positive"]]) @ r["u"].T)) < 1e-12
    assert rows[-1]["isolates"] == 1 and rows[-1]["edges"] == 4
    assert all(set(r) == {"id", "positive"} for r in s.spectra(BANK, False))
    report = s.spectrum_summary(rows)
    assert report["no_positive"] == 1 and report["positive_mean"]["null"] == 1
    assert len(report["deciles"]) == 9 and report["repeated"]["valid"] == 4


def test_strict_graph_and_bank_rejection():
    bad = dict(PATH, edge_attr=np.arange(4)[:, None])
    for g in (bad, dict(PATH, edge_index=PATH["edge_index"][:, :3]), graph(0, 1, [(0, 0)])):
        with pytest.raises(ValueError):
            s.spectra([g])
    with pytest.raises(ValueError):
        s.Bank(s.spectra([PATH]))
    for p in ([np.nan], [0.0], [1.0, 0.5], [2.1]):
        with pytest.raises(ValueError):
            s.Bank([dict(id=0, positive=np.array(p))])


def test_no_chain_merging_and_integer_quantiles():
    vals = np.array([1e-13, 1.0, 1.0 + 0.9e-7, 1.0 + 1.1e-7])
    out = s.group_positive(vals)
    assert out[0] == vals[0] and out[1] == out[2] == np.mean(vals[1:3]) and out[3] == vals[3]
    assert s.quantile_index(0, 2, 2, 2) == 0
    assert s.quantile_index(0, 1, 10, 100) == 4
    src = s.Bank(s.spectra([TRI]), True)
    dst = s.Bank(s.spectra([PATH], False))
    r, active, d = s.gains(src, np.array([0]), dst, np.array([0]), np.array([1.0]), 1)
    assert active[0] and r[1] == r[2] and r[1] == pytest.approx(2**0.25)
    assert d["integral_minus_midpoint"][0] == pytest.approx(0.5)
    assert d["raw_minus_prediction"][0] == pytest.approx(0.25 * math.log(2))


def op(src, dst, alpha, k, **kw):
    indices = np.arange(len(alpha))
    flat, active, stats = s.gains(src, indices, dst, indices, np.array(alpha), k, **kw)
    return s.Response(src, indices, flat, active, "cpu"), flat, stats


def independent(row, donor, alpha, k):
    positive = row["positive"]
    q = donor["positive"]
    logs = []
    for x in positive:
        mid = ((positive < x).sum() + (positive <= x).sum()) / (2 * len(positive))
        z = q[math.ceil(mid * len(q)) - 1] if len(q) else x
        logs.append(max(-1, min(1, (x - z) * k / 2)) * alpha * math.log(2))
    return row["u"] @ np.diag(np.r_[np.ones(row["c"]), np.exp(logs)]) @ row["u"].T


@pytest.mark.parametrize("k", [1, 2, 4])
def test_batched_dense_reference_spd_backward_and_components(k):
    srcrows = s.spectra(BANK)
    dstrows = s.spectra([dict(g, id=20 + i) for i, g in enumerate([TRI, PATH, MULTI, EMPTY, TRI])], False)
    alpha = [0.07, 0.8, 0.4, 0.6, 0.93]
    response, _, _ = op(s.Bank(srcrows, True), s.Bank(dstrows), alpha, k)
    matrices = []
    for row, d, a in zip(srcrows, dstrows, alpha):
        r = independent(row, d, a, k)
        eigen = np.linalg.eigvalsh(r)
        assert eigen[0] >= 2 ** (-a) - 1e-12 and eigen[-1] <= 2**a + 1e-12
        z = row["u"][:, : row["c"]]
        assert np.max(abs(r @ z - z)) < 1e-12
        matrices.append(torch.from_numpy(r))
    assert not matrices[-1][:3, 3:].count_nonzero()
    dense = torch.block_diag(*matrices)
    x = torch.linspace(-1, 1, len(dense) * 7, dtype=torch.double).view(-1, 7).requires_grad_()
    got, z = response.apply(x, True)
    want = dense @ x
    assert (got - want).abs().max() < 1e-10
    grad = torch.autograd.grad(got.sin().sum(), x)[0]
    assert (grad - dense.T @ want.cos()).abs().max() < 1e-10
    assert z.sum().item() == pytest.approx(
        sum(
            (torch.from_numpy(r["u"][:, : r["c"]]).T @ part).square().sum().item()
            for r, part in zip(srcrows, x.split([r["n"] for r in srcrows]))
        )
    )


def test_identical_bypass_including_mixed_batch_and_zero_step():
    src = s.Bank(s.spectra(BANK), True)
    dst = s.Bank(
        s.spectra([dict(g, id=99 + i) for i, g in enumerate([PATH, EMPTY, TRI, PATH, CYCLE])], False)
    )
    x = torch.arange(int(src.n.sum()) * 2, dtype=torch.double).view(-1, 2).requires_grad_()
    for donor, alpha in ((src, [1.0] * 5), (dst, [0.0] * 5)):
        response, flat, stats = op(src, donor, alpha, 4)
        assert response.apply(x)[0] is x and np.all(flat == 1) and stats["clip_denominator"].sum() == 0
    mixed, _, stats = op(src, dst, [1.0, 1.0, 0.0, 1.0, 1.0], 4)
    got, _ = mixed.apply(x)
    assert torch.equal(got[:-6], x[:-6])
    assert stats["clip_denominator"].tolist() == [2, 0, 0, 0, 3]


def test_rotation_and_vertex_permutation():
    a = s.spectra([CYCLE])[0]
    u = a["u"].copy()
    u[:, 1:3] = u[:, 1:3] @ np.array([[0.6, 0.8], [-0.8, 0.6]])
    permutation = np.array([3, 0, 2, 1])
    b = s.spectra([dict(CYCLE, edge_index=permutation[CYCLE["edge_index"]])])[0]
    dst = s.Bank(s.spectra([TRI], False))

    def run(row, x):
        return op(s.Bank([row], True), dst, [0.7], 2)[0].apply(x)[0]

    x = torch.eye(4, dtype=torch.double)
    assert torch.max(abs(run(a, x) - run(dict(a, u=u), x))) < 1e-12
    assert torch.max(abs(run(a, x) - run(b, x[np.argsort(permutation)])[permutation])) < 1e-12


@pytest.mark.parametrize("k,threshold", [(2, 1.0), (4, 0.5)])
def test_clip_exact_boundary_sign_counts_and_controls(k, threshold):
    # Controlled mode lists isolate exact equality in binary floating point.
    src = s.Bank(
        [dict(id=0, n=7, c=1, u=np.eye(7), positive=np.array([0.25, 0.25, 0.5, 1.25, 1.75, 1.75]))], True
    )
    dst = s.Bank([dict(id=9, positive=np.array([1.5]))])
    _, flat, d = op(src, dst, [0.125], k)
    assert d["clip_lower"] == 3 - (k == 2) and d["clip_upper"] == 0
    assert d["clip_denominator"] == 6 and flat[0] == 1
    assert np.min(flat) >= 2 ** (-0.125) - 1e-15 and np.max(flat) <= 2**0.125 + 1e-15
    high = s.Bank([dict(id=9, positive=np.array([0.25]))])
    _, _, positive = op(src, high, [0.5], k)
    assert positive["clip_upper"] == 2 + (k == 4)
    boundary = s.Bank([dict(id=9, positive=np.array([0.25 + threshold]))])
    assert op(src, boundary, [0.5], k)[2]["clip_lower"] == 0
    _, raw, stats = op(src, dst, [0.7], 1)
    assert stats["clip_lower"] == stats["clip_upper"] == 0
    _, mean, _ = op(src, dst, [0.7], 1, mean=True)
    assert np.allclose(np.log(mean[1:]), np.log(raw[1:]).mean())
    _, random, _ = op(src, dst, [0.7], 1, signs=np.array([-1, 1, 1, -1]))
    assert random[1] == random[2] and random[-2] == random[-1]
    assert np.allclose(abs(np.log(random)), abs(np.log(raw)))
