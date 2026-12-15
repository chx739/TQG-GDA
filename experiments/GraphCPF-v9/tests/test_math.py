import pytest
import torch as t
import numpy as np
from core import *
from assets9 import brute, make_source, C, Graph, EdgeAttributes, freeze_graphs, contexts
from graph import general_center
from dataclasses import replace


@pytest.mark.parametrize("pairs", [[], [(0, 1)], [(0, 1), (1, 2), (2, 0)], [(0, 0), (0, 1)], [(0, 1)] * 2])
@pytest.mark.parametrize("bonds", [False, True])
def test_single_center(pairs, bonds):
    t.manual_seed(15)
    model = make_source(dict(C, edge_categories=[[0, 1, 2]] if bonds else [])).freeze()
    e = pairs + [(b, a) for a, b in pairs if a != b]
    a = EdgeAttributes(t.zeros(len(e), 1, dtype=t.long) if bonds else None)
    g = Graph.from_records(t.arange(4)[:, None], t.tensor(e, dtype=t.long).reshape(-1, 2).T, a)
    r = freeze_graphs(model, [g], 64, "cpu")[0]
    zero = t.zeros(64)
    fast = lambda u: general_center(model, u, r.edges, r.attrs, zero)
    ref = brute(model, r, zero)
    assert t.equal(ref.centers, fast(r.inputs).centers)
    assert t.allclose(ref.masked, fast(r.inputs).masked, atol=9.99e-6, rtol=0)
    for j, k in enumerate(ref.centers):
        x = r.inputs.clone()
        x[k] += 1
        assert (fast(x).masked[j] - ref.masked[j]).abs().max() < 1e-6


def domain(lengths=(0, 1, 4, 3, 5, 2)):
    m = t.tensor(lengths)
    g = t.repeat_interleave(t.arange(len(m)), m)
    return dict(
        m=m,
        g=g,
        x=t.randn(len(g), 64, dtype=t.double),
        z=t.randn(len(g), 64, dtype=t.double),
        mean=t.randn(len(m), 64, dtype=t.double),
        c0=t.randn(len(m), 64, dtype=t.double),
    )


def regression(k, a, m, delete=-1):
    # Explicit weighted design with free intercept and physical graph deletion.
    rows = [
        (u, v)
        for j, (u, v) in enumerate(zip(k.split(m.tolist()), a.split(m.tolist())))
        if j != delete and len(u)
    ]
    x = t.cat([u for u, v in rows])
    y = t.cat([v for u, v in rows])
    w = t.cat([x.new_full((len(u),), 1 / len(u) / len(rows)) for u, v in rows])
    u, v = w @ x, w @ y
    ridge = 0.1 * (w @ (x - u).square().sum(1)) / 16 + 1e-6
    X = t.cat([x, t.ones_like(x[:, :1])], 1)
    R = t.diag(t.cat([ridge.repeat(16), ridge.new_zeros(1)]))
    W = t.linalg.solve(X.T @ (w[:, None] * X) + R, X.T @ (w[:, None] * y))
    return u, v, W[:-1]


def test_equal_weight_empty_permutation_duplicate_chunk_loo():
    t.manual_seed(20)
    m = domain()["m"]
    k, a = t.randn(2, int(m.sum()), 16, dtype=t.double)
    q = moments(k, a, m)
    for x, y, z in zip(q, moments(k[:5], a[:5], m[:3]), moments(k[5:], a[5:], m[3:])):
        assert t.equal(x, t.cat((y, z)))
    for loo in [False, True]:
        state, e = bank(q, m, loo)
        assert e < 1e-10
        for j in range(len(state[0])):
            for x, y in zip(state, regression(k, a, m, j if loo else -1)):
                assert (x[j] - y).abs().max() < 1e-9
    for j in range(len(m)):
        lengths = m.clone()
        lengths[j] *= 2

        def dup(x):
            return t.cat(
                [v.flip(0).repeat(2 if i == j else 1, 1) for i, v in enumerate(x.split(m.tolist()))]
            )

        for x, y in zip(q, moments(dup(k), dup(a), lengths)):
            assert t.allclose(x, y, atol=1e-12, rtol=0)
    x = t.arange(2, dtype=t.double).repeat_interleave(3)[:, None].expand(-1, 16)
    assert bank(moments(x, x, t.tensor([3, 3])), t.tensor([3, 3]))[0][2].norm() > 0.9
    state, _ = bank(q, m)
    for lengths in ([0, 0], [1, 0]):
        mm = t.tensor(lengths)
        r = moments(k[: sum(lengths)], a[: sum(lengths)], mm)
        zero, _ = bank(r, mm, True)
        fallback, _ = bank(r, mm, True, state)
        assert all(t.count_nonzero(v[0]) == 0 for v in zero)
        assert all(t.equal(v[0], z[0]) for v, z in zip(fallback, state))
    with pytest.raises((RuntimeError, ValueError)):
        bank(moments(k * float("nan"), a, m), m)
    bad = list(q)
    bad[2] = -t.eye(16, dtype=t.double).repeat(len(m), 1, 1)
    with pytest.raises((RuntimeError, ValueError)):
        bank(bad, m)
    assert bank(moments(k * 0, a, m), m)[1] == 0


def diff(fn, x):
    x = x.clone().requires_grad_()
    g = t.autograd.grad(fn(x), x)[0]
    assert g.abs().max() > 1e-10
    for j in range(x.numel()):
        v = t.zeros_like(x)
        v.reshape(-1)[j] = 1e-5
        with t.no_grad():
            fd = (fn(x + v) - fn(x - v)) / 2e-5
        assert abs(g.flatten()[j] - fd) <= 1e-7 + 1e-5 * abs(g.flatten()[j])


def test_target_trace_standardization_loo_gradients():
    t.manual_seed(25)
    S, T = domain(), domain()
    p = [v.detach().double() for v in init(0, 0, 0, "cpu")]
    p[2].normal_()
    y = t.arange(6, dtype=t.double) % 2
    diff(
        lambda x: loss(forward(S, dict(T, z=T["z"] + x[:, None]), p)[0], y, p),
        t.zeros(len(T["z"]), dtype=t.double),
    )
    diff(lambda x: loss(forward(S, T, [p[0] * x[:, None], *p[1:]])[0], y, p), t.ones(16, dtype=t.double))
    diff(lambda x: normalize(x)[0][0].sum(), t.randn(5, 4, dtype=t.double))
    k, a = project(S, p)
    q = moments(k, a, S["m"])
    diff(
        lambda x: bank((q[0], q[1], q[2] * x[:, None, None], q[3]), S["m"], True)[0][2].sum(),
        t.ones(6, dtype=t.double),
    )
    # Changing an unused diagonal can reach entry (0,0) only via trace.
    z = t.zeros(1, 16, dtype=t.double)
    diff(
        lambda x: solve(
            (z, z, t.diag_embed(t.cat([x.new_ones(15), x]))[None], t.eye(16, dtype=t.double)[None])
        )[0][2][0, 0, 0],
        t.ones(1, dtype=t.double),
    )


def test_pairing_and_final_standardization():
    t.manual_seed(40)
    S, T = domain(), domain()
    for d in [S, T]:
        for k in ["x", "z"]:
            d[k] = d[k].float()
    p = init(0, 1, 2, "cpu")
    assert t.equal(*p[:2]) and p[0].data_ptr() != p[1].data_ptr() and sum(v.numel() for v in p) == 2209
    assert t.allclose(p[0] @ p[0].T, t.eye(16), atol=1e-6)
    y = t.arange(6, dtype=t.double) % 2
    for target in [None, T]:
        trained = fit(S, target, y, (0, 1, 2), 3)
        l, u, v, _ = forward(S, target, trained["p"])
        assert t.equal(u, trained["mu"]) and t.equal(v, trained["std"])
        assert t.equal(init(0, 1, 2, "cpu")[0], p[0])
        assert abs(loss(l, y, p) - bce(l, y.repeat(len(l) // 6)) - 5e-5 * 32) < 1e-9
    base = fit(S, None, y, (0, 1, 2), 3)
    assert all(t.equal(x, z) for x, z in zip(base["p"], fit(S, None, y, (0, 1, 2), 3)["p"]))
    other = fit(S, dict(T, x=-T["x"]), y, (0, 1, 2), 3)
    assert not t.equal(other["p"][0], trained["p"][0])
    assert lr(0) == 0.001 and lr(799) == 0.0001


def test_six_linear_heads():
    rng = np.random.default_rng(3)
    d = {k: t.tensor(rng.normal(size=(14, 3))) for k in ["mean", "max", "std_ddof0", "c0"]}
    d["H"] = d["mean"] * t.arange(1, 15, dtype=t.double).sqrt()[:, None]
    y = np.arange(14) % 2
    scales, w = linear(d, y)
    assert list(w) == ["R1", "R2", "R3", "R5", "R10", "R16"]
    for name, keys in BLOCKS.items():
        X = design(d, keys, scales)
        assert np.allclose((X**2).mean(), d["mean"].square().mean())
        theta = rng.normal(size=X.shape[1] + 1)
        val, g = objective(theta, X, y)
        for j, h in enumerate(np.eye(len(theta)) * 1e-5):
            assert abs(g[j] - (objective(theta + h, X, y)[0] - objective(theta - h, X, y)[0]) / 2e-5) < 1e-7
        assert abs(g[-1] - (expit(X @ theta[:-1] + theta[-1]) - y).sum()) < 1e-12
        assert np.allclose(readouts(d, (scales, w))[name], X @ w[name][:-1].numpy() + float(w[name][-1]))
