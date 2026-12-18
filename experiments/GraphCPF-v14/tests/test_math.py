from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import rankdata

from src import data14 as d
from src import pipeline14 as pipe
from src import score14 as sc
from src import v14_core as c


def reference():
    env = {"__name__": "reference"}
    for block in (
        next((d.ROOT / "docs").glob("*CN*")).read_text().split("```python")[1:]
    ):
        exec(block.split("```")[0], env)
    return env


@pytest.mark.parametrize(
    "edges",
    [
        [(0, 1), (1, 2), (2, 3)],
        [(0, 1), (1, 2), (2, 3), (3, 0)],
        [(0, 1), (0, 2), (0, 3)],
        [(i, j) for i in range(4) for j in range(i)],
        [(0, 1), (2, 3)],
        [(0, 1), (0, 1), (1, 2)],
        [],
    ],
)
def test_layout(edges):
    adj = np.zeros((4, 4))
    for i, j in edges:
        adj[i, j] += 1
        adj[j, i] += 1
    x = np.eye(3)[[0, 1, 1, 2]]
    dist = np.where(adj, 1.0, np.inf)
    np.fill_diagonal(dist, 0)
    for k in range(4):
        dist = np.minimum(dist, dist[:, k, None] + dist[k])
    r = (rankdata(dist[np.triu_indices(4, 1)]) - 0.5) / 6
    want = []
    for w in (1 - 2 * r, 6 * r * (1 - r) - 1):
        mat = sum(
            v * (np.outer(x[i], x[j]) + np.outer(x[j], x[i]))
            for v, (i, j) in zip(w - w.mean(), zip(*np.triu_indices(4, 1)))
        )
        want.append(mat[np.triu_indices(3)] / 12)
    vals = []
    for perm in permutations(range(4)):
        a = d.layout(adj[np.ix_(perm, perm)], x[list(perm)])
        assert np.max(abs(a - want)) < 1e-12
        vals.append(d.layout(adj, x[list(perm)]))
    assert np.max(abs(np.mean(vals, 0))) < 1e-12
    assert not d.layout(np.zeros((1, 1)), np.ones((1, 2))).any()


def test_six_cases():
    r = reference()
    sim = r["simulation"]

    def adapt(ps, pt, ws, wt, y, p, level_only=False):
        return c.adapt(pt, wt, c.calibrate(ps, ws, y), p, level_only=level_only)

    r.update(
        measure=lambda s, t, a, b, y: c.measure(
            s, t, tuple(a.transpose(1, 0, 2)), tuple(b.transpose(1, 0, 2)), y
        ),
        adapt=adapt,
    )
    scores = np.mean([sim(seed) for seed in range(500, 600)], 0)
    assert np.array_equal(
        scores.round(2),
        [
            [70.17, 70.08, 70.09],
            [55.99, 75.70, 75.72],
            [46.58, 47.17, 61.95],
            [70.17, 55.04, 55.19],
            [70.17, 70.17, 70.15],
            [70.17, 67.47, 46.06],
        ],
    )


@pytest.mark.parametrize("track", ["S", None])
def test_reference(track):
    rng = np.random.default_rng(514)
    r = reference()
    if track:
        gs = d.graphs(track)

        def sample(idx):
            return tuple(map(np.stack, zip(*(d.describe(gs[j]) for j in idx[:96]))))

        a, b = map(sample, d.indices()[:2])
    else:

        def sample():
            return tuple(rng.normal(size=(96, k)) for k in (17, 8, 1, 12, 12))

        a, b = sample(), sample()
    cols = [x.ravel() if i == 2 else x for i in range(3) for x in (a[i], b[i])]
    s, t = c.features(*cols)
    assert np.array_equal(np.stack([s, t]), r["features"](*cols))
    y = rng.integers(2, size=len(s)).astype(float)
    p = rng.random(len(t))
    ws, wt = c.measure(s, t, a[3:], b[3:], y)
    rs, rt = r["measure"](s, t, np.stack(a[3:], 1), np.stack(b[3:], 1), y)
    assert np.max(abs(ws - rs)) + np.max(abs(wt - rt)) < 1e-12
    cal = c.calibrate(s, ws, y)
    pred = c.adapt(t, wt, cal, p)
    assert np.max(abs(pred - r["adapt"](s, t, rs, rt, y, p))) < 1e-12
    ix = rng.permutation(len(p))
    assert np.max(abs(pred[ix] - c.adapt(t[ix], wt[ix], cal, p[ix]))) < 1e-12
    assert abs(pred.mean() - c.adapt(t, wt, cal, p, level_only=True).mean()) < 1e-12
    assert c.measure(s, t, a[:2], b[:2], y)[0].shape == (96, 2)


def example():
    z = np.tile([-1.0, 1.0], 100)
    pt = np.c_[np.ones(len(z)), z, np.zeros((len(z), 4))]
    wt = np.c_[0.5 + 0.3 * z, np.zeros(len(z))]
    cal = dict(
        B=np.zeros((6, 2)),
        d=np.array([1.0, 0]),
        L=np.eye(2),
        nu=200,
        G=np.zeros((7, 7)),
        degenerate_calibration=False,
    )
    return pt, wt, cal, np.full(len(z), 0.5)


def test_shape_without_level():
    t, w, cal, p = example()
    for shift in [0.0, 0.4]:
        diag = {}
        pred = c.adapt(t, w + [shift, 0], cal, p, diag=diag)
        assert diag["shape"] and bool(diag["level"]) == bool(shift)
        assert np.max(abs(c.wrong(t, p, diag) - pred)) < 1e-12
        assert (
            abs(
                pred.mean() - c.adapt(t, w + [shift, 0], cal, p, level_only=True).mean()
            )
            < 1e-12
        )
    diag = {}
    q = c.adapt(t, w + [0.4, 0], cal, p, level_only=True, diag=diag)
    assert np.array_equal(q, c.wrong(t, p, diag))
    p[::2] = 0
    p[1::2] = 1
    diag = {}
    assert np.array_equal(
        c.adapt(t, np.c_[np.clip(p, 1e-6, 1 - 1e-6), p * 0], cal, p, diag=diag), p
    )
    assert np.array_equal(c.wrong(t, p, diag), p)
    for y in [p, np.ones_like(p)]:
        assert c.calibrate(t, w, y)["degenerate_calibration"]
    assert c.calibrate(t, w * 0, np.repeat([0.0, 1.0], 100))["degenerate_calibration"]


def test_solver_failure(monkeypatch):
    monkeypatch.setattr(
        c, "minimize", lambda *a, **k: SimpleNamespace(x=np.ones(2), jac=np.ones(2))
    )
    with pytest.raises(ArithmeticError):
        c.adapt(*example())

    def fail(*a):
        raise ValueError

    monkeypatch.setattr(c, "brentq", fail)
    t, w, cal, p = example()
    with pytest.raises(ArithmeticError):
        c.adapt(t, w + [0.4, 0], cal, p)


def test_controls():
    from src.host14 import logistic, probability

    t, w, cal, p = example()
    assert not probability(logistic(w, p * 0), w).any()
    assert len(pipe.GRID) == len({tuple(v.values()) for v in pipe.GRID.values()}) == 27
    assert np.array_equal(
        c.adapt(t, w, cal, p), c.adapt(t, w, cal, p, **pipe.GRID["H14"])
    )
    for j in range(20):
        ix = np.random.default_rng(1402 + j).permutation(len(t))
        assert np.array_equal(
            c.adapt(t, w, cal, p, shuffle=1402 + j),
            c.adapt(t, w[ix], cal, p, shape_only=True),
        )


@pytest.mark.parametrize(
    "low,high", [([0, 1], [1, 0]), ([0, 0], [1, 0]), ([0, 0], [1, 1]), ([], [1, 1])]
)
def test_selection(low, high):
    tails = dict(a=np.array(low, dtype=int), b=np.array(high, dtype=int))
    good = {k: 0.1 + 0.8 * v for k, v in tails.items()}
    bad = {k: 1 - v for k, v in good.items()}
    preds = dict(E37=dict(H14=good, H01=bad), E1=dict(H14=bad, H01=good))
    lock = sc.select(tails, preds, False)
    assert lock["winner_E37"] == "H14" and lock["winner_E1"] == (
        "H01" if low else "H14"
    )
    assert bool(lock["single_class_tail_reason"]) == (
        len(set(low)) < 2 or len(set(high)) < 2
    )
    assert sc.select(tails, preds, True)["winner_E1"] == "H14"


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("key", ["G", "nu", "B", "d", "L", "mu", "w"])
def test_bad_calibration(key, bad):
    t, w, cal, p = example()
    with pytest.raises(ArithmeticError):
        if key in ("mu", "w"):
            mu, coef = np.ones((2, 2))
            (mu if key == "mu" else coef)[0] = bad
            c.transform([(0, mu, coef)], (w, w))
        else:
            cal[key] = np.full_like(cal[key], bad, dtype=float)
            c.adapt(t, w, cal, p)


def test_fallback_diagnostics():
    t, w, cal, p = example()
    cal["d"] = -cal["d"]
    for state in (cal, dict(degenerate_calibration=True)):
        diag = {}
        assert np.array_equal(c.adapt(t, w, state, p, diag=diag), p)
        assert diag["axes"] == 1 and len(diag["singular"]) == 5
        short = {}
        c.adapt(t[:1], w[:1], state, p[:1], diag=short)
        assert short["svd_reason"] == "n_t < 2"


def test_evidence_rejects_nan(monkeypatch):
    solve = np.linalg.solve

    def broken(a, b):
        return np.full_like(b, np.nan) if a.shape == (1, 1) else solve(a, b)

    monkeypatch.setattr(np.linalg, "solve", broken)
    with pytest.raises(ArithmeticError):
        c.adapt(*example())


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_review_probe(bad):
    pt = np.c_[np.ones(8), np.arange(8)]
    cal = dict(
        degenerate_calibration=False,
        B=np.zeros((2, 2)),
        d=np.array([1.0, 0.0]),
        L=np.eye(2),
        nu=10.0,
        G=np.full((3, 3), bad),
    )
    with pytest.raises(ArithmeticError):
        c.adapt(pt, np.ones((8, 2)), cal, np.full(8, 0.5))
