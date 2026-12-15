from ledger9 import *
import pytest


def test_metrics_flips_ties_buckets():
    p = np.array([0.0, 0.5, 0.5, 1.0])
    y = np.array([0, 1, 0, 1])
    r = metrics(p, y)
    assert (r["acc"], r["auc"], r["brier"], r["ece"]) == (75.0, 87.5, 0.125, 0)
    assert abs(r["nll"] - np.log(2) / 2) < 1e-10
    assert metrics(p, y * 0)["auc"] is None
    assert metrics(p[:0], y[:0])["acc"] is None
    margin = np.array([-1000, 0, 0, 1000])
    assert metrics(p, y, margin=margin)["acc"] == 75
    assert metrics(p, y, margin=-margin)["nll"] > 500
    assert flips(p > 0.5, p <= 0.5, y)["net"] == 2
    assert confusion(p > 0.5, y * 0)["fnr"] is None
    assert [v.tolist() for v in buckets(dict(ids=[2, 1, 0, 3], edges=[2, 1, 1, 3])).values()] == [
        [2, 1, 0, 3],
        [2, 1],
        [0],
        [3],
    ]


def test_36_paired_draw_and_external():
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    x = np.tile([-1, 0, 2], 12)
    out = summarize(x, draw, "acc", True)
    r = out["macro"]
    assert len(out) == 19 and r["unit_wtl"] == [12, 12, 12] and r["direction_wtl"] == [12, 0, 0]
    assert np.isclose(r["mean"], 1 / 3) and r["seeds"] == [-1.0, 0.0, 2.0]
    assert np.allclose(r["ci"], np.quantile(np.array([-1, 0, 2])[draw].mean((0, 2)), [0.025, 0.975]))
    assert wtl(np.array([1e-12, -0.2, 0.1, -0.1]), "nll") == [2, 1, 1]
    assert all(np.isclose(v, 1 / 3) for v in r["leave_one_source"])
    assert summarize([None] * 36, draw, "auc", True)["macro"]["ci"] is None
    result = external({k: dict(acc=out) for k in ARMS})
    h = result["Full"]["DisRFM-H"]
    assert np.isclose(h["macro"]["baseline"], [74.31666667, 69.7][C["dataset_code"]])
    assert h[direction(0, 1)]["baseline"] == C["public_acc_pct"]["DisRFM-H"][direction(0, 1)]
    assert len(BANDS["upscale"]) == 6 and (3, 0) in BANDS["upscale"]


def test_thresholds():
    r = dict(mean=0.5, seeds=[0.5, 0.5, 0], ci=[1e-12, 1], direction_wtl=[7, 1, 4])
    assert passes(r, "Q1")
    for delta in [dict(seeds=[-0.1, 0.2, 0]), dict(mean=0.499999999), dict(direction_wtl=[6, 2, 4])]:
        assert not passes(dict(r, **delta), "Q1")
    assert passes(dict(r, mean=0.2), "Q2") and not passes(dict(r, mean=0.19999), "Q2")
    for q in ("Q1", "Q2", "Q3"):
        assert not passes(dict(r, ci=[0.0, 1]), q)
