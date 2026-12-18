from fractions import Fraction as F

import numpy as np
import pytest

from src import score14 as s


def test_hand_metrics():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.0, 0.5, 0.5, 1.0])
    r = s.metrics(y, p, [np.arange(2), np.arange(2, 4)], 1 - p)
    assert (
        r["ACC"],
        r["AUC"],
        r["BA"],
        r["within_bucket_AUC"],
        r["minority_recall"],
    ) == (75, F(175, 2), 75, 100, 50)
    assert r["minority_class"] == "tie_min" and r["Brier"] == 0.125
    assert abs(r["NLL"] + 0.5 * np.log(0.5 * (1 - 1e-6))) < 1e-12
    for yy in (np.zeros(4, dtype=int), np.ones(4, dtype=int)):
        row = s.metrics(yy, p, [np.arange(4)])
        assert all(
            row[k] is None
            for k in ["AUC", "BA", "minority_recall", "within_bucket_AUC"]
        )
    assert s.metrics(y, p, [[0, 2], [1, 3]])["denominator"] == 0
    for yy in ([0, 0, 0, 1], [0, 1, 1, 1]):
        assert s.metrics(np.array(yy), p, [np.arange(4)])["minority_recall"] == 100


def test_derived():
    y = np.arange(6) % 2
    preds = {k: y.astype(float) for k in s.CFG["keys"]}
    preds["S_Shuffle_00"] = preds["S_Wrong2"] = 1.0 - y
    row = s.unit(preds, y, np.arange(6), np.ones(6))
    assert row["S_Shuffle"]["ACC"] == 95 and row["S_WrongAvg"]["ACC"] == 50
    assert b"-0.0" not in s.dump({"x": [-0.0, np.float64(-0.0)]})
    with pytest.raises(ValueError):
        s.dump([float("nan")])


def test_bootstrap():
    rows = {d: [F((i - 2) * (d[0] + 1), 10**22 + 1) for i in range(5)] for d in s.DIR}
    result = s.summarize(rows, s.draws(5))
    assert len(result) == 21
    a = np.random.default_rng(14011).integers(5, size=(4, 2000, 5))
    b = np.random.default_rng(14012).integers(5, size=(2000, 5))
    for prefix, draw in [("", a), ("sync_", np.stack([b] * 4))]:
        samples = sorted(
            F(
                int(sum((i + 1) * (draw[i, j] - 2).sum() for i in range(4))),
                20 * (10**22 + 1),
            )
            for j in range(2000)
        )
        assert result["macro"][prefix + "low"] == (samples[49] + 39 * samples[50]) / 40
        assert (
            result["macro"][prefix + "high"]
            == (39 * samples[1949] + samples[1950]) / 40
        )
    x = np.repeat([-39, 1], [50, 1950])
    assert s.quantiles(np.tile(x, 2), 1)[0] == 0
    rows[0, 1][0] = None
    assert s.summarize(rows, s.draws(5))["macro"]["point"] is None


@pytest.mark.parametrize(
    "v,status", [(F(1, 10**30), "PASS"), (F(-1), "FAIL"), (None, "UNEVALUABLE")]
)
def test_gates(v, status):
    pairs = {
        a + "-" + b: {
            "drop_best_dir": v,
            **{m: {k: dict(point=v, low=v, high=v) for k in s.GROUP} for m in s.MET},
        }
        for a, b in s.CFG["comparisons"]
    }
    out = s.gates(pairs)
    for host in ["S", "S_E1"]:
        assert all(
            x == status
            for k, x in out[host]["local_status"].items()
            if k.startswith("Gate")
        )
    assert "Gate6" not in out["S_E1"]["local_status"]
    assert set(out["Gate5"]) == {"S_E1"}
    if status == "PASS":
        pairs["S_Full-S_Level"]["ACC"]["macro"]["low"] = 0
        assert s.gates(pairs)["S"]["effective_status"]["Gate4"] == "PASS"
        pairs["S_Full-S_E37"]["drop_best_dir"] = 0
        assert (
            s.gates(pairs)["S"]["eligible_level_only"]
            and s.gates(pairs)["S"]["effective_status"]["Gate4"] == "NOT_ENTERED"
        )
        assert out["S"]["effective_status"]["Gate1L"] == "NOT_APPLICABLE"
        pairs["S_Full-S_E37"]["drop_best_dir"] = v
        pairs["S_Full-S_E37"]["BA"]["macro"]["high"] = None
        main = s.gates(pairs)["S"]
        assert main["effective_status"]["Gate1"] == "UNEVALUABLE"
        for k in ("Gate2", "Gate3", "Gate4"):
            assert main["local_status"][k] == "PASS"
            assert main["effective_status"][k] == "NOT_ENTERED"
        assert main["effective_status"]["Gate6"] == "PASS"


def test_s_only_plan():
    cfg = s.CFG
    assert s.TRACKS == ("S",)
    keys = set(cfg["keys"])
    assert len(keys) == len(cfg["keys"]) == cfg["outputs_per_unit"] == 86
    assert all(k.startswith("S_") for k in keys)
    assert set(cfg["derived"]) == {
        "S_WrongAvg", "S_Shuffle", "S_E1_WrongAvg", "S_E1_Shuffle"
    }
    for spec in cfg["derived"].values():
        assert set(spec["members"]) <= keys
    pairs = set(map(tuple, cfg["comparisons"]))
    assert len(pairs) == len(cfg["comparisons"]) == 24
    assert ("S_E37", "S_E1") in pairs
    assert all(set(pair) <= keys | set(cfg["derived"]) for pair in pairs)

    def check_pairs(node):
        if isinstance(node, dict):
            if "pair" in node:
                assert tuple(node["pair"]) in pairs
            for child in node.values():
                check_pairs(child)
        elif isinstance(node, list):
            for child in node:
                check_pairs(child)

    check_pairs(cfg["decision_gates"])
