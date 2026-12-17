from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flow11 import *


def test_model_routes():
    for s, t, i, h in units():
        out = outputs(s, t, i, h)
        others = sorted(set(D) - {s, t})
        p = "" if h == "Main" else "Strong_"
        for j, u in enumerate(others, 1):
            assert out[p + "Wrong" + str(j)] == job(s, i, p + "Target", u)
        assert len(set(out.values())) == len(out)
    for h in C["tracks"]:
        names = {job(*a) for s in D for n in (1, 2) for a in tasks(s, n) if track(a[2]) == h}
        assert len(names) == C["fit_counts_by_track"][h]
        assert len([k for k in names if "Native" in k]) == (
            36 if h == "Main" and C["batch"] == "A" else 12
        )


def test_reject_cross_track():
    with pytest.raises(ValueError):
        validate_state(
            dict(dataset=ID, track="Strong", seed=0, source=0, key="Strong_Init"), 0, 0, "Init"
        )


def test_wrong_order_before_labels():
    row = dict(routes=outputs(0, 1, 2, "Main"), ids=[0, 1], edge_counts=[2, 3])
    row["routes"]["Wrong1"] = row["routes"]["Wrong2"]
    with pytest.raises(ValueError, match="routing"):
        validate_pred(row, 0, 1, 2, "Main", [0, 1], [2, 3])
    row["routes"] = outputs(0, 1, 2, "Main")
    with pytest.raises(ValueError, match="order"):
        validate_pred(row, 0, 1, 2, "Main", [1, 0], [2, 3])
