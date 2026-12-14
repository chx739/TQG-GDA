"""Synthetic-only checks for stats0. No repository or dataset dependencies."""
import json
import numpy as np
import pytest
from stats0 import evaluate


def fixture():
    rng = np.random.default_rng(394)
    return [
        dict(s=s, t=t, seed=i, m=rng.integers(-3, 4, size=(7, 4+2*t)),
             y=np.tile([0, 1], t+2))
        for s in range(4) for t in range(4) if s != t for i in range(3)
    ]


def test_extremes_ties_and_direction():
    units = fixture()
    for u in units:
        u["y"] = np.array([0, 0, 1, 1])
        u["m"] = np.zeros((7, 4))
        u["m"][0] = [0, 1, 1, 2]
        u["m"][3] = [-1, -1, 1, 1]
        u["m"][4] = [1000, 1000, -1000, -1000]
        u["m"][5] = [0, 0, 1e-40, 1e-40]
    z = evaluate(units, "N")
    scores = z["units"]["0-N0-N1"]
    assert scores["R13"]["auc"] == 87.5 and scores["R13"]["acc"] == 75
    assert scores["R14"] == dict(acc=50, auc=50, nll=np.log(2))
    assert scores["R17"]["nll"] == 1000
    assert scores["R18"]["acc"] == scores["R18"]["auc"] == 100
    assert z["paired"]["R16-R14"]["nll"]["direction_wtl"] == [12, 0, 0]
    assert z["paired"]["R17-R14"]["nll"]["unit_wtl"] == [0, 0, 36]
    assert z["paired"]["R16-R14"]["nll"]["ci"][1] < 0
    assert z["paired"]["R16-R14"]["acc"]["ci"] == [50, 50]
    assert z["paired"]["R19-R14"]["auc"]["unit_wtl"] == [0, 36, 0]
    assert z["paired"]["R16-R13"]["acc"]["directions"]["N0->N1"] == 25


def test_single_class_auc_and_serialization():
    units = fixture()
    for u in units:
        u["y"][:] = 0
    z = evaluate(units, "P")
    assert z["macro"]["R19"]["auc"] is None
    assert z["directions"]["P0->P1"]["R19"]["auc"] is None
    assert z["paired"]["R19-R14"]["auc"]["ci"] is None
    assert z["paired"]["R19-R14"]["auc"]["unit_wtl"] == [0, 0, 0]
    assert json.dumps(z, allow_nan=False) == json.dumps(evaluate(units[::-1], "P"), allow_nan=False)


def literal_scores(row, y):
    pos, neg = row[y == 1], row[y == 0]
    auc = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg])
    return [100 * np.mean((row > 0) == y), 100 * auc,
            np.log(1 + np.exp((1 - 2*y)*row)).mean()]


def test_paired_macro_and_source_seed_bootstrap():
    units = fixture()
    z = evaluate(units)
    assert len(z["units"]) == 36 and len(z["directions"]) == 12 and len(z["macro"]) == 7
    a = np.array([[literal_scores(row, u["y"]) for row in u["m"]] for u in units])
    a = a.reshape(4, 3, 3, 7, 3)  # source, target within source, seed, arm, metric
    expected = a.mean(axis=2).mean(axis=(0, 1))
    for i in range(7):
        np.testing.assert_allclose(list(z["macro"][f"R{i+13}"].values()), expected[i], atol=1e-12)
    assert set(z["paired"]) == {f"R{i}-R{j}" for i in range(13,20) for j in range(13,i)}
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    interaction = a[:, :, :, 5] - a[:, :, :, 0]
    # Average over targets before sampling. This works only with shared source draws.
    per_source = interaction.mean(axis=1)
    boot = np.mean([per_source[s][draws[s]].mean(axis=1) for s in range(4)], axis=0)
    for j, name in enumerate(("acc", "auc", "nll")):
        r = z["paired"]["R18-R13"][name]
        x = interaction[..., j]
        np.testing.assert_allclose(r["ci"], np.percentile(boot[:, j], [2.5, 97.5]), atol=1e-12)
        np.testing.assert_allclose(r["mean"], x.mean(), atol=1e-12)
        np.testing.assert_allclose(r["seeds"], x.mean(axis=(0, 1)), atol=1e-12)
        np.testing.assert_allclose(r["by_source"], x.mean(axis=(1, 2)), atol=1e-12)
        np.testing.assert_allclose(r["leave_one_source"], [np.delete(x, i, 0).mean() for i in range(4)], atol=1e-12)
        np.testing.assert_allclose(list(r["directions"].values()), x.mean(axis=2).ravel(), atol=1e-12)
        for key, diff in [("direction_wtl", x.mean(axis=2)), ("unit_wtl", x)]:
            signed = diff if j != 2 else -diff
            assert r[key] == [np.sum(signed > 1e-12), np.sum(abs(signed) <= 1e-12), np.sum(signed < -1e-12)]


@pytest.mark.parametrize("error", ["missing", "duplicate", "diagonal", "seed", "nonfinite", "label", "shape"])
def test_reject_invalid(error):
    u = fixture()
    if error == "missing":
        u.pop()
    elif error == "duplicate":
        u[-1] = u[0]
    elif error == "diagonal":
        u[0]["s"] = u[0]["t"]
    elif error == "seed":
        u[0]["seed"] = 0.
    elif error == "nonfinite":
        u[0]["m"] = u[0]["m"].astype(float)
        u[0]["m"][0, 0] = np.inf
    elif error == "label":
        u[0]["y"][0] = 2
    else:
        u[0]["m"] = u[0]["m"][:-1]
    with pytest.raises(ValueError):
        evaluate(u)
