"""§8.2 group 6. CPU, synthetic labels only. No file or history access beyond plans."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import ledger11 as ledger
from stats11 import (
    INDEX,
    DIRECTIONS,
    TU,
    decide,
    cross_dataset,
    summarize,
    strata,
    estimates,
    grid_summary,
    wtl,
)
from stats11_diag import spearman, clipping

PLAN = json.loads((BASE / "configs/plan.json").read_text())


def config(name):
    return json.loads((BASE / "datasets" / name / "plan.json").read_text())


def synthetic(name):
    cfg = config(name)
    yn = np.arange(8) % 2
    rng = np.random.default_rng(37)
    units = []
    diag = dict(smoke=True, refs={}, units=[])
    gradient = {k: 1.0 for k in ("native", "replay", "combined", "difference", "cosine")}
    gain = dict(
        clip_lower=0,
        clip_upper=0,
        clip_graphs=0,
        clip_denominator=9,
        eligible_graphs=6,
        graphs=8,
        log_mean=0.1,
        log_rms=0.2,
        raw_mean=0.1,
        raw_rms=0.2,
        operator_strength=0.01,
        alpha=0.4,
        identity=0.2,
        donors=7,
    )
    samples = [
        dict(
            epoch=e,
            gain=gain,
            layers=[dict(eta=0.01, E0=0.2, eta_B=0.03, hidden=0.04, negative=0.02)],
            readout=0.02,
            margin_abs=0.2,
            margin_delta=0.1,
            flip=0.01,
            gradient=dict(encoder=gradient, head=gradient, all=gradient),
        )
        for e in (1, 2)
    ]
    epochs = [
        dict(steps=1, bce_native=0.5, bce_replay=0.5, lr_first=lr, lr_last=lr) for lr in (3e-4, 3e-5)
    ]
    for k in cfg["keys"]:
        if "Wrong" not in k and not k.endswith("Init"):
            diag["refs"][k] = dict(
                track="Strong" if k.startswith("Strong_") else "Main",
                key=k,
                samples=samples,
                overall=gain,
                drift=0.1,
                epochs=epochs,
                steps=2,
            )
    for s, t, i in INDEX:
        margins = {k: rng.normal(size=8) for k in cfg["keys"]}
        margins["Wrong1"] = 4 * (2 * yn - 1)
        margins["Wrong2"] = 1 - 2 * yn
        margins["Native"] = np.array([0, 0.5, -0.5, 1, -1, 1, -1, 1])
        units.append(
            dict(
                source=s,
                target=t,
                seed=i,
                y=yn,
                ids=t * 8 + np.arange(8),
                edge_counts=yn,
                margins=margins,
            )
        )
        probes = {}
        for track in cfg["tracks"]:
            ks = (1, 2, 4) if track == "Main" and name in TU else (1,)
            probes[track] = dict(
                track=track,
                samples=[
                    dict(
                        epoch=e,
                        kappa=k,
                        layers=[
                            dict(eta_target=0.1 * t, eta_source=0.1 * s, cosine=None, difference=0.2)
                        ],
                    )
                    for e in (1, 2)
                    for k in ks
                ],
            )
        diag["units"].append(
            dict(source=s, target=t, seed=i, arms={k: k for k in diag["refs"]}, probes=probes)
        )
    diag["pretraining"] = []
    for i in range(12):
        key = f"init-{i}"
        diag["pretraining"].append(key)
        diag["refs"][key] = dict(
            key="Init", initial_sha256="a" * 64, final_sha256="b" * 64, steps=2, epochs=epochs
        )
    spectral = {
        k: dict(mean=0.5)
        for k in ("n", "edges", "c", "isolates", "positive_count", "repeated", "positive_mean")
    }
    diag["domains"] = [dict(**spectral, deciles=[dict(mean=0.5)] * 9) for _ in range(4)]
    return cfg, units, diag


def test_tied_auc_grouped_ap_ece_and_zero():
    y = np.array([1, 0, 1, 0])
    z = np.array([2.0, 2.0, 1.0, 0.0])
    m, wins = ledger.metrics(y, z, True)
    assert wins == 2.5 and m["auc"] == 62.5 and m["acc"] == 75
    assert m["ap"] == pytest.approx(100 * (0.5 + 2 / 3) / 2)
    p = 1 / (1 + np.exp(-z))
    assert m["brier"] == pytest.approx(((p - y) ** 2).mean())
    assert m["nll"] == pytest.approx(-np.log(np.where(y, p, 1 - p)).mean())
    assert m["ece"] == pytest.approx((abs(2 * p[0] - 1) + abs(p[2] - 1) + 0.5) / 4)
    assert ledger.metrics(np.ones(2, int), np.array([0.0, 0.0]))[0]["auc"] is None
    assert ledger.metrics(np.array([0, 1]), np.array([1000.0, -1000.0]))[0]["ece"] == 1
    assert spearman(range(12), range(11, -1, -1), 1)["rho"] == pytest.approx(-1)
    assert spearman([0] * 12, range(12))["rho"] is None


@pytest.mark.parametrize("name", (*TU, "molhiv"))
def test_score_coverage_byte_stability_and_diagnostics(name):
    cfg, units, diag = synthetic(name)
    sha = "a" * 64
    files = ledger.score(cfg, PLAN, units, diag, sha)
    diag["units"].reverse()
    for u in units:
        u["margins"] = dict(reversed(u["margins"].items()))
    assert ledger.score(cfg, PLAN, units[::-1], diag, sha) == files
    manifest = json.loads(files["diagnostic_manifest.json"])
    assert manifest["files"] == {
        k: hashlib.sha256(b).hexdigest() for k, b in files.items() if k != "diagnostic_manifest.json"
    }
    assert manifest["units"] == 36 and manifest["predictions"] == (1224 if name in TU else 288)
    assert b"rescored" not in files["REPORT.md"] and b"/home/" not in files["REPORT.md"]
    a = json.loads(files["results_aggregate.json"])
    rows = json.loads(files["results_units.json"])["units"]
    assert len(rows) == 36 and len(a["arms"]) == cfg["outputs_per_unit"] + len(cfg["tracks"])
    assert rows[0]["metrics"]["WrongAvg"]["acc"] == 50
    assert rows[0]["metrics"]["WrongAvg"]["auc"] == 50
    b = rows[0]["buckets"]["Main"]
    assert b["edges1"]["auc_missing"] == "single_class" and b["near"]["n"] == 3
    assert b["edges1"]["arms"]["Target"]["auc"] is None
    assert b["full"]["changes"]["Native"]["net"] == pytest.approx(
        0.08 * (rows[0]["metrics"]["Target"]["acc"] - rows[0]["metrics"]["Native"]["acc"])
    )
    assert len(a["pairs"]) == cfg["comparisons"]
    assert len(a["diagnostics"]["pretraining"]) == 12
    assert a["diagnostics"]["arms"]["Target"]["total_steps"] == 72
    assert len(a["arms"]["Target"]["acc"]) == 19
    assert sum(x["fits"] for x in a["diagnostics"]["arms"].values()) == (672 if name in TU else 132)
    if name in TU:
        assert len(a["grid"]["cells"]) == 9 and len(a["kappa"]) == 6 and len(a["increments"]) == 3
        assert len([k for k in a["pairs"] if k.count("Strong_") == 2]) == 9
        assert len([k for k in a["pairs"] if k.count("Strong_") == 1]) == 5
        assert a["references"]["DisRFM-H"]["differences"]["Target"]["0->1"] is not None
    else:
        assert not a["increments"] and not a["kappa"] and not any("Strong" in k for k in a["arms"])
        assert a["references"]["DisRFM-H"]["differences"]["Target"]["0->1"] is None
        assert b["full"]["changes"]["Native"]["net_pairs"] == pytest.approx(
            0.16 * (rows[0]["metrics"]["Target"]["auc"] - rows[0]["metrics"]["Native"]["auc"])
        )


def test_strict_history_and_failures():
    orig = dict(acc=50.0, auc=60.0, nll=0.0)
    assert ledger.check_history(orig, dict(orig, nll=1e-9), False)["nll"] == 1e-9
    for bad in (None, dict(orig, nll=1.01e-9), dict(orig, auc=np.nan), dict(orig, acc=0.5)):
        with pytest.raises(ValueError):
            ledger.check_history(orig, bad, False)
    cfg, units, diag = synthetic("NCI1")
    with pytest.raises(ValueError):
        ledger.score(cfg, PLAN, units[:-1] + units[:1], diag, "0" * 64)
    units[-1]["ids"] = units[-1]["ids"][::-1]
    with pytest.raises(ValueError, match="order"):
        ledger.score(cfg, PLAN, units, diag, "0" * 64)
    d = diag["refs"]["Target"]["overall"]
    with pytest.raises(ValueError):
        clipping([dict(d, clip_lower=1)], "Target")


def test_missing_domain_invalidates_macro():
    cfg, units, diag = synthetic("molhiv")
    for r in units:
        if r["target"] == 0:
            r["y"] = np.zeros(8, int)
    a = json.loads(ledger.score(cfg, PLAN, units, diag, "a" * 64)["results_aggregate.json"])
    assert not a["complete"] and "decision" not in a and a["arms"]["Target"]["auc"]["macro"] is None


def test_independent_all_strata_bootstrap():
    x = np.random.default_rng(94).normal(size=(12, 3))
    got = summarize({"x": x.flatten()}, "s>t")["x"]
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    assert strata("s>t")["up"] == strata("s<t")["down"] == [3, 6, 7, 9, 10, 11]
    for name, idx in strata("s>t").items():
        data = np.stack([x[i][draw[DIRECTIONS[i][0]]] for i in idx])
        np.testing.assert_allclose(
            got[name]["ci"], np.percentile(data.mean((0, 2)), [2.5, 97.5]), atol=1e-14
        )
        np.testing.assert_allclose(got[name]["seeds"], x[idx].mean(0))
        assert got[name]["directions"] == wtl(x[idx].mean(1))
    np.testing.assert_allclose(
        got["macro"]["synchronous"], np.percentile(x.mean(0)[draw[0]].mean(1), [2.5, 97.5])
    )
    np.testing.assert_allclose(got["macro"]["omit_seed"], [np.delete(x, i, 1).mean() for i in range(3)])
    np.testing.assert_allclose(
        got["macro"]["omit_source"], [np.delete(x, range(3 * i, 3 * i + 3), 0).mean() for i in range(4)]
    )
    assert wtl(np.array([-1e-12, 1e-12, 2e-12])) == [1, 2, 0]


def test_all_derived_rows():
    cfg, units, _ = synthetic("NCI1")
    rng = np.random.default_rng(3)
    xs = {k: rng.normal(size=36) for k in cfg["keys"] + ["WrongAvg", "Strong_WrongAvg"]}
    rows = [dict(metrics={k: dict(acc=v[i]) for k, v in xs.items()}) for i in range(36)]
    a = estimates(cfg, PLAN, rows)
    derived = {}
    for q, x in zip(("Q1", "Q2", "Q6"), ("Native", "Source", "Init")):
        derived[q] = xs["Strong_Target"] - xs["Target"] - xs["Strong_" + x] + xs[x]
    for g in PLAN["search"]["grid"]:
        if g["kappa"] == 1:
            continue
        base = next(h for h in PLAN["search"]["grid"] if h["lr"] == g["lr"] and h["kappa"] == 1)
        t, s = (xs[g[k]] - xs[base[k]] for k in ("target", "source"))
        for key, v in zip(("delta_T", "delta_S", "D"), (t, s, t - s)):
            derived[(g["id"], key)] = v
    for key, v in derived.items():
        r = (a["increments"][key] if isinstance(key, str) else a["kappa"][key[0]][key[1]])["acc"]
        for i, (s, t) in enumerate(DIRECTIONS):
            np.testing.assert_allclose(r[f"{s}->{t}"]["seeds"], v[3 * i : 3 * i + 3], atol=1e-14)
        np.testing.assert_allclose(r["macro"]["ci"], summarize({"v": v}, cfg["up"])["v"]["macro"]["ci"])


def decisions():
    return {
        p
        + "Target-"
        + p
        + k: {"acc": {"macro": dict(mean=0.5, ci=[1e-16, 0.8], seeds=[1, 1, 0], directions=[7, 0, 5])}}
        for p in ("", "Strong_")
        for k in ("Native", "Source", "Mean", "Random", "WrongAvg", "Init")
    }


def test_all_decision_boundaries():
    rows = decisions()
    assert all(r["passed"] for r in decide(rows, "acc").values())
    for key, value in (
        ("mean", 0.499999999),
        ("directions", [6, 0, 6]),
        ("seeds", [1, 0, 0]),
        ("ci", [0, 0.9]),
    ):
        p = decisions()
        p["Target-Native"]["acc"]["macro"][key] = value
        d = decide(p, "acc")
        assert not d["Q1"]["passed"] and d["Q6"]["passed"]
        assert all(d[q]["passed"] is None for q in ("Q2", "Q3", "Q4", "Q5"))
        assert all(
            v["passed"] is None and all(v["criteria"].values())
            for v in decide(p, "acc", "Strong_").values()
        )
    for i, k in enumerate(("Source", "Mean", "Random", "WrongAvg", "Init"), 2):
        p = decisions()
        p["Target-" + k]["acc"]["macro"]["ci"] = [0.0, 1.0]
        assert decide(p, "acc")[f"Q{i}"]["passed"] is False


def test_neighbors_cannot_rescue_default():
    a = dict(arms={}, pairs=decisions())
    for g in PLAN["search"]["grid"]:
        t = g["target"]
        a["arms"][t] = {"acc": {"macro": {"mean": 80}}, "nll": {"macro": {"mean": 0.3}}}
        for b in (g["native"], g["source"], "Init"):
            a["pairs"].setdefault(t + "-" + b, {"acc": {"macro": {"mean": 0.7}}})
    assert grid_summary(PLAN, a, "acc")["stable"]
    a["pairs"]["Target-Native"]["acc"]["macro"].update(mean=-0.3, ci=[-0.5, -0.2])
    grid = grid_summary(PLAN, a, "acc")
    assert grid["count"] == 8 and not grid["stable"] and not decide(a["pairs"], "acc")["Q1"]["passed"]


def test_tu_only_verified_and_veto():
    ag = {
        k: dict(dataset=k, metric="acc", complete=True, smoke=False, pairs=decisions())
        for k in (*TU, "molhiv")
    }
    for a in ag.values():
        a["pairs"]["Target-Strong_Init"] = a["pairs"]["Target-Init"]
    ok = {k: True for k in ag}
    assert cross_dataset(ag, {**ok, "NCI1": False})["status"] == "pending"
    assert cross_dataset(ag, ok)["upgrade"]
    ag["NCI1"]["pairs"]["Target-Native"]["acc"]["macro"]["mean"] = 0.1
    ag["PROTEINS"]["pairs"]["Target-Init"]["acc"]["macro"]["ci"] = [0.0, 1.0]
    assert cross_dataset(ag, ok)["advance"] and not cross_dataset(ag, ok)["upgrade"]
    ag["NCI1"]["pairs"]["Target-Source"]["acc"]["macro"]["ci"] = [-2.0, -1e-16]
    assert not cross_dataset(ag, ok)["advance"] and cross_dataset(ag, ok)["veto"] == ["NCI1"]
