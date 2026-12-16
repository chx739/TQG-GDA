"""Shared design acceptance. Synthetic labels only, public references only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import ledger10
import stats10 as st

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())
DATASETS = ("Mutagenicity", "NCI1", "PROTEINS")


def dataset(name):
    return json.loads((ROOT / "datasets" / name / "plan.json").read_bytes())


def test_design_and_search():
    assert PLAN["design_version"] == "0.2"
    assert PLAN["dataset_order"] == list(DATASETS)
    assert PLAN["seeds"] == [0, 1, 2] and PLAN["K"] == 0
    assert PLAN["primary"] == "Full" and PLAN["task"] == "Edge Shift"
    assert PLAN["statistics"] == dict(
        primary_metric="ACC",
        metrics=["ACC", "AUC", "NLL"],
        positive="margin > 0",
        macro="equal_direction",
        strata=19,
        cluster="seed_within_source",
        replicates=2000,
        seed=81011,
        shape=[4, 2000, 3],
        quantiles=[0.025, 0.975],
        tie=1e-12,
    )
    assert PLAN["resources"]["planning_seconds"] == 36000
    assert PLAN["resources"]["reserve_seconds"] == 3600
    assert PLAN["resources"]["hard_wall_seconds"] is None
    assert PLAN["counts_per_dataset"] == dict(
        source_ssl=36,
        source_extra_ssl=12,
        target_ssl=108,
        neural_classifiers=936,
        linear_probes=180,
        units=36,
        outputs_per_unit=38,
        predictions=1368,
    )
    assert PLAN["classification"]["dual_ce"] == [0.5, 0.5]
    assert PLAN["epochs"] == dict(source=200, continuation=100, classification=200, checkpoint="last")
    assert PLAN["masking"]["fraction"] == 0.3 and PLAN["optimizer"]["lr"] == 0.001
    assert PLAN["model"]["adapter"]["rank"] == 16 and not PLAN["model"]["edge_attributes"]
    assert PLAN["search"]["exploratory_only"] and PLAN["search"]["mode"] == "one_factor_at_a_time"
    variants, pairs = {}, set()
    for param, points in dict(
        target_weight=dict(w025=0.25, w075=0.75),
        rank=dict(r8=8, r32=32),
        target_epochs=dict(t25=25, t50=50, t200=200),
        classifier_lr=dict(lr3e4=0.0003, lr3e3=0.003),
        mask_fraction=dict(m15=0.15, m50=0.50),
    ).items():
        for suffix, value in points.items():
            bases = ["Full"]
            if param != "target_weight":
                bases.append("TargetOnly")
                pairs.add(("Full_" + suffix, "TargetOnly_" + suffix))
            for base in bases:
                name = base + "_" + suffix
                variants[name] = dict(base=base, parameter=param, value=value)
                pairs.add((name, base))
    assert PLAN["search"]["variants"] == variants and len(variants) == 20
    assert len(set(PLAN["core"] + PLAN["diagnostic_outputs"] + list(variants))) == 38
    c = PLAN["contrasts"]
    assert len(c["H"]) == len(pairs) == 29 and set(map(tuple, c["H"])) == pairs
    assert c["Q1"] == [["Full", "TargetOnly"]] and c["Q2"] == [["Full", "DualSource"]]
    assert len({tuple(p) for v in c.values() for p in v}) == 45


@pytest.mark.parametrize(
    "name,table,key", zip(DATASETS, [22, 20, 18], ["D3W64.R1", "D2W64.R16", "D3W128.R2"])
)
def test_registered_public(name, table, key):
    ds = dataset(name)
    assert ds["metric"] == "ACC" and ds["K"] == 0 and ds["seeds"] == [0, 1, 2]
    assert ds["units"] == 36 and ds["outputs_per_unit"] == 38 and ds["predictions"] == 1368
    assert ds["history_score_only"]["key"] == key
    assert ds["reference"] == f"DisRFM Table {table}"
    assert ds["dataset_code"] == DATASETS.index(name) and ds["domain_prefix"] == name[0]
    assert not ds["edge_attributes"] and not ds["edge_categories"]
    for path in (
        "docs/disrfm_baseline.md",
        ds["history_score_only"]["path"],
        "experiments/GraphCPF-v10/configs/plan.json",
        "experiments/GraphCPF-v10/docs/EXPERIMENT_DESIGN.md",
    ):
        assert hashlib.sha256((ROOT.parents[1] / path).read_bytes()).hexdigest() == ds["pins"][path]
    text = (ROOT.parents[1] / "docs/disrfm_baseline.md").read_text()
    block = text.split(f"## Table {table}：{name} Edge Shift")[1].split("## Table")[0]

    def cells(title):
        return next(
            line.split(" | ")[1:13]
            for line in block.splitlines()
            if line.startswith("| " + title + " |")
        )

    for a in ("DisRFM-H", "DisRFM-E", "DisRFM-S"):
        assert ds["public_acc_pct"][a] == dict(
            zip(cells("Methods"), [float(v.split("±")[0]) for v in cells(a)], strict=True)
        )


def test_margin_ties_missing_and_stable_nll():
    y = np.array([0, 1, 1, 0])
    score = st.metrics(y, np.array([0.0, 0.0, 1.0, -1.0]))
    assert score["ACC"] == 75 and score["AUC"] == 87.5
    assert score["NLL"] == pytest.approx((np.log(2) + np.log1p(np.exp(-1))) / 2)
    assert st.metrics(y, np.zeros(4))["AUC"] == 50
    assert st.metrics(np.ones(2), np.array([-10000.0, 10000.0])) == dict(ACC=50, AUC=None, NLL=5000)
    assert st.wtl(np.array([-2e-12, -1e-12, 0, 1e-12, 2e-12, np.nan]), 1e-12) == [1, 3, 1]
    assert ledger10.fmt(-0.000001) == "0.0000" and ledger10.fmt(-1e-9, 6) == "0.000000"


def test_hand_buckets():
    ids = [8, 7, 3, 2, 1, 4, 6, 5]
    edges = [1, 2, 2, 2, 2, 3, 4, 4]
    # Ordered indices [0,4,3] [2,1,5] [7,6].
    y = np.array([1, 0, 1, 1, 1, 0, 0, 1])
    m = {a: np.zeros(8) for a in st.CONTROLS}
    m["Full"] = np.array([1, 1, 1, 0, 1, 0, 1, 0])
    err = st.errors(y, m, ids, edges)
    assert [r["n"] for r in err.values()] == [8, 3, 3, 2]
    assert err["small"]["scores"]["Full"]["AUC"] is None
    assert err["all"]["true_pct"] == 62.5 and err["all"]["pred_pct"]["Full"] == 62.5
    for a in st.CONTROLS:
        assert [v["changes"][a]["net"] for v in err.values()] == [1, 2, 0, -1]
        assert err["all"]["changes"][a] == dict(net=1, fixed=3, broken=2, delta_pp=12.5)


def test_cluster_sampling_by_hand():
    x = np.zeros((12, 3, 2, 3))
    # Same-source directions cancel exactly in each paired replicate.
    x[0, :, 0, :] = np.array([-1, 2, 5])[:, None]
    x[1, :, 0, :] = -x[0, :, 0, :]
    x[3, :, 0, :] = np.array([0, 0, 12])[:, None]
    x[:, :, 1, :] = 2 * x[:, :, 0, :]
    x[:3, :, :, 1] = np.nan
    a, b = st.summarize(x, st.strata("M"), PLAN["statistics"])
    assert a["ACC"]["source0"]["ci"] == [0, 0]
    assert a["ACC"]["macro"]["mean"] == pytest.approx(1 / 3)
    assert a["ACC"]["macro"]["seeds"] == [0, 0, 1]
    assert a["ACC"]["up"]["mean"] == pytest.approx(4 / 6)
    assert a["ACC"]["down"]["mean"] == 0
    assert a["AUC"]["source0"]["ci"] is None
    assert a["AUC"]["macro"]["valid"] == 9 and a["AUC"]["macro"]["mean"] == pytest.approx(4 / 9)
    assert a["NLL"]["macro"]["directions"] == [1, 9, 2]
    assert a["NLL"]["macro"]["units"] == [3, 29, 4]
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    for scope, s, values in (("M0->M1", 0, [-1, 2, 5]), ("M1->M0", 1, [0, 0, 12])):
        means = [sum(values[i] for i in triplet) / 3 for triplet in draws[s]]
        expected = np.percentile(means, [2.5, 97.5])
        assert a["ACC"][scope]["ci"] == pytest.approx(expected)
        assert b["ACC"][scope]["ci"] == pytest.approx(2 * expected)


def test_gate_sequential_and_cross():
    edge = dict(mean=0.5, ci=[1e-15, 1], directions=[7, 1, 4], seeds=[1e-12, 0.3, 1.2])
    assert st.gate(edge, PLAN)["meets"]
    for change in (
        dict(mean=np.nextafter(0.5, 0)),
        dict(ci=[0, 1]),
        dict(directions=[6, 2, 4]),
        dict(seeds=[0, 1e-12, 0.5]),
    ):
        assert not st.gate(edge | change, PLAN)["meets"]
    assert st.gate(edge | dict(ci=[-1, 0]), PLAN)["verdict"] == "未观察到统计确定增益"
    assert st.gate(edge | dict(ci=[-1, -1e-15]), PLAN)["verdict"] == "退化"

    def decision(low):
        return st.decide(
            {
                "Full-TargetOnly": {"ACC": {"macro": edge | dict(ci=[low, 1])}},
                "Full-DualSource": {"ACC": {"macro": edge}},
            },
            PLAN,
        )

    no, yes = decision(0), decision(0.01)
    assert no["Q2_descriptive_only"] and not no["supports"] and yes["supports"]
    verified = dict.fromkeys(DATASETS, yes)
    assert st.cross_dataset({}, PLAN) is None
    verified["NCI1"] = no
    assert st.cross_dataset(verified, PLAN)
    verified["NCI1"] = no | dict(veto=True)
    assert not st.cross_dataset(verified, PLAN)
    verified["NCI1"] = verified["PROTEINS"] = no
    assert not st.cross_dataset(verified, PLAN)


def fixture(ds):
    p = ds["domain_prefix"]
    rows, labels = [], {}
    names = PLAN["core"] + PLAN["diagnostic_outputs"] + list(PLAN["search"]["variants"])
    for s, t in st.DIRECTIONS:
        ids = list(range(10 * t, 10 * t + 8))
        labels.update({i: 0 if t == 0 else i % 2 for i in ids})
        for i in range(3):
            margin = {a: [0.0] * 8 for a in names}
            margin["Full"] = [1.0 if labels[g] else -1.0 for g in ids]
            grad = dict(
                epoch=1,
                ce=[0.1, 0.2],
                margin_gap=0.12,
                residual_ratio=[[0.1, 0.2, 0.3]] * 2,
                groups={"L1": dict(norms=[1, 2], cosine=[None, 0.5, -0.25][i])},
            )
            rec = dict(loss=0.123, accuracy=0.75, mse=None)
            src = dict(recovery={"LinearS": {"source": rec}}, fits={"Supervised": {"steps": 42}})
            align = dict(
                q_f64le_base64="private_matrix",
                rank=12,
                orth_error=1e-13,
                source=dict(before=0.5, after=0.1),
                target=dict(before=0.6, after=0.2),
            )
            diag = dict(
                gradient={"Full": [grad]},
                alignment={"Full": [align] * 4},
                recovery={"LinearS": {"target": rec}},
            )
            rows.append(
                dict(
                    unit=f"{i}-{p}{s}-{p}{t}",
                    s=s,
                    t=t,
                    seed=i,
                    ids=ids,
                    edges=[3, 1, 7, 7, 2, 5, 9, 17],
                    margin=margin,
                    diagnostic=diag,
                    source_diagnostic=src,
                )
            )
    return rows, labels


@pytest.mark.parametrize("name,h", zip(DATASETS, [74.31666666666666, 69.7, 75.375]))
def test_synthetic_render(name, h):
    ds = dataset(name)
    rows, labels = fixture(ds)
    history = json.loads((ROOT.parents[1] / ds["history_score_only"]["path"]).read_bytes())
    files = ledger10.render(PLAN, ds, rows, labels, history)
    assert files == ledger10.render(PLAN, ds, rows[::-1], labels, history)
    assert set(files) == {"REPORT.md", "results_units.json", "results_aggregate.json", "errors.json"}
    assert all(isinstance(v, bytes) and b"private_matrix" not in v for v in files.values())
    units = json.loads(files["results_units.json"])["units"]
    assert len(units) == len(json.loads(files["errors.json"])["units"]) == 36
    assert all(len(v["scores"]) == 38 for v in units.values())
    d = json.loads(files["results_aggregate.json"])
    assert d["dataset"] == name and len(d["arms"]) == 38 and len(d["pairs"]) == 45
    assert d["references"]["DisRFM-H"]["acc"]["macro"] == pytest.approx(h)
    assert len(d["references"]) == 4
    assert all(len(a[m]) == 19 for a in [*d["arms"].values(), *d["pairs"].values()] for m in st.METRICS)
    primary = d["pairs"]["Full-TargetOnly"]
    assert primary["ACC"]["macro"]["mean"] == 37.5
    assert primary["ACC"]["macro"]["directions"] == [9, 3, 0]
    assert primary["AUC"]["macro"]["valid_units"] == 27
    assert primary["AUC"]["macro"]["mean"] == 50
    assert primary["NLL"]["macro"]["units"] == [36, 0, 0]
    assert d["decision"]["supports"]
    diag = d["diagnostics"]
    assert diag["gradient"]["Full"][0]["groups"]["L1"] == dict(
        norms=[1, 2], valid=24, negative_pct=50, cosine_median=0.125
    )
    assert diag["alignment"]["Full"][3]["target_after"] == pytest.approx(0.2)
    assert diag["fits"]["Supervised"]["steps"] == 42
    assert all(k["valid"] == 36 for k in diag["recovery"]["LinearS"].values())
    assert [len(d["search"][k]) for k in ledger10.FACTORS] == [5, 3, 4, 3, 3]
    assert [a["full"] for a in d["search"]["target_weight"]] == [
        "PostTransfer",
        "Full_w025",
        "Full",
        "Full_w075",
        "TargetOnly",
    ]
    assert all(sum(p["default"] for p in grid) == 1 for grid in d["search"].values())
    assert all(a in files["REPORT.md"].decode() for a in [*d["arms"], *ledger10.FACTORS.values()])
    assert "— (0)" not in files["REPORT.md"].decode()
    assert "50.0000" in files["REPORT.md"].decode()


def test_incomplete_units_and_malformed_scores_rejected():
    ds = dataset("NCI1")
    rows, labels = fixture(ds)
    names = list(rows[0]["margin"])
    for bad in (rows[:-1], rows + [rows[0]], [rows[0] | {"unit": "0-M0-M1"}] + rows[1:]):
        with pytest.raises(ValueError):
            st.score_units(ds, bad, labels, names)
    with pytest.raises(ValueError):
        st.score_units(ds, rows, labels | {0: 2}, names)
    for bad in ([np.inf] * 8, [0.0] * 7, [[0.0]] * 8):
        rows[0]["margin"]["Full"] = bad
        with pytest.raises(ValueError):
            st.score_units(ds, rows, labels, names)
    del rows[0]["margin"]["Full"]
    with pytest.raises(ValueError):
        st.score_units(ds, rows, labels, names)


def test_boundary_render_without_diagnostics_or_auc():
    ds = dataset("Mutagenicity")
    rows, _ = fixture(ds)
    labels = {}
    for row in rows:
        n = 200
        start = n * row["t"]
        row["ids"] = list(range(start, start + n))
        labels.update(dict.fromkeys(row["ids"], 0))
        row["edges"] = [0] * n
        row["margin"] = {a: [1.0] * n for a in row["margin"]}
        row["margin"]["Full"][0] = 0.0
        row["diagnostic"] = row["source_diagnostic"] = {}
    history = json.loads((ROOT.parents[1] / ds["history_score_only"]["path"]).read_bytes())
    files = ledger10.render(PLAN, ds, rows, labels, history)
    agg = json.loads(files["results_aggregate.json"])
    q1 = agg["pairs"]["Full-TargetOnly"]
    assert q1["ACC"]["macro"]["ci"] == [0.5, 0.5]
    assert q1["AUC"]["macro"]["valid"] == 0
    assert q1["AUC"]["macro"]["mean"] is None
    assert agg["decision"]["supports"]
    assert "— (0)" in files["REPORT.md"].decode()
    assert agg["diagnostics"]["recovery"]["LinearS"]["source"]["valid"] == 0
