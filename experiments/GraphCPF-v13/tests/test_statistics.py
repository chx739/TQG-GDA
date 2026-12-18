"""CPU-only V13 ledger fixtures. Synthetic probes and labels only."""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pytest

from ledger13 import check_anchor, cross_dataset, encode, score_files, search_summary
from ledger13_decision import decide, qualify
from stats13 import METRICS, UNITS, auc, oracle, percentages, score_unit
from stats13_diag import association, gains
from stats13_pairs import influence, intervals, point, wtl

ROOT = Path(__file__).resolve().parents[1]


def test_empty_validation_reconstruction_keeps_all_training_ids():
    ids = np.array([4, 2, 9, 7, 5, 6, 3])
    domains = {0: (ids, np.arange(len(ids))[::-1])}
    cfg = {"dataset": "NCI1"}
    lock = dict(dataset="NCI1", track="U", source=0, available=False, selected="H09",
                metrics={}, means={}, reason="empty_validation",
                ids=dict(low=[], H=ids.tolist(), high=[]))
    assert search_summary(cfg, {}, domains, "U", 0, lock)["reason"] == "empty_validation"
    with pytest.raises(ValueError, match="empty validation"):
        search_summary(cfg, {}, domains, "U", 0, dict(lock, available=True))


def test_hand_calculation_threshold_wrongavg_auc_brier():
    y = np.array([1, 0, 1, 1, 0, 0, 1])
    p = np.array([.5, .5, .2, .8, .1, .1, .4])
    scores = dict(E4=p, Full=p, Wrong1=y.astype(float), Wrong2=1.-y, AnswerDirect=y*3.-1)
    m, groups = score_unit(y, np.arange(7), np.ones(7), scores)
    r = m["E4"]
    assert r["correct"] == 4 and r["fp"] == 1 and r["fn"] == 2
    assert r["Brier"] == pytest.approx((.25+.25+.64+.04+.01+.01+.36)/7)
    assert r["auc"]["pairs"] == 12 and r["auc"]["wins2"] == 19
    assert r["within_pairs"] == 4 and r["within_wins2"] == 5
    assert r["within_bin_AUC_pct"] == 62.5
    assert [groups[k]["Full"]["n"] for k in ("small", "mid", "large")] == [3, 2, 2]
    assert m["AnswerDirect"]["outside"] == 1 and m["AnswerDirect"]["Brier"] == 0
    assert m["AnswerDirect"]["NLL"] == pytest.approx(-np.log(1-1e-6))
    assert m["WrongAvg"]["ACC_pct"] == 50 and m["WrongAvg"]["Brier"] == .5
    assert percentages(m)["WrongAvg"] == (50, 50, 50)
    assert auc(y, np.ones(7))["pct"] == 50
    assert auc(np.ones(7), p)["pct"] is None


def test_shift_preserves_original_order_and_empty_denominator():
    y = np.array([0, 1, 1])
    p = np.array([np.nextafter(.5, 0), .5, .5])
    full = np.ones(3)
    d = (full-p).mean()
    m, groups = score_unit(y, np.arange(3), np.arange(3),
                           dict(E4=p, Full=full, Wrong1=p, Wrong2=full, Centered=full-d, BiasOnly=p+d))
    assert auc(y, p+d)["pct"] == 50
    assert m["BiasOnly"]["AUC_pct"] == 100 and m["Centered"]["AUC_pct"] == 50
    assert m["WrongAvg"]["within_bin_AUC_pct"] is None
    assert m["Full"]["within_pairs"] == 0
    assert groups["rest"]["Full"]["reason"] == "empty_bin"
    assert association(np.ones(2), p[:2])["reason"] == "constant"
    assert gains([], {})["joint"] is None


def test_exact_resampling_and_deleted_direction():
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    x = np.zeros((12, 3, 2), dtype=object)
    huge = 10**21+1
    for j in range(12):
        for i in range(3):
            x[j, i, 0] = Fraction((1, 2, -3)[j%3]*(i+1), huge)
            x[j, i, 1] = Fraction((j-4)*(i-1), j+1)
    limits = dict(intervals(x, draws, {"macro": list(range(12))}))["macro"]
    assert limits[0] == [0, 0]
    brute = sorted(sum(x[j, a, 1] for j in range(12) for a in draws[j//3, b])/36 for b in range(2000))
    assert limits[1] == [(brute[49]+39*brute[50])/40, (39*brute[1949]+brute[1950])/40]
    assert point(x[:, :, 0]) == 0
    x[:, :, 0] = Fraction(0)
    x[0, :, 0] = Fraction(1)
    assert influence(x[:, :, 0], list(range(12)), False)["exact_without_best"] == "0"
    x[0, :, 0] = np.nan
    assert point(x[:, :, 0]) is None
    assert wtl(np.array([1., 1e-13, .1]), True) == [0, 1, 2]


def test_oracle_hierarchy_and_ties():
    rows = []
    for s, t, i in UNITS:
        keys = ["E4" if a == b == 2 else f"G{a}{b}" for a in range(5) for b in range(5)]
        methods = {k: dict(n=10, correct=1) for k in keys}
        for key in (f"G0{s}", f"G1{t}", f"G3{i}"):
            methods[key]["correct"] = 2+s
        rows.append(dict(methods=methods))
    upper = oracle(rows, [9]*36)
    assert [r["ACC_pct"] for r in upper.values()] == sorted(r["ACC_pct"] for r in upper.values())
    assert upper["graph"]["ACC_pct"] == 90
    for r in rows:
        for v in r["methods"].values():
            v["correct"] = 1
    assert oracle(rows, [1]*36)["global"]["choices"] == ["G22"]


def test_chain_does_not_splice_primary_or_supplement():
    yes = dict(performance=True, strong=True, target=True, response=True, tuned=True,
               operations=dict.fromkeys(("Simple", "Matched", "OnlyR", "OnlyD", "Constant"), True),
               dominated_by_E36=False)
    data = dict(NCI1=dict(yes, target=False), PROTEINS=dict(yes, strong=False), Mutagenicity=yes)
    assert decide(data)["target"] == []
    data["PROTEINS"]["strong"] = True
    r = decide(data)
    assert r["response"] == ["PROTEINS"] and not r["replicated"]
    data["NCI1"]["performance"] = None
    assert decide(data)["status"] == "paused" and not decide(data)["response"]


def test_history_and_canonical_encoding():
    anchor = {m: 0. for m in METRICS[:3]}
    rows = dict(E1=anchor, AnswerDirect=anchor)
    check_anchor(rows, dict(Strong=anchor, AnswerDirect=anchor))
    for delta in (1e-10, 1e-9):
        with pytest.raises(ValueError, match="history"):
            check_anchor(rows, dict(Strong=dict(anchor, ACC_pct=delta), AnswerDirect=anchor))
    assert encode({"a": np.array([-0.0])}) == b'{"a":[0.0]}\n'
    with pytest.raises(ValueError):
        encode([np.nan])


def fixture():
    cfg = json.loads((ROOT/"datasets/NCI1/plan.json").read_text())
    plan = json.loads((ROOT/"configs/plan.json").read_text())
    rng = np.random.default_rng(54)
    labels = {t: np.arange(32)%2 for t in range(4)}
    units, locks = {}, {}
    ids = np.arange(128).reshape(4, 32)
    edges = np.arange(32)
    zeros = np.zeros(32)
    topo = dict.fromkeys("rho zeta cos2_R cos2_D valid_R valid_D".split(), zeros)
    topo.update(nodes=edges+1, edges=edges, components=zeros+1, covered=zeros+1)
    val = dict(ACC_pct=50., NLL=.75, AUC_pct=50.)
    cells = [dict(val, seed=i, side=x) for i in range(3) for x in ("low", "high")]
    candidates = plan["search"]["candidates"]
    for tr in "U":
        for s in range(4):
            locks[tr, s] = dict(dataset="NCI1", track=tr, source=s, selected="H09", available=True,
                                metrics=dict.fromkeys(candidates, cells), means=dict.fromkeys(candidates, val),
                                ids=dict(H=ids[s, 4:-4], low=ids[s, :4], high=ids[s, -4:]), reason="tie")
        for s, t, i in UNITS:
            row = units.setdefault((s, t, i), dict(ids=ids[t], edges=edges, tracks={}))
            scores = {k: rng.random(32) for k in plan["keys_per_track"]}
            full, base = scores["Full"], scores["E4"]
            shift = (full-base).mean()
            scores.update(Tuned=full, Centered=full-shift, BiasOnly=base+shift)
            coef = rng.random((32, 2))*.4
            diag = dict(ids=ids[t], E4=base, Full=full, selected="H09", available=True, topology=topo,
                        rho_range=[0, 0], rho_delta=0., rho_out=False, query=[], validation=[],
                        training=dict(overlap=[], coverage=0., counts=zeros, valid=[], policies={}),
                        coef=coef, coefs={"Full": coef}, plus=coef, minus=coef, masked_score=full,
                        masked_coef=coef, terms=np.zeros((32, 2, 4)), margin_delta={}, max_changed={},
                        operators=dict.fromkeys(("cos_R_D", "norm_R", "norm_D"), np.ones((32, 4))),
                        members={k: rng.random((32, 4)) for k in "zero R+ R- D+ D- ++ +- -+ --".split()},
                        wrong={f"Wrong{j}": dict(coef=coef, donor=d)
                               for j, d in enumerate(sorted(set(range(4))-{s, t}), 1)},
                        **dict.fromkeys(("delta", "lo", "hi", "scale", "g"), np.zeros((2, 5))))
            row["tracks"][tr] = dict(scores=scores, diag=diag)
    return cfg, plan, units, labels, None, locks, "a"*64


def test_full_synthetic_deterministic_files():
    args = fixture()
    first = score_files(*args, synthetic=True)
    assert set(first) == {"REPORT.md", "results_units.json", "results_aggregate.json", "diagnostic_summary.json"}
    assert first == score_files(*args, synthetic=True)
    agg = json.loads(first["results_aggregate.json"])
    rows = json.loads(first["results_units.json"])["units"]
    assert len(rows) == 36 and all(len(row["methods"]) == 71 for row in rows)
    assert agg["predictions"] == 2520
    for track in agg["tracks"].values():
        assert len(track["strata"]) == 19
        for layer in track["strata"].values():
            assert len(layer["pairs"]) == 142 and len(layer["methods"]) == 71
            assert all(set(pair) == set(METRICS) for pair in layer["pairs"].values())
        p = track["strata"]["macro"]["pairs"]
        assert p["Tuned-Full"]["ACC_pct"]["exact_ci"] == ["0", "0"]
        assert not qualify(p, True, False)["performance"]
    assert set(agg["tracks"]) == {"U"} and "S_minus_U_Full_minus_E4" not in agg
    costs = {"NCI1": {"U": dict(Full=3, E36=4)}}
    cross = cross_dataset(dict(NCI1=agg, PROTEINS=dict(agg, dataset="PROTEINS")), costs)
    assert cross["U"]["deployment"]["NCI1"]["E36"]["saved"] == .25
    assert set(cross) == {"U"}
    cfg, plan, units, _, _, locks, _ = args
    locks["U", 0]["selected"] = "H00"
    with pytest.raises(ValueError, match="selection"):
        search_summary(cfg, plan, {0: (np.arange(32), np.arange(32))}, "U", 0, locks["U", 0])
    with pytest.raises(ValueError, match="verified history"):
        score_files(*args)


def test_unavailable_layer_and_strict_decision_boundaries():
    from stats13_pairs import contrasts
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    x = np.full((12, 3, 1), Fraction(1), dtype=object)
    x[0, 1, 0] = np.nan
    result = {label: row for label, _, row in contrasts(
        x, draws, {"macro": list(range(12)), "complete": [1]}, list(range(12)), False)}
    assert result["macro"]["delta"] is None and result["macro"]["ci"] is None
    assert result["macro"]["valid_directions"] == 11 and result["complete"]["delta"] == 1
    plan = json.loads((ROOT/"configs/plan.json").read_text())
    def evidence():
        return dict(delta=1., exact_delta="1", ci=[1., 1.], exact_ci=["1", "1"],
                    influence=dict(without_best=1., exact_without_best="1"))
    pairs = {a+"-"+b: {k: evidence() for k in METRICS[:3]} for a, b in plan["pairs_per_track"]}
    assert qualify(pairs, False, False)["strong"]
    pairs["Full-E4"]["ACC_pct"].update(ci=[0., 1.], exact_ci=["0", "1"])
    assert not qualify(pairs, False, False)["strong"]
    pairs["Full-E36"]["ACC_pct"].update(ci=[-.25, 1.], exact_ci=["-1/4", "1"])
    assert qualify(pairs, False, False)["quality"]["E36"]
    pairs["Full-E4"]["AUC_pct"].update(delta=None, ci=None)
    assert qualify(pairs, False, False)["performance"] is None


@pytest.mark.parametrize("dataset", ["PROTEINS", "NCI1", "Mutagenicity"])
def test_benchmark_full_only_for_explicit_synthetic(dataset):
    from ledger13 import validate
    cfg = json.loads((ROOT/f"datasets/{dataset}/plan.json").read_text())
    bench = dict(cfg, benchmark_full=True)

    def inputs(counts):
        ids = np.split(np.arange(sum(counts)), np.cumsum(counts)[:-1])
        units = {key: dict(ids=ids[key[1]], edges=np.ones(counts[key[1]], int),
                           tracks={"U": {}}) for key in UNITS}
        return units, {t: ids[t]%2 for t in range(4)}

    small, full = inputs([32]*4), inputs(cfg["domain_counts"])
    validate(cfg, *small, synthetic=True)
    small[0][UNITS[0]]["tracks"]["S"] = {}
    with pytest.raises(ValueError, match="only unified"):
        validate(cfg, *small, synthetic=True)
    del small[0][UNITS[0]]["tracks"]["S"]
    validate(bench, *full, synthetic=True)
    with pytest.raises(ValueError, match="domain"):
        validate(bench, *small, synthetic=True)
    with pytest.raises(ValueError, match="domain"):
        validate(cfg, *full, synthetic=True)
    with pytest.raises(ValueError, match="benchmark_full"):
        validate(bench, *full, synthetic=False)
    with pytest.raises(ValueError, match="benchmark_full"):
        validate(dict(cfg, benchmark_full=1), *full, synthetic=True)
    with pytest.raises(ValueError, match="boolean"):
        validate(bench, *full, synthetic=1)
