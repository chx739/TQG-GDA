"""No dataset inputs. Synthetic fixtures include unbounded scores and degenerate tasks."""
import copy
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pytest

import ledger12
from stats12 import FITS, KEYS, METHODS, METRICS, PAIRS, auc, metrics_for_unit
from stats12_diag import association, decompose, tasks
from stats12_pairs import DIRECTIONS, aggregate, qualification, wtl

ROOT = Path(__file__).resolve().parents[1]
SHA = "b" * 64


def plan(name="NCI1"):
    return json.loads((ROOT/"datasets"/name/"plan.json").read_text())


def fixture(domain_counts=(15, 16, 17, 18)):
    rng = np.random.default_rng(831)
    units = []
    for s, t in DIRECTIONS:
        for seed in range(3):
            n = domain_counts[t]
            ids = (max(domain_counts)+2)*t+np.arange(n)
            edges = np.arange(n)//2
            y = ids % 2
            p = rng.random(n)
            scores = {k: p.copy() for k in KEYS}
            c = .13
            r = rng.normal(0, .15, n)
            r -= r.mean()
            E = rng.uniform(-1, 1, (n, 4))
            w = np.array([.2, .1, 0., -.3])
            families = [1, 2, 11, 12]
            b = np.zeros(4)
            detail = dict(u=E@w, E=E, families=families, b=b, rhoS=w, w_star=w,
                          components={k: dict(c=c, r=r) for k in FITS})
            for k in FITS:
                scores[k] = p+c+r
            scores.update(Direct=p+E@w, BiasOnly=p+c, GraphOnly=p+r,
                          Wrong1=y.astype(float), Wrong2=1.-y)
            source = dict(M=4, n_families=4, static_lr=2, single_class=False,
                          R_S=.3, R_span=.5, permutation=dict(median=.1, p95=.2, upper_tail=.03),
                          effective_rank=3., shares={"1": 1.}, max_share=1., drop_R_S={"1": .05},
                          columns=[dict(family=f, b=0., reason=None) for f in families])
            aux = ledger12.auxiliary(E > 0, (E > 0)-E, families, b)
            scale = {k: dict(std=1.) for k in ("vS", "vT", "Full_vS", "DualScale_vS", "DualScale_vT")}
            transfer = dict(scale=dict(scale, saturation=.3), arms={}, fallback=None,
                            target_single_class=0, checks={})
            blind = dict(source_aux=aux, target_aux=aux, transfer=transfer, epochs=2)
            holdout = dict(reason=None, n_families=2, columns=[dict(family=11), dict(family=12)],
                           summary=dict(gain_zero=.2, gain_direct=.1))
            units.append(dict(seed=seed, s=s, t=t, ids=ids, edges=edges, y=y, scores=scores, detail=detail,
                              source_diag=source, blind_diag=blind, holdout=holdout))
    return units


@pytest.fixture(scope="module")
def files():
    return ledger12.score(plan(), fixture(), SHA)


def test_dimensions_and_order(files):
    config = json.loads((ROOT/"configs/plan.json").read_text())
    assert config["keys"] == list(KEYS)
    assert config["comparisons"] == list(map(list, PAIRS))
    assert len(KEYS) == 17 and len(METHODS) == 18 and len(PAIRS) == 34
    units = fixture()
    np.random.default_rng(81).shuffle(units)
    for row in units:
        row["scores"] = dict(reversed(list(row["scores"].items())))
    assert ledger12.score(plan(), units, SHA) == files
    assert set(files) == {"REPORT.md", "results_units.json", "results_aggregate.json", "diagnostic_summary.json"}
    agg = json.loads(files["results_aggregate.json"])
    assert len(agg["strata"]) == 19
    assert agg["predictions"] == 612
    assert agg["costs"]["total"]["aux"] == 48
    for layer in [*agg["strata"].values(), *agg["groups"].values()]:
        assert len(layer["pairs"]) == 34 and len(layer["methods"]) == 18
        for row in layer["pairs"].values():
            assert set(row) == set(METRICS)
        for ref, v in layer["public"].items():
            assert v == pytest.approx(np.mean([plan()["public_acc_pct"][ref][d] for d in layer["directions"]]))
    assert agg["strata"]["macro"]["public"]["DisRFM-H"] == pytest.approx(69.7)
    assert agg["groups"]["hard"]["directions"] == plan()["hard_directions"]
    assert SHA in files["REPORT.md"].decode()
    diag = json.loads(files["diagnostic_summary.json"])
    assert len(diag["blind"]["units"]) == len(diag["posthoc"]["units"]) == 36
    assert agg["mechanism"]["coverage_above_p95"] == 4


def test_bound_seed_bootstrap_and_influence(files):
    rows = json.loads(files["results_units.json"])["units"]
    agg = json.loads(files["results_aggregate.json"])
    rng = np.random.default_rng(81011)
    draws = rng.integers(3, size=(4, 2000, 3))
    for m in METRICS:
        x = np.array([u["methods"]["Full"][m]-u["methods"]["Strong"][m] for u in rows]).reshape(4, 3, 3)
        samples = np.mean([x[s, j][draws[s]].mean(axis=1) for s in range(4) for j in range(3)], axis=0)
        result = agg["strata"]["macro"]["pairs"]["Full-Strong"][m]
        assert result["ci"] == pytest.approx(np.percentile(samples, [2.5, 97.5]))
        assert result["delta"] == pytest.approx(x.mean())
        inf = result["influence"]
        for i in range(4):
            assert inf["drop_source"][i] == pytest.approx(np.delete(x, i, 0).mean())
        for i in range(3):
            assert inf["drop_seed"][i] == pytest.approx(np.delete(x, i, 2).mean())
    assert wtl(np.array([1e-12, -1e-12, -1.]), True) == [1, 2, 0]


def test_wrong_is_mean_of_metrics(files):
    for row in json.loads(files["results_units.json"])["units"]:
        v = row["methods"]
        assert v["WrongAvg"] == dict(ACC_pct=50., AUC_pct=50., within_bin_AUC_pct=50., raw_MSE=.5)
        assert "WrongAvg" not in row["buckets"]
        assert [row["donors"][k]["domain"] for k in ("Wrong1", "Wrong2")] == sorted(
            {0, 1, 2, 3}-{row["s"], row["t"]})
        for k in KEYS:
            r = v[k]
            assert r["ACC_pct"] - v["Strong"]["ACC_pct"] == pytest.approx(100*(r["fixed"]-r["broken"])/r["n"])


def test_auc_ties_translation_and_weighting():
    y = np.array([1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    x = np.array([.7, .5, .5, -.1, .8, .8, .6, 1.2, .5, .5, .5, .5])
    scores = dict.fromkeys(KEYS, x)
    scores.update(BiasOnly=x+2.**55, Full=x+2.**55)
    out, bins = metrics_for_unit(y, np.arange(12), np.zeros(12, int), scores)
    direct = np.mean([(a > b)+.5*(a == b) for a in x[y == 1] for b in x[y == 0]])
    for k in KEYS:
        assert out[k]["AUC_pct"] == pytest.approx(100*direct)
        assert out[k]["within_bin_AUC_pct"] == pytest.approx(100*3.5/7)
        assert bins[k][2]["auc"]["pct"] is None
    assert out["Strong"]["ties_at_threshold"] == 6
    assert out["Full"]["translation"]["direct_auc"]["pct"] == 50.
    assert out["BiasOnly"]["translation"]["changed_neighbors"] > 0
    assert auc(np.array([1, 0]), np.array([np.nextafter(.5, 1), .5]))["pct"] == 100.


def test_missing_pair_denominators():
    units = fixture()
    for r in units:
        if r["t"] == 0:
            r["y"] = np.zeros_like(r["ids"])
    out = ledger12.score(plan("PROTEINS"), units, SHA)
    agg = json.loads(out["results_aggregate.json"])
    a = agg["strata"]["macro"]["pairs"]["Full-Strong"]["AUC_pct"]
    assert a["delta"] is a["ci"] is None
    assert a["valid_directions"] == 9 and a["valid_units"] == 27
    assert agg["groups"]["hard"]["directions"] == plan("PROTEINS")["hard_directions"]


def test_opposite_columns_permutation_constant_and_partial():
    e = np.arange(8.)
    item = dict(E=np.column_stack([e, -e, e, np.zeros(8)]), rhoS=np.array([.1, .2, 0., .5]),
                w_star=np.array([.25, -.125, .1, 0.]), families=[1, 1, 2, 3], b=[-.5, 0., .5, .5])
    r = tasks(item, e)
    assert r["relationship"]["weighted_sign"] == pytest.approx(2/3)
    assert r["relationship"]["zero"] == r["relationship"]["undefined"] == 1
    assert r["weight"]["sign_rate"] == 1.
    assert [z["column"] for z in r["opposite"]] == [1]
    assert tasks(item, e[::-1])["opposite"][0]["column"] == 0
    assert association(np.zeros(8), e)["spearman"] is None
    assert association(e, e, np.zeros(8))["weighted_sign"] is None
    assert association(e, -e)["pearson"] == pytest.approx(-1.)


def test_energy_can_exceed_alignment():
    p = np.full(4, .5)
    y = np.arange(4) % 2
    r = (y-p)*3
    v = decompose(y, p, p+r+.1, .1, r)
    assert v["excessive"] and v["graph_gain"] == pytest.approx(-.75)
    assert v["total"] == pytest.approx(-.76)
    with pytest.raises(ValueError):
        decompose(y, p, p+r, .1, r)


def test_reject_wrong_shape_identity_and_nonfinite():
    rows = fixture()
    for bad in (rows[:-1], rows[:-1]+[rows[0]]):
        with pytest.raises(ValueError, match="distinct"):
            ledger12.score(plan(), bad, SHA)
    rows[0]["scores"]["Full"][0] = np.nan
    with pytest.raises(ValueError, match="FP64"):
        ledger12.score(plan(), rows, SHA)


def test_sequential_decision_and_no_substitution(files):
    agg = json.loads(files["results_aggregate.json"])
    pairs = agg["strata"]["macro"]["pairs"]
    def change(row, value, key="delta"):
        row[key] = float(value)
        row["exact_"+key] = str(value)

    def lower(row, value):
        row["ci"][0] = float(value)
        row["exact_ci"][0] = str(value)

    for v in pairs.values():
        change(v["ACC_pct"], 1)
        v["ACC_pct"].update(ci=[.01, 2.], exact_ci=["1/100", "2"])
    main = pairs["Full-Strong"]["ACC_pct"]
    main["direction_wtl"] = [5, 0, 7]
    main["negative_directions"] = 7
    change(main["influence"], 0, "without_best")
    for k in METRICS[1:3]:
        change(agg["groups"]["hard"]["pairs"]["Full-Strong"][k], .001)
    assert qualification(agg, [])["concentration"]
    change(main["influence"], Fraction(1, 10**20), "without_best")
    assert not qualification(agg, [])["concentration"]
    lower(main, 0)
    assert not qualification(agg, [])["gain"]
    lower(main, Fraction(1, 10**20))
    assert qualification(agg, [])["gain"]
    change(main, 1-Fraction(1, 10**20))
    assert main["delta"] == 1. and not qualification(agg, [])["gain"]
    change(main, 1)
    change(main, Fraction(1, 10**20))
    assert qualification(agg, [])["positive"]
    change(main, Fraction(-1, 10**20))
    assert not qualification(agg, [])["positive"]
    change(main, 1)
    assert not qualification(agg, ["fallback"])["complete"]
    inputs = {k: dict(copy.deepcopy(agg), dataset=k) for k in ("NCI1", "PROTEINS", "Mutagenicity")}
    assert ledger12.decide(inputs)["ranking"] == ["NCI1", "PROTEINS"]
    a, b = [inputs[k]["strata"]["macro"]["pairs"] for k in ("NCI1", "PROTEINS")]
    change(inputs["NCI1"]["groups"]["hard"]["pairs"]["Full-Strong"]["AUC_pct"], 0)
    lower(b["Full-WrongAvg"]["ACC_pct"], 0)
    assert ledger12.decide(inputs)["ranking"] == []
    change(b["Full-Strong"]["ACC_pct"], .999999)
    lower(a["Full-WrongAvg"]["ACC_pct"], 0)
    assert ledger12.decide(inputs)["stop"] == ["wrong"]
    change(a["Full-Strong"]["ACC_pct"], .99)
    assert not ledger12.decide(inputs)["practical"]
    del a["Full-Direct"]
    assert ledger12.decide(inputs)["missing"] == ["NCI1"]
    del inputs["Mutagenicity"]
    assert ledger12.decide(inputs)["status"] == "证据不完整"


def test_zero_column_fallback_and_holdout_partition():
    rows = fixture()
    for row in rows:
        if row["s"] == 0:
            row["source_diag"].update(single_class=True, n_families=0, M=0, static_lr=0, R_S=None,
                                      R_span=None, permutation=None, columns=[], shares={}, max_share=None,
                                      drop_R_S={}, reason="single_class")
            n = len(row["ids"])
            row["scores"] = dict.fromkeys(KEYS, np.ones(n))
            row["detail"].update(E=np.zeros((n, 0)), u=np.zeros(n), rhoS=[], w_star=[], families=[], b=[],
                                 components={k: dict(c=0., r=np.zeros(n)) for k in FITS})
            row["blind_diag"].update(source_aux=[], target_aux=[])
            row["blind_diag"]["transfer"].update(fallback="single-class source")
            row["holdout"].update(n_families=0, reason="no held columns", summary=None, columns=[])
        elif row["s"] == 1:
            row["holdout"].update(n_families=1, reason="one family", columns=[dict(family=11)])
    files = ledger12.score(plan("Mutagenicity"), rows, SHA)
    agg = json.loads(files["results_aggregate.json"])
    assert agg["holdout_counts"] == {"0": 9, "1": 9, "2": 18}
    assert agg["mechanism"]["measures"]["both.gain_direct"]["n"] == 6
    assert agg["mechanism"]["coverage_tested"] == 3
    assert len(agg["fallbacks"]) == 9 and not agg["qualification"]["complete"]
    assert agg["costs"]["total"]["static_lr"] == 6
    data = json.loads(files["diagnostic_summary.json"])["posthoc"]["units"]["M0->M1#0"]
    assert data["partial"] is None and data["graph"]["r"]["pearson"] is None
    assert data["near"]["n"] == 0 and data["far"]["n"] == 16
    assert data["tasks"]["relationship"]["n"] == 0


def test_svd_control_and_id_ties():
    from stats12_diag import posthoc

    row = fixture()[0]
    y, edges, scores, detail = (row[k] for k in ("y", "edges", "scores", "detail"))
    p = scores["Strong"]
    ids = row["ids"][::-1]
    detail["u"] = np.zeros(len(y))
    scores["Direct"] = p
    out = posthoc(y, ids, edges, scores, detail)
    assert out["quartiles"]["u"][0]["e"] == pytest.approx(np.mean((y-p)[-4:]))
    design = np.column_stack((np.ones(len(y)), p, np.log1p(edges)))
    rem = np.eye(len(y)) - design @ np.linalg.pinv(design, rcond=1e-12)
    r = detail["components"]["Full"]["r"]
    assert out["partial"] == pytest.approx(np.corrcoef(rem@r, rem@(y-p))[0, 1])
    assert out["graph"]["delta"]["pearson"] == pytest.approx(out["graph"]["r"]["pearson"])


def test_direction_ties_and_seed_incompleteness():
    from stats12_pairs import influence

    x = np.zeros((12, 3))
    x[:2] = 1
    x[2:4] = -1
    names = [str(d) for d in DIRECTIONS]
    assert influence(x, names, False)["best"] == names[0]
    assert influence(x, names, True)["best"] == names[2]
    x[1, 2] = np.nan
    result = influence(x, names, False)
    assert result["best"] is None
    assert result["drop_seed"] == [None, None, 0.]


@pytest.mark.parametrize("dataset,m", [("NCI1", 514), ("PROTEINS", 142), ("Mutagenicity", 543)])
def test_exact_real_size_cancellation(dataset, m):
    """Reproduce decision.py with synthetic scores only, including both ranking metrics."""
    cfg = plan(dataset)
    rows = []
    for s, t in DIRECTIONS:
        n = cfg["domain_counts"][t]
        ids = np.arange(n)
        y = ids % 2

        def predict(correct):
            return np.where((ids < correct) == (y == 1), .55, .45)

        base = m if not t else n//2
        for i in range(3):
            full = predict(base)
            p = predict(base + ([-1, 1, 0][i] if (s, t) == (1, 0) else 0))
            # Direct permutes the same three outcomes, so both AUC differences cancel too.
            direct = predict(base + ([1, 0, -1][i] if (s, t) == (1, 0) else 0))
            scores = dict.fromkeys(KEYS, p)
            scores.update(Full=full, GraphOnly=full, Direct=direct)
            methods, _ = metrics_for_unit(y, ids, ids % 53, scores)
            rows.append(dict(methods=methods))
    agg = aggregate(cfg, rows)
    assert not qualification(agg, [])["positive"]
    for layer in (*agg["strata"].values(), *agg["groups"].values()):
        main = layer["pairs"]["Full-Strong"]["ACC_pct"]
        assert main["delta"] == 0 and main["exact_delta"] == "0" and main["left"] == main["right"]
        for metric in METRICS[:3]:
            assert layer["pairs"]["Direct-Strong"][metric]["exact_delta"] == "0"
    inf = agg["strata"]["macro"]["pairs"]["Full-Strong"]["ACC_pct"]["influence"]
    assert inf["best"] == f"{dataset[0]}0->{dataset[0]}1" and inf["without_best"] == 0
    assert inf["drop_source"] == [0]*4
    expected = Fraction(100, 24*cfg["domain_counts"][0])
    assert inf["exact_drop_seed"] == [str(-expected), str(expected), "0"]


def count_rows(ns, gain, donor=lambda s, t, i: (0, 0)):
    """Count-level fixtures for rational boundaries, with no graph allocation."""
    rows = []
    for s, t in DIRECTIONS:
        n = ns[t]
        base = n//2
        pairs = base*(n-base)
        for i in range(3):
            def method(correct_diff):
                return dict(n=n, fixed=max(0, correct_diff), broken=max(0, -correct_diff),
                            fn=0, fp=n-base-correct_diff, positive_rate=.5, raw_MSE=.25,
                            auc=dict(pairs=pairs, wins2=pairs+correct_diff),
                            within_pairs=pairs//3, within_wins2=pairs//3+correct_diff)
            methods = dict.fromkeys(KEYS, method(0))
            a, b = donor(s, t, i)
            methods.update(Full=method(gain(s, t, i)), Wrong1=method(a), Wrong2=method(b),
                           WrongAvg=dict(raw_MSE=.25))
            rows.append(dict(methods=methods))
    return rows


def test_exact_wrong_mean_source_binding_and_large_denominators():
    ns = [1027, 1029, 1085, 279]

    def gain(s, t, i):
        return (s+1)*(i-1) + t

    def donors(s, t, i):
        return s-i, i+t+1

    agg = aggregate(plan(), count_rows(ns, gain, donors))
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    for index, metric in enumerate(METRICS[:3]):
        values = []
        for s, t in DIRECTIONS:
            n = ns[t]
            pairs = (n//2)*(n-n//2)
            factor = [Fraction(100, n), Fraction(50, pairs), Fraction(50, pairs//3)][index]
            values.append([factor*(gain(s, t, i)-Fraction(sum(donors(s, t, i)), 2)) for i in range(3)])
        for layer in [agg["strata"]["macro"], agg["groups"]["hard"], agg["strata"]["up"]]:
            indices = [j for j, (s, t) in enumerate(DIRECTIONS) if f"N{s}->N{t}" in layer["directions"]]
            d = 3*len(indices)
            pair = layer["pairs"]["Full-WrongAvg"][metric]
            assert Fraction(pair["exact_delta"]) == sum(sum(values[j]) for j in indices)/d
            # Independent order statistics from raw source draws and arbitrary precision sums.
            samples = sorted(sum(values[j][i] for j in indices for i in draws[DIRECTIONS[j][0], r])/d
                             for r in range(2000))
            expected = [(samples[49]+39*samples[50])/40, (39*samples[1949]+samples[1950])/40]
            assert list(map(Fraction, pair["exact_ci"])) == expected


def test_touching_zero_and_exact_one_pp():
    from stats12_exact import linear_limits

    # Linear interpolation between nonzero order statistics must return exactly zero.
    for sign in (1, -1):
        a = np.array([[-39]*50+[1]*1950], dtype=object)*sign
        assert linear_limits(a, 1)[0][0 if sign == 1 else 1] == 0

    def gain(s, t, i):
        return 36 if (s, t, i) == (0, 1, 0) else 0

    agg = aggregate(plan(), count_rows([100]*4, gain))
    pair = agg["strata"]["macro"]["pairs"]["Full-Strong"]["ACC_pct"]
    assert pair["exact_delta"] == "1" and pair["exact_ci"][0] == "0"
    assert not qualification(agg, [])["gain"] and not qualification(agg, [])["wrong"]
    agg = aggregate(plan(), count_rows([100]*4, lambda s, t, i: 1))
    assert qualification(agg, [])["gain"]


def test_strict_micro_signs_and_hard_auc_cancellation():
    # The two hard directions have almost identical denominators. Both signed
    # differences are below the W/T/L tolerance and must retain their signs.
    n = 1_000_000_000
    for sign in (1, -1, 0):
        ns = [n, 1031, 1087, n+sign]
        rows = count_rows(ns, lambda s, t, i: int((s, t) == (3, 0))-int((s, t) == (0, 3)))
        agg = aggregate(plan(), rows)
        q = qualification(agg, [])
        assert q["positive"] == q["ranking"] == (sign > 0)
        assert q["hard_negative"] == [sign < 0]*2
        assert all(np.sign(delta) == sign and abs(delta) < 1e-12 for delta in q["hard_delta"])
        assert agg["strata"]["macro"]["pairs"]["Full-Strong"]["ACC_pct"]["exact_delta"] == str(
            Fraction(100, 12)*(Fraction(1, n)-Fraction(1, n+sign)))


def test_concentration_seven_losses_tied_best_and_zero_remaining():
    # +7, +7, seven losses of one and three ties. The two +7 pp
    # directions use different target sizes and tie exactly.
    ns = [100, 200, 300, 400]
    changes = [7, 7] + [-1]*7 + [0]*3
    rows = count_rows(ns, lambda s, t, i: changes[DIRECTIONS.index((s, t))]*(ns[t]//100))
    agg = aggregate(plan(), rows)
    main = agg["strata"]["macro"]["pairs"]["Full-Strong"]["ACC_pct"]
    assert main["direction_wtl"] == [2, 3, 7]
    assert main["influence"]["best"] == "N0->N1"
    assert main["influence"]["exact_without_best"] == "0"
    assert agg["sensitivity"]["drop_N0->N1"]["exact_primary_delta"] == "0"
    assert qualification(agg, [])["concentration"]
