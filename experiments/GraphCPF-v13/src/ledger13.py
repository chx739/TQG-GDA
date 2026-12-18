"""In-memory deterministic V13 scoring. Caller verifies all receipts before entry."""
from fractions import Fraction
import json
import re
import numpy as np

from ledger13_decision import cross_dataset, qualify
from report13 import render
from stats13 import METRICS, UNITS, direction, oracle, require, score_unit
from stats13_diag import diagnostics
from stats13_pairs import aggregate


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, str):
        require(not x.startswith("/"), "private absolute path")
    if isinstance(x, float) and x == 0:
        return 0.0
    return x


def encode(x):
    return (json.dumps(clean(x), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False)+"\n").encode()


def validate(cfg, units, labels, synthetic):
    require(type(synthetic) is bool, "synthetic must be boolean")
    benchmark = cfg.get("benchmark_full", False)
    require(benchmark is False or (synthetic is True and benchmark is True),
            "benchmark_full is reserved for synthetic scoring")
    require(set(units) == set(UNITS) and set(labels) == set(range(4)), "unit coverage")
    domains, by_id = {}, {}
    for key in UNITS:
        s, t, i = key
        row = units[key]
        require(set(row["tracks"]) == {"U"}, "only unified U allowed")
        ids, edges = np.asarray(row["ids"]), np.asarray(row["edges"])
        n = 32 if synthetic and not benchmark else cfg["domain_counts"][t]
        require(ids.shape == edges.shape == (n,) and ids.dtype.kind in "iu" and
                edges.dtype.kind in "iu" and edges.min() >= 0 and ids.min() >= 0, "domain")
        if t in domains:
            require(np.array_equal(ids, domains[t][0]) and np.array_equal(edges, domains[t][1]),
                    "domain order")
        else:
            domains[t] = ids, edges
            y = np.asarray(labels[t])
            require(y.shape == ids.shape and np.isin(y, [0, 1]).all(), "labels")
            require(len(set(ids)) == n and set(ids).isdisjoint(by_id), "graph ids")
            by_id.update(zip(ids, y))
    return domains, by_id


def history_rows(cfg, data):
    require(data["dataset"] == cfg["dataset"] and len(data["units"]) == 36, "history dataset")
    require([(r["s"], r["t"], r["seed"]) for r in data["units"]] == list(UNITS), "history order")
    return [r["methods"] for r in data["units"]]


def check_anchor(methods, anchor):
    result = {}
    for k, old in (("E1", "Strong"), ("AnswerDirect", "AnswerDirect")):
        errors = result[k] = {}
        for m in METRICS[:3]:
            a, b = methods[k][m], anchor[old][m]
            if a is None and b is None:
                errors[m] = None
            else:
                require(a is not None and b is not None and abs(a-b) < 1e-10, "history "+k+" "+m)
                errors[m] = a-b
    return result


def search_summary(cfg, plan, domains, track, s, lock):
    require((lock["dataset"], lock["track"], lock["source"]) == (cfg["dataset"], track, s),
            "lock identity")
    ids, edges = domains[s]
    order = np.lexsort((ids, edges))
    n = len(ids)//8
    cut = len(order) - n
    for side, ix in zip(("low", "H", "high"), (order[:n], order[n:cut], order[cut:])):
        require(np.array_equal(lock["ids"][side], ids[np.sort(ix)]), "lock split")
    if lock["available"]:
        require(n > 0, "empty validation must use fallback")
        acc, nll = {}, {}
        require(set(lock["metrics"]) == set(lock["means"]) == set(plan["search"]["candidates"]),
                "lock coverage")
        for k, rows in lock["metrics"].items():
            require([(r["seed"], r["side"]) for r in rows] ==
                    [(i, side) for i in range(3) for side in ("low", "high")], "validation order")
            correct = sum(round(r["ACC_pct"]*n/100) for r in rows)
            acc[k] = Fraction(100*correct, 6*n)
            nll[k] = sum(r["NLL"] for r in rows)/6
            aucs = [r["AUC_pct"] for r in rows]
            require(lock["means"][k] == dict(ACC_pct=float(acc[k]), NLL=nll[k],
                    AUC_pct=None if None in aucs else sum(aucs)/6), "validation means")
        best = max(acc.values())
        keep = [k for k in acc if best-acc[k] <= Fraction(3, 20)]
        minimum = min(nll[k] for k in keep)
        tied = [k for k in keep if nll[k]-minimum <= 1e-12]
        require(lock["selected"] == ("H09" if "H09" in tied else min(tied)), "selection")
    else:
        require(lock["selected"] == "H09" and not lock["metrics"] and not lock["means"], "fallback")
    return {k: lock[k] for k in ("available", "selected", "metrics", "means", "reason", "selection")
            if k in lock}


def score_track(cfg, plan, units, labels, domains, by_id, anchors, locks, tr, synthetic, draws):
    search = {str(s): search_summary(cfg, plan, domains, tr, s, locks[tr, s]) for s in range(4)}
    rows, graph_correct, fallbacks = [], [], []
    diags, all_scores = {}, {}
    for j, key in enumerate(UNITS):
        s, t, i = key
        name = direction(cfg["dataset"], s, t)
        data = units[key]["tracks"][tr]
        d = diags[key] = data["diag"]
        ids, edges = domains[t]
        y = np.asarray(labels[t], float)
        scores = all_scores[key] = {k: np.asarray(v) for k, v in data["scores"].items()}
        require(set(scores) == set(plan["keys_per_track"]), "70 score keys")
        require(all(x.dtype == np.float64 and x.shape == ids.shape and np.isfinite(x).all()
                    for x in scores.values()), "finite FP64 scores")
        selected = search[str(s)]["selected"]
        tuned = scores["Full" if selected == "H09" else selected]
        require(d["selected"] == selected and scores["Tuned"].tobytes() == tuned.tobytes(), "Tuned")
        require(np.array_equal(d["ids"], ids) and all(np.array_equal(d[k], scores[k])
                for k in ("E4", "Full")), "target probe identity")
        uid = name+"#"+str(i)
        if not d["available"]:
            require(np.array_equal(scores["Full"], scores["E4"]), "invalid fallback")
            fallbacks.append(uid)
        methods, groups = score_unit(y, ids, edges, scores)
        anchor = (dict(Strong=methods["E1"], AnswerDirect=methods["AnswerDirect"])
                  if synthetic else anchors[j])
        errors = check_anchor(methods, anchor)
        graph_correct.append(np.logical_or.reduce(
            [(scores["E4" if k == "G22" else k] >= .5) == y for k in plan["fixed_actions"]]).sum())
        rows.append(dict(s=s, t=t, seed=i, direction=name, id=uid, history_delta=errors,
                         methods=methods, buckets=groups, fallback=not d["available"]))
    outside, summary = diagnostics(cfg, plan, domains, diags, all_scores, rows, by_id, synthetic)
    summary["oracle"] = oracle(rows, graph_correct)
    agg, primary, layers = aggregate(cfg, plan, rows, outside, draws)
    for s, entry in search.items():
        table = agg["strata"]["source"+s]["methods"]
        entry["target"] = {k: {m: table["Full" if k == "H09" else k][m] for m in METRICS}
                           for k in plan["search"]["candidates"]}
    unavailable = [s for s, lock in search.items() if not lock["available"]]
    gates = qualify(agg["strata"]["macro"]["pairs"], bool(fallbacks), bool(unavailable))
    agg.update(search=search, qualification=gates, fallbacks=fallbacks, search_fallbacks=unavailable)
    return rows, agg, summary, primary, layers


def score_files(cfg, plan, units, labels, history, locks, blind_sha, *, synthetic=False):
    require(re.fullmatch("[a-f0-9]{64}", blind_sha), "blind sha256")
    require(set(locks) == {(tr, s) for tr in "U" for s in range(4)}, "search locks")
    require(history is None if synthetic else history is not None and set(history) == {"U"},
            "verified history required only for formal scoring")
    domains, by_id = validate(cfg, units, labels, synthetic)
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    meta = dict(dataset=cfg["dataset"], synthetic=synthetic, benchmark_full=cfg.get("benchmark_full", False),
                blind_sha256=blind_sha,
                unit_count=36, predictions=2520, K=0, domain_counts=[len(domains[t][0]) for t in range(4)])
    agg = dict(meta, reference=cfg["reference"], tracks={}, statistics=plan["statistics"])
    summary = dict(meta, tracks={})
    primary, rows = {}, {}
    for tr in "U":
        anchors = None if synthetic else history_rows(cfg, history[tr])
        rows[tr], agg["tracks"][tr], summary["tracks"][tr], primary[tr], layers = score_track(
            cfg, plan, units, labels, domains, by_id, anchors, locks, tr, synthetic, draws)
    combined = []
    for u in rows["U"]:
        item = {k: u[k] for k in ("s", "t", "seed", "direction", "id")}
        item["methods"] = {tr+"/"+k: v for tr, r in (("U", u),) for k, v in r["methods"].items()}
        item["tracks"] = {tr: {k: r[k] for k in ("history_delta", "buckets", "fallback")}
                          for tr, r in (("U", u),)}
        combined.append(item)
    return {"REPORT.md": render(agg, summary).encode(), "results_units.json": encode(dict(meta, units=combined)),
            "results_aggregate.json": encode(agg), "diagnostic_summary.json": encode(summary)}
