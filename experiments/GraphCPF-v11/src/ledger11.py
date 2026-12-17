"""Pure scorer. Only the post-freeze roles supply ordered labels and history."""

import hashlib
import json
import re
import numpy as np

from stats11 import (
    INDEX,
    DIRECTIONS,
    TU,
    require,
    estimates,
    decide,
    grid_summary,
    cross_dataset as cross_dataset,
)
from stats11_diag import diagnostic_summary
from stats11_report import render


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        + "\n"
    ).encode()


def ordered(rows):
    lookup = {}
    for r in rows:
        key = tuple(r[k] for k in ("source", "target", "seed"))
        require(all(type(i) is int for i in key) and key not in lookup, "unit identity")
        lookup[key] = r
    require(set(lookup) == set(INDEX), "unit coverage")
    return [lookup[k] for k in INDEX]


def ranking(y, z):
    """Return concordant pair equivalents, AUROC and grouped AP (both %)."""
    if not len(y):
        return None, None, None
    order = np.argsort(-z, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(z[order]) != 0) + 1]
    size = np.diff(np.r_[start, len(y)])
    pos = np.add.reduceat(y[order], start)
    p = pos.sum()
    n = len(y) - p
    ap = float(100 * np.sum(pos * pos.cumsum() / size.cumsum()) / p) if p else None
    if not p or not n:
        return None, None, ap
    neg = size - pos
    wins = float(pos @ (n - neg.cumsum() + 0.5 * neg))
    return wins, float(100 * wins / (p * n)), ap


def metrics(y, z, mol=False):
    wins, auc, ap = ranking(y, z)
    out = dict(acc=None, auc=auc, nll=None, brier=None, ece=None)
    if mol:
        out["ap"] = ap
    if len(y):
        p = np.exp(-np.logaddexp(0.0, -z))
        bins = np.minimum((10 * p).astype(int), 9)
        out.update(
            acc=float(100 * ((z > 0) == y).mean()),
            nll=float(np.logaddexp(0.0, (1 - 2 * y) * z).mean()),
            brier=float(np.square(p - y).mean()),
            ece=float(np.abs(np.bincount(bins, weights=p - y)).sum() / len(y)),
        )
    return out, wins


def bucket(y, margins, idx, mol):
    yy = y[idx]
    target = margins["Target"][idx] > 0
    good = target == yy
    arms, changes = {}, {}
    for key, z in margins.items():
        pred = z[idx] > 0
        stat, wins = metrics(yy, z[idx], mol)
        arms[key] = dict(
            **stat,
            fp=int((pred & (yy == 0)).sum()),
            fn=int((~pred & (yy == 1)).sum()),
            positive_rate=float(pred.mean()) if len(yy) else None,
            concordant=wins,
        )
    for key in ("Native", "Source", "Init"):
        base = margins[key][idx] > 0
        correct = base == yy
        fixed = int((good & ~correct).sum())
        broken = int((~good & correct).sum())
        changes[key] = dict(
            fixed=fixed,
            broken=broken,
            net=fixed - broken,
            flips=int((base != target).sum()),
            flip_rate=float((base != target).mean()) if len(yy) else None,
        )
        if mol:
            wins = arms["Target"]["concordant"]
            changes[key]["net_pairs"] = None if wins is None else wins - arms[key]["concordant"]
    return dict(
        n=len(yy),
        positive=int(yy.sum()),
        negative=int(len(yy) - yy.sum()),
        true_rate=float(yy.mean()) if len(yy) else None,
        auc_missing=None if len(np.unique(yy)) == 2 else "empty" if not len(yy) else "single_class",
        arms=arms,
        changes=changes,
    )


def check_history(scores, history, smoke):
    if history is None and smoke:
        return None
    require(isinstance(history, dict), "missing historical Strong_Init metrics")
    errors = {}
    for k in ("acc", "auc", "nll"):
        require(scores[k] is not None and history.get(k) is not None, "missing historical " + k)
        errors[k] = abs(scores[k] - float(history[k]))
        require(errors[k] <= 1e-9, "Strong_Init historical " + k)
    return errors


def unit_scores(u, cfg, plan, smoke, domains):
    s, t, i = (u[k] for k in ("source", "target", "seed"))
    n = 8 if smoke else cfg["domain_counts"][t]
    mol = cfg["batch"] == "B"
    ids, edges, y = [np.asarray(u[k]) for k in ("ids", "edge_counts", "y")]
    require(all(v.shape == (n,) and v.dtype.kind in "iu" for v in (ids, edges, y)), "target vectors")
    require(
        len(set(ids)) == n and ids.min() >= 0 and edges.min() >= 0 and np.isin(y, [0, 1]).all(),
        "target data",
    )
    domain = (ids, edges, y)
    require(
        all(np.array_equal(a, b) for a, b in zip(domains.setdefault(t, domain), domain)), "target order"
    )
    y = y.astype(np.int64)
    require(set(u["margins"]) == set(cfg["keys"]), "margin keys")
    margins = {k: np.asarray(u["margins"][k], float) for k in cfg["keys"]}
    scores, prediction, buckets = {}, {}, {}
    for key, z in margins.items():
        require(z.shape == (n,) and np.isfinite(z).all(), "invalid margin")
        scores[key] = metrics(y, z, mol)[0]
        lr = re.search(r"_L(1|10)(?:_|$)", key)
        ref = ("Strong_" if key.startswith("Strong_") else "") + "Native" + ("_L" + lr[1] if lr else "")
        base = margins[ref]
        delta = np.abs(z - base)
        prediction[key] = dict(
            native=ref,
            mean=float(z.mean()),
            std=float(z.std()),
            positive_rate=float((z > 0).mean()),
            absolute_shift=float(delta.mean()),
            median=float(np.median(delta)),
            p90=float(np.quantile(delta, 0.9)),
            flip_rate=float(((z > 0) != (base > 0)).mean()),
        )
    for track in cfg["tracks"]:
        p = "" if track == "Main" else "Strong_"
        a, b = scores[p + "Wrong1"], scores[p + "Wrong2"]
        scores[p + "WrongAvg"] = {
            k: None if a[k] is None or b[k] is None else (a[k] + b[k]) / 2 for k in a
        }
        groups = {"full": np.arange(n), "near": np.flatnonzero(np.abs(margins[p + "Native"]) <= 0.5)}
        groups.update(
            {f"edges{j}": x for j, x in enumerate(np.array_split(np.lexsort((ids, edges)), 3), 1)}
        )
        default = {key: margins[p + key] for key in plan["default_keys"]}
        buckets[track] = {k: bucket(y, default, x, mol) for k, x in groups.items()}
    history = None if mol else check_history(scores["Strong_Init"], u.get("historical"), smoke)
    return dict(
        source=s,
        target=t,
        seed=i,
        metrics=scores,
        prediction=prediction,
        buckets=buckets,
        wrong_domains=sorted(set(range(4)) - {s, t}),
        historical_abs_error=history,
    )


# Published macro ACC only, GraphCPF-v10/reports/SUMMARY.md, Full and ordinary fine-tuning.
V10 = {"Mutagenicity": (71.0870, 70.9384), "NCI1": (62.3655, 62.9716), "PROTEINS": (53.8116, 57.2997)}


def references(cfg, a):
    name = cfg["dataset"]
    refs = cfg["public_macro_pct"].copy()
    if name in V10:
        refs.update(zip(("V10 Full", "V10 FineTune"), V10[name]))
    out = {}
    for ref, value in refs.items():
        public = cfg.get("public_acc_pct", {}).get(ref, {})
        entry = dict(macro=value, differences={})
        for k, data in a["arms"].items():
            estimates = data[a["metric"]]
            diff = {"macro": None if not a["complete"] else estimates["macro"]["mean"] - value}
            for s, t in DIRECTIONS:
                d = f"{s}->{t}"
                point = public.get(f"{name[0]}{s}->{name[0]}{t}")
                diff[d] = None if point is None or estimates[d] is None else estimates[d]["mean"] - point
            entry["differences"][k] = diff
        out[ref] = entry
    return out


def score(cfg, plan, units, diagnostics, blind_sha256):
    require(re.fullmatch("[0-9a-f]{64}", blind_sha256) and cfg["K"] == plan["K"] == 0, "blind identity")
    smoke = diagnostics["smoke"]
    require(type(smoke) is bool and cfg["dataset"] in (*TU, "molhiv"), "dataset or mode")
    tu = cfg["dataset"] in TU
    require(
        cfg["tracks"] == (["Main", "Strong"] if tu else ["Main"])
        and cfg["batch"] == ("A" if tu else "B")
        and cfg["up"] == ("s>t" if tu else "s<t"),
        "track plan",
    )
    domains = {}
    rows = [unit_scores(u, cfg, plan, smoke, domains) for u in ordered(units)]
    ids = np.concatenate([v[0] for v in domains.values()])
    require(np.array_equal(np.sort(ids), np.arange(len(ids))), "domain coverage")
    count = len(rows) * len(cfg["keys"])
    require(count == cfg["predictions"] == (1224 if tu else 288), "prediction coverage")
    metric = "acc" if tu else "auc"
    complete = all(r["metrics"]["Target"][metric] is not None for r in rows)
    meta = dict(
        dataset=cfg["dataset"],
        smoke=smoke,
        blind_sha256=blind_sha256,
        predictions=count,
        design_version=plan["design_version"],
        metric=metric,
    )
    a = dict(**meta, units=len(rows), complete=complete, **estimates(cfg, plan, rows))
    a["references"] = references(cfg, a)
    if complete:
        a["decision"] = decide(a["pairs"], metric)
        a["meets_H"] = a["references"]["DisRFM-H"]["differences"]["Target"]["macro"] >= 0
        if tu:
            a["strong_descriptive"] = decide(a["pairs"], metric, "Strong_")
            a["beats_historical"] = a["pairs"]["Target-Strong_Init"][metric]["macro"]["ci"][0] > 0
            a["grid"] = grid_summary(plan, a, metric)
    a["diagnostics"] = diagnostic_summary(cfg, ordered(diagnostics["units"]), diagnostics, rows, metric)
    files = {
        "results_units.json": encode(dict(**meta, units=rows)),
        "results_aggregate.json": encode(a),
        "REPORT.md": render(cfg, a, rows).encode(),
    }
    files["diagnostic_manifest.json"] = encode(
        dict(**meta, units=len(rows), files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    )
    return files
