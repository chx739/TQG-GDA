"""V8 compatible metrics and paired summaries adapted from V6 diagnostics and V8 ledger."""

import warnings
from scipy.stats import rankdata
from runtime9 import *
from scipy.special import expit

ARMS = A["outputs"]
METRICS = ["acc", "auc", "nll", "brier", "ece", "prob_auc", "prob_nll"]


def direction(s, t):
    return f"{ID[0]}{s}->{ID[0]}{t}"


BANDS = {
    "macro": DIRS,
    "upscale": [(s, t) for s, t in DIRS if s > t],
    "downscale": [(s, t) for s, t in DIRS if s < t],
    **{f"source{s}": [(u, t) for u, t in DIRS if s == u] for s in D},
    **{direction(*k): [k] for k in DIRS},
}


def metrics(prob, y, *, margin=None):
    if not len(y):
        return dict(n=0, n_positive=0, acc=None, auc=None, nll=None, brier=None, ece=None)
    threshold = prob > 0.5 if margin is None else margin > 0
    ranked = prob if margin is None else margin
    positive = y == 1
    pos, neg = int(positive.sum()), int((~positive).sum())
    auc = (rankdata(ranked)[positive].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else None
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    loss = (
        -np.where(positive, np.log(p), np.log1p(-p))
        if margin is None
        else np.logaddexp(0.0, np.where(positive, -margin, margin))
    )
    k = np.clip(np.floor(10 * prob).astype(int), 0, 9)
    ece = sum(abs(float(np.sum(y[k == bin_id] - prob[k == bin_id]))) for bin_id in range(10)) / len(y)
    return dict(
        n=len(y),
        n_positive=pos,
        acc=float(100 * (threshold == y).mean()),
        auc=None if auc is None else float(auc * 100),
        nll=float(loss.mean()),
        brier=float(np.square(prob - y).mean()),
        ece=ece,
    )


def average(x, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def wtl(values, metric):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)] * (1 if metric in ("acc", "auc", "prob_auc") else -1)
    return [int((x > 1e-12).sum()), int((abs(x) <= 1e-12).sum()), int((x < -1e-12).sum())]


def scalar(x):
    return float(x) if np.isfinite(x) else None


def summarize(values, draw, metric, paired, interaction=False, compact=False):
    x = np.asarray(values, float).reshape(12, 3)
    d = average(x, 1)
    boot = average(np.stack([x[j, draw[s]] for j, (s, t) in enumerate(DIRS)]), 2)
    out = {}
    for name, dirs in BANDS.items():
        ix = [DIRS.index(direction) for direction in dirs]
        rows = x[ix]
        trials = average(boot[ix], 0)
        trials = trials[np.isfinite(trials)]
        result = dict(
            mean=scalar(average(d[ix], 0)),
            ci=np.quantile(trials, [0.025, 0.975]).tolist() if len(trials) else None,
            n_units=int(np.isfinite(rows).sum()),
            n_directions=int(np.isfinite(d[ix]).sum()),
            n_boot=len(trials),
        )
        if not compact:
            seeds = average(rows, 0)
            valid = seeds[np.isfinite(seeds)]
            src = np.array([s for s, t in dirs])
            result.update(
                seeds=[scalar(v) for v in seeds],
                seed_range=float(np.ptp(valid)) if len(valid) else None,
                by_source=[scalar(average(d[ix][src == s], 0)) for s in D],
                leave_one_source=[scalar(average(d[ix][src != s], 0)) for s in D],
            )
            if paired:
                if interaction:
                    result.update(direction_sign=wtl(d[ix], "acc"), unit_sign=wtl(rows, "acc"))
                else:
                    result.update(direction_wtl=wtl(d[ix], metric), unit_wtl=wtl(rows, metric))
        out[name] = result
    return out


def validate(row, key, ids):
    i, s, t = key
    require(row["unit"] == unit(*key) and row["ids"] == ids[t] and row["source_ids"] == ids[s])
    require(set(row["prob"]) == set(ARMS) and set(row["margin"]) == set(ARMS[:9]))
    require(len(row["edges"]) == len(ids[t]) and all(type(n) == int and n >= 0 for n in row["edges"]))
    for k in ARMS:
        p = np.array(row["prob"][k])
        require(p.shape == (len(ids[t]),) and ((p >= 0) & (p <= 1)).all())
        if k in row["margin"]:
            l = np.array(row["margin"][k])
            require(np.isfinite(l).all() and np.array_equal(expit(l), p))


def buckets(row):
    order = np.lexsort((row["ids"], row["edges"]))
    return dict(all=order, **dict(zip(["small", "medium", "large"], np.array_split(order, 3))))


def confusion(x, y):
    fp = int((x & (y == 0)).sum())
    fn = int((~x & (y == 1)).sum())
    return dict(
        fp=fp,
        fn=fn,
        predicted=float(x.mean()) if len(y) else None,
        fpr=fp / int((y == 0).sum()) if (y == 0).any() else None,
        fnr=fn / int(y.sum()) if y.sum() else None,
    )


def flips(a, b, y):
    fixed = (a == y) & (b != y)
    broken = (a != y) & (b == y)
    return dict(
        corrected=int(fixed.sum()),
        broken=int(broken.sum()),
        net=int(fixed.sum() - broken.sum()),
        by_label=[int(fixed[y == z].sum() - broken[y == z].sum()) for z in (0, 1)],
        to_positive=int(fixed[a].sum() - broken[a].sum()),
        to_negative=int(fixed[~a].sum() - broken[~a].sum()),
    )


def score_unit(row, y):
    results = {}
    pred = {}
    for k in ARMS:
        p = np.array(row["prob"][k])
        l = np.array(row["margin"][k]) if k in row["margin"] else None
        common = metrics(p, y)
        pred[k] = p > 0.5 if l is None else l > 0
        results[k] = dict(metrics(p, y, margin=l), prob_auc=common["auc"], prob_nll=common["nll"])
    slices = {}
    for name, ix in buckets(row).items():
        z = y[ix]
        slices[name] = dict(
            n=len(z),
            positive=float(z.mean()) if len(z) else None,
            errors={k: confusion(pred[k][ix], z) for k in ("Full", "SourceOnly", "R5", "R16", "Damp")},
            comparisons={k: flips(pred["Full"][ix], pred[k][ix], z) for k in ("SourceOnly", "R5", "Damp")},
            R16_R5=flips(pred["R16"][ix], pred["R5"][ix], z),
        )
    return results, dict(
        slices=slices,
        quantiles={
            k: np.quantile(row["margin"][k], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist()
            for k in ("Full", "R5", "R16")
        },
    )


def passes(r, q):
    if r["ci"][0] <= 0:
        return False
    if q == "Q1":
        return r["mean"] >= 0.5 and sum(x > 0 for x in r["seeds"]) >= 2 and r["direction_wtl"][0] >= 7
    return q == "Q3" or r["mean"] >= 0.2


def external(models):
    return {
        a: {
            b: {
                key: dict(
                    baseline=(v := float(np.mean([table[direction(*k)] for k in dirs]))),
                    gap=models[a]["acc"][key]["mean"] - v,
                )
                for key, dirs in BANDS.items()
            }
            for b, table in C["public_acc_pct"].items()
        }
        for a in ("Full", "SourceOnly", "R5", "V8_Full")
    }


def aggregate(units):
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    X = {
        a: np.array([[units[unit(*key)]["scores"][a][m] for m in METRICS] for key in KEYS], float)
        for a in ARMS
    }
    require(all(np.isfinite(v[:, 0]).all() for v in X.values()))
    identity = X["Full"] - X["C"] - (X["SourceOnly"] - X["C"]) - (X["Full"] - X["SourceOnly"])
    require(np.nanmax(abs(identity)) < 1e-10)

    def table(x, paired):
        return {m: summarize(v, draw, m, paired) for m, v in zip(METRICS, x.T)}

    models = {a: table(x, False) for a, x in X.items()}
    pairs = [("Full", "SourceOnly"), ("R1", "R0"), ("R3", "R1"), ("R5", "R1"), ("R16", "R5"), ("R10", "R1")]
    pairs.extend((a, b) for a in ARMS[:2] for b in ARMS[2:])
    gaps = {a + "-" + b: table(X[a] - X[b], True) for a, b in pairs}
    gates = {}
    active = True
    for q in ("Q1", "Q2", "Q3"):
        checks = {b: passes(gaps["Full-" + b]["acc"]["macro"], q) for b in A["gates"][q]["against"]}
        gates[q] = dict(checks=checks, descriptive=not active, passed=active and all(checks.values()))
        active = gates[q]["passed"]
    return dict(
        models=models,
        paired=gaps,
        external=external(models),
        gates=gates,
        r5_eligible=gates["Q1"]["passed"] and not active and gaps["Full-R5"]["acc"]["macro"]["mean"] < 0,
        not_exceeded=[a for a in ARMS[2:9] if gaps["Full-" + a]["acc"]["macro"]["mean"] <= 0],
        identity_max=float(np.nanmax(abs(identity))),
    )


def report(agg):
    r = agg["paired"]["Full-SourceOnly"]["acc"]["macro"]
    lines = [
        f"# {ID} · V9 Edge Shift",
        "",
        f"Full − SourceOnly 宏 ACC 为 {r['mean']:+.6f} pp，95% 配对区间 {r['ci']}。方向胜平负 {r['direction_wtl']}，单元胜平负 {r['unit_wtl']}。",
        f"种子宏差 {r['seeds']}，按源域 0–3 逐一剔除后为 {r['leave_one_source']}。",
        "区间仅描述固定划分上三种子波动。外部点差无配对区间。历史资产沿用，未重建。",
        "",
        "|层|Full ACC %|SourceOnly ACC %|差 pp|",
        "|---|---:|---:|---:|",
    ]
    for k in BANDS:
        a, b = [agg["models"][x]["acc"][k]["mean"] for x in ARMS[:2]]
        lines.append(f"|{k}|{a:.6f}|{b:.6f}|{a-b:+.6f}|")
    for q, v in agg["gates"].items():
        lines.append(
            "\n" + q + " " + ("仅描述" if v["descriptive"] else "通过" if v["passed"] else "未通过")
        )
    lines.extend(
        [
            "",
            "宏点值尚未超过的读出为 " + (", ".join(agg["not_exceeded"]) or "无") + "。",
            "",
            "|Full 减对照|宏差 pp|区间下界|上界|",
            "|---|---:|---:|---:|",
        ]
    )
    for a in ARMS[1:]:
        x = agg["paired"]["Full-" + a]["acc"]["macro"]
        lines.append(f"|{a}|{x['mean']:+.6f}|{x['ci'][0]:+.6f}|{x['ci'][1]:+.6f}|")
    return (
        "\n".join(lines)
        + "\n\n[单元](results_units.json) · [分层与外部点差](results_aggregate.json) · [错误与分桶](scored_diagnostics.json) · [盲诊断](diagnostic_summary.json)\n"
    ).encode()


def render(rows, labels, history):
    units, details = {}, {}
    peak = 0.0
    for key in KEYS:
        name = unit(*key)
        scores, details[name] = score_unit(rows[name], labels[key[2]])
        units[name] = dict(scores=scores)
        if history is not None:
            for k, v in A["history"].items():
                baseline = history[name]["scores"][v.split(".")[1]]
                for m in METRICS[:5]:
                    x, y = scores[k][m], baseline[m]
                    if x is None and y is None:
                        continue
                    require(abs(x - y) < 1e-10, "V8 discrepancy")
                    peak = max(peak, abs(x - y))
    agg = aggregate(units)
    agg["history_max"] = peak if history is not None else None
    groups = {direction(*k): [k] for k in DIRS}
    groups.update(source3=BANDS["source3"], others=[k for k in DIRS if k[0] != 3])
    errors = {}
    for group, ds in groups.items():
        errors[group] = {}
        for bucket in ("all", "small", "medium", "large"):
            selected = [details[unit(i, *d)]["slices"][bucket] for d in ds for i in I]
            errors[group][bucket] = {
                b: {
                    k: sum(x["comparisons"][b][k] for x in selected) for k in ("corrected", "broken", "net")
                }
                for b in ("SourceOnly", "R5", "Damp")
            }
    reversals = {}
    for s, t in DIRS:
        name = direction(s, t)
        diff = agg["paired"]["R16-R5"]
        auc = diff["auc"][name]["mean"]
        if diff["acc"][name]["mean"] < 0 and auc is not None and auc > 0:
            reversals[name] = [
                dict(
                    prevalence=d["slices"]["all"]["positive"],
                    quantiles=d["quantiles"],
                    flips=d["slices"]["all"]["R16_R5"],
                )
                for d in (details[unit(i, s, t)] for i in I)
            ]
    return {
        "results_units.json": encode(units),
        "results_aggregate.json": encode(agg),
        "REPORT.md": report(agg),
        "scored_diagnostics.json": encode(
            dict(
                units=details,
                errors=errors,
                R16_R5_reversals=reversals,
                focus=["M3->M0", "M3->M1"] if ID == "Mutagenicity" else ["N3->N0", "N2->N0", "N0->N3"],
            )
        ),
    }
