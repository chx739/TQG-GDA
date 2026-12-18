"""Exact paired inference. Only proper scoring rules use floating point."""

import json
import math
from fractions import Fraction as F

import numpy as np
from scipy.stats import rankdata

from .data14 import CFG, PLAN, require

TRACKS = tuple(CFG["tracks"])
MET = ["ACC", *CFG["metrics"]["secondary"]]
DIR = [(s, t) for s in range(4) for t in range(4) if s != t]
GROUP = dict(
    zip(
        CFG["metrics"]["strata_ids"],
        [
            DIR,
            [d for d in DIR if d[0] > d[1]],
            [d for d in DIR if d[0] < d[1]],
            [(3, 0), (3, 1)],
            [(0, 3), (3, 0)],
            *[[d for d in DIR if d[0] == s] for s in range(4)],
            *[[d] for d in DIR],
        ],
        strict=True,
    )
)


def clean(v):
    if isinstance(v, F):
        return dict(numerator=v.numerator, denominator=v.denominator, value=float(v))
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return list(map(clean, v))
    return 0.0 if isinstance(v, float) and v == 0 else v


def dump(v):
    return json.dumps(
        clean(v),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def mean(seq):
    a = list(seq)
    return None if None in a else sum(a) / len(a)


def pairs(y, p):
    n = int(y.sum())
    return int(2 * (rankdata(p) @ y)) - n * (n + 1), 2 * n * (len(y) - n)


def metrics(y, p, buckets, base=None):
    require(p.shape == y.shape and np.isfinite(p).all(), "score input")
    hit = (p >= 0.5) == y
    a, b = pairs(y, p)
    num, den = map(sum, zip(*(pairs(y[ix], p[ix]) for ix in buckets)))
    ba = minor = kind = None
    reasons = {}
    if b:
        counts = np.bincount(y)
        rec = [F(100 * int(hit[y == j].sum()), int(counts[j])) for j in range(2)]
        ba = sum(rec) / 2
        kind = "tie_min" if counts[0] == counts[1] else int(counts.argmin())
        minor = min(rec) if kind == "tie_min" else rec[kind]
    else:
        reasons.update(
            {k: "single_class_target" for k in ("AUC", "BA", "minority_recall")}
        )
    if not den:
        reasons["within_bucket_AUC"] = "no_valid_pairs"
    q = np.clip(p, 1e-6, 1 - 1e-6)
    row = dict(
        ACC=F(100 * int(hit.sum()), len(y)),
        AUC=F(100 * a, b) if b else None,
        within_bucket_AUC=F(100 * num, den) if den else None,
        denominator=den,
        numerator=num,
        BA=ba,
        minority_recall=minor,
        minority_class=kind,
        reasons=reasons,
        NLL=-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)),
        Brier=np.mean((np.clip(p, 0, 1) - y) ** 2),
        clipped=np.mean(p != q),
        positive=np.mean(p >= 0.5),
        probability=p.mean(),
    )
    if base is not None:
        old = (base >= 0.5) == y
        row.update(
            corrected=sum(hit & ~old),
            broken=sum(old & ~hit),
            net=int(hit.sum() - old.sum()),
            unchanged=np.mean(base == p),
        )
    return row


def select(tails, preds, single):
    skip = [k for k, y in tails.items() if len(np.unique(y)) < 2]
    ok = not single and all(map(len, tails.values()))
    lock = dict(search_evaluable=bool(ok), single_class_tail_reason=skip)
    for host, values in preds.items():
        ids = sorted(values)
        if not ok:
            lock["winner_" + host] = "H14"
            continue
        scores = {}
        for h in ids:
            rows = [
                metrics(y, values[h][k], [np.arange(len(y))]) for k, y in tails.items()
            ]
            scores[h] = {
                m: mean(r[m] for r in rows) for m in ("ACC", "BA", "AUC", "NLL")
            }
        for m in ["ACC", "NLL"] if skip else ["ACC", "BA", "AUC", "NLL"]:
            v = {h: float(scores[h][m]) * (-1 if m == "NLL" else 1) for h in ids}
            ids = [
                h
                for h in ids
                if v[h] >= max(v.values()) - (0.15 if m == "ACC" else 1e-12)
            ]
        lock["winner_" + host] = "H14" if "H14" in ids else ids[0]
        lock["scores_" + host] = scores
    return lock


def draws(n):
    a = np.random.default_rng(14011).integers(n, size=(4, 2000, n))
    b = np.random.default_rng(14012).integers(n, size=(2000, n))
    return [np.eye(n, dtype=np.int64)[np.concatenate([x, b])].sum(1) for x in a]


def quantiles(values, den):
    out = []
    for group in np.split(values, 2):
        a = np.sort(group)
        for pct in (1, 39):
            i, r = divmod((len(a) - 1) * pct, 40)
            out.append(
                F((40 - r) * int(a[i]) + r * int(a[i + 1]), 40 * den)
                if den
                else ((40 - r) * a[i] + r * a[i + 1]) / 40
            )
    return out


def summarize(rows, weights):
    n = len(next(iter(rows.values())))
    den = None
    valid = [v for a in rows.values() for v in a if v is not None]
    if valid and isinstance(valid[0], F):
        den = math.lcm(*(x.denominator for x in valid))
    samples = {}
    for d, a in rows.items():
        if None in a:
            continue
        if den:
            v = [int(x * den) for x in a]
            dtype = object if max(map(abs, v)) * 12 * n >= 2**63 else np.int64
            a = np.array(v, dtype=dtype)
        samples[d] = weights[d[0]] @ a
    result = {}
    for name, dirs in GROUP.items():
        if any(d not in samples for d in dirs):
            result[name] = dict(
                point=None, low=None, high=None, sync_low=None, sync_high=None
            )
            continue
        count = n * len(dirs)
        arr = sum(samples[d] for d in dirs)
        ci = quantiles(arr if den else arr / count, den * count if den else None)
        pts = [mean(rows[d]) for d in dirs]
        result[name] = dict(
            point=mean(pts),
            low=ci[0],
            high=ci[1],
            sync_low=ci[2],
            sync_high=ci[3],
            WTL=[
                sum(x > 1e-12 for x in pts),
                sum(abs(x) <= 1e-12 for x in pts),
                sum(x < -1e-12 for x in pts),
            ],
        )
    return result


def gates(pairs):
    out = {}
    for prefix in (*TRACKS, "S_E1"):
        base = prefix + "_E37" if len(prefix) == 1 else prefix

        def get(a, b):
            return pairs[prefix + "_" + a + "-" + (prefix + "_" + b if b else base)]

        def val(row, m="ACC", stat="point"):
            return row[m]["macro"][stat]

        def decide(xs, fn=all):
            if None in xs:
                return "UNEVALUABLE"
            return "PASS" if fn(xs) else "FAIL"

        def test(x, weak=False):
            return None if x is None else (x >= 0 if weak else x > 0)

        def first(row):
            losses = [
                row["minority_recall"]["dir_M%d_to_M%d" % d]["point"] for d in DIR
            ]
            return decide(
                [
                    test(val(row, stat="low")),
                    test(row["drop_best_dir"]),
                    *(
                        test(val(row, m, "high"), True)
                        for m in ["BA", "within_bucket_AUC", "minority_recall"]
                    ),
                    None if None in losses else max(losses) >= 0,
                ]
            )

        fl = get("Full", "Level")
        shape = get("Shape", "")
        g = dict(
            Gate1=first(get("Full", "")),
            Gate1L=first(get("Level", "")),
            Gate2=decide(
                [
                    *(
                        test(val(fl, m, "low"))
                        for m in ("ACC", "AUC", "within_bucket_AUC")
                    ),
                    *(test(val(shape, m)) for m in ("AUC", "within_bucket_AUC")),
                ],
                lambda x: (x[0] or x[1] and x[2]) and x[3] and x[4],
            ),
            mix=decide([test(val(get("Full", "SourceW_Mix")))]),
        )
        g.update(
            Gate3=decide(
                [
                    test(val(get("Full", "Shuffle"), stat="low")),
                    test(val(get("Full", "WrongAvg"))),
                    test(val(get("Full", "SourceW_Mix"))),
                ]
            ),
            Gate4=decide([test(val(get("Full", "DescReplace"), stat="low"))]),
        )
        if len(prefix) == 1:
            tf = get("Tuned", "Full")
            g["Gate6"] = decide(
                [
                    test(val(tf)),
                    test(val(get("Tuned", ""))),
                    *(
                        test(val(tf, m, "high"), True)
                        for m in ("AUC", "within_bucket_AUC")
                    ),
                ]
            )
        effective = g.copy()
        if "Gate1L" in g and g["Gate1"] == "PASS":
            effective["Gate1L"] = "NOT_APPLICABLE"
        for i in range(2, 5):
            key = f"Gate{i}"
            if key in g and effective[f"Gate{i - 1}"] != "PASS":
                effective[key] = "NOT_ENTERED"
        out[prefix] = dict(
            local_status=g,
            effective_status=effective,
            eligible_level_only=effective.get("Gate1L") == "PASS",
        )
    out["Gate5"] = {k: out[k] for k in ("S_E1",)}
    return out


def unit(pred, y, ids, m):
    buckets = np.array_split(np.lexsort((ids, m)), 3)
    row = {}
    for k, p in pred.items():
        base = k[:4] if k.startswith("S_E1") else k[0] + "_E37"
        row[k] = metrics(y, p, buckets, pred[base])
    for k, spec in CFG["derived"].items():
        row[k] = {m: mean(row[j][m] for j in spec["members"]) for m in MET}
    return row


def reports(units, n, diag):
    weights = draws(n)

    def series(k, m):
        return {d: [units[d + (i,)][k][m] for i in range(n)] for d in DIR}

    arms = {}
    for k in [*CFG["keys"], *CFG["derived"]]:
        arms[k] = {}
        for m in MET:
            a = series(k, m)
            arms[k][m] = {
                name: mean(mean(a[d]) for d in dirs) for name, dirs in GROUP.items()
            }
    comparisons = {}
    for a, b in CFG["comparisons"]:
        row = {}
        for m in MET:
            x, y = series(a, m), series(b, m)
            delta = {
                d: [None if None in (u, v) else u - v for u, v in zip(x[d], y[d])]
                for d in DIR
            }
            row[m] = summarize(delta, weights)
            if m == "ACC":
                best = max(DIR, key=lambda d: mean(delta[d]))
                row.update(
                    dropped=best,
                    drop_best_dir=mean(mean(delta[d]) for d in DIR if d != best),
                )
        comparisons[a + "-" + b] = row
    decisions = gates(comparisons)
    upper = {
        t: max((arms[k]["ACC"]["macro"], k) for k in arms if k.startswith(t + "_Grid"))
        for t in TRACKS
    }
    historical = {
        k: float(mean(mean(v[:3]) for v in series(k[4:], "ACC").values())) - ref
        for k, ref in PLAN["historical_cross_machine_ref_3seed_pct"].items()
    }
    public = {
        k: float(arms["S_Full"]["ACC"]["macro"]) - v
        for k, v in PLAN["public_macro_pct"].items()
    }
    agg = dict(
        arms=arms,
        comparisons=comparisons,
        gates=decisions,
        posthoc_only=upper,
        historical_delta_pp=historical,
        public_delta_pp=public,
    )
    lines = [
        "# Mutagenicity · GraphCPF V14",
        "",
        CFG["training"]["seed_overlap_disclosure"],
        "",
        "Paired macro ACC differences in pp. Intervals reflect seed variation on fixed domains.",
        "",
        "|Pair|Mean|Clustered 95%|Synchronized 95%|",
        "|---|---:|---:|---:|",
    ]
    for key, row in comparisons.items():
        a = row["ACC"]["macro"]
        lines.append(
            "|"
            + key
            + "|"
            + "|".join(str(float(a[k])) for k in ["point"])
            + f"|{float(a['low'])}, {float(a['high'])}|{float(a['sync_low'])}, {float(a['sync_high'])}|"
        )
    lines += [
        "",
        "## Sequential decisions",
        "",
        dump(decisions).decode(),
        "",
        "Grid maxima are diagnostic only. Public and historical point differences use distinct protocols or hardware.",
    ]
    return {
        "REPORT.md": ("\n".join(lines) + "\n").encode(),
        "results_units.json": dump(units),
        "results_aggregate.json": dump(agg),
        "diagnostic_summary.json": dump(diag),
    }
