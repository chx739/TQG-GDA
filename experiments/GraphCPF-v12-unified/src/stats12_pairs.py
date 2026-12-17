"""Paired estimation on the fixed directions. No pooling across datasets."""
from fractions import Fraction
from math import fsum
import numpy as np

from stats12_exact import Bootstrap, exact, percentages
from stats12 import METHODS, METRICS, PAIRS, EPS, require

DIRECTIONS = tuple((s, t) for s in range(4) for t in range(4) if s != t)


def direction(dataset, s, t):
    return f"{dataset[0]}{s}->{dataset[0]}{t}"


def point(x):
    if not (x == x).all():
        return None
    return (sum(x.flat) if x.dtype == object else fsum(x.flat)) / x.size


def number(value):
    return None if value is None else float(value)


def wtl(x, invert):
    values = x[x == x] * (-1 if invert else 1)
    tol = Fraction(1, 10**12) if x.dtype == object else EPS
    return [int((values > tol).sum()), int((abs(values) <= tol).sum()), int((values < -tol).sum())]


def influence(values, names, invert):
    means = [point(row) for row in values]
    drop_seed = [point(np.delete(values, i, axis=1)) for i in range(3)]
    drop_source = [point(values[np.arange(12)//3 != i]) for i in range(4)]
    out = dict(drop_seed=list(map(number, drop_seed)), drop_source=list(map(number, drop_source)))
    if None in means:
        return dict(out, best=None, worst=None, without_best=None, reason="incomplete_directions")
    best = (min if invert else max)(range(12), key=means.__getitem__)
    worst = (max if invert else min)(range(12), key=means.__getitem__)
    remaining = point(np.delete(values, best, axis=0))
    if values.dtype == object:
        out.update(exact_without_best=str(remaining), exact_drop_source=list(map(str, drop_source)),
                   exact_drop_seed=list(map(str, drop_seed)))
    return dict(out, best=names[best], worst=names[worst], best_delta=float(means[best]),
                worst_delta=float(means[worst]), without_best=float(remaining))


def aggregate(cfg, units):
    """Rows ordered by (s,t,seed). Resample each source once for every comparison."""
    names = [direction(cfg["dataset"], *d) for d in DIRECTIONS]
    hard = [names.index(d) for d in cfg["hard_directions"]]
    layers = dict(macro=list(range(12)), up=[], down=[])
    for i, (s, t) in enumerate(DIRECTIONS):
        layers["up" if s > t else "down"].append(i)
        layers.setdefault(f"source{s}", []).append(i)
    layers.update({d: [i] for i, d in enumerate(names)})
    groups = dict(hard=hard, other=[i for i in range(12) if i not in hard])
    # Each exact column is built directly from counts, never from an emitted float.
    counts = [percentages(u["methods"]) for u in units]
    rates = np.array([[r[k] for k in METHODS] for r in counts], dtype=object).reshape(12, 3, 18, 3)
    mse = np.array([[u["methods"][k]["raw_MSE"] for k in METHODS]
                    for u in units], dtype=float).reshape(12, 3, 18)
    values = [rates[..., l] for l in range(3)] + [mse]
    left, right = ([METHODS.index(k) for k in side] for side in zip(*PAIRS))
    diff = [v[:, :, left] - v[:, :, right] for v in values]
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    sources = [s for s, _ in DIRECTIONS]
    exact_boot = [Bootstrap(x, draws, sources) for x in diff[:3]]
    mse_boot = np.stack([diff[3][i, draws[s]].mean(axis=1) for i, s in enumerate(sources)])
    public = cfg["public_acc_pct"]

    def summarize(indices, seeds=(0, 1, 2), with_pairs=True):
        ds = [names[i] for i in indices]
        ref_exact = {k: sum(Fraction(str(tbl[d])) for d in ds) / len(ds) for k, tbl in public.items()}
        ref = {k: float(v) for k, v in ref_exact.items()}
        subset = [v[indices][:, seeds] for v in values]
        methods = {}
        for j, name in enumerate(METHODS):
            cols = [v[:, :, j] for v in subset]
            points = [point(col) for col in cols]
            row = dict(zip(METRICS, map(number, points)))
            row["valid_directions"] = {m: int((x == x).all(axis=1).sum()) for m, x in zip(METRICS, cols)}
            row["minus_public"] = {k: float(points[0] - v) for k, v in ref_exact.items()}
            if name != "WrongAvg":
                rows = [units[3*i+a]["methods"][name] for i in indices for a in seeds]
                row["counts"] = {k: sum(r[k] for r in rows) for k in ("n", "fixed", "broken", "fp", "fn")}
                row["positive_rate"] = np.mean([r["positive_rate"] for r in rows])
            methods[name] = row
        for m in METRICS:
            avg = methods["WrongAvg"][m]
            if avg is not None:
                require(abs(avg-(methods["Wrong1"][m]+methods["Wrong2"][m])/2) < 1e-10, "WrongAvg")
        acc_delta = point(diff[0][indices][:, seeds, PAIRS.index(("Full", "Strong"))])
        out = dict(directions=ds, seeds=list(seeds), public=ref, methods=methods,
                   primary_delta=float(acc_delta), exact_primary_delta=str(acc_delta))
        if not with_pairs:
            return out
        limits = [b.limits(indices) for b in exact_boot]
        limits.append(np.quantile(mse_boot[indices].mean(axis=0), [.025, .975], axis=0, method="linear").T)
        pairs = {}
        for j, (a, b) in enumerate(PAIRS):
            table = {}
            for l, m in enumerate(METRICS):
                inv = m == "raw_MSE"
                x = diff[l][indices, :, j]
                by_dir = x.mean(axis=1)
                delta = point(x)
                ci = limits[l][j]
                row = dict(left=methods[a][m], right=methods[b][m], delta=number(delta),
                           ci=list(map(float, ci)) if delta is not None else None,
                           unit_wtl=wtl(x, inv), direction_wtl=wtl(by_dir, inv),
                           valid_units=int((x == x).sum()), valid_directions=int((by_dir == by_dir).sum()))
                if not inv and delta is not None:
                    row.update(exact_delta=str(delta), exact_ci=list(map(str, ci)),
                               negative_directions=int((by_dir < 0).sum()))
                if delta is None:
                    row["reason"] = "incomplete_seed_or_direction"
                if indices in groups.values():
                    if delta is not None:
                        worst = (max if inv else min)(range(len(indices)), key=by_dir.__getitem__)
                        row.update(worst=ds[worst], worst_delta=float(by_dir[worst]))
                        best = (min if inv else max)(range(len(indices)), key=by_dir.__getitem__)
                        row.update(best=ds[best], best_delta=float(by_dir[best]))
                if indices == layers["macro"]:
                    row["influence"] = influence(x, names, inv)
                table[m] = row
            pairs[f"{a}-{b}"] = table
        out["pairs"] = pairs
        return out

    extra = {f"seed{i}": summarize(layers["macro"], (i,), False) for i in range(3)}
    for i in range(3):
        extra[f"drop_seed{i}"] = summarize(layers["macro"], tuple(j for j in range(3) if j != i), False)
    for i in range(4):
        extra[f"drop_source{i}"] = summarize([j for j in range(12) if j//3 != i], with_pairs=False)
    strata = {k: summarize(v) for k, v in layers.items()}
    best = strata["macro"]["pairs"]["Full-Strong"]["ACC_pct"]["influence"]["best"]
    extra[f"drop_{best}"] = summarize([j for j in range(12) if names[j] != best], with_pairs=False)
    return dict(dataset=cfg["dataset"], strata=strata, groups={k: summarize(v) for k, v in groups.items()},
                sensitivity=extra, reference=cfg["reference"])


def qualification(agg, fallbacks):
    pairs = agg["strata"]["macro"]["pairs"]
    comp = {k: pairs["Full-"+k]["ACC_pct"] for k in
            ("Strong", "WL_Fusion", "Ensemble", "Direct", "Descriptor_Fusion", "WrongAvg")}
    main = comp["Strong"]
    wrong = comp["WrongAvg"]
    hard = agg["groups"]["hard"]["pairs"]["Full-Strong"]
    ranking = [exact(hard[m], "delta") for m in METRICS[1:3]]
    missing = [m for m, v in zip(METRICS[1:3], ranking) if v is None]
    missing += [k for k, v in comp.items() if v["delta"] is None or v["ci"] is None]
    if fallbacks:
        missing.append("adaptation_or_donor_fallback")
    concentrated = (main["negative_directions"] >= 7 and
                    exact(main["influence"], "without_best") <= 0)
    gain = exact(main, "delta")
    return dict(complete=not missing, missing=missing, hard_delta=list(map(number, ranking)),
                concentration=concentrated, positive=gain > 0,
                gain=gain >= 1 and exact(main, "ci")[0] > 0,
                baselines=all(exact(comp[k], "delta") > 0 for k in ("WL_Fusion", "Ensemble")),
                direct=exact(comp["Direct"], "delta") > 0, descriptor=exact(comp["Descriptor_Fusion"], "delta") > 0,
                wrong=not fallbacks and exact(wrong, "delta") > 0 and exact(wrong, "ci")[0] > 0,
                ranking=all(x is not None and x > 0 for x in ranking),
                hard_negative=[x is not None and x < 0 for x in ranking])


def decide(aggregates):
    """Supply only independently verified aggregates. Never substitute the third dataset."""
    primary = ("NCI1", "PROTEINS")
    all_ids = primary + ("Mutagenicity",)
    q = {}
    for k in all_ids:
        v = aggregates.get(k)
        if not v or v.get("dataset") != k:
            continue
        try:
            q[k] = qualification(v, v["fallbacks"])
        except (KeyError, TypeError, IndexError):
            # A partial aggregate (e.g. a missing control) cannot earn a pass.
            continue
    missing = [k for k in all_ids if k not in q or not q[k]["complete"]]
    if missing:
        return dict(status="证据不完整", missing=missing, qualified=q)
    first = [k for k in primary if q[k]["gain"] and q[k]["baselines"]]
    if any(not q[k]["positive"] or q[k]["concentration"] for k in primary):
        first = []
    second = [k for k in first if all(q[k][m] for m in ("direct", "descriptor", "wrong"))]
    third = [k for k in second if q[k]["ranking"]]
    stop = [m for m in ("direct", "wrong") if not any(q[k][m] for k in primary)]
    status = ("停止本版目标群体学习路线" if stop else "暂停扩展" if not first else
              "未证实依赖正确目标集合" if not second else "限制排序主张" if not third else "建议冻结并外部复现")
    return dict(status=status, qualified=q, practical=first, attribution=second, ranking=third, stop=stop,
                hard_negative={k: q[k]["hard_negative"] for k in primary})
