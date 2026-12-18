"""Shared-source bootstrap. All percentage-point operations use integer totals."""
from fractions import Fraction
from math import lcm, fsum
import numpy as np
from stats13 import DIRECTIONS, METRICS, direction, percentages, require


def point(x):
    if not (x == x).all():
        return None
    return (sum(x.flat) if x.dtype == object else fsum(x.flat))/x.size


def number(value):
    return None if value is None else float(value)


def intervals(x, draws, layers):
    """x[direction,seed,contrast]. At most 200 pp per cross-track contrast."""
    exact = x.dtype == object
    if exact:
        den = lcm(*(v.denominator for v in x.flat if isinstance(v, Fraction)))
        dtype = np.int64 if 200*36*den <= np.iinfo(np.int64).max else object
        x = np.array([v.numerator*(den//v.denominator) if isinstance(v, Fraction) else 0
                      for v in x.flat], dtype=dtype).reshape(x.shape)
    # Reuse the ten possible multisets per source before expanding to 2000 draws.
    sums = []
    for j, (s, _) in enumerate(DIRECTIONS):
        choices, index = np.unique(np.sort(draws[s], axis=1), axis=0, return_inverse=True)
        sums.append(x[j, choices].sum(axis=1)[index.ravel()].T.copy())
    ranks = [divmod((draws.shape[1]-1)*p, 40) for p in (1, 39)]
    for label, idx in layers.items():
        if not idx:
            continue
        totals = sums[idx[0]].copy()
        for j in idx[1:]:
            totals += sums[j]
        if exact:
            totals.partition([j for i, _ in ranks for j in (i, i+1)], axis=-1)
            yield label, [[Fraction((40-r)*int(row[i])+r*int(row[i+1]), 40*den*3*len(idx))
                           for i, r in ranks] for row in totals]
        else:
            yield label, np.quantile(totals/(3*len(idx)), [.025, .975], axis=1, method="linear").T


def wtl(x, loss):
    tol = Fraction(1, 10**12) if x.dtype == object else 1e-12
    x = x[x == x]
    wins = int((x > tol).sum())
    losses = int((x < -tol).sum())
    ties = int((abs(x) <= tol).sum())
    return [losses, ties, wins] if loss else [wins, ties, losses]


def influence(x, names, loss):
    means = [point(r) for r in x]
    out = {}
    masks = np.arange(12)//3
    for k, values in (
        ("seed", [point(x[:, i]) for i in range(3)]),
        ("drop_seed", [point(np.delete(x, i, 1)) for i in range(3)]),
        ("drop_source", [point(x[masks != i]) for i in range(4)])):
        out[k] = list(map(number, values))
        if x.dtype == object:
            out["exact_"+k] = [None if v is None else str(v) for v in values]
    if None in means:
        return dict(out, best=None, worst=None, without_best=None, reason="incomplete_directions")
    best = (min if loss else max)(range(12), key=means.__getitem__)
    worst = (max if loss else min)(range(12), key=means.__getitem__)
    remaining = point(np.delete(x, best, 0))
    if x.dtype == object:
        out["exact_without_best"] = str(remaining)
    return dict(out, best=names[best], worst=names[worst], best_delta=float(means[best]),
                worst_delta=float(means[worst]), without_best=float(remaining))


def contrasts(x, draws, layers, names, loss):
    for label, limits in intervals(x, draws, layers):
        subset = x[layers[label]]
        means = subset.mean(axis=1)
        for j, ci in enumerate(limits):
            vals = subset[:, :, j]
            delta = point(vals)
            row = dict(delta=number(delta), ci=list(map(float, ci)) if delta is not None else None,
                       unit_wtl=wtl(vals, loss), direction_wtl=wtl(means[:, j], loss),
                       valid_units=int((vals == vals).sum()),
                       valid_directions=int((means[:, j] == means[:, j]).sum()))
            if delta is not None:
                lo, hi = ci if not loss else (-ci[1], -ci[0])
                row["interval_status"] = ("improvement" if lo > 0 else
                                          "degradation" if hi < 0 else "touches_or_crosses_zero")
            if delta is None:
                row["reason"] = "incomplete_seed_or_direction"
            elif not loss:
                row.update(exact_delta=str(delta), exact_ci=list(map(str, ci)))
            if label == "macro":
                row["influence"] = influence(vals, names, loss)
            yield label, j, row


def aggregate(cfg, plan, rows, rho_out, draws):
    names = [direction(cfg["dataset"], *d) for d in DIRECTIONS]
    hard = [names.index(d) for d in cfg["hard_directions"]]
    outside = [names.index(d) for d in rho_out]
    layers = dict(macro=list(range(12)), up=[], down=[])
    for j, (s, t) in enumerate(DIRECTIONS):
        layers["up" if s > t else "down"].append(j)
        layers.setdefault(f"source{s}", []).append(j)
    layers.update({d: [i] for i, d in enumerate(names)})
    groups = dict(hard=hard, other=[j for j in range(12) if j not in hard],
                  rho_out=outside, rho_in=[j for j in range(12) if j not in outside])
    methods = plan["keys_per_track"] + ["WrongAvg"]
    pairs = plan["pairs_per_track"]
    require(len(set(methods)) == 71 and len(set(map(tuple, pairs))) == 142, "plan matrix")
    counts = [percentages(u["methods"]) for u in rows]
    rates = np.array([[r[k] for k in methods] for r in counts], dtype=object).reshape(12, 3, 71, 3)
    left, right = ([methods.index(k) for k in side] for side in zip(*pairs))
    tables = {}
    for label, idx in {**layers, **groups}.items():
        if not idx:
            tables[label] = dict(directions=[], reason="empty_group")
            continue
        ds = [names[j] for j in idx]
        ref = {k: sum(Fraction(str(tbl[d])) for d in ds)/len(ds)
               for k, tbl in cfg["public_acc_pct"].items()}
        points = {}
        for j, k in enumerate(methods):
            acc = point(rates[idx, :, j, 0])
            row = points[k] = dict(minus_public={p: float(acc-v) for p, v in ref.items()})
            if k != "WrongAvg":
                units = [rows[3*i+a]["methods"][k] for i in idx for a in range(3)]
                row["counts"] = {f: sum(r[f] for r in units)
                                 for f in ("n", "correct", "fixed", "broken", "fp", "fn")}
        tables[label] = dict(directions=ds, public={k: float(v) for k, v in ref.items()},
                             methods=points, pairs={})
    primary = {}
    for l, m in enumerate(METRICS):
        values = rates[..., l] if l < 3 else np.array(
            [[u["methods"][k][m] for k in methods] for u in rows], float).reshape(12, 3, 71)
        diff = values[:, :, left] - values[:, :, right]
        primary[m] = diff[:, :, pairs.index(["Full", "E4"])]
        for label, idx in {**layers, **groups}.items():
            if idx:
                for j, k in enumerate(methods):
                    tables[label]["methods"][k][m] = number(point(values[idx, :, j]))
        for label, j, row in contrasts(diff, draws, {**layers, **groups}, names, l >= 3):
            a, b = pairs[j]
            tab = tables[label]
            row.update(left=tab["methods"][a][m], right=tab["methods"][b][m])
            tab["pairs"].setdefault(a+"-"+b, {})[m] = row
        for tab in tables.values():
            if tab["directions"]:
                a, b = [tab["pairs"][key][m] for key in ("Full-Tuned", "Tuned-Full")]
                if a["delta"] is not None:
                    require(a["delta"] == -b["delta"] and
                            np.allclose(a["ci"], -np.array(b["ci"][::-1]), atol=1e-12, rtol=0),
                            "Tuned reversal")
    return dict(strata={k: tables[k] for k in layers}, groups={k: tables[k] for k in groups}), primary, layers


def cross_track(primary, layers, cfg, draws):
    names = [direction(cfg["dataset"], *d) for d in DIRECTIONS]
    out = {k: {} for k in layers}
    for m in METRICS:
        diff = primary["S"][m] - primary["U"][m]
        for label, _, row in contrasts(diff[..., None], draws, layers, names, m in METRICS[3:]):
            out[label][m] = row
    return out
