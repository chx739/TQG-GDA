"""Per-unit tables for the independent scorer after the global blind freeze.

The caller supplies one ordered iterator. No data paths or training entry points
are accepted here. ACC, Bal_ACC and AUROC are percentages. Fractions, rates and
ECE are on [0, 1]. BCE/NLL and the risk decomposition use natural logarithms.
"""

import csv
from collections import defaultdict
from contextlib import ExitStack
from itertools import product
from math import fsum, isfinite

import numpy as np

from v251_design import check_design, keys, need


TOL = 1e-7  # pp


def _cell(value):
    if value is None:
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        need(isfinite(value), "nonfinite report field")
        return format(value, ".17g")
    need(isinstance(value, (int, np.integer, str)), "expected scalar report field")
    return value


class Tables(ExitStack):
    def __init__(self, out):
        super().__init__()
        self.out = out
        self.writers = {}

    def emit(self, name, **row):
        if name not in self.writers:
            file = self.enter_context((self.out / (name + ".csv")).open(
                "x", encoding="utf-8", newline=""))
            writer = csv.writer(file, lineterminator="\n")
            columns = tuple(sorted(row))
            writer.writerow(columns)
            self.writers[name] = writer, columns
        writer, columns = self.writers[name]
        need(len(row) == len(columns), f"inconsistent columns in {name}")
        writer.writerow([_cell(row[k]) for k in columns])


def _mean(values):
    # Undefined measurements propagate through both levels of aggregation.
    if any(x is None for x in values):
        return None
    return fsum(values) / len(values)


def _average(rows):
    return {k: _mean([r[k] for r in rows]) for k in rows[0]}


def _prob(z):
    exp = np.exp(-np.abs(z))
    return np.where(z >= 0, 1. / (1. + exp), exp / (1. + exp))


def binary(y, z):
    """Score raw logits. AUROC counts a positive/negative tie as half a win."""
    y, z = np.asarray(y), np.asarray(z, dtype=np.float64)
    need(y.ndim == 1 and y.size and y.shape == z.shape and np.isfinite(z).all()
         and np.isin(y, (0, 1)).all(), "invalid binary score input")
    true, positive = y == 1, z >= 0
    pos, neg = np.count_nonzero(true), np.count_nonzero(~true)
    tp, tn = np.count_nonzero(true & positive), np.count_nonzero(~true & ~positive)
    auc = balanced = None
    if pos and neg:
        order = np.argsort(z, kind="stable")
        starts = np.flatnonzero(np.r_[True, z[order[1:]] != z[order[:-1]]])
        p = np.add.reduceat(true[order], starts, dtype=np.int64)
        q = np.diff(np.r_[starts, len(y)]) - p
        auc = 50. * int(p @ (2 * np.cumsum(q) - q)) / (pos * neg)
        balanced = 50. * (tp / pos + tn / neg)
    prob = _prob(z)
    bins = np.minimum(14, np.floor(15 * prob).astype(int))
    ece = np.abs(np.bincount(bins, weights=prob - true, minlength=15)).sum() / len(y)
    bce = np.logaddexp(0., np.where(true, -z, z)).mean()
    return dict(ACC=100. * (tp + tn) / len(y), AUROC=auc, Bal_ACC=balanced,
                neural_AUROC=auc, BCE=bce, NLL=bce, ECE=ece, true_pos_rate=pos / len(y),
                pred_pos_rate=positive.mean(), majority_ACC=100. * max(pos, neg) / len(y),
                pos_rate_gap=positive.mean() - pos / len(y), correct=tp + tn,
                extreme_fraction=np.mean((prob <= .01) | (prob >= .99)))


def changes(y, start, z, source_B):
    """Threshold changes and exact supervision relative to the matched strong head."""
    old, new = start >= 0, z >= 0
    repaired, damaged = (old != y) & (new == y), (old == y) & (new != y)
    net = np.count_nonzero(repaired) - np.count_nonzero(damaged)
    p, d = _prob(start), z - start
    high = np.abs(start) >= np.log(9.)  # p <= .1 or p >= .9, including both endpoints
    wrong = high & (old != y)
    signed = (y - p) * d
    b = signed.mean()
    c = (np.logaddexp(0., z) - np.logaddexp(0., start) - p * d).mean()
    return dict(flips=np.count_nonzero(old != new), corrected=np.count_nonzero(repaired),
                damaged=np.count_nonzero(damaged), net_flip_pp=100. * net / len(y),
                neg_to_pos_rate=(~old & new).mean(), pos_to_neg_rate=(old & ~new).mean(),
                hc_count=np.count_nonzero(high), hc_wrong_before=np.count_nonzero(wrong),
                hc_wrong_after=np.count_nonzero(high & (new != y)),
                hc_corrected=np.count_nonzero(high & repaired),
                hc_damaged=np.count_nonzero(high & damaged),
                hc_net_pp=100. * ((high & repaired).mean() - (high & damaged).mean()),
                hc_wrong_B_T=signed[wrong].mean() if wrong.any() else None,
                B_S=source_B, B_T=b, C_T=c, dBCE_start=c - b,
                B_S_minus_B_T=source_B - b if source_B is not None else None)


def _calibration(pred, diagnostics, scores, emit):
    temp = diagnostics["S16"]["temperature"]
    raw, post = pred["S00"], pred["S16"]
    fallback = diagnostics["S16"]["degenerate"]
    if fallback:
        need(temp is None and np.array_equal(raw, post), "degenerate temperature fallback")
    else:
        need(temp is not None and isfinite(temp) and temp > 0
             and np.allclose(raw / temp, post, rtol=1e-12, atol=0), "invalid temperature")
    order = np.argsort(raw, kind="stable")
    need(np.array_equal(raw >= 0, post >= 0)
         and np.array_equal(np.sign(np.diff(raw[order])), np.sign(np.diff(post[order]))),
         "temperature changed sign or ranking")
    emit("calibration", method="S16", base="S00", temperature=temp, rank_preserved=True,
         degenerate=fallback,
         dNLL=scores["S16"]["NLL"] - scores["S00"]["NLL"],
         dECE=scores["S16"]["ECE"] - scores["S00"]["ECE"])


def _case(y, block, cfg, physical, grid, others, emit):
    pred = {k: np.asarray(v, dtype=np.float64) for k, v in block["pred"].items()}
    diag, wrong = block["diagnostics"], block["wrong"]
    need(set(pred) == set(diag) == set(physical), "physical method roster")
    need(set(wrong) == set(others) and all(set(v) == set(cfg["wrong"]) for v in wrong.values()),
         "wrong-domain roster")
    scores = {k: binary(y, pred[k]) for k in physical}
    _calibration(pred, diag, scores, emit)

    def measure(method, z, score, source_B):
        # All headline gains compare to final EMA-75. Flip and supervision
        # diagnostics for early controls use their own same-trajectory S00.
        start = method[:-3] + "S00" if "_" in method else "S00"
        row = dict(score, **changes(y, pred[start], z, source_B))
        row["degenerate_rate"] = diag[method]["degenerate"]
        for base in ("S00", "S01"):
            row[f"d{base}_pp"] = 100. * (score["correct"] - scores[base]["correct"]) / len(y)
        return row

    rows = {}
    for key in physical:
        ref = float(grid[key]["ref"]) if key in grid else cfg["defaults"]["ref"]
        need(diag[key]["ref"] == ref, "reference damping")
        row = measure(key, pred[key], scores[key], diag[key]["source_B"])
        if ref != cfg["defaults"]["ref"]:
            # These grid references have no separately frozen baseline logits.
            # Keep threshold changes vs S00, never pair them with another B_S.
            for field in ("B_T", "C_T", "dBCE_start", "hc_wrong_B_T", "B_S_minus_B_T"):
                row[field] = None
        rows[key] = row
    for method in cfg["wrong"]:
        separate = []
        for domain in others:
            z = np.asarray(wrong[domain][method], dtype=np.float64)
            row = measure(method, z, binary(y, z), None)
            emit("wrong_per_seed", method=method, third_domain=domain, n=len(y),
                 true_minus_wrong_pp=rows[method]["dS00_pp"] - row["dS00_pp"], **row)
            separate.append(row)
        rows["WRONG_" + method] = _average(separate)
    for alias, key in cfg["grid"]["aliases"].items():
        rows[alias] = rows[key]
    for method, row in rows.items():
        name = "grid_per_seed" if method in grid else "per_seed"
        emit(name, method=method, n=len(y), **grid.get(method, {}), **row)
    return rows


def _curve_mean(rows, skip=()):
    need(all(r.keys() == rows[0].keys() for r in rows), "inconsistent diagnostic fields")
    result = dict(seeds=len(rows))
    for key in sorted(rows[0].keys() - set(skip)):
        values = [r[key] for r in rows if r[key] is not None]
        need(all(isfinite(x) for x in values), "invalid diagnostic")
        result[key] = _mean(values) if values else None
        result[key + "_valid"] = len(values)
    return result


class Curves:
    """Use only frozen training and adaptation diagnostics, never target labels."""

    def __init__(self):
        self.seen = {}
        self.source = defaultdict(list)
        self.adapt = defaultdict(list)

    def add(self, s, t, seed, block, emit):
        curves, cost = block["curves"], block["source_cost"]
        if (s, seed) in self.seen:
            need(self.seen[s, seed] == (curves, cost), "source changed across targets")
        else:
            self.seen[s, seed] = curves, cost
            need([r["epoch"] for r in curves] == [1, 25, 50, 75], "source epochs")
            for r in curves:
                self.source[s, r["role"], r["epoch"]].append(r)
            emit("source_cost", source=s, seed=seed, **cost)
        emit("adapt_cost", source=s, target=t, seed=seed, **block["cost"])
        for method, r in block["diagnostics"].items():
            self.adapt[s, t, method].append(r)

    def finish(self, n, emit):
        for (s, role, epoch), rows in sorted(self.source.items()):
            need(len(rows) == n, "source curve coverage")
            emit("source_curves", source=s, role=role, epoch=epoch,
                 **_curve_mean(rows, ("role", "epoch")))
        for (s, t, method), rows in sorted(self.adapt.items()):
            need(len(rows) == n, "adapt curve coverage")
            summary = _curve_mean(rows)
            # The paired before_/after_ fields describe the two real forwards.
            # Diagnostics of the intervening solve are defined at step 1 only.
            for step, prefix in enumerate(("before_", "after_")):
                fields = {k[len(prefix):]: v for k, v in summary.items() if k.startswith(prefix)}
                for k, v in summary.items():
                    if not k.startswith(("before_", "after_")):
                        fields[k] = v if step or k == "seeds" else None
                emit("adapt_curves", source=s, target=t, method=method, step=step, **fields)


def _wins(values):
    wins = sum(v > TOL for v in values)
    losses = sum(v < -TOL for v in values)
    return dict(wins=wins, ties=len(values) - wins - losses, losses=losses)


def paired(matrix, directions, seeds):
    """Each seed column covers all directions. No independence assumption."""
    values = np.asarray(matrix, dtype=float)
    need(values.shape == (len(directions), len(seeds)) and np.isfinite(values).all(),
         "incomplete paired matrix")
    by_direction = [_mean(r) for r in values]
    by_seed = [_mean(r) for r in values.T]
    delta, worst = _mean(by_direction), min(by_direction)
    s, t = directions[by_direction.index(worst)]
    counts = _wins(by_direction)
    positive = _wins(by_seed)["wins"]
    checks = dict(mean_ok=delta >= .50, directions_ok=counts["wins"] >= 8,
                  seeds_ok=positive >= 4, floor_ok=worst >= -2.)
    row = dict(dACC_pp=delta, worst_source=s, worst_target=t, worst_pp=worst,
               winning_seeds=positive, seed_sd_pp=np.std(by_seed, ddof=1),
               stable_gain=all(checks.values()), **checks, **counts)
    row.update({f"seed_{seed}_pp": v for seed, v in zip(seeds, by_seed)})
    return row


def _summarize(cases, directions, seeds, grid, emit):
    stats, full = {}, {}
    n = len(seeds)
    core = [k for k in cases[0] if k not in grid]
    for method in core + list(grid):
        prefix = "grid_" if method in grid else ""
        meta = dict(method=method, **grid.get(method, {}))
        rows = [case[method] for case in cases]
        stats[method] = []
        matrix = []
        for i, (s, t) in enumerate(directions):
            group = rows[i*n:(i+1)*n]
            row = _average(group)
            stats[method].append(row)
            matrix.append([r["dS00_pp"] for r in group])
            emit(prefix + "directions", **meta, source=s, target=t, seeds=n,
                 ACC_sd=np.std([r["ACC"] for r in group], ddof=1),
                 dS00_pp_sd=np.std(matrix[-1], ddof=1), degraded=row["dS00_pp"] < -TOL,
                 **row)
        overall = _average(stats[method])
        comparison = paired(matrix, directions, seeds)
        del comparison["dACC_pp"]  # same value already present as dS00_pp
        overall.update(comparison)
        full[method] = overall
        emit(prefix + "summary", **meta, seeds=n, directions=len(directions), **overall)
    return stats, full


def _contrasts(cfg):
    # Fixed scientific questions. Only S01 vs S00 is the primary comparison.
    pairs = [("S01", key) for key in cfg["arms"] if key != "S01"]
    pairs += [("S00", "S02"), ("S16", "S00"), ("S15", "S00"), ("S05", "S12"),
              ("S07", "S00"), ("S05", "S00"), ("S04", "S12"), ("S13", "S03")]
    pairs += [(k, "WRONG_" + k) for k in cfg["wrong"]]
    for prefix in cfg["prefixes"]:
        pairs += [(prefix + "_" + a, prefix + "_" + b)
                  for a, b in (("S00", "S02"), ("S01", "S00"), ("S01", "S03"), ("S01", "S05"))]
    for arm in cfg["early"]:
        # Same averaging, different epoch. Same epoch, different averaging.
        pairs += [("O75_" + arm, "O25_" + arm), (arm, "A25_" + arm),
                  ("A25_" + arm, "O25_" + arm), (arm, "O75_" + arm)]
    return pairs


def _mechanisms(cases, directions, cfg, emit):
    seeds = cfg["seeds"]
    fields = dict(dAUROC_pp="AUROC", dBal_ACC_pp="Bal_ACC", dBCE="BCE", dECE="ECE",
                  d_pred_pos_rate="pred_pos_rate")
    for a, b in _contrasts(cfg):
        paired_rows = []
        for case in cases:
            x, y = case[a], case[b]
            row = {k: x[f] - y[f] if x[f] is not None and y[f] is not None else None
                   for k, f in fields.items()}
            row["dACC_pp"] = x["dS00_pp"] - y["dS00_pp"]
            paired_rows.append(row)
        n = len(seeds)
        records, matrix = [], []
        for i, (s, t) in enumerate(directions):
            group = paired_rows[i*n:(i+1)*n]
            means = _average(group)
            records.append(means)
            matrix.append([r["dACC_pp"] for r in group])
            emit("mechanism_directions", method=a, comparator=b, source=s, target=t,
                 degraded=means["dACC_pp"] < -TOL, **means)
        result = _average(records)
        result.update(paired(matrix, directions, seeds))
        primary = (a, b) == ("S01", "S00")
        net_win = result["dACC_pp"] >= .10 and result["wins"] >= 7
        emit("mechanisms", method=a, comparator=b, primary=primary,
             mechanism_win=None if primary else net_win, **result)


def _grid_analysis(cfg, grid, stats, full, directions, emit):
    axes = cfg["grid"]["axes"]
    names = cfg["grid"]["order"]
    lookup = {tuple(float(row[k]) for k in names): g for g, row in grid.items()}
    default = tuple(cfg["defaults"][k] for k in names)
    peak = max(full[g]["ACC"] for g in grid)
    tied = [g for g in grid if peak - full[g]["ACC"] <= TOL]
    emit("grid_peak", grid_id=min(tied), ACC=full[min(tied)]["ACC"], exact_peak=peak,
         ties=len(tied), descriptive_only=True, cells=len(grid))
    stable = sum(full[g]["stable_gain"] for g in grid)
    for i, (s, t) in enumerate([(None, None)] + directions):
        def at(key):
            return (full[key] if i == 0 else stats[key][i - 1])["dS00_pp"]

        values = [at(g) for g in grid]
        base, n = at("S01"), len(values)
        wins = _wins(values)
        p10, p50, p90 = np.quantile(values, [.1, .5, .9])
        emit("grid_robustness", source=s, target=t, cells=n, **wins, win_rate=wins["wins"] / n,
             tie_rate=wins["ties"] / n, loss_rate=wins["losses"] / n,
             stable=stable if i == 0 else None, stable_rate=stable / n if i == 0 else None,
             default_pp=base, default_rank=1 + sum(v > base + TOL for v in values),
             default_ties=sum(abs(v - base) <= TOL for v in values),
             p10_pp=p10, p50_pp=p50, p90_pp=p90)
    for i, axis in enumerate(names):
        for offset in (-1, 1):
            point = list(default)
            point[i] = axes[axis][axes[axis].index(default[i]) + offset]
            key = lookup[tuple(point)]
            emit("grid_neighbors", grid_id=key, axis=axis, level=point[i], offset=offset,
                 ACC=full[key]["ACC"], dS00_pp=full[key]["dS00_pp"], dS01_pp=full[key]["dS01_pp"],
                 stable_gain=full[key]["stable_gain"])
    # Marginal adjacent differences and eta x damping differences of differences.
    effects = [(k,) for k in names] + [("eta", k) for k in names if k != "eta"]
    for effect in effects:
        free = [k for k in names if k not in effect]
        for intervals in product(*(list(zip(axes[k], axes[k][1:])) for k in effect)):
            contrasts = []
            for rest in product(*(axes[k] for k in free)):
                corners = []
                for coordinate in product(*intervals):
                    point = dict(zip(free, rest))
                    point.update(zip(effect, coordinate))
                    corners.append(lookup[tuple(point[k] for k in names)])
                contrasts.append(corners)
            signs = (-1, 1) if len(effect) == 1 else (1, -1, -1, 1)
            for i, (s, t) in enumerate([(None, None)] + directions):
                values = []
                for corners in contrasts:
                    scores = [(full[k] if i == 0 else stats[k][i - 1])["ACC"] for k in corners]
                    values.append(fsum(x * sign for x, sign in zip(scores, signs)))
                second = len(effect) > 1
                emit("grid_effects", source=s, target=t, axis=effect[0], low=intervals[0][0],
                     high=intervals[0][1], other_axis=effect[1] if second else None,
                     other_low=intervals[1][0] if second else None,
                     other_high=intervals[1][1] if second else None,
                     contrasts=len(values), mean_pp=_mean(values), median_pp=np.median(values),
                     minimum_pp=min(values), maximum_pp=max(values), **_wins(values))


def report(out, cases, cfg, grid):
    """Consume each frozen direction/seed once. Refuse incomplete unit summaries."""
    check_design(cfg, grid)
    physical = keys(cfg, grid)
    catalog = {r["grid_id"]: r for r in grid}
    seeds, domains = cfg["seeds"], cfg["domains"]
    directions = [(s, t) for s in domains for t in domains if s != t]
    expected = [(s, t, seed) for s, t in directions for seed in seeds]
    records, curves = [], Curves()
    with Tables(out) as tables:
        for expected_key, (s, t, seed, y, block) in zip(expected, cases, strict=True):
            need(expected_key == (s, t, seed), "unexpected case or ordering")
            others = [str(d) for d in domains if d not in (s, t)]

            def emit(table, **row):
                tables.emit(table, source=s, target=t, seed=seed, **row)

            curves.add(s, t, seed, block, tables.emit)
            records.append(_case(np.asarray(y), block, cfg, physical, catalog, others, emit))
            del block, y
        curves.finish(len(seeds), tables.emit)
        stats, full = _summarize(records, directions, seeds, catalog, tables.emit)
        _mechanisms(records, directions, cfg, tables.emit)
        _grid_analysis(cfg, catalog, stats, full, directions, tables.emit)
