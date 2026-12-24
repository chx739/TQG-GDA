"""Independent per-unit scorer. The launcher verifies the global freeze before entry.

Only the supplied iterator holds frozen inputs. This module reads no files. Its
outputs belong exclusively to the independent scoring/verification processes.
"""

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from functools import lru_cache
from itertools import product
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from v24_diagnostics import changes, count, diagnose, ratio, require, transfer


def _cell(value):
    if value is None:
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        require(isfinite(value), "nonfinite report value")
        return format(value, ".17g")
    require(isinstance(value, (int, np.integer, str)), "non-scalar report field")
    return value


class Tables(ExitStack):
    """Stream the large private diagnostics in production order, one case at a time."""

    def __init__(self, out):
        super().__init__()
        self.out = Path(out)
        self.out.mkdir(exist_ok=True, parents=True)
        self.writers = {}

    def emit(self, name, **fields):
        if name not in self.writers:
            file = self.enter_context((self.out / (name + ".csv")).open(
                "x", newline="", encoding="utf-8"))
            writer = csv.writer(file, lineterminator="\n")
            keys = tuple(sorted(fields))
            writer.writerow(keys)
            self.writers[name] = writer, keys
        writer, keys = self.writers[name]
        require(len(fields) == len(keys), "inconsistent columns in " + name)
        writer.writerow([_cell(fields[k]) for k in keys])


def binary(y, z, neural=True):
    """Percent ACC/Bal_ACC/AUROC. Probability diagnostics are on [0, 1]."""
    y, z = np.asarray(y), np.asarray(z, dtype=np.float64)
    require(y.ndim == 1 and y.size and y.shape == z.shape and np.isfinite(z).all()
            and np.isin(y, (0, 1)).all(), "binary score input")
    true, positive = y == 1, z >= 0
    pos, neg = count(true), count(~true)
    tp, tn = count(positive & true), count(~positive & ~true)
    auc = balanced = None
    if pos and neg:
        # Within each tied group every positive beats all lower negatives
        # and receives half credit against negatives in the group itself.
        order = np.argsort(z, kind="stable")
        starts = np.flatnonzero(np.r_[True, z[order[1:]] != z[order[:-1]]])
        p = np.add.reduceat(true[order], starts, dtype=np.int64)
        q = np.diff(np.r_[starts, len(y)]) - p
        auc = 50. * int(p @ (2 * np.cumsum(q) - q)) / (pos * neg)
        balanced = 50. * (tp / pos + tn / neg)
    exp = np.exp(-np.abs(z))
    prob = np.where(positive, 1. / (1. + exp), exp / (1. + exp))
    bins = np.minimum(14, np.floor(15 * prob).astype(int))
    ece = np.abs(np.bincount(bins, weights=prob - true, minlength=15)).sum() / len(y)
    return dict(ACC=100. * (tp + tn) / len(y), AUROC=auc, Bal_ACC=balanced,
                NLL=np.logaddexp(0., np.where(true, -z, z)).mean(),
                ECE=ece, pred_pos_rate=positive.mean(), neural_AUROC=auc if neural else None,
                extreme_fraction=np.mean((prob <= .01) | (prob >= .99)))


@lru_cache(maxsize=None)
def _resamples(n):
    # Each draw includes a complete set of directions for the drawn seed.
    return np.asarray(list(product(range(n), repeat=n)), dtype=int)


def bootstrap(seed_means):
    values = np.asarray(seed_means, dtype=float)
    draws = values[_resamples(len(values))].mean(axis=1)
    return np.quantile(draws, [.025, .975], method="linear")


def _mean(values):
    return fsum(values) / len(values)


def _sd(values):
    return np.std(values, ddof=1) if len(values) >= 2 else None


def _sign(d, tol):
    return 1 if d > tol else -1 if d < -tol else 0


def _wins(values, tol):
    signs = Counter(_sign(v, tol) for v in values)
    return dict(wins=signs[1], ties=signs[0], losses=signs[-1])


def paired(matrix, directions, seeds, evaluation):
    """Rows are directions and columns are matched seeds. Do not pool observations."""
    matrix = np.asarray(matrix, dtype=float)
    require(matrix.shape == (len(directions), len(seeds)) and np.isfinite(matrix).all(),
            "incomplete paired matrix")
    tol = evaluation["tie_tolerance_pp"]
    rule = evaluation["positive_rule"]
    by_direction, by_seed = matrix.mean(axis=1), matrix.mean(axis=0)
    delta = _mean(by_direction)
    i = int(by_direction.argmin())
    row = _wins(by_direction, tol)
    row.update({"seed_" + str(seed) + "_pp": v for seed, v in zip(seeds, by_seed)})
    low, high = bootstrap(by_seed)
    row.update(dS00_pp=delta, seed_sd_pp=_sd(by_seed), winning_seeds=count(by_seed > tol),
               worst_pp=by_direction[i], worst_source=directions[i][0], worst_target=directions[i][1],
               bootstrap_low_pp=low, bootstrap_high_pp=high, bootstrap_sequences=len(seeds)**len(seeds))
    checks = dict(mean_ok=delta >= rule["min_gain_pp"],
                  directions_ok=row["wins"] >= rule["min_winning_directions"],
                  seeds_ok=row["winning_seeds"] >= rule["min_winning_seed_means"],
                  floor_ok=by_direction[i] >= rule["worst_direction_floor_pp"])
    stable = all(checks.values())
    status = ("stable" if stable else "local" if delta > tol else
              "degraded" if delta < -tol else "tie")
    row.update(**checks, stable_gain=stable, risk=not checks["floor_ok"], status=status)
    deleted = []
    for axis, label in enumerate(("source", "target")):
        for domain in sorted({d[axis] for d in directions}):
            keep = [v for d, v in zip(directions, by_direction) if d[axis] != domain]
            value = _mean(keep)
            deleted.append(dict(axis=label, omitted=domain, remaining=len(keep), dS00_pp=value,
                                sign_changed=_sign(value, tol) != _sign(delta, tol)))
    row.update(delete_min_pp=min(d["dS00_pp"] for d in deleted),
               delete_max_pp=max(d["dS00_pp"] for d in deleted),
               delete_sign_changes=sum(d["sign_changed"] for d in deleted))
    return row, deleted


def _catalog(cfg, grid):
    plan, axes = cfg["grid"], cfg["grid"]["order"]
    require(axes == ["r", "epsilon", "rho", "c_empty", "lambda"], "grid axes")
    values = [plan["axes"][k] for k in axes]
    expected = list(product(*values))
    require(len(expected) == len(grid) == plan["size"] and len(set(expected)) == len(grid),
            "missing or duplicate grid")
    sa, pa = plan["student_aliases"], plan["policy_aliases"]
    grid_meta, policy_meta = {}, {}
    for i, (r, params) in enumerate(zip(grid, expected)):
        g, p = f"G{i:03}", f"P{i // len(values[-1]):03}"
        require((r["grid_id"], r["policy_id"]) == (g, p)
                and tuple(float(r[k]) for k in axes) == params
                and r["student_alias"] == sa.get(g, ""), "grid ordering or alias")
        if p in pa:
            point = dict(cfg["defaults"])
            require(pa[p] in ("S01", "S20"), "unregistered policy alias")
            if pa[p] == "S20":
                point["rho"] = 0.
            require(tuple(point[k] for k in axes[:-1]) == params[:-1]
                    and sa.get(g) == (pa[p] if params[-1] == point["lambda"] else None),
                    "incorrect alias parameters")
        elif g in sa:
            raise ValueError("student alias without policy")
        grid_meta[g] = dict(r)
        policy_meta[p] = {k: r[k] for k in ["policy_id"] + axes[:-1]}
        policy_meta[p]["policy_alias"] = pa.get(p, "")
    require(len(policy_meta) == plan["policy_count"] and set(pa) <= set(policy_meta)
            and set(sa) <= set(grid_meta), "incomplete policy grid")
    students = set(cfg["arms"]) | (grid_meta.keys() - sa.keys())
    policies = set(cfg["teacher_policies"]) | (policy_meta.keys() - pa.keys())
    predictions = students | set(cfg["calibration"]) | {"T00"} | {"T01:" + p for p in policies}
    return students, policies, predictions, grid_meta, policy_meta


def _calibration(y, pred, scores, temperature, emit):
    require(isfinite(temperature) and temperature > 0, "nonpositive temperature")
    for k in ("00", "01"):
        raw, post = "S" + k, "C" + k
        if post not in pred:
            continue
        x, z = pred[raw].astype(float), pred[post]
        order = np.argsort(x, kind="stable")
        require(np.array_equal(x / temperature, z) and np.array_equal(x >= 0, z >= 0)
                and np.array_equal(np.sign(np.diff(x[order])), np.sign(np.diff(z[order])))
                and scores[raw]["ACC"] == scores[post]["ACC"]
                and scores[raw]["AUROC"] == scores[post]["AUROC"], "calibration changed ranks")
        emit("calibration", method=post, base=raw, n=len(y), temperature=temperature,
             dNLL=scores[post]["NLL"] - scores[raw]["NLL"],
             dECE=scores[post]["ECE"] - scores[raw]["ECE"], rank_preserved=True)


class Curves:
    """Retain scalar sums keyed by source or direction. Deduplicate pure source traces."""

    def __init__(self):
        self.source = defaultdict(list)
        self.adapt = defaultdict(list)
        self.seen = {}

    def add(self, s, t, seed, block, aliases, emit):
        source = block["source_curves"]
        provenance = (source, block["source_cost"], block["temperature"])
        if (s, seed) not in self.seen:
            self.seen[s, seed] = provenance
            emit("source_cost", source=s, seed=seed, temperature=block["temperature"],
                 **block["source_cost"])
            require(source and len({(r["role"], r["fold"], r["epoch"]) for r in source}) == len(source),
                    "empty or repeated source curves")
            for r in source:
                self.source[s, r["role"], r["epoch"]].append((seed, r))
        else:
            require(self.seen[s, seed] == provenance, "source traces differ between targets")
        for method, rows in sorted(block["curves"].items()):
            require(len(rows) == 3 and len({r["epoch"] for r in rows}) == 3, "adaptation checkpoints")
            for r in rows:
                self.adapt[s, t, method, r["epoch"]].append((seed, r))
        for alias, target in aliases.items():
            for r in block["curves"][target]:
                self.adapt[s, t, alias, r["epoch"]].append((seed, r))

    @staticmethod
    def _aggregate(rows, n_seeds):
        folds = {r.get("fold", 0) for _, r in rows}
        require(len({seed for seed, _ in rows}) == n_seeds and len(rows) == n_seeds * len(folds),
                "incomplete curves")
        result = dict(seeds=n_seeds, folds=len(folds))
        for key in sorted(rows[0][1].keys() - {"role", "method", "epoch", "fold"}):
            by_seed = defaultdict(list)
            for seed, row in rows:
                val = row[key]
                if val is not None:
                    by_seed[seed].append(val)
            result[key + "_valid"] = sum(map(len, by_seed.values()))
            means = [_mean(values) for values in by_seed.values()]
            result[key] = _mean(means) if means else None
        return result

    def finish(self, n_seeds, emit):
        for (s, role, epoch), rows in sorted(self.source.items()):
            emit("source_curves", source=s, role=role, epoch=epoch, **self._aggregate(rows, n_seeds))
        for (s, t, method, epoch), rows in sorted(self.adapt.items()):
            emit("adapt_curves", source=s, target=t, method=method, epoch=epoch,
                 **self._aggregate(rows, n_seeds))


POLICY = ("V_bar", "V_star", "V_plus", "L_all", "L_possible", "L_chosen", "coverage",
          "weight", "zero_weight", "selected_neff", "null_mass", "flip_mass", "null_rate",
          "adopted_mass", "conflicts_rate", "conflict_rate", "T_gain", "V_cover", "action_diff",
          "proposal_diff", "mask_diff", "class_diff", "teacher_class_diff", "dV_S01",
          "accuracy_w", "exclusion_loss", "ordering_loss", "corrected", "damaged", "cover_net")
STUDENT = ("selected_contribution", "outside_contribution", "vs_cover_contribution",
           "source_mse", "student_mse")
SCORES = ("ACC", "AUROC", "Bal_ACC", "NLL", "ECE", "pred_pos_rate", "extreme_fraction",
          "neural_AUROC", "dS00_pp", "dS01_pp", "change_rate", "correct_rate", "damage_rate")
FIELDS = SCORES + POLICY + STUDENT


def _case(y, block, seed, roster, cfg, emit):
    students, policies, predictions, gm, pm = roster
    require(y.ndim == 1 and y.size and np.isin(y, (0, 1)).all(), "invalid target vector")
    pred = block["pred"]
    require(set(pred) == predictions and set(block["policies"]) == policies
            and set(block["cost"]) == set(block["curves"]) == students
            and set(block["aux"]) == (students & {"S04", "S05", "S06", "S10"}),
            "incomplete physical roster")
    scores = {key: binary(y, pred[key], not key.startswith("T")) for key in sorted(pred)}
    _calibration(y, pred, scores, block["temperature"], emit)
    tie = cfg["evaluation"]["action_tie_tolerance"]
    teacher = diagnose(y, seed, pred, block["policies"], block["aux"], tie, emit)
    emit("prepare_cost", **block["prepare_cost"])
    for key in sorted(policies):
        emit("policy_cost", policy=key, **block["policies"][key]["cost"])
    for key in sorted(block["feature_cost"]):
        emit("feature_cost", method=key, **block["feature_cost"][key])
    # The physical catalogue is charged once. Logical grid aliases merely reference it.
    for method, cost in sorted(block["cost"].items()):
        require(cost["fit_id"] and cost["seconds"] >= 0, "missing fit metadata")
        if cost["reused_from"]:
            require(cost["reused_from"] == "S00" and cost["fit_id"] == block["cost"]["S00"]["fit_id"],
                    "invalid source reuse")
        keys = ("fit_id", "reused_from", "fit_epochs", "steps", "train_forwards", "src_graphs",
                "src_nodes", "aux_graphs", "aux_nodes", "eval_forwards", "target_observed",
                "params", "active_params", "training_copies", "views", "seconds", "fit_seconds",
                "diagnostic_seconds", "started", "ended", "exit_code")
        emit("student_cost", method=method, **{k: cost.get(k) for k in keys})

    aliases = cfg["grid"]["policy_aliases"]
    refs = {}
    for method in sorted(cfg["arms"]):
        refs[method] = method, (method if method in teacher else
                               "S01" if method in ("S04", "S10") else None)
    for method in cfg["calibration"] + ["T00"]:
        refs[method] = method, None
    for policy in cfg["teacher_policies"]:
        refs["T01:" + policy] = "T01:" + policy, policy
    for g, row in gm.items():
        p = row["policy_id"]
        refs[g] = row["student_alias"] or g, aliases.get(p, p)
    for p in pm:
        refs[p] = "T01:" + aliases.get(p, p), aliases.get(p, p)
    results = {}
    n = len(y)
    h0, h1 = pred["S00"] >= 0, pred["S01"] >= 0
    for method, (key, policy) in refs.items():
        h = pred[key] >= 0
        change = changes(y, h0, h, np.ones(n, bool))
        cost = block["cost"].get(key, {})
        row = dict(scores[key], dS00_pp=100. * change["net"] / n,
                   dS01_pp=100. * (count(h == y) - count(h1 == y)) / n,
                   change_rate=change["flips"] / n, correct_rate=change["corrected"] / n,
                   damage_rate=change["damaged"] / n)
        policy_data = teacher.get(policy, {})
        row.update({k: policy_data.get(k) for k in POLICY})
        details = {}
        if policy and key in students:
            item = block["policies"][policy]
            inputs = block["aux"].get(method, item)
            details = transfer(y, pred["S00"], pred[key], inputs, proposal=item["t"])
            require(details["V_cover"] == row["V_cover"],
                    "different cover on a shared policy")
            if details["zero_weight"]:
                require(all(r["target_body_grad_norm"] == 0 for r in block["curves"][key]),
                        "nonzero fallback gradient")
            emit("transfer", method=method, policy=policy, **details)
        row.update({k: details.get(k) for k in STUDENT})
        row.update(fit_id=cost.get("fit_id"), reused_from=cost.get("reused_from"),
                   seconds=cost.get("seconds"), new_epochs=cost.get("fit_epochs"),
                   max_gap_pp=policy_data.get("max_gap_pp"))
        results[method] = row
        name = "grid_" if method in gm else "policy_" if method in pm else ""
        emit(name + "per_seed", method=method, actual=key, policy=policy, n=n, complete=True,
             flips=change["flips"], corrected_S00=change["corrected"], damaged_S00=change["damaged"],
             metric_reason="single_class" if row["AUROC"] is None else "",
             policy_reason="" if policy else "no_action_policy",
             **gm.get(method, pm.get(method, {})), **row)
    return results


def _aggregate(rows):
    # Only conditional quantities may have a smaller denominator. A missing
    # direction (including one-class AUC) never yields a pooled benchmark score.
    out = {}
    for field in FIELDS:
        vals = [r[field] for r in rows if r[field] is not None]
        out[field] = _mean(vals) if vals and (field not in SCORES or len(vals) == len(rows)) else None
        out[field + "_valid"] = len(vals)
    gaps = [r["max_gap_pp"] for r in rows if r["max_gap_pp"] is not None]
    out["max_gap_pp"] = max(gaps) if gaps else None
    out["head_comparable"] = max(gaps) <= 1 if gaps else None
    return out


def _summarize(cases, directions, cfg, gm, pm, emit):
    seeds, evaluation = cfg["seeds"], cfg["evaluation"]
    tol = evaluation["tie_tolerance_pp"]
    stats, full = {}, {}
    for method in cases[0]:
        prefix = "grid_" if method in gm else "policy_" if method in pm else ""
        meta = dict(method=method, **gm.get(method, pm.get(method, {})))
        rows = [c[method] for c in cases]
        direction_stats = []
        paired_deltas = []
        for i, (s, t) in enumerate(directions):
            paired_rows = rows[i * len(seeds):(i + 1) * len(seeds)]
            record = _aggregate(paired_rows)
            for k in ("ACC", "dS00_pp", "dS01_pp"):
                record[k + "_sd"] = _sd([r[k] for r in paired_rows])
            record["degraded"] = record["dS00_pp"] < -tol
            direction_stats.append(record)
            paired_deltas.append([r["dS00_pp"] for r in paired_rows])
            emit(prefix + "directions", **meta, source=s, target=t, seeds=len(seeds), complete=True, **record)
        overall = _aggregate(direction_stats)
        results, deleted = paired(paired_deltas, directions, seeds, evaluation)
        overall.update(results)
        overall.update(directions=len(directions), seeds=len(seeds), complete=True,
                       tasks=len(rows), unique_fit_ids=len({r["fit_id"] for r in rows if r["fit_id"]}),
                       reused=sum(bool(r["reused_from"]) for r in rows),
                       zero_weight_cases=sum(bool(r["zero_weight"]) for r in rows)
                       if overall["zero_weight"] is not None else None,
                       seconds=fsum(r["seconds"] for r in rows if r["seconds"] is not None)
                       if rows[0]["seconds"] is not None else None,
                       new_epochs=sum(r["new_epochs"] or 0 for r in rows)
                       if rows[0]["new_epochs"] is not None else None)
        emit(prefix + "summary", **meta, **overall)
        for item in deleted:
            emit("sensitivity", method=method, **item)
        stats[method], full[method] = direction_stats, overall
    return stats, full


def _mechanisms(cfg, stats, full, directions, emit):
    rule = cfg["evaluation"]["mechanism_student_rule"]
    tol = cfg["evaluation"]["tie_tolerance_pp"]
    pairs = [("S01", k) for k in cfg["arms"] if k != "S01"]
    pairs.extend([("S02", "S03"), ("S02", "S28"), ("S04", "S00"), ("S22", "S21")])
    for a, b in pairs:
        if a not in stats or b not in stats:
            continue
        gains = []
        for d, left, right in zip(directions, stats[a], stats[b]):
            gain = left["dS00_pp"] - right["dS00_pp"]
            gains.append(gain)
            emit("mechanism_directions", method=a, comparator=b, source=d[0], target=d[1],
                 dACC_pp=gain, dV_pp=100 * (left["V_bar"] - right["V_bar"])
                 if left["V_bar"] is not None and right["V_bar"] is not None else None)
        wins, mean = _wins(gains, tol), _mean(gains)
        left, right = full[a], full[b]
        diff = (100 * (left["V_bar"] - right["V_bar"])
                if left["V_bar"] is not None and right["V_bar"] is not None else None)
        emit("mechanisms", method=a, comparator=b, dACC_pp=mean, **wins, worst_pp=min(gains),
             student_win=mean >= rule["min_gain_pp"] and wins["wins"] >= rule["min_winning_directions"],
             dV_pp=diff, positive_teacher=left["V_bar"] > 0 if diff is not None else None,
             teacher_better=diff > 0 if diff is not None else None,
             head_comparable=right["head_comparable"],
             action_diff=right["action_diff"] if a == "S01" else None,
             proposal_diff=right["proposal_diff"] if a == "S01" else None)


def _grid_analysis(cfg, grid_meta, policy_meta, stats, full, directions, emit):
    axes, order = cfg["grid"]["axes"], cfg["grid"]["order"]
    tol = cfg["evaluation"]["tie_tolerance_pp"]
    if not grid_meta:
        return
    # Only the whole-unit maximum is shown. No per-direction winners are stitched.
    peak = max(full[g]["ACC"] for g in grid_meta)
    tied = [g for g in grid_meta if peak - full[g]["ACC"] <= tol]
    emit("grid_peak", descriptive_only=True, grid_id=min(tied), ACC=full[min(tied)]["ACC"],
         ties=len(tied), exact_peak=peak, configurations=len(grid_meta))
    for index in range(-1, len(directions)):
        def at(key):
            return full[key] if index < 0 else stats[key][index]

        s, t = (None, None) if index < 0 else directions[index]
        values = np.asarray([at(g)["dS00_pp"] for g in grid_meta])
        default = at("S01")["dS00_pp"]
        wins = _wins(values, tol)
        q = np.quantile(values, [.1, .5, .9], method="linear")
        stable = sum(full[g]["stable_gain"] for g in grid_meta) if index < 0 else None
        emit("grid_robustness", source=s, target=t, cells=len(values), **wins,
             win_rate=wins["wins"] / len(values), stable=stable,
             stable_rate=stable / len(values) if stable is not None else None,
             tie_rate=wins["ties"] / len(values), loss_rate=wins["losses"] / len(values),
             minimum_pp=values.min(), maximum_pp=values.max(), default_pp=default,
             p10_pp=q[0], p50_pp=q[1], p90_pp=q[2],
             default_rank=1 + count(values > default + tol),
             default_ties=count(abs(values - default) <= tol),
             all_fallback=sum(at(g)["zero_weight"] == 1 for g in grid_meta))
    # The teacher has no lambda dimension. Give each physical policy one vote.
    for role, catalog, names, metric in (("student", grid_meta, order, "dS00_pp"),
                                         ("teacher", policy_meta, order[:-1], "V_bar")):
        lookup = {tuple(float(row[k]) for k in names): key for key, row in catalog.items()}
        default = tuple(cfg["defaults"][k] for k in names)
        if role == "student" and default in lookup:
            for i, axis in enumerate(names):
                for offset in (-1, 1):
                    level = axes[axis].index(default[i]) + offset
                    if 0 <= level < len(axes[axis]):
                        p = list(default)
                        p[i] = axes[axis][level]
                        key = lookup[tuple(p)]
                        emit("grid_neighbors", grid_id=key, axis=axis, level=p[i], offset=offset,
                             ACC=full[key]["ACC"], dS00_pp=full[key]["dS00_pp"],
                             dS01_pp=full[key]["dS01_pp"])
        effects = [(a,) for a in names]
        effects += [pair for pair in (("rho", "c_empty"), ("epsilon", "rho"), ("r", "lambda"))
                    if set(pair) <= set(names)]
        for effect in effects:
            ranges = [list(zip(axes[a], axes[a][1:])) for a in effect]
            for intervals in product(*ranges):
                levels = dict(zip(effect, intervals))
                free = [a for a in names if a not in effect]
                contrasts = []
                for rest in product(*(axes[k] for k in free)):
                    corners = []
                    for point in product(*intervals):
                        config = {**dict(zip(free, rest)), **dict(zip(effect, point))}
                        corners.append(lookup[tuple(config[k] for k in names)])
                    contrasts.append(corners)
                signs = [-1, 1] if len(effect) == 1 else [1, -1, -1, 1]
                # Adjacent differences and high-high minus both side corners plus low-low.
                for i in range(-1, len(directions)):
                    def contrast(keys):
                        vals = [(full[k] if i < 0 else stats[k][i])[metric] for k in keys]
                        return fsum(s * v for s, v in zip(signs, vals)) * (100 if role == "teacher" else 1)

                    data = np.asarray([contrast(keys) for keys in contrasts])
                    a = effect[0]
                    b = effect[1] if len(effect) > 1 else None
                    s, t = (None, None) if i < 0 else directions[i]
                    emit("grid_effects", role=role, metric=metric, source=s, target=t, axis=a,
                         low=levels[a][0], high=levels[a][1], other_axis=b,
                         other_low=levels[b][0] if b else None, other_high=levels[b][1] if b else None,
                         pairs=len(data), mean_pp=_mean(data), median_pp=np.median(data),
                         positive_fraction=np.mean(data > tol), minimum_pp=data.min(), maximum_pp=data.max())


def report(out: Path, cases, cfg: dict, grid: list):
    """Score all ordered nonself pairs in sorted order. No partial unit summaries."""
    roster = _catalog(cfg, grid)
    seeds, domains = cfg["seeds"], cfg["domains"]
    require(len(set(seeds)) == len(seeds) > 0 and len(set(domains)) == len(domains) >= 2,
            "invalid pairing roster")
    directions = [(s, t) for s in domains for t in domains if s != t]
    expected = [(s, t, seed) for s, t in directions for seed in seeds]
    records, curves = [], Curves()
    with Tables(out) as tables:
        for index, (s, t, seed, y, block) in enumerate(cases):
            require(index < len(expected) and expected[index] == (s, t, seed), "case order or duplicate")

            def emit(table, **row):
                tables.emit(table, source=s, target=t, seed=seed, **row)

            records.append(_case(np.asarray(y), block, seed, roster, cfg, emit))
            curves.add(s, t, seed, block, cfg["grid"]["student_aliases"], tables.emit)
            del block, y
        require(len(records) == len(expected), "missing cases")
        curves.finish(len(seeds), tables.emit)
        gm, pm = roster[-2:]
        stats, full = _summarize(records, directions, cfg, gm, pm, tables.emit)
        _mechanisms(cfg, stats, full, directions, tables.emit)
        _grid_analysis(cfg, gm, pm, stats, full, directions, tables.emit)
