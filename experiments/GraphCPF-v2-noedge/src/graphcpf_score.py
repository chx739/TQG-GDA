"""Paired evaluation and deterministic independent scoring."""
import json

import numpy as np

from graphcpf_protocol import ARCHIVED_MODELS, COMPONENTS, MODELS, MSE_MODELS, PAIR, REPLAY_TOLERANCE, SWAPS, stats
from graphcpf_entry import json_bytes, raw_asset
from graphcpf_seal import BLIND_DIAGNOSTICS
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name


METRICS = ("ACC", "AUC", "NLL")
WIN_TOLERANCE = 1e-12
BOOTSTRAP_SEED = 81011


def evaluate_logits(logits, labels):
    from scipy.stats import rankdata

    margin = logits[:, 1] - logits[:, 0]
    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = len(labels) - n_pos
    auc = None
    if n_pos and n_neg:
        ranks = rankdata(margin, method="average")
        auc = 100 * (ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"ACC": float(100 * np.mean(logits.argmax(axis=1) == labels)),
            "AUC": None if auc is None else float(auc),
            "NLL": float(np.logaddexp(0, np.where(positives, -margin, margin)).mean())}


def contrast(left, right):
    return {metric: (left[metric] - right[metric]
                     if left[metric] is not None and right[metric] is not None else None)
            for metric in METRICS}


def means(rows):
    result = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = float(np.mean(values)) if values else None
    return result


def standard_deviations(rows):
    result = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return result


def direction_name(source, target):
    return f"M{source}->M{target}"


def checkpoint_draws(plan):
    """Resample checkpoint seeds within source and retain all paired targets."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    seeds = len(plan["seeds"])
    shape = (plan["graphcpf"]["bootstrap_replicates"], seeds)
    return {source: rng.integers(0, seeds, size=shape) for source in plan["domains"]}


def paired_summary(grouped, grid, draws, lower_is_better=False):
    values, unit_values, bootstrap = [], [], []
    for (source, target) in grid:
        seeds = np.asarray(grouped[source, target], dtype=np.float64)
        valid = np.isfinite(seeds)
        if not valid.any():
            continue
        values.append(float(seeds[valid].mean()))
        unit_values.extend(seeds[valid].tolist())
        samples = seeds[draws[source]]
        count = np.isfinite(samples).sum(axis=1)
        bootstrap.append(np.divide(np.nansum(samples, axis=1), count, out=np.full(len(count), np.nan),
                                   where=count > 0))
    def counts(rows):
        signs = [-value if lower_is_better else value for value in rows]
        return {"wins": sum(value > WIN_TOLERANCE for value in signs),
                "ties": sum(abs(value) <= WIN_TOLERANCE for value in signs),
                "losses": sum(value < -WIN_TOLERANCE for value in signs)}
    interval = None
    if bootstrap:
        samples = np.stack(bootstrap)
        count = np.isfinite(samples).sum(axis=0)
        pooled = np.nansum(samples, axis=0)[count > 0] / count[count > 0]
        if len(pooled):
            interval = np.quantile(pooled, [0.025, 0.975]).tolist()
    return {
        "mean": float(np.mean(values)) if values else None,
        "ci95": interval,
        **counts(values),
        "unit_counts": counts(unit_values),
        "unavailable": len(grid) - len(values),
    }





PROJECTIONS = tuple(f"{name}_{part}" for name in MODELS for part in COMPONENTS)
PILOT_B = "B_no_edge_historical"
VARIANTS = (*ARCHIVED_MODELS, *PAIR, *SWAPS, *PROJECTIONS, PILOT_B)
COMPARISONS = {
    "C_no_edge − B_no_edge": (("C_no_edge", "B_no_edge"),),
    "B_2 − B_no_edge": (("B_2", "B_no_edge"),),
    "C_2 − C_no_edge": (("C_2", "C_no_edge"),),
    "Edge routing difference-in-differences": (("C_2", "B_2"), ("B_no_edge", "C_no_edge")),
    **{f"C_no_edge − {base}": (("C_no_edge", base),) for base in ("A_0", "A_mu", "B_var")},
    "C_2 − B_2": (("C_2", "B_2"),),
    "B_no_edge − historical B_no_edge": (("B_no_edge", PILOT_B),),
    "Swap representation at w_B": (("w_B_r_C", "B_2"),),
    "Swap representation at w_C": (("C_2", "w_C_r_B"),),
    "Swap weight at r_B": (("w_C_r_B", "B_2"),),
    "Swap weight at r_C": (("C_2", "w_B_r_C"),),
    "Swap interaction at B_2": (("C_2", "w_C_r_B"), ("B_2", "w_B_r_C")),
    **{f"{model}_{part} − {model}": ((f"{model}_{part}", model),)
       for model in MODELS for part in COMPONENTS},
    **{f"{c}_{part} − {b}_{part}": ((f"{c}_{part}", f"{b}_{part}"),)
       for b, c in (("B_2", "C_2"), PAIR) for part in COMPONENTS},
}


def scopes(plan):
    grid = directions(plan)
    pilots = [tuple(direction) for direction in plan["pilot_directions"]]
    return {
        "all": grid,
        "upscale": [(s, t) for s, t in grid if s > t],
        "downscale": [(s, t) for s, t in grid if s < t],
        **{f"source_M{s}": [(src, t) for src, t in grid if src == s] for s in plan["domains"]},
        "pilots": pilots,
        **{direction_name(*direction): [direction] for direction in grid},
        **{f"pilot_{direction_name(*direction)}": [direction] for direction in pilots},
    }


def effect(metrics, pairs):
    if any(name not in metrics for pair in pairs for name in pair):
        return {metric: None for metric in METRICS}
    deltas = [contrast(metrics[a], metrics[b]) for a, b in pairs]
    return {metric: (sum(row[metric] for row in deltas)
                     if all(row[metric] is not None for row in deltas) else None)
            for metric in METRICS}


def aggregate(plan, grouped, draws):
    per_direction = {}
    baseline = plan["disrfm_table22"]
    for direction, rows in grouped.items():
        by_model = {name: [row["metrics"][name] for row in rows if name in row["metrics"]] for name in VARIANTS}
        per_direction[direction] = {
            "metrics": {name: means(values) for name, values in by_model.items() if values},
            "seed_std": {name: standard_deviations(values) for name, values in by_model.items() if values},
        }

    def summarize(grid):
        active = {name: [per_direction[d]["metrics"][name] for d in grid
                         if name in per_direction[d]["metrics"]] for name in VARIANTS}
        deltas = {
            name: {
                metric: paired_summary({d: [row["deltas"][name][metric] for row in grouped[d]] for d in grid},
                                       grid, draws, metric == "NLL")
                for metric in METRICS}
            for name in COMPARISONS
        }
        gaps = {}
        for model in baseline["macro_mean_pct"]:
            values = {d: baseline["directions"][direction_name(*d)][model]["mean_pct"] for d in grid}
            matrix = {d: [row["metrics"]["C_no_edge"]["ACC"] - values[d] for row in grouped[d]] for d in grid}
            gaps[model] = {"published_acc_pct": float(np.mean(list(values.values()))),
                           **paired_summary(matrix, grid, draws)}
        return {
            "direction_count": len(grid),
            "metrics": {name: means(rows) for name, rows in active.items() if rows},
            "metric_direction_count": {name: len(rows) for name, rows in active.items() if rows},
            "deltas": deltas,
            "C_no_edge_disrfm_gap_acc_pp": gaps,
        }

    return {
        "directions": {direction_name(*d): row for d, row in per_direction.items()},
        "strata": {name: summarize(grid) for name, grid in scopes(plan).items()},
        "disrfm_table22": baseline,
    }


def diagnostic_summary(plan, grouped, draws):
    grouped_stats = {
        d: [row["diagnostics"]["target_conditional_mse"] for row in rows] for d, rows in grouped.items()
    }

    def mse_summary(grid):
        averages = {}
        for model in MSE_MODELS:
            matrix = {d: [values[model]["mean"] for values in grouped_stats[d]] for d in grid}
            averages[model] = paired_summary(matrix, grid, draws, lower_is_better=True)["mean"]
        pairs = {}
        baseline = averages["A_mu"]
        for b, c in (("B_2", "C_2"), PAIR):
            matrix = {d: [row["diagnostics"]["target_paired_conditional_mse"][f"{c}_minus_{b}"]["mean"]
                          for row in grouped[d]] for d in grid}
            paired = paired_summary(matrix, grid, draws, lower_is_better=True)
            total = None if baseline is None or averages[c] is None else baseline - averages[c]
            share = None if total is None or total <= 0 else -paired["mean"] / total
            pairs[f"{c}_minus_{b}"] = {"paired": paired, "target_marginal_reduction_share": share}
        return {"mse": averages, "pairs": pairs}

    records = [row for rows in grouped.values() for row in rows]
    return {
        "units": records,
        "target_conditional_mse": {name: mse_summary(grid) for name, grid in scopes(plan).items()},
        "source_constant_bias_across_units": {
            name: stats([row["diagnostics"]["margin_transfer"]["source_constant_bias"][name] for row in records])
            for name in MODELS},
        "bootstrap_replicates": plan["graphcpf"]["bootstrap_replicates"],
        "weighting": "Equal graphs within unit, equal seeds within direction, equal directions within stratum.",
        "mse_mask": "Strictly positive target incident-node count.",
        "collapse_mask": "At least two incident nodes; exclude undefined cosines and zero B norm for relative L2.",
        "projection_mask": "Fewer than two incident nodes zeros alpha and the parallel/perpendicular components. "
                           "The constant control adds the same source offset to every graph.",
        "energy_definition": "Squared component L2 divided by squared relationship L2 plus 1e-12.",
        "marginal_share_definition": "(B - C) / (A_mu - C) when total reduction is positive.",
    }


def unlabeled_summary(plan, units):
    grouped = {}
    for source, target in directions(plan):
        rows = [json.loads(units[unit_name(seed, source, target)]) for seed in plan["seeds"]]
        grouped[source, target] = [{key: row[key] for key in ("seed", "source", "target", "diagnostics")}
                                   for row in rows]
    return {"schema": 3, **diagnostic_summary(plan, grouped, checkpoint_draws(plan))}


def validate_units(root, plan, manifest, units, rosters):
    from graphcpf_replay import reference_unit

    verified = {}
    references = manifest["historical"]
    for source, target in directions(plan):
        for seed in plan["seeds"]:
            row = json.loads(units[unit_name(seed, source, target)])
            pilot = [source, target] in plan["pilot_directions"]
            expected = VARIANTS if pilot else VARIANTS[:-1]
            ckpt = references["v1"]["artifacts"][checkpoint_name(seed, source)]
            name = adapter_name(seed, source, target)
            diagnostic = row["diagnostics"]
            if (row["schema"] != 3 or (row["seed"], row["source"], row["target"]) != (seed, source, target)
                    or row["ids"] != rosters[target].tolist() or set(row["logits"]) != set(expected)
                    or row["checkpoint_sha256"] != ckpt or row["adapter_sha256"] != manifest["artifacts"][name]
                    or row["historical_adapter_sha256"] != references["v2"]["artifacts"][name]
                    or diagnostic["mean_head_matches_archive"] is not True):
                raise ValueError("sealed unit metadata differs from the registered grid")
            parity = diagnostic["historical_replay_max_logit_error"]
            initial = diagnostic["zero_init_max_logit_error"]
            if (set(parity) != {"A_mu", "B_2", "C_2"} or set(initial) != set(PAIR)
                    or any(not 0 <= x < REPLAY_TOLERANCE for x in (*parity.values(), *initial.values()))):
                raise ValueError("historical replay or initialization gate failed")
            predictions = {key: np.asarray(value, dtype=np.float64) for key, value in row["logits"].items()}
            if any(arr.shape != (len(rosters[target]), 2) or not np.isfinite(arr).all()
                   for arr in predictions.values()):
                raise ValueError("invalid sealed prediction tensor")
            historical = reference_unit(root, plan, references, seed, source, target, rosters[target])
            if any(not np.array_equal(predictions[name], historical["logits"][name]) for name in ARCHIVED_MODELS):
                raise ValueError("sealed historical logits differ from archived calibration")
            if pilot:
                old = np.asarray(historical["logits"]["B_no_edge"], dtype=np.float64)
                error = float(np.max(np.abs(predictions["B_no_edge"] - old)))
                if (not np.array_equal(predictions[PILOT_B], old) or error >= REPLAY_TOLERANCE
                        or error != diagnostic["historical_pilot_B_max_logit_error"]):
                    raise ValueError("sealed pilot predictions differ from archived calibration")
            verified[seed, source, target] = predictions
    return verified


def rescore(root, plan, digest, manifest, units):
    from graphcpf_data import load_rosters
    from graphcpf_label_io import read_labels
    from graphcpf_report import render_report

    diagnostic = unlabeled_summary(plan, units)
    if json_bytes(diagnostic) != units[BLIND_DIAGNOSTICS]:
        raise ValueError("blind unlabeled summary differs from sealed unit diagnostics")
    diagnostics = {"blind_sha256": digest, **diagnostic}
    rosters = load_rosters(root.parents[1], plan)
    verified = validate_units(root, plan, manifest, units, rosters)
    grouped = {direction: [] for direction in directions(plan)}
    for (seed, source, target), logits in verified.items():
        ids = rosters[target]
        denied = np.concatenate([values for domain, values in rosters.items() if domain != target])
        labels = read_labels(raw_asset(plan, "graph_labels"), ids, ids, denied, plan["graph_count"])
        metrics = {name: evaluate_logits(value, labels) for name, value in logits.items()}
        deltas = {name: effect(metrics, pairs) for name, pairs in COMPARISONS.items()}
        grouped[source, target].append({"seed": seed, "source": source, "target": target,
                                        "metrics": metrics, "deltas": deltas})
    draws = checkpoint_draws(plan)
    summary = {
        "schema": 3, "blind_sha256": digest,
        "units": [row for rows in grouped.values() for row in rows],
        "bootstrap_replicates": plan["graphcpf"]["bootstrap_replicates"], "bootstrap_seed": BOOTSTRAP_SEED,
        "unlabeled_diagnostics": diagnostics,
        **aggregate(plan, grouped, draws),
    }
    return {"results_aggregate.json": json_bytes(summary), "diagnostic_summary.json": json_bytes(diagnostics),
            "REPORT.md": render_report(digest, summary, diagnostics)}
