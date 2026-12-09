"""Paired evaluation and deterministic, independently reproducible reports."""
import json

import numpy as np

from graphcpf_entry import hash_bytes, json_bytes, raw_asset
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name
from graphcpf_seal import BLIND_DIAGNOSTICS, reference_bytes


VARIANTS = ("A_0", "A_mu", "B_var", "B_2", "C_2", "B_no_edge")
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


def stratification(plan):
    grid = directions(plan)
    return {
        "macro": grid, "upscale": [(s, t) for s, t in grid if s > t],
        "downscale": [(s, t) for s, t in grid if s < t],
        **{f"source_M{s}": [(src, t) for src, t in grid if src == s] for s in plan["domains"]},
    }



CONTRASTS = {
    "Delta_target": ("C_2", "B_2"),
    "Delta_overall_mu": ("C_2", "A_mu"),
    "Delta_overall_0": ("C_2", "A_0"),
    "Delta_source_mean": ("A_mu", "A_0"),
    "Delta_var": ("B_var", "A_mu"),
    "Delta_cond_vs_var": ("B_2", "B_var"),
    "Delta_edge": ("B_2", "B_no_edge"),
}
REFERENCE_MODELS = ("A_0", "A_mu", "B_2", "C_2")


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


def aggregate(plan, grouped, draws):
    per_direction = {}
    for direction, units in grouped.items():
        models = {name: [unit["metrics"][name] for unit in units if name in unit["metrics"]] for name in VARIANTS}
        per_direction[direction] = {"metrics": {key: means(rows) for key, rows in models.items() if rows},
                                    "seed_std": {key: standard_deviations(rows) for key, rows in models.items() if rows}}
    baseline = plan["disrfm_table22"]

    def summarize(grid):
        metrics = {name: means([per_direction[direction]["metrics"][name] for direction in grid
                               if name in per_direction[direction]["metrics"]]) for name in VARIANTS}
        deltas = {}
        for key in CONTRASTS:
            registered = [direction for direction in grid
                          if key != "Delta_edge" or list(direction) in plan["pilot_directions"]]
            deltas[key] = {}
            for metric in METRICS:
                matrix = {direction: [row["deltas"].get(key, {}).get(metric) for row in grouped[direction]]
                          for direction in registered}
                deltas[key][metric] = paired_summary(matrix, registered, draws, metric == "NLL")
        return {"direction_count": len(grid), "metrics": metrics, "delta": deltas}

    strata = {name: summarize(grid) for name, grid in stratification(plan).items()}
    for (source, target), row in per_direction.items():
        key = direction_name(source, target)
        row["delta"] = summarize([(source, target)])["delta"]
        row["disrfm_gap_acc_pp"] = {
            name: {variant: row["metrics"][name]["ACC"] - entry["mean_pct"]
                   for variant, entry in baseline["directions"][key].items()} for name in REFERENCE_MODELS
        }
    published_macro = {
        name: float(np.mean([row[name]["mean_pct"] for row in baseline["directions"].values()]))
        for name in baseline["macro_mean_pct"]
    }
    return {
        "directions": {direction_name(*direction): row for direction, row in per_direction.items()},
        "strata": strata,
        "disrfm_table22": baseline,
        "disrfm_macro_gap_acc_pp": {
            name: {variant: strata["macro"]["metrics"][name]["ACC"] - value
                   for variant, value in published_macro.items()} for name in REFERENCE_MODELS
        },
    }


def diagnostic_summary(plan, grouped, draws):
    records = [row for rows in grouped.values() for row in rows]
    mse = {name: {} for name in ("A_mu", "B_2", "C_2", "B_no_edge")}
    delta = {}
    for direction, rows in grouped.items():
        for name, by_direction in mse.items():
            values = [row["diagnostics"]["target_conditional_mse"].get(name, {}).get("mean") for row in rows]
            by_direction[direction] = [value for value in values if value is not None]
        delta[direction] = []
        for row in rows:
            values = row["diagnostics"]["target_conditional_mse"]
            b, c = (values[name]["mean"] for name in ("B_2", "C_2"))
            delta[direction].append(None if b is None or c is None else c - b)

    def mse_summary(grid):
        summary = paired_summary(delta, grid, draws, lower_is_better=True)
        means_by_model = {}
        for name, values in mse.items():
            direction_means = [np.mean(values[direction]) for direction in grid if values[direction]]
            means_by_model[name] = float(np.mean(direction_means)) if direction_means else None
        a, c = means_by_model["A_mu"], means_by_model["C_2"]
        total = a - c if a is not None and c is not None else None
        share = -summary["mean"] / total if total is not None and total > 0 else None
        return {"mean": means_by_model, "C_2_minus_B_2": summary, "target_marginal_reduction_share": share}

    bias_summary = {}
    for name in VARIANTS[2:]:
        biases = [row["diagnostics"]["margin_transfer"]["source_constant_bias"][name] for row in records
                  if name in row["diagnostics"]["margin_transfer"]["source_constant_bias"]]
        if biases:
            p10, median, p90 = np.quantile(biases, [0.1, 0.5, 0.9])
            bias_summary[name] = {"units": len(biases), "mean": float(np.mean(biases)), "median": float(median),
                                  "p10": float(p10), "p90": float(p90)}
    return {
        "units": records,
        "source_constant_bias_across_units": bias_summary,
        "target_conditional_mse": {name: mse_summary(grid) for name, grid in stratification(plan).items()},
        "target_conditional_mse_by_direction": {direction_name(*key): mse_summary([key]) for key in grouped},
        "bootstrap_replicates": plan["graphcpf"]["bootstrap_replicates"],
        "weighting": "Equal target graphs within unit, equal seeds within direction, equal directions within stratum.",
        "zero_norm_policy": "Cosines with either norm zero and relative L2 with zero B_2 norm are excluded.",
        "target_marginal_reduction_share_definition": "(B_2 - C_2) / (A_mu - C_2), for positive total reduction.",
    }


def validate_units(root, plan, manifest, units, rosters):
    verified = {}
    for source, target in directions(plan):
        for seed in plan["seeds"]:
            row = json.loads(units[unit_name(seed, source, target)])
            expected_models = VARIANTS if [source, target] in plan["pilot_directions"] else VARIANTS[:-1]
            anchor = manifest["v1"]["artifacts"][checkpoint_name(seed, source)]
            if (row["schema"] != 2 or (row["seed"], row["source"], row["target"]) != (seed, source, target)
                    or row["ids"] != rosters[target].tolist() or set(row["logits"]) != set(expected_models)
                    or row["checkpoint_sha256"] != anchor
                    or row["adapter_sha256"] != manifest["artifacts"][adapter_name(seed, source, target)]):
                raise ValueError("sealed unit metadata differs from the registered grid")
            logits = {key: np.asarray(value, dtype=np.float64) for key, value in row["logits"].items()}
            if any(arr.shape != (len(rosters[target]), 2) or not np.isfinite(arr).all() for arr in logits.values()):
                raise ValueError("invalid sealed prediction tensor")
            historical = json.loads(reference_bytes(root, plan, manifest["v1"], unit_name(seed, source, target)))
            if (historical["ids"] != row["ids"] or historical["checkpoint_sha256"] != anchor
                    or not np.array_equal(logits["A_0"], historical["logits"]["A"])):
                raise ValueError("sealed A_0 differs from the v1 reference")
            verified[seed, source, target] = logits
    return verified


def format_metric(number):
    return "—" if number is None else f"{number:.4f}"


def render_report(digest, summary, diagnostics):
    lines = [
        "# GraphCPF-v2 Mutagenicity Edge Shift", "", f"Blind SHA-256 `{digest}`", "",
        "ACC and ROC-AUC are percentages. NLL is in nats. The macro average weights directions equally.",
        "", "| Model | Macro ACC | Macro ROC-AUC | Macro NLL |", "| --- | ---: | ---: | ---: |",
    ]
    for name, metrics in summary["strata"]["macro"]["metrics"].items():
        lines.append("| " + " | ".join([name, *(format_metric(metrics[key]) for key in METRICS)]) + " |")
    lines.extend(["", "B_no_edge uses the four registered pilot directions.", "",
                  "| Direction | " + " | ".join(VARIANTS) + " |",
                  "| --- | " + " | ".join(["---:"] * len(VARIANTS)) + " |"])
    for name, row in summary["directions"].items():
        acc = [format_metric(row["metrics"].get(variant, {}).get("ACC")) for variant in VARIANTS]
        lines.append("| " + " | ".join([name, *acc]) + " |")
    lines.extend(["", "## Paired accuracy changes (pp)", "",
                  "| Contrast | Mean | 95% checkpoint bootstrap CI | Win / tie / loss |",
                  "| --- | ---: | --- | --- |"])
    for name, metrics in summary["strata"]["macro"]["delta"].items():
        row = metrics["ACC"]
        interval = " — " if row["ci95"] is None else " to ".join(map(format_metric, row["ci95"]))
        lines.append(f"| {name} | {format_metric(row['mean'])} | {interval} | "
                     f"{row['wins']} / {row['ties']} / {row['losses']} |")
    lines.extend(["", "## Public DisRFM Table 22 macro ACC gaps (pp)", "",
                  "The reference results use a different backbone.", "",
                  "| Model | DisRFM-E | DisRFM-H | DisRFM-S |", "| --- | ---: | ---: | ---: |"])
    for name, row in summary["disrfm_macro_gap_acc_pp"].items():
        lines.append("| " + " | ".join([name, *(format_metric(row[k]) for k in ("DisRFM-E", "DisRFM-H", "DisRFM-S"))]) + " |")
    lines.extend(["", "## Unlabeled diagnostics", "",
                  "Target condition MSE is evaluated on graphs with edges.", ""])
    for name, mse in diagnostics["target_conditional_mse"]["macro"]["mean"].items():
        lines.append(f"- {name} {format_metric(mse)}")
    lines.extend(["", "Per-unit diagnostics and stratified bootstrap intervals are in `diagnostic_summary.json`.",
                  "Per-unit metrics, per-direction seed variability and all stratified contrasts are in `results_aggregate.json`.", ""])
    return "\n".join(lines).encode()


def unlabeled_summary(plan, units):
    grouped = {}
    for source, target in directions(plan):
        rows = [json.loads(units[unit_name(seed, source, target)]) for seed in plan["seeds"]]
        grouped[source, target] = [{key: row[key] for key in ("seed", "source", "target", "diagnostics")}
                                   for row in rows]
    return {"schema": 2, **diagnostic_summary(plan, grouped, checkpoint_draws(plan))}


def rescore(root, plan, digest, manifest, units):
    from graphcpf_data import load_rosters
    from graphcpf_label_io import read_labels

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
        deltas = {name: contrast(metrics[a], metrics[b]) for name, (a, b) in CONTRASTS.items()
                  if a in metrics and b in metrics}
        grouped[source, target].append({"seed": seed, "source": source, "target": target,
                                        "metrics": metrics, "deltas": deltas})
    draws = checkpoint_draws(plan)
    summary = {"schema": 2, "blind_sha256": digest, "units": [row for rows in grouped.values() for row in rows],
               "bootstrap_replicates": plan["graphcpf"]["bootstrap_replicates"], **aggregate(plan, grouped, draws)}
    return {"results_aggregate.json": json_bytes(summary), "diagnostic_summary.json": json_bytes(diagnostics),
            "REPORT.md": render_report(digest, summary, diagnostics)}
