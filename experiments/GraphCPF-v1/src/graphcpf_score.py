"""Paired evaluation and deterministic, independently reproducible reports."""
import json

import numpy as np
from scipy.stats import rankdata

from graphcpf_data import load_rosters
from graphcpf_entry import hash_bytes, json_bytes, raw_asset
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name


VARIANTS = ("A", "B", "C")
METRICS = ("ACC", "AUC", "NLL")
CONTRASTS = {"Delta_target": ("C", "B"), "Delta_overall": ("C", "A"), "Delta_source_v1": ("B", "A")}
WIN_TOLERANCE = 1e-12
BOOTSTRAP_SEED = 81011


def evaluate_logits(logits, labels):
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


def checkpoint_draws(plan):
    """Sample seeds within source domain and keep a checkpoint's targets together."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    shape = (plan["graphcpf"]["bootstrap_replicates"], len(plan["seeds"]))
    return {source: rng.integers(0, len(plan["seeds"]), size=shape) for source in plan["domains"]}


def contrast_summary(by_direction, per_unit, grid, draws, name):
    summaries = {}
    for metric in METRICS:
        direction_values = [by_direction[s, t]["delta"][name][metric] for s, t in grid]
        valid = [value for value in direction_values if value is not None]
        direction_samples = []
        for src, tgt in grid:
            values = [unit["delta"][name][metric] for unit in per_unit[src, tgt]]
            if all(value is None for value in values):
                continue
            direction_samples.append(np.asarray(values, dtype=np.float64)[draws[src]].mean(axis=1))
        interval = None
        if direction_samples:
            boot_means = np.asarray(direction_samples).mean(axis=0)
            interval = np.quantile(boot_means, [0.025, 0.975]).tolist()
        signs = [-value if metric == "NLL" else value for value in valid]
        summaries[metric] = {
            "mean": float(np.mean(valid)) if valid else None,
            "ci95": interval,
            "wins": sum(value > WIN_TOLERANCE for value in signs),
            "ties": sum(abs(value) <= WIN_TOLERANCE for value in signs),
            "losses": sum(value < -WIN_TOLERANCE for value in signs),
            "unavailable": len(grid) - len(valid),
        }
    return summaries


def gap_table(methods, reference):
    return {variant: {name: methods[variant]["ACC"] - value for name, value in reference.items()}
            for variant in VARIANTS}


def aggregate_units(plan, per_unit):
    baseline = plan["disrfm_table22"]
    rows = {}
    for (s, t), units in per_unit.items():
        methods = {variant: means([unit["metrics"][variant] for unit in units]) for variant in VARIANTS}
        references = baseline["directions"][direction_name(s, t)]
        rows[s, t] = {
            "metrics": methods,
            "seed_std": {variant: standard_deviations([unit["metrics"][variant] for unit in units])
                         for variant in VARIANTS},
            "delta": {name: means([unit["delta"][name] for unit in units]) for name in CONTRASTS},
            "disrfm_gap_acc_pp": gap_table(methods, {name: value["mean_pct"] for name, value in references.items()}),
        }
    draws = checkpoint_draws(plan)
    stratified = {
        name: {
            "directions": len(grid),
            "metrics": {variant: means([rows[direction]["metrics"][variant] for direction in grid])
                        for variant in VARIANTS},
            "delta": {contrast_name: contrast_summary(rows, per_unit, grid, draws, contrast_name)
                      for contrast_name in CONTRASTS},
        }
        for name, grid in stratification(plan).items()
    }
    return {
        "directions": {direction_name(s, t): row for (s, t), row in rows.items()},
        "strata": stratified,
        "disrfm_table22": baseline,
        "disrfm_macro_gap_acc_pp": gap_table(stratified["macro"]["metrics"], baseline["macro_mean_pct"]),
        "bootstrap": {"replicates": plan["graphcpf"]["bootstrap_replicates"], "rng_seed": BOOTSTRAP_SEED,
                      "sampling": "source-checkpoint seed clusters within each source domain",
                      "interval": "percentile", "win_tolerance": WIN_TOLERANCE},
    }


def format_number(value, signed=False):
    if value is None:
        return "NA"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def format_report(aggregate):
    def methods_row(row):
        return " | ".join(format_number(row[variant][metric]) for variant in VARIANTS for metric in METRICS)

    headings = " | ".join(f"{variant} {metric}" for variant in VARIANTS for metric in METRICS)
    lines = [
        "# GraphCPF-v1", "", f"Blind SHA-256 `{aggregate['blind_sha256']}`", "",
        "ACC and AUC are percentages. NLL is in nats. Each direction has equal macro weight.",
        "", f"| Direction | {headings} |", f"| {' | '.join(['---'] * 10)} |",
    ]
    for direction, row in aggregate["directions"].items():
        lines.append(f"| {direction} | {methods_row(row['metrics'])} |")
    for stratum, row in aggregate["strata"].items():
        lines.append(f"| **{stratum}** | {methods_row(row['metrics'])} |")
    lines.extend([
        "", "## Paired direction differences", "",
        "ACC and AUC differences are in percentage points. A decrease in NLL is a win. "
        "Intervals resample source checkpoints within source domain.",
        "", "| Stratum | Contrast | Metric | Mean | 95% CI | W / T / L | NA |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for stratum, row in aggregate["strata"].items():
        for name, metrics in row["delta"].items():
            for metric, summary in metrics.items():
                interval = summary["ci95"]
                ci = "NA" if interval is None else "[" + ", ".join(format_number(v, True) for v in interval) + "]"
                counts = f"{summary['wins']} / {summary['ties']} / {summary['losses']}"
                lines.append(f"| {stratum} | {name} | {metric} | {format_number(summary['mean'], True)} "
                             f"| {ci} | {counts} | {summary['unavailable']} |")
    lines.extend(["", "## DisRFM Table 22 accuracy gaps (pp)", "",
                  "The published DisRFM results use five runs. GraphCPF uses the preregistered three seeds.",
                  "", "| Direction | Model | DisRFM-E | DisRFM-H | DisRFM-S |",
                  "| --- | --- | --- | --- | --- |"])
    gaps = {name: row["disrfm_gap_acc_pp"] for name, row in aggregate["directions"].items()}
    gaps["macro"] = aggregate["disrfm_macro_gap_acc_pp"]
    for direction, row in gaps.items():
        for variant, comparisons in row.items():
            values = " | ".join(format_number(comparisons[method], True)
                                for method in ("DisRFM-E", "DisRFM-H", "DisRFM-S"))
            lines.append(f"| {direction} | {variant} | {values} |")
    return ("\n".join(lines) + "\n").encode()


def rescore(root, plan, digest, manifest, units):
    rosters = load_rosters(root.parents[1], plan)
    validated = {}
    for s, t in directions(plan):
        for seed in plan["seeds"]:
            name = unit_name(seed, s, t)
            unit = json.loads(units[name])
            checkpoint = manifest["artifacts"][checkpoint_name(seed, s)]
            adapter = manifest["artifacts"][adapter_name(seed, s, t)]
            if ((unit["schema"], unit["seed"], unit["source"], unit["target"]) != (1, seed, s, t)
                    or unit["ids"] != rosters[t].tolist() or unit["checkpoint_sha256"] != checkpoint
                    or unit["adapter_sha256"] != adapter
                    or set(unit["logits"]) != set(VARIANTS)):
                raise ValueError(f"inconsistent blind unit {name}")
            logits = {method: np.asarray(unit["logits"][method], dtype=np.float64) for method in VARIANTS}
            if any(value.shape != (len(rosters[t]), 2) or not np.isfinite(value).all() for value in logits.values()):
                raise ValueError(f"invalid logits in {name}")
            validated[seed, s, t] = logits, unit["diagnostics"]

    from graphcpf_label_io import read_labels

    raw = raw_asset(plan, "graph_labels")
    per_unit = {(s, t): [] for s, t in directions(plan)}
    diagnostics = {}
    for (seed, s, t), (logits, diagnostic) in validated.items():
        labels = read_labels(raw, rosters[t], rosters[t], rosters[s], plan["graph_count"])
        metrics = {variant: evaluate_logits(logits[variant], labels) for variant in VARIANTS}
        deltas = {name: contrast(metrics[left], metrics[right]) for name, (left, right) in CONTRASTS.items()}
        per_unit[s, t].append({"seed": seed, "source": s, "target": t, "n_target": len(labels),
                               "metrics": metrics, "delta": deltas})
        name = unit_name(seed, s, t)
        diagnostics[name] = {"unit_sha256": manifest["artifacts"][name],
                             "diagnostics_sha256": hash_bytes(json_bytes(diagnostic)),
                             "zero_init_max_abs_error": diagnostic["zero_init_max_abs_error"],
                             "tau": diagnostic["tau"], "primitive_count": diagnostic["primitive_count"],
                             "optimizer_steps": diagnostic["optimizer_steps"]}
    aggregate = {"schema": 1, "blind_sha256": digest, "seeds": plan["seeds"],
                 "units": [unit for group in per_unit.values() for unit in group],
                 **aggregate_units(plan, per_unit)}
    outputs = {"results_aggregate.json": json_bytes(aggregate), "REPORT.md": format_report(aggregate)}
    outputs["diagnostic_manifest.json"] = json_bytes(
        {"schema": 1, "blind_sha256": digest, "units": diagnostics,
         "score_outputs": {name: hash_bytes(contents) for name, contents in outputs.items()}}
    )
    return outputs
