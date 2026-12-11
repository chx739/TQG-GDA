"""Verify the full seal, independently score, and replay all report bytes."""
import numpy as np

from graphcpf_entry import anchored, hash_bytes, json_bytes, raw_asset
from graphcpf_panel import ACCOUNTS, predictions
from graphcpf_seal import check_blind
from graphcpf_storage import atomic_write, directions, unit_name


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
    return {"ACC": float(100 * np.mean((margin >= 0) == labels)),
            "AUC": None if auc is None else float(auc),
            "NLL": float(np.logaddexp(0, np.where(positives, -margin, margin)).mean())}


def direction_name(source, target):
    return f"M{source}->M{target}"


def checkpoint_draws(plan):
    """Resample checkpoint seeds within source and retain all paired targets."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    seeds = len(plan["seeds"])
    shape = (plan["settings"]["bootstrap_replicates"], seeds)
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


def scopes(plan):
    grid = directions(plan)
    return {
        "macro": grid,
        "upscale": [(s, t) for s, t in grid if s > t],
        "downscale": [(s, t) for s, t in grid if s < t],
        **{f"source_M{s}": [(src, t) for src, t in grid if src == s] for s in plan["domains"]},
        **{direction_name(*pair): [pair] for pair in grid},
    }



EXTERNAL_MODELS = ("locked_C", "gamma_0_C", "gamma_0.001_C", "gamma_0.01_C", "gamma_0.05_C",
                   "gamma_0.1_C", "gamma_0.5_C", "gamma_inf_C")

CONTRASTS = {name: terms for account in ACCOUNTS.values() for name, terms in account.items()}


def observed_effect(row, metric, terms):
    if any(row[tag][metric] is None for _, a, b in terms for tag in (a, b)):
        return None
    return sum(coefficient * (row[a][metric] - row[b][metric]) for coefficient, a, b in terms)


def summarize_units(plan, units, locked):
    by_direction = {(s, t): [units[unit_name(seed, s, t)] for seed in plan["seeds"]] for s, t in directions(plan)}
    draws = checkpoint_draws(plan)
    models = {tag: None for tag in sorted(predictions(plan, locked))}
    baseline = plan["disrfm_table22"]
    result = {}
    for scope, pairs in scopes(plan).items():
        row = {"models": {}, "contrasts": {}, "DisRFM_ACC_distance_pp": {}}
        for container, definitions in (("models", models), ("contrasts", CONTRASTS)):
            for tag, terms in definitions.items():
                row[container][tag] = {}
                for metric in METRICS:
                    observed = {pair: [unit[tag][metric] if terms is None else observed_effect(unit, metric, terms)
                                       for unit in by_direction[pair]] for pair in pairs}
                    summary = paired_summary(observed, pairs, draws, lower_is_better=metric == "NLL")
                    if terms is None:
                        summary = {key: summary[key] for key in ("mean", "ci95", "unavailable")}
                        trajectories = zip(*(observed[pair] for pair in pairs), strict=True)
                        per_seed = [np.mean([v for v in r if v is not None]) for r in trajectories
                                    if any(v is not None for v in r)]
                        summary["seed_sd"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None
                    row[container][tag][metric] = summary
        for tag in EXTERNAL_MODELS:
            row["DisRFM_ACC_distance_pp"][tag] = {}
            for method, macro in baseline["macro_mean_pct"].items():
                directions_pct = [baseline["directions"][direction_name(*pair)][method]["mean_pct"] for pair in pairs]
                comparator = macro if scope == "macro" else float(np.mean(directions_pct))
                model_mean = row["models"][tag]["ACC"]["mean"]
                row["DisRFM_ACC_distance_pp"][tag][method] = {
                    "model_minus_published_pp": model_mean - comparator, "published_mean_pct": comparator,
                }
        curve = row["gamma_curve"] = {}
        for branch in ("B", "C"):
            baseline_metrics = row["models"][f"gamma_0_{branch}"]
            curve[branch] = {}
            for gamma in plan["gamma_u"]:
                tag = f"gamma_{gamma}_{branch}"
                current = row["models"][tag]
                acc = baseline_metrics["ACC"]["mean"]
                curve[branch][tag] = {"ACC_retained_pct": 100 * current["ACC"]["mean"] / acc if acc else None,
                                      "NLL_reduction_nat": baseline_metrics["NLL"]["mean"] - current["NLL"]["mean"]}
        result[scope] = row
    return result


def fixed(value, digits=6):
    if value is None:
        return "NA"
    formatted = f"{value:.{digits}f}"
    return formatted.lstrip("-") if float(formatted) == 0 else formatted


def interval(summary):
    values = summary["ci95"]
    return "NA" if values is None else "[" + ", ".join(map(fixed, values)) + "]"


def wtl(counts):
    return "/".join(str(counts[key]) for key in ("wins", "ties", "losses"))


def make_report(strata, digest, cv_digest, recipe):
    rows = ["# GraphCPF-v3-reg", "", f"Blind SHA-256 `{digest}`",
            f"CV SHA-256 `{cv_digest}`", f"Locked recipe `{recipe}`", "",
            "CV uses a frozen backbone trained on its full source domain. Each fold refits coordinates, Mean, and the source reference.",
            "Upscale follows the GraphCPF edge-shift order M3 → M0. DisRFM intervals are unavailable across protocols.",
            "ACC and ROC-AUC are percentages. NLL uses natural logarithms.",
            "Contrast intervals use source-checkpoint cluster resampling. Wins use lower NLL and higher ACC or AUC.",
            "DisRFM Table 22 values are cross-protocol published means."]
    for scope, value in strata.items():
        rows += ["", f"## {scope}", "", "| Model | ACC % [95% CI] | ROC-AUC % [95% CI] | NLL [95% CI] |",
                 "|---|---:|---:|---:|"]
        for model, item in value["models"].items():
            rows.append("| " + " | ".join([model, *(f"{fixed(item[m]['mean'])} {interval(item[m])}" for m in METRICS)]) + " |")
        for account, contrasts in ACCOUNTS.items():
            rows += ["", f"### {account}", "",
                     "| Contrast | Metric | Delta | 95% CI | Direction W/T/L | Unit W/T/L |",
                     "|---|---|---:|---|---|---|"]
            for contrast in contrasts:
                for metric, item in value["contrasts"][contrast].items():
                    rows.append(f"| {contrast} | {metric} | {fixed(item['mean'])} | {interval(item)} | "
                                f"{wtl(item)} | {wtl(item['unit_counts'])} |")
        rows += ["", "### Accuracy retention and NLL reduction relative to gamma=0", "",
                 "| Model | ACC retained % | NLL reduction (nat) |", "|---|---:|---:|"]
        for branches in value["gamma_curve"].values():
            for model, item in branches.items():
                rows.append(f"| {model} | {fixed(item['ACC_retained_pct'])} | {fixed(item['NLL_reduction_nat'])} |")
        rows += ["", "### External benchmark ACC gaps (pp)", "",
                 "| Model | DisRFM-E | DisRFM-H | DisRFM-S |", "|---|---:|---:|---:|"]
        for model, item in value["DisRFM_ACC_distance_pp"].items():
            cols = [fixed(item[f"DisRFM-{method}"]["model_minus_published_pp"]) for method in ("E", "H", "S")]
            rows.append("| " + " | ".join([model, *cols]) + " |")
    return ("\n".join(rows) + "\n").encode()


def compute_score(plan, rosters, digest, manifest, units):
    from graphcpf_label_io import read_labels

    ledger = {}
    for name, row in units.items():
        target = row["target"]
        ids = rosters[target]
        excluded = np.concatenate([other for domain, other in rosters.items() if domain != target])
        y = read_labels(raw_asset(plan, "graph_labels"), ids, ids, excluded, plan["graph_count"])
        ledger[name] = {tag: evaluate_logits(np.asarray(values), y) for tag, values in row["logits"].items()}
    strata = summarize_units(plan, ledger, manifest["recipe"])
    base = {"schema": 1, "blind_sha256": digest, "unit_count": len(units),
            "dependencies": manifest["dependencies"], "recipe": manifest["recipe"]}
    aggregate = {**base, "bootstrap_replicates": plan["settings"]["bootstrap_replicates"],
                 "bootstrap_seed": BOOTSTRAP_SEED, "units": ledger, "strata": strata,
                 "contrast_accounts": ACCOUNTS, "external_benchmark": plan["disrfm_table22"]["source"]}
    diagnostics = {**base, "units": {name: row["diagnostics"] for name, row in units.items()}}
    files = {"results_aggregate.json": json_bytes(aggregate), "diagnostic_summary.json": json_bytes(diagnostics),
             "REPORT.md": make_report(strata, digest, manifest["dependencies"]["cv_lock"], manifest["recipe"])}
    files["diagnostic_manifest.json"] = json_bytes({**base, "outputs": {p: hash_bytes(data) for p, data in files.items()}})
    return files


def score_or_verify(root, plan, hashes, history, graphs, rosters, args):
    reports = root / "reports/stage1b"
    outputs = ("results_aggregate.json", "diagnostic_summary.json", "REPORT.md", "diagnostic_manifest.json")
    manifest, units = check_blind(root, plan, hashes, history, graphs, rosters, args.blind_sha256, args.cv_sha256)
    if args.command == "score" and any((reports / name).exists() or (reports / name).is_symlink() for name in outputs):
        raise FileExistsError("scored outputs already exist")
    files = compute_score(plan, rosters, args.blind_sha256, manifest, units)
    if args.command == "verify":
        for name, data in files.items():
            if anchored(reports / name, hash_bytes(data)) != data:
                raise ValueError(f"rescored bytes differ for {name}")
        print(f"INDEPENDENT VERIFY stage1b {args.blind_sha256} units={len(units)} rescored=True", flush=True)
    else:
        for name, data in files.items():
            atomic_write(reports / name, data)
        print(f"SCORED stage1b {args.blind_sha256} units={len(units)}", flush=True)
