"""Independent scoring and paired, checkpoint-clustered inference."""
import numpy as np

from graphcpf_data import load_rosters
from graphcpf_diagnostics import PARTS
from graphcpf_entry import anchored, hash_bytes, json_bytes, raw_asset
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
    return {"ACC": float(100 * np.mean(logits.argmax(axis=1) == labels)),
            "AUC": None if auc is None else float(auc),
            "NLL": float(np.logaddexp(0, np.where(positives, -margin, margin)).mean())}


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


def scopes(plan):
    grid = directions(plan)
    return {
        "macro": grid,
        "upscale": [(s, t) for s, t in grid if s > t],
        "downscale": [(s, t) for s, t in grid if s < t],
        **{f"source_M{s}": [(src, t) for src, t in grid if src == s] for s in plan["domains"]},
        **{direction_name(*pair): [pair] for pair in grid},
    }


def contrasts(stage, models):
    output = {}
    for prefix in ("stage1b", "stage2", "stage3"):
        base = f"{prefix}/"
        if base + "A_mu" not in models:
            continue
        output[f"{prefix}/Mean_minus_A0"] = ((base + "A_mu", base + "A_0"),)
        for model in models:
            if model.startswith(base) and model.endswith("_C") and model[:-1] + "B" in models:
                output[f"{model}_target_gain"] = ((model, model[:-1] + "B"),)
            if model.startswith(base) and model.removeprefix(base) in {
                "B_var", "bridge_B_var", "historical_B_var", "tuned_B", "tuned_C", "default_B",
                "default_C", "bridge_B", "bridge_C",
            }:
                output[f"{model}_minus_Mean"] = ((model, base + "A_mu"),)
        if prefix != "stage2":
            for name, left, right in (
                ("representation_at_w_B", "w_B_r_C", "B"),
                ("representation_at_w_C", "C", "w_C_r_B"),
                ("weight_at_r_B", "w_C_r_B", "B"),
                ("weight_at_r_C", "C", "w_B_r_C"),
            ):
                output[f"{prefix}/{name}"] = ((base + "tuned_" + left, base + "tuned_" + right),)
            output[f"{prefix}/swap_interaction"] = (
                (base + "tuned_C", base + "tuned_w_C_r_B"),
                (base + "tuned_B", base + "tuned_w_B_r_C"),
            )
            for part in PARTS:
                for variant in ("B", "C"):
                    output[f"{prefix}/{variant}_{part}_minus_{variant}"] = (
                        (base + f"tuned_{variant}_{part}", base + f"tuned_{variant}"),)
                output[f"{prefix}/{part}_target_gain"] = (
                    (base + f"tuned_C_{part}", base + f"tuned_B_{part}"),)
    if stage in ("stage1b", "stage3"):
        for branch in ("B", "C"):
            output[f"tune64_{branch}"] = ((f"stage1b/tuned_{branch}", f"stage1b/bridge_{branch}"),)
            output[f"tuned64_vs_historical64_{branch}"] = (
                (f"stage1b/tuned_{branch}", f"stage1b/historical_{branch}"),)
            output[f"default_bridge_vs_historical64_{branch}"] = (
                (f"stage1b/bridge_{branch}", f"stage1b/historical_{branch}"),)
            for model in models:
                if model.startswith(("stage1b/gamma_", "stage1b/lambda_")) and model.endswith("_" + branch):
                    output[f"{model}_minus_tuned"] = ((model, f"stage1b/tuned_{branch}"),)
    if stage == "stage3":
        for model in ("A_0", "A_mu"):
            output[f"width_{model}"] = ((f"stage2/{model}", f"stage1b/{model}"),)
        output["width_B_var"] = (("stage2/B_var", "stage1b/bridge_B_var"),)
        output["width_B_var_plus_optimizer_change_vs_historical"] = (
            ("stage2/B_var", "stage1b/historical_B_var"),)
        pairs = {
            "tune128": ("stage3/tuned", "stage2/default"),
            "width_same_default_protocol": ("stage2/default", "stage1b/bridge"),
            "width_vs_historical_default": ("stage2/default", "stage1b/historical"),
            "width_locked_tuned_protocol": ("stage3/tuned", "stage1b/tuned"),
            "combined_vs_historical64": ("stage3/tuned", "stage1b/historical"),
            "combined_vs_bridge64": ("stage3/tuned", "stage1b/bridge"),
        }
        for name, (left, right) in pairs.items():
            for branch in ("B", "C"):
                output[f"{name}_{branch}"] = ((f"{left}_{branch}", f"{right}_{branch}"),)
            output[f"{name}_target_gain_difference"] = (
                (f"{left}_C", f"{left}_B"), (f"{right}_B", f"{right}_C"))
    return output


def observed_effect(row, metric, pairs):
    if any(row[name][metric] is None for pair in pairs for name in pair):
        return None
    return sum(row[left][metric] - row[right][metric] for left, right in pairs)


def summarize_units(plan, stage, units):
    grid = directions(plan)
    by_direction = {(s, t): [units[unit_name(seed, s, t)] for seed in plan["seeds"]] for s, t in grid}
    draws = checkpoint_draws(plan)
    models = sorted(next(iter(units.values())))
    effects = contrasts(stage, models)
    result = {}
    for scope, pairs in scopes(plan).items():
        result[scope] = {"models": {}, "contrasts": {}, "DisRFM_ACC_distance_pp": {}}
        for container, definitions in (("models", {m: None for m in models}), ("contrasts", effects)):
            for name, operands in definitions.items():
                result[scope][container][name] = {}
                for metric in METRICS:
                    values = {pair: [row[name][metric] if operands is None else observed_effect(row, metric, operands)
                                     for row in by_direction[pair]] for pair in pairs}
                    summary = paired_summary(values, pairs, draws, lower_is_better=metric == "NLL")
                    if operands is None:
                        summary = {key: summary[key] for key in ("mean", "ci95", "unavailable")}
                        per_seed = [np.mean([values[pair][i] for pair in pairs if values[pair][i] is not None])
                                    for i in range(len(plan["seeds"]))
                                    if any(values[pair][i] is not None for pair in pairs)]
                        summary["seed_sd"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None
                    result[scope][container][name][metric] = summary
        baseline = plan["disrfm_table22"]["directions"]
        for model in models:
            deltas = {}
            for method in ("DisRFM-E", "DisRFM-H", "DisRFM-S"):
                values = {pair: [row[model]["ACC"] - baseline[direction_name(*pair)][method]["mean_pct"]
                                 for row in by_direction[pair]] for pair in pairs}
                deltas[method] = paired_summary(values, pairs, draws)
            result[scope]["DisRFM_ACC_distance_pp"][model] = deltas
    return result


def loaded_stages(root, plan, hashes, history, graphs, args):
    args_by_stage = {"stage1b": args.stage1b_sha256, "stage2": args.stage2_sha256}
    needed = ("stage1b", "stage2", "stage3") if args.stage == "stage3" else (args.stage,)
    args_by_stage[args.stage] = args.blind_sha256
    loaded = {}
    for stage in needed:
        loaded[stage] = check_blind(
            root, plan, hashes, history, graphs, stage, args_by_stage[stage],
            cv_digest=args.cv_sha256, stage2_digest=args.stage2_sha256,
            stage2=loaded["stage2"][0] if "stage2" in loaded else None,
        )
    return loaded


def compute_score(root, plan, stage, digest, loaded):
    from graphcpf_label_io import read_labels

    rosters = load_rosters(root.parents[1], plan)
    labels = {}
    for domain, ids in rosters.items():
        excluded = np.concatenate([other for other_domain, other in rosters.items() if other_domain != domain])
        labels[domain] = read_labels(raw_asset(plan, "graph_labels"), ids, ids, excluded, plan["graph_count"])
    ledger, diag = {}, {}
    for seed in plan["seeds"]:
        for s, t in directions(plan):
            name = unit_name(seed, s, t)
            ledger[name] = {f"{phase}/{variant}": evaluate_logits(np.asarray(values), labels[t])
                            for phase, (_, units) in loaded.items()
                            for variant, values in units[name]["logits"].items()}
            diag[name] = {phase: units[name]["diagnostics"] for phase, (_, units) in loaded.items()}
    strata = summarize_units(plan, stage, ledger)
    base = {"schema": 1, "stage": stage, "blind_sha256": digest,
            "dependencies": loaded[stage][0]["dependencies"]}
    aggregate = {**base, "bootstrap_replicates": plan["graphcpf"]["bootstrap_replicates"],
                 "bootstrap_seed": BOOTSTRAP_SEED, "units": ledger, "strata": strata}
    report = [f"# GraphCPF scale-tune {stage}", "", f"Blind SHA-256 `{digest}`", "",
              "Direction macro averages. NLL uses natural logarithms. DisRFM distances use the registered published ACC.",
              "", "| Model | ACC % | AUC % | NLL |", "| --- | ---: | ---: | ---: |"]
    for name, metrics in strata["macro"]["models"].items():
        cells = [f"{metrics[m]['mean']:.6f}" if metrics[m]["mean"] is not None else "NA" for m in METRICS]
        report.append("| " + " | ".join([name, *cells]) + " |")
    report.extend(["", "| Contrast | ACC pp | 95% CI | Direction W/T/L | Unit W/T/L |",
                   "| --- | ---: | --- | --- | --- |"])
    for name, metrics in strata["macro"]["contrasts"].items():
        acc = metrics["ACC"]
        low, high = acc["ci95"]
        wtl = "/".join(str(acc[key]) for key in ("wins", "ties", "losses"))
        unit_wtl = "/".join(str(acc["unit_counts"][key]) for key in ("wins", "ties", "losses"))
        report.append(f"| {name} | {acc['mean']:.6f} | [{low:.6f}, {high:.6f}] | {wtl} | {unit_wtl} |")
    files = {"results_aggregate.json": json_bytes(aggregate), "diagnostic_summary.json": json_bytes({**base, "units": diag}),
             "REPORT.md": ("\n".join(report) + "\n").encode()}
    files["diagnostic_manifest.json"] = json_bytes({**base, "outputs": {p: hash_bytes(data) for p, data in files.items()}})
    return files


def score_or_verify(root, plan, hashes, history, graphs, args):
    loaded = loaded_stages(root, plan, hashes, history, graphs, args)
    directory = root / "reports" / args.stage
    if args.command == "score" and any((directory / filename).exists() for filename in (
        "results_aggregate.json", "diagnostic_summary.json", "REPORT.md", "diagnostic_manifest.json"
    )):
        raise FileExistsError("scored outputs already exist")
    files = compute_score(root, plan, args.stage, args.blind_sha256, loaded)
    if args.command == "verify":
        for name, data in files.items():
            if anchored(directory / name, hash_bytes(data)) != data:
                raise ValueError(f"rescored bytes differ for {name}")
        print(f"INDEPENDENT VERIFY {args.stage} {args.blind_sha256} rescored=True", flush=True)
    else:
        for name, data in files.items():
            atomic_write(directory / name, data)
        print(f"SCORED {args.stage} {args.blind_sha256}", flush=True)
