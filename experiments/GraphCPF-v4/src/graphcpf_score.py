"""Verify the full seal, independently score, and replay all report bytes."""
import numpy as np

from graphcpf_entry import anchored, hash_bytes, json_bytes, raw_asset
from graphcpf_data import load_rosters
from graphcpf_history import STATIC
from graphcpf_readout import ARMS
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



C_CURVE = ("V4_u0", "V4_C0.01", "V4_C0.1", "V4", "V4_C10")
EXTERNAL_MODELS = ("M_ref", "V4_S_corr", "V4_ST_corr", *C_CURVE)
HISTORY_COMPARATORS = ("hist_v3_C3_rho0", "hist_v3_reg_locked_C", "hist_v3_reg_gamma_0p01_C")


def comparisons(*pairs):
    return {f"{a} − {b}": (a, b) for a, b in pairs}


ACCOUNTS = {
    "Main model": comparisons(*(("V4", b) for b in ("M_ref", "A_mu", *HISTORY_COMPARATORS))),
    "Target input and operator subtraction": comparisons(
        ("V4", "V4_S_corr"), ("V4_ST_corr", "V4_S_corr"), ("V4", "V4_ST_corr"),
        ("V4_S_corr", "M_ref"), ("V4_ST_corr", "M_ref")),
    "Learned readout and reference offset": comparisons(
        ("V4", "V4_u0"), ("V4_u0", "M_ref"), ("V4", "V4_no_wref"), ("V4_no_wref", "M_ref")),
    "C sensitivity": comparisons(*((tag, b) for tag in ("V4_C0.01", "V4_C0.1", "V4_C10") for b in ("V4", "M_ref"))),
    "Ridge sensitivity": comparisons(*((tag, b) for tag in ("V4_tau1e-2", "V4_tau1e-1")
                                       for b in ("V4", "M_ref", tag + "_S_corr", tag + "_u0"))),
}
EXTERNAL_ACCOUNT = "Published DisRFM Table 22 accuracy gaps"
CONTRASTS = {name: pair for account in ACCOUNTS.values() for name, pair in account.items()}


def observed_effect(row, metric, pair):
    a, b = (row[tag][metric] for tag in pair)
    return None if a is None or b is None else a - b


def c_curve(pairs, plan, diagnostics):
    names = [unit_name(seed, s, t) for s, t in pairs for seed in plan["seeds"]]
    result = {}
    for tag in C_CURVE:
        rows = [diagnostics[name]["readout"][tag] for name in names]
        result[tag] = {"u_l2": float(np.mean([row["u_l2"] for row in rows])),
                       **{split: {key: float(np.mean([row[split]["abs_u_dot_d"][key] for row in rows]))
                                  for key in ("mean", "median", "p90")} for split in ("source", "target")}}
    return result


def summarize_units(plan, units, diagnostics):
    by_direction = {(s, t): [units[unit_name(seed, s, t)] for seed in plan["seeds"]] for s, t in directions(plan)}
    draws = checkpoint_draws(plan)
    models = {tag: None for tag in sorted((*STATIC, *ARMS))}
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
        row["C_readout_curve"] = c_curve(pairs, plan, diagnostics)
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


def acc_status(summary):
    ci = summary["ci95"]
    if ci is None:
        return "区间不可用"
    if ci[0] <= 0 <= ci[1]:
        return "未观察到统计确定增益（区间跨零）"
    return "宏 ACC 增益" if ci[0] > 0 else "宏 ACC 下降"


def macro_decisions(strata):
    macro = strata["macro"]["contrasts"]
    mechanisms = ("V4 − V4_S_corr", "V4 − M_ref", "V4_ST_corr − V4_S_corr", "V4 − V4_ST_corr",
                  "V4 − V4_u0", "V4 − V4_no_wref")
    return {
        "mechanism": {tag: acc_status(macro[tag]["ACC"]) for tag in mechanisms},
        "performance": {f"V4 − {tag}": acc_status(macro[f"V4 − {tag}"]["ACC"]) for tag in HISTORY_COMPARATORS},
    }


def make_report(strata, digest, evidence):
    rows = ["# GraphCPF-v4", "", f"Blind SHA-256 `{digest}`", f"Calibration SHA-256 `{evidence}`",
            "", "The registered primary model is V4 (τ=0.001, C=1, source-reference offset).",
            "ACC and ROC-AUC are percentages. NLL uses natural logarithms.",
            "Contrast intervals resample source checkpoints with paired targets. Lower NLL is better.",
            "Upscale follows the edge-shift order M3 → M0. DisRFM gaps compare published means across protocols."]
    for account, title in (("mechanism", "机制跑通门槛"), ("performance", "性能推进门槛")):
        rows += ["", f"## {title}", ""]
        for tag, status in macro_decisions(strata)[account].items():
            item = strata["macro"]["contrasts"][tag]["ACC"]
            rows.append(f"- {tag} · {fixed(item['mean'])} pp {interval(item)} · {status}")
    h = strata["macro"]["DisRFM_ACC_distance_pp"]["V4"]["DisRFM-H"]
    rows += ["", f"- V4 − DisRFM-H · {fixed(h['model_minus_published_pp'])} pp"]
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
        rows += ["", "### C sensitivity readout amplitudes", "",
                 "| Model | u norm | Source mean / median / P90 absolute contribution | Target mean / median / P90 absolute contribution |",
                 "|---|---:|---:|---:|"]
        for model, item in value["C_readout_curve"].items():
            cols = [" / ".join(fixed(item[s][k]) for k in ("mean", "median", "p90")) for s in ("source", "target")]
            rows.append("| " + " | ".join([model, fixed(item["u_l2"]), *cols]) + " |")
        rows += ["", f"### {EXTERNAL_ACCOUNT} (pp)", "",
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
    unit_diagnostics = {name: row["diagnostics"] for name, row in units.items()}
    strata = summarize_units(plan, ledger, unit_diagnostics)
    base = {"schema": 1, "blind_sha256": digest, "unit_count": len(units),
            "calibration_sha256": manifest["calibration_sha256"], "primary": "V4"}
    aggregate = {**base, "bootstrap_replicates": plan["settings"]["bootstrap_replicates"],
                 "bootstrap_seed": BOOTSTRAP_SEED, "units": ledger, "strata": strata,
                 "contrast_accounts": {**ACCOUNTS, EXTERNAL_ACCOUNT: list(EXTERNAL_MODELS)},
                 "macro_acc_decisions": macro_decisions(strata), "external_benchmark": plan["disrfm_table22"]["source"]}
    diagnostics = {**base, "units": unit_diagnostics}
    files = {"results_aggregate.json": json_bytes(aggregate), "diagnostic_summary.json": json_bytes(diagnostics),
             "REPORT.md": make_report(strata, digest, manifest["calibration_sha256"])}
    files["diagnostic_manifest.json"] = json_bytes({**base, "outputs": {p: hash_bytes(data) for p, data in files.items()}})
    return files


def score_or_verify(root, plan, hashes, inputs, args):
    reports = root / "reports"
    outputs = ("results_aggregate.json", "diagnostic_summary.json", "REPORT.md", "diagnostic_manifest.json")
    rosters = load_rosters(root.parents[1], plan)
    manifest, units = check_blind(root, plan, hashes, inputs, rosters, args.blind_sha256)
    if args.command == "score" and any((reports / name).exists() or (reports / name).is_symlink() for name in outputs):
        raise FileExistsError("scored outputs already exist")
    files = compute_score(plan, rosters, args.blind_sha256, manifest, units)
    if args.command == "verify":
        for name, data in files.items():
            if anchored(reports / name, hash_bytes(data)) != data:
                raise ValueError(f"rescored bytes differ for {name}")
        print(f"INDEPENDENT VERIFY {args.blind_sha256} units={len(units)} rescored=True", flush=True)
    else:
        for name, data in files.items():
            atomic_write(reports / name, data)
        print(f"SCORED {args.blind_sha256} units={len(units)}", flush=True)
