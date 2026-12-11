"""Verify the full seal, independently score, and replay all report bytes."""
import json
from math import ceil

import numpy as np
import torch

from graphcpf_assets import graph_path, torch_bytes, torch_read
from graphcpf_blind import PREDICTIONS, VARIANTS
from graphcpf_entry import anchored, hash_bytes, json_bytes, raw_asset, regular_file
from graphcpf_history import STATIC, V1, archive_path, check_logits, historical_logits, source_assets
from graphcpf_pipeline import inventory, require_inventory
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, directions, sha256_file, unit_name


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



EXTERNAL_MODELS = ("M_ref", "C3", "C3_u0", "C3_rho0", "V2_cont_C")
def validate_parameters(values, expected):
    if set(values) != set(expected) or any(
            values[key].shape != shape or values[key].dtype != torch.float32 or not torch.isfinite(values[key]).all()
            for key, shape in expected.items()):
        raise ValueError("invalid weight tensor inventory")


ACCOUNTS = {
    "Source reference": {
        "M_ref − A_mu": ((1, "M_ref", "A_mu"),),
        "M_ref − historical tuned_B": ((1, "M_ref", "tuned_B"),),
    },
    "V3 main model": {
        "C3 − B3": ((1, "C3", "B3"),),
        "B3 − M_ref": ((1, "B3", "M_ref"),),
        "C3 − M_ref": ((1, "C3", "M_ref"),),
        "C3 − historical tuned_C": ((1, "C3", "tuned_C"),),
        "C3 − historical tuned_w_B_r_C": ((1, "C3", "tuned_w_B_r_C"),),
    },
    "Incremental readout": {
        "C3 − C3_u0": ((1, "C3", "C3_u0"),),
        "B3 − B3_u0": ((1, "B3", "B3_u0"),),
        "(C3 − B3) − (C3_u0 − B3_u0)": ((1, "C3", "B3"), (-1, "C3_u0", "B3_u0")),
        **{f"{tag} − {tag}_drop_u": ((1, tag, f"{tag}_drop_u"),)
           for tag in ("C3", "B3", "C3_rho0", "B3_rho0")},
    },
    "Score-change constraint": {
        "C3 − C3_rho0": ((1, "C3", "C3_rho0"),),
        "B3 − B3_rho0": ((1, "B3", "B3_rho0"),),
        "(C3 − B3) − (C3_rho0 − B3_rho0)": ((1, "C3", "B3"), (-1, "C3_rho0", "B3_rho0")),
    },
    "Same-budget V2 continuation": {
        "C3_rho0 − V2_cont_C": ((1, "C3_rho0", "V2_cont_C"),),
        "B3_rho0 − V2_cont_B": ((1, "B3_rho0", "V2_cont_B"),),
        "(C3_rho0 − B3_rho0) − (V2_cont_C − V2_cont_B)":
            ((1, "C3_rho0", "B3_rho0"), (-1, "V2_cont_C", "V2_cont_B")),
        "C3 − V2_cont_C": ((1, "C3", "V2_cont_C"),),
        "V2 weight at B representation": ((1, "V2_cont_w_C_r_B", "V2_cont_B"),),
        "V2 weight at C representation": ((1, "V2_cont_C", "V2_cont_w_B_r_C"),),
        "V2 representation at B weight": ((1, "V2_cont_w_B_r_C", "V2_cont_B"),),
        "V2 representation at C weight": ((1, "V2_cont_C", "V2_cont_w_C_r_B"),),
        "V2 weight main effect":
            ((.5, "V2_cont_w_C_r_B", "V2_cont_B"), (.5, "V2_cont_C", "V2_cont_w_B_r_C")),
        "V2 representation main effect":
            ((.5, "V2_cont_w_B_r_C", "V2_cont_B"), (.5, "V2_cont_C", "V2_cont_w_C_r_B")),
        "V2 swap interaction":
            ((1, "V2_cont_C", "V2_cont_w_B_r_C"), (-1, "V2_cont_w_C_r_B", "V2_cont_B")),
    },
    "Variance projection diagnostics": {
        **{f"{branch}3_d_{p} − {branch}3": ((1, f"{branch}3_d_{p}", f"{branch}3"),)
           for branch in ("B", "C") for p in ("parallel", "orthogonal")},
        **{f"C3_d_{p} − B3_d_{p}": ((1, f"C3_d_{p}", f"B3_d_{p}"),)
           for p in ("parallel", "orthogonal")},
    },
}

CONTRASTS = {name: terms for account in ACCOUNTS.values() for name, terms in account.items()}


def observed_effect(row, metric, terms):
    if any(row[tag][metric] is None for _, a, b in terms for tag in (a, b)):
        return None
    return sum(coefficient * (row[a][metric] - row[b][metric]) for coefficient, a, b in terms)


def summarize_units(plan, units):
    by_direction = {(s, t): [units[unit_name(seed, s, t)] for seed in plan["seeds"]] for s, t in directions(plan)}
    draws = checkpoint_draws(plan)
    models = {tag: None for tag in sorted(PREDICTIONS)}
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
        result[scope] = row
    return result


def validate_blind(root, plan, hashes, history, graphs, rosters, digest):
    contents = anchored(root / "reports/blind_manifest.json", digest)
    manifest = json.loads(contents)
    expected_metadata = (1, hashes, plan["pins"], history, graphs, plan["settings"])
    if tuple(manifest[k] for k in ("schema", "code", "pins", "history", "graphs", "recipe")) != expected_metadata:
        raise ValueError("blind protocol, code, or asset inventory mismatch")
    for source in plan["domains"]:
        if sha256_file(graph_path(root, source)) != graphs[str(source)][1]:
            raise ValueError(f"prepared graph shard SHA-256 mismatch M{source}")
    expected = inventory(plan)
    names = expected["S"] | expected["A"]
    sealed = root / "results/blind"
    require_inventory(sealed, [*names, "manifest.json"])
    if set(manifest["artifacts"]) != set(names) or regular_file(sealed / "manifest.json").read_bytes() != contents:
        raise ValueError("blind internal manifest or inventory mismatch")
    if set(manifest["coordinates"]) != set(expected["S"]):
        raise ValueError("blind coordinates inventory mismatch")
    references = {}
    batch = plan["settings"]["batch_size"]
    epochs = plan["settings"]["epochs"]
    width, hidden = (plan["settings"][k] for k in ("d", "hidden"))
    psi_shapes = {"w1.weight": (hidden, width), "w2.weight": (width, hidden)}
    for seed in plan["seeds"]:
        for source in plan["domains"]:
            name = checkpoint_name(seed, source)
            coordinates = hash_bytes(torch_bytes(source_assets(root, history, plan, seed, source)))
            if manifest["coordinates"][name] != coordinates:
                raise ValueError(f"historical coordinates changed for {name}")
            reference = torch_read(anchored(sealed / name, manifest["artifacts"][name]))
            if (reference["schema"], reference["seed"], reference["source"], reference["ids"].tolist(),
                    reference["coordinates_sha256"], reference["backbone_sha256"]) != (
                    1, seed, source, rosters[source].tolist(), coordinates, history[archive_path(V1, name)]):
                raise ValueError(f"invalid shared reference identity for {name}")
            if reference["optimizer_steps"] != epochs * ceil(len(rosters[source]) / batch):
                raise ValueError(f"invalid source-reference budget for {name}")
            validate_parameters(reference["psi"], psi_shapes)
            validate_parameters({"w": reference["w"]}, {"w": (width,)})
            references[seed, source] = manifest["artifacts"][name], reference["w"]

    units = {}
    for seed in plan["seeds"]:
        for s, t in directions(plan):
            name, adapter = unit_name(seed, s, t), adapter_name(seed, s, t)
            row = json.loads(anchored(sealed / name, manifest["artifacts"][name]))
            weights = torch_read(anchored(sealed / adapter, manifest["artifacts"][adapter]))
            ref_digest, w_source = references[seed, s]
            if (weights["schema"], weights["seed"], weights["source"], weights["target"],
                    weights["reference_sha256"], set(weights["models"])) != (1, seed, s, t, ref_digest, set(VARIANTS)):
                raise ValueError(f"invalid adaptation checkpoint identity for {name}")
            for tag, params in weights["models"].items():
                validate_parameters(params, {"w_source": (width,), "u": (width,),
                                             **{f"psi.{key}": shape for key, shape in psi_shapes.items()}})
                if not torch.equal(params["w_source"], w_source) or (
                        not VARIANTS[tag].train_u and torch.count_nonzero(params["u"])):
                    raise ValueError(f"invalid frozen readout for {name}:{tag}")
            if (row["schema"], row["seed"], row["source"], row["target"], row["ids"],
                    row["adapter_sha256"], row["reference_sha256"]) != (
                    1, seed, s, t, rosters[t].tolist(), manifest["artifacts"][adapter], ref_digest):
                raise ValueError(f"invalid sealed unit identity for {name}")
            if set(row["logits"]) != PREDICTIONS:
                raise ValueError(f"incomplete prediction inventory for {name}")
            for values in row["logits"].values():
                check_logits(values, len(rosters[t]))
            if {tag: row["logits"][tag] for tag in STATIC} != historical_logits(root, history, name):
                raise ValueError(f"historical logits changed for {name}")
            diag = row["diagnostics"]
            steps = epochs * max(ceil(len(rosters[s]) / batch), ceil(len(rosters[t]) / batch))
            if (diag["optimizer_steps"] != steps or not 0 <= diag["historical_A_mu_max_error"] < 1e-6 or set(diag["initial_max_error"]) != set(VARIANTS)
                    or not all(0 <= err < 1e-6 for err in diag["initial_max_error"].values())
                    or any(set(diag[split]) != set(VARIANTS) or any(
                        not 0 <= d["difference_max_error"] < 1e-5 for d in diag[split].values())
                           for split in ("source", "target"))):
                raise ValueError(f"invalid numerical evidence for {name}")
            units[name] = row
    return units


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


def make_report(strata, digest):
    rows = ["# GraphCPF-v3", "", f"Blind SHA-256 `{digest}`", "",
            "ACC and ROC-AUC are percentages. NLL uses natural logarithms.",
            "Contrast intervals use source-checkpoint cluster resampling. Wins use lower NLL and higher ACC or AUC.",
            "DisRFM Table 22 values are cross-protocol published means."]
    for scope, value in strata.items():
        rows += ["", f"## {scope}", "", "| Model | ACC % | ROC-AUC % | NLL |", "|---|---:|---:|---:|"]
        for model, item in value["models"].items():
            rows.append("| " + " | ".join([model, *(fixed(item[m]["mean"]) for m in METRICS)]) + " |")
        for account, contrasts in ACCOUNTS.items():
            rows += ["", f"### {account}", "",
                     "| Contrast | Metric | Delta | 95% CI | Direction W/T/L | Unit W/T/L |",
                     "|---|---|---:|---|---|---|"]
            for contrast in contrasts:
                for metric, item in value["contrasts"][contrast].items():
                    rows.append(f"| {contrast} | {metric} | {fixed(item['mean'])} | {interval(item)} | "
                                f"{wtl(item)} | {wtl(item['unit_counts'])} |")
        rows += ["", "### External benchmark ACC gaps (pp)", "",
                 "| Model | DisRFM-E | DisRFM-H | DisRFM-S |", "|---|---:|---:|---:|"]
        for model, item in value["DisRFM_ACC_distance_pp"].items():
            cols = [fixed(item[f"DisRFM-{method}"]["model_minus_published_pp"]) for method in ("E", "H", "S")]
            rows.append("| " + " | ".join([model, *cols]) + " |")
    return ("\n".join(rows) + "\n").encode()


def compute_score(root, plan, rosters, digest, units):
    from graphcpf_label_io import read_labels

    ledger = {}
    for name, row in units.items():
        target = row["target"]
        ids = rosters[target]
        excluded = np.concatenate([other for domain, other in rosters.items() if domain != target])
        y = read_labels(raw_asset(plan, "graph_labels"), ids, ids, excluded, plan["graph_count"])
        ledger[name] = {tag: evaluate_logits(np.asarray(values), y) for tag, values in row["logits"].items()}
    strata = summarize_units(plan, ledger)
    base = {"schema": 1, "blind_sha256": digest, "unit_count": len(units)}
    aggregate = {**base, "bootstrap_replicates": plan["settings"]["bootstrap_replicates"],
                 "bootstrap_seed": BOOTSTRAP_SEED, "units": ledger, "strata": strata,
                 "contrast_accounts": ACCOUNTS, "external_benchmark": plan["disrfm_table22"]["source"]}
    diagnostics = {**base, "units": {name: row["diagnostics"] for name, row in units.items()}}
    files = {"results_aggregate.json": json_bytes(aggregate), "diagnostic_summary.json": json_bytes(diagnostics),
             "REPORT.md": make_report(strata, digest)}
    files["diagnostic_manifest.json"] = json_bytes({**base, "outputs": {p: hash_bytes(data) for p, data in files.items()}})
    return files


def score_or_verify(root, plan, hashes, history, graphs, rosters, args):
    reports = root / "reports"
    outputs = ("results_aggregate.json", "diagnostic_summary.json", "REPORT.md", "diagnostic_manifest.json")
    units = validate_blind(root, plan, hashes, history, graphs, rosters, args.blind_sha256)
    if args.command == "score" and any((reports / name).exists() or (reports / name).is_symlink() for name in outputs):
        raise FileExistsError("scored outputs already exist")
    files = compute_score(root, plan, rosters, args.blind_sha256, units)
    if args.command == "verify":
        for name, data in files.items():
            if anchored(reports / name, hash_bytes(data)) != data:
                raise ValueError(f"rescored bytes differ for {name}")
        print(f"INDEPENDENT VERIFY {args.blind_sha256} units={len(units)} rescored=True", flush=True)
    else:
        for name, data in files.items():
            atomic_write(reports / name, data)
        print(f"SCORED {args.blind_sha256} units={len(units)}", flush=True)
