"""Verify the Phase 2 blind freeze and independently score paired pilot contrasts."""
import argparse
import json

from diag_verify_seal import checked_bytes, load_plan, verify_v1

from diag_common import finite_mean, group_units, paired_summary, stratify, v1_logits
from diag_phase1_score import load_scoring_labels
from diag_phase2_train import expected_runs, phase2_directory, run_grid, validate_record, variant_registry
from diag_report import format_report
from diag_replay import (E3_THRESHOLD, check_mode, publish_or_verify, read_verified_phase1, require_directory,
                         score_outputs)
from graphcpf_data import load_rosters
from graphcpf_entry import json_bytes
from graphcpf_score import METRICS, contrast, direction_name, evaluate_logits, means
from graphcpf_storage import experiment_lock


def comparisons(arms):
    return {**{f"{arm}_minus_A": (arm, "A") for arm in arms},
            **{f"{arm}_minus_B_v1": (arm, "B_v1") for arm in arms},
            **({"C_minus_B": ("C", "B")} if "C" in arms else {})}


def summarize_probes(units):
    by_arm = {}
    for row in units:
        for probe in row["probes"]:
            for arm, values in probe["arms"].items():
                by_arm.setdefault(arm, {}).setdefault(probe["epoch"], []).append(values)
    return {arm: {epoch: {key: finite_mean(row["overall"]["cosine"][key] for row in rows)
                          for key in ("cls_rec1", "cls_rec2", "rec1_rec2")}
                  for epoch, rows in epochs.items()} for arm, epochs in by_arm.items()}


def aggregate_variant(units, arms, seeds, replicates):
    grouped = group_units(units)

    def averages(rows):
        return {name: means([row["metrics"][name] for row in rows]) for name in ("A", "B_v1", *arms)}

    paired = {
        name: {metric: paired_summary(grouped, seeds, replicates, lambda row: row["delta"][name][metric],
                                      lower_is_better=metric == "NLL")
               for metric in METRICS}
        for name in comparisons(arms)}
    return {
        "directions": {direction_name(*key): averages(rows) for key, rows in grouped.items()},
        "strata": {name: averages([row for key in keys for row in grouped[key]])
                   for name, keys in stratify(grouped).items() if keys},
        "paired": paired, "probe_cosines_by_arm_and_epoch": summarize_probes(units),
    }


def full_candidates(variants):
    candidates = []
    for name, result in variants.items():
        paired = result["paired"].get("C_minus_B")
        if paired:
            acc = paired["ACC"]["strata"]["macro"]
            if acc["mean"] is not None and abs(acc["mean"]) >= 0.40 and not acc["ties"] and (
                not acc["losses"] or not acc["wins"]
            ):
                candidates.append(name)
    return candidates


def score(context, digest, full=False):
    plan = context.plan
    path = context.root / "results" / phase2_directory(full)
    manifest = json.loads(checked_bytes(path / "manifest.json", digest))
    _, sealed_units = verify_v1(context)
    variants = manifest["variants"]
    registry = variant_registry(context)
    if ((manifest["schema"], manifest["blind_sha256"], manifest["config_sha256"])
            != (1, context.digest, context.config_sha256)
            or manifest["scope"] != phase2_directory(full)
            or manifest["directions"] != [list(pair) for pair in run_grid(context, full)]
            or manifest["seeds"] != plan["seeds"]
            or not variants or len(set(variants)) != len(variants) or set(variants) - set(registry)):
        raise ValueError("pilot manifest context or grid mismatch")
    inventory = expected_runs(context, variants, full)
    if set(manifest["artifacts"]) != set(inventory) or {p.name for p in path.iterdir()} != {*inventory, "manifest.json"}:
        raise ValueError("pilot artifact inventory mismatch")
    rosters = load_rosters(context.v1.parents[1], plan)
    records, baseline = [], {}
    for filename, identity in inventory.items():
        seed, source, target, variant = identity
        ids = rosters[target]
        artifact = json.loads(checked_bytes(path / filename, manifest["artifacts"][filename]))
        logits = validate_record(context, artifact, identity, len(ids), ids)
        key = seed, source, target
        if key not in baseline:
            base = v1_logits(context, sealed_units, *key, ids)
            baseline[key] = {"A": base["A"], "B_v1": base["B"]}
        records.append((identity, logits, artifact))

    eta, receipt = read_verified_phase1(context, manifest["phase1_sha256"])
    if eta >= E3_THRESHOLD and any(registry[variant][0] == "e3" for variant in variants):
        raise ValueError("pilot E3 variants disagree with the verified Phase 1 gate")

    # Target labels are accessed only after every pilot artifact and baseline has passed verification.
    labels = load_scoring_labels(context, rosters, sorted({target for _, target in run_grid(context, full)}))
    per_variant = {name: [] for name in variants}
    for (seed, source, target, name), logits, artifact in records:
        predictions = {**baseline[seed, source, target], **logits}
        metrics = {arm: evaluate_logits(value, labels[target]) for arm, value in predictions.items()}
        deltas = {key: contrast(metrics[left], metrics[right]) for key, (left, right) in comparisons(logits).items()}
        per_variant[name].append({"seed": seed, "source": source, "target": target, "n_target": len(labels[target]),
                                  "metrics": metrics, "delta": deltas, "probes": artifact["probes"],
                                  "zero_init_max_abs_error": artifact["zero_init_max_abs_error"]})

    replicates = context.config["phase1"]["bootstrap_replicates"]
    results = {name: aggregate_variant(rows, ("B",) if registry[name][0] == "e1" else ("B", "C"),
                                       plan["seeds"], replicates)
               for name, rows in per_variant.items()}
    return {"schema": 1, "phase2_sha256": digest, "blind_sha256": context.digest,
            "config_sha256": context.config_sha256, "bootstrap_replicates": replicates,
            "bootstrap_sampling": "source-checkpoint seeds resampled jointly across targets within source",
            "directions": manifest["directions"], "seeds": manifest["seeds"],
            "phase1_sha256": manifest["phase1_sha256"], "phase1_summary_sha256": receipt["summary_sha256"],
            "artifacts": manifest["artifacts"], "variants": results, "units": per_variant,
            "full_confirmation_candidates": full_candidates(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-sha256", required=True, help="Digest printed by the blind training process")
    parser.add_argument("--full", action="store_true", help="Score a full confirmation seal")
    parser.add_argument("--verify", action="store_true", help="Independently replay the published score")
    args = parser.parse_args()
    context = load_plan()
    with experiment_lock(context.root):
        reports = require_directory(context.root / "reports")
        summary = reports / f"{phase2_directory(args.full)}_summary.json"
        check_mode(context, summary, args.phase2_sha256, args.verify)
        report = score(context, args.phase2_sha256, args.full)
        outputs = {}
        if not args.full:
            outputs["phase2_full_gate.json"] = json_bytes(
                {"pilot_sha256": args.phase2_sha256, "blind_sha256": context.digest,
                 "config_sha256": context.config_sha256, "candidates": report["full_confirmation_candidates"]})
            phase1 = json.loads(checked_bytes(reports / "phase1_summary.json", report["phase1_summary_sha256"]))
            outputs["DIAGNOSTIC_REPORT.md"] = format_report(phase1, report).encode()
        outputs.update(score_outputs(context, summary, args.phase2_sha256, json_bytes(report)))
        publish_or_verify(reports, outputs, args.verify)
    if args.verify:
        print(f"PHASE2 INDEPENDENT VERIFY {args.phase2_sha256} rescored=True", flush=True)
    else:
        print(f"PHASE2 SCORED {args.phase2_sha256}", flush=True)


if __name__ == "__main__":
    main()
