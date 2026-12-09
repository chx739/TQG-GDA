"""Verify the Phase 1 seal, then independently score D3b and D3c."""
import argparse

from diag_verify_seal import load_plan, verify_v1

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from diag_common import describe, finite_mean, group_units, stratify, v1_logits
from diag_d3c import POOLS, validate_probe_rows
from diag_replay import (E3_THRESHOLD, check_mode, phase1_receipt, publish_or_verify, read_phase1_seal,
                         require_directory, score_outputs)
from graphcpf_data import load_rosters
from graphcpf_entry import json_bytes
from graphcpf_label_io import read_labels
from graphcpf_score import METRICS, direction_name, evaluate_logits, means
from graphcpf_storage import directions, experiment_lock


def load_scoring_labels(context, rosters, targets):
    return {target: read_labels(context.target_labels, rosters[target], rosters[target],
                                np.concatenate([ids for domain, ids in rosters.items() if domain != target]),
                                context.plan["graph_count"])
            for target in targets}


def temperature_fit(margin, y):
    """Optimize inverse temperature with its two limiting cases included."""
    signed = margin * (2 * y - 1)
    scale = np.max(np.abs(signed))
    if not scale or signed.mean() <= 0:
        return {"temperature": None, "limit": "infinite_temperature", "optimal_NLL": float(np.log(2))}
    if np.all(signed >= 0):
        return {"temperature": 0.0, "limit": "zero_temperature",
                "optimal_NLL": float((signed == 0).mean() * np.log(2))}
    normalized = signed / scale

    def derivative(beta):
        return float(np.mean(-normalized * expit(-beta * normalized)))

    upper = 1.
    while derivative(upper) < 0.:
        upper *= 2.
    beta = brentq(derivative, 0., upper)
    return {"temperature": float(scale / beta), "limit": None,
            "optimal_NLL": float(np.logaddexp(0, -beta * normalized).mean())}


def bucket_split(sizes, ids):
    """Stable equal-frequency buckets, breaking equal-node-count ties by graph id."""
    return np.array_split(np.lexsort((ids, sizes)), 4)


def rates(pred, y):
    def proportion(values):
        return float(np.mean(values)) if len(values) else None

    return {"predicted_positive_rate": proportion(pred == 1), "true_positive_rate": proportion(y == 1),
            "TPR": proportion(pred[y == 1] == 1), "FPR": proportion(pred[y == 0] == 1)}


def bucket_metrics(logits, y, sizes):
    return {"graphs": len(y), "nodes": describe(sizes),
            **(evaluate_logits(logits, y) if len(y) else dict.fromkeys(METRICS)),
            **rates(logits.argmax(axis=1), y)}


def flip_audit(pred, baseline, y, sizes, ids):
    flip = pred != baseline
    wins = flip & (pred == y)
    losses = flip & (baseline == y)
    return {"flipped": int(flip.sum()), "wins": int(wins.sum()), "losses": int(losses.sum()),
            "net_wins": int(wins.sum() - losses.sum()), "nodes": describe(sizes[flip]),
            "win_nodes": describe(sizes[wins]), "loss_nodes": describe(sizes[losses]),
            "graphs": [{"id": int(ids[i]), "nodes": int(sizes[i]), "win": bool(wins[i])}
                       for i in np.flatnonzero(flip)]}


def calibration(logits, y):
    margin = logits[:, 1] - logits[:, 0]
    correct = logits.argmax(axis=1) == y
    losses = np.logaddexp(0, np.where(y == 1, -margin, margin))
    return {**{key: {"graphs": int(mask.sum()), "mean_abs_margin": describe(abs(margin[mask]))["mean"],
                     "NLL": describe(losses[mask])["mean"]}
               for key, mask in (("correct", correct), ("incorrect", ~correct))},
            "temperature_scaled": temperature_fit(margin, y)}


def audit(logits, y, sizes, ids):
    baseline = logits["A"].argmax(axis=1)
    return {name: {
        "overall": bucket_metrics(array, y, sizes),
        "buckets": {f"Q{idx}": bucket_metrics(array[part], y[part], sizes[part])
                    for idx, part in enumerate(bucket_split(sizes, ids), 1)},
        "calibration": calibration(array, y),
        **({"flips": flip_audit(array.argmax(axis=1), baseline, y, sizes, ids)} if name != "A" else {}),
    } for name, array in logits.items()}


def summarize_audits(units):
    def average(rows):
        fields = (*METRICS, "predicted_positive_rate", "true_positive_rate", "TPR", "FPR")
        return {"graph_predictions": sum(row["graphs"] for row in rows),
                **{field: finite_mean(row[field] for row in rows) for field in fields}}

    results = {}
    for name in ("A", "B", "C"):
        rows = [unit["D3b"][name] for unit in units]
        data = {"overall": average([row["overall"] for row in rows]),
                "buckets": {f"Q{i}": average([row["buckets"][f"Q{i}"] for row in rows]) for i in range(1, 5)},
                "calibration": {
                    key: {"graph_predictions": sum(row["calibration"][key]["graphs"] for row in rows),
                          **{field: finite_mean(row["calibration"][key][field] for row in rows)
                             for field in ("mean_abs_margin", "NLL")}}
                    for key in ("correct", "incorrect")}}
        data["calibration"]["temperature_scaled"] = {
            "optimal_NLL": finite_mean(row["calibration"]["temperature_scaled"]["optimal_NLL"] for row in rows)}
        if name != "A":
            data["flips"] = {field: sum(row["flips"][field] for row in rows)
                             for field in ("flipped", "wins", "losses", "net_wins")}
            for field, mode in (("nodes", None), ("win_nodes", True), ("loss_nodes", False)):
                data["flips"][field] = describe([graph["nodes"] for row in rows for graph in row["flips"]["graphs"]
                                                  if mode is None or graph["win"] == mode])
        results[name] = data
    return results


def score(context, digest):
    plan = context.plan
    sealed = read_phase1_seal(context, digest)
    _, sealed_units = verify_v1(context)
    rosters = load_rosters(context.v1.parents[1], plan)
    for domain, ids in rosters.items():
        record = sealed["domains"][f"M{domain}"]
        if (record["ids"] != ids.tolist() or len(record["nodes"]) != len(ids) or min(record["nodes"]) <= 0
                or len(record["edges"]) != len(ids) or min(record["edges"]) < 0):
            raise ValueError(f"invalid Phase 1 roster for M{domain}")
    grid = [(seed, source, target) for source, target in directions(plan) for seed in plan["seeds"]]
    units = {(row["seed"], row["source"], row["target"]): row for row in sealed["units"]}
    if len(units) != len(sealed["units"]) or set(units) != set(grid):
        raise ValueError("incomplete or duplicate Phase 1 grid")
    probes = validate_probe_rows(context, sealed["pooled"], sealed["D3c"], rosters)
    predictions = {key: v1_logits(context, sealed_units, *key, rosters[key[2]]) for key in grid}

    # The first authorized label read occurs after validating both sealed inputs.
    labels = load_scoring_labels(context, rosters, rosters)
    for key, values in units.items():
        seed, source, target = key
        sizes = np.asarray(sealed["domains"][f"M{target}"]["nodes"])
        values["D3b"] = audit(predictions[key], labels[target], sizes, rosters[target])
        values["D3c"] = {pool: evaluate_logits(logits, labels[target]) for pool, logits in probes[key].items()}
        del values["D3a"]["target_graph_values"]

    grouped = group_units(units.values())
    strata = stratify(grouped)
    return {"schema": 1, "phase1_sha256": digest, "blind_sha256": context.digest,
            "config_sha256": context.config_sha256, "D1": sealed["D1"], "D2": sealed["D2"],
            "units": list(units.values()), "pooled_artifacts": sealed["pooled"],
            "D3a": {direction_name(*direction): [{"seed": row["seed"], **row["D3a"]}
                                                 for row in rows] for direction, rows in grouped.items()},
            "D3b": {"directions": {direction_name(*direction): summarize_audits(rows)
                                    for direction, rows in grouped.items()},
                    "strata": {name: summarize_audits([row for key in keys for row in grouped[key]])
                               for name, keys in strata.items() if keys}},
            "D3c": {"directions": {direction_name(*direction): {pool: means([row["D3c"][pool] for row in rows])
                                                               for pool in POOLS}
                                   for direction, rows in grouped.items()},
                    "strata": {name: {pool: means([row["D3c"][pool] for key in keys for row in grouped[key]])
                                      for pool in POOLS} for name, keys in strata.items() if keys}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-sha256", required=True, help="Digest printed by the read-only process")
    parser.add_argument("--verify", action="store_true", help="Independently replay the published score")
    args = parser.parse_args()
    context = load_plan()
    with experiment_lock(context.root):
        reports = require_directory(context.root / "reports")
        summary = reports / "phase1_summary.json"
        check_mode(context, summary, args.phase1_sha256, args.verify)
        scores = score(context, args.phase1_sha256)
        contents = json_bytes(scores)
        outputs = score_outputs(context, summary, args.phase1_sha256, contents)
        publish_or_verify(reports, outputs, args.verify)
        eta = scores["D1"]["eta_dec"]
        if args.verify:
            receipt_name = "phase1_d1_gate.json"
            receipt = phase1_receipt(context, args.phase1_sha256, contents, eta)
            publish_or_verify(reports, {receipt_name: receipt}, (reports / receipt_name).exists())
    if args.verify:
        print(f"PHASE1 INDEPENDENT VERIFY {args.phase1_sha256} rescored=True", flush=True)
    elif eta is None:
        print("D1 target B/C eta_dec unavailable", flush=True)
    else:
        print(f"D1 target B/C eta_dec={eta:.6%}, E3 threshold={E3_THRESHOLD:.1%}, trigger={eta < E3_THRESHOLD}",
              flush=True)


if __name__ == "__main__":
    main()
