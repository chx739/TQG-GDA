"""Verify the registered v2 scored trigger outside the blind process."""
import json

from graphcpf_entry import hash_bytes, regular_file


SCORED_FILES = ("results_aggregate.json", "diagnostic_summary.json", "REPORT.md")
GATE_PATH = "strata.macro.delta.Delta_target.ACC"


def scored_paths(root):
    reports = root.parent / "GraphCPF-v2/reports"
    return [reports / name for name in ("diagnostic_manifest.json", *SCORED_FILES)]


def verify_scored_reference(root, plan, gate_bytes):
    gate = json.loads(gate_bytes)
    manifest_path, *files = scored_paths(root)
    raw = regular_file(manifest_path).read_bytes()
    digest = hash_bytes(raw)
    if digest != plan["v2_diagnostic_sha256"]:
        raise ValueError("v2 diagnostic manifest SHA-256 mismatch")
    seal = json.loads(raw)
    blind_digest = plan["v2_blind_sha256"]
    if (seal["schema"] != 2 or seal["blind_sha256"] != blind_digest
            or set(seal["outputs"]) != set(SCORED_FILES)):
        raise ValueError("v2 diagnostic manifest blind linkage or inventory mismatch")
    reports = {}
    for path in files:
        data = regular_file(path).read_bytes()
        if hash_bytes(data) != seal["outputs"][path.name]:
            raise ValueError(f"v2 scored artifact SHA-256 mismatch for {path.name}")
        if path.suffix == ".json":
            reports[path.name] = json.loads(data)
    aggregate = reports["results_aggregate.json"]
    if any(row["schema"] != 2 or row["blind_sha256"] != blind_digest for row in reports.values()):
        raise ValueError("v2 scored report blind linkage mismatch")

    effect = aggregate
    for field in GATE_PATH.split("."):
        effect = effect[field]
    low, high = effect["ci95"]
    mean = effect["mean"]
    wtl = [effect[key] for key in ("wins", "ties", "losses")]
    scope = gate["scope"]
    directions = len(plan["domains"]) * (len(plan["domains"]) - 1)
    units = directions * len(plan["seeds"])
    if (gate["schema"] != 1 or gate["decision"] != "trigger"
            or gate["source"] != "GraphCPF-v2/reports/results_aggregate.json"
            or gate["source_sha256"] != seal["outputs"]["results_aggregate.json"]
            or gate["source_json_path"] != GATE_PATH or gate["blind_sha256"] != blind_digest
            or gate["contrast"] != "C_2 - B_2" or gate["metric"] != "macro_ACC_pp"
            or gate["threshold_pp"] != 0 or not 0 < low <= high
            or gate["ci95_pp_exact"] != [low, high] or gate["mean_pp"] != mean
            or gate["ci95_lower_pp"] != round(low, 4) or gate["direction_wins_ties_losses"] != wtl
            or sum(wtl) != directions or len(aggregate["directions"]) != directions
            or len(aggregate["units"]) != units
            or (scope["directions"], scope["seeds"], scope["units"]) != (directions, plan["seeds"], units)):
        raise ValueError("v2 scored gate differs from the registered positive ACC trigger")
    return digest, low

