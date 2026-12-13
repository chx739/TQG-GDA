"""Validate one complete run of prerelease gates and its independent approval."""
import json
import math
import os
import re
import stat

from assets import PLAN, digest
from graphcpf_entry import anchored, regular_file
from transport import IPC_BATCH_PAIRS, IPC_RESPONSE_SECONDS, IPC_UNIT_SECONDS

GATE_FILES = {"gate_start.json", "preflight.json", "preflight.log", "pytest.json",
              "unit_gpu.log", "unit_tests.log", "benchmark.json", "benchmark.log"}
RUN_ID = re.compile(r"[0-9a-f]{32}")
RUNTIME_MARGIN = .25


def lp_projection(config, target, probe):
    """Charge the full candidate cap at the slower measured rate, with no reuse credit."""
    samples = probe["timings"].values()
    pairs = config["counts"][target] * 2 * (16 + 8)
    tail = max(row["p90"] for row in samples)
    rate = max(1 / probe["throughput"], tail / config["hardware"]["lp_workers_per_source"])
    shape = max(1., probe["full_target_max_edges"] / max(probe["probe_target_max_edges"], 1)) ** 2
    unit = pairs * rate * shape
    batch = IPC_BATCH_PAIRS * max(row["maximum"] for row in samples) * shape
    return {"candidate_cap": pairs, "target_edge_shape_multiplier": shape, "upper_seconds": unit,
            "upper_with_margin_seconds": unit + RUNTIME_MARGIN * unit,
            "batch_with_margin_seconds": batch + RUNTIME_MARGIN * batch}


def lp_deadline_evidence(config, blind):
    projections = {f"D{width}/M{source}->M{target}": lp_projection(
        config, target, blind[source]["lp"][f"D{width}/M{target}"])
        for source in config["domains"] for width in (64, 128)
        for target in config["domains"] if source != target}
    worst_unit = max(projections, key=lambda key: projections[key]["upper_with_margin_seconds"])
    worst_batch = max(projections, key=lambda key: projections[key]["batch_with_margin_seconds"])
    passed = all(
        math.isfinite(row["upper_with_margin_seconds"]) and 0 < row["upper_with_margin_seconds"] < IPC_UNIT_SECONDS
        and math.isfinite(row["batch_with_margin_seconds"]) and 0 < row["batch_with_margin_seconds"] < IPC_RESPONSE_SECONDS
        for row in projections.values())
    return {"unit_timeout_seconds": IPC_UNIT_SECONDS, "response_timeout_seconds": IPC_RESPONSE_SECONDS,
            "margin_fraction": RUNTIME_MARGIN, "worst_unit": worst_unit, "worst_batch": worst_batch,
            "projections": projections, "pass": passed}


def runtime_projection(config, source, blind, phase_wall, serial, lp_projections):
    details = []
    for domain in config["domains"]:
        lp_seconds = sum(3 * lp_projections[f"D{width}/M{domain}->M{target}"]["upper_seconds"]
                         for width in (64, 128) for target in config["domains"] if target != domain)
        details.append({"source": domain, "source_3_seeds": 3 * source[domain]["wall_seconds"],
                        "non_lp_blind_3_seeds": 3 * blind[domain]["complete_non_lp_seconds"],
                        "LP_3_seeds": lp_seconds})
    source_max = max(details, key=lambda row: row["source_3_seeds"])
    blind_max = max(details, key=lambda row: row["non_lp_blind_3_seeds"] + row["LP_3_seeds"])
    startup = max(0., phase_wall[0] - max(x["wall_seconds"] for x in source))
    startup += max(0., phase_wall[1] - max(x["wall_seconds"] for x in blind))
    phases = {"source_max_seconds": source_max["source_3_seeds"], "source_max_domain": source_max["source"],
              "blind_max_seconds": blind_max["non_lp_blind_3_seeds"] + blind_max["LP_3_seeds"],
              "blind_max_domain": blind_max["source"], "serial_seconds": sum(serial[key] for key in sorted(serial)),
              "coordination_and_io_reserve": max(120., startup)}
    subtotal = sum(v for k, v in phases.items() if not k.endswith("_domain"))
    phases["safety_margin"] = RUNTIME_MARGIN * subtotal
    phases["upper_seconds"] = subtotal + phases["safety_margin"]
    return details, phases


def positive_gates(config, logs, code, history):
    data = {name: regular_file(logs / name).read_bytes() for name in GATE_FILES}
    begin = json.loads(data["gate_start.json"])
    entry, tests, bench = (json.loads(data[name]) for name in ("preflight.json", "pytest.json", "benchmark.json"))
    nonce = begin["run_id"]
    if (not RUN_ID.fullmatch(nonce) or begin["code"] != code or begin["history"] != history
            or any(row["run_id"] != nonce or row["plan_sha256"] != digest(PLAN)
                   for row in (entry, tests, bench))):
        raise PermissionError("gate run identity differs across phases")
    expected_replays = {f"D{w}/{i}-M{s}-M{t}" for w in (64, 128) for i in range(3)
                        for s in range(4) for t in range(4) if s != t}
    if (entry["status"] != "passed" or entry["inventory"] != history or set(entry["replay"]) != expected_replays
            or entry["environment"]["landlock_abi"] < 3
            or entry["pci"] != [[str(i), pci] for i, pci in enumerate(config["hardware"]["gpu_pci"])]
            or any(not errors or any(not math.isfinite(v) or not 0 <= v < config["numerics"]["replay_error"]
                                     for v in errors.values()) for errors in entry["replay"].values())
            or b"PREFLIGHT PASS width_units=72 " not in data["preflight.log"]):
        raise PermissionError("invalid preflight evidence")
    log = data["unit_tests.log"].decode()
    collected = re.findall(r"^collect(?:ing \.\.\. )?ed?\s+(\d+) items?\s*$", log, re.MULTILINE)
    if not collected:
        collected = re.findall(r"collected (\d+) items?\s*$", log, re.MULTILINE)
    summary = re.findall(r"^=+ (\d+) passed in .*? =+\s*$", log, re.MULTILINE)
    if (tests["exit_code"] != 0 or len(collected) != 1 or collected != summary
            or tests["cases"] != int(collected[0]) or tests["cases"] < 15
            or log.count("rescored=True") != 4 or "deselected" in log or "skipped" in log
            or tests["log_sha256"] != digest(logs / "unit_tests.log")):
        raise PermissionError("invalid mandatory pytest evidence")
    warning = config["benchmark"]["runtime_planning_warning_seconds"]
    bound = bench["conservative_seconds"]
    deadlines = lp_deadline_evidence(config, bench["blind"])
    by_source, phases = runtime_projection(config, bench["source"], bench["blind"], bench["phase_wall_seconds"],
                                           bench["serial_seconds"], deadlines["projections"])
    if (bench["pass"] is not True or bench["runtime_planning_warning_seconds"] != warning
            or not math.isfinite(bound) or bound <= 0
            or bench["phase_projection"] != phases or phases["upper_seconds"] != bound
            or bench["upper_bound_by_source"] != by_source
            or bench["exceeds_runtime_planning_warning"] is not (bound > warning)
            or bench["lp_deadlines"] != deadlines or deadlines["pass"] is not True
            or bench["candidate_cap"] != config["benchmark"]["maximum_pairs"]
            or len(bench["serial_seconds"]) < 6 or b"BENCHMARK PASS " not in data["benchmark.log"]):
        raise PermissionError("invalid measured runtime evidence")
    return {name: digest(logs / name) for name in sorted(GATE_FILES)}


def admit_review(config, logs, receipts, approved_sha, code, history):
    candidate = receipts / "review.sha256"
    info = candidate.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600 or
            regular_file(candidate).read_text().strip() != approved_sha):
        raise PermissionError("independent reviewer must approve the exact gate receipt SHA")
    evidence = json.loads(anchored(logs / "pre_release.json", approved_sha))
    if (set(evidence) != {"result", "code", "history", "logs"} or evidence["result"] != "passed"
            or evidence["code"] != code or evidence["history"] != history
            or set(evidence["logs"]) != GATE_FILES):
        raise PermissionError("release evidence differs from the required gate inventory")
    for name, expected in evidence["logs"].items():
        anchored(logs / name, expected)
    if positive_gates(config, logs, code, history) != evidence["logs"]:
        raise PermissionError("release evidence changed")
