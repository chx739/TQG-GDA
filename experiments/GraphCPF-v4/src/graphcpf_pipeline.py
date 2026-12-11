"""Landlock preflight, four source processes, and digest-only coordination."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np
import scipy
import torch

from graphcpf_assets import (graph_path, graph_seal, load_graph_shard, prepare_graphs, prepare_labels,
                             read_graph_seal, read_labels_shard)
from graphcpf_blind import execute
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_entry import anchored, data_assets, hash_bytes, json_bytes, regular_file
from graphcpf_history import REPORTS, V1, V2, V3, REG, archive_path, check_history
from graphcpf_moments import TAUS, finite_gate
from graphcpf_protection import (allow_reads, check_denied, configure_runtime, isolate_coordinator,
                                 isolate_worker, label_denials, runtime_paths, verify_shards)
from graphcpf_replay import configure_torch
from graphcpf_storage import (adapter_name, atomic_write, checkpoint_name, directions, experiment_lock,
                              sha256_file, unit_name, verify_pins)


EVIDENCE = "reports/moment_calibration.json"
MEASUREMENT_MODULES = ("graphcpf_assets", "graphcpf_blind", "graphcpf_context", "graphcpf_data",
                       "graphcpf_history", "graphcpf_model", "graphcpf_moments", "graphcpf_replay")


def ensure_directory(path, mode=0o755):
    path.mkdir(mode=mode, parents=True, exist_ok=True)
    if path.resolve() != path or not path.is_dir():
        raise ValueError(f"invalid experiment directory {path}")


def require_inventory(path, names):
    if not path.is_dir() or path.resolve() != path or {p.name for p in path.iterdir()} != set(names):
        raise ValueError(f"incorrect sealed inventory at {path}")


def inventory(plan, calibration):
    files = {}
    for seed in plan["seeds"]:
        for s, t in directions(plan):
            files[unit_name(seed, s, t)] = s
            if not calibration:
                files[adapter_name(seed, s, t)] = s
    return files


def cuda_preflight(plan):
    cards = ",".join(map(str, plan["gpu_by_source"].values()))
    prefix = ["nvidia-smi", "-i", cards]
    csv = "--format=csv,noheader,nounits"
    usage = subprocess.check_output([*prefix, "--query-gpu=index,name,utilization.gpu,memory.used", csv], text=True)
    processes = subprocess.check_output([*prefix, "--query-compute-apps=pid", csv], text=True)
    print(f"GPU PREFLIGHT\n{usage.rstrip()}", flush=True)
    if (processes.strip() or len(usage.splitlines()) != 4
            or any("RTX 3090" not in row for row in usage.splitlines())
            or sorted(int(row.split(",")[0]) for row in usage.splitlines()) != list(range(4))):
        raise RuntimeError("all four registered RTX 3090 GPUs must be present and idle")


def validate_inputs(root, plan, verify_graphs):
    # Even archive validation takes place in a fresh label-denied process. The
    # coordinator receives only hashes and can neither read nor reopen archives.
    archives = [regular_file(root.parent / path) for path in plan["historical_pins"]]
    for archive in REPORTS:
        folder = (root.parent / archive_path(archive, "placeholder")).parent
        archives += [regular_file(p) for p in folder.iterdir()
                     if p.name.startswith(("adapter-", "checkpoint-", "unit-")) and p.suffix in (".json", ".pt")]
    shards = [regular_file(p) for source in plan["domains"]
              for p in (graph_path(root, source), graph_seal(root, source))] if verify_graphs else []
    allow_reads([*runtime_paths(), *data_assets(root.parents[1], plan).values(), *archives, *shards],
                [], [Path("/dev/null")])
    check_denied([p for p in label_denials(root, plan) if p.exists()])
    verify_pins(root, plan)
    rosters = load_rosters(root.parents[1], plan)
    history = check_history(root, plan, rosters)
    graphs = {}
    if verify_graphs:
        for source in plan["domains"]:
            seal, digest = read_graph_seal(root, plan, source)
            load_graph_shard(root, source, rosters[source], digest)
            graphs[str(source)] = [seal, digest]
    return {"history": history, "graphs": graphs, "counts": {str(s): len(ids) for s, ids in rosters.items()}}


def command(root, *args):
    return [sys.executable, "-IB", str(root / "src/graphcpf_entry.py"), *args]


def spawn_worker(stack, root, workspace, plan, source, hashes, device, serial):
    ordinal = 0 if serial else plan["gpu_by_source"][str(source)]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": str(ordinal) if device == "cuda" else "",
           "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           **{k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    proc = stack.enter_context(subprocess.Popen(command(
        root, "_worker", "--source", str(source), "--workspace", str(workspace), "--device", device,
        "--code-sha256", hash_bytes(json_bytes(hashes))), stdin=subprocess.PIPE, env=env))

    def terminate():
        if proc.poll() is None:
            proc.terminate()

    stack.callback(terminate)
    return proc


def run_group(group, job):
    start = monotonic()
    batches = [{source: process} for source, process in group.items()] if job["serial"] else [group]
    for batch in batches:
        for source, process in batch.items():
            spec = {**job, "source": source, "history_allow": {str(source): job["history_allow"][str(source)]}}
            process.stdin.write(json_bytes(spec))
            process.stdin.close()
        for source, process in batch.items():
            if status := process.wait():
                raise RuntimeError(f"{job['stage']} M{source} worker exited {status}")
    print(f"STAGE {job['stage']} COMPLETE workers={len(group)} wall_seconds={monotonic() - start:.3f}", flush=True)


def run_worker(root, plan, job, args):
    source, stage, workspace = args.source, job["stage"], args.workspace
    if (source not in plan["domains"] or source != job["source"] or stage not in ("blind", "calibrate")
            or workspace.resolve() != workspace or workspace.parent != root / "results/work"
            or not workspace.name.startswith("run-") or (job["serial"] and not plan.get("synthetic"))):
        raise ValueError("invalid worker staging directory or job")
    output = workspace / f"M{source}"
    isolate_worker(root, plan, job, source, output, args.device)
    ordinal = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected = str(0 if job["serial"] else plan["gpu_by_source"][str(source)]) if args.device == "cuda" else ""
    if ordinal != expected:
        raise ValueError("CUDA visibility does not match source mapping")
    with tempfile.TemporaryDirectory(prefix="runtime-", dir=output) as temp:
        configure_runtime(temp)
        configure_torch(args.device)
        print(f"SOURCE DEVICE {stage} M{source} pid={os.getpid()} visible={ordinal or 'cpu'}", flush=True)
        rosters = load_rosters(root.parents[1], plan)
        if stage == "calibrate":
            inputs = GraphInputs(plan)
            graphs = {d: inputs.graphs(ids) for d, ids in rosters.items()}
            labels = None
        else:
            graphs = {d: load_graph_shard(root, d, ids, job["graphs"][str(d)][1]) for d, ids in rosters.items()}
            labels = read_labels_shard(root, plan, source, rosters[source])
        execute(root, plan, job, source, rosters, graphs, labels, args.device, output)


def worker_archives(plan, source, calibration):
    files = []
    for seed in plan["seeds"]:
        name = checkpoint_name(seed, source)
        files += [archive_path(archive, name) for archive in (V1, V3)]
        for s, t in directions(plan):
            if s == source:
                files += [archive_path(V2, adapter_name(seed, s, t)), archive_path(V3, unit_name(seed, s, t))]
                if not calibration:
                    files.append(archive_path(REG, unit_name(seed, s, t)))
    return files


def calibration_binding(plan, hashes, history):
    return {
        "implementation": {name: hashes[f"src/{name}.py"] for name in MEASUREMENT_MODULES},
        "plan_without_numerics_sha256": hash_bytes(json_bytes({k: v for k, v in plan.items() if k != "numerics"})),
        "historical_inventory_sha256": hash_bytes(json_bytes(history)),
    }


def validate_measurements(plan, rows, limits):
    expected = inventory(plan, True)
    if set(rows) != set(expected):
        raise ValueError("calibration unit inventory mismatch")
    for name, row in rows.items():
        if (name != unit_name(row["seed"], row["source"], row["target"]) or row["schema"] != 1
                or set(row["replay"]) != {"A_mu", "M_ref"} or set(row["moments"]) != set(TAUS)
                or not all(0 <= value < 1e-6 for value in row["replay"].values())):
            raise ValueError(f"invalid calibration record {name}")
        for values in row["moments"].values():
            if values is None:
                if not plan.get("synthetic"):
                    raise ValueError(f"real calibration requires three nonempty moments for {name}")
            else:
                finite_gate(values, limits)


def evidence_extrema(rows):
    values = [(name, tau, row) for name, unit in rows.items() for tau, row in unit["moments"].items()
              if row is not None]
    metrics = {
        "e_id": lambda row: row["e_id"],
        "e_res": lambda row: max(row[key] for key in ("e_res_S", "e_res_ST", "e_res_id")),
        **{f"cond_{name}": lambda row, key=name: row[key]["cond"]
           for name in ("A_S", "A_S_ridge", "A_ST", "A_ST_ridge")},
    }
    out = {}
    for metric, func in metrics.items():
        candidates = [(func(row), unit, tau) for unit, tau, row in values if func(row) is not None]
        if candidates:
            out[metric] = {bound: dict(zip(("value", "unit", "tau"), reduce(candidates), strict=True))
                           for bound, reduce in (("min", min), ("max", max))}
    return out


def check_evidence(root, plan, hashes, history):
    limits = plan["numerics"]
    if not isinstance(limits, dict) or any(not 0 < limits[key] < 1e-6 for key in ("e_id_max", "e_res_max")):
        raise ValueError("numerical acceptance gates are not frozen")
    body = json.loads(anchored(root / EVIDENCE, limits["calibration_sha256"]))
    if (body["schema"] != 1 or body["binding"] != calibration_binding(plan, hashes, history)
            or (body["device"] != "cuda" and not plan.get("synthetic"))
            or body["extrema"] != evidence_extrema(body["units"])):
        raise ValueError("calibration binding or extrema mismatch")
    validate_measurements(plan, body["units"], limits)
    return limits["calibration_sha256"]


def run_flow(root, plan, hashes, inputs, args):
    calibration = args.command == "calibrate"
    if args.device == "cuda":
        cuda_preflight(plan)
    history, graphs = inputs["history"], inputs["graphs"]
    if calibration:
        published = root / EVIDENCE
        expected_bytes = regular_file(published).read_bytes() if args.check else None
        if not args.check and (published.exists() or published.is_symlink()):
            raise FileExistsError(published)
        evidence = None
    else:
        evidence = check_evidence(root, plan, hashes, history)
        verify_shards(root, plan)
        published = root / "reports/blind_manifest.json"
    reports, output, work = root / "reports", root / "results/blind", root / "results/work"
    ensure_directory(reports)
    ensure_directory(work, 0o700)
    if not calibration:
        ensure_directory(output)
        if any(output.iterdir()) or published.exists() or published.is_symlink():
            raise FileExistsError("blind publication already exists")
    with ExitStack() as stack:
        workspace = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="run-", dir=work)))
        serial = not calibration and args.serial
        job = {"stage": args.command, "history": history, "graphs": graphs, "serial": serial,
               "history_allow": {str(s): worker_archives(plan, s, calibration) for s in plan["domains"]}}
        group = {}
        for source in plan["domains"]:
            ensure_directory(workspace / f"M{source}", 0o700)
            group[source] = spawn_worker(stack, root, workspace, plan, source, hashes, args.device, serial)
        isolate_coordinator(root, plan, workspace, [reports] if calibration else [reports, output],
                            [root.parent / path for path in history["files"]], work)
        run_group(group, job)
        artifacts, measurements = {}, {}
        for source in plan["domains"]:
            folder = workspace / f"M{source}"
            names = [name for name, owner in inventory(plan, calibration).items() if owner == source]
            require_inventory(folder, names)
            for name in names:
                data = regular_file(folder / name).read_bytes()
                if calibration:
                    measurements[name] = json.loads(data)
                else:
                    atomic_write(output / name, data)
                    artifacts[name] = hash_bytes(data)
        if calibration:
            validate_measurements(plan, measurements, plan["numerics"])
            extrema = evidence_extrema(measurements)
            body = {"schema": 1, "device": args.device, "binding": calibration_binding(plan, hashes, history),
                    "runtime": {"numpy": np.__version__, "torch": str(torch.__version__),
                                "scipy": scipy.__version__, "cuda": torch.version.cuda},
                    "units": measurements, "extrema": extrema}
            data = json_bytes(body)
            if args.check:
                if data != expected_bytes:
                    raise ValueError("label-free calibration replay differs from archived bytes")
            else:
                atomic_write(published, data)
            print(f"MOMENT CALIBRATION {hash_bytes(data)} units={len(measurements)} "
                  f"cases={sum(v is not None for row in measurements.values() for v in row['moments'].values())} "
                  f"extrema={json.dumps(extrema, sort_keys=True)}", flush=True)
        else:
            data = json_bytes({"schema": 1, "code": hashes, "pins": plan["pins"], "history": history,
                               "graphs": graphs, "calibration_sha256": evidence, "artifacts": artifacts})
            atomic_write(output / "manifest.json", data)
            atomic_write(published, data)
            print(f"BLIND FREEZE {hash_bytes(data)}", flush=True)


def dispatch(root, plan, hashes, args, job):
    action = args.command
    if action == "_worker":
        run_worker(root, plan, job, args)
        return
    if action == "_validate":
        sys.stdout.buffer.write(json_bytes(validate_inputs(root, plan, args.graphs)))
        return
    if action in ("prepare-source", "blind", "score", "verify") and not args.approved:
        raise PermissionError("formal label access requires --approved after explicit user approval")
    if action in ("prepare-source", "prepare-graphs"):
        if args.source not in plan["domains"]:
            raise ValueError("unknown source")
        with experiment_lock(root):
            (prepare_labels if action == "prepare-source" else prepare_graphs)(root, plan, args.source)
        return
    if action == "blind" and not plan.get("synthetic") and (args.serial or args.device != "cuda"):
        raise ValueError("real blind execution requires the four registered GPUs")
    with_graphs = action in ("blind", "score", "verify")
    inputs = json.loads(subprocess.check_output(command(root, "_validate", *(["--graphs"] if with_graphs else []))))
    if action == "preflight":
        history = inputs["history"]
        if plan["numerics"] is not None:
            check_evidence(root, plan, hashes, history)
        print(f"HISTORICAL PREFLIGHT data={len(plan['pins'])} reports={len(plan['historical_pins'])} "
              f"archive_objects={len(history['files'])} source_sets={len(history['coordinates'])} "
              f"rosters={list(inputs['counts'].values())}", flush=True)
        return
    with experiment_lock(root):
        if action in ("score", "verify"):
            from graphcpf_score import score_or_verify

            score_or_verify(root, plan, hashes, inputs, args)
        else:
            run_flow(root, plan, hashes, inputs, args)
