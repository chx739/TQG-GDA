"""Isolated stage coordination and phase-specific publication."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from graphcpf_adapt import configure_torch
from graphcpf_assets import (graph_path, load_graph_shard, prepare_graphs, prepare_labels, read_labels_shard)
from graphcpf_blind import historical_backbone, pair_recipes, run_stage
from graphcpf_cv import collect, load_cv, recipes, select, worker_cv
from graphcpf_data import load_rosters
from graphcpf_entry import hash_bytes, json_bytes, regular_file
from graphcpf_history import NOEDGE, V1, V2, archive_inventory
from graphcpf_protection import configure_runtime, isolate_coordinator, isolate_worker, verify_shards
from graphcpf_seal import check_blind, expected_graphs, inventory, require_inventory
from graphcpf_storage import (adapter_name, atomic_write, checkpoint_name, experiment_lock, sha256_file,
                              unit_name, verify_pins)


def ensure_directory(path, mode=0o755):
    path.mkdir(mode=mode, parents=True, exist_ok=True)
    if path.resolve() != path or not path.is_dir():
        raise ValueError(f"invalid experiment directory {path}")


def cuda_preflight(plan):
    cards = ",".join(str(plan["scale_tune"]["gpu_by_source"][str(source)]) for source in plan["domains"])
    usage = subprocess.run(["nvidia-smi", "-i", cards, "--query-gpu=index,name,utilization.gpu,memory.used,driver_version",
                            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True).stdout
    processes = subprocess.run(["nvidia-smi", "-i", cards, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                               check=True, capture_output=True, text=True).stdout
    print(f"GPU PREFLIGHT\n{usage.rstrip()}", flush=True)
    if processes.strip() or len(usage.splitlines()) != len(plan["domains"]):
        raise RuntimeError("all four registered GPUs must be present and idle")


def historical_worker_inputs(plan, stage, source):
    names = []
    if stage not in ("A1", "A2", "stage1b"):
        return names
    for seed in plan["seeds"]:
        names.append(f"{V1}/results/blind/{checkpoint_name(seed, source)}")
        if stage == "stage1b":
            for t in plan["domains"]:
                if t != source:
                    names.append(f"{V2}/results/blind/{adapter_name(seed, source, t)}")
                    names.append(f"{NOEDGE}/results/blind/{unit_name(seed, source, t)}")
    return names


def job_for(plan, stage, history, graphs, **options):
    return {"stage": stage, "history": history, "graphs": graphs, "prior_allow": {},
            "history_allow": {str(s): historical_worker_inputs(plan, stage, s) for s in plan["domains"]},
            **options}


def spawn_worker(stack, root, workspace, plan, source, hashes, device):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": str(plan["scale_tune"]["gpu_by_source"][str(source)]) if device == "cuda" else "",
           "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           **{name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    command = [sys.executable, "-IB", str(root / "src/graphcpf_entry.py"), "_worker", "--source", str(source),
               "--workspace", str(workspace), "--device", device, "--code-sha256", hash_bytes(json_bytes(hashes))]
    process = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE, env=env))

    def stop():
        if process.poll() is None:
            process.terminate()

    stack.callback(stop)
    return process


def run_group(group, job):
    message = json_bytes(job)
    for process in group.values():
        process.stdin.write(message)
        process.stdin.close()
    for source, process in group.items():
        status = process.wait()
        if status:
            raise RuntimeError(f"{job['stage']} M{source} worker exited {status}")


def run_worker(root, plan, job, args):
    workspace = args.workspace
    if (workspace.parent != root / "results/work" or not workspace.name.startswith("run-")
            or workspace.resolve() != workspace):
        raise ValueError("invalid worker staging directory")
    source, stage = args.source, job["stage"]
    output = workspace / stage / f"M{source}"
    cv = stage in ("A1", "A2")
    previous = [workspace / "A1" / f"M{source}" / "fold_metrics.json"] if stage == "A2" else []
    isolate_worker(root, plan, job, source, output, previous, args.device)
    ordinal = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected = str(plan["scale_tune"]["gpu_by_source"][str(source)]) if args.device == "cuda" else ""
    if ordinal != expected:
        raise ValueError("CUDA visibility does not match source mapping")
    configure_torch(args.device)
    if args.device == "cuda":
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly one visible GPU")
    print(f"SOURCE DEVICE {stage} M{source} pid={os.getpid()} visible={ordinal or 'cpu'}", flush=True)
    with tempfile.TemporaryDirectory(prefix="runtime-", dir=output) as temp:
        configure_runtime(temp)
        rosters = ({source: np.load(root.parents[1] / "data" / f"idx_Mutagenicity_{source}.npy", allow_pickle=False)}
                   if cv else load_rosters(root.parents[1], plan))
        ids = rosters[source]
        graphs = load_graph_shard(root, source, ids, job["graphs"][str(source)][1])
        labels = read_labels_shard(root, plan, source, ids)
        if cv:
            def backbone(seed):
                return historical_backbone(root, job["history"], plan, seed, source, args.device)

            worker_cv(output, plan, source, stage, job["grid"], backbone, graphs, labels, args.device)
        else:
            run_stage(root, output, plan, job, source, rosters, graphs, labels, args.device)


def coordinate_cv(plan, hashes, history, graphs, workspace, output, groups):
    a1_grid = recipes(plan)
    run_group(groups["A1"], job_for(plan, "A1", history, graphs, grid=a1_grid))
    a1 = collect(workspace, "A1", a1_grid, plan)
    winner = select(a1, plan)
    print(f"CV A1 SELECTED {json_bytes(winner).decode().strip()}", flush=True)
    a2_grid = recipes(plan, winner)
    run_group(groups["A2"], job_for(plan, "A2", history, graphs, grid=a2_grid))
    a2 = collect(workspace, "A2", a2_grid, plan)
    lock = {"schema": 1, "pins": plan["pins"], "history": history, "graphs": graphs, "code": hashes,
            "A1": a1, "A1_winner": winner, "A2": a2, "A2_winner": select(a2, plan)}
    data = json_bytes(lock)
    atomic_write(output / "cv_lock.json", data)
    print(f"CV LOCK stage1a {hash_bytes(data)}", flush=True)


def publish_stage(plan, hashes, history, graphs, job, workspace, output, reports):
    stage = job["stage"]
    expected = inventory(plan, stage)
    for source in plan["domains"]:
        require_inventory(workspace / stage / f"M{source}",
                          [name for name, owner in expected.items() if owner == source])
    checksums = {}
    for name, source in expected.items():
        data = regular_file(workspace / stage / f"M{source}" / name).read_bytes()
        checksums[name] = hash_bytes(data)
        atomic_write(output / name, data)
    record = json_bytes({"schema": 1, "stage": stage, "code": hashes, "pins": plan["pins"],
                         "history": history, "graphs": graphs, "dependencies": job["dependencies"],
                         "recipe": job["recipe"], "recipes": pair_recipes(stage, plan, job["recipe"]),
                         "artifacts": checksums})
    atomic_write(output / "manifest.json", record)
    atomic_write(reports / "blind_manifest.json", record)
    print(f"BLIND FREEZE {stage} {hash_bytes(record)}", flush=True)


def run_flow(root, plan, hashes, history, graphs, args):
    name = args.command
    cv = name == "stage1a-cv"
    reports = root / "reports" / ("stage1a" if cv else name)
    results = root / "results"
    output = results / name
    dependencies, prior, job = {}, [], None
    if not cv:
        recipe = None
        if name in ("stage1b", "stage3"):
            lock = load_cv(root, plan, hashes, args.cv_sha256)
            if (lock["history"], lock["graphs"]) != (history, graphs):
                raise ValueError("CV lock asset inventory differs")
            recipe = lock["A2_winner"]
            dependencies["cv_lock"] = args.cv_sha256
            prior.append(root / "reports/stage1a/cv_lock.json")
        job = job_for(plan, name, history, graphs, recipe=recipe, dependencies=dependencies)
        if name == "stage3":
            stage2, _ = check_blind(root, plan, hashes, history, graphs, "stage2", args.stage2_sha256, units=False)
            dependencies["stage2_blind"] = args.stage2_sha256
            prior.append(root / "reports/stage2/blind_manifest.json")
            job["stage2_checkpoints"] = {}
            for source in plan["domains"]:
                paths = []
                for seed in plan["seeds"]:
                    checkpoint = checkpoint_name(seed, source)
                    job["stage2_checkpoints"][checkpoint] = stage2["artifacts"][checkpoint]
                    paths.append(f"results/stage2/{checkpoint}")
                prior.extend(root / path for path in paths)
                job["prior_allow"][str(source)] = paths
    if args.device == "cuda":
        cuda_preflight(plan)
    verify_shards(root, plan)
    ensure_directory(reports)
    if any(reports.iterdir()):
        raise FileExistsError(f"stage reports already exist at {reports}")
    if not cv:
        ensure_directory(output)
        # An interrupted publication can contain partial objects. Fail closed
        # and retain those objects for inspection.
        if any(output.iterdir()):
            raise FileExistsError(f"stage artifacts already exist at {output}")
    work = results / "work"
    ensure_directory(work, 0o700)
    with ExitStack() as stack:
        workspace = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="run-", dir=work)))
        groups = {}
        for stage in ("A1", "A2") if cv else (name,):
            groups[stage] = {}
            for source in plan["domains"]:
                ensure_directory(workspace / stage / f"M{source}", 0o700)
                groups[stage][source] = spawn_worker(stack, root, workspace, plan, source, hashes, args.device)
        archive_paths = [root.parent / filename for filename in history]
        isolate_coordinator(root, plan, workspace, [reports] if cv else [reports, output], archive_paths, prior, work)
        if cv:
            coordinate_cv(plan, hashes, history, graphs, workspace, reports, groups)
        else:
            run_group(groups[name], job)
            publish_stage(plan, hashes, history, graphs, job, workspace, output, reports)


def dispatch(root, plan, hashes, args, job):
    command = args.command
    if command == "_worker":
        run_worker(root, plan, job, args)
        return
    verify_pins(root, plan)
    if command in ("prepare-source", "prepare-graphs"):
        if args.source not in plan["domains"]:
            raise ValueError("unknown source")
        with experiment_lock(root):
            if command == "prepare-source":
                prepare_labels(root, plan, args.source)
            else:
                prepare_graphs(root, plan, args.source)
        return
    history = archive_inventory(root, plan)
    if command == "preflight":
        rosters = load_rosters(root.parents[1], plan)
        print(f"HISTORICAL PREFLIGHT assets={len(plan['pins'])} anchored_archive_files={len(history)} "
              f"rosters={[len(ids) for ids in rosters.values()]}", flush=True)
        return
    with experiment_lock(root):
        graphs = expected_graphs(root, plan)
        if command in ("score", "verify"):
            from graphcpf_score import score_or_verify

            for source in plan["domains"]:
                if sha256_file(graph_path(root, source)) != graphs[str(source)][1]:
                    raise ValueError(f"prepared graph shard SHA-256 mismatch M{source}")
            score_or_verify(root, plan, hashes, history, graphs, args)
        else:
            run_flow(root, plan, hashes, history, graphs, args)
