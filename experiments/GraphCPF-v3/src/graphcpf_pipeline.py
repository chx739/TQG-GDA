"""Four source-bound workers per stage and publication by an isolated coordinator."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np

from graphcpf_assets import (graph_path, load_graph_shard, prepare_graphs, prepare_labels,
                            read_graph_seal, read_labels_shard, torch_bytes)
from graphcpf_blind import execute
from graphcpf_data import load_rosters
from graphcpf_entry import hash_bytes, json_bytes, regular_file
from graphcpf_history import SCALE, V1, archive_path, check_history, source_assets
from graphcpf_protection import configure_runtime, isolate_coordinator, isolate_worker, verify_shards
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, directions, experiment_lock, unit_name, verify_pins
from graphcpf_train import configure_torch


def ensure_directory(path, mode=0o755):
    path.mkdir(mode=mode, parents=True, exist_ok=True)
    if path.resolve() != path or not path.is_dir():
        raise ValueError(f"invalid experiment directory {path}")


def require_inventory(path, names):
    if not path.is_dir() or path.resolve() != path or {p.name for p in path.iterdir()} != set(names):
        raise ValueError(f"incorrect sealed inventory at {path}")


def inventory(plan):
    refs = {checkpoint_name(seed, source): source for seed in plan["seeds"] for source in plan["domains"]}
    adaptations = {name: s for seed in plan["seeds"] for s, t in directions(plan)
                   for name in (adapter_name(seed, s, t), unit_name(seed, s, t))}
    return {"S": refs, "A": adaptations}


def cuda_preflight(plan):
    cards = ",".join(map(str, plan["gpu_by_source"].values()))
    prefix = ["nvidia-smi", "-i", cards]
    csv = "--format=csv,noheader,nounits"
    usage = subprocess.check_output([*prefix, "--query-gpu=index,name,utilization.gpu,memory.used", csv], text=True)
    processes = subprocess.check_output([*prefix, "--query-compute-apps=pid", csv], text=True)
    print(f"GPU PREFLIGHT\n{usage.rstrip()}", flush=True)
    if processes.strip() or len(usage.splitlines()) != 4 or any("RTX 3090" not in row for row in usage.splitlines()):
        raise RuntimeError("all four registered RTX 3090 GPUs must be present and idle")


def spawn_worker(stack, root, workspace, plan, source, hashes, device):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": str(plan["gpu_by_source"][str(source)]) if device == "cuda" else "",
           "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           **{k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    command = [sys.executable, "-IB", str(root / "src/graphcpf_entry.py"), "_worker", "--source", str(source),
               "--workspace", str(workspace), "--device", device, "--code-sha256", hash_bytes(json_bytes(hashes))]
    proc = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE, env=env))

    def terminate():
        if proc.poll() is None:
            proc.terminate()

    stack.callback(terminate)
    return proc


def run_group(group, job):
    start = monotonic()
    message = json_bytes(job)
    for process in group.values():
        process.stdin.write(message)
        process.stdin.close()
    for source, process in group.items():
        status = process.wait()
        if status:
            raise RuntimeError(f"Stage {job['stage']} M{source} worker exited {status}")
    print(f"STAGE {job['stage']} COMPLETE workers={len(group)} wall_seconds={monotonic() - start:.3f}", flush=True)


def run_worker(root, plan, job, args):
    source, stage, workspace = args.source, job["stage"], args.workspace
    if (source not in plan["domains"] or stage not in ("S", "A") or workspace.resolve() != workspace
            or workspace.parent != root / "results/work" or not workspace.name.startswith("run-")):
        raise ValueError("invalid worker staging directory or job")
    output = workspace / stage / f"M{source}"
    blocked = [workspace / other / f"M{s}" for other in ("S", "A") for s in plan["domains"]
               if (other, s) != (stage, source)]
    isolate_worker(root, plan, job, source, output, blocked, args.device)
    ordinal = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected = str(plan["gpu_by_source"][str(source)]) if args.device == "cuda" else ""
    if ordinal != expected:
        raise ValueError("CUDA visibility does not match source mapping")
    with tempfile.TemporaryDirectory(prefix="runtime-", dir=output) as temp:
        configure_runtime(temp)
        configure_torch(args.device)
        print(f"SOURCE DEVICE {stage} M{source} pid={os.getpid()} visible={ordinal or 'cpu'}", flush=True)
        rosters = ({source: np.load(root.parents[1] / "data" / f"idx_Mutagenicity_{source}.npy", allow_pickle=False)}
                   if stage == "S" else load_rosters(root.parents[1], plan))
        ids = rosters[source]
        graphs = load_graph_shard(root, source, ids, job["graphs"][str(source)][1])
        labels = read_labels_shard(root, plan, source, ids)
        execute(root, plan, job, source, rosters, graphs, labels, args.device, output)


def job_for(plan, stage, history, graphs, coordinates, references):
    archives, prior = {}, {}
    for source in plan["domains"]:
        checkpoints = [checkpoint_name(seed, source) for seed in plan["seeds"]]
        archives[str(source)] = [archive_path(V1, name) for name in checkpoints]
        prior[str(source)] = [coordinates[name][0] for name in checkpoints]
        if stage == "A":
            archives[str(source)] += [archive_path(SCALE, unit_name(seed, s, t)) for seed in plan["seeds"]
                                      for s, t in directions(plan) if s == source]
            prior[str(source)] += [references[name][0] for name in checkpoints]
    return {"stage": stage, "history": history, "graphs": graphs, "coordinates": coordinates,
            "references": references, "history_allow": archives, "prior_allow": prior}


def collect(root, workspace, stage, plan, output):
    expected = inventory(plan)[stage]
    actual = {}
    for source in plan["domains"]:
        names = [name for name, owner in expected.items() if owner == source]
        folder = workspace / stage / f"M{source}"
        require_inventory(folder, names)
        for name in names:
            path = folder / name
            data = regular_file(path).read_bytes()
            atomic_write(output / name, data)
            actual[name] = [str(path.relative_to(root)), hash_bytes(data)]
    return actual


def run_flow(root, plan, hashes, history, graphs, rosters, args):
    if args.device == "cuda":
        cuda_preflight(plan)
    verify_shards(root, plan)
    reports, output = root / "reports", root / "results/blind"
    ensure_directory(reports)
    ensure_directory(output)
    published = reports / "blind_manifest.json"
    if any(output.iterdir()) or published.exists() or published.is_symlink():
        raise FileExistsError("blind publication already exists")
    work = root / "results/work"
    ensure_directory(work, 0o700)
    with ExitStack() as stack:
        workspace = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="run-", dir=work)))
        coordinates = {}
        coordinate_dir = workspace / "coordinates"
        ensure_directory(coordinate_dir, 0o700)
        for seed in plan["seeds"]:
            for source in rosters:
                name = checkpoint_name(seed, source)
                raw = torch_bytes(source_assets(root, history, plan, seed, source))
                path = coordinate_dir / name
                atomic_write(path, raw, mode=0o600)
                coordinates[name] = [str(path.relative_to(root)), hash_bytes(raw)]
        groups = {}
        for stage in ("S", "A"):
            groups[stage] = {}
            for source in plan["domains"]:
                ensure_directory(workspace / stage / f"M{source}", 0o700)
                groups[stage][source] = spawn_worker(stack, root, workspace, plan, source, hashes, args.device)
        isolate_coordinator(root, plan, workspace, [reports, output],
                            [root.parent / name for name in history], [], work)
        run_group(groups["S"], job_for(plan, "S", history, graphs, coordinates, {}))
        references = collect(root, workspace, "S", plan, output)
        run_group(groups["A"], job_for(plan, "A", history, graphs, coordinates, references))
        adaptations = collect(root, workspace, "A", plan, output)
        manifest = json_bytes({"schema": 1, "code": hashes, "pins": plan["pins"], "history": history,
                               "graphs": graphs, "recipe": plan["settings"],
                               "coordinates": {name: row[1] for name, row in coordinates.items()},
                               "artifacts": {name: row[1] for name, row in (references | adaptations).items()}})
        atomic_write(output / "manifest.json", manifest)
        atomic_write(published, manifest)
        print(f"BLIND FREEZE {hash_bytes(manifest)}", flush=True)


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
            (prepare_labels if command == "prepare-source" else prepare_graphs)(root, plan, args.source)
        return
    rosters = load_rosters(root.parents[1], plan)
    history = check_history(root, plan, rosters)
    if command == "preflight":
        for seed in plan["seeds"]:
            for source in plan["domains"]:
                source_assets(root, history, plan, seed, source)
        print(f"HISTORICAL PREFLIGHT assets={len(plan['pins'])} archive_objects={len(history)} "
              f"rosters={[len(ids) for ids in rosters.values()]}", flush=True)
        return
    with experiment_lock(root):
        graphs = {str(s): list(read_graph_seal(root, plan, s)) for s in plan["domains"]}
        if command in ("score", "verify"):
            from graphcpf_score import score_or_verify

            score_or_verify(root, plan, hashes, history, graphs, rosters, args)
        else:
            run_flow(root, plan, hashes, history, graphs, rosters, args)
