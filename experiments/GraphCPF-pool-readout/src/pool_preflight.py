"""Run the label-denied archive gates and synthetic-label numerical gates."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from graphcpf_data import GraphInputs, load_rosters
from graphcpf_entry import data_assets, json_bytes, raw_asset
from graphcpf_protection import allow_reads, check_denied, configure_runtime, runtime_paths
from graphcpf_storage import atomic_write, verify_pins
from graphcpf_train import configure_torch
from pool_history import inventory, replay_source, synthetic_refit_baseline


def check_gpu():
    csv = "--format=csv,noheader,nounits"
    cards = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used", csv],
                                    text=True).strip().splitlines()
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", csv], text=True)
    if (processes.strip() or [row.split(",")[0] for row in cards] != ["0", "1", "2", "3"]
            or any("RTX 3090" not in row or int(row.split(",")[2]) for row in cards)):
        raise OSError(f"four idle RTX 3090 GPUs required: {cards}")
    print("GPU PREFLIGHT", *cards, sep="\n", flush=True)


def run_sources(root, output, args, *, sources=range(4)):
    workers = []
    try:
        for source in sources:
            stack = str(source) if args.device == "cuda" else ""
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": stack}
            p = subprocess.Popen([sys.executable, "-sB", str(root / "src/graphcpf_entry.py"),
                                  "_preflight_worker", "--device", args.device,
                                  "--source", str(source), "--output", str(output),
                                  "--mode", args.mode], env=env)
            workers.append((source, p))
        for source, worker in workers:
            if worker.wait():
                raise RuntimeError(f"preflight M{source} failed")
    finally:
        for _, worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


def check_labels(root, plan):
    raw = raw_asset(plan, "graph_labels")
    private = list(root.parent.glob("GraphCPF-v*/results/source_labels/*.json"))
    return [raw, *private]


def worker(root, plan, args):

    parent = root.parent
    # Explicit per-file allows for archived data. Never permit archive directories,
    # either raw/graph_labels or any private historical source label shard.
    registered = inventory(parent, plan, verify=False)
    history_paths = [parent / name for name in registered["files"]]
    output = args.output / f"M{args.source}"
    output.mkdir(mode=0o700, exist_ok=True)
    denials = check_labels(root, plan)
    devices = [p for p in Path("/dev").glob("nvidia*") if p.is_char_device()] if args.device == "cuda" else []
    if Path("/dev/shm").exists():
        devices.append(Path("/dev/shm"))
    allow_reads([*runtime_paths(), *data_assets(root.parents[1], plan).values(), *history_paths, output,
                 *(root / "src").glob("*.py")], [output], [*devices, Path("/dev/null")])
    check_denied(denials)
    configure_runtime(output)
    configure_torch(args.device)
    verify_pins(root, plan)
    history = inventory(parent, plan)
    rosters = load_rosters(root.parents[1], plan)
    inputs = GraphInputs(plan)
    start = monotonic()
    if args.mode == "replay":
        result = replay_source(root, plan, history, inputs, rosters, args.source, args.device)
        filename = "historical_replay.json"
    elif args.mode == "baseline":
        result = synthetic_refit_baseline(root, plan, history, inputs, rosters, args.source, args.device)
        filename = "new_fit_baseline.json"
    elif args.mode == "calibrate":
        from pool_adapt import calibrate_new_fit
        result = calibrate_new_fit(plan, inputs, rosters, args.source, args.device)
        filename = "v4_calibration.json"
    else:
        from pool_adapt import microbenchmark
        result = microbenchmark(plan, inputs, rosters, args.source, args.device)
        filename = "benchmark.json"
    row = {"source": args.source, "data_pins": len(plan["pins"]), "report_pins": len(plan["historical_pins"]),
           "referenced_historical_files": len(history["files"]) - len(plan["historical_pins"]),
           "label_denials": len(denials), "wall_seconds": monotonic() - start, "result": result}
    atomic_write(output / filename, json_bytes(row))
    print(f"PREFLIGHT {args.mode} M{args.source} wall_seconds={row['wall_seconds']:.3f}", flush=True)


def run(root, args):
    if args.device == "cuda":
        check_gpu()
    start = monotonic()
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    sources = [0] if args.mode in ("benchmark", "calibrate") else range(4)
    filename = {"replay": "historical_replay.json", "benchmark": "benchmark.json",
                "baseline": "new_fit_baseline.json", "calibrate": "v4_calibration.json"}[args.mode]
    with TemporaryDirectory(prefix="graphcpf-pool-preapproval-", dir="/tmp") as scratch:
        run_sources(root, Path(scratch), args, sources=sources)
        per_source = [json.loads((Path(scratch) / f"M{s}" / filename).read_text()) for s in sources]
    values = {"wall_seconds": monotonic() - start, "sources": per_source}
    if args.mode == "replay":
        units = {k: v for row in per_source for k, v in row["result"].items()}
        if len(units) != 36 or any(len(v) != 11 for v in units.values()):
            raise ValueError("historical replay did not cover all 36 units and 11 arms")
        values["units"] = len(units)
        values["max_error_by_arm"] = {k: max(v[k] for v in units.values()) for k in next(iter(units.values()))}
    if args.mode == "baseline":
        values["synthetic_source_labels"] = True
        values["units"] = sum(len(rows["result"]) for rows in per_source)
    atomic_write(output / filename, json_bytes(values))
    print(f"PREFLIGHT {args.mode} wall_seconds={values['wall_seconds']:.3f} output={output / filename}", flush=True)
