"""Pre-release checks and real asset replay with label access denied."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from xml.etree import ElementTree

import numpy
import scipy
import torch

from assets import (EXPERIMENTS, KERNELS, PLAN, POOL, REPO, ROOT, available_assets,
                    data_paths, digest, plan, probe_read, protected_label_paths,
                    rosters, verify_assets)
from graphcpf_data import GraphInputs
from graphcpf_protection import allow_reads, check_denied, configure_runtime, runtime_paths
from graphcpf_train import configure_torch
from replay import replay_source
from worker_env import THREAD_ENV, worker_environment

STATUS_BASELINE = "017f5b97e97170941dc5c054f9bcb9bd753b81ce51dd9239ad8943f3be36bace"
HISTORICAL_EXTRA = (EXPERIMENTS / "GraphCPF-pool-readout/reports/preapproval/new_fit_baseline.json",
                    "d28f8411b3a2cf4ba601607c9392f7e21d74db9f66438a1d44c0698ba9fb99b6")


def gpu_gate(config):
    for attempt in range(4):
        mapping, busy = gpu_snapshot(config)
        if not busy:
            return mapping
        if attempt < 3:
            print(f"GPU utilization on cards {busy} without a compute process. Retrying idle check.", flush=True)
            sleep(5)
    raise RuntimeError(f"GPU preflight requires four idle pinned RTX 3090s: persistent utilization on {busy}")


def gpu_snapshot(config):
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used",
                                   "--format=csv"], text=True)
    print(gpu, end="", flush=True)
    pci = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id",
                                   "--format=csv,noheader"], text=True)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                         "--format=csv,noheader"], text=True)
    driver = ElementTree.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True))
    devices = driver.findall("gpu")
    process_rows = [
        (device.get("id"), process.findtext("pid"), process.findtext("type"),
         process.findtext("process_name"), process.findtext("used_memory"))
        for device in devices for process in device.findall("./processes/process_info")
    ]
    print(f"GPU PROCESS INVENTORY {process_rows}", flush=True)
    rows = [[col.strip() for col in row] for row in csv.reader(gpu.splitlines()[1:])]
    mapping = [tuple(col.strip() for col in row) for row in csv.reader(pci.splitlines())]
    expected_pci = [(str(i), value) for i, value in enumerate(config["hardware"]["gpu_pci"])]
    # A graphics-only Xorg display context is present even on this machine's
    # idle cards. Its framebuffer usage can vary independently of GPU work.
    unexpected = [row for row in process_rows if row[2:4] != ("G", "/usr/lib/xorg/Xorg")]
    if (processes.strip() or mapping != expected_pci or len(rows) != 4 or
            [device.get("id") for device in devices] != [pci for _, pci in expected_pci] or
            any(device.find("processes") is None for device in devices) or unexpected or
            any((i, name) != (str(n), "NVIDIA GeForce RTX 3090")
                for n, (i, name, _, _) in enumerate(rows))):
        raise RuntimeError(f"GPU preflight requires four idle pinned RTX 3090s: {mapping}; "
                           f"compute processes={processes.strip()!r}; unexpected processes={unexpected}")
    return mapping, [i for i, _, utilization, _ in rows if utilization != "0 %"]


def inventory():
    status = subprocess.check_output(["git", "status", "--short", "--", ".",
                                     ":(exclude)experiments/GraphCPF-v6"], cwd=REPO)
    tracked = subprocess.check_output(["git", "diff", "HEAD", "--name-only", "--", ".",
                                      ":(exclude)experiments/GraphCPF-v6"], cwd=REPO)
    extra = digest(HISTORICAL_EXTRA[0])
    if sha256(status).hexdigest() != STATUS_BASELINE or extra != HISTORICAL_EXTRA[1] or tracked:
        raise RuntimeError("repository inventory outside V6 differs from the initial baseline")
    if any(ROOT.glob("**/__pycache__")):
        raise RuntimeError("unexpected V6 pycache")
    return {"status_outside_v6": sha256(status).hexdigest(), "preexisting_report": extra}


def external_directory(path, *, empty):
    if not path.is_absolute() or path.resolve(strict=True) != path or path.is_relative_to(REPO):
        raise ValueError("receipt directory must be an absolute real path outside the repository")
    info = path.stat()
    if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
            or info.st_uid != os.geteuid() or (empty and any(path.iterdir()))):
        raise ValueError("receipt directory must be private mode 0700 and fresh when required")
    return path


def environment(config):
    for key, value in THREAD_ENV.items():
        if os.environ.get(key) != value:
            raise RuntimeError(f"invalid deterministic environment value {key}")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, None, 0, 1)
    if abi < config["hardware"]["landlock_min"]:
        raise RuntimeError(f"Landlock ABI {abi} is below requirement")
    if scipy.__version__ != config["transport"]["scipy"]:
        raise RuntimeError("unexpected SciPy HiGHS solver version")
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": numpy.__version__, "scipy": scipy.__version__, "landlock_abi": abi,
            "solver": config["transport"]["solver"]}


def replay_worker(config, source, device, output):
    output = output / f"M{source}"
    output.mkdir(mode=0o700)
    inputs = list(data_paths(config).values())
    declared = [*inputs, *available_assets(config, source, blind=True, replay=True), output]
    code = [*(ROOT / "src").glob("*.py"), *(POOL / "src" / (name + ".py") for name in KERNELS)]
    denials = protected_label_paths(config)
    other = [path for domain in config["domains"] if domain != source
             for path in available_assets(config, domain, blind=True, replay=True) if path not in declared]
    gpu_devices = [p for p in Path("/dev").glob("nvidia*") if p.is_char_device()]
    allow_reads([*runtime_paths(), *code, *declared], [output],
                [*gpu_devices, Path("/dev/null"), Path("/dev/shm")])
    check_denied([*denials, *other])
    probe_read(declared)
    configure_runtime(output)
    configure_torch(device)
    ids = rosters(config)
    data = GraphInputs(config)
    graphs = {domain: data.graphs(rows) for domain, rows in ids.items()}
    start = monotonic()
    values = replay_source(config, source, ids, graphs, device)
    if len(values) != 18:
        raise ValueError("missing archived replay units")
    (output / "replay.json").write_text(json.dumps(values, sort_keys=True, allow_nan=False))
    print(f"PREFLIGHT REPLAY M{source} width_units={len(values)} seconds={monotonic() - start:.3f}", flush=True)


def run_workers(script, command, config, temp, *args):
    workers = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        try:
            for source in config["domains"]:
                env = worker_environment(CUDA_VISIBLE_DEVICES=str(config["gpu_by_source"][str(source)]))
                child = subprocess.Popen([sys.executable, "-sB", str(script), command,
                                          "--source", str(source), "--output", str(temp), *args], env=env)
                workers[executor.submit(child.wait)] = (source, child)
            for finished in as_completed(workers):
                source, _ = workers[finished]
                status = finished.result()
                if status:
                    raise RuntimeError(f"{command} failed M{source} with exit code {status}")
        finally:
            for _, child in workers.values():
                if child.poll() is None:
                    child.terminate()
            for _, child in workers.values():
                child.wait()


def run(receipts, output):
    start = monotonic()
    config = plan()
    system = environment(config)
    pci = gpu_gate(config)
    before = inventory()
    if Path.cwd() != REPO:
        raise ValueError(f"preflight must be run from {REPO}")
    if any((ROOT / "results").iterdir()):
        raise ValueError("V6 results directory is not empty")
    external_directory(receipts, empty=True)
    disks = {str(path): shutil.disk_usage(path).free for path in (ROOT, Path("/tmp"), receipts)}
    if min(disks.values()) < 2 ** 31:
        raise OSError(f"insufficient free disk space: {disks}")
    verify_assets(config)
    print("PREFLIGHT pinned archives and inputs verified", flush=True)
    with TemporaryDirectory(prefix="graphcpf-v6-replay-", dir="/tmp") as temporary:
        sandbox = Path(temporary)
        run_workers(Path(__file__).resolve(), "_replay", config, sandbox)
        replay = {key: values for source in config["domains"] for key, values in
                  json.loads((sandbox / f"M{source}" / "replay.json").read_bytes()).items()}
    if len(replay) != 72 or inventory() != before:
        raise RuntimeError("preflight replay coverage or inventory mismatch")
    report = {"status": "passed", "run_id": os.environ.get("GRAPHCPF_V6_GATE_RUN"), "plan_sha256": digest(PLAN),
              "environment": system, "pci": pci, "disk_bytes_free": disks, "inventory": before,
              "replay": replay, "elapsed_seconds": monotonic() - start}
    with output.open("x") as file:
        json.dump(report, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")
    print(f"PREFLIGHT PASS width_units=72 wall_seconds={report['elapsed_seconds']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("preflight")
    gate.add_argument("--receipts", type=Path, required=True)
    gate.add_argument("--output", type=Path, required=True)
    worker = commands.add_parser("_replay")
    worker.add_argument("--source", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "_replay":
        replay_worker(plan(), args.source, "cuda", args.output)
    else:
        run(args.receipts, args.output)


if __name__ == "__main__":
    main()
