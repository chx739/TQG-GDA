"""Run independent source workers and enforce the source barrier."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from assets import ROOT, REPO, plan, verify_assets
from preflight import external_directory, gpu_gate, run_workers
from worker_env import worker_environment
from workflow import (BLIND_REPORTS, REPORT_NAMES, WIDTHS, check_label_directory, digest, exclusive,
                      graph_prepare_all, json_bytes, key_path, load_json, publish_source_barrier, publish_temperatures,
                      release_gate, verify_prepared)

ENGINE = ROOT / "src/worker_entry.py"


def launcher(work, receipts, device, *, released, serial, workers, approved_sha=None):
    base = ["--work", str(work), "--receipts", str(receipts), "--device", device,
            "--workers", str(workers)]
    if released:
        base.append("--released")
    if approved_sha is not None:
        base.extend(("--approved-sha256", approved_sha))

    def invoke(command, *args, source=None):
        env = worker_environment()
        if source is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(0 if serial else source) if device == "cuda" else ""
        subprocess.run([sys.executable, "-sB", str(ENGINE), command, *base, *args], env=env, check=True)

    return invoke


def run_chain(work, receipts, config, *, device="cuda", released=False, serial=False, workers=8,
              score=True, approved_sha=None):
    synthetic = config.get("synthetic", False)
    external_directory(receipts, empty=synthetic)
    if not work.is_dir() or not work.is_absolute() or work.resolve() != work:
        raise ValueError("work directory must be absolute and real")
    if not synthetic:
        if not released or score:
            raise PermissionError("formal run requires explicit release")
        if not work.is_relative_to(ROOT / "results") or any(work.iterdir()):
            raise ValueError("formal work must be fresh and under the V6 results directory")
        check_label_directory(work)
        if {path.name for path in receipts.iterdir()} != {"review.sha256"}:
            raise ValueError("formal receipt directory must start with the sole independent review record")
        release_gate(config, receipts, approved_sha)
        gpu_gate(config)
        verify_assets(config)
        reports = ROOT / "reports"
        if any(os.path.lexists(reports / name) for name in (*BLIND_REPORTS, *REPORT_NAMES)):
            raise FileExistsError("formal report outputs already exist")
        exclusive(reports / ".formal-admission", json_bytes({"work": str(work), "approved_sha256": approved_sha}))
        exclusive(work / "formal-admission.json", json_bytes({"receipts": str(receipts), "approved_sha256": approved_sha}))
    elif device == "cuda":
        gpu_gate(config)
    if synthetic:
        (work / "reports").mkdir(mode=0o700)
    exclusive(work / "plan.json", json_bytes(config))
    launch = launcher(work, receipts, device, released=released, serial=serial, workers=workers, approved_sha=approved_sha)
    started = monotonic()
    source_graphs = graph_prepare_all(config, work, "source_graphs", launch)
    exclusive(receipts / "source-graphs.json", json_bytes(source_graphs))
    launch("prepare-source")
    verify_prepared(work, receipts, config)
    if device == "cuda":
        gpu_gate(config)
    phase_started = monotonic()
    for phase in ("source", "blind"):
        (work / phase).mkdir(mode=0o700)
        if serial or device == "cpu":
            for source in config["domains"]:
                launch(f"_{phase}", "--source", str(source), source=source)
        else:
            run_workers(ENGINE, f"_{phase}", config, work, "--work", str(work), "--receipts", str(receipts),
                        "--workers", str(workers), "--device", device)
        phase_end = monotonic()
        print(f"{phase.upper()} wall_seconds={phase_end-phase_started:.3f}", flush=True)
        if phase == "source":
            files, diagnostics = {}, {}
            for source in config["domains"]:
                row = load_json(work / "source" / f"M{source}" / "index.json")
                expected = {key_path(seed, source, width) for seed in config["seeds"] for width in WIDTHS}
                if (set(row["assets"]) != expected or set(row["diagnostics"]) != expected
                        or any(digest(work / path) != sha for path, sha in row["assets"].items())):
                    raise ValueError(f"incomplete source checkpoint seal for M{source}")
                files.update(row["assets"])
                diagnostics.update(row["diagnostics"])
            cards = {} if synthetic else publish_temperatures(config, receipts)
            publish_source_barrier(work, receipts, files, diagnostics, cards)
            print(f"SOURCE READY {digest(receipts / 'source-ready.json')} checkpoints={len(files)}", flush=True)
            targets = graph_prepare_all(config, work, "target_graphs", launch)
            exclusive(receipts / "target-graphs.json", json_bytes(targets))
            if device == "cuda":
                gpu_gate(config)
        phase_started = monotonic()
    launch("freeze")
    sha = (receipts / "blind.sha256").read_text().strip()
    if score:
        # Synthetic fixtures play the operator role in their private test directory.
        exclusive(receipts / "operator-blind.sha256", (sha + "\n").encode())
        launch("score", "--blind-sha256", sha)
        launch("verify", "--blind-sha256", sha)
    print(f"TOTAL wall_seconds={monotonic()-started:.3f}", flush=True)
    return sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("formal",))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--released", action="store_true")
    parser.add_argument("--approved-sha256", required=True)
    args = parser.parse_args()
    if Path.cwd() != REPO:
        raise ValueError("formal runner must be started at the repository root")
    run_chain(args.work, args.receipts, plan(), released=args.released, score=False, approved_sha=args.approved_sha256)


if __name__ == "__main__":
    main()
