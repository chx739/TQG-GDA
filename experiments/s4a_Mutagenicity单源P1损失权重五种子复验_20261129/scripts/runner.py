"""Coordinator for the registered source experiment and unlabelled A diagnostics."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from itertools import islice, product
import os
from pathlib import Path
import subprocess
import sys
import time

from . import protocol
from .protocol import original


MODULE = f"{__package__}.runner"


def cells(plan, stage):
    axes = (plan["design"]["settings"], plan["design"]["seeds"])
    if stage == "source":
        return product(*axes, plan["source_validation"]["classification_methods"])
    if stage == "target":
        return product(*axes, plan["source_validation"]["structure_methods"], plan["design"]["target_domains"])
    raise ValueError("Unknown S4a stage")


def _worker(args):
    # Children inherit the locked file description so an interrupted coordinator
    # cannot allow a second run to write over a still-active worker.
    if args.lock_fd is None or not os.path.samestat(os.fstat(args.lock_fd), (args.run / "launch.lock").stat()):
        raise PermissionError("An S4a worker must be launched by the coordinator")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol.registration(args.run)
    unit = (args.setting, args.seed, args.arm)
    if args.target is not None:
        unit += (args.target,)
    if unit not in cells(protocol.plan(), args.stage) or (args.run / "FINAL.json").exists():
        raise ValueError("Unregistered or completed S4a unit")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "source":
        if (args.run / "source-decision.json").exists():
            raise PermissionError("Source decisions are already frozen")
        from .source import run_source
        run_source(args.run, *unit, args.workers)
    else:
        protocol.check_source_seal(args.run, *unit[:3])
        from .target import run_target
        run_target(args.run, *unit, args.workers)


def _launch(args, fd, stage, unit):
    setting, seed, arm, *target = unit
    command = [sys.executable, "-u", "-m", MODULE, "_worker", "--stage", stage,
               "--setting", setting, "--seed", str(seed), "--arm", arm, "--workers", str(args.workers),
               "--lock-fd", str(fd)]
    if target:
        command.extend(["--target", str(target[0])])
    name = "-".join(map(str, (stage, *unit)))
    logfile = args.run / "logs" / f"{name}.log"
    with logfile.open("a", encoding="utf-8") as log:
        start = time.monotonic()
        print("BEGIN", time.strftime("%Y-%m-%dT%H:%M:%S%z"), file=log, flush=True)
        child = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(fd,))
        print(f"END exit={child.returncode} elapsed_s={time.monotonic()-start:.2f}", file=log, flush=True)
    if child.returncode:
        raise RuntimeError(f"{name} exited {child.returncode}; see {logfile}")
    return name


def _matrix(args, fd, stage):
    jobs = cells(protocol.plan(), stage)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        active = {pool.submit(_launch, args, fd, stage, unit) for unit in islice(jobs, args.jobs)}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                print(f"COMPLETE {future.result()}", flush=True)
            active.update(pool.submit(_launch, args, fd, stage, unit) for unit in islice(jobs, len(done)))


def coordinate(args, fd):
    from . import report
    run = args.run
    protocol.registration(run, create=args.phase == "all")
    d = protocol.plan()["design"]
    if args.phase == "all" and not (run / "FINAL.json").exists():
        if not (run / "source-decision.json").exists():
            _matrix(args, fd, "source")
        report.seal_sources(run)
        protocol.release_A(run)
        print("SEALED source decision; opening A-only inputs", flush=True)
        for setting, target in product(d["settings"], d["target_domains"]):
            protocol.a_inputs(run, setting, target)
        _matrix(args, fd, "target")
        report.finalize(run)
    protocol._checked_release(run)
    protocol.check_source_members(run)
    for setting, target in product(d["settings"], d["target_domains"]):
        protocol.a_inputs(run, setting, target, verify_only=True)
    report.verify(run)
    print(f"VERIFIED {run / 'FINAL.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "verify", "_worker"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--stage", choices=("source", "target"), help=argparse.SUPPRESS)
    parser.add_argument("--setting", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--arm", help=argparse.SUPPRESS)
    parser.add_argument("--target", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.run = Path(protocol.FORMAL)
    if min(args.jobs, args.workers) < 1:
        parser.error("jobs and workers must be positive")
    if args.phase == "_worker":
        _worker(args)
        return
    if args.phase == "all":
        (args.run / "logs").mkdir(parents=True, exist_ok=True)
    elif not args.run.is_dir():
        parser.error("No S4a run exists to verify")
    with original.lock(args.run / "launch.lock") as lock:
        coordinate(args, lock.fileno())


if __name__ == "__main__":
    main()
