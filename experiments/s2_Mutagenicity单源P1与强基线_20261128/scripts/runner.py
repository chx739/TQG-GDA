"""Run or resume the P1 experiment, releasing evaluation only after the matrix is frozen."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from itertools import islice, product
import os
from pathlib import Path
import subprocess
import sys
import time

from cela.artifacts import digest
from . import protocol


PHASES = ("prepare", "train", "deploy", "freeze", "score", "verify", "report", "all", "fixture")
MODULE = f"{__package__}.runner"


def _worker(args):
    # An inherited open file description keeps the coordinator's exclusive lock
    # alive until its last worker exits, even if the coordinator is interrupted.
    if args.lock_fd is None or not os.path.samestat(os.fstat(args.lock_fd), (args.run / "launch.lock").stat()):
        raise PermissionError("Worker requires the coordinator's run lock")
    fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = protocol.registration(args.run, args.smoke_data or protocol.DATA, args.smoke_data is not None)
    if args.stage == "score":
        from . import scoring
        scoring.score(args.run, plan, args.freeze_sha)
        return
    if (args.run / "FROZEN.json").exists():
        raise ValueError("Training and deployment have been frozen")
    from . import units
    if args.setting not in plan["settings"] or args.seed not in plan["seeds"]:
        raise ValueError("Unregistered source unit")
    if args.stage == "train" and args.target is None:
        units.train(args.run, plan, args.setting, args.seed, args.workers)
    elif args.stage == "deploy" and args.target in plan["targets"]:
        units.deploy(args.run, plan, args.setting, args.seed, args.target, args.workers)
    else:
        raise ValueError("Unregistered worker stage or target")


def _launch(args, lock_fd, stage, setting=None, seed=None, target=None, freeze_sha=None):
    command = [sys.executable, "-u", "-m", MODULE, "_worker", "--stage", stage,
               "--run", str(args.run), "--workers", str(args.workers), "--lock-fd", str(lock_fd)]
    if args.smoke_data is not None:
        command.extend(["--smoke-data", str(args.smoke_data)])
    name = stage
    if setting is not None:
        command.extend(["--setting", setting, "--seed", str(seed)])
        name += f"-{setting}-P1-seed{seed}"
    if target is not None:
        command.extend(["--target", str(target)])
        name += f"-P{target}"
    if freeze_sha is not None:
        command.extend(["--freeze-sha", freeze_sha])
    path = args.run / "logs" / f"{name}.log"
    with path.open("a", encoding="utf-8") as log:
        start = time.monotonic()
        print("BEGIN", time.strftime("%Y-%m-%dT%H:%M:%S%z"), file=log, flush=True)
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
        print(f"END exit={result.returncode} elapsed_s={time.monotonic()-start:.2f}", file=log, flush=True)
    if result.returncode:
        raise RuntimeError(f"Worker {name} exited {result.returncode}. See {path}")
    return name


def _matrix(args, lock_fd, stage, plan):
    axes = [list(plan["settings"]), plan["seeds"]]
    if stage == "deploy":
        axes.append(plan["targets"])
    units = product(*axes)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(_launch, args, lock_fd, stage, *unit) for unit in islice(units, args.jobs)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                print(f"COMPLETE {future.result()}", flush=True)
            pending.update(pool.submit(_launch, args, lock_fd, stage, *unit) for unit in islice(units, len(finished)))


def _coordinate(args, phase, lock_fd):
    from . import inputs
    run = args.run
    plan = protocol.registration(run, args.smoke_data or protocol.DATA, args.smoke_data is not None,
                                 create=phase in ("prepare", "all"))
    seal = run / "FROZEN.json"
    if phase in ("prepare", "all") and not seal.exists():
        inputs.prepare(run, plan)
    else:
        inputs.verify(run, plan)
    if phase == "prepare":
        print(f"PREPARED {run / 'inputs/inputs.json'}", flush=True)
        return
    (run / "logs").mkdir(exist_ok=True)
    if phase in ("train", "deploy") and seal.exists():
        raise ValueError("Training and deployment have been frozen")
    for stage in ("train", "deploy"):
        if phase == stage or (phase == "all" and not seal.exists()):
            _matrix(args, lock_fd, stage, plan)
        if phase == stage:
            return
    from . import scoring
    if phase == "freeze" or (phase == "all" and not seal.exists()):
        scoring.freeze(run, plan)
    if not seal.exists():
        raise PermissionError("Scoring, verification and reporting require the global prediction freeze")
    sha = digest(seal)
    if phase == "freeze":
        print(f"FROZEN {sha}", flush=True)
        return
    if phase in ("score", "all") and not (run / "FINAL.json").exists():
        print(f"SCORING {sha}", flush=True)
        _launch(args, lock_fd, "score", freeze_sha=sha)
    scoring.verify(run, plan, sha)
    print(f"VERIFIED {run / 'FINAL.json'}", flush=True)
    if phase == "report":
        print((run / "report.md").read_text(encoding="utf-8"), end="")
    elif phase in ("score", "all"):
        print(f"REPORT {run / 'report.md'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", metavar="PHASE", help=", ".join(PHASES))
    parser.add_argument("--phase", dest="phase_flag", choices=PHASES)
    parser.add_argument("--run", type=Path, help="Run directory, or new fixture directory for fixture")
    parser.add_argument("--smoke-data", type=Path, help="Synthetic TU data.json created by fixture")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent source or deployment processes")
    parser.add_argument("--workers", type=int, default=1, help="Graph workers per source or deployment")
    parser.add_argument("--stage", choices=("train", "deploy", "score"), help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--setting", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--target", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--freeze-sha", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    phase = args.phase or args.phase_flag
    if args.phase and args.phase_flag or phase not in (*PHASES, "_worker"):
        parser.error("specify one experiment phase")
    if min(args.jobs, args.workers) < 1:
        parser.error("--jobs and --workers must be positive")
    if phase == "fixture" or args.smoke_data is not None:
        if args.run is None or args.run.resolve().is_relative_to(protocol.EXPERIMENT / "results"):
            parser.error("specify a synthetic --run directory outside formal results")
    args.run = (args.run or protocol.FORMAL).resolve()
    if args.smoke_data is not None:
        args.smoke_data = args.smoke_data.resolve(strict=True)
    if phase == "fixture":
        from .smoke_fixture import make_fixture
        print(make_fixture(args.run))
        return
    if phase == "_worker":
        _worker(args)
        return
    if phase in ("prepare", "all"):
        args.run.mkdir(parents=True, exist_ok=True)
    elif not args.run.is_dir():
        parser.error("prepare the run directory first")
    with protocol.lock(args.run / "launch.lock") as lock:
        _coordinate(args, phase, lock.fileno())


if __name__ == "__main__":
    main()
