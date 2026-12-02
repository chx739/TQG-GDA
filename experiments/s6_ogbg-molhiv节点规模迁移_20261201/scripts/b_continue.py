"""Run S6B source continuation, independent A fits, joint freezing and scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


EXP = Path(__file__).resolve().parents[1]
A = EXP / "results/a-3405-native"
B = EXP / "results/b-3405-native"
NN = Path("/home/hxchen/anaconda3/envs/bfn4jet/bin/python")
METRICS = Path("/home/hxchen/anaconda3/bin/python")


def launch(name, interpreter, script, args, deadline, gpu=None):
    if time.time() >= deadline:
        raise TimeoutError(f"18-hour limit reached before {name}")
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    logs = B / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / (name + ".log")).open("a") as stream:
        command = [str(interpreter), "-B", "-u", str(EXP / "scripts" / script), *map(str, args)]
        begin = time.time()
        print("START", name, flush=True)
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            proc.wait(timeout=max(.01, deadline - time.time()))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
        finally:
            with (logs / (name + ".status.jsonl")).open("a") as status:
                status.write(json.dumps(dict(start=begin, end=time.time(), exit_code=proc.returncode)) + "\n")
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}. See {stream.name}")
        print("DONE", name, flush=True)


def run(gpus):
    start = json.loads((B / "start.json").read_bytes())
    if start["time_limit_hours"] != 18:
        raise ValueError("Wrong wall-clock budget")
    deadline = start["started_unix"] + 18 * 3600
    if not (B / "models/gine_same_exact/predictions.json").is_file():
        raise RuntimeError("Strict-input GINE has not finished")
    launch("cela-source", NN, "b_train.py", ["--stage-a", A, "--run", B, "--device", "cuda:0"], deadline, gpus[0])
    dest = B / "models/cela"
    args = ["--a-run", A, "--checkpoint", dest / "selected.pt", "--out", dest]
    # The labeled H1 validation replay never receives target labels. Each target
    # process receives only its own adaptation pool for parameter estimation.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(launch, f"cela-{domain}", NN, "b_target.py",
                               [*args, "--domain", domain, "--device", "cuda", "--threads", 1],
                               deadline, gpu) for domain, gpu in zip(("H3", "H0", "val"), gpus)]
        for future in futures:
            future.result()
    launch("cela-assemble", NN, "b_target.py", [*args, "--assemble"], deadline)
    for phase in ("freeze", "score", "verify"):
        launch("joint-" + phase, METRICS, "b_score.py", [phase], deadline)
    launch("joint-report", METRICS, "b_report.py", [], deadline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs=3, default=[0, 1, 2])
    args = parser.parse_args()
    if len(set(args.gpus)) != 3:
        parser.error("Supply different devices for concurrent target fitting and source validation replay")
    with (B / "continuation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.gpus)
