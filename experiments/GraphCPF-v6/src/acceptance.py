"""Run the ordered prerelease gates in one fresh, code-bound attempt."""
import argparse
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from assets import PLAN, REPO, ROOT, digest, plan
from gates import GATE_FILES, positive_gates
from preflight import gpu_gate, inventory
from worker_env import worker_environment
from workflow import bindings, exclusive, json_bytes


def logged(args, env, path):
    with path.open("xb") as log, subprocess.Popen(args, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                                 stderr=subprocess.STDOUT) as child:
        for line in child.stdout:
            log.write(line)
            log.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        status = child.wait()
    if status:
        raise subprocess.CalledProcessError(status, args)


def run(dependencies):
    config = plan()
    logs = ROOT / "logs"
    if any(os.path.lexists(logs / name) for name in (*GATE_FILES, "pre_release.json")):
        raise FileExistsError("archive prior gate evidence before starting a fresh attempt")
    if not dependencies.is_absolute() or dependencies.resolve(strict=True) != dependencies or dependencies.is_relative_to(REPO):
        raise ValueError("pytest dependencies must be in an isolated external target")
    before, code = inventory(), bindings(config)
    nonce = secrets.token_hex(16)
    common = worker_environment(GRAPHCPF_V6_GATE_RUN=nonce)
    exclusive(logs / "gate_start.json", json_bytes({"run_id": nonce, "history": before, "code": code}))
    with TemporaryDirectory(prefix="graphcpf-v6-accept-", dir="/tmp") as tmp:
        scratch = Path(tmp)
        receipts = scratch / "receipts"
        receipts.mkdir(mode=0o700)
        interpreter = [sys.executable, "-sB"]
        logged([*interpreter, str(ROOT / "src/preflight.py"), "preflight", "--receipts", str(receipts),
                "--output", str(logs / "preflight.json")], common, logs / "preflight.log")
        logged([*interpreter, "-c", "import sys; sys.path.insert(0,sys.argv[1]); from preflight import gpu_gate,plan; gpu_gate(plan())",
                str(ROOT / "src")], common, logs / "unit_gpu.log")
        pytest_env = {**common, "PYTHONPATH": str(dependencies),
                      "PYTEST_ADDOPTS": f"-x --basetemp={scratch / 'fixtures'}"}
        logged([sys.executable, "-m", "pytest", "-v", "-s", "-p", "no:cacheprovider",
                "experiments/GraphCPF-v6/tests/test_graphcpf_v6.py"], pytest_env, logs / "unit_tests.log")
        summary = re.findall(r"^=+ (\d+) passed in .*? =+\s*$", (logs / "unit_tests.log").read_text(), re.MULTILINE)
        if len(summary) != 1:
            raise ValueError("pytest completed without an all-pass summary")
        exclusive(logs / "pytest.json", json_bytes({"run_id": nonce, "plan_sha256": digest(PLAN),
                  "exit_code": 0, "cases": int(summary[0]), "log_sha256": digest(logs / "unit_tests.log")}))
        logged([*interpreter, str(ROOT / "src/worker_entry.py"), "benchmark"], common, logs / "benchmark.log")
    if before != inventory() or code != bindings(config) or any((ROOT / "results").iterdir()):
        raise PermissionError("code, history or results changed during gate execution")
    names = positive_gates(config, logs, code, before)
    release = logs / "pre_release.json"
    exclusive(release, json_bytes({"result": "passed", "code": code, "history": before, "logs": names}))
    print(f"PRE-RELEASE EVIDENCE {digest(release)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-target", required=True, type=Path)
    run(parser.parse_args().pytest_target)
