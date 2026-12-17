"""The acceptance driver supplies the measured CUDA policy when running the GPU pair."""

import sys, os, subprocess, json, shutil
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
ID = os.environ.get("GRAPHCPF_DATASET", "Mutagenicity")


def invoke(action, folder, *args, fail=False):
    p = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/pipeline.sh"),
            action,
            "--digest-dir",
            str(folder),
            *map(str, args),
        ],
        capture_output=True,
        text=True,
    )
    print(p.args, p.stdout, p.stderr, flush=True)
    if fail:
        assert p.returncode != 0 and "validated before evaluation" not in p.stdout
    else:
        log = folder.with_suffix(".log")
        if log.exists():
            print(log.read_text()[-4000:], flush=True)
        p.check_returncode()


def test_cpu_closure_flip_and_reject(tmp_path):
    base = tmp_path / "cpu"
    invoke("fixture", base)
    invoke("recheck", base)
    other = tmp_path / "flipped"
    invoke("fixture", other, "--flip", 1)
    invoke("compare", base, "--other", other, "--flip", 1)
    # Modify only copies of synthetic evidence. The sealed original stays untouched.
    reports = Path("fixture") / "reports" / ID
    work = Path("fixture") / "results" / ID / base.name
    for j, rel in enumerate(
        [
            reports / "REPORT.md",
            work / "pred-0-1-0-Main" / "data",
            Path("source/receipt"),
            reports / "diagnostic_summary.json",
        ]
    ):
        copy = tmp_path / f"bad{j}" / base.name
        copy.parent.mkdir()
        shutil.copytree(base, copy)
        with (copy / rel).open("ab") as f:
            f.write(b"x")
        invoke("recheck", copy, fail=True)
