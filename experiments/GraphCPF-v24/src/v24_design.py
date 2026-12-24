"""Implementation of the preregistered design. No labels or GPU imports at module load."""
import csv
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
BASE = REPO / "experiments/GraphCPF-v22-1"
CONFIG = ROOT / "configs"
CFG = json.loads((CONFIG / "plan.json").read_bytes())
DATASETS = CFG["phase_a"] + CFG["phase_b"]
REG = {d: json.loads((ROOT / "datasets" / d / "plan.json").read_bytes()) for d in DATASETS}
with (CONFIG / "grid.csv").open(newline="") as stream:
    GRID = list(csv.DictReader(stream))
PARENT = {"v221_approval.py": "ea246a508e83856f1cadf48a6d08d9a8ee031e3372274b93425b04c2985c3384",
          "v221_role.py": "89f9f1c10bba2e0e8a02882a29ce178b8246d3b079e887d752f509930acdb8e8"}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(file):
    need(file.resolve(strict=True) == file and file.is_file(), f"unexpected path {file}")
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def put(file, obj):
    data = encode(obj)
    with file.open("xb") as stream:
        stream.write(data)
    return digest(data)


def keys(cfg, grid):
    students = list(cfg["arms"]) + [row["grid_id"] for row in grid if not row["student_alias"]]
    policies = list(cfg["teacher_policies"]) + sorted(
        {row["policy_id"] for row in grid} - set(cfg["grid"]["policy_aliases"]))
    vectors = students + ["T00", "C00", "C01"] + ["T01:" + key for key in policies]
    return students, policies, vectors


def check_design(cfg, grid):
    plan = cfg["grid"]
    axes = plan["axes"]
    names = ["r", "epsilon", "rho", "c_empty", "lambda"]
    need(names == plan["order"] and cfg["primary_key"] == "S01" and cfg["reference_key"] == "S00"
         and cfg["K"] == 0 and cfg["domains"] == list(range(4))
         and cfg["seeds"] == list(range(3405, 3410)) and not plan["pruning"], "protocol")
    need(set(cfg["arms"]) == {f"S{i:02}" for i in range(29)}, "core roster")
    for i, (params, row) in enumerate(zip(itertools.product(*(axes[k] for k in names)),
                                          grid, strict=True)):
        g, p = f"G{i:03}", f"P{i//3:03}"
        need((row["grid_id"], row["policy_id"]) == (g, p)
             and tuple(float(row[k]) for k in names) == params
             and row["student_alias"] == plan["student_aliases"].get(g, ""), f"grid {i}")
        if row["student_alias"]:
            ref = dict(cfg["defaults"])
            if row["student_alias"] == "S20":
                ref["rho"] = 0
            need(row["student_alias"] == plan["policy_aliases"][p]
                 and tuple(ref[k] for k in names) == params, "wrong alias")
    stud, pol, pred = keys(cfg, grid)
    need((len(grid), len(set(stud)), len(set(pol)), len(set(pred)), len(pred))
         == (324, 351, 125, 479, 479), "full catalog")


def parent():
    """Reuse only the pinned TU parser, Landlock and external credential helpers."""
    for name, pin in PARENT.items():
        need(sha(BASE / "src" / name) == pin, name)
    sys.path.insert(0, str(BASE / "src"))
    import v221_approval as approval
    import v221_role as role
    for module in (approval, role):
        need(Path(module.__file__).resolve() == BASE / "src" / (module.__name__ + ".py"),
             "parser import")
    return approval, role


def snapshot():
    need(platform.system() == "Linux" and platform.machine() == "x86_64", "Linux x86_64 only")
    check_design(CFG, GRID)
    parent()
    files = {REPO / "scripts/experiment.py", BASE / "configs/plan.json",
             REPO / "docs/disrfm_baseline.md"}
    files.update(BASE / "src" / name for name in PARENT)
    for directory in ("src", "tests", "scripts", "configs", "docs"):
        files.update(p for p in (ROOT / directory).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and p.name != ".gitkeep")
    need(len(set(DATASETS)) == len(REG) == 6, "unit roster")
    for name, r in REG.items():
        files.add(ROOT / "datasets" / name / "plan.json")
        need(r["dataset"] == name and r["primary_key"] == "S01" and r["K"] == 0
             and r["runner"] == "scripts/pipeline.sh" and r["domains"] == 4
             and r["units"] == 60 and r["outputs_per_unit"] == 479 and r["seeds"] == CFG["seeds"]
             and r["wave"] == ("A" if name in CFG["phase_a"] else "B"), "registration")
        for key, pin in r["pins"].items():
            file = REPO / key
            need(file.is_relative_to(REPO) and sha(file) == pin, f"pin mismatch {key}")
            files.add(file)
    manifest = {}
    for p in sorted(files):
        manifest[p.relative_to(REPO).as_posix()] = sha(p)
        # The pre-existing published reference table can be checked out as CRLF
        # on Windows. Hash its exact bytes, do not rewrite the historical file.
        if p != REPO / "docs/disrfm_baseline.md":
            need(p.suffix == ".npy" or b"\r" not in p.read_bytes(), f"expected LF: {p}")
    versions = {pkg: importlib.metadata.version(pkg)
                for pkg in ("torch", "numpy", "scipy", "scikit-learn")}
    versions["python"] = platform.python_version()
    return dict(files=manifest, versions=versions, snapshot=digest(encode(manifest)),
                datasets=DATASETS, primary_key="S01")
