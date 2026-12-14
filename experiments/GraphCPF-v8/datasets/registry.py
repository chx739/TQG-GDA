"""Bind the frozen modules once, before importing the numerical and workflow layers."""

import os
import sys
from pathlib import Path
from io import BytesIO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import common as c
from common import ROOT, REPO, require, regular, digest, read, sha, encode, np, torch

ID = os.environ["GRAPHCPF_DATASET"]
require(ID in ("NCI1", "PROTEINS"))
NCI = ID == "NCI1"
PREFIX = ID[0]
PLAN = HERE / ID / "plan.json"
require(str(PLAN) == os.environ["GRAPHCPF_PLAN"])
P = read(PLAN)
RUN = read(PLAN.with_name("runtime.json"))
require(P["dataset"] == RUN["dataset"] == ID and P["status"] == "ready")
P["settings"]["schema"] = P["transport"]
P["graph_count"] = sum(P["domain_counts"])
P["counts"] = P["domain_counts"]
P["assets"] = P.get("archive", {}).get("files", {})
P.update({k: c.P[k] for k in ("devices", "cards", "lp_max", "versions")})
RAW = Path(P["raw"]) / (ID + "_graph_labels.txt")
WORK = Path(P["archive"]["work"]) if NCI else HERE
INPUTS = {REPO / k: v for k, v in P["pins"].items() if k.startswith("data/")}
INPUTS.update({Path(P["raw"]) / k: v for k, v in P["raw_sha256"].items()})
PUBLIC = {REPO / k: v for k, v in P["pins"].items() if not k.startswith("data/")}
for path, h in PUBLIC.items():
    require(digest(path) == h, str(path))

original_snapshot = c.snapshot


def snapshot():
    code = original_snapshot()
    require(
        sha(encode(code)) == "d5fc0675a8e60671364f9e366685de878722871b92bd409e7559ceb9527ef793", "frozen V8"
    )
    files = [
        HERE / "EXPERIMENT_DESIGN.md",
        HERE / "NCI1/plan.json",
        HERE / "PROTEINS/plan.json",
        PLAN.with_name("runtime.json"),
    ]
    files.extend(p for p in HERE.rglob("*") if p.suffix in (".py", ".sh"))
    # The plan and original configs/plan.json transitively pin all repository-external-to-method files.
    for path, h in (PUBLIC | c.HISTORY).items():
        require(digest(path) == h, str(path))
    return code | {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def assets():
    out = INPUTS.copy()
    if NCI:
        out[REPO / P["archive"]["manifest"]] = P["archive"]["sha256"]
        out.update({WORK / k: v for k, v in P["assets"].items()})
    return out


def unit(i, s, t):
    return f"{i}-{PREFIX}{s}-{PREFIX}{t}"


def source_key(i, s):
    return f"source/N{s}/seed{i}.pt"


def old_key(i, s, t):
    return f"blind/N{s}/{unit(i,s,t)}.json"


def index_path(s):
    require(type(s) is int and s in c.D)
    return REPO / f"data/idx_{ID}_{s}.npy"


def index(s):
    p = index_path(s)
    b = regular(p).read_bytes()
    require(sha(b) == INPUTS[p], "index digest")
    a = np.load(BytesIO(b), allow_pickle=False)
    require(a.dtype.kind in "iu" and a.shape == (P["counts"][s],))
    return a.tolist()


def verify_files(mapping):
    for p, h in mapping.items():
        require(digest(p) == h, str(p))


def benchmarks():
    table = P["reference"].split()[-1]
    lines = (
        (REPO / "docs/disrfm_baseline.md")
        .read_text()
        .split("## Table " + table + "：")[1]
        .split("## Table")[0]
        .splitlines()
    )
    cols = lambda row: [v.strip() for v in row.strip("|").split("|")]
    directions = next(cols(line)[1:13] for line in lines if line.startswith("| Methods "))
    require(set(directions) == {unit(0, s, t)[2:].replace("-", "->") for s, t in c.DIRS})
    rows = {cols(line)[0]: cols(line)[1:13] for line in lines if line.startswith("| DisRFM-")}
    require(set(rows) == {"DisRFM-" + x for x in "EHS"})
    return {
        d.replace(PREFIX, "M"): {k: {"mean_pct": float(v[j].split("±")[0])} for k, v in rows.items()}
        for j, d in enumerate(directions)
    }


# V8 uses module-level configuration. Only the current interpreter is bound.
c.SPEC["disrfm_table22"] = {"directions": benchmarks()}
c.P = P
c.PLAN = PLAN
c.RAW = RAW
c.V6 = WORK
c.INPUTS = {str(p): p for p in INPUTS}
c.unit = unit
c.assets = assets
c.snapshot = snapshot
