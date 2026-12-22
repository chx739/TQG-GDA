"""Dataset selection and handoff. Scoring and isolation belong to the reviewed runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")
SHA = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(root, name):
    path = root / name
    require(not Path(name).is_absolute() and path.resolve().is_relative_to(root)
            and path.resolve() == path, f"invalid path: {name}")
    return path


def registration(root, name):
    require(NAME.fullmatch(name), f"invalid dataset: {name}")
    path = local(root, f"datasets/{name}/plan.json")
    plan = read(path)
    require(plan["dataset"] == name and plan["status"] in ("ready", "planned", "sealed"), path)
    seeds = plan["seeds"]
    require(plan["K"] == 0 and plan["domains"] == 4 and seeds and len(set(seeds)) == len(seeds)
            and plan["units"] == 12 * len(seeds) and plan["outputs_per_unit"] > 0, path)
    if plan["status"] != "planned":
        require(plan["pins"] and local(root, plan["runner"]).is_file(), f"{name}: missing pins or runner")
    for key, expected in plan["pins"].items():
        require(SHA.fullmatch(expected) and digest(local(REPO, key)) == expected, f"pin: {key}")
    return plan


def check_archive(root, plan, record):
    """Check the published record without opening labels or claiming a re-score."""
    name = plan["dataset"]
    if root.name == "GraphCPF-v22-1":
        import runpy
        module = runpy.run_path(str(local(root, "src/v221_archive.py")))
        module["check_archive"](root, plan, record)
    reports = local(root, record["reports"])
    blind = record["blind_sha256"]
    require(digest(reports / "blind_manifest.json") == blind, f"{name}: blind manifest")
    require(digest(reports / "diagnostic_manifest.json") == record["diagnostic_sha256"],
            f"{name}: diagnostic manifest")
    snapshot = read(reports / "blind_manifest.json").get("run", {}).get("snapshot")
    if isinstance(snapshot, dict):
        raw = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(raw).hexdigest() == record["snapshot"], f"{name}: snapshot digest")
        for path, expected in snapshot.items():
            require(digest(local(root, path)) == expected, f"{name}: snapshot {path}")
    scores = read(reports / "diagnostic_manifest.json")
    units = plan["units"]
    count = units * plan["outputs_per_unit"]
    require(scores["blind_sha256"] == blind and scores["units"] == units
            and scores["predictions"] == count, f"{name}: score identity or coverage")
    require({"REPORT.md", "results_aggregate.json"} <= scores["files"].keys(), "score files")
    for key, expected in scores["files"].items():
        require(digest(local(reports, key)) == expected, f"{name}: {key}")
    for key, expected in record["files"].items():
        require(digest(local(root, key)) == expected, f"{name}: {key}")
    markers(local(root, record["log"]).read_text(), blind, units, count)


def markers(log, blind, units, count):
    lines = log.splitlines()
    tail = f"{blind} units={units} predictions={count}"
    expected = [f"BLIND FREEZE {blind}", f"SCORED {tail}", f"INDEPENDENT VERIFY {tail} rescored=True"]
    require(sum(line.startswith("SOURCE READY ") for line in lines) == 1 and expected[0] in lines
            and next(i for i, line in enumerate(lines) if line.startswith("SOURCE READY ")) < lines.index(expected[0]),
            "expected one source barrier before blind freeze")
    require([s for s in lines if s.startswith(("BLIND FREEZE ", "SCORED ", "INDEPENDENT VERIFY "))]
            == expected, "missing, inconsistent or duplicate milestones")


def prepare(root, plan, action, review):
    name = plan["dataset"]
    require(plan["status"] != "planned", f"{name}: planned only")
    runner = local(root, plan["runner"])
    if action == "preflight":
        return ["bash", str(runner), action]
    lock = review[name]
    receipt = Path(lock["digest_dir"])
    require(receipt.is_absolute() and receipt.resolve() == receipt and not receipt.is_relative_to(REPO),
            f"{name}: receipt must be outside repository")
    require(SHA.fullmatch(lock["snapshot"]), f"{name}: expected reviewed snapshot")
    args = ["--snapshot", lock["snapshot"], "--digest-dir", str(receipt)]
    if action == "formal":
        require(receipt.parent.is_dir() and not receipt.exists(), f"{name}: receipt must be new")
        for f in [f"logs/{name}/run.log", f"reports/{name}/blind_manifest.json",
                  f"reports/{name}/diagnostic_manifest.json"]:
            require(not local(root, f).exists(), f"{name}: preserve {f}")
        return ["bash", str(runner), "automatic", *args]
    require(receipt.is_dir() and SHA.fullmatch(lock["blind_sha256"]), f"{name}: verify inputs")
    return ["bash", str(runner), "verify", *args, "--blind-sha256", lock["blind_sha256"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method")
    p.add_argument("action", choices=["list", "check", "preflight", "formal", "verify"])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dataset")
    group.add_argument("--datasets")
    group.add_argument("--all", action="store_true")
    p.add_argument("--review", type=Path, help="external JSON keyed by dataset")
    args = p.parse_args()
    require(NAME.fullmatch(args.method), "invalid method")
    root = local(REPO, f"experiments/{args.method}")
    require(root.is_dir(), root)
    if args.all or (args.action == "list" and not (args.dataset or args.datasets)):
        names = sorted(path.parent.name for path in (root / "datasets").glob("*/plan.json"))
    elif args.dataset or args.datasets:
        names = [args.dataset] if args.dataset else args.datasets.split(",")
    else:
        p.error("select --dataset ID, --datasets ID,ID or --all")
    require(len(set(names)) == len(names), "duplicate dataset")
    if args.action != "list":
        require(names, "no registered datasets")
    review = {}
    if args.action in ("formal", "verify"):
        require(args.review and args.review.is_absolute() and not args.review.resolve().is_relative_to(REPO), "external --review required")
        review = read(args.review)
    jobs = []
    for name in names:
        plan = registration(root, name)
        archive = local(root, f"reports/{name}/archive.json")
        require(plan["status"] != "sealed" or archive.is_file(), f"{name}: missing archive")
        archived = archive.exists()
        if archived and args.method == "GraphCPF-v22-1":
            record = read(archive)
            check_archive(root, plan, record)
        state = "sealed" if archived else plan["status"]
        print(name, plan["task"], state, flush=True)
        if args.action == "list":
            continue
        if archived:
            if args.method != "GraphCPF-v22-1":
                record = read(archive)
                check_archive(root, plan, record)
            if args.action == "formal":
                require(args.all, f"{name}: already sealed")
                print(name, "preserving sealed output")
                continue
            if args.action == "verify":
                require(all(review[name][k] == record[k] for k in ("blind_sha256", "snapshot")),
                        f"{name}: wrong blind digest or snapshot")
        if args.action == "check":
            continue
        jobs.append((name, plan, prepare(root, plan, args.action, review)))
    if args.action in ("formal", "verify"):
        require(len({review[n]["digest_dir"] for n, _, _ in jobs}) == len(jobs), "shared receipt path")
    if args.action == "formal":
        require(jobs, "nothing new to run")
    os.umask(0o077)
    for name, plan, command in jobs:
        env = dict(os.environ, GRAPHCPF_DATASET=name, GRAPHCPF_PLAN=str(root / "datasets" / name / "plan.json"),
                   PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        if args.action == "verify":
            result = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE, text=True)
            print(result.stdout, end="")
            result.check_returncode()
            expected = (f"INDEPENDENT VERIFY {review[name]['blind_sha256']} units={plan['units']} "
                        f"predictions={plan['units'] * plan['outputs_per_unit']} rescored=True")
            require(result.stdout.splitlines().count(expected) == 1, f"{name}: verify milestone")
        else:
            subprocess.run(command, cwd=root, env=env, check=True)
        if args.action == "formal":
            log = (root / "logs" / name / "run.log").read_text()
            blind = digest(root / "reports" / name / "blind_manifest.json")
            markers(log, blind, plan["units"], plan["units"] * plan["outputs_per_unit"])


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"experiment: {exc}")
