"""Command-line dispatch and immutable Python source snapshots."""
import argparse
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW_FIELDS = ("A", "edge_labels", "graph_indicator", "node_labels")
SHA256 = re.compile(r"[a-f0-9]{64}")


def raw_asset(plan, field):
    return Path(plan["raw"]) / f"Mutagenicity_{field}.txt"


def data_assets(repo, plan):
    return {
        **{f"data/idx_Mutagenicity_{d}.npy": repo / "data" / f"idx_Mutagenicity_{d}.npy" for d in plan["domains"]},
        **{raw_asset(plan, field).name: raw_asset(plan, field) for field in RAW_FIELDS},
    }


def regular_file(path):
    if not path.is_file() or path.resolve() != path.absolute():
        raise ValueError(f"expected a regular non-symlink file at {path}")
    return path


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def code_bytes(root):
    paths = [root / name for name in (
        ".gitignore", "scripts/run.sh", "scripts/formal.sh", "docs/EXPERIMENT_DESIGN.md",
        "docs/GraphCPF_v4_Design_CN.md", "configs/plan.json"
    )] + sorted((root / "src").glob("*.py")) + sorted((root / "tests").glob("test_*.py"))
    return {str(path.relative_to(root)): regular_file(path).read_bytes() for path in paths}


def anchored(path, digest):
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError(f"expected an external SHA-256 for {path.name}")
    content = regular_file(path).read_bytes()
    if hash_bytes(content) != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return content


class SnapshotLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, root, files):
        self.modules = {
            Path(path).stem: (str(root / path), data) for path, data in files.items()
            if Path(path).parent == Path("src") and Path(path).stem != "graphcpf_entry"
        }

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return importlib.util.spec_from_loader(fullname, self, origin=self.modules[fullname][0])
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        filename, content = self.modules[module.__name__]
        module.__file__ = filename
        exec(compile(content, filename, "exec"), module.__dict__)


def node_vocabularies(plan):
    values = plan["node_categories"]
    return [values] if values and isinstance(values[0], int) else values


def parse_plan(content):
    plan = json.loads(content)
    if (plan["schema"] != 1 or plan["domains"] != [0, 1, 2, 3]
            or plan["seeds"] != [0, 1, 2]
            or plan["gpu_by_source"] != {str(d): d for d in plan["domains"]}
            or not Path(plan["raw"]).is_absolute() or plan["graph_count"] < 1
            or set(plan["pins"]) != set(data_assets(ROOT.parents[1], plan))
            or not all(SHA256.fullmatch(pin) for pin in plan["pins"].values())
            or plan["tau"] != [.001, .01, .1]):
        raise ValueError("invalid plan, pins or GPU source mapping")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    commands.add_parser("_validate").add_argument("--graphs", action="store_true")
    for name in ("prepare-source", "prepare-graphs"):
        preparation = commands.add_parser(name)
        preparation.add_argument("--source", type=int, required=True)
        if name == "prepare-source":
            preparation.add_argument("--approved", action="store_true")
    for name in ("blind", "calibrate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
        if name == "blind":
            cmd.add_argument("--approved", action="store_true")
            cmd.add_argument("--serial", action="store_true")
        else:
            cmd.add_argument("--check", action="store_true")
    for name in ("score", "verify"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--blind-sha256", required=True)
        cmd.add_argument("--approved", action="store_true")
    cmd = commands.add_parser("_worker")
    cmd.add_argument("--source", required=True, type=int)
    cmd.add_argument("--workspace", required=True, type=Path)
    cmd.add_argument("--device", required=True, choices=("cpu", "cuda"))
    cmd.add_argument("--code-sha256", required=True)
    args = parser.parse_args()
    try:
        job = None
        if args.command == "_worker":
            message = sys.stdin.buffer.readline()
            if not message:
                return
            job = json.loads(message)
        files = code_bytes(ROOT)
        hashes = {name: hash_bytes(data) for name, data in files.items()}
        if job is not None and hash_bytes(json_bytes(hashes)) != args.code_sha256:
            raise ValueError("worker code differs from its coordinator")
        if args.command in ("score", "verify"):
            seal = anchored(ROOT / "reports/blind_manifest.json", args.blind_sha256)
            if json.loads(seal)["code"] != hashes:
                raise ValueError("sealed code SHA-256 mismatch")
        plan = parse_plan(files["configs/plan.json"])
        sys.modules["graphcpf_entry"] = sys.modules[__name__]
        sys.meta_path.insert(0, SnapshotLoader(ROOT, files))
        from graphcpf_pipeline import dispatch

        dispatch(ROOT, plan, hashes, args, job)
    except (ArithmeticError, OSError, RuntimeError, ValueError, KeyError) as err:
        parser.exit(1, f"GraphCPF-v4 {args.command}: {err}\n")


if __name__ == "__main__":
    main()
