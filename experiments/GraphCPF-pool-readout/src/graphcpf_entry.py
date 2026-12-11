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
    paths = [root / name for name in (".gitignore", "docs/EXPERIMENT_DESIGN.md", "configs/plan.json")]
    for folder, pattern in (("scripts", "*.sh"), ("src", "*.py"), ("tests", "test_*.py")):
        paths.extend(sorted((root / folder).glob(pattern)))
    return {str(path.relative_to(root)): regular_file(path).read_bytes() for path in paths}


def anchored(path, digest):
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError(f"expected an external SHA-256 for {path.name}")
    content = regular_file(path).read_bytes()
    if hash_bytes(content) != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return content

class SnapshotLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, files):
        self.modules = {Path(p).stem: (str(ROOT / p), content) for p, content in files.items()
                        if Path(p).parent == Path("src") and Path(p).stem != "graphcpf_entry"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return importlib.util.spec_from_loader(fullname, self, origin=self.modules[fullname][0])
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name, data = self.modules[module.__name__]
        module.__file__ = name
        exec(compile(data, name, "exec"), module.__dict__)


def trusted_score_import(args):
    folder = (args.work if args.synthetic else ROOT) / "reports"
    snap = code_bytes(ROOT)
    for name, digest in (("blind", args.blind_sha256), ("stage1a", args.stage1a_sha256)):
        if regular_file(args.receipt_dir / f"{name}.sha256").read_text().strip() != digest:
            raise ValueError("external receipt digest mismatch")
    manifest = json.loads(anchored(folder / "stage1b/blind_manifest.json", args.blind_sha256))
    lock = json.loads(anchored(folder / "stage1a/cv_lock.json", args.stage1a_sha256))
    if (manifest["stage1a_sha256"] != args.stage1a_sha256 or lock["plans"] != manifest["code"]
            or manifest["code"] != {p: hash_bytes(b) for p, b in snap.items()}):
        raise ValueError("preregistered code snapshot or Stage 1A lock does not match blind seal")
    sys.meta_path.insert(0, SnapshotLoader(snap))


def node_vocabularies(plan):
    values = plan["node_categories"]
    return [values] if values and isinstance(values[0], int) else values



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "_preflight_worker"):
        command = commands.add_parser(name)
        command.add_argument("--mode", choices=("replay", "benchmark", "baseline", "calibrate"), default="replay")
        command.add_argument("--output", type=Path, default=ROOT / "reports/preapproval")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name.startswith("_"):
            command.add_argument("--source", type=int, required=True)
    commands.add_parser("make-synthetic").add_argument("--destination", type=Path, required=True)
    flow_steps = ("prepare", "blind", "score", "verify", "_inventory", "_coordinator",
                  "_source_worker", "_prepare_graphs", "_prepare_source", "_prepare_targets")
    for name in flow_steps:
        command = commands.add_parser(name)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--receipt-dir", type=Path, required=True)
        mode = command.add_mutually_exclusive_group(required=True)
        mode.add_argument("--synthetic", action="store_true")
        mode.add_argument("--approved", action="store_true")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--serial", action="store_true")
        if name in ("score", "verify"):
            command.add_argument("--blind-sha256", required=True)
            command.add_argument("--stage1a-sha256", required=True)
        if name in ("_prepare_source", "_source_worker"):
            command.add_argument("--source", type=int, choices=range(4), required=True)
        if name == "_source_worker":
            command.add_argument("--phase", choices=("half", "temperature", "checkpoints", "blind", "moments"), required=True)
    args = parser.parse_args()
    plan = json.loads((ROOT / "configs/plan.json").read_text())
    pin_pattern = r"`(GraphCPF-[^`]+?\.json)`：`([0-9a-f]{64})`"
    registered = dict(re.findall(pin_pattern, (ROOT / "docs/EXPERIMENT_DESIGN.md").read_text()))
    if registered != plan["historical_pins"] or len(registered) != 12:
        parser.error("historical report pins must match the preregistration")
    if args.command == "make-synthetic":
        from pool_fixture import create
        destination = args.destination.resolve()
        if destination.is_relative_to(ROOT.parents[1]):
            parser.error("synthetic fixtures must be in private temporary storage")
        create(destination, plan)
        return
    if args.command not in flow_steps:
        from pool_heads import validate_numerics
        validate_numerics(plan)
        from pool_preflight import run, worker
        if args.command == "preflight":
            run(ROOT, args)
        else:
            worker(ROOT, plan, args)
        return

    args.work, args.receipt_dir = args.work.resolve(), args.receipt_dir.resolve()
    if (args.receipt_dir.is_relative_to(ROOT.parents[1]) or args.receipt_dir.is_relative_to(args.work)
            or args.work.is_relative_to(args.receipt_dir)):
        parser.error("receipt directory must be separate and outside the Git checkout")
    if args.synthetic:
        fixture = args.work.parent / "fixture"
        if fixture.is_relative_to(ROOT.parents[1]):
            parser.error("synthetic runs must be in private temporary storage")
        plan = json.loads(regular_file(fixture / "plan.json").read_bytes())
        if plan.get("synthetic") is not True or plan["fixture"] != str(fixture) or plan["raw"] != str(fixture / "raw"):
            parser.error("invalid synthetic fixture")
    else:
        if args.serial or args.device != "cuda" or not args.work.is_relative_to(ROOT / "results"):
            parser.error("approved runs use four GPUs and a run folder in this experiment results directory")
        if args.command in ("prepare", "blind"):
            evidence = ROOT / "reports/preapproval"
            replay = json.loads((evidence / "historical_replay.json").read_bytes())
            bench = json.loads((evidence / "benchmark.json").read_bytes())
            if (replay["units"] != 36 or not all(v < 1e-6 for v in replay["max_error_by_arm"].values())
                    or bench["sources"][0]["result"]["fixed_limits"] != plan["numerics"]):
                parser.error("approval requires the passing pinned preflight evidence")

    if args.command in ("score", "verify"):
        trusted_score_import(args)
    from pool_heads import validate_numerics
    validate_numerics(plan)
    import pool_flow as flow
    execute = {"prepare": flow.prepare, "blind": flow.run_blind, "score": flow.score_or_verify,
               "verify": flow.score_or_verify, "_coordinator": flow.coordinator,
               "_prepare_graphs": flow.prepare_graphs}
    if args.command == "_source_worker":
        flow.worker(ROOT, plan, args, json.load(sys.stdin))
    elif args.command == "_inventory":
        sys.stdout.buffer.write(json_bytes(flow.history_meta(ROOT, plan)))
    elif args.command == "_prepare_source":
        sys.stdout.buffer.write(json_bytes(flow.prepare_source(ROOT, plan, args)))
    elif args.command == "_prepare_targets":
        flow.prepare_targets(ROOT, plan, args, json.load(sys.stdin))
    else:
        execute[args.command](ROOT, plan, args)


if __name__ == "__main__":
    sys.modules["graphcpf_entry"] = sys.modules[__name__]
    main()
