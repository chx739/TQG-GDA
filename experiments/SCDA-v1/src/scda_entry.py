"""Trusted stdlib launcher. Sealed scoring imports checked source bytes."""
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCE_STAGES = ("blind-source", "train-source")
BLIND_STAGES = ("blind", *SOURCE_STAGES)
RAW_FIELDS = ("A", "edge_labels", "graph_indicator", "node_labels")


def index_assets(repo, plan):
    return [repo / "data" / f"idx_Mutagenicity_{i}.npy" for i in plan["domains"]]


def raw_asset(plan, field):
    return Path(plan["raw"]) / f"Mutagenicity_{field}.txt"


def data_assets(repo, plan):
    return {*index_assets(repo, plan), *(raw_asset(plan, field) for field in RAW_FIELDS)}


def code_paths(root):
    paths = [root / path for path in (
        ".gitignore", "scripts/run.sh", "docs/IDEA.md", "docs/EXPERIMENT_DESIGN.md", "configs/plan.json", "tests/test_scda.py",
    )]
    return paths + sorted((root / "src").glob("*.py"))


def code_bytes(root):
    return {str(path.relative_to(root)): regular_file(path).read_bytes() for path in code_paths(root)}


def regular_file(path):
    if not path.is_file() or path.resolve() != path.absolute():
        raise ValueError(f"expected a regular non-symlink file at {path}")
    return path


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def code_digest(hashes):
    return hash_bytes(json.dumps(hashes, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def checked_code(root, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected the external lowercase BLIND FREEZE SHA-256")
    manifest = regular_file(root / "reports/blind_manifest.json").read_bytes()
    if hash_bytes(manifest) != digest:
        raise ValueError("blind manifest SHA-256 mismatch")
    source = code_bytes(root)
    if {p: hash_bytes(content) for p, content in source.items()} != json.loads(manifest)["code"]:
        raise ValueError("SCDA code SHA-256 mismatch")
    return source


class SourceLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, root, files, stage):
        self.modules = {Path(path).stem: (str(root / path), value) for path, value in files.items()
                        if Path(path).parent.name == "src" and path != "src/scda_entry.py"
                        and (path != "src/scda_label_io.py" or stage not in BLIND_STAGES)}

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


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare-source", help="materialize one private formal source-label shard")
    prepare.add_argument("--source", required=True, type=int)
    blind = commands.add_parser("blind", help="freeze all unlabeled candidates and predictions")
    blind.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    for stage in SOURCE_STAGES:
        worker = commands.add_parser(stage)
        worker.add_argument("--source", required=True, type=int)
        worker.add_argument("--stage-dir", required=True, type=Path)
        worker.add_argument("--code-sha256", required=True)
        worker.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        worker.add_argument("--wait-for-coordinator", action="store_true")
        if stage == "blind-source":
            worker.add_argument("--variance-only", action="store_true")
    for stage in ("score", "verify"):
        commands.add_parser(stage).add_argument("--blind-sha256", required=True)
    args = parser.parse_args()
    try:
        files = (checked_code(ROOT, args.blind_sha256) if args.stage in ("score", "verify")
                 else code_bytes(ROOT))
        hashes = {path: hash_bytes(content) for path, content in files.items()}
        if args.stage in SOURCE_STAGES and code_digest(hashes) != args.code_sha256:
            raise ValueError("source worker code differs from the blind coordinator")
        sys.modules["scda_entry"] = sys.modules[__name__]
        sys.meta_path.insert(0, SourceLoader(ROOT, files, args.stage))
        if args.stage in BLIND_STAGES:
            from scda_protection import blind_session, configure_runtime, isolate_source

            plan = json.loads(files["configs/plan.json"])
            if args.stage == "blind":
                with blind_session(ROOT, args, files, plan, code_digest(hashes)) as work:
                    from scda_pipeline import run

                    run(ROOT, args, hashes, work)
                return
            if args.wait_for_coordinator and sys.stdin.buffer.read(1) != b"1":
                return
            args.stage_dir = args.stage_dir.resolve(strict=True)
            if args.stage_dir.parent != ROOT / "results" or not args.stage_dir.name.startswith(".blind-"):
                raise ValueError("invalid blind staging directory")
            isolate_source(ROOT, args.stage_dir, args.source, files, plan)
            with TemporaryDirectory(prefix=".runtime-", dir=args.stage_dir / f"M{args.source}") as temporary:
                configure_runtime(temporary)
                from scda_pipeline import run

                run(ROOT, args, hashes)
            return
        from scda_pipeline import run
        run(ROOT, args, hashes)
    except (ArithmeticError, OSError, ValueError) as err:
        parser.exit(1, f"SCDA {args.stage}: {err}\n")


if __name__ == "__main__":
    main()
