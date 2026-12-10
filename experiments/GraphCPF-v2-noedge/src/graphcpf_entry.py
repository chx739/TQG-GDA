"""Trusted stdlib entry point. Scoring imports code from the verified byte snapshot."""
import argparse
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCE_STAGES = ("blind-source",)
BLIND_STAGES = ("blind", *SOURCE_STAGES)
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
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def code_bytes(root):
    files = [root / path for path in (
        ".gitignore", "scripts/run.sh", "scripts/formal.sh", "docs/EXPERIMENT_DESIGN.md",
        "configs/plan.json", "reports/gate_record.json",
    )] + sorted((root / "src").glob("*.py")) + sorted((root / "tests").glob("test_*.py"))
    return {str(path.relative_to(root)): regular_file(path).read_bytes() for path in files}


def checked_code(root, digest):
    if not SHA256.fullmatch(digest):
        raise ValueError("expected an external lowercase BLIND FREEZE SHA-256")
    manifest = regular_file(root / "reports/blind_manifest.json").read_bytes()
    if hash_bytes(manifest) != digest:
        raise ValueError("blind manifest SHA-256 mismatch")
    files = code_bytes(root)
    if {path: hash_bytes(value) for path, value in files.items()} != json.loads(manifest)["code"]:
        raise ValueError("GraphCPF code SHA-256 mismatch")
    return files


class SnapshotLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, root, files, stage):
        self.modules = {
            Path(path).stem: (str(root / path), value) for path, value in files.items()
            if Path(path).parent == Path("src") and path != "src/graphcpf_entry.py"
            and (path != "src/graphcpf_label_io.py" or stage not in BLIND_STAGES)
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


def parse_plan(root, content):
    plan = json.loads(content)
    if (plan["schema"] != 1 or plan["domains"] != [0, 1, 2, 3]
            or not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"])
            or any(type(seed) is not int or seed < 0 for seed in plan["seeds"])
            or not Path(plan["raw"]).is_absolute() or plan["graph_count"] < 1):
        raise ValueError("invalid experiment plan or grid")
    if set(plan["pins"]) != set(data_assets(root.parents[1], plan)) or any(
        not SHA256.fullmatch(pin) for pin in plan["pins"].values()
    ) or any(not SHA256.fullmatch(plan[key])
             for key in ("v1_blind_sha256", "v2_blind_sha256", "v2_diagnostic_sha256")):
        raise ValueError("invalid unlabeled or historical pins")
    for vocab in (*node_vocabularies(plan), *plan["edge_categories"]):
        if not vocab or any(type(value) is not int for value in vocab) or len(vocab) != len(set(vocab)):
            raise ValueError("invalid fixed discrete vocabulary")
    pilot = [tuple(direction) for direction in plan["pilot_directions"]]
    if len(set(pilot)) != len(pilot) or any(s not in plan["domains"] or t not in plan["domains"] or s == t
                                           for s, t in pilot):
        raise ValueError("invalid no-edge pilot directions")
    settings = plan["graphcpf"]
    if ((settings["optimizer"], settings["scheduler"]) != ("AdamW", "cosine")
            or min(settings[key] for key in ("d", "K", "R", "epochs", "batch_size", "a_mu_max_iter",
                                             "no_edge_hidden_dim", "bootstrap_replicates")) < 1
            or not 0 < settings["lr_min"] <= settings["lr"] or not 0 < settings["kmeans_max_iter"] <= 50
            or min(settings[key] for key in ("tau_min", "sigma_min", "a_mu_C")) <= 0
            or min(settings["lambda_cond"], settings["weight_decay"]) < 0):
        raise ValueError("invalid GraphCPF-v2 settings")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("preflight")
    commands.add_parser("prepare-source").add_argument("--source", required=True, type=int)
    commands.add_parser("blind").add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    worker = commands.add_parser("blind-source")
    worker.add_argument("--source", required=True, type=int)
    worker.add_argument("--stage-dir", required=True, type=Path)
    worker.add_argument("--code-sha256", required=True)
    worker.add_argument("--device", required=True, choices=("cpu", "cuda"))
    worker.add_argument("--wait-for-coordinator", action="store_true", required=True)
    for stage in ("score", "verify"):
        commands.add_parser(stage).add_argument("--blind-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.stage in SOURCE_STAGES and sys.stdin.buffer.read(1) != b"1":
            return
        files = (checked_code(ROOT, args.blind_sha256) if args.stage in ("score", "verify") else code_bytes(ROOT))
        hashes = {path: hash_bytes(content) for path, content in files.items()}
        digest = hash_bytes(json_bytes(hashes))
        if args.stage in SOURCE_STAGES and digest != args.code_sha256:
            raise ValueError("source worker code differs from the coordinator")
        plan = parse_plan(ROOT, files["configs/plan.json"])
        sys.modules["graphcpf_entry"] = sys.modules[__name__]
        sys.meta_path.insert(0, SnapshotLoader(ROOT, files, args.stage))
        if args.stage == "blind":
            from graphcpf_pipeline import blind, reports_directory
            from graphcpf_protection import blind_session

            reports_directory(ROOT)
            with blind_session(ROOT, args.device, files, plan, digest) as session:
                blind(ROOT, plan, hashes, *session)
        elif args.stage in SOURCE_STAGES:
            from graphcpf_protection import configure_runtime, isolate_source

            args.stage_dir = args.stage_dir.resolve(strict=True)
            if args.stage_dir.parent != ROOT / "results" or not args.stage_dir.name.startswith(".blind-"):
                raise ValueError("invalid blind staging directory")
            isolate_source(ROOT, args.stage_dir, args.source, files, plan)
            own_stage = args.stage_dir / f"M{args.source}"
            with TemporaryDirectory(prefix=".runtime-", dir=own_stage) as temporary:
                configure_runtime(temporary)
                from graphcpf_blind import run_worker

                run_worker(ROOT, own_stage, args, plan)
        else:
            from graphcpf_pipeline import preflight, prepare_source, score_or_verify

            gate_bytes = files["reports/gate_record.json"]
            if args.stage == "preflight":
                preflight(ROOT, plan, gate_bytes)
            elif args.stage == "prepare-source":
                prepare_source(ROOT, plan, args.source, gate_bytes)
            else:
                score_or_verify(ROOT, plan, hashes, args.blind_sha256, args.stage == "verify", gate_bytes)
    except (ArithmeticError, OSError, RuntimeError, ValueError, KeyError) as err:
        parser.exit(1, f"GraphCPF-v2-noedge {args.stage}: {err}\n")


if __name__ == "__main__":
    main()
