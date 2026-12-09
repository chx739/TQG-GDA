"""Verify v1 seals and enforce source-scoped Landlock allowlists."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# A script invocation without -B must still leave the v1 tree untouched.
sys.dont_write_bytecode = True
sys.path.insert(1, str(ROOT.parent / "GraphCPF-v1/src"))

from graphcpf_entry import SHA256, data_assets, parse_plan, raw_asset, regular_file
from graphcpf_pipeline import check_seal
from graphcpf_protection import allow_reads, check_denied, require_shard, runtime_paths
from graphcpf_storage import sha256_file


@dataclass(frozen=True)
class DiagnosticPlan:
    root: Path
    v1: Path
    config: dict
    plan: dict
    manifest: dict
    manifest_bytes: bytes
    plan_path: Path
    manifest_path: Path
    config_sha256: str

    @property
    def blind(self):
        return self.v1 / "results/blind"

    @property
    def digest(self):
        return self.config["blind_sha256"]

    @property
    def target_labels(self):
        return Path(self.plan.get("graph_labels_path") or raw_asset(self.plan, "graph_labels"))

    @property
    def shards(self):
        return {s: self.v1 / "results/source_labels" / f"M{s}.json" for s in self.plan["domains"]}


def checked_bytes(path, digest):
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError(f"expected a lowercase SHA-256 for {path.name}")
    contents = regular_file(path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return contents


def load_plan(root=ROOT):
    config_path = root / "configs/diag_plan.json"
    contents = regular_file(config_path).read_bytes()
    config = json.loads(contents)
    v1 = root.parent / "GraphCPF-v1"
    plan_path = v1 / "configs/plan.json"
    manifest_path = v1 / "reports/blind_manifest.json"
    if (config["schema"] != 1 or (root / config["v1_plan"]).resolve() != plan_path
            or (root / config["blind_manifest"]).resolve() != manifest_path):
        raise ValueError("invalid diagnostic plan or v1 references")
    manifest_bytes = checked_bytes(manifest_path, config["blind_sha256"])
    manifest = json.loads(manifest_bytes)
    plan = parse_plan(v1, checked_bytes(plan_path, manifest["code"]["configs/plan.json"]))
    schedule = config["phase2_pilot"]["training"]
    if set(schedule) != {"optimizer", "scheduler", "lr", "weight_decay", "lr_min", "epochs", "batch_size"} or any(
        plan["graphcpf"][key] != value for key, value in schedule.items()
    ):
        raise ValueError("diagnostic training schedule differs from sealed v1")
    if plan["seeds"] != [0, 1, 2]:
        raise ValueError("diagnostic plan requires the three registered v1 seeds")
    dirs = [tuple(direction) for direction in config["phase2_pilot"]["pilot_directions"]]
    if dirs != [(3, 0), (3, 1), (1, 0), (0, 3)]:
        raise ValueError("invalid pilot direction grid")
    return DiagnosticPlan(root, v1, config, plan, manifest, manifest_bytes, plan_path, manifest_path,
                          hashlib.sha256(contents).hexdigest())


def verify_v1(context):
    """Verify the entire inventory before loading graphs, models, or predictions."""
    # Verify all v1 files from the pinned code map, as in v1's independent verifier.
    # Its map is authenticated by the external blind digest.
    hashes = {name: sha256_file(context.v1 / name) for name in context.manifest["code"]}
    manifest, units = check_seal(context.v1, context.blind, context.manifest_bytes, context.plan, hashes)
    return manifest, units


def isolate(context, runtime_dir, *, source=None, extra_reads=()):
    """No shard is available to read-only/orchestration processes; a worker gets one."""
    target = regular_file(context.target_labels)
    data = data_assets(context.v1.parents[1], context.plan)
    code = context.manifest["code"]
    runtime = runtime_paths(context.v1, code, context.plan)
    allowed = [
        *runtime, context.manifest_path, context.blind / "manifest.json",
        *(context.blind / name for name in context.manifest["artifacts"]),
        *(context.root / "src").glob("*.py"), context.root / "configs/diag_plan.json",
        runtime_dir, *extra_reads,
    ]
    denied = [target]
    if len(data) != 8 or target in {Path(path).resolve(strict=True) for path in data.values()}:
        raise ValueError("invalid unlabeled data inventory")
    for domain, path in context.shards.items():
        if source == domain:
            require_shard(path)
            allowed.append(path)
        else:
            denied.append(path)
    allow_reads(allowed)
    check_denied(denied)
    print(f"LANDLOCK {('M' + str(source)) if source is not None else 'unlabeled'} "
          f"denied {len(denied)} protected files", flush=True)


if __name__ == "__main__":
    context = load_plan()
    verify_v1(context)
    print(f"V1 BLIND SEAL {context.digest}", flush=True)
