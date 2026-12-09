"""Read-only source verification and exact blind artifact inventory."""
import json

from graphcpf_entry import hash_bytes, regular_file
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name, verify_pins


BLIND_DIAGNOSTICS = "diagnostic_summary.json"


def v1_paths(root, plan):
    manifest = (root / plan["v1_blind_manifest"]).resolve()
    expected = root.parent / "GraphCPF-v1/reports/blind_manifest.json"
    if manifest != expected:
        raise ValueError("historical manifest must be the sibling GraphCPF-v1 seal")
    sealed = manifest.parents[1] / "results/blind"
    names = [checkpoint_name(seed, source) for seed in plan["seeds"] for source in plan["domains"]]
    names += [unit_name(seed, s, t) for seed in plan["seeds"] for s, t in directions(plan)]
    return manifest, {name: sealed / name for name in names}


def verify_reference(root, plan):
    verify_pins(root, plan)
    manifest, paths = v1_paths(root, plan)
    content = regular_file(manifest).read_bytes()
    if hash_bytes(content) != plan["v1_blind_sha256"]:
        raise ValueError("v1 blind manifest SHA-256 mismatch")
    record = json.loads(content)
    if record["schema"] != 1 or record["pins"] != plan["pins"]:
        raise ValueError("v1 blind unlabeled pins differ from the registered pins")
    artifacts = {name: record["artifacts"][name] for name in paths}
    for name, path in paths.items():
        if sha256_file(path) != artifacts[name]:
            raise ValueError(f"v1 artifact SHA-256 mismatch for {name}")
    return {"manifest": plan["v1_blind_sha256"], "artifacts": artifacts}


def reference_bytes(root, plan, reference, name):
    _, paths = v1_paths(root, plan)
    data = regular_file(paths[name]).read_bytes()
    if hash_bytes(data) != reference["artifacts"][name]:
        raise ValueError(f"v1 artifact SHA-256 mismatch for {name}")
    return data


def expected_artifacts(plan):
    return {
        name: source for seed in plan["seeds"] for source, target in directions(plan)
        for name in (unit_name(seed, source, target), adapter_name(seed, source, target))
    }


def check_seal(root, sealed, content, plan, hashes):
    manifest = json.loads(content)
    if (manifest["schema"] != 2 or manifest["code"] != hashes or manifest["pins"] != plan["pins"]
            or manifest["v1"] != verify_reference(root, plan)):
        raise ValueError("blind manifest code, pins, or v1 seal mismatch")
    inventory = {*expected_artifacts(plan), BLIND_DIAGNOSTICS}
    if (set(manifest["artifacts"]) != set(inventory)
            or not sealed.is_dir() or sealed.resolve() != sealed
            or {path.name for path in sealed.iterdir()} != {*inventory, "manifest.json"}):
        raise ValueError("blind artifact inventory mismatch")
    if regular_file(sealed / "manifest.json").read_bytes() != content:
        raise ValueError("internal blind manifest mismatch")
    units = {}
    for name, digest in manifest["artifacts"].items():
        path = sealed / name
        if name.endswith(".json"):
            data = regular_file(path).read_bytes()
            actual = hash_bytes(data)
            units[name] = data
        else:
            actual = sha256_file(path)
        if actual != digest:
            raise ValueError(f"blind artifact SHA-256 mismatch for {name}")
    return manifest, units
