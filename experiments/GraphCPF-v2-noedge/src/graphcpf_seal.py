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


def v2_paths(root, plan):
    manifest = (root / plan["v2_blind_manifest"]).resolve()
    if manifest != root.parent / "GraphCPF-v2/reports/blind_manifest.json":
        raise ValueError("historical manifest must be the sibling GraphCPF-v2 seal")
    sealed = manifest.parents[1] / "results/blind"
    return manifest, {name: sealed / name for name in expected_artifacts(plan)}


def historical_paths(root, plan):
    return {"v1": v1_paths(root, plan), "v2": v2_paths(root, plan)}


def verify_reference(root, plan):
    verify_pins(root, plan)
    references = {}
    for archive, (manifest, paths) in historical_paths(root, plan).items():
        content = regular_file(manifest).read_bytes()
        digest = plan[f"{archive}_blind_sha256"]
        if hash_bytes(content) != digest:
            raise ValueError(f"{archive} blind manifest SHA-256 mismatch")
        record = json.loads(content)
        if record["schema"] != int(archive[1:]) or record["pins"] != plan["pins"]:
            raise ValueError(f"{archive} blind schema or unlabeled pins differ from the registration")
        if archive == "v2" and record["v1"] != references["v1"]:
            raise ValueError("v2's original source seal differs from the pinned v1 reference")
        artifacts = {name: record["artifacts"][name] for name in paths}
        for name, path in paths.items():
            if sha256_file(path) != artifacts[name]:
                raise ValueError(f"{archive} artifact SHA-256 mismatch for {name}")
        references[archive] = {"manifest": digest, "artifacts": artifacts}
    return references


def reference_bytes(root, plan, references, archive, name):
    _, paths = historical_paths(root, plan)[archive]
    data = regular_file(paths[name]).read_bytes()
    if hash_bytes(data) != references[archive]["artifacts"][name]:
        raise ValueError(f"{archive} artifact SHA-256 mismatch for {name}")
    return data


def expected_artifacts(plan):
    return {
        name: source for seed in plan["seeds"] for source, target in directions(plan)
        for name in (unit_name(seed, source, target), adapter_name(seed, source, target))
    }


def check_seal(root, sealed, content, plan, hashes):
    from graphcpf_checkpoint import validate_checkpoint
    from graphcpf_data import load_rosters
    from graphcpf_replay import load_backbone_snapshot

    manifest = json.loads(content)
    if (manifest["schema"] != 3 or manifest["code"] != hashes or manifest["pins"] != plan["pins"]
            or manifest["historical"] != verify_reference(root, plan)):
        raise ValueError("blind manifest code, pins, or historical seals mismatch")
    inventory = {*expected_artifacts(plan), BLIND_DIAGNOSTICS}
    if (set(manifest["artifacts"]) != set(inventory)
            or not sealed.is_dir() or sealed.resolve() != sealed
            or {path.name for path in sealed.iterdir()} != {*inventory, "manifest.json"}):
        raise ValueError("blind artifact inventory mismatch")
    if regular_file(sealed / "manifest.json").read_bytes() != content:
        raise ValueError("internal blind manifest mismatch")
    def artifact_bytes(name):
        data = regular_file(sealed / name).read_bytes()
        if hash_bytes(data) != manifest["artifacts"][name]:
            raise ValueError(f"blind artifact SHA-256 mismatch for {name}")
        return data

    references = manifest["historical"]
    rosters = load_rosters(root.parents[1], plan)
    units = {BLIND_DIAGNOSTICS: artifact_bytes(BLIND_DIAGNOSTICS)}
    for seed in plan["seeds"]:
        for source in plan["domains"]:
            load_backbone_snapshot(root, plan, references, seed, source)
        for source, target in directions(plan):
            unit = unit_name(seed, source, target)
            adapter = adapter_name(seed, source, target)
            units[unit] = artifact_bytes(unit)
            row = json.loads(units[unit])
            data = artifact_bytes(adapter)
            backbone_sha = references["v1"]["artifacts"][checkpoint_name(seed, source)]
            historical_sha = references["v2"]["artifacts"][adapter]
            if ((row["schema"], row["seed"], row["source"], row["target"]) != (3, seed, source, target)
                    or row["ids"] != rosters[target].tolist()
                    or row["adapter_sha256"] != manifest["artifacts"][adapter]
                    or row["checkpoint_sha256"] != backbone_sha or row["historical_adapter_sha256"] != historical_sha):
                raise ValueError("sealed unit identity or checkpoint linkage mismatch")
            validate_checkpoint(root, plan, references, data, seed, source, target, rosters,
                                backbone_sha, historical_sha)
    return manifest, units
