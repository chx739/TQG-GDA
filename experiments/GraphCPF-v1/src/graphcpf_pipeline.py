"""Source preparation, blind publication, and independent verification gates."""
import json
import os

from graphcpf_entry import hash_bytes, json_bytes, regular_file
from graphcpf_protection import protected_paths
from graphcpf_storage import (adapter_name, atomic_write, checkpoint_name, directions, experiment_lock, sha256_file,
                              sync_directory, unit_name, verify_pins)


def reports_directory(root):
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    if reports.resolve() != reports:
        raise ValueError("reports must be a regular experiment directory")
    return reports


def expected_artifacts(plan):
    return {
        **{checkpoint_name(seed, source): source for seed in plan["seeds"] for source in plan["domains"]},
        **{adapter_name(seed, source, target): source for seed in plan["seeds"] for source, target in directions(plan)},
        **{unit_name(seed, source, target): source for seed in plan["seeds"] for source, target in directions(plan)},
    }


def check_seal(root, sealed, manifest_bytes, plan, hashes):
    manifest = json.loads(manifest_bytes)
    if (manifest["schema"] != 1 or manifest["code"] != hashes or manifest["pins"] != plan["pins"]):
        raise ValueError("blind manifest code, plan, or pins mismatch")
    inventory = expected_artifacts(plan)
    if (set(manifest["artifacts"]) != set(inventory)
            or not sealed.is_dir() or sealed.resolve() != sealed
            or {item.name for item in sealed.iterdir()} != {*inventory, "manifest.json"}):
        raise ValueError("blind artifact inventory mismatch")
    if regular_file(sealed / "manifest.json").read_bytes() != manifest_bytes:
        raise ValueError("internal blind manifest mismatch")
    verify_pins(root, plan)
    units = {}
    for name, digest in manifest["artifacts"].items():
        path = sealed / name
        if name.endswith(".pt"):
            actual = sha256_file(path)
        else:
            data = regular_file(path).read_bytes()
            actual = hash_bytes(data)
            units[name] = data
        if actual != digest:
            raise ValueError(f"blind artifact SHA-256 mismatch for {name}")
    return manifest, units


def prepare_source(root, plan, source):
    import numpy as np

    from graphcpf_data import load_rosters
    from graphcpf_label_io import read_labels

    if source not in plan["domains"]:
        raise ValueError("unregistered source domain")
    with experiment_lock(root) as results:
        verify_pins(root, plan)
        rosters = load_rosters(root.parents[1], plan)
        raw, shards = protected_paths(root, plan)
        folder = shards[source].parent
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.resolve() != folder:
            raise ValueError("source label directory must be a regular directory")
        ids = rosters[source]
        denied = np.concatenate([values for domain, values in rosters.items() if domain != source])
        labels = read_labels(raw, ids, ids, denied, plan["graph_count"])
        shard = {"schema": 1, "source": source, "ids": ids.tolist(), "labels": labels.tolist()}
        atomic_write(shards[source], json_bytes(shard), mode=0o600)
    print(f"SOURCE READY M{source} graphs={len(ids)}", flush=True)


def blind(root, plan, hashes, stage, candidate, advance):
    public = reports_directory(root) / "blind_manifest.json"
    sealed = root / "results/blind"
    if public.exists() and not sealed.exists():
        raise ValueError("published blind manifest is missing its sealed artifacts")
    if sealed.exists():
        manifest_bytes = regular_file(sealed / "manifest.json").read_bytes()
        check_seal(root, sealed, manifest_bytes, plan, hashes)
        if public.exists() and regular_file(public).read_bytes() != manifest_bytes:
            raise ValueError("public blind manifest differs from the sealed manifest")
    else:
        verify_pins(root, plan)
        for source in plan["domains"]:
            advance(source, "train-source")
        for source in plan["domains"]:
            advance(source, "blind-source")
        artifacts = {}
        for name, source in expected_artifacts(plan).items():
            contents = regular_file(stage / f"M{source}" / name).read_bytes()
            atomic_write(candidate / name, contents)
            artifacts[name] = hash_bytes(contents)
        manifest_bytes = json_bytes({"schema": 1, "code": hashes, "pins": plan["pins"], "artifacts": artifacts})
        atomic_write(candidate / "manifest.json", manifest_bytes)
        check_seal(root, candidate, manifest_bytes, plan, hashes)
        # Both directory names are children of results. Landlock REFER forbids a cross-directory move.
        os.replace(candidate, sealed)
        sync_directory(sealed.parent)
    if not public.exists():
        atomic_write(public, manifest_bytes)
    print(f"BLIND FREEZE {hash_bytes(manifest_bytes)}", flush=True)


def score_or_verify(root, plan, hashes, digest, verify):
    reports = reports_directory(root)
    with experiment_lock(root) as results:
        manifest_bytes = regular_file(reports / "blind_manifest.json").read_bytes()
        if hash_bytes(manifest_bytes) != digest:
            raise ValueError("blind manifest SHA-256 mismatch")
        manifest, units = check_seal(root, results / "blind", manifest_bytes, plan, hashes)
        from graphcpf_score import rescore

        outputs = rescore(root, plan, digest, manifest, units)
        # Check all existing files before writing anything. A clean retry fills absent files.
        for name, contents in outputs.items():
            path = reports / name
            if path.exists() or path.is_symlink() or verify:
                if regular_file(path).read_bytes() != contents:
                    raise ValueError(f"rescored {name} differs byte-for-byte")
        if not verify:
            for name, contents in outputs.items():
                path = reports / name
                if not path.exists():
                    atomic_write(path, contents)
    if verify:
        print(f"INDEPENDENT VERIFY {digest} units={len(units)} rescored=True", flush=True)
    else:
        print(f"SCORED {digest} units={len(units)}", flush=True)
