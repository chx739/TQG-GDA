"""Source-label preparation, blind publication, and independent score gates."""
import json
import os

from graphcpf_entry import hash_bytes, json_bytes, regular_file
from graphcpf_preflight import verify_scored_reference
from graphcpf_protection import protected_paths
from graphcpf_seal import BLIND_DIAGNOSTICS, check_seal, expected_artifacts, verify_reference
from graphcpf_storage import atomic_write, experiment_lock, sync_directory


def reports_directory(root):
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    if reports.resolve() != reports:
        raise ValueError("reports must be a regular experiment directory")
    return reports


def preflight(root, plan, gate_bytes):
    verify_reference(root, plan)
    digest, bound = verify_scored_reference(root, plan, gate_bytes)
    print(f"HISTORICAL PREFLIGHT v2_diagnostic_sha256={digest} ci95_lower_pp={bound}", flush=True)


def prepare_source(root, plan, source, gate_bytes):
    import numpy as np

    from graphcpf_data import load_rosters
    from graphcpf_label_io import read_labels

    if source not in plan["domains"]:
        raise ValueError("unregistered source domain")
    with experiment_lock(root):
        verify_reference(root, plan)
        verify_scored_reference(root, plan, gate_bytes)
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
        if shards[source].exists() and regular_file(shards[source]).read_bytes() != json_bytes(shard):
            raise ValueError("existing source shard differs from authorized records")
        atomic_write(shards[source], json_bytes(shard), mode=0o600)
    print(f"SOURCE READY M{source} graphs={len(ids)}", flush=True)


def blind(root, plan, hashes, stage, candidate, advance):
    public = reports_directory(root) / "blind_manifest.json"
    sealed = root / "results/blind"
    if public.exists() and not sealed.exists():
        raise ValueError("published blind manifest is missing its sealed artifacts")
    if sealed.exists():
        content = regular_file(sealed / "manifest.json").read_bytes()
        check_seal(root, sealed, content, plan, hashes)
        if public.exists() and regular_file(public).read_bytes() != content:
            raise ValueError("published blind manifest differs from the internal manifest")
    else:
        reference = verify_reference(root, plan)
        for source in plan["domains"]:
            advance(source, "blind-source")
        from graphcpf_score import unlabeled_summary

        artifacts, units = {}, {}
        for name, source in expected_artifacts(plan).items():
            data = regular_file(stage / f"M{source}" / name).read_bytes()
            atomic_write(candidate / name, data)
            artifacts[name] = hash_bytes(data)
            if name.endswith(".json"):
                units[name] = data
        diagnostic = json_bytes(unlabeled_summary(plan, units))
        atomic_write(candidate / BLIND_DIAGNOSTICS, diagnostic)
        artifacts[BLIND_DIAGNOSTICS] = hash_bytes(diagnostic)
        content = json_bytes({"schema": 3, "code": hashes, "pins": plan["pins"],
                              "historical": reference, "artifacts": artifacts})
        atomic_write(candidate / "manifest.json", content)
        check_seal(root, candidate, content, plan, hashes)
        os.replace(candidate, sealed)
        sync_directory(sealed.parent)
    if not public.exists():
        atomic_write(public, content)
    print(f"BLIND FREEZE {hash_bytes(content)}", flush=True)


SCORE_FILES = ("results_aggregate.json", "diagnostic_summary.json", "REPORT.md")


def published_scores(reports, digest):
    raw = regular_file(reports / "diagnostic_manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest["schema"] != 3 or manifest["blind_sha256"] != digest
            or set(manifest["outputs"]) != set(SCORE_FILES)):
        raise ValueError("invalid published scoring manifest")
    snapshots = {}
    for name, expected in manifest["outputs"].items():
        snapshots[name] = regular_file(reports / name).read_bytes()
        if hash_bytes(snapshots[name]) != expected:
            raise ValueError(f"published artifact SHA-256 mismatch for {name}")
    return {**snapshots, "diagnostic_manifest.json": raw}


def score_or_verify(root, plan, hashes, digest, verify, gate_bytes):
    reports = reports_directory(root)
    with experiment_lock(root) as results:
        content = regular_file(reports / "blind_manifest.json").read_bytes()
        if hash_bytes(content) != digest:
            raise ValueError("blind manifest SHA-256 mismatch")
        manifest, units = check_seal(root, results / "blind", content, plan, hashes)
        verify_scored_reference(root, plan, gate_bytes)
        published = reports / "diagnostic_manifest.json"
        previous = published_scores(reports, digest) if verify or published.exists() or published.is_symlink() else {}
        from graphcpf_score import rescore

        outputs = rescore(root, plan, digest, manifest, units)
        outputs["diagnostic_manifest.json"] = json_bytes({
            "schema": 3, "blind_sha256": digest, "outputs": {name: hash_bytes(data) for name, data in outputs.items()},
        })
        if previous and previous != outputs:
            raise ValueError("rescored outputs differ byte-for-byte")
        if not verify:
            for name, data in outputs.items():
                path = reports / name
                if path.exists() or path.is_symlink():
                    if regular_file(path).read_bytes() != data:
                        raise ValueError(f"rescored {name} differs byte-for-byte")
            for name, data in outputs.items():
                if not (reports / name).exists():
                    atomic_write(reports / name, data)
    unit_count = len(units.keys() - {BLIND_DIAGNOSTICS})
    if verify:
        print(f"INDEPENDENT VERIFY {digest} units={unit_count} rescored=True", flush=True)
    else:
        print(f"SCORED {digest} units={unit_count}", flush=True)
