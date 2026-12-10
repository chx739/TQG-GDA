"""Validate archived seal chains and return only the label-free model inputs."""
from io import BytesIO
import json
from pathlib import Path

from graphcpf_entry import anchored, hash_bytes
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name

V1 = "GraphCPF-v1"
V2 = "GraphCPF-v2"
NOEDGE = "GraphCPF-v2-noedge"
DIAG = "GraphCPF-v1-diag"


def archive_file(root, archive, name):
    return root.parent / archive / "results/blind" / name


def historical_inputs(root, plan):
    paths = {}
    clips = plan["historical_pins"]
    for archive in (V1, V2, NOEDGE):
        reports = root.parent / archive / "reports"
        manifest = reports / "blind_manifest.json"
        blind_digest = clips[archive][manifest.name]
        seal = json.loads(anchored(manifest, blind_digest))
        if seal["pins"] != plan["pins"]:
            raise ValueError(f"incompatible unlabeled pins in {archive}")
        paths[manifest] = blind_digest
        diag = reports / "diagnostic_manifest.json"
        diag_digest = clips[archive][diag.name]
        scored = json.loads(anchored(diag, diag_digest))
        if scored["blind_sha256"] != blind_digest:
            raise ValueError(f"broken scored seal in {archive}")
        paths[diag] = diag_digest
        paths.update({reports / filename: digest
                      for filename, digest in scored.get("outputs", scored.get("score_outputs", {})).items()})
        names = [unit_name(seed, s, t) for seed in plan["seeds"] for s, t in directions(plan)]
        if archive == V1:
            names += [checkpoint_name(seed, s) for seed in plan["seeds"] for s in plan["domains"]]
        if archive == V2:
            names += [adapter_name(seed, s, t) for seed in plan["seeds"] for s, t in directions(plan)]
        paths.update({archive_file(root, archive, name): seal["artifacts"][name] for name in names})

    diag_root = root.parent / DIAG
    diag_pins = clips[DIAG]
    paths.update({diag_root / name: digest for name, digest in diag_pins.items()})
    first = json.loads(anchored(diag_root / "reports/phase1_d1_gate.json", diag_pins["reports/phase1_d1_gate.json"]))
    second = json.loads(anchored(diag_root / "reports/phase2_full_gate.json", diag_pins["reports/phase2_full_gate.json"]))
    if any(gate["blind_sha256"] != clips[V1]["blind_manifest.json"] for gate in (first, second)):
        raise ValueError("v1 diagnostic gate is detached from its historical blind seal")
    if (first["phase1_sha256"] != diag_pins["results/phase1_readonly.json"]
            or first["summary_sha256"] != diag_pins["reports/phase1_summary.json"]
            or second["pilot_sha256"] != diag_pins["results/phase2_pilot/manifest.json"]):
        raise ValueError("v1 diagnostic gate linkage mismatch")
    return paths


def archive_inventory(root, plan):
    paths = historical_inputs(root, plan)
    for path, digest in paths.items():
        anchored(path, digest)
    return {str(path.relative_to(root.parent)): digest for path, digest in paths.items()}


def load_historical(root, inventory, archive, name, tensor=False):
    path = archive_file(root, archive, name)
    data = anchored(path, inventory[str(path.relative_to(root.parent))])
    if tensor:
        import torch

        return torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    return json.loads(data)
