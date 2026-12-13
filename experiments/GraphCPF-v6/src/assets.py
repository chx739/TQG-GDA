"""Pinned inputs and label-denied access to archived source assets."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent
REPO = ROOT.parents[1]
POOL = EXPERIMENTS / "GraphCPF-pool-readout"
RAW_FIELDS = ("A", "edge_labels", "graph_indicator", "node_labels")
sys.path.append(str(POOL / "src"))

from graphcpf_context import make_source
from graphcpf_data import load_rosters
from graphcpf_entry import anchored

PLAN = ROOT / "configs/plan.json"
CV_LOCK = "GraphCPF-pool-readout/reports/stage1a/cv_lock.json"
POOL_SEAL = "GraphCPF-pool-readout/reports/stage1b/blind_manifest.json"
BACKBONE_SEALS = {64: "GraphCPF-v1/reports/blind_manifest.json",
                  128: "GraphCPF-v2-scale-tune/reports/stage2/blind_manifest.json"}
KERNELS = ("graphcpf_context", "graphcpf_data", "graphcpf_entry", "graphcpf_model",
           "graphcpf_protection", "graphcpf_train", "pool_heads")


def digest(path):
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def plan():
    return json.loads(PLAN.read_bytes())


def source_key(seed, source):
    return f"{seed}-M{source}"


def unit_key(seed, source, target):
    return f"{source_key(seed, source)}-M{target}"


def data_paths(config):
    return {
        key: REPO / key if key.startswith("data/") else Path(config["raw"]) / key
        for key in config["pins"]
    }


def label_path(config):
    return Path(config["raw"]) / "Mutagenicity_graph_labels.txt"


def protected_label_paths(config):
    historical = sorted(path for exp in EXPERIMENTS.glob("GraphCPF-*")
                        for path in exp.glob("results/**/source_labels/*.json"))
    return [label_path(config), *historical]


def verify_assets(config):
    history = config["historical_pins"]
    if len(history) != 7 or len(config["pins"]) != 8:
        raise ValueError("expected seven historical pins and eight input pins")
    for key, expected in history.items():
        anchored(EXPERIMENTS / key, expected)
    planned_data = data_paths(config)
    expected_data = {f"data/idx_Mutagenicity_{s}.npy" for s in range(4)}
    expected_data.update(f"Mutagenicity_{field}.txt" for field in RAW_FIELDS)
    if set(planned_data) != expected_data:
        raise ValueError("asset pin names differ from the fixed input list")
    for key, path in planned_data.items():
        anchored(path, config["pins"][key])
    source_keys = {source_key(i, s) for i in range(3) for s in range(4)}
    unit_keys = {unit_key(i, s, t) for i in range(3) for s in range(4) for t in range(4) if s != t}
    pooled = archived_json([POOL_SEAL, history[POOL_SEAL]])
    if config["pooled_root"] != "GraphCPF-pool-readout/results/formal-3BsvyvQ0":
        raise ValueError("unexpected pool-readout work root")
    pool_root = config["pooled_root"]
    if set(config["checkpoint"]) != source_keys or set(config["pooled_ref"]) != source_keys:
        raise ValueError("unexpected source asset coverage")
    if any(set(config[name]) != unit_keys for name in ("pooled_adapt", "pooled_payload", "old_width_payload")):
        raise ValueError("unexpected unit asset coverage")
    for width, seal in BACKBONE_SEALS.items():
        manifest = archived_json([seal, history[seal]])
        if manifest["pins"] != config["pins"]:
            raise ValueError(f"D{width} used different graph inputs")
        archive = "GraphCPF-v1/results/blind" if width == 64 else "GraphCPF-v2-scale-tune/results/stage2"
        for key in sorted(source_keys):
            file = f"checkpoint-seed{key}.pt"
            verify_record(config["checkpoint"][key][str(width)], f"{archive}/{file}", manifest["artifacts"][file])
        if width == 128:
            for key in sorted(unit_keys):
                file = f"unit-seed{key}.json"
                verify_record(config["old_width_payload"][key], f"{archive}/{file}", manifest["artifacts"][file])
    for key in sorted(source_keys):
        seed, domain = key.split("-")
        relative = f"private/{domain}/ref-U0-R1-seed{seed}.pt"
        verify_record(config["pooled_ref"][key], f"{pool_root}/{relative}", pooled["source_artifacts"][relative])
    for key in sorted(unit_keys):
        seed, source, target = key.split("-")
        relative = f"private/{source}/adapt-U0-R1-seed{seed}-{target}.pt"
        file = f"unit-seed{key}.json"
        verify_record(config["pooled_adapt"][key], f"{pool_root}/{relative}", pooled["source_artifacts"][relative])
        verify_record(config["pooled_payload"][key], f"{pool_root}/payload/{source}/{file}", pooled["units"][file])
    for name in KERNELS:
        relative = f"src/{name}.py"
        anchored(POOL / relative, pooled["code"][relative])
    for experiment in ("GraphCPF-v1", "GraphCPF-v2-scale-tune"):
        source_settings = json.loads((EXPERIMENTS / experiment / "configs/plan.json").read_bytes())["source_train"]
        if {k: source_settings[k] for k in config["source_train"]} != config["source_train"]:
            raise ValueError(f"source training recipe mismatch: {experiment}")


def verify_record(record, path, expected):
    if record != [path, expected]:
        raise ValueError(f"incorrect preregistered record: {path}")
    anchored(EXPERIMENTS / path, expected)


def archived_json(record):
    return json.loads(anchored(EXPERIMENTS / record[0], record[1]))


def archived_tensor(record):
    return torch.load(BytesIO(anchored(EXPERIMENTS / record[0], record[1])),
                      map_location="cpu", weights_only=True)


def rosters(config):
    rows = load_rosters(REPO, config)
    if [len(row) for row in rows.values()] != config["counts"]:
        raise ValueError("unexpected roster sizes")
    if set(np.concatenate(list(rows.values()))) != set(range(config["graph_count"])):
        raise ValueError("rosters do not partition the graph set")
    return rows


def load_backbone(config, width, seed, source, ids, device):
    record = config["checkpoint"][source_key(seed, source)][str(width)]
    saved = archived_tensor(record)
    if (saved["schema"], saved["seed"], saved["source"]) != (1, seed, source):
        raise ValueError(f"incorrect D{width} backbone identity M{source} seed {seed}")
    if width == 128 and (saved["width"] != width or saved["ids"].tolist() != ids.tolist()):
        raise ValueError("D128 backbone roster or width mismatch")
    if len(saved["source_ce"]) != 200 or not np.isfinite(saved["source_ce"]).all():
        raise ValueError("invalid archived backbone endpoint")
    model = make_source(config, width)
    model.load_state_dict(saved["model"], strict=True)
    if len(model.layers) != 2 or model.C0.weight.shape != (2, 2 * width):
        raise ValueError("invalid backbone layers or output shape")
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("nonfinite archived backbone")
    return model.to(device).freeze(), saved


def available_assets(config, source, *, blind, replay=False):
    paths = []
    for seed in config["seeds"]:
        key = source_key(seed, source)
        paths.extend(EXPERIMENTS / item[0] for item in config["checkpoint"][key].values())
        paths.append(EXPERIMENTS / config["pooled_ref"][key][0])
        if blind:
            for target in config["domains"]:
                if target != source:
                    unit = unit_key(seed, source, target)
                    for name in ("pooled_adapt", "pooled_payload", *(("old_width_payload",) if replay else ())):
                        paths.append(EXPERIMENTS / config[name][unit][0])
    if replay:
        paths.append(EXPERIMENTS / CV_LOCK)
    return paths


def probe_read(paths):
    for path in paths:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        os.close(fd)
