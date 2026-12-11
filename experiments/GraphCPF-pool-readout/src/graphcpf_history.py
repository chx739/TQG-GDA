"""Pinned archives and source-only identity checks. No label files are opened here."""
import json
from math import ceil

import numpy as np
import torch

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_context import make_source
from graphcpf_entry import anchored, hash_bytes
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name
from graphcpf_train import Conditioner

V1, V2, SCALE, V3, REG = (
    "GraphCPF-v1", "GraphCPF-v2", "GraphCPF-v2-scale-tune", "GraphCPF-v3", "GraphCPF-v3-reg")


def archive_path(archive, name):
    stage = "stage1b" if archive in (SCALE, REG) else "blind"
    return f"{archive}/results/{stage}/{name}"


def load(root, history, path, tensor=False):
    data = anchored(root.parent / path, history["files"][path])
    return torch_read(data) if tensor else json.loads(data)


def check_logits(values, count):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (count, 2) or not np.isfinite(values).all():
        raise ValueError("invalid archived or sealed logits")
    return values


def replay_error(values, archived, label):
    count = len(archived)
    err = float(np.max(np.abs(check_logits(values, count) - check_logits(archived, count))))
    if not err < 1e-6:
        raise ArithmeticError(f"{label} archived logit replay error {err:.9g} >= 1e-6")
    return err


def source_assets(root, history, plan, seed, source):
    name = checkpoint_name(seed, source)
    saved = None
    for target in plan["domains"]:
        if target == source:
            continue
        path = archive_path(V2, adapter_name(seed, source, target))
        row = load(root, history, path, tensor=True)
        if (row["schema"], row["seed"], row["source"], row["target"]) != (2, seed, source, target):
            raise ValueError(f"historical Mean identity mismatch at {path}")
        coords = {k: row["coordinates"][k] for k in ("replacement", "mu2", "sigma2")}
        head = row["mean_head"]
        if (head.shape != (65,) or not torch.isfinite(head).all()
                or any(coords[k].shape != (64,) or not torch.isfinite(coords[k]).all()
                       for k in ("replacement", "mu2"))
                or not 1e-6 <= coords["sigma2"] < float("inf")):
            raise ValueError(f"invalid Mean or coordinates at {path}")
        actual = {"seed": seed, "source": source, "mean_head": head, "coordinates": coords}
        if saved is not None:
            before = (saved["mean_head"], *saved["coordinates"].values())
            after = (head, *coords.values())
            if any(not (torch.equal(a, b) if torch.is_tensor(a) else a == b)
                   for a, b in zip(before, after, strict=True)):
                raise ValueError(f"historical Mean or coordinates vary by target at {path}")
        saved = actual
    if hash_bytes(torch_bytes(saved)) != history["coordinates"][name]:
        raise ValueError(f"historical coordinates SHA-256 mismatch for {name}")
    return saved


def validate_weights(values, expected):
    if set(values) != set(expected) or any(
            values[key].shape != shape or values[key].dtype != torch.float32
            or not torch.isfinite(values[key]).all() for key, shape in expected.items()):
        raise ValueError("invalid weight tensor inventory")


def psi_shapes(plan):
    width, hidden = (plan["settings"][key] for key in ("d", "hidden"))
    return {"w1.weight": (hidden, width), "w2.weight": (width, hidden)}


def reference_identity(history, plan, seed, source, ids):
    name = checkpoint_name(seed, source)
    settings = plan["settings"]
    return {"schema": 1, "seed": seed, "source": source, "ids": torch.from_numpy(ids),
            "backbone_sha256": history["files"][archive_path(V1, name)],
            "coordinates_sha256": history["coordinates"][name],
            "optimizer_steps": settings["epochs"] * ceil(len(ids) / settings["batch_size"])}


def validate_reference(record, plan, identity):
    for key, expected in identity.items():
        actual = record[key]
        if not (torch.equal(actual, expected) if torch.is_tensor(expected) else actual == expected):
            raise ValueError(f"shared source reference {key} mismatch")
    validate_weights(record["psi"], psi_shapes(plan))
    validate_weights({"w": record["w"]}, {"w": (plan["settings"]["d"],)})


def restore_reference(record, plan, device):
    model = Conditioner(plan["settings"]).to(device)
    model.load_state_dict(record["psi"], strict=True)
    return model.eval().requires_grad_(False), record["w"].to(device).detach()


def backbone(root, history, plan, seed, source, device):
    row = load(root, history, archive_path(V1, checkpoint_name(seed, source)), tensor=True)
    if (row["schema"], row["seed"], row["source"]) != (1, seed, source):
        raise ValueError("historical backbone identity mismatch")
    model = make_source(plan)
    validate_weights(row["model"], {key: value.shape for key, value in model.state_dict().items()})
    model.load_state_dict(row["model"], strict=True)
    return model.to(device).freeze()


