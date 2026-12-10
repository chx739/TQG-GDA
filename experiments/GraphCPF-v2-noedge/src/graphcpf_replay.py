"""Read-only reconstruction of the historical v2 forward pass."""
from io import BytesIO
import json

import numpy as np
import torch

from graphcpf_adapt import Adapter, inference, mean_margins
from graphcpf_context import Coordinates, cache_graphs, freeze_graphs, make_source
from graphcpf_protocol import ARCHIVED_MODELS, REPLAY_TOLERANCE
from graphcpf_seal import reference_bytes
from graphcpf_storage import adapter_name, checkpoint_name, unit_name


FROZEN_BATCH = 64


def logits(margins):
    return np.column_stack((np.zeros(len(margins)), margins))


def max_error(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("invalid historical replay tensor")
    return float(np.max(np.abs(actual - expected)))


def load_backbone_snapshot(root, plan, references, seed, source):
    data = reference_bytes(root, plan, references, "v1", checkpoint_name(seed, source))
    saved = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
    if (saved["schema"], saved["seed"], saved["source"]) != (1, seed, source):
        raise ValueError("historical backbone checkpoint identity mismatch")
    return saved


def load_backbone(root, plan, references, seed, source, device):
    saved = load_backbone_snapshot(root, plan, references, seed, source)
    backbone = make_source(plan)
    backbone.load_state_dict(saved["model"], strict=True)
    return backbone.to(device).freeze()


def reference_unit(root, plan, references, seed, source, target, ids):
    name = unit_name(seed, source, target)
    row = json.loads(reference_bytes(root, plan, references, "v2", name))
    anchor = references["v1"]["artifacts"][checkpoint_name(seed, source)]
    adapter = references["v2"]["artifacts"][adapter_name(seed, source, target)]
    old = json.loads(reference_bytes(root, plan, references, "v1", name))
    pilot = [source, target] in plan["pilot_directions"]
    models = {*ARCHIVED_MODELS, *(("B_no_edge",) if pilot else ())}
    if (row["schema"] != 2 or (row["seed"], row["source"], row["target"]) != (seed, source, target)
            or (old["seed"], old["source"], old["target"]) != (seed, source, target)
            or row["ids"] != ids.tolist() or old["ids"] != row["ids"] or set(row["logits"]) != models
            or old["checkpoint_sha256"] != anchor or row["checkpoint_sha256"] != anchor
            or row["adapter_sha256"] != adapter or row["logits"]["A_0"] != old["logits"]["A"]):
        raise ValueError("historical unit identity or A_0 reference mismatch")
    return row


def load_snapshot(root, plan, references, seed, source, target):
    name = adapter_name(seed, source, target)
    data = reference_bytes(root, plan, references, "v2", name)
    saved = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
    if saved["schema"] != 2 or (saved["seed"], saved["source"], saved["target"]) != (seed, source, target):
        raise ValueError("historical adapter identity mismatch")
    return saved


def coordinates(saved):
    data = saved["coordinates"]
    return Coordinates(**{key: value.numpy() if key in ("mu2", "mu1", "primitives") else value
                          for key, value in data.items()})


def require_same_source(first, saved, context="archived source"):
    coords = saved["coordinates"]
    expected = first["coordinates"]
    if not isinstance(coords, dict) or coords.keys() != expected.keys():
        raise ValueError(f"{context} coordinate fields differ")
    for name, value, other in (("mean_head", saved["mean_head"], first["mean_head"]),
                               *((key, coords[key], expected[key]) for key in expected)):
        if torch.is_tensor(other):
            same = (torch.is_tensor(value) and value.layout == torch.strided
                    and value.dtype == other.dtype and torch.equal(value, other))
        else:
            same = type(value) is type(other) and value == other
        if not same:
            raise ValueError(f"{context} {name} differs")


@torch.no_grad()
def replay_edges(plan, saved, reference, frozen, cache, device):
    base = mean_margins(frozen, saved["mean_head"].numpy())
    models = {}
    for name in ("B_2", "C_2"):
        model = Adapter(name, plan["graphcpf"], [len(v) for v in plan["edge_categories"]])
        model.load_state_dict(saved["adapters"][name], strict=True)
        models[name] = model.to(device).requires_grad_(False).eval()
    rows = inference(models, cache, base, plan["graphcpf"]["batch_size"], device)
    errors = {name: max_error(logits(rows[name]["margins"]), reference["logits"][name])
              for name in ("A_mu", *models)}
    if max(errors.values()) >= REPLAY_TOLERANCE:
        raise ArithmeticError(f"historical target logits failed replay: {errors}")
    return models, rows, errors

