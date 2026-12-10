"""CPU validation for the sealed adapter checkpoint and its graph-aligned payloads."""
from io import BytesIO
import pickle

import torch

from graphcpf_protocol import COMPONENTS, MODELS, PAIR, SWAPS
from graphcpf_replay import load_snapshot, require_same_source


PROJECTION_FIELDS = ("alpha", "parallel_energy_fraction", "perpendicular_energy_fraction",
                     *(f"abs_{kind}_margin" for kind in COMPONENTS))
SWAP_EFFECT_FIELDS = ("representation_at_w_B", "representation_at_w_C", "weight_at_r_B",
                      "weight_at_r_C", "interaction_at_B_2")


def checked_tensor(value, shape, dtype, name):
    if (not torch.is_tensor(value) or value.layout != torch.strided or value.shape != shape
            or value.dtype != dtype or not torch.isfinite(value).all()):
        raise ValueError(f"invalid sealed adapter tensor {name}")
    return value


def distribution_shapes(source_size, target_size):
    def projected(size):
        return {model: {key: (size,) for key in PROJECTION_FIELDS} for model in MODELS}

    return {
        "source_incident_count": (source_size,),
        "target_incident_count": (target_size,),
        "swap_abs_margin_vs_B_2": {key: (target_size,) for key in ("B_2", "C_2", *SWAPS)},
        "swap_signed_margin_effect": {key: (target_size,) for key in SWAP_EFFECT_FIELDS},
        "source_projection": projected(source_size),
        "target_projection": projected(target_size),
        "projection_paired_target_abs_margin": {key: {kind: (target_size,) for kind in COMPONENTS}
                                                  for key in ("C_2", "C_no_edge")},
    }


def check_distributions(values, expected, path="distributions"):
    if not isinstance(values, dict) or values.keys() != expected.keys():
        raise ValueError(f"invalid sealed adapter fields at {path}")
    for key, shape in expected.items():
        name = f"{path}.{key}"
        if isinstance(shape, dict):
            check_distributions(values[key], shape, name)
        else:
            count = key in ("source_incident_count", "target_incident_count")
            value = checked_tensor(values[key], shape, torch.int64 if count else torch.float64, name)
            if count and (value < 0).any():
                raise ValueError(f"negative incident count at {name}")


def validate_checkpoint(root, plan, references, data, seed, source, target, rosters, backbone_sha, historical_sha):
    try:
        saved = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
    except (EOFError, pickle.UnpicklingError) as err:
        raise ValueError("invalid sealed adapter checkpoint encoding") from err
    if (not isinstance(saved, dict)
            or tuple(saved[key] for key in ("schema", "seed", "source", "target")) != (3, seed, source, target)
            or saved["checkpoint_sha256"] != backbone_sha
            or saved["historical_adapter_sha256"] != historical_sha):
        raise ValueError("sealed adapter checkpoint identity mismatch")
    for key, domain in (("source_ids", source), ("target_ids", target)):
        ids = torch.from_numpy(rosters[domain])
        value = checked_tensor(saved[key], ids.shape, torch.int64, key)
        if not torch.equal(value, ids):
            raise ValueError(f"sealed adapter {key} differs from the registered roster")

    historical = load_snapshot(root, plan, references, seed, source, target)
    require_same_source(historical, saved, context="sealed adapter source")
    width = plan["graphcpf"]["d"]
    hidden = plan["graphcpf"]["no_edge_hidden_dim"]
    shapes = {"w1.weight": (hidden, width), "w2.weight": (width, hidden), "w_R": (width,)}
    adapters = saved["adapters"]
    if not isinstance(adapters, dict) or adapters.keys() != set(PAIR):
        raise ValueError("sealed adapter pair is incomplete")
    for name, model in adapters.items():
        if not isinstance(model, dict) or model.keys() != shapes.keys():
            raise ValueError(f"invalid sealed adapter parameters for {name}")
        for key, shape in shapes.items():
            checked_tensor(model[key], shape, torch.float32, f"{name}.{key}")
    check_distributions(saved["distributions"], distribution_shapes(len(rosters[source]), len(rosters[target])))

