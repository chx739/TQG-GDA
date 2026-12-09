"""Shared frozen representations, validation, and paired statistics."""
from collections import defaultdict
from io import BytesIO
import json

import numpy as np
import torch
from torch.nn import functional as F

from diag_verify_seal import checked_bytes
from graphcpf_core import SourceCoordinates
from graphcpf_entry import regular_file
from graphcpf_score import BOOTSTRAP_SEED, WIN_TOLERANCE, direction_name
from graphcpf_storage import adapter_name, checkpoint_name, unit_name
from graphcpf_train import make_adapter, make_source


def load_checkpoint(context, seed, source, device):
    name = checkpoint_name(seed, source)
    artifact = load_tensor_artifact(context, name)
    if (artifact["schema"], artifact["seed"], artifact["source"]) != (1, seed, source):
        raise ValueError(f"checkpoint identity mismatch for {name}")
    model = make_source(context.plan).to(device)
    model.load_state_dict(artifact["model"])
    return model.freeze(), SourceCoordinates(**artifact["coordinates"]).to(device)


def load_tensor_artifact(context, name):
    contents = checked_bytes(context.blind / name, context.manifest["artifacts"][name])
    return torch.load(BytesIO(contents), map_location="cpu", weights_only=True)


def load_adapters(context, seed, source, target, coordinates, device):
    name = adapter_name(seed, source, target)
    data = load_tensor_artifact(context, name)
    checkpoint_hash = context.manifest["artifacts"][checkpoint_name(seed, source)]
    if (data["schema"], data["seed"], data["source"], data["target"], data["checkpoint_sha256"]) != (
        1, seed, source, target, checkpoint_hash
    ) or set(data["adapters"]) != {"B", "C"}:
        raise ValueError(f"adapter identity mismatch for {name}")
    for key, value in coordinates.state_dict().items():
        saved = data["coordinates"][key]
        same = torch.equal(value.cpu(), saved) if torch.is_tensor(value) else value == saved
        if not same:
            raise ValueError(f"adapter coordinates differ from checkpoint for {name}: {key}")
    modules = {variant: make_adapter(context.plan, coordinates).to(device).eval() for variant in ("B", "C")}
    for variant, module in modules.items():
        module.load_state_dict(data["adapters"][variant])
    return modules


def validate_logits(logits, count, expected):
    if set(logits) != set(expected):
        raise ValueError("prediction variant inventory mismatch")
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in logits.items()}
    if any(value.shape != (count, 2) or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("invalid blind logits")
    return arrays


def v1_logits(context, sealed_units, seed, source, target, ids):
    name = unit_name(seed, source, target)
    unit = json.loads(sealed_units[name])
    hashes = context.manifest["artifacts"]
    if ((unit["schema"], unit["seed"], unit["source"], unit["target"]) != (1, seed, source, target)
            or unit["ids"] != ids.tolist()
            or unit["checkpoint_sha256"] != hashes[checkpoint_name(seed, source)]
            or unit["adapter_sha256"] != hashes[adapter_name(seed, source, target)]):
        raise ValueError(f"v1 prediction identity mismatch for {name}")
    return validate_logits(unit["logits"], len(ids), ("A", "B", "C"))


def read_source_shard(context, source, ids):
    data = json.loads(regular_file(context.shards[source]).read_bytes())
    y = np.asarray(data["labels"])
    if (data["schema"] != 1 or data["source"] != source or data["ids"] != ids.tolist()
            or y.shape != ids.shape or y.dtype.kind not in "iu" or not np.isin(y, (0, 1)).all()):
        raise ValueError(f"invalid source label shard M{source}")
    return y


def variant_parameters(module):
    groups = defaultdict(list)
    for name, param in module.named_parameters():
        groups[name.split(".")[0]].append(param)
    return groups


def decision_basis(model):
    """Pivot the two columns before QR so either branch may be the sole direction."""
    u_mean, u_max = (model.C0.weight[1].detach() - model.C0.weight[0].detach()).chunk(2)
    columns = torch.stack((u_mean, u_max), dim=1).double()
    norms = columns.norm(dim=0)
    order = norms.argsort(descending=True, stable=True)
    q, r = torch.linalg.qr(columns[:, order], mode="reduced")
    tolerance = norms.max() * max(columns.shape) * torch.finfo(columns.dtype).eps
    rank = int((r.diagonal().abs() > tolerance).sum())
    if not rank:
        raise ValueError("frozen head has no nonzero decision direction")
    return u_mean, u_max, q[:, :rank].to(u_mean)


def project(values, q):
    return (values @ q) @ q.T


def safe_ratio(numerator, denominator):
    """Undefined zero-denominator ratios stay missing in summaries."""
    return numerator / torch.where(denominator > 0, denominator, torch.nan)


def node_cosine(left, right):
    return safe_ratio((left * right).sum(dim=-1), left.norm(dim=-1) * right.norm(dim=-1)).clamp(-1, 1)


def finite_mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def describe(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    valid = values[np.isfinite(values)]
    if not len(valid):
        return dict(count=0, undefined=len(values), mean=None, sd=None, median=None, p90=None, p99=None)
    median, p90, p99 = np.quantile(valid, [0.50, 0.90, 0.99])
    return dict(count=len(valid), undefined=len(values), mean=float(valid.mean()), sd=float(valid.std()),
                median=float(median), p90=float(p90), p99=float(p99))


def stratify(grid):
    grid = list(grid)
    return {"macro": grid, "upscale": [(s, t) for s, t in grid if s > t],
            "downscale": [(s, t) for s, t in grid if s < t],
            **{f"source_M{s}": [(src, t) for src, t in grid if src == s] for s in sorted({s for s, _ in grid})}}


def group_units(units):
    grouped = defaultdict(list)
    for unit in sorted(units, key=lambda unit: unit["seed"]):
        grouped[unit["source"], unit["target"]].append(unit)
    return dict(grouped)


def mean_available(values, axis):
    array = np.asarray(values, dtype=np.float64)
    count = np.isfinite(array).sum(axis=axis)
    return np.nansum(array, axis=axis) / np.where(count, count, np.nan)


def paired_summary(grouped, seeds, replicates, extract, *, lower_is_better=False):
    """Average directions equally, resampling checkpoint seeds jointly across their targets."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {source: rng.integers(len(seeds), size=(replicates, len(seeds)))
             for source in sorted({source for source, _ in grouped})}
    estimates, bootstrap = {}, {}
    for direction, units in grouped.items():
        if [unit["seed"] for unit in units] != list(seeds):
            raise ValueError(f"incomplete or misaligned seed grid for {direction}")
        values = np.asarray([extract(unit) for unit in units], dtype=np.float64)
        estimates[direction] = float(mean_available(values, 0))
        bootstrap[direction] = mean_available(values[draws[direction[0]]], 1)

    def summarize(grid):
        values = [estimates[key] for key in grid if np.isfinite(estimates[key])]
        signs = [-value if lower_is_better else value for value in values]
        samples = mean_available([bootstrap[key] for key in grid], 0) if grid else np.array([])
        samples = samples[np.isfinite(samples)]
        return {"mean": finite_mean(values), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()
                if len(samples) else None,
                "wins": sum(value > WIN_TOLERANCE for value in signs),
                "ties": sum(abs(value) <= WIN_TOLERANCE for value in signs),
                "losses": sum(value < -WIN_TOLERANCE for value in signs),
                "unavailable": len(grid) - len(values)}

    return {
        "directions": {direction_name(*direction): summarize([direction]) for direction in grouped},
        "strata": {name: summarize(grid) for name, grid in stratify(grouped).items()},
    }
