"""Replay the exact pinned baseline predictors using only unlabeled graph inputs."""
import numpy as np
import torch

from assets import (CV_LOCK, archived_json, archived_tensor, load_backbone,
                    source_key, unit_key)
from graphcpf_context import cache_no_edge, chunks, contexts, freeze_graphs
from graphcpf_train import Conditioner, Coordinates, Pool, regularized_model
from pool_heads import native_margins, raw_features

B_KEY = "V3_g0p01_B"
C_KEY = "V3_g0p01_C"
CT_KEY = "V3_g0p01_C_T"


def settings(config, width):
    return {**config["settings"], "d": width, "hidden": config["widths"][str(width)]}


def reference(config, seed, source, device):
    stored = archived_tensor(config["pooled_ref"][source_key(seed, source)])
    if stored["key"] != ("U0", "R1", source, seed):
        raise ValueError("historical reference identity mismatch")
    coords = stored["coordinates"]
    center = Coordinates(coords["replacement"], coords["mu"].numpy(), coords["sigma"])
    head = stored["head"].numpy()
    if head.shape != (65,) or stored["w"].shape != (64,) or center.replacement.shape != (64,):
        raise ValueError("historical reference shape mismatch")
    if stored["scales"]["R1"] != 1:
        raise ValueError("archived R1 does not use raw Mean")
    psi = Conditioner(settings(config, 64))
    psi.load_state_dict(stored["psi"], strict=True)
    return center, head, psi.to(device).eval().requires_grad_(False), stored["w"].to(device)


def target_archive(config, seed, source, target, ids):
    key = unit_key(seed, source, target)
    entry = archived_tensor(config["pooled_adapt"][key])
    payload = archived_json(config["pooled_payload"][key])
    if ((entry["key"], entry["target"], entry["reference_sha256"]) != (
            ("U0", "R1", source, seed), target, config["pooled_ref"][source_key(seed, source)][1])
            or (payload["seed"], payload["source"], payload["target"], payload["ids"]) != (
                seed, source, target, ids.tolist())):
        raise ValueError("historical pair binding mismatch")
    return entry, payload


def temperature(config, seed, source):
    lock = archived_json([CV_LOCK, config["historical_pins"][CV_LOCK]])
    value = lock["sources"][str(source)]["temperatures"]["U0+R1"]["per_seed"][str(seed)]
    if not np.isfinite(value) or value <= 0:
        raise ValueError("invalid frozen temperature")
    return value


def original_mean(frozen):
    return np.stack([g.full.numpy().astype(np.float64).sum(axis=0) / len(g.full) for g in frozen])


def pool_for(model, frozen, coords, head, device):
    caches = cache_no_edge(frozen, contexts(model, frozen, coords.replacement, device, 64), coords)
    features = original_mean(frozen)
    return Pool(caches, features @ head[:-1] + head[-1], device), caches


@torch.no_grad()
def model_margins(model, pool):
    result = []
    for ids in chunks(np.arange(len(pool)), 64):
        batch = pool.batch(ids)
        result.append(model.margin(batch, *model.branch(batch)).cpu().numpy())
    return np.concatenate(result)


def restore_pair(psi, weight, stored, key, gamma):
    model = regularized_model(psi, weight, gamma, target=key == C_KEY)
    model.load_state_dict(stored["state"][key], strict=True)
    return model.eval().requires_grad_(False)


def error(actual, expected, location, tolerance):
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{location}: wrong replay shape or nonfinite values")
    result = float(np.max(np.abs(actual - expected)))
    if result >= tolerance:
        raise ArithmeticError(f"{location}: maximum replay error {result:.17g} >= {tolerance}")
    return result


@torch.no_grad()
def old_native(model, frozen, device):
    parts = []
    for group in chunks(frozen, 64):
        sizes = tuple(len(row.full) for row in group)
        parts.append(model.classify(torch.cat([row.full for row in group]).to(device), sizes).cpu().numpy())
    return np.concatenate(parts).astype(np.float64)


def replay_source(config, source, ids_by_domain, graphs_by_domain, device):
    result = {}
    for seed in config["seeds"]:
        for width in (64, 128):
            model, saved = load_backbone(config, width, seed, source, ids_by_domain[source], device)
            if width == 64:
                coords, head, psi, weight = reference(config, seed, source, device)
                temp = temperature(config, seed, source)
            for target, ids in ids_by_domain.items():
                if source == target:
                    continue
                key = unit_key(seed, source, target)
                graphs = graphs_by_domain[target]
                frozen = freeze_graphs(model, graphs, 64, device)
                if width == 128:
                    old = archived_json(config["old_width_payload"][key])
                    if (old["stage"], old["seed"], old["source"], old["target"], old["ids"], old["checkpoint_sha256"]) != (
                            "stage2", seed, source, target, ids.tolist(), config["checkpoint"][source_key(seed, source)]["128"][1]):
                        raise ValueError(f"D128 historical replay identity mismatch: {key}")
                    head = saved["mean_head"].numpy()
                    mean = np.stack([g.mean.numpy() for g in frozen]) @ head[:-1] + head[-1]
                    native = old_native(model, frozen, device)
                    comparisons = {"A0": (native, old["logits"]["A_0"]),
                                   "A_mu": (mean, np.asarray(old["logits"]["A_mu"])[:, 1])}
                else:
                    entry, payload = target_archive(config, seed, source, target, ids)
                    target_pool, _ = pool_for(model, frozen, coords, head, device)
                    target_pool.cache_reference(psi, 64, weight)
                    margins = payload["adaptation"]["U0+R1"]
                    native = native_margins(model, graphs, device)
                    b, c = (model_margins(restore_pair(psi, weight, entry, arm, config["optimizer"]["gamma"]), target_pool)
                            for arm in (B_KEY, C_KEY))
                    comparisons = {
                        "A0": (native, payload["grid"]["U0+R0"]),
                        "A_mu": (target_pool.mean.cpu().numpy(), payload["grid"]["U0+R1"]),
                        "M_ref": (target_pool.frozen_margin.cpu().numpy(), margins["M_ref"]),
                        "B_pair": (b, margins[B_KEY]), "C": (c, margins[C_KEY]),
                        "C_T": (c / temp, margins[CT_KEY]),
                    }
                result[f"D{width}/{key}"] = {
                    name: error(actual, expected, f"D{width}/{key}/{name}", config["numerics"]["replay_error"])
                    for name, (actual, expected) in comparisons.items()
                }
    return result
