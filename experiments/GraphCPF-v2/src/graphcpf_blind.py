"""Source-scoped, label-isolated training and blind predictions."""
from io import BytesIO
import json

import numpy as np
import torch

from graphcpf_adapt import (configure_torch, fit_adapter, fit_mean_head, inference, initial_adapters, mean_margins,
                           paired_steps)
from graphcpf_context import cache_graphs, contexts, freeze_graphs, make_source, source_coordinates
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_entry import hash_bytes, json_bytes, regular_file
from graphcpf_protection import protected_paths
from graphcpf_seal import reference_bytes, verify_reference
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, unit_name


def read_shard(root, plan, source, ids):
    _, shards = protected_paths(root, plan)
    row = json.loads(regular_file(shards[source]).read_bytes())
    labels = np.asarray(row["labels"])
    if (row["schema"] != 1 or row["source"] != source or row["ids"] != ids.tolist()
            or labels.shape != ids.shape or labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all()):
        raise ValueError("invalid source label shard")
    return labels


def stats(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite blind diagnostic")
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9])
    return {"count": len(values), "mean": float(values.mean()), "median": float(median),
            "p10": float(p10), "p90": float(p90)}


def cosines(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    valid = denom > 0
    return np.clip((x[valid] * y[valid]).sum(axis=-1) / denom[valid], -1, 1)


def relationship_diagnostics(rows, valid):
    var = rows["B_var"]["relations"][valid]
    b, c = (rows[name]["relations"][valid] for name in ("B_2", "C_2"))
    denominator = np.linalg.norm(b, axis=-1)
    nonzero = denominator > 0
    return {
        "eligible_graphs": int(valid.sum()),
        "variance_cosine": {name: stats(cosines(row["relations"][valid], var))
                            for name, row in rows.items() if name != "B_var"},
        "B_2_C_2_cosine": stats(cosines(b, c)),
        "C_2_minus_B_2_relative_l2": stats(np.linalg.norm((c - b)[nonzero], axis=-1) / denominator[nonzero]),
    }


def diagnostics(source_graphs, target_graphs, source, target, models, init_error):
    edged_s = np.asarray([len(g.centers) for g in source_graphs])
    edged_t = np.asarray([len(g.centers) for g in target_graphs])
    weights = {name: model.w_R.detach().cpu().numpy() for name, model in models.items()}
    weight_cosine = cosines(weights["B_2"][None, :], weights["C_2"][None, :])
    mids = target["C_2"]["margins"] - target["B_2"]["margins"]
    return {
        "target_context_applicable": bool((edged_t > 0).any()),
        "variance_collapse": {"source": relationship_diagnostics(source, edged_s >= 2),
                              "target": relationship_diagnostics(target, edged_t >= 2)},
        "target_conditional_mse": {name: stats(row["mse"][edged_t > 0]) for name, row in target.items()
                                   if name != "B_var"},
        "margin_transfer": {
            "init_equivalence_max_abs": init_error,
            "wr_l2": {name: float(np.linalg.norm(weight)) for name, weight in weights.items()},
            "B_2_C_2_wr_cosine": float(weight_cosine[0]) if len(weight_cosine) else None,
            "target_abs_relation_margin": {name: stats(np.abs(target[name]["relations"] @ weight))
                                           for name, weight in weights.items()},
            "target_abs_C_2_minus_B_2_margin": stats(np.abs(mids)),
            "source_constant_bias": {name: float(source[name]["relations"].mean(axis=0) @ weight)
                                     for name, weight in weights.items()},
        },
    }


def historical_logits(root, plan, reference, seed, source, target, ids):
    row = json.loads(reference_bytes(root, plan, reference, unit_name(seed, source, target)))
    if ((row["seed"], row["source"], row["target"]) != (seed, source, target) or row["ids"] != ids.tolist()
            or row["checkpoint_sha256"] != reference["artifacts"][checkpoint_name(seed, source)]):
        raise ValueError("historical A_0 predictions do not align with the unit")
    logits = np.asarray(row["logits"]["A"], dtype=np.float64)
    if logits.shape != (len(ids), 2) or not np.isfinite(logits).all():
        raise ValueError("invalid historical A_0 predictions")
    return logits.tolist()


def write_unit(root, own_stage, plan, reference, seed, source, target, ids, head, coords,
               source_cache, target_cache, source_mean, target_mean, labels, device):
    settings = plan["graphcpf"]
    pilot = [source, target] in plan["pilot_directions"]
    models = initial_adapters(settings, [len(v) for v in plan["edge_categories"]],
                              seed, pilot, device)
    size = settings["batch_size"]
    init_error = {name: 0.0 for name in models}
    for graphs, means in ((source_cache, source_mean), (target_cache, target_mean)):
        initial = inference(models, graphs, means, size, device)
        for name in models:
            error = float(np.max(np.abs(initial[name]["margins"] - means)))
            init_error[name] = max(init_error[name], error)
    if max(init_error.values()) >= 1e-6:
        raise ArithmeticError("zero-initialized adapters must equal the frozen Mean head")
    applicable = any(len(graph.centers) for graph in target_cache)
    schedule = tuple(paired_steps(len(source_cache), len(target_cache), settings, [seed, source, target]))
    for name, model in models.items():
        fit_adapter(name, model, source_cache, target_cache, source_mean, labels, schedule,
                    settings, device, applicable)
    source_out = inference(models, source_cache, source_mean, size, device)
    target_out = inference(models, target_cache, target_mean, size, device)
    diagnostic = diagnostics(source_cache, target_cache, source_out, target_out, models, init_error)
    preds = {name: np.column_stack((np.zeros(len(ids)), row["margins"])).tolist()
             for name, row in target_out.items()}
    preds["A_0"] = historical_logits(root, plan, reference, seed, source, target, ids)
    snapshot = BytesIO()
    torch.save({
        "schema": 2, "seed": seed, "source": source, "target": target, "coordinates": coords.state_dict(),
        "mean_head": torch.from_numpy(head), "adapters": {
            name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
            for name, model in models.items()
        },
    }, snapshot)
    adapter = snapshot.getvalue()
    atomic_write(own_stage / adapter_name(seed, source, target), adapter)
    row = {
        "schema": 2, "seed": seed, "source": source, "target": target, "ids": ids.tolist(), "logits": preds,
        "optimizer_steps": len(schedule), "checkpoint_sha256": reference["artifacts"][checkpoint_name(seed, source)],
        "adapter_sha256": hash_bytes(adapter), "diagnostics": diagnostic,
    }
    atomic_write(own_stage / unit_name(seed, source, target), json_bytes(row))


def run_worker(root, own_stage, args, plan):
    configure_torch(args.device)
    reference = verify_reference(root, plan)
    source = args.source
    rosters = load_rosters(root.parents[1], plan)
    ids = rosters[source]
    labels = read_shard(root, plan, source, ids)
    inputs = GraphInputs(plan)
    source_graphs = inputs.graphs(ids)
    settings = plan["graphcpf"]
    # D3c extracted raw Mean with v1's frozen GINE and batches of 64.
    frozen_batch = 64
    for seed in plan["seeds"]:
        ckpt = reference_bytes(root, plan, reference, checkpoint_name(seed, source))
        data = torch.load(BytesIO(ckpt), weights_only=True, map_location="cpu")
        backbone = make_source(plan)
        backbone.load_state_dict(data["model"], strict=True)
        backbone.to(args.device).freeze()
        frozen = freeze_graphs(backbone, source_graphs, frozen_batch, args.device)
        head = fit_mean_head(np.stack([g.mean.numpy() for g in frozen]), labels, settings)
        source_mean = mean_margins(frozen, head)
        coords, states = source_coordinates(backbone, frozen, settings, seed, args.device, frozen_batch)
        source_cache = cache_graphs(frozen, states, coords)
        for target, target_ids in rosters.items():
            if target == source:
                continue
            frozen_target = freeze_graphs(backbone, inputs.graphs(target_ids), frozen_batch, args.device)
            target_mean = mean_margins(frozen_target, head)
            target_states = contexts(backbone, frozen_target, coords.replacement, args.device, frozen_batch)
            target_cache = cache_graphs(frozen_target, target_states, coords)
            write_unit(root, own_stage, plan, reference, seed, source, target, target_ids, head, coords,
                       source_cache, target_cache, source_mean, target_mean, labels, args.device)
        print(f"BLIND SOURCE M{source} seed={seed} units={len(rosters) - 1}", flush=True)
