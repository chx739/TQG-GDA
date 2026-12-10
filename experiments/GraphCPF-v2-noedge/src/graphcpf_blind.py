"""Source-scoped paired no-edge training and unlabeled counterfactual publication."""
from io import BytesIO
import json

import numpy as np
import torch

from graphcpf_adapt import Adapter, configure_torch, fit_adapter, inference, initial_pair, mean_margins, paired_steps
from graphcpf_context import cache_graphs, cache_no_edge, contexts, freeze_graphs
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_diagnostics import PAIR, decompose
from graphcpf_entry import hash_bytes, json_bytes, regular_file
from graphcpf_protection import protected_paths
from graphcpf_replay import (ARCHIVED_MODELS, FROZEN_BATCH, REPLAY_TOLERANCE, coordinates, load_backbone,
                             load_snapshot, logits, max_error, reference_unit, replay_edges, require_same_source)
from graphcpf_seal import verify_reference
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, unit_name


def read_shard(root, plan, source, ids):
    _, shards = protected_paths(root, plan)
    row = json.loads(regular_file(shards[source]).read_bytes())
    labels = np.asarray(row["labels"])
    if (row["schema"] != 1 or row["source"] != source or row["ids"] != ids.tolist()
            or labels.shape != ids.shape or labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all()):
        raise ValueError("invalid source label shard")
    return labels


def fit_no_edge(plan, seed, source, target, train, test, mean_s, mean_t, labels, device):
    settings = plan["graphcpf"]
    models = initial_pair(settings, [len(v) for v in plan["edge_categories"]], seed, device)
    init_error = {name: 0.0 for name in models}
    for graphs, means in ((train, mean_s), (test, mean_t)):
        for name, values in inference(models, graphs, means, settings["batch_size"], device).items():
            if name in models:
                init_error[name] = max(init_error[name], max_error(logits(values["margins"]), logits(means)))
    if max(init_error.values()) >= REPLAY_TOLERANCE:
        raise ArithmeticError("zero-initialized adapters must equal the frozen Mean head")
    schedule = tuple(paired_steps(len(train), len(test), settings, [seed, source, target]))
    for name, model in models.items():
        fit_adapter(name, model, train, test, mean_s, labels, schedule, settings, device)
        model.requires_grad_(False)
    return models, init_error, len(schedule)


def batch_views(backbone, frozen, coords, device):
    states = contexts(backbone, frozen, coords.replacement, device, FROZEN_BATCH)
    return cache_no_edge(frozen, states, coords), cache_graphs(frozen, states, coords)


def write_unit(root, own_stage, plan, references, seed, source, target, source_ids, target_ids,
               saved, backbone, inputs, train, train_routed, mean_s, labels, device):
    settings = plan["graphcpf"]
    batch_size = settings["batch_size"]
    historical = reference_unit(root, plan, references, seed, source, target, target_ids)
    frozen_t = freeze_graphs(backbone, inputs.graphs(target_ids), FROZEN_BATCH, device)
    head = saved["mean_head"].numpy()
    mean_t = mean_margins(frozen_t, head)
    test, test_routed = batch_views(backbone, frozen_t, coordinates(saved), device)
    edges, target_out, replay = replay_edges(plan, saved, historical, frozen_t, test_routed, device)
    no_edge, init_error, steps = fit_no_edge(plan, seed, source, target, train, test, mean_s, mean_t, labels, device)
    variance = Adapter("B_var", settings, []).to(device).requires_grad_(False).eval()
    source_out = inference(edges, train_routed, mean_s, batch_size, device)
    for out, graphs, means in ((source_out, train, mean_s), (target_out, test, mean_t)):
        fitted = inference({**no_edge, "variance": variance}, graphs, means, batch_size, device)
        out.update({name: fitted[name] for name in PAIR})
        out["variance"] = fitted["variance"]["relations"]
    target_out["batch_size"] = batch_size
    counts = [np.array([len(g.centers) for g in graphs], dtype=np.int64) for graphs in (train, test)]
    predictions, diagnostics, distributions = decompose(source_out, target_out, *counts, {**edges, **no_edge}, device)
    predictions.update({name: logits(target_out[name]["margins"]) for name in PAIR})
    predictions.update({name: historical["logits"][name] for name in ARCHIVED_MODELS})
    if "B_no_edge" in historical["logits"]:
        old = historical["logits"]["B_no_edge"]
        diagnostics["historical_pilot_B_max_logit_error"] = max_error(predictions["B_no_edge"], old)
        if diagnostics["historical_pilot_B_max_logit_error"] >= REPLAY_TOLERANCE:
            raise ArithmeticError("historical pilot B_no_edge failed parity")
        predictions["B_no_edge_historical"] = old
    diagnostics["historical_replay_max_logit_error"] = replay
    diagnostics["zero_init_max_logit_error"] = init_error
    diagnostics["mean_head_matches_archive"] = True

    name = adapter_name(seed, source, target)
    backbone_sha = references["v1"]["artifacts"][checkpoint_name(seed, source)]
    historical_sha = references["v2"]["artifacts"][name]
    snapshot = BytesIO()
    torch.save({
        "schema": 3, "seed": seed, "source": source, "target": target,
        "checkpoint_sha256": backbone_sha, "historical_adapter_sha256": historical_sha,
        "source_ids": torch.from_numpy(source_ids), "target_ids": torch.from_numpy(target_ids),
        "coordinates": saved["coordinates"], "mean_head": saved["mean_head"],
        "adapters": {name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
                     for name, model in no_edge.items()},
        "distributions": distributions,
    }, snapshot)
    adapter = snapshot.getvalue()
    atomic_write(own_stage / name, adapter)
    row = {
        "schema": 3, "seed": seed, "source": source, "target": target, "ids": target_ids.tolist(),
        "logits": {key: np.asarray(value).tolist() for key, value in predictions.items()},
        "optimizer_steps_per_adapter": steps,
        "checkpoint_sha256": backbone_sha, "historical_adapter_sha256": historical_sha,
        "adapter_sha256": hash_bytes(adapter), "diagnostics": diagnostics,
    }
    atomic_write(own_stage / unit_name(seed, source, target), json_bytes(row))
    return replay, diagnostics.get("historical_pilot_B_max_logit_error")


def run_worker(root, own_stage, args, plan):
    configure_torch(args.device)
    references = verify_reference(root, plan)
    source = args.source
    rosters = load_rosters(root.parents[1], plan)
    ids = rosters[source]
    labels = read_shard(root, plan, source, ids)
    inputs = GraphInputs(plan)
    source_graphs = inputs.graphs(ids)
    targets = [target for target in rosters if target != source]
    for seed in plan["seeds"]:
        first = load_snapshot(root, plan, references, seed, source, targets[0])
        backbone = load_backbone(root, plan, references, seed, source, args.device)
        frozen = freeze_graphs(backbone, source_graphs, FROZEN_BATCH, args.device)
        mean_s = mean_margins(frozen, first["mean_head"].numpy())
        train, train_routed = batch_views(backbone, frozen, coordinates(first), args.device)
        replay_errors, pilot_errors = [], []
        for target in targets:
            saved = load_snapshot(root, plan, references, seed, source, target)
            require_same_source(first, saved)
            replay, pilot = write_unit(root, own_stage, plan, references, seed, source, target, ids,
                                       rosters[target], saved, backbone, inputs, train, train_routed,
                                       mean_s, labels, args.device)
            replay_errors.extend(replay.values())
            if pilot is not None:
                pilot_errors.append(pilot)
        print(f"BLIND SOURCE M{source} seed={seed} units={len(targets)} "
              f"edge_max_error={max(replay_errors):.9g} pilot_max_error={max(pilot_errors, default=None)}", flush=True)

