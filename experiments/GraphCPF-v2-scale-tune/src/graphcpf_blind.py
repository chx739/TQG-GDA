"""GraphCPF blind worker computation for the three target-facing stages."""
import json

import numpy as np
import torch

from graphcpf_adapt import Adapter, fit_adapter, inference, initial_pair, mean_margins, paired_steps
from graphcpf_assets import load_graph_shard, torch_bytes, torch_read
from graphcpf_context import cache_no_edge, contexts, make_source
from graphcpf_diagnostics import PARTS, SWAPS, analyze, to_tensors
from graphcpf_entry import anchored, hash_bytes, json_bytes
from graphcpf_fit import CenterStatistics, a0_logits, fit_mean_head, fit_source, freeze_source, logits, settings_for, source_statistics
from graphcpf_history import NOEDGE, V1, V2, load_historical
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, unit_name


def model_state(model):
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def historical_backbone(root, inventory, plan, seed, source, device):
    data = load_historical(root, inventory, V1, checkpoint_name(seed, source), tensor=True)
    if (data["schema"], data["seed"], data["source"]) != (1, seed, source):
        raise ValueError("historical source checkpoint identity mismatch")
    model = make_source(plan, 64)
    model.load_state_dict(data["model"], strict=True)
    return model.to(device).freeze()


def pair_recipes(stage, plan, tuned):
    default = plan["scale_tune"]["default"]
    if stage == "stage2":
        return {"default": default}
    rows = {"tuned": tuned}
    if stage == "stage1b":
        rows.update({f"gamma_{g:g}": {**tuned, "gamma_R": g}
                     for g in plan["scale_tune"]["A1"]["gamma_R"] if g != tuned["gamma_R"]})
        rows.update({f"lambda_{v:g}": {**tuned, "lambda": v}
                     for v in plan["scale_tune"]["A2"]["lambda"] if v != tuned["lambda"]})
        rows["bridge"] = default
    return rows


def variant_names(stage, plan, tuned):
    names = {"A_0", "A_mu"}
    for key in pair_recipes(stage, plan, tuned):
        names.update({f"{key}_{variant}" for variant in ("B", "C")})
    if stage == "stage2":
        names.add("B_var")
    else:
        names.update({f"tuned_{name}" for name in SWAPS})
        names.update({f"tuned_{name}_{part}" for name in ("B", "C") for part in PARTS})
    if stage == "stage1b":
        names.update({"bridge_B_var", "historical_B_var", "historical_B", "historical_C"})
    return names


def historical_unit(root, job, seed, source, target, ids, mean_t, saved):
    inventory = job["history"]
    name = unit_name(seed, source, target)
    old = load_historical(root, inventory, NOEDGE, name)
    snap = load_historical(root, inventory, V2, adapter_name(seed, source, target), tensor=True)
    if (old["seed"], old["source"], old["target"], old["ids"]) != (seed, source, target, ids.tolist()):
        raise ValueError("historical no-edge unit identity mismatch")
    if (snap["schema"], snap["seed"], snap["source"], snap["target"]) != (2, seed, source, target):
        raise ValueError("archived Mean checkpoint identity mismatch")
    if not torch.equal(snap["mean_head"], saved["mean_head"]):
        raise ValueError("historical Mean heads differ across directions")
    for key in ("replacement", "mu2", "sigma2"):
        actual, expected = snap["coordinates"][key], saved["coordinates"][key]
        if not (torch.equal(actual, expected) if torch.is_tensor(actual) else actual == expected):
            raise ValueError("historical center statistics differ across directions")
    replay = logits(mean_t)
    anchor = np.asarray(old["logits"]["A_mu"])
    if anchor.shape != replay.shape or not np.isfinite(anchor).all():
        raise ValueError(f"invalid historical A_mu logits for {name}")
    error = float(np.max(np.abs(replay - anchor)))
    if not error < 1e-6:
        raise ArithmeticError(f"historical A_mu replay error {error} for {name}")
    return {name: old["logits"][old_name] for name, old_name in (
        ("A_0", "A_0"), ("A_mu", "A_mu"), ("historical_B_var", "B_var"),
        ("historical_B", "B_no_edge"), ("historical_C", "C_no_edge"))}, error


def cache(backbone, frozen, coords, device):
    return cache_no_edge(frozen, contexts(backbone, frozen, coords.replacement, device, 64), coords)


def fit_pair(plan, settings, train, test, mean_s, mean_t, labels, seed, source, target, device):
    models = initial_pair(settings, [len(v) for v in plan["edge_categories"]], seed, device)
    errors = {}
    for graphs, means in ((train, mean_s), (test, mean_t)):
        found = inference(models, graphs, means, settings["batch_size"], device)
        for name in models:
            error = float(np.max(np.abs(found[name]["margins"] - means)))
            if not error < 1e-6:
                raise ArithmeticError("zero-initialized adapter differs from its Mean head")
            errors[name] = max(errors.get(name, 0), error)
    schedule = tuple(paired_steps(len(train), len(test), settings, [seed, source, target]))
    for name, model in models.items():
        fit_adapter(name, model, train, test, mean_s, labels, schedule, settings, device)
        model.requires_grad_(False)
    return dict(zip(("B", "C"), models.values(), strict=True)), errors, schedule


def write_unit(root, output, plan, job, seed, source, target, source_ids, target_ids, checkpoint_digest,
               model, saved, train, frozen_s, target_graphs, labels, device):
    stage, width = job["stage"], 64 if job["stage"] == "stage1b" else 128
    coords = CenterStatistics.restore(saved["coordinates"])
    frozen_t = freeze_source(model, target_graphs, device)
    test = cache(model, frozen_t, coords, device)
    head = saved["mean_head"].numpy()
    mean_s, mean_t = (mean_margins(frozen, head) for frozen in (frozen_s, frozen_t))
    default_recipe = plan["scale_tune"]["default"]
    default = settings_for(plan, width, default_recipe)
    size = default["batch_size"]
    variance = Adapter("B_var", default).to(device)
    var_s, var_t = [inference({"B_var": variance}, graphs, means, size, device)["B_var"]["relations"]
                    .astype(np.float64) for graphs, means in ((train, mean_s), (test, mean_t))]
    predictions = {"A_0": a0_logits(model, frozen_t, device), "A_mu": logits(mean_t)}
    diagnostics, states, distributions = {}, {}, {}
    if stage == "stage1b":
        old, error = historical_unit(root, job, seed, source, target, target_ids, mean_t, saved)
        predictions.update(old)
        diagnostics["historical_A_mu_max_error"] = error
    fitted = {}
    for name, recipe in pair_recipes(stage, plan, job["recipe"]).items():
        key = json_bytes(recipe)
        if key not in fitted:
            settings = settings_for(plan, width, recipe)
            fitted[key] = fit_pair(plan, settings, train, test, mean_s, mean_t, labels, seed, source, target, device)
        models, errors, schedule = fitted[key]
        pred, diag, raw = analyze(models, train, test, mean_s, mean_t, var_s, var_t, size, device,
                                  controls=name == "tuned")
        predictions.update({f"{name}_{tag}": value for tag, value in pred.items()})
        diagnostics[name] = {**diag, "zero_init_max_error": errors, "optimizer_steps": len(schedule), "recipe": recipe}
        states[name] = {tag: model_state(adapter) for tag, adapter in models.items()}
        distributions[name] = to_tensors(raw)
    if stage in ("stage1b", "stage2"):
        name = "bridge_B_var" if stage == "stage1b" else "B_var"
        _, _, variance_schedule = fitted[json_bytes(default_recipe)]
        fit_adapter("B_var", variance, train, test, mean_s, labels, variance_schedule, default, device)
        pred, diag, raw = analyze({"B_var": variance}, train, test, mean_s, mean_t, var_s, var_t, size, device,
                                  controls=False)
        predictions[name] = pred["B_var"]
        diagnostics[name] = {**diag, "recipe": default_recipe, "optimizer_steps": len(variance_schedule)}
        states[name] = model_state(variance)
        distributions[name] = to_tensors(raw)
    adapter = torch_bytes({"schema": 1, "stage": stage, "seed": seed, "source": source, "target": target,
                           "source_ids": torch.from_numpy(source_ids), "target_ids": torch.from_numpy(target_ids),
                           "checkpoint_sha256": checkpoint_digest, "adapters": states,
                           "diagnostic_distributions": distributions})
    atomic_write(output / adapter_name(seed, source, target), adapter)
    atomic_write(output / unit_name(seed, source, target), json_bytes({
        "schema": 1, "stage": stage, "seed": seed, "source": source, "target": target, "ids": target_ids.tolist(),
        "checkpoint_sha256": checkpoint_digest, "adapter_sha256": hash_bytes(adapter),
        "logits": {name: np.asarray(values).tolist() for name, values in predictions.items()},
        "diagnostics": diagnostics,
    }))


def run_stage(root, output, plan, job, source, rosters, source_graphs, labels, device):
    stage = job["stage"]
    targets = [t for t in plan["domains"] if t != source]
    ids = rosters[source]
    for seed in plan["seeds"]:
        name = checkpoint_name(seed, source)
        if stage == "stage1b":
            model = historical_backbone(root, job["history"], plan, seed, source, device)
            digest = job["history"][f"{V1}/results/blind/{name}"]
            saved = load_historical(root, job["history"], V2, adapter_name(seed, source, targets[0]), tensor=True)
            frozen = freeze_source(model, source_graphs, device)
        elif stage == "stage2":
            model, trace = fit_source(source_graphs, labels, plan, seed, device)
            frozen = freeze_source(model, source_graphs, device)
            head = fit_mean_head(np.stack([g.mean.numpy() for g in frozen]), labels, plan["graphcpf"])
            saved = {"schema": 1, "width": 128, "seed": seed, "source": source,
                     "ids": torch.from_numpy(ids), "model": model_state(model),
                     "mean_head": torch.from_numpy(head), "source_ce": trace,
                     "coordinates": source_statistics(frozen, plan["graphcpf"]).snapshot()}
            contents = torch_bytes(saved)
            atomic_write(output / name, contents)
            digest = hash_bytes(contents)
            print(f"SOURCE CHECKPOINT stage2 M{source} seed={seed} sha256={digest}", flush=True)
        else:
            digest = job["stage2_checkpoints"][name]
            saved = torch_read(anchored(root / "results/stage2" / name, digest))
            if (saved["schema"], saved["width"], saved["seed"], saved["source"], saved["ids"].tolist()) != (
                1, 128, seed, source, ids.tolist()
            ):
                raise ValueError("stage2 checkpoint identity mismatch")
            model = make_source(plan, 128)
            model.load_state_dict(saved["model"], strict=True)
            model = model.to(device).freeze()
            frozen = freeze_source(model, source_graphs, device)
        train = cache(model, frozen, CenterStatistics.restore(saved["coordinates"]), device)
        # No target graph is opened before this source's backbone and Mean
        # head have been loaded or trained, frozen, and assigned a digest.
        for target in targets:
            target_graphs = load_graph_shard(root, target, rosters[target], job["graphs"][str(target)][1])
            write_unit(root, output, plan, job, seed, source, target, ids, rosters[target], digest,
                       model, saved, train, frozen, target_graphs, labels, device)
        print(f"BLIND SOURCE {stage} M{source} seed={seed} units={len(targets)}", flush=True)
