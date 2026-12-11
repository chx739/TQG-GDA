"""Stage S references, Stage A fits, and label-free endpoint diagnostics."""
from dataclasses import replace
from time import monotonic

import numpy as np
import torch

from graphcpf_assets import load_graph_shard, torch_bytes, torch_read
from graphcpf_context import chunks
from graphcpf_entry import anchored, hash_bytes, json_bytes
from graphcpf_history import (V3, archive_path, backbone, historical_logits, replay_error, reference_identity,
                              restore_reference, source_assets, static_logits, validate_reference)
from graphcpf_panel import DROP, PROJECT, canonical_pairs, panel, recipe_key
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, unit_name
from graphcpf_train import (covariance, fit_reference, fit_regularized, freeze_pool, logits, mse_per_graph,
                            regularized_model, schedule, source_margin)

def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite diagnostic")
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p90": None}
    median, p90 = np.quantile(values, [.5, .9])
    return {"count": len(values), "mean": float(values.mean()), "median": float(median), "p90": float(p90)}


def cosine(x, y):
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / denominator, -1, 1)) if denominator else None


def ratio(x, y):
    return float(x / y) if y else None


def project(delta, variance):
    vv = (variance * variance).sum(axis=1)
    alpha = np.divide((delta * variance).sum(axis=1), vv, out=np.zeros_like(vv), where=vv > 0)
    parallel = alpha[:, None] * variance
    return parallel, delta - parallel


def state(model):
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


@torch.no_grad()
def initial_errors(pool, models, size):
    errors = dict.fromkeys(models, 0.)
    for ids in chunks(np.arange(len(pool)), size):
        batch = pool.batch(ids)
        for name, model in models.items():
            pred, delta = model.branch(batch)
            err = float((model.margin(batch, pred, delta) - source_margin(batch, model.w_source)).abs().max())
            errors[name] = max(errors[name], err)
    if not all(value < 1e-6 for value in errors.values()):
        raise ArithmeticError(f"Stage A initialization differs from M_ref: {errors}")
    return errors


@torch.no_grad()
def endpoints(pool, models, weight, size):
    rows = {"reference": [], **{name: [] for name in models}}
    for ids in chunks(np.arange(len(pool)), size):
        batch = pool.batch(ids)
        p_s = batch.z + batch.frozen
        r_s = covariance(batch, p_s)
        # Evaluate the independent subtraction identity before rounding either
        # skip addition or covariance to float32. Keep the actual delta and
        # all prediction paths at their original precision.
        diagnostic_batch = replace(batch, x=batch.x.double())
        z64 = batch.z.double()
        r_s64 = covariance(diagnostic_batch, z64 + batch.frozen.double())
        margin = source_margin(batch, weight)
        rows["reference"].append({"margin": margin, "relation": r_s, "variance": covariance(batch, batch.x),
                                  "A_mu_mse": mse_per_graph(batch, batch.z), "M_ref_mse": mse_per_graph(batch, p_s)})
        for name, model in models.items():
            residual = model.psi(batch.z)
            predicted, delta = model.branch(batch, residual=residual)
            relation = covariance(batch, predicted)
            r64 = covariance(diagnostic_batch, z64 + residual.double())
            rows[name].append({"margin": model.margin(batch, predicted, delta), "delta": delta,
                               "relation": relation, "mse": mse_per_graph(batch, predicted),
                               "difference_error": (delta.double() - (r64 - r_s64)).abs().amax(dim=1)})
    return {name: {key: torch.cat([b[key] for b in batches]).cpu().numpy().astype(np.float64)
                   for key in batches[0]} for name, batches in rows.items()}


def describe(pool, rows, models, weight):
    valid = pool.counts >= 2
    reference = rows["reference"]
    diagnostics, parts = {}, {}
    for name, model in models.items():
        row = rows[name]
        delta, a = row["delta"], model.weight.cpu().numpy().astype(np.float64)
        parallel, orthogonal = project(delta, reference["variance"])
        step = delta @ a
        energy = np.square(delta).sum(axis=1)
        part_energy = np.square(parallel).sum(axis=1)
        fraction = np.divide(part_energy, energy, out=np.zeros_like(energy), where=energy > 0)
        delta_norm, ref_norm = np.linalg.norm(delta, axis=1), np.linalg.norm(reference["relation"], axis=1)
        nonzero = valid & (ref_norm > 0)
        diagnostics[name] = {
            "abs_delta_margin": stats(np.abs(step)),
            "abs_source_weight_margin": stats(np.abs(delta @ weight)),
            "abs_u_margin": stats(np.abs(delta @ model.u.cpu().numpy().astype(np.float64))),
            "step_quarter_mean_square": float(np.square(step).mean() / 4),
            "variance_parallel_energy_fraction": stats(fraction[valid]),
            "pooled_variance_parallel_energy_fraction": ratio(part_energy[valid].sum(), energy[valid].sum()),
            "relative_delta_to_reference_l2": stats(delta_norm[nonzero] / ref_norm[nonzero]),
            "pooled_delta_to_reference_l2": ratio(np.linalg.norm(delta_norm[valid]), np.linalg.norm(ref_norm[valid])),
            "difference_max_error": float(row["difference_error"].max()),
        }
        if not diagnostics[name]["difference_max_error"] < 1e-5:
            error = diagnostics[name]["difference_max_error"]
            raise ArithmeticError(f"difference identity exceeds tolerance for {name}: {error:.9g} >= 1e-5")
        parts[name] = (parallel @ a, orthogonal @ a)
    return diagnostics, parts


def analyze(source, target, models, reference, weight, size, recipes, owners):
    src, tgt = [endpoints(pool, models, weight, size) for pool in (source, target)]
    w = weight.cpu().numpy().astype(np.float64)
    src_diag, _ = describe(source, src, models, w)
    tgt_diag, parts = describe(target, tgt, models, w)
    aliases = {f"{tag}_{branch}": f"{owners[recipe_key(recipe)]}_{branch}"
               for tag, recipe in recipes.items() for branch in ("B", "C")}
    prediction = {"M_ref": tgt["reference"]["margin"],
                  **{tag: tgt[owner]["margin"] for tag, owner in aliases.items()}}
    prediction.update({f"{tag}_drop_u": prediction["M_ref"] + tgt[aliases[tag]]["delta"] @ w for tag in DROP})
    for tag in PROJECT:
        for part, margin in zip(("parallel", "orthogonal"), parts[aliases[tag]], strict=True):
            prediction[f"{tag}_d_{part}"] = prediction["M_ref"] + margin

    valid = target.counts > 0
    mse = {tag: tgt["reference"][f"{tag}_mse"][valid] for tag in ("A_mu", "M_ref")}
    mse.update({tag: tgt[owner]["mse"][valid] for tag, owner in aliases.items()})
    mse.update({f"{tag}_C_minus_B": mse[f"{tag}_C"] - mse[f"{tag}_B"] for tag in recipes})
    ref = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in reference.parameters()])
    parameters = {}
    weights = {}
    for tag, model in models.items():
        psi = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in model.psi.parameters()])
        u = model.u.cpu().numpy().astype(np.float64)
        u_norm = np.linalg.norm(u)
        weights[tag] = model.weight.cpu().numpy().astype(np.float64)
        gamma = recipes[tag[:-2]]["gamma_u"]
        parameters[tag] = {"relative_psi_l2": float(np.linalg.norm(psi - ref) / (np.linalg.norm(ref) + 1e-12)),
                           "u_l2": float(u_norm), "relative_u_l2": ratio(u_norm, np.linalg.norm(w)),
                           "source_weight_cosine": cosine(w, weights[tag]),
                           "final_explicit_penalty": 0. if gamma == "inf" else float(gamma / 2 * (u @ u))}
    diagnostics = {
        "parameters": {tag: parameters[owner] for tag, owner in aliases.items()},
        "paired_weight_cosine": {tag: cosine(weights[aliases[f"{tag}_B"]], weights[aliases[f"{tag}_C"]])
                                 for tag in recipes},
        "source": {tag: src_diag[owner] for tag, owner in aliases.items()},
        "target": {tag: tgt_diag[owner] for tag, owner in aliases.items()},
        "source_eligible": int((source.counts > 0).sum()), "source_valid": int((source.counts >= 2).sum()),
        "target_eligible": int(valid.sum()), "target_valid": int((target.counts >= 2).sum()),
        "target_conditional_mse": {tag: stats(values) for tag, values in mse.items()},
    }
    return {tag: logits(value).tolist() for tag, value in prediction.items()}, diagnostics, aliases


def resolve_reference(root, plan, history, train, labels, seed, source, ids, device):
    name = checkpoint_name(seed, source)
    path = archive_path(V3, name)
    digest = history["files"][path]
    identity = reference_identity(history, plan, seed, source, ids)
    if path in history["missing_references"]:
        # Only an absent path may reach this fallback. A corrupt reference fails preflight.
        try:
            (root.parent / path).lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"reference appeared after audit at {path}")
        reference, weight = fit_reference(plan, train, labels, seed, source, device)
        content = torch_bytes({**identity, "psi": state(reference), "w": weight.cpu()})
        provenance = "reconstructed_hash" if hash_bytes(content) == digest else "reconstructed_replay"
    else:
        content = anchored(root.parent / path, digest)
        provenance = "archived"
    record = torch_read(content)
    validate_reference(record, plan, identity)
    return content, provenance, *restore_reference(record, plan, device)


def execute(root, plan, job, source, rosters, graphs, labels, device, output):
    settings, history = plan["settings"], job["history"]
    size = settings["batch_size"]
    ids = rosters[source]
    labels = torch.as_tensor(labels, dtype=torch.float64, device=device)
    recipes = panel(plan, job["recipe"])
    owners = canonical_pairs(plan, job["recipe"])
    first_fit = monotonic()
    for seed in plan["seeds"]:
        name = checkpoint_name(seed, source)
        saved = source_assets(root, history, plan, seed, source)
        model = backbone(root, history, plan, seed, source, device)
        train = freeze_pool(model, graphs, saved, device)
        data, provenance, reference, weight = resolve_reference(root, plan, history, train, labels, seed, source,
                                                                 ids, device)
        digest = hash_bytes(data)
        atomic_write(output / name, data)
        print(f"SOURCE REFERENCE M{source} seed={seed} sha256={digest} provenance={provenance}", flush=True)
        train.cache_reference(reference, size, weight)
        for target, target_ids in rosters.items():
            if source == target:
                continue
            raw = load_graph_shard(root, target, target_ids, job["graphs"][str(target)][1])
            test = freeze_pool(model, raw, saved, device)
            test.cache_reference(reference, size, weight)
            unit = unit_name(seed, source, target)
            archived = historical_logits(root, history, unit)
            replay = {"A_mu": replay_error(logits(test.mean.cpu().numpy()), archived["A_mu"], f"{unit}:A_mu"),
                      "M_ref": replay_error(logits(test.frozen_margin.cpu().numpy()), archived["M_ref"],
                                            f"{unit}:M_ref")}
            models = {f"{tag}_{branch}": regularized_model(reference, weight, gamma, target=branch == "C")
                      for (gamma, _), tag in owners.items() for branch in ("B", "C")}
            init_s, init_t = [initial_errors(pool, models, size) for pool in (train, test)]
            # The RNG seed and batch sampler are exactly those of the matched historical pair.
            schedules = {lr: tuple(schedule(len(train), {**settings, "lr": lr}, [seed, source, target], len(test)))
                         for _, lr in owners}
            for tag, adapted in models.items():
                gamma, lr = recipe_key(recipes[tag[:-2]])
                fit_regularized(adapted, train, test, labels, schedules[lr], {**settings, "lr": lr}, gamma)
                if first_fit is not None:
                    print(f"BLIND FIRST FIT M{source} seconds={monotonic() - first_fit:.2f}", flush=True)
                    first_fit = None
            prediction, diagnostics, aliases = analyze(train, test, models, reference, weight, size, recipes, owners)
            for branch in ("B", "C"):
                tag = f"gamma_0_{branch}"
                replay[tag] = replay_error(prediction[tag], archived[f"{branch}3_rho0"], f"{unit}:{tag}")
            adapter = torch_bytes({"schema": 1, "seed": seed, "source": source, "target": target,
                                   "reference_sha256": digest, "aliases": aliases,
                                   "models": {k: state(v) for k, v in models.items()}})
            atomic_write(output / adapter_name(seed, source, target), adapter)
            atomic_write(output / unit, json_bytes({
                "schema": 1, "stage": "stage1b", "seed": seed, "source": source, "target": target,
                "ids": target_ids.tolist(), "checkpoint_sha256": job["history"]["files"][
                    archive_path("GraphCPF-v1", checkpoint_name(seed, source))],
                "reference_sha256": digest, "reference_provenance": provenance, "adapter_sha256": hash_bytes(adapter),
                "logits": {**static_logits(archived), **prediction},
                "diagnostics": {**diagnostics, "historical_max_errors": replay,
                                "optimizer_steps": len(schedules[.001]), "unique_paired_fits": len(owners),
                                "initial_max_error": {tag: max(init_s[k], init_t[k]) for tag, k in aliases.items()}},
            }))
        print(f"BLIND SOURCE stage1b M{source} seed={seed} units={len(rosters)-1}", flush=True)
