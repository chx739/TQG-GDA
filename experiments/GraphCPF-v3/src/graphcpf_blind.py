"""Stage S references, Stage A fits, and label-free endpoint diagnostics."""
from dataclasses import replace
from math import ceil

import numpy as np
import torch

from graphcpf_assets import load_graph_shard, torch_bytes, torch_read
from graphcpf_context import chunks
from graphcpf_entry import anchored, hash_bytes, json_bytes
from graphcpf_history import STATIC, archive_path, backbone, historical_logits, replay_error, V1
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, unit_name
from graphcpf_train import (Adaptation, Conditioner, PAIRS, VARIANTS, covariance, fit_adaptation,
                            fit_reference, freeze_pool, logits, mse_per_graph, schedule, source_margin)

DROP = ("B3", "C3", "B3_rho0", "C3_rho0")
PROJECT = ("B3", "C3")
SWAP = ("V2_cont_w_B_r_C", "V2_cont_w_C_r_B")
PREDICTIONS = {*STATIC, "M_ref", *VARIANTS, *SWAP, *(f"{tag}_drop_u" for tag in DROP),
               *(f"{tag}_d_{part}" for tag in PROJECT for part in ("parallel", "orthogonal"))}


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


def analyze(source, target, models, reference, weight, size):
    src, tgt = [endpoints(pool, models, weight, size) for pool in (source, target)]
    w = weight.cpu().numpy().astype(np.float64)
    src_diag, _ = describe(source, src, models, w)
    tgt_diag, parts = describe(target, tgt, models, w)
    prediction = {"M_ref": tgt["reference"]["margin"], **{tag: tgt[tag]["margin"] for tag in models}}
    prediction.update({f"{tag}_drop_u": prediction["M_ref"] + tgt[tag]["delta"] @ w for tag in DROP})
    for tag in PROJECT:
        for part, margin in zip(("parallel", "orthogonal"), parts[tag], strict=True):
            prediction[f"{tag}_d_{part}"] = prediction["M_ref"] + margin
    weights = {tag: model.weight.cpu().numpy().astype(np.float64) for tag, model in models.items()}
    for tag, owner, relation in zip(SWAP, ("V2_cont_B", "V2_cont_C"), ("V2_cont_C", "V2_cont_B"), strict=True):
        prediction[tag] = target.mean.cpu().numpy() + tgt[relation]["relation"] @ weights[owner]

    valid = target.counts > 0
    mse = {tag: tgt["reference"][f"{tag}_mse"][valid] for tag in ("A_mu", "M_ref")}
    mse.update({tag: row["mse"][valid] for tag, row in tgt.items() if tag in models})
    mse.update({f"{c}_minus_{b}": mse[c] - mse[b] for b, c in PAIRS})
    ref = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in reference.parameters()])
    parameters = {}
    for tag, model in models.items():
        psi = np.concatenate([p.detach().cpu().numpy().ravel().astype(np.float64) for p in model.psi.parameters()])
        u_norm = np.linalg.norm(model.u.cpu().numpy().astype(np.float64))
        parameters[tag] = {"relative_psi_l2": float(np.linalg.norm(psi - ref) / (np.linalg.norm(ref) + 1e-12)),
                           "u_l2": float(u_norm), "relative_u_l2": ratio(u_norm, np.linalg.norm(w)),
                           "source_weight_cosine": cosine(w, weights[tag])}
    diagnostics = {"parameters": parameters,
                   "paired_weight_cosine": {f"{b}/{c}": cosine(weights[b], weights[c]) for b, c in PAIRS},
                   "source": src_diag, "target": tgt_diag,
                   "source_eligible": int((source.counts > 0).sum()), "source_valid": int((source.counts >= 2).sum()),
                   "target_eligible": int(valid.sum()), "target_valid": int((target.counts >= 2).sum()),
                   "target_conditional_mse": {tag: stats(values) for tag, values in mse.items()}}
    return {tag: logits(value).tolist() for tag, value in prediction.items()}, diagnostics


def execute(root, plan, job, source, rosters, graphs, labels, device, output):
    settings = plan["settings"]
    ids = rosters[source]
    labels = torch.as_tensor(labels, dtype=torch.float64, device=device)
    for seed in plan["seeds"]:
        name = checkpoint_name(seed, source)
        coordinate_path, coordinate_digest = job["coordinates"][name]
        saved = torch_read(anchored(root / coordinate_path, coordinate_digest))
        if (saved["seed"], saved["source"]) != (seed, source):
            raise ValueError("source coordinates identity mismatch")
        model = backbone(root, job["history"], plan, seed, source, device)
        train = freeze_pool(model, graphs, saved, device)
        backbone_digest = job["history"][archive_path(V1, name)]
        identity = {"schema": 1, "seed": seed, "source": source, "ids": torch.from_numpy(ids),
                    "backbone_sha256": backbone_digest, "coordinates_sha256": coordinate_digest}
        if job["stage"] == "S":
            reference, weight = fit_reference(plan, train, labels, seed, source, device)
            data = torch_bytes({**identity, "psi": state(reference), "w": weight.cpu(),
                                "optimizer_steps": settings["epochs"] * ceil(len(train) / settings["batch_size"])})
            atomic_write(output / name, data)
            print(f"SOURCE REFERENCE M{source} seed={seed} sha256={hash_bytes(data)}", flush=True)
            continue

        path, digest = job["references"][name]
        record = torch_read(anchored(root / path, digest))
        for key, expected in identity.items():
            actual = record[key]
            if not (torch.equal(actual, expected) if torch.is_tensor(expected) else actual == expected):
                raise ValueError(f"shared reference identity mismatch at {name}")
        reference = Conditioner(settings).to(device)
        reference.load_state_dict(record["psi"], strict=True)
        reference.eval().requires_grad_(False)
        weight = record["w"].to(device).detach()
        train.cache_reference(reference, settings["batch_size"], weight)
        for target, target_ids in rosters.items():
            if source == target:
                continue
            raw = load_graph_shard(root, target, target_ids, job["graphs"][str(target)][1])
            test = freeze_pool(model, raw, saved, device)
            test.cache_reference(reference, settings["batch_size"], weight)
            unit = unit_name(seed, source, target)
            static = historical_logits(root, job["history"], unit)
            replay = replay_error(test.mean.cpu().numpy(), static["A_mu"])
            models = {tag: Adaptation(reference, weight, variant) for tag, variant in VARIANTS.items()}
            init_s, init_t = [initial_errors(pool, models, settings["batch_size"]) for pool in (train, test)]
            steps = tuple(schedule(len(train), settings, [seed, source, target], len(test)))
            for adaptation in models.values():
                fit_adaptation(adaptation, train, test, labels, steps, settings)
            prediction, diagnostics = analyze(train, test, models, reference, weight, settings["batch_size"])
            adapter = torch_bytes({"schema": 1, "seed": seed, "source": source, "target": target,
                                   "reference_sha256": digest, "models": {k: state(v) for k, v in models.items()}})
            atomic_write(output / adapter_name(seed, source, target), adapter)
            atomic_write(output / unit, json_bytes({
                "schema": 1, "seed": seed, "source": source, "target": target, "ids": target_ids.tolist(),
                "reference_sha256": digest, "adapter_sha256": hash_bytes(adapter),
                "logits": {**static, **prediction},
                "diagnostics": {**diagnostics, "historical_A_mu_max_error": replay, "optimizer_steps": len(steps),
                                "initial_max_error": {k: max(init_s[k], init_t[k]) for k in models}},
            }))
        print(f"BLIND SOURCE A M{source} seed={seed} units={len(rosters)-1}", flush=True)
