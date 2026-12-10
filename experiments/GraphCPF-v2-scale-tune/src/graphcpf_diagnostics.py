"""Graph-aligned variance, margin, and dual-swap checks."""
import numpy as np
import torch

from graphcpf_adapt import inference
from graphcpf_fit import logits

SWAPS = ("w_B_r_C", "w_C_r_B")
PARTS = ("parallel", "orthogonal", "constant")


def stats(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite diagnostic")
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    p10, median, p90 = np.quantile(values, [.1, .5, .9])
    return {"count": len(values), "mean": float(values.mean()), "median": float(median),
            "p10": float(p10), "p90": float(p90)}


def cosines(x, y):
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    valid = denom > 0
    return np.clip((x[valid] * y[valid]).sum(axis=-1) / denom[valid], -1, 1)


def project(r, v):
    norm = (v * v).sum(axis=1)
    alpha = np.divide((r * v).sum(axis=1), norm, out=np.zeros_like(norm), where=norm > 0)
    parallel = alpha[:, None] * v
    orthogonal = r - parallel
    np.testing.assert_allclose((orthogonal * v).sum(axis=1), 0, atol=1e-10)
    return parallel, orthogonal


def describe_split(rows, variance, counts, weights, constants):
    valid = counts >= 2
    r = {name: row["relations"].astype(np.float64) for name, row in rows.items() if name in weights}
    raw, parts = {}, {}
    summary = {"valid": int(valid.sum()), "eligible": int((counts > 0).sum()), "models": {}}
    for name, relation in r.items():
        parallel, orthogonal = project(relation, variance)
        weight = weights[name]
        part_margins = {"parallel": parallel @ weight, "orthogonal": orthogonal @ weight,
                        "constant": np.full(len(relation), constants[name])}
        total = relation @ weight
        np.testing.assert_allclose(part_margins["parallel"] + part_margins["orthogonal"], total, atol=1e-10)
        energy = (relation * relation).sum(axis=1)
        record = {
            "variance_cosine": cosines(relation[valid], variance[valid]),
            "abs_relation_margin": np.abs(total[valid]),
            **{f"{tag}_energy_fraction": np.divide((value * value).sum(axis=1), energy,
                                                 out=np.zeros_like(energy), where=energy > 0)[valid]
               for tag, value in (("parallel", parallel), ("orthogonal", orthogonal))},
            **{f"abs_{key}_margin": np.abs(value[valid]) for key, value in part_margins.items()},
        }
        raw[name] = record
        parts[name] = part_margins
        summary["models"][name] = {key: stats(value) for key, value in record.items()}
    if {"B", "C"}.issubset(r):
        b, c = r["B"][valid], r["C"][valid]
        norm = np.linalg.norm(b, axis=1)
        nonzero = norm > 0
        pairs = {"paired_vector_cosine": cosines(b, c),
                 "paired_relative_l2": np.linalg.norm((c - b)[nonzero], axis=1) / norm[nonzero],
                 "signed_C_minus_B_margin": (rows["C"]["margins"] - rows["B"]["margins"])[valid],
                 "abs_C_minus_B_margin": np.abs(rows["C"]["margins"] - rows["B"]["margins"])[valid]}
        pairs.update({f"abs_C_minus_B_{part}_margin": np.abs(parts["C"][part] - parts["B"][part])[valid]
                      for part in PARTS})
        raw["pair"] = pairs
        summary["pair"] = {key: stats(values) for key, values in pairs.items()}
    return summary, raw, parts


def analyze(models, source, target, mean_s, mean_t, variance_s, variance_t, size, device, controls):
    src = inference(models, source, mean_s, size, device)
    tgt = inference(models, target, mean_t, size, device)
    weights = {name: model.w_R.detach().cpu().numpy().astype(np.float64) for name, model in models.items()}
    constants = {name: float(src[name]["relations"].mean(axis=0, dtype=np.float64) @ w)
                 for name, w in weights.items()}
    counts_s, counts_t = (np.asarray([len(g.centers) for g in graphs]) for graphs in (source, target))
    ds, rs, _ = describe_split(src, variance_s, counts_s, weights, constants)
    dt, rt, parts = describe_split(tgt, variance_t, counts_t, weights, constants)
    mse = {name: row["mse"][counts_t > 0] for name, row in tgt.items() if name != "B_var"}
    if {"B", "C"}.issubset(mse):
        mse["C_minus_B"] = mse["C"] - mse["B"]
    weight_cosine = cosines(weights["B"][None], weights["C"][None]) if "C" in weights else []
    summary = {"source": ds, "target": dt, "target_conditional_mse": {k: stats(x) for k, x in mse.items()},
               "weight_l2": {name: float(np.linalg.norm(w)) for name, w in weights.items()},
               "weight_cosine": float(weight_cosine[0]) if len(weight_cosine) else None,
               "source_constant_bias": constants}
    preds = {name: logits(tgt[name]["margins"]) for name in models}
    raw = {"source_center_count": counts_s, "target_center_count": counts_t, "source": rs, "target": rt,
           "target_conditional_mse": mse}
    if controls:
        def margin(rep, owner):
            r = torch.as_tensor(tgt[rep]["relations"], device=device)
            values = [models[owner].margin(torch.as_tensor(mean_t[i:i + size], device=device), block).cpu().numpy()
                      for i, block in zip(range(0, len(mean_t), size), r.split(size), strict=True)]
            return np.concatenate(values)

        with torch.no_grad():
            bb, cc = margin("B", "B"), margin("C", "C")
            bc, cb = margin("C", "B"), margin("B", "C")
        np.testing.assert_array_equal(bb, tgt["B"]["margins"])
        np.testing.assert_array_equal(cc, tgt["C"]["margins"])
        preds.update({name: logits(values) for name, values in zip(SWAPS, (bc, cb), strict=True)})
        preds.update({f"{name}_{part}": logits(mean_t + value) for name, row in parts.items()
                      for part, value in row.items()})
        effects = {"representation_at_w_B": bc - bb, "representation_at_w_C": cc - cb,
                   "weight_at_r_B": cb - bb, "weight_at_r_C": cc - bc,
                   "interaction_at_B": (cc - cb) - (bc - bb)}
        summary["swap_effects"] = {name: stats(values) for name, values in effects.items()}
        raw["swap_effects"] = effects
    return preds, summary, raw


def to_tensors(mapping):
    return {key: to_tensors(value) if isinstance(value, dict) else torch.from_numpy(value)
            for key, value in mapping.items()}
