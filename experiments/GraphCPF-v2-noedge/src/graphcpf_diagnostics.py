"""Unlabeled swap and variance-projection counterfactuals."""
import numpy as np
import torch

from graphcpf_replay import logits


from graphcpf_context import chunks
from graphcpf_protocol import COMPONENTS, MODELS, MSE_MODELS, PAIR, PROJECTION_EPSILON, SWAPS, stats


def cosines(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    valid = denom > 0
    return np.clip((x[valid] * y[valid]).sum(axis=-1) / denom[valid], -1, 1)


def relation_diagnostics(rows, valid):
    var = rows["variance"][valid]
    relations = {name: rows[name]["relations"][valid].astype(np.float64) for name in MODELS}
    b, c = (relations[name] for name in PAIR)
    denom = np.linalg.norm(b, axis=1)
    usable = denom > 0
    return {
        "variance_cosine": {name: stats(cosines(relation, var)) for name, relation in relations.items()},
        "noedge_B_C_cosine": stats(cosines(b, c)),
        "noedge_C_minus_B_relative_l2": stats(np.linalg.norm((c - b)[usable], axis=1) / denom[usable]),
    }


def project(relations, variance, valid):
    r = np.where(valid[:, None], np.asarray(relations, dtype=np.float64), 0)
    v = np.where(valid[:, None], np.asarray(variance, dtype=np.float64), 0)
    dot = (r * v).sum(axis=1)
    alpha = dot / ((v * v).sum(axis=1) + PROJECTION_EPSILON)
    parallel = alpha[:, None] * v
    perp = r - parallel
    np.testing.assert_allclose(parallel + perp, r, atol=1e-12, rtol=1e-12)
    # The regularized solution leaves alpha * epsilon of residual dot product.
    np.testing.assert_allclose((perp * v).sum(axis=1), alpha * PROJECTION_EPSILON,
                               atol=1e-12, rtol=1e-8)
    return alpha, parallel, perp


def component_values(rows, weights, valid, constants):
    values, margins = {}, {}
    for name, w in weights.items():
        r = rows[name]["relations"].astype(np.float64)
        alpha, parallel, perp = project(r, rows["variance"], valid)
        energy = (r * r).sum(axis=1)
        parts = {"parallel": parallel, "perpendicular": perp}
        parts_margins = {kind: part @ w for kind, part in parts.items()}
        np.testing.assert_allclose(sum(parts_margins.values()), np.where(valid, r @ w, 0),
                                   atol=1e-12, rtol=1e-12)
        margins[name] = {**parts_margins, "constant": np.full(len(r), constants[name], dtype=np.float64)}
        values[name] = {
            "alpha": alpha,
            **{f"{kind}_energy_fraction": (part * part).sum(axis=1) / (energy + PROJECTION_EPSILON)
               for kind, part in parts.items()},
            **{f"abs_{kind}_margin": np.abs(margin) for kind, margin in margins[name].items()},
        }
    return values, margins


def swap_margins(rows, models, base, device):
    size = rows["batch_size"]

    def margin(relation_owner, weight_owner):
        r = torch.as_tensor(rows[relation_owner]["relations"], device=device)
        # Reproduce inference's batched float32 matvec and float64 offset.
        pieces = [models[weight_owner].margin(torch.as_tensor(m, device=device), x).cpu().numpy()
                  for m, x in zip(chunks(base, size), r.split(size), strict=True)]
        return np.concatenate(pieces)

    with torch.no_grad():
        bb, cc = margin("B_2", "B_2"), margin("C_2", "C_2")
        np.testing.assert_array_equal(bb, rows["B_2"]["margins"])
        np.testing.assert_array_equal(cc, rows["C_2"]["margins"])
        bc, cb = margin("C_2", "B_2"), margin("B_2", "C_2")
    return dict(zip(SWAPS, (bc, cb), strict=True))


def decompose(source, target, source_counts, target_counts, models, device):
    valid_s, valid_t = source_counts >= 2, target_counts >= 2
    weight32 = {name: model.w_R.detach().cpu().numpy() for name, model in models.items()}
    weights = {name: w.astype(np.float64) for name, w in weight32.items()}
    constants = {name: float(source[name]["relations"].mean(axis=0, dtype=np.float64) @ w)
                 for name, w in weights.items()}
    source_values, _ = component_values(source, weights, valid_s, constants)
    target_values, parts = component_values(target, weights, valid_t, constants)
    base = target["A_mu"]["margins"]
    swaps = swap_margins(target, models, base, device)
    preds = {name: logits(m) for name, m in swaps.items()}
    for name, margins in parts.items():
        for component, margin in margins.items():
            preds[f"{name}_{component}"] = logits(base + margin)
    bb, cc = (target[name]["margins"] for name in ("B_2", "C_2"))
    bc, cb = (swaps[name] for name in SWAPS)
    abs_swap = {name: np.abs(margin - bb)
                for name, margin in {"B_2": bb, **swaps, "C_2": cc}.items()}
    swap_effects = {
        "representation_at_w_B": bc - bb, "representation_at_w_C": cc - cb,
        "weight_at_r_B": cb - bb, "weight_at_r_C": cc - bc,
        "interaction_at_B_2": (cc - cb) - (bc - bb),
    }
    paired_parts = {
        c: {part: np.abs(parts[c][part] - parts[b][part]) for part in COMPONENTS}
        for b, c in (("B_2", "C_2"), PAIR)
    }
    mse = {name: target[name]["mse"][target_counts > 0] for name in MSE_MODELS}
    cosine = {c: cosines(weights[b][None], weights[c][None])
              for b, c in (("B_2", "C_2"), PAIR)}
    diagnostics = {
        "variance_collapse": {"source": relation_diagnostics(source, valid_s),
                              "target": relation_diagnostics(target, valid_t)},
        "valid_graphs": {"source_n_ge_2": int(valid_s.sum()), "target_n_ge_2": int(valid_t.sum()),
                         "target_n_ge_1": int((target_counts > 0).sum())},
        "target_conditional_mse": {name: stats(values) for name, values in mse.items()},
        "target_paired_conditional_mse": {"C_no_edge_minus_B_no_edge": stats(mse["C_no_edge"] - mse["B_no_edge"]),
                                          "C_2_minus_B_2": stats(mse["C_2"] - mse["B_2"])},
        "margin_transfer": {
            "weight_l2": {name: float(np.linalg.norm(w)) for name, w in weights.items()},
            "weight_cosine": {name: float(value[0]) if len(value) else None for name, value in cosine.items()},
            "target_abs_relation_margin": {name: stats(np.abs((target[name]["relations"] @ w)))
                                           for name, w in weight32.items()},
            "target_abs_C_minus_B_margin": {c: stats(np.abs(target[c]["margins"] - target[b]["margins"]))
                                            for b, c in (("B_2", "C_2"), PAIR)},
            "source_constant_bias": constants,
        },
        "swap_abs_margin_vs_B_2": {name: stats(value) for name, value in abs_swap.items()},
        "swap_signed_margin_effect": {name: stats(value) for name, value in swap_effects.items()},
        "projection": {domain: {name: {key: stats(v) for key, v in values.items()}
                                for name, values in models_values.items()}
                       for domain, models_values in (("source", source_values), ("target", target_values))},
        "projection_paired_target_abs_margin": {
            name: {key: stats(value) for key, value in components.items()}
            for name, components in paired_parts.items()},
    }

    def tensors(mapping):
        return {key: tensors(v) if isinstance(v, dict) else torch.from_numpy(v)
                for key, v in mapping.items()}

    distributions = tensors({"source_incident_count": source_counts, "target_incident_count": target_counts,
                             "swap_abs_margin_vs_B_2": abs_swap, "swap_signed_margin_effect": swap_effects,
                             "source_projection": source_values, "target_projection": target_values,
                             "projection_paired_target_abs_margin": paired_parts})
    return preds, diagnostics, distributions

