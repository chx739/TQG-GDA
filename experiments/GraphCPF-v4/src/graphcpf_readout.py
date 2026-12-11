"""Frozen graph covariances, offset logistic fits, and mechanism diagnostics."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from graphcpf_moments import TAUS


@dataclass(frozen=True)
class Arm:
    feature: str = "delta"
    tau: str = "1e-3"
    c: float = 1.
    use_wref: bool = True
    learn: bool = True


ARMS = {
    "V4": Arm(),
    "V4_S_corr": Arm("S_corr"),
    "V4_ST_corr": Arm("ST_corr"),
    "V4_u0": Arm(learn=False),
    "V4_no_wref": Arm(use_wref=False),
    **{f"V4_C{c:g}": Arm(c=c) for c in (.01, .1, 10.)},
    **{name: arm for tau in list(TAUS)[1:] for name, arm in (
        (f"V4_tau{tau}", Arm(tau=tau)), (f"V4_tau{tau}_u0", Arm(tau=tau, learn=False)),
        (f"V4_tau{tau}_S_corr", Arm("S_corr", tau=tau)))},
}
MAXITER = 1000


def objective(u, design, offset, y, c):
    margin = offset + design @ u
    value = np.logaddexp(0., np.where(y == 1, -margin, margin)).sum() + (u @ u) / (2 * c)
    gradient = design.T @ (expit(margin) - y) + u / c
    return value, gradient


def fit(design, offset, y, c, initial=None):
    if (design.ndim != 2 or offset.shape != (len(design),) or y.shape != offset.shape
            or not np.isin(y, (0, 1)).all() or not np.isfinite(c) or c <= 0):
        raise ValueError("invalid offset logistic problem")
    initial = np.zeros(design.shape[1]) if initial is None else initial
    result = minimize(objective, initial, args=(design, offset, y, c), jac=True, method="L-BFGS-B",
                      options={"maxiter": MAXITER, "ftol": 1e-9, "gtol": 1e-6})
    if (not result.success or result.nit >= MAXITER or result.nit < 0 or not np.isfinite(result.x).all()
            or not np.isfinite(result.fun) or not np.isfinite(result.jac).all()):
        raise ArithmeticError(f"L-BFGS failure: {result.message}, nit={result.nit}, fun={result.fun}")
    value, gradient = objective(result.x, design, offset, y, c)
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise ArithmeticError("nonfinite recomputed L-BFGS endpoint")
    return result.x, {"success": bool(result.success), "message": str(result.message), "nit": int(result.nit),
                      "fun": float(value), "grad_inf": float(np.linalg.norm(gradient, ord=np.inf))}


def covariance(rows, theta):
    # The basis's final coordinate is constant. Translation by each graph's
    # first center precedes mean subtraction on both terms.
    predicted = rows.phi @ theta
    return graph_covariance(rows, predicted)


def graph_covariance(rows, predicted):
    out = np.zeros((len(rows.counts), rows.x.shape[1]))
    for index, (x, p) in enumerate(rows.graphs(rows.x, predicted)):
        if len(x) >= 2:
            dx, dp = x - x[0], p - p[0]
            out[index] = ((dx - dx.mean(axis=0)) * (dp - dp.mean(axis=0))).mean(axis=0)
    return out


def summary(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite diagnostic distribution")
    if len(values) == 0:
        return {"mean": None, "median": None, "p90": None, "count": 0}
    med, p90 = np.quantile(values, [.5, .9])
    return {"mean": float(values.mean()), "median": float(med), "p90": float(p90), "count": len(values)}


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def support(source, target):
    if not np.any(source):
        return {"s_max": 0., "s_min": 0., "effective_rank_participation": 0., "effective_rank_entropy": 0.,
                "target_tail_energy": None, "target_low_singular_energy": None}
    _, singular, right = np.linalg.svd(source, full_matrices=len(source) < source.shape[1])
    s = np.pad(singular, (0, len(right) - len(singular)))
    energy = np.square(s / s[0])
    p = energy[energy > 0] / energy.sum()
    scale = np.max(np.abs(target))
    if scale:
        projection = np.square((target / scale) @ right.T).sum(axis=0)
        tail = ratio(projection[len(s) // 2:].sum(), projection.sum())
        low = ratio(projection[s < 1e-2 * s[0]].sum(), projection.sum())
    else:
        tail = low = None
    return {"s_max": float(s[0]), "s_min": float(s[-1]),
            "effective_rank_participation": float(1 / (p @ p)),
            "effective_rank_entropy": float(np.exp(-p @ np.log(p))),
            "target_tail_energy": tail, "target_low_singular_energy": low}


def describe_feature(design, ref):
    reference = np.linalg.norm(ref, axis=1)
    norm = np.linalg.norm(design, axis=1)
    nonzero = reference > 0
    return {"l2": summary(norm), "relative_to_reference_l2": summary(norm[nonzero] / reference[nonzero]),
            "zero_reference_count": int((~nonzero).sum()),
            "pooled_relative_to_reference_l2": ratio(np.linalg.norm(norm), np.linalg.norm(reference))}


def describe_readout(u, w, solver, designs):
    w_plus = w + u
    cosine = ratio(w @ w_plus, np.linalg.norm(w) * np.linalg.norm(w_plus))
    return {"u_l2": float(np.linalg.norm(u)), "relative_u_l2": ratio(np.linalg.norm(u), np.linalg.norm(w)),
            "cosine": float(np.clip(cosine, -1, 1)) if cosine is not None else None,
            "solver": solver,
            **{split: {"abs_wref_dot_d": summary(abs(design @ w)),
                       "abs_u_dot_d": summary(abs(design @ u)),
                       "abs_wref_plus_u_dot_d": summary(abs(design @ w_plus))}
               for split, design in zip(("source", "target"), designs, strict=True)}}


def mse(rows, theta_s, theta_mix):
    residual = rows.residual
    errors = {"p_ref": residual, "p_S": residual - rows.phi @ theta_s, "p_ST": residual - rows.phi @ theta_mix}
    values = {key: float(np.mean([np.square(graph).mean() for (graph,) in rows.graphs(data) if len(graph)]))
              for key, data in errors.items()}
    return {**values, **{f"{a}_minus_{b}": values[a] - values[b]
                        for a, b in (("p_ST", "p_S"), ("p_ST", "p_ref"), ("p_S", "p_ref"))}}


def adapt(fits, source, target, source_pool, target_pool, w_ref, labels, fitted_source):
    pools = {"source": (source_pool, source), "target": (target_pool, target)}
    references = {key: pool.frozen_margin.cpu().double().numpy() for key, (pool, _) in pools.items()}
    ref_relations = {key: np.zeros((len(pool), len(w_ref))) if rows is None else
                     graph_covariance(rows, rows.x - rows.residual) for key, (pool, rows) in pools.items()}
    design, features = {}, {}
    for tau, result in fits.items():
        if result is None:
            features[tau] = None
            continue
        theta_s, theta_mix, delta, _ = result
        design[tau] = {}
        for tag, theta in (("delta", delta), ("S_corr", theta_s), ("ST_corr", theta_mix)):
            design[tau][tag] = tuple(covariance(rows, theta) for _, rows in pools.values())
        features[tau] = {
            "support": support(*design[tau]["delta"]),
            "recovery_mse": {key: mse(rows, theta_s, theta_mix) for key, (_, rows) in pools.items()},
            **{key: {tag: describe_feature(pair[i], ref_relations[key]) for tag, pair in design[tau].items()}
               for i, key in enumerate(pools)},
        }

    weights, scores, diagnostics = {}, {}, {}
    for tag, arm in ARMS.items():
        w = w_ref if arm.use_wref else np.zeros_like(w_ref)
        u = np.zeros_like(w_ref)
        solver = None
        if arm.tau in design:
            ds, dt = design[arm.tau][arm.feature]
            if arm.learn:
                if arm.feature == "S_corr" and tag in fitted_source:
                    u, solver = fitted_source[tag]
                else:
                    u, solver = fit(ds, references["source"] + ds @ w, labels, arm.c)
                    if arm.feature == "S_corr":
                        fitted_source[tag] = (u, solver)
        else:
            ds, dt = (np.zeros_like(ref_relations[key]) for key in pools)
        margin = references["target"].copy()
        active = np.any(dt != 0, axis=1)
        margin[active] += (dt @ (w + u))[active]
        if not np.isfinite(margin).all():
            raise ArithmeticError(f"nonfinite blind prediction for {tag}")
        weights[tag], scores[tag] = u, margin
        diagnostics[tag] = describe_readout(u, w_ref, solver, (ds, dt))
    return weights, scores, {"readout": diagnostics, "features": features,
                            "degenerate": not design, "target_counts": target_pool.counts.tolist()}
