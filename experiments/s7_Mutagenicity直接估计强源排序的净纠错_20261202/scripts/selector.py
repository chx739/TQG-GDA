"""Paired graph-ID bootstrap and a single, source-directed structural decision per domain."""
from __future__ import annotations

import numpy as np

from ranking import predict


LEVELS = (("0", 0.0), ("0.5", 0.5), ("1", 1.0), ("2", 2.0))
ALTERNATIVES = (("0.5", 0.5), ("1", 1.0))
MIN_SUPPORT = 5
ALPHA = 0.05
# d0, d1, g on source; J, u, d on target; two candidates; both directions.
TAIL = ALPHA / (6 * 2 * 2)


def _prepare(ref, data, labeled):
    fields = {"ids", "s", "t", "w", "size"}
    if labeled:
        fields.add("y")
    if set(data) != fields:
        raise ValueError(f"expected exactly {sorted(fields)} for this graph role")
    ids = np.asarray([str(i) for i in data["ids"]])
    w = np.asarray(data["w"], dtype=np.float64)
    size = np.asarray(data["size"], dtype=np.float64)
    if (not len(ids) or w.shape != ids.shape or size.shape != ids.shape or
            not np.isfinite(w).all() or not np.isfinite(size).all() or
            (w < 0).any() or (w > 1).any() or (size < 0).any()):
        raise ValueError("invalid structural or size observations")
    # Canonicalize row order so the seeded bootstrap is unchanged by input permutation.
    order = np.argsort(ids)
    out = dict(ids=ids[order], w=w[order], size=size[order])
    if labeled:
        y = np.asarray(data["y"])
        if y.shape != ids.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("one binary class index per labeled graph is required")
        out["y"] = y[order].astype(np.int8)
    keys = (ref, ids, data["s"], data["t"])
    _, baseline = predict(*keys, 0)
    for name, lam in ALTERNATIVES:
        _, candidate = predict(*keys, lam)
        out[name] = (candidate - baseline)[order]
    return out


def _mean(arr):
    return float(np.mean(arr)) if len(arr) else None


def _diff(a, b):
    return a - b if a is not None and b is not None else None


def _stats(exchange, w, y=None):
    """Observed conditional contrasts, at most one contribution per graph."""
    U, D = exchange == 1, exchange == -1
    n_U, n_D = int(U.sum()), int(D.sum())
    result = dict(n=len(w), n_U=n_U, n_D=n_D,
                  u=n_U / len(w) if len(w) else None, d=n_D / len(w) if len(w) else None)
    for key, group in (("U", U), ("D", D)):
        values = w[group]
        result[f"mean_{key}"] = _mean(values)
        result[f"sd_{key}"] = float(np.std(values, ddof=1)) if len(values) >= 2 else None
        if y is not None:
            cells = [w[group & (y == cls)] for cls in (0, 1)]
            result[f"count_{key}_y"] = list(map(len, cells))
            result[f"mu_{key}_y"] = list(map(_mean, cells))
            result[f"sd_{key}_y"] = [float(np.std(v, ddof=1)) if len(v) >= 2 else None for v in cells]
            result[f"pi_{key}"] = _mean(y[group])
    result["J"] = _diff(result["mean_U"], result["mean_D"])
    result["se_J"] = (float(np.sqrt(result["sd_U"] ** 2 / n_U + result["sd_D"] ** 2 / n_D))
                      if min(n_U, n_D) >= 2 else None)
    if y is not None:
        for cls in (0, 1):
            result[f"d_{cls}"] = _diff(result["mu_U_y"][cls], result["mu_D_y"][cls])
        result["g_D"] = _diff(result["mu_D_y"][1], result["mu_D_y"][0])
        result["pi_diff"] = _diff(result["pi_U"], result["pi_D"])
    return result


def audit(ref, data, lam, orientation=1):
    """Describe decision exchanges, optionally by true class (for post-freeze audits)."""
    if orientation not in (-1, 1) or lam not in (0.5, 1):
        raise ValueError("expected a candidate and direction")
    prepared = _prepare(ref, data, "y" in data)
    w = prepared["w"] if orientation == 1 else 1.0 - prepared["w"]
    return _stats(prepared["0.5" if lam == 0.5 else "1"], w, prepared.get("y"))


def _bootstrap(data, rng, n_boot):
    """Jointly resample graph rows for both candidates; preserve source class counts."""
    n = len(data["ids"])
    y, w = data.get("y"), data["w"]
    strata = [np.arange(n)] if y is None else [np.flatnonzero(y == cls) for cls in (0, 1)]
    variables = ("J", "u", "d") if y is None else ("d_0", "d_1", "g_D")
    out = {name: {q: np.empty(n_boot) for q in variables} for name, _ in ALTERNATIVES}
    for start in range(0, n_boot, 128):
        stop = min(start + 128, n_boot)
        sampled = np.concatenate([rng.choice(ix, size=(stop - start, len(ix))) for ix in strata if len(ix)], axis=1)
        obs = w[sampled]
        for name, _ in ALTERNATIVES:
            exchange = data[name][sampled]
            moments = {}
            for side, sign in (("U", 1), ("D", -1)):
                side_mask = exchange == sign
                for cls in (None,) if y is None else (0, 1):
                    mask = side_mask if cls is None else side_mask & (y[sampled] == cls)
                    count = np.sum(mask, axis=1)
                    total = np.sum(np.where(mask, obs, 0), axis=1)
                    moments[side, cls] = np.divide(total, count, where=count > 0,
                                                   out=np.full(len(count), np.nan))
                    if cls is None:
                        out[name][side.lower()][start:stop] = count / n
            if y is None:
                out[name]["J"][start:stop] = moments["U", None] - moments["D", None]
            else:
                for cls in (0, 1):
                    out[name][f"d_{cls}"][start:stop] = moments["U", cls] - moments["D", cls]
                out[name]["g_D"][start:stop] = moments["D", 1] - moments["D", 0]
    return out


def _interval(values, support=(-1.0, 1.0)):
    # Never drop a bootstrap replicate with an empty exchange group. Envelope
    # its unidentified contrast by the worst possible value in each direction.
    lower = np.where(np.isfinite(values), values, support[0])
    upper = np.where(np.isfinite(values), values, support[1])
    return [float(np.quantile(lower, TAIL, method="lower")),
            float(np.quantile(upper, 1 - TAIL, method="higher"))]


def _direct(interval, orientation):
    return interval if orientation == 1 else [-interval[1], -interval[0]]


def min_frozen_gain(u_ci, d_ci, excess):
    """Exact minimum over the Bonferroni rectangle intersected with u+d<=1.

    On either side of u=d the bound is affine. All vertices of both polygons
    are rectangle corners or intersections with u=d and u+d=1.
    """
    ul, uh = u_ci
    dl, dh = d_ci
    points = [(u, d) for u in u_ci for d in d_ci]
    points.extend((u, 1 - u) for u in u_ci)
    points.extend((1 - d, d) for d in d_ci)
    points.extend((x, x) for x in (*u_ci, *d_ci, 0.5))
    values = [2 * min(u, d) * excess - abs(u - d) for u, d in points
              if ul - 1e-14 <= u <= uh + 1e-14 and dl - 1e-14 <= d <= dh + 1e-14 and u + d <= 1 + 1e-14]
    if not values:
        raise ValueError("empty joint region for exchange group probabilities")
    return float(min(values))


def _candidate(name, source, target, src_draws, tar_draws, median_size, degenerate):
    raw = _stats(source[name], source["w"], source["y"])
    orientation = -1 if raw["g_D"] is not None and raw["g_D"] < 0 else 1
    sw = source["w"] if orientation == 1 else 1 - source["w"]
    tw = target["w"] if orientation == 1 else 1 - target["w"]
    src = _stats(source[name], sw, source["y"])
    tgt = _stats(target[name], tw)
    src_ci = {key: _direct(_interval(draws), orientation) for key, draws in src_draws.items()}
    tgt_ci = {key: _interval(tar_draws[key], (0.0, 1.0)) for key in ("u", "d")}
    tgt_ci["J"] = _direct(_interval(tar_draws["J"]), orientation)
    strata = {}
    for label, mask in (("le_median", source["size"] <= median_size), ("gt_median", source["size"] > median_size)):
        strata[label] = _stats(source[name][mask], sw[mask], source["y"][mask])
    epsilon = []
    for cls in (0, 1):
        supported = all(min(row["count_U_y"][cls], row["count_D_y"][cls]) >= MIN_SUPPORT for row in strata.values())
        epsilon.append(abs(strata["le_median"][f"d_{cls}"] - strata["gt_median"][f"d_{cls}"]) if supported else None)
    positive_direction = src_ci["g_D"][0] > 0 and raw["g_D"] is not None
    reasons = []
    if degenerate:
        reasons.append("reference_budget_degenerate")
    if min(*src["count_U_y"], *src["count_D_y"]) < MIN_SUPPORT:
        reasons.append("source_exchange_class_sparse")
    if not positive_direction:
        reasons.append("source_direction_unresolved")
    if any(min(row["count_D_y"]) >= MIN_SUPPORT and row["g_D"] <= 0 for row in strata.values()):
        reasons.append("source_size_stratum_direction_nonpositive")
    if min(tgt["n_U"], tgt["n_D"]) < MIN_SUPPORT:
        reasons.append("target_exchange_sparse")
    D_source = [src_ci["d_0"][1], src_ci["d_1"][1]]
    J_L = tgt_ci["J"][0]
    # Empty observed means yield identifiable support bounds, but no point
    # estimate or interpretable empirical drift margin.
    max_drift = (J_L - max(D_source) if tgt["J"] is not None and
                 all(src[f"d_{cls}"] is not None for cls in (0, 1)) else None)
    valid_draws = tar_draws["J"][np.isfinite(tar_draws["J"])]
    return dict(orientation=orientation, orientation_rule="W" if orientation == 1 else "1-W",
                direction_supported=positive_direction, source=src, target=tgt, size_strata=strata,
                source_ci=src_ci, target_ci=tgt_ci, D_source_plus=D_source, epsilon_work=epsilon,
                J_L=J_L, max_extra_drift=max_drift, base_reasons=reasons,
                valid_target_J_draws=int(len(valid_draws)),
                target_J_bootstrap_sd_conditional_defined=(
                    float(np.std(valid_draws, ddof=1)) if len(valid_draws) >= 2 else None))


def _decide(candidate, scale):
    reasons = list(candidate["base_reasons"])
    eps = [0.0 if scale == 0 else (v * scale if v is not None else None) for v in candidate["epsilon_work"]]
    D = [d + e if e is not None else None for d, e in zip(candidate["D_source_plus"], eps)]
    if any(e is None for e in eps):
        reasons.append("source_size_drift_unidentified")
    excess = candidate["J_L"] - max(D) if None not in D else None
    gain = min_frozen_gain(candidate["target_ci"]["u"], candidate["target_ci"]["d"], excess) if excess is not None else None
    if excess is not None and excess <= 0:
        reasons.append("margin_nonpositive")
    if gain is not None and gain <= 0:
        reasons.append("frozen_gain_nonpositive")
    return dict(epsilon=eps, D=D, e_L=excess, gain_lower=gain, accepted=not reasons, reasons=reasons)


def select(ref, source, target, seed=20261202, n_boot=2000):
    """Select once on an unlabeled judgment fold. Every returned field is JSON-ready."""
    if n_boot < 2:
        raise ValueError("at least two replicates required")
    source = _prepare(ref, source, True)
    target = _prepare(ref, target, False)
    src_ids, tar_ids, ref_ids = set(source["ids"]), set(target["ids"]), set(ref["reference_ids"])
    if src_ids & tar_ids or ref_ids & (src_ids | tar_ids):
        raise ValueError("source calibration, reference and judgment graph IDs must be disjoint")
    rs, rt = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    source_draws = _bootstrap(source, rs, n_boot)
    target_draws = _bootstrap(target, rt, n_boot)
    median = float(np.median(source["size"]))
    degenerate = ref["k_r"] in (0, ref["n"])
    candidates = {name: _candidate(name, source, target, source_draws[name], target_draws[name], median, degenerate)
                  for name, _ in ALTERNATIVES}
    by_scale = {}
    for key, scale in LEVELS:
        choices = {name: _decide(candidates[name], scale) for name, _ in ALTERNATIVES}
        accepted = [(row["gain_lower"], -float(name)) for name, row in choices.items() if row["accepted"]]
        best = -max(accepted)[1] if accepted else 0.0
        by_scale[key] = dict(selected_lambda=best, candidates=choices)
    return dict(selected_lambda=by_scale["1"]["selected_lambda"], candidates=candidates, by_scale=by_scale,
                bootstrap_replicates=n_boot, seed=int(seed), min_support=MIN_SUPPORT, alpha=ALPHA, tail=TAIL,
                source_size_median=median, interval_method="graph-paired simultaneous percentile Bonferroni",
                drift_rule="absolute contrast between supported source size halves, by class")
