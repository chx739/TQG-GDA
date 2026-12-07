"""Whole-graph controls and the source-only S11A regularized reference."""
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, logit

from model import REPO

S9 = next((REPO / "experiments").glob("s9_CELA*")) / "scripts"
S10 = next((REPO / "experiments").glob("s10a_*")) / "scripts"
S11 = next((REPO / "experiments").glob("s11a_*")) / "scripts"
sys.path[:0] = [str(p) for p in (S9, S10, S11)]
from s9_math import fusion
from s10_linear import Scaler, logistic_head, nll
from s10_laplacian import neighbors, scale_operator, wl_features
from s11_operators import supported_operator, weighted_affinities

import json

PLAN_PATH = S11.parent / "configs" / "plan.json"
S11_PLAN = json.loads(PLAN_PATH.read_text())
UPSTREAM = [S9 / "s9_math.py", S10 / "s10_linear.py", S10 / "s10_laplacian.py",
            S11 / "s11_operators.py", PLAN_PATH]


def wl_count_matrix(node_colors, name_tables):
    offsets = np.cumsum([0, *(len(table) for table in name_tables)])
    values, cols, ptr = [], [], [0]
    for levels in node_colors:
        for i, raw in enumerate(levels):
            code, count = np.unique(raw, return_counts=True)
            values.extend(count)
            cols.extend(code + offsets[i])
        ptr.append(len(values))
    return csr_matrix((np.asarray(values, dtype=float), cols, ptr), shape=(len(ptr)-1, offsets[-1]))


def sparse_logistic(x, y, rho):
    """Mean logistic CE plus fixed L2 penalty; leave the intercept unpenalized."""
    def objective(par):
        w, b = par[:-1], par[-1]
        scores = x @ w + b
        res = (expit(scores) - y) / len(y)
        return (nll(y, scores).mean() + 0.5 * rho * (w @ w),
                np.r_[x.T @ res + rho * w, res.sum()])

    init = np.r_[np.zeros(x.shape[1]), logit(y.mean())]
    solution = minimize(objective, init, method="L-BFGS-B", jac=True,
                        options={"gtol": 1e-8, "ftol": 1e-13, "maxiter": 500})
    assert solution.success, solution.message
    return solution.x[:-1], solution.x[-1]


def graph_weights(counts, source, target):
    x = counts[np.r_[source, target]].copy()
    x.data = np.log1p(x.data)
    labels = np.r_[np.zeros(len(source)), np.ones(len(target))]
    coef, bias = sparse_logistic(x, labels, 0.01)
    log_odds = x[:len(source)] @ coef + bias + np.log(len(source) / len(target))
    ratio = np.exp(np.clip(log_odds, np.log(0.1), np.log(10.0)))
    weights = ratio / ratio.sum()
    ess_raw = 1 / (weights @ weights)
    floor = 0.25 * len(source)
    blend = 1.0
    if ess_raw < floor:
        # Mixing with uniform has a closed-form ESS under the simplex constraint.
        blend = np.sqrt((1 / floor - 1 / len(source)) /
                        (1 / ess_raw - 1 / len(source)))
        weights = blend * weights + (1 - blend) / len(source)
    assert abs(weights.sum() - 1) < 1e-12
    ess = 1 / (weights @ weights)
    assert ess >= floor - 1e-8
    return weights, dict(ess=ess, ess_fraction=ess / len(source), ess_before_blend=ess_raw,
                         blend=blend, min=weights.min(), max=weights.max(),
                         clipped_low=np.mean(log_odds < np.log(0.1)),
                         clipped_high=np.mean(log_odds > np.log(10.0)))


def reference_heads(rows, ids, fit, val, ys, cap, sizes, target_ids, target_caps):
    all_targets = np.concatenate(target_ids)
    wl_fit, wl_other = wl_features(rows, fit, np.r_[val, all_targets], 2)
    yf = ys[np.searchsorted(ids, fit)]
    yv = ys[np.searchsorted(ids, val)]
    w, b = sparse_logistic(wl_fit, yf, 0.01)
    wl_scores = wl_other @ w + b
    wlv, wlt = wl_scores[:len(val)], wl_scores[len(val):]
    fit_ix, val_ix = np.searchsorted(ids, fit), np.searchsorted(ids, val)
    scale = Scaler.fit(cap.mean_max[fit_ix])
    z, zc = scale(cap.mean_max[fit_ix]), scale(cap.mean_max[val_ix])
    curvature = z.T @ z / (4 * len(z))

    def fit_penalty(penalty):
        # This invertible preconditioner preserves the source objective and
        # stabilizes ridge selection on heavily correlated mean/max channels.
        eig, axes = np.linalg.eigh(curvature + penalty)
        basis = axes / np.sqrt(eig)
        head = logistic_head(z @ basis, yf, 0., basis.T @ penalty @ basis)
        assert head.converged
        return head, basis

    eye = np.eye(z.shape[1])
    trials = []
    for rho in S11_PLAN["rho"]:
        ridge, basis = fit_penalty(rho * eye)
        trials.append((nll(yv, ridge(zc @ basis)).mean(), rho))
    _, rho = min(trials)
    cfg = S11_PLAN["wl"]
    affinity = neighbors(wl_fit, fit, cfg["k"])
    weighted, _, _, _ = weighted_affinities(affinity, sizes[fit], cfg)
    op = scale_operator(supported_operator(z, weighted), 1., cfg["trace_floor"])
    head, basis = fit_penalty(rho * eye + op)
    source_logits = cap.logits.cpu().numpy()
    gval = np.diff(source_logits[val_ix], axis=1).ravel()
    r_val = fusion(gval, wlv, gval, wlv)
    cal_w, cal_b = sparse_logistic(csr_matrix(r_val[:, None]), yv, 1e-4)

    output = []
    start = 0
    for target, target_cap in zip(target_ids, target_caps, strict=True):
        gine = target_cap.logits.cpu().numpy()
        g = np.diff(gine, axis=1).ravel()
        wl = wlt[start:start+len(target)]
        r = fusion(g, wl, g, wl)
        rf = r * cal_w[0] + cal_b
        assert cal_w[0] > 0
        output.append(dict(gine_raw=gine, wl_raw=from_margin(wl),
                           fixed_fusion=from_margin(rf),
                           size_weighted_wl=from_margin(head(scale(target_cap.mean_max) @ basis))))
        start += len(target)
    return output, dict(rho_size_weighted_wl=rho, ridge_converged=True, rank_slope=float(cal_w[0]), rank_bias=float(cal_b))


def from_margin(margin):
    return np.column_stack([-margin / 2, margin / 2])
