"""Source site-exposure models and target minimax ranking regret."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from s10_linear import Axes
from s10_stats import independent_pairs, q5


@dataclass(frozen=True)
class Template:
    alpha: float
    background: bool
    theta: np.ndarray
    coef: np.ndarray
    bias: float
    converged: bool

    def log_hazard(self, counts, sizes, u):
        log_mix = log_counts(counts) + np.log(self.theta)
        return self.bias + u @ self.coef + logsumexp(log_mix, axis=1) - self.alpha*np.log(sizes)


def log_counts(counts):
    return np.log(counts, where=counts > 0, out=np.full(counts.shape, -np.inf))


def event_loss(y, z):
    # For very small hazards, -log(1-exp(-exp(z))) = -z to machine precision.
    h = np.exp(np.minimum(z, 700.))
    small, mid = z < -36, (z >= -36) & (h < 50)
    pos = np.zeros_like(h)
    der = np.zeros_like(h)
    pos[small], der[small] = -z[small], -1.
    pos[mid], der[mid] = -np.log(-np.expm1(-h[mid])), -h[mid] / np.expm1(h[mid])
    return np.where(y > 0, pos, h), np.where(y > 0, der, np.where(z < 700., h, 0.))


def fit_template(counts, sizes, u, y_event, alpha, background, ridge):
    d, k = u.shape[1] if background else 0, counts.shape[1]
    design = u[:, :d]
    log_n = log_counts(counts)
    base = -alpha*np.log(sizes)

    def objective(p):
        shared = np.r_[p[:k-1], 0.]
        t = shared - logsumexp(shared)
        theta = np.exp(t)
        combined = log_n + t
        mass = logsumexp(combined, axis=1)
        z = p[-1] + design @ p[k-1:k-1+d] + mass + base
        loss, dz = event_loss(y_event, z)
        weights = np.exp(combined - mass[:, None])
        ds = (dz @ weights) / len(dz) - dz.mean() * theta
        reg = 2 * ridge * (theta - 1/k)
        ds += theta * (reg - reg @ theta)
        grad = np.r_[ds[:k-1], design.T @ dz / len(dz), dz.mean()]
        return float(loss.mean() + ridge * np.sum((theta - 1/k)**2)), grad

    baseline = np.mean(sizes**(1-alpha)) / k
    init = np.r_[np.zeros(k-1+d), np.log(-np.log1p(-y_event.mean()) / baseline)]
    result = minimize(objective, init, jac=True, method='L-BFGS-B',
                      bounds=[(-22.,22.)]*(k-1) + [(-12.,12.)]*d + [(-24.,24.)],
                      options={'maxiter': 350, 'gtol': 1e-7, 'ftol': 1e-13})
    shared = np.r_[result.x[:k-1], 0.]
    coef = np.zeros(u.shape[1])
    coef[:d] = result.x[k-1:k-1+d]
    return Template(alpha, background, np.exp(shared - logsumexp(shared)), coef, float(result.x[-1]),
                    bool(result.success))


def probability(log_hazard, event_is_positive):
    h = np.exp(np.minimum(log_hazard, 700.))
    return -np.expm1(-h) if event_is_positive else np.exp(-h)


def regret(p, s, pairs):
    i, j = pairs
    p, s = np.asarray(p), np.asarray(s)
    pi = float(p.mean())
    if not 1e-12 < pi < 1-1e-12 or not len(i):
        return None
    delta, ordered = p[i]-p[j], np.sign(s[i]-s[j])
    penalties = (1 - ordered * np.sign(delta)) / 2
    return float(np.mean(np.abs(delta) * penalties) / (2*pi*(1-pi)))


def select(candidates, subsets, rng, limit):
    maxima = np.zeros(candidates.shape[1])
    viable = True
    for subset in subsets:
        rows = candidates[subset]
        pair = independent_pairs(len(rows), limit, rng)
        for idx, s in enumerate(rows.T):
            for m in rows.T[:-1]:
                v = regret(m, s, pair)
                if v is None:
                    viable = False
                else:
                    maxima[idx] = max(maxima[idx], v)
    # Source candidate order is the deterministic fallback for an unidentifiable regret.
    return (int(np.argmin(maxima)), maxima.tolist()) if viable else (0, None)


def analyze(roles, y, y_cal, dataset, a_halves, subset_a, cfg, limit, rng):
    source, cal, adapt, held = roles
    pca = Axes.fit(source.mean, cfg['background_axes'])
    proj = [pca(row.mean) for row in roles]
    event_pos = dataset == 'mol'
    y_e, cal_e = (y, y_cal) if event_pos else (1-y, 1-y_cal)
    models = [fit_template(source.counts, source.sizes, proj[0], y_e, a, bg, cfg['ridge'])
              for a in cfg['alpha'] for bg in (False,True)]
    hazards = [np.column_stack([m.log_hazard(row.counts, row.sizes, p) for m in models])
               for row, p in zip(roles, proj, strict=True)]
    cal_loss = event_loss(cal_e[:, None], hazards[1])[0]
    best = int(np.argmin(cal_loss.mean(axis=0)))
    diff = cal_loss - cal_loss[:, [best]]
    se = diff.std(axis=0, ddof=1) / np.sqrt(len(cal_e))
    active = np.flatnonzero(diff.mean(axis=0) <= se + 1e-14)
    probabilities = [probability(z[:, active], event_pos) for z in hazards]
    candidates = [np.column_stack((p, p.mean(axis=1))) for p in probabilities]
    s_idx, source_regret = select(candidates[1], (np.arange(len(y_cal)),), rng, limit)
    a_idx, target_regret = select(candidates[2], subset_a, rng, limit)
    if target_regret is None:
        a_idx = s_idx
    half_fits = [select(candidates[2], (i,i[q5(adapt.ids[i],adapt.sizes[i])])
                        if len(subset_a)>1 else (i,), rng, limit) for i in a_halves]
    half_ids = [idx if risk is not None else s_idx for idx,risk in half_fits]
    pi = probabilities[2].mean(axis=0)
    diag = dict(event='Y=1' if event_pos else 'Y=0', templates=[vars(m) for m in models],
                calibration_nll=cal_loss.mean(axis=0), mean_difference=diff.mean(axis=0), se=se,
                active=active, source_index=s_idx, target_index=a_idx, half_indices=half_ids,
                half_prior=[[float(min(p)),float(max(p))] for p in
                            [probabilities[2][ix].mean(0) for ix in a_halves]],
                half_regrets=[risk for _,risk in half_fits],
                prior=[float(pi.min()), float(pi.max())], event_prior=[float(pi.min()), float(pi.max())]
                if event_pos else [float(1-pi.max()),float(1-pi.min())],
                source_regrets=source_regret, target_regrets=target_regret,
                regret_reduction=float(target_regret[s_idx]-target_regret[a_idx]) if target_regret is not None else None)
    return (candidates, a_idx, s_idx, half_ids, diag, hazards[3])
