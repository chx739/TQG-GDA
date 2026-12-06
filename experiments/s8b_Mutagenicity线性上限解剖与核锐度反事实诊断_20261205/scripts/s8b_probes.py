"""Label-free alignment and source-trained linear readouts."""
from dataclasses import dataclass

import numpy as np

from s8b_assets import check_close
from s8b_features import BLOCKS
from residual import (Standardizer, bce, fit_source, fit_temperature, optimize,
                      order_by, prediction, probability_residual, ranking, reference_values)


@dataclass(frozen=True)
class Frame:
    arrays: dict
    roles: dict
    source: np.ndarray
    cal: np.ndarray
    target: np.ndarray
    held: np.ndarray
    reference: np.ndarray
    rank: np.ndarray
    natural: np.ndarray
    base: np.ndarray
    z: np.ndarray
    kept: np.ndarray
    alpha: float
    cut: float
    rho: float
    theta_s: np.ndarray
    theta_uniform: np.ndarray
    s8: dict

    @property
    def ids(self):
        return self.arrays['ids'][self.held]

    @property
    def budget(self):
        return int(np.count_nonzero(self.arrays['gine'][self.held] > 0.))


def frame(arrays, unit_item):
    roles = unit_item['roles']
    main = unit_item['suites']['main']
    src = main['source']
    reference = src['reference']
    pos = {gid: i for i, gid in enumerate(arrays['ids'].tolist())}
    if len(pos) != len(arrays['ids']):
        raise ValueError('Duplicate cached graph ID')
    source, cal, target, held, ref = [np.array([pos[i] for i in ids], dtype=np.int64) for ids in (
        roles['source'], roles['calibration'], roles['target'], roles['evaluation'],
        map(int, reference['reference_ids']))]
    if not set(ref).issubset(target):
        raise ValueError('S8 reference fold is outside A')
    rank, natural, cut = reference_values(reference, arrays['ids'], arrays['gine'], arrays['wl'])
    scale = src['standardization']
    standardizer = Standardizer(np.asarray(scale['mean']), np.asarray(scale['std']), np.asarray(scale['kept'], bool))
    z = standardizer.transform(arrays['full'][:, 128:])
    alpha = src['temperature']['alpha']
    return Frame(arrays, roles, source, cal, target, held, ref, rank, natural, alpha * (rank - cut), z,
                 standardizer.kept, alpha, cut, src['rho'], np.asarray(main['fits']['source_residual']['theta']),
                 np.asarray(main['fits']['uniform_pair']['theta']), main)


def source_vectors(data, labels):
    required = data.roles['source'] + data.roles['calibration']
    if set(labels) != set(required) or any(labels[gid] not in (0, 1) for gid in required):
        raise ValueError('Expected binary source and calibration grants only')
    return (np.array([labels[gid] for gid in data.roles[role]], dtype=np.float64)
            for role in ('source', 'calibration'))


def verify_anchors(data, source_truth, s8_plan, tol):
    arrays = data.arrays
    src = data.s8['source']
    ix = data.reference
    reference = ranking.fit_reference(arrays['ids'][ix], arrays['gine'][ix], arrays['wl'][ix])
    if reference != src['reference']:
        raise ValueError('Frozen S8 reference ranks changed')
    y, y_cal = source_vectors(data, source_truth)
    alpha = fit_temperature(data.rank[data.cal] - data.cut, y_cal, s8_plan['temperature'])['alpha']
    scale = Standardizer.fit(arrays['full'][data.source, 128:], s8_plan['representations']['min_std'])
    if not np.array_equal(scale.kept, data.kept):
        raise ValueError('Frozen source feature mask changed')
    scale_saved = src['standardization']
    z = scale.transform(arrays['full'][:, 128:])
    base = alpha * (data.rank - data.cut)
    best, _ = fit_source(z[data.source], base[data.source], y, z[data.cal], base[data.cal], y_cal, s8_plan)
    expected = data.s8['methods']['source_residual']
    source_prediction = residual_prediction(data, best['theta'])
    anchors = dict(alpha=(alpha, data.alpha), t0=(data.cut, src['t0']),
                   rho=(best['rho'], data.rho), theta_s=(best['theta'], data.theta_s),
                   z=(z, data.z), source_mean=(scale.mean, scale_saved['mean']),
                   source_std=(scale.std, scale_saved['std']), source_score=(source_prediction['score'], expected['score']))
    return {key: check_close(key, actual, saved, tol) for key, (actual, saved) in anchors.items()}


def residual_prediction(data, theta):
    return offset_prediction(data, data.base[data.held] + data.z[data.held] @ theta)


def offset_prediction(data, logit, fold=None):
    ix = data.held if fold is None else data.held[fold]
    gine = data.arrays['gine'][ix]
    natural = np.where(logit == 0., data.natural[ix], logit > 0.).astype(np.int8)
    order = order_by(data.arrays['ids'][ix], logit, rank=data.rank[ix], gine=gine)
    return prediction(logit, logit, natural, order, int(np.count_nonzero(gine > 0.)))


def native_prediction(data, logits):
    values = logits[data.held]
    return prediction(values, values, (values > 0.).astype(np.int8), order_by(data.ids, values), data.budget)


def wl_fusion(data, logits):
    ix = data.reference
    wl = data.arrays['wl']
    reference = ranking.fit_reference(data.arrays['ids'][ix], logits[ix], wl[ix])
    ix = data.held
    score, natural = ranking.predict(reference, data.ids, logits[ix], wl[ix], .5)
    # Rank scores supply the four discrimination metrics, with no probability calibration.
    return prediction(score, None, natural, order_by(data.ids, score, gine=logits[ix]), data.budget)


def prediction_pair(data, logits):
    return dict(single=native_prediction(data, logits), wl_fusion=wl_fusion(data, logits))


def drift(source, target, min_std=1e-8):
    std = source.std(axis=0)
    valid = std >= min_std
    if not valid.any():
        return dict(mean_shift=None, std_ratio=None, variance_ratio=None, valid_dims=0)
    shift = (target.mean(axis=0) - source.mean(axis=0))[valid] / std[valid]
    ratio = target.std(axis=0)[valid] / std[valid]
    return dict(mean_shift=float(np.linalg.norm(shift) / np.sqrt(source.shape[1])),
                std_ratio=float(np.median(ratio)), variance_ratio=float(np.median(ratio ** 2)),
                valid_dims=int(valid.sum()))


def block_drift(data, min_std):
    full, terms = (data.arrays[key] for key in ('full', 'terms'))
    rows = {}
    for j, key in enumerate(BLOCKS):
        block = full[:, 64*j:64*(j+1)]
        a, s = terms[data.target, j], terms[data.source, j]
        rows[key] = dict(**drift(block[data.source], block[data.target], min_std),
                         contribution_shift=float(a.mean() - s.mean()),
                         contribution_std_ratio=float(a.std() / s.std()) if s.std() >= min_std else None)
    return rows


@dataclass(frozen=True)
class Alignment:
    source_mean: np.ndarray
    target_mean: np.ndarray
    scale: np.ndarray
    coral: np.ndarray

    def center(self, h):
        return h - self.target_mean + self.source_mean

    def zscore(self, h):
        return (h - self.target_mean) * self.scale + self.source_mean

    def whiten_color(self, h):
        return (h - self.target_mean) @ self.coral + self.source_mean


def cov_root(h, epsilon, exponent):
    covariance = np.cov(h, rowvar=False, ddof=1)
    covariance = np.atleast_2d(covariance)
    values, vectors = np.linalg.eigh(covariance + epsilon * np.eye(h.shape[1]))
    return (vectors * np.maximum(values, epsilon) ** exponent) @ vectors.T


def fit_alignment(source, target, cfg):
    sigma_s, sigma_a = source.std(axis=0), target.std(axis=0)
    scale = np.where(sigma_s >= cfg['std_min'], sigma_s / np.maximum(sigma_a, cfg['target_floor']), 0.)
    coral = cov_root(target, cfg['coral_epsilon'], -.5) @ cov_root(source, cfg['coral_epsilon'], .5)
    return Alignment(source.mean(axis=0), target.mean(axis=0), scale, coral)


def blind_alignment(data, cfg):
    """Fit all transforms from S and A, then predict H without evaluation labels."""
    h, terms = data.arrays['full'], data.arrays['terms']
    w, b = data.arrays['head_delta'], data.arrays['head_bias']
    s, a = data.source, data.target
    transform = fit_alignment(h[s], h[a], cfg)
    sigma_s, sigma_a = terms[s].std(axis=0), terms[a].std(axis=0)
    scale = np.where(sigma_s >= cfg['std_min'], sigma_s / np.maximum(sigma_a, cfg['target_floor']), 0.)
    block = (terms - terms[a].mean(axis=0)) * scale + terms[s].mean(axis=0)
    scores = dict(gine_raw=data.arrays['gine'], gine_center=b + transform.center(h) @ w,
                  gine_zscore=b + transform.zscore(h) @ w, gine_coral=b + transform.whiten_color(h) @ w,
                  gine_block_zscore=b + block.sum(axis=1))
    return {key: prediction_pair(data, value) for key, value in scores.items()}


def opt_summary(state):
    return {key: state[key] for key in ('converged', 'status', 'nit', 'grad_inf_norm', 'obj_end')}


def fit_logit(x, base, y, rho, with_bias, optimizer):
    """Mean BCE with one optional, unpenalized intercept."""
    if with_bias:
        design = np.column_stack((x, np.ones(len(x))))
        reg = np.r_[np.full(x.shape[1], rho), 0.]
    else:
        design = x
        reg = np.full(x.shape[1], rho)

    def objective(beta):
        logit = base + design @ beta
        penalty = reg * beta
        value = bce(logit, y).mean() + .5 * (beta @ penalty)
        grad = (design.T @ probability_residual(logit, y)) / len(y) + penalty
        return float(value), grad, 0.

    theta, state = optimize(objective, np.zeros(design.shape[1]), optimizer)
    if with_bias:
        return theta[:-1], float(theta[-1]), opt_summary(state)
    return theta, 0., opt_summary(state)


def blind_pooling(data, source_truth, plan, optimizer):
    """Use only the P1 source and calibration graph labels for fitting and selection."""
    y, y_cal = source_vectors(data, source_truth)
    s, c, a = data.source, data.cal, data.target
    results = {}
    for pool in plan['pooling']:
        raw_x = data.arrays[pool]
        standardizer = Standardizer.fit(raw_x[s], plan['align']['std_min'])
        x = standardizer.transform(raw_x)
        trials = []
        for rho in plan['source_rho']:
            theta, bias, state = fit_logit(x[s], np.zeros(len(s)), y, rho, True, optimizer)
            ce = bce(x[c] @ theta + bias, y_cal).mean()
            trials.append(dict(rho=rho, theta=theta, bias=bias, calibration_ce=float(ce), optimizer=state))
        best = min(trials, key=lambda fit: (fit['calibration_ce'], -fit['rho']))
        results[pool] = dict(rho=best['rho'], trials=trials,
                             drift=drift(raw_x[s], raw_x[a], plan['align']['std_min']),
                             predictions=prediction_pair(data, x @ best['theta'] + best['bias']))
    return results
