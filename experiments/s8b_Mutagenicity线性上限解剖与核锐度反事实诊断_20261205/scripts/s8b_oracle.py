"""[DIAGNOSTIC-ORACLE] Label-dependent upper-bound and gradient analyses."""
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from s8b_assets import check_close
from s8b_measure import corr, deltas, metrics
from s8b_pairs import cosine, pair_gradients, refit
from s8b_probes import fit_logit, offset_prediction, residual_prediction
from residual import Objective, Standardizer, order_by, prediction

ORACLE_LABEL = '[DIAGNOSTIC-ORACLE]'


def h_folds(y, cfg):
    if set(np.unique(y)) != {0, 1} or np.bincount(y.astype(int)).min() < cfg['folds']:
        raise ValueError('Each H class must cover all preregistered folds')
    splitter = StratifiedKFold(n_splits=cfg['folds'], shuffle=True, random_state=cfg['seed'])
    return list(splitter.split(np.zeros(len(y)), y))


def ordered_cv_prediction(data, logit, offset):
    if offset:
        return offset_prediction(data, logit)
    return prediction(logit, logit, (logit > 0.).astype(np.int8), order_by(data.ids, logit), data.budget)


def cv_logit(data, x, base, y, folds, rho, with_bias, optimizer, *, offset):
    logit = np.empty(len(y))
    fits = []
    for train, test in folds:
        theta, bias, state = fit_logit(x[train], base[train], y[train], rho, with_bias, optimizer)
        logit[test] = base[test] + x[test] @ theta + bias
        fits.append((theta, bias, state))
    return ordered_cv_prediction(data, logit, offset), fits


def oracle_subspaces(data, y, folds, plan, optimizer):
    z = data.z[data.held]
    base = data.base[data.held]
    zeros = np.zeros(len(y))
    empty = np.empty((len(y), 0))
    mean_cols = np.flatnonzero(np.flatnonzero(data.kept) < 64)
    max_cols = np.flatnonzero(np.flatnonzero(data.kept) >= 64)
    size = data.arrays['sizes']
    logs = np.column_stack((np.log(size[:, 0]), np.log1p(size[:, 1])))
    terms = data.arrays['terms']
    sizes_z, terms_z = [Standardizer.fit(x[data.source]).transform(x[data.held]) for x in (logs, terms)]
    spec = {
        'base_only': (empty, False, True), 'bias_only': (empty, True, True),
        'size_affine': (sizes_z, True, True), 'pool_4scalars': (terms_z, True, True),
        'mean_only_64_nobias': (z[:, mean_cols], False, True), 'mean_only_64_bias': (z[:, mean_cols], True, True),
        'max_only_64_nobias': (z[:, max_cols], False, True), 'max_only_64_bias': (z[:, max_cols], True, True),
        'full_128_nobias': (z, False, True), 'full_128_bias': (z, True, True),
        'full_128_from_zero': (z, True, False),
    }
    cfg = plan['oracle']
    scores = {}
    fold_theta = None
    for key in cfg['subspaces']:
        x, with_bias, use_offset = spec[key]
        scores[key] = {}
        for rho in cfg['rho']:
            if key == 'base_only':
                pred, fits = data.s8['methods']['fixed_fusion'], []
            else:
                pred, fits = cv_logit(data, x, base if use_offset else zeros, y, folds, rho,
                                      with_bias, optimizer, offset=use_offset)
            scores[key][f'{rho:g}'] = dict(metrics=metrics(y, pred), folds=[item[2] for item in fits])
            if key == 'full_128_nobias' and rho == cfg['theta_rho']:
                fold_theta = [item[0] for item in fits]
    if fold_theta is None:
        raise ValueError('The registered target-direction ridge must be in the CV grid')
    theta, _, state = fit_logit(z, base, y, cfg['theta_rho'], False, optimizer)
    correction = z @ theta
    norm2 = float(theta @ theta)
    size_log = logs[data.held, 0]
    full = dict(theta_hstar=theta, optimizer=state, mean_kept_columns=mean_cols, max_kept_columns=max_cols,
                mean_norm_share=float(np.sum(theta[mean_cols] ** 2) / norm2) if norm2 else None,
                max_norm_share=float(np.sum(theta[max_cols] ** 2) / norm2) if norm2 else None,
                corr_log_v=corr(correction, size_log), corr_gine=corr(correction, data.arrays['gine'][data.held]),
                corr_wl=corr(correction, data.arrays['wl'][data.held]))
    return dict(cv=scores, full=full), fold_theta


def oracle_pooling(data, y, folds, plan, optimizer):
    result = {}
    for pool in plan['pooling']:
        h = data.arrays[pool]
        z = Standardizer.fit(h[data.source], plan['align']['std_min']).transform(h[data.held])
        result[pool] = {}
        for rho in plan['oracle']['rho']:
            pred, fit = cv_logit(data, z, np.zeros(len(y)), y, folds, rho, True, optimizer, offset=False)
            result[pool][f'{rho:g}'] = dict(metrics=metrics(y, pred), folds=[item[2] for item in fit])
    return result


def oracle_weights(benefit, mass):
    pos = np.maximum(benefit, 0.)
    return mass * (pos / pos.sum()) if pos.sum() else np.zeros_like(pos)


def oracle_pairs(data, y, source_y, geometry, blind, theta_hstar, fold_theta, folds, plan, optimizer):
    pairs = np.asarray(geometry['pairs'], dtype=np.int64).reshape(-1, 2)
    z, base = data.z[data.source], data.base[data.source]
    gradients = pair_gradients(z, base, source_y, data.theta_s, pairs)
    v = theta_hstar - data.theta_s
    benefit = -(gradients @ v)
    helpful = benefit > 0.
    cfg = plan['oracle']
    m = geometry['s8_mass']
    w_s8 = np.asarray(geometry['scan']['gamma_1']['raw_mass'])
    base_obj = Objective(z, base, source_y, data.rho)
    with_pair = Objective(z, base, source_y, data.rho, 1., pairs=pairs, pair_weights=w_s8)
    grad_gap = check_close('weighted analytic gradient', w_s8 @ gradients,
                           with_pair(data.theta_s)[1] - base_obj(data.theta_s)[1],
                           plan['tolerances']['gradient_sum'])
    alignment = {}
    for kernel, by_mass in blind['sharpness'].items():
        alignment[kernel] = {}
        for mass, row in by_mass.items():
            w = np.asarray(geometry['scan'][kernel][mass])
            theta = np.asarray(row['methods']['target_contrast']['theta'])
            total = w.sum()
            alignment[kernel][mass] = dict(
                cos_dt_vstar=cosine(theta - data.theta_s, v),
                pearson=corr(w, benefit) if len(w) and total else None,
                spearman=corr(rankdata(w), rankdata(benefit)) if len(w) and total else None,
                helpful_weight_mass=float(w[helpful].sum() / total) if total else None)
    s8 = {key: metrics(y, data.s8['methods'][key]) for key in ('fixed_fusion', 'source_residual', 'uniform_pair')}
    oracles = {}
    for name, strength in (('w_oracle_matched', m), ('w_oracle_strong', cfg['strong_mass_multiplier'] * m)):
        w = oracle_weights(benefit, strength)
        theta, state = refit(data, source_y, pairs, w, optimizer)
        out = metrics(y, residual_prediction(data, theta))
        oracles[name] = dict(metrics=out, vs_fixed_fusion=deltas(out, s8['fixed_fusion']),
                             vs_source_residual=deltas(out, s8['source_residual']),
                             vs_uniform_pair=deltas(out, s8['uniform_pair']),
                             theta=theta, optimizer=state, mass=float(w.sum()),
                             theta_shift=float(np.linalg.norm(theta - data.theta_s)),
                             cos_dt_vstar=cosine(theta - data.theta_s, v))

    if cfg['cv_mass'] != 'matched':
        raise ValueError('Oracle CV requires the preregistered matched mass')
    cv_logit = np.empty(len(y))
    fold_stats = []
    for (train, test), theta_train in zip(folds, fold_theta, strict=True):
        direction = theta_train - data.theta_s
        w = oracle_weights(-(gradients @ direction), m)
        theta, state = refit(data, source_y, pairs, w, optimizer)
        cv_logit[test] = data.base[data.held[test]] + data.z[data.held[test]] @ theta
        fold_stats.append(dict(train_n=len(train), test_n=len(test), mass=float(w.sum()), optimizer=state,
                               metrics=metrics(y[test], offset_prediction(data, cv_logit[test], test)),
                               theta_shift=float(np.linalg.norm(theta - data.theta_s)),
                               cos_dt_vstar_train=cosine(theta - data.theta_s, direction)))
    out = metrics(y, offset_prediction(data, cv_logit))
    oracles['w_oracle_cv'] = dict(metrics=out, vs_fixed_fusion=deltas(out, s8['fixed_fusion']),
                                  vs_source_residual=deltas(out, s8['source_residual']),
                                  vs_uniform_pair=deltas(out, s8['uniform_pair']), folds=fold_stats)
    return dict(gradient_sum_error=grad_gap, helpful_pair_fraction=float(np.mean(helpful)) if len(pairs) else None,
                vstar_norm=float(np.linalg.norm(v)), alignment=alignment, reweighted=oracles)


def diagnostic_oracle(data, y, source_y, geometry, blind, plan, optimizer):
    folds = h_folds(y, plan['oracle'])
    subspaces, fold_theta = oracle_subspaces(data, y, folds, plan, optimizer)
    return dict(label=ORACLE_LABEL, subspaces=subspaces,
                pooling=oracle_pooling(data, y, folds, plan, optimizer),
                pairs=oracle_pairs(data, y, source_y, geometry, blind,
                                   subspaces['full']['theta_hstar'], fold_theta, folds, plan, optimizer),
                cv_test_ids=[data.ids[test] for _, test in folds])
