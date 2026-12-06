"""Phase 1. Every transform is fitted with source labels and/or unlabeled reference data."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from s8c_extract import feature_path, pool_view
from s8c_io import BLOCKS, REFERENCE, ROLES, SCORED, load
from residual import Standardizer, bce, optimize, probability_residual


def _twice_rank(values, reference):
    ref = np.sort(reference)
    if not len(ref):
        raise ValueError('An external reference roster is required')
    return np.searchsorted(ref, values, side='left') + np.searchsorted(ref, values, side='right')


def midrank(values, reference):
    return _twice_rank(values, reference) / (2 * len(reference))


def fusion(g, w, g_ref, w_ref):
    if len(g_ref) != len(w_ref):
        raise ValueError('Fusion reference scores must share one graph roster')
    return (_twice_rank(g, g_ref) + _twice_rank(w, w_ref)) / (4 * len(g_ref))


def threshold(ref_scores, pi):
    if not len(ref_scores) or not 0 < pi < 1:
        raise ValueError('Need a nonempty frozen reference and nondegenerate source prior')
    return float(np.quantile(ref_scores, 1 - pi))


def corr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / den, -1., 1.)) if den else None


def complement(g, w, ids, g_ref, w_ref):
    n = max(1, int(np.ceil(.05 * len(g))))
    top_g = set(np.lexsort((ids, -g))[:n])
    top_w = set(np.lexsort((ids, -w))[:n])
    return dict(spearman=corr(rankdata(g), rankdata(w)),
                rank_pearson=corr(midrank(g, g_ref), midrank(w, w_ref)),
                top5_jaccard=len(top_g & top_w) / len(top_g | top_w))


def platt(s, y):
    """Unregularized positive-slope logistic calibration on source validation."""
    s = np.asarray(s, dtype=np.float64)
    std = s.std()
    if std == 0 or len(np.unique(y)) != 2:
        raise ValueError('Degenerate source calibration')
    mean = s.mean()
    x = (s - mean) / std

    def objective(beta):
        value = x * beta[0] + beta[1]
        error = probability_residual(value, y)
        return float(bce(value, y).mean()), np.array([np.mean(error * x), error.mean()])

    res = minimize(objective, np.array([1., logit(np.mean(y))]), jac=True, method='L-BFGS-B',
                   bounds=[(0., None), (None, None)], options={'gtol': 1e-10, 'ftol': 1e-15, 'maxiter': 1000})
    if not res.success or not np.isfinite(res.x).all() or res.x[0] <= 0.:
        raise ValueError('Nonpositive or unconverged source calibration slope')
    slope = float(res.x[0] / std)
    return slope, float(res.x[1] - slope * mean)


def sld_em(a_logit, pi_s, cfg):
    source = float(logit(pi_s))
    cap = np.log(cfg['odds_cap'])
    lo, hi = expit(source - cap), expit(source + cap)
    pi = pi_s
    converged = False
    for step in range(1, cfg['maxiter'] + 1):
        delta = logit(pi) - source
        new = float(np.clip(expit(a_logit + delta).mean(), lo, hi))
        if abs(new - pi) < cfg['tol']:
            pi, converged = new, True
            break
        pi = new
    return dict(pi_target=pi, delta=float(np.clip(logit(pi) - source, -cap, cap)), iterations=step,
                converged=converged, boundary=bool(pi in (lo, hi)))


def root_cov(x, eps, power):
    value, vector = np.linalg.eigh(np.atleast_2d(np.cov(x, rowvar=False, ddof=1)) + eps * np.eye(x.shape[1]))
    return (vector * np.maximum(value, eps) ** power) @ vector.T


@dataclass(frozen=True)
class Alignment:
    source: np.ndarray
    target: np.ndarray
    scale: np.ndarray
    coral: np.ndarray | None

    def apply(self, values, kind):
        centered = values - self.target
        if kind == 'center':
            return centered + self.source
        if kind == 'coral':
            return centered @ self.coral + self.source
        return centered * self.scale + self.source


def fit_alignment(s, a, plan, *, with_coral=True):
    s, a = np.asarray(s, dtype=np.float64), np.asarray(a, dtype=np.float64)
    std_s, std_a = s.std(0), a.std(0)
    scale = np.where(std_s >= plan['std_floor'], std_s / np.maximum(std_a, plan['alignment_floor']), 0.)
    eps = plan['coral_epsilon']
    transform = root_cov(a, eps, -.5) @ root_cov(s, eps, .5) if with_coral else None
    return Alignment(s.mean(0), a.mean(0), scale, transform)


def drift(s, a, floor):
    s, a = s.astype(np.float64, copy=False), a.astype(np.float64, copy=False)
    sd = s.std(0)
    kept = sd >= floor
    if not kept.any():
        return dict(mean_shift=None, std_ratio=None, dimensions=0)
    delta = (a.mean(0) - s.mean(0))[kept] / sd[kept]
    return dict(mean_shift=float(np.linalg.norm(delta) / np.sqrt(s.shape[1])),
                std_ratio=float(np.median(a.std(0)[kept] / sd[kept])), dimensions=int(kept.sum()))


def block_drift(s, a, size_s, size_a, plan):
    result = {}
    for j, name in enumerate(BLOCKS):
        span = slice(128*j, 128*(j+1))
        t, u = s['terms'][:, j], a['terms'][:, j]
        result[name] = dict(**drift(s['full'][:, span], a['full'][:, span], plan['std_floor']),
            contribution_shift=float(u.mean() - t.mean()),
            contribution_std_ratio=float(u.std()/t.std()) if t.std() >= plan['std_floor'] else None,
            corr_source_log_v=corr(t, np.log(size_s[:, 0])), corr_target_log_v=corr(u, np.log(size_a[:, 0])))
    return result


def fit_linear(x, base, y, rho, bias, cfg):
    design = np.column_stack((x, np.ones(len(x)))) if bias else x
    penalties = np.full(design.shape[1], rho)
    if bias:
        penalties[-1] = 0.

    def objective(theta):
        s = base + design @ theta
        reg = penalties * theta
        grad = design.T @ probability_residual(s, y) / len(y) + reg
        return float(bce(s, y).mean() + .5 * (theta @ reg)), grad, 0.

    theta, state = optimize(objective, np.zeros(design.shape[1]), cfg)
    out = {k: state[k] for k in ('converged', 'status', 'nit', 'grad_inf_norm', 'obj_end')}
    return (theta[:-1], float(theta[-1]), out) if bias else (theta, 0., out)


def feature_roles(folder, model):
    result = {}
    for role in ROLES:
        with np.load(feature_path(folder, model, role), allow_pickle=False) as data:
            result[role] = dict(data)
    return result


def wl_roles(folder):
    with np.load(folder/'results/wl.npz', allow_pickle=False) as data:
        return {role: {key: data[f'{role}__{key}'] for key in ('score', 'sizes')} for role in ROLES}


def key_for(model, role, method):
    return f'{model}__{role}__{method}'


def register_score(result, arrays, model, role, method, ref, held, pi, *, log_odds):
    key = key_for(model, role, method)
    arrays[key], arrays[f'{key}__reference'] = np.asarray(held), np.asarray(ref)
    result[role]['methods'][method] = dict(log_odds=log_odds, threshold=threshold(ref, pi),
                                        reference_role=REFERENCE[role])


def blind_model(model, data, wl, node_stats, y_train, y_val, plan):
    """H feature rows are scored; all fitting rows are explicitly S or reference A."""
    pi = float(y_train.mean())
    scores = {role: data[role]['score'] for role in ROLES}
    svm = {role: wl[role]['score'] for role in ROLES}
    r_val = fusion(scores['val'], svm['val'], scores['train'], svm['train'])
    alpha, beta = platt(r_val, y_val)
    g_alpha, g_beta = platt(scores['val'], y_val)
    result = {role: dict(methods={}) for role in SCORED}
    arrays = {}
    for role, ref in REFERENCE.items():
        g, g_ref, w, w_ref = scores[role], scores[ref], svm[role], svm[ref]
        rf, rh = fusion(g_ref, w_ref, g_ref, w_ref), fusion(g, w, g_ref, w_ref)

        def add(method, r, h, log_odds=True):
            register_score(result, arrays, model, role, method, r, h, pi, log_odds=log_odds)

        add('gine_raw', g_ref, g)
        add('wl_raw', w_ref, w, False)
        add('fixed_fusion_rank', rf, rh, False)
        add('fixed_fusion_cal', alpha * rf + beta, alpha * rh + beta)
        row = result[role]
        row['complement_reference'] = complement(g_ref, w_ref, data[ref]['ids'], g_ref, w_ref)
        s, a, h = data['train'], data[ref], data[role]
        if role == 'val':
            continue
        row['block_drift'] = block_drift(s, a, wl['train']['sizes'], wl[ref]['sizes'], plan)
        ds, da = node_stats['train'], node_stats[ref]
        row['node_embedding_drift'] = dict(
            mean_shift=float(np.linalg.norm(np.asarray(da['node_mean']) - ds['node_mean'])),
            trace_ratio=da['covariance_trace'] / ds['covariance_trace'] if ds['covariance_trace'] > 0 else None,
            source_nodes=ds['n'], target_nodes=da['n'])
        align = fit_alignment(s['full'], a['full'], plan)
        block = fit_alignment(s['terms'], a['terms'], plan, with_coral=False)
        add('gine_raw_wl_fusion', rf, rh, False)
        for kind in ('center','zscore','coral','block_zscore'):
            if kind == 'block_zscore':
                r = block.apply(a['terms'], 'zscore').sum(1) + s['bias']
                t = block.apply(h['terms'], 'zscore').sum(1) + s['bias']
            else:
                r = align.apply(a['full'], kind) @ s['w'] + s['bias']
                t = align.apply(h['full'], kind) @ s['w'] + s['bias']
            add(f'gine_{kind}', r, t)
            add(f'gine_{kind}_wl_fusion', fusion(r, w_ref, r, w_ref), fusion(t, w, r, w_ref), False)
        row['em'] = {}
        for name, r, t in (('gine_em_raw', g_ref, g),
                           ('gine_em_temp', g_alpha*g_ref + g_beta, g_alpha*g + g_beta),
                           ('fusion_em', alpha*rf + beta, alpha*rh + beta)):
            state = sld_em(r, pi, plan['em'])
            row['em'][name] = state
            add(name, r + state['delta'], t + state['delta'])
    pool_stats = blind_pooling(model, data, wl, y_train, y_val, plan, result, arrays, pi)
    return dict(rows=result, pooling=pool_stats, base_calibration=dict(alpha=alpha, beta=beta),
                gine_calibration=dict(alpha=g_alpha, beta=g_beta)), arrays


def pool_drift(s, a, size_s, size_a, plan):
    scaler = Standardizer.fit(s, plan['std_floor'])
    zs, za = scaler.transform(s), scaler.transform(a)
    out = drift(s, a, plan['std_floor'])
    if zs.shape[1]:
        _, vectors = np.linalg.eigh(zs.T @ zs)
        axis = vectors[:, -1]
        if axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        out.update(pc1_source_log_v=corr(zs @ axis, np.log(size_s[:, 0])),
                   pc1_target_log_v=corr(za @ axis, np.log(size_a[:, 0])))
    else:
        out.update(pc1_source_log_v=None, pc1_target_log_v=None)
    out.update(norm_source_log_v=corr(np.linalg.norm(s, axis=1), np.log(size_s[:, 0])),
               norm_target_log_v=corr(np.linalg.norm(a, axis=1), np.log(size_a[:, 0])))
    return out


def blind_pooling(model, data, wl, y_s, y_val, plan, result, arrays, pi):
    stats = {}
    for pool in plan['pooling']:
        raw = {role: pool_view(x, pool) for role, x in data.items()}
        scale = Standardizer.fit(raw['train'], plan['std_floor'])
        x = {role: scale.transform(value) for role, value in raw.items()}
        trials = []
        for rho in plan['rho']:
            theta, bias, state = fit_linear(x['train'], np.zeros(len(y_s)), y_s, rho, True, plan['optimizer'])
            val = x['val'] @ theta + bias
            trials.append(dict(rho=rho, theta=theta, bias=bias, val_auc=float(roc_auc_score(y_val, val)),
                               val_nll=float(bce(val, y_val).mean()), optimizer=state))
        converged = [trial for trial in trials if trial['optimizer']['converged']]
        if not converged:
            raise ValueError(f'No converged source fit for {model}/{pool}')
        choices = {'auc': max(converged, key=lambda r: (r['val_auc'], r['rho'])),
                   'nll': min(converged, key=lambda r: (r['val_nll'], -r['rho']))}
        stats[pool] = dict(trials=trials, selected={k: v['rho'] for k, v in choices.items()}, drift={})
        for role in ('H0_A','H3_A'):
            stats[pool]['drift'][role] = pool_drift(raw['train'], raw[role], wl['train']['sizes'], wl[role]['sizes'], plan)
        for mode, fit in choices.items():
            g = {r: value @ fit['theta'] + fit['bias'] for r, value in x.items()}
            w = {r: item['score'] for r, item in wl.items()}
            train_val = fusion(g['val'], w['val'], g['train'], w['train'])
            alpha, beta = platt(train_val, y_val)
            for role, ref in REFERENCE.items():
                register_score(result, arrays, model, role, f'pool_{pool}_{mode}_single', g[ref], g[role], pi, log_odds=True)
                s_ref = fusion(g[ref], w[ref], g[ref], w[ref])
                s_held = fusion(g[role], w[role], g[ref], w[ref])
                register_score(result, arrays, model, role, f'pool_{pool}_{mode}_fusion',
                               alpha * s_ref + beta, alpha * s_held + beta, pi, log_odds=True)
    return stats
