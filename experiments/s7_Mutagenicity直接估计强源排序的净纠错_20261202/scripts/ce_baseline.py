"""Reconstruction of the previous CE comparison described in design §§1.2, 3.1, 3.3.

No original CE implementation is present in this repository. On each natural
GINE/WL disagreement, v=t-s, and v=0 elsewhere. Conditional means under
|v|-weighting identify E[vY] if they transport within each disagreement sign
and class. The absolute scale of the CE is unnecessary for comparing alpha.
The shared Platt map on native logits is an explicit S7 calibration choice.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit

from ranking import _ids, _vector, topk


def _scores(batch):
    ids = _ids(batch['ids'])
    s = _vector(batch['s'], len(ids))
    t = _vector(batch['t'], len(ids))
    v = np.where((s > 0) != (t > 0), t - s, 0.)
    return ids, s, t, v


def _reading(batch, n):
    w = _vector(batch['w'], n)
    if np.any((w < 0) | (w > 1)):
        raise ValueError('W must be within [0,1]')
    return w


def _platt(s, t, y):
    """Each independent source graph contributes mean CE of the two endpoints.

    One affine map preserves the sign of the disagreement update and the
    straight interpolation on the native log-odds scale. Platt smoothing uses
    counts of independent source graphs. A flat solution cannot select alpha.
    """
    n1 = int(y.sum())
    n0 = len(y) - n1
    if min(n1, n0) == 0:
        return None
    targets = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    z = np.column_stack((s, t))
    center, scale = float(z.mean()), float(z.std())
    if scale == 0:
        return None
    normalized = (z - center) / scale

    def objective(pair):
        margin = pair[0] * normalized + pair[1]
        residual = expit(margin) - targets[:, None]
        loss = (np.logaddexp(0., margin) - margin * targets[:, None]).mean()
        return loss, np.array([(residual * normalized).mean(), residual.mean()])

    result = minimize(objective, (1., 0.), jac=True, method='L-BFGS-B',
                      bounds=((0., None), (None, None)),
                      options={'gtol': 1e-10, 'ftol': 1e-14, 'maxiter': 500})
    if not result.success or not np.isfinite(result.x).all() or result.x[0] <= 1e-10:
        return None
    slope = float(result.x[0] / scale)
    return {'slope': slope, 'intercept': float(result.x[1] - slope * center),
            'objective': 'graph_mean_of_both_endpoint_CEs', 'graph_counts_by_y': [n0, n1]}


def _weighted_group(w, v):
    weights = np.abs(v)
    mass = float(weights.sum())
    if not mass:
        return {'n': 0, 'mass': 0., 'mean_w': None, 'effective_n': 0.}
    normalized = weights / mass
    return {'n': len(w), 'mass': mass, 'mean_w': float(normalized @ w),
            'effective_n': float(1 / np.sum(normalized ** 2))}


def ce_optimum(s, v, moment, slope=1., intercept=0.):
    """Minimize E[softplus(a*(s+alpha*v)+b)]-alpha*a*E[vY], alpha in [0,1]."""
    s, v = np.asarray(s, dtype=float), np.asarray(v, dtype=float)
    if s.ndim != 1 or not len(s) or v.shape != s.shape or not np.isfinite(s).all() or not np.isfinite(v).all():
        raise ValueError('expected paired finite score and direction vectors')
    if slope <= 0 or not np.isfinite([slope, intercept, moment]).all():
        raise ValueError('expected finite moment and increasing probability calibration')
    def derivative(alpha):
        return float(slope * (np.mean(v * expit(slope * (s + alpha * v) + intercept)) - moment))
    left, right = derivative(0.), derivative(1.)
    if left >= 0:
        alpha = 0.
    elif right <= 0:
        alpha = 1.
    else:
        alpha = float(brentq(derivative, 0., 1.))
    base = slope * s + intercept
    gain = np.mean(np.logaddexp(0., base + slope * alpha * v) - np.logaddexp(0., base)) - alpha * slope * moment
    return {'alpha': alpha, 'estimated_ce_change': float(gain), 'gradient_at_0': left, 'gradient_at_1': right}


def fit_ce(source, source_y, judge, *, independent=True, seed=0, min_cell=5):
    """Accept source labels only. Return a fully serializable decision record.

    Source and target groups are defined by original argmax (zero is class 0).
    A target mixture outside the source mean hull, an unidentifiable group,
    or inadequate support leads to an explicit unavailable/GINE fallback.
    Seed is recorded for identifying the base model; this procedure is deterministic.
    """
    src_ids, ss, st, sv = _scores(source)
    ids, s, _, v = _scores(judge)
    if set(src_ids).intersection(ids):
        raise ValueError('source calibration and target judgment graph IDs overlap')
    if not isinstance(min_cell, int) or min_cell < 1:
        raise ValueError('min_cell must be a positive integer')
    result = {'method': 'prior_ce_reconstruction', 'definition_source': 'GDA_Equal_Budget_Ranking_Design_CN §§1.2,3.1,3.3,3.7',
              'calibration_rule': 'shared_increasing_Platt_on_independent_source_graphs',
              'decision_rule': 's+alpha*(t-s)*I[native_signs_disagree] > 0',
              'native_cutoff': 0., 'budget_rule': 'S2 raw score top-k, k=number of s>0',
              'status': 'unsupported', 'alpha': 0., 'seed': int(seed), 'min_cell': min_cell,
              'independent_source': bool(independent), 'source_ids': src_ids, 'judge_ids': ids,
              'platt': None, 'groups': {}, 'reasons': []}
    if not independent:
        result['reasons'].append('nonindependent_source_selection_fold')
        return result
    y = np.asarray(source_y)
    if y.shape != (len(src_ids),) or not np.isin(y, [0, 1]).all():
        raise ValueError('expected one aligned binary source label per graph')
    src_w = _reading(source, len(src_ids))
    w = _reading(judge, len(ids))
    platt = _platt(ss, st, y)
    if platt is None:
        result['reasons'].append('increasing_source_Platt_unavailable')
        return result
    result['platt'] = platt
    moment = 0.
    for name, sign in (('toward_one', 1), ('toward_zero', -1)):
        target_mask = sign * v > 0
        target = _weighted_group(w[target_mask], v[target_mask])
        groups = []
        for label in (0, 1):
            mask = (sign * sv > 0) & (y == label)
            groups.append(_weighted_group(src_w[mask], sv[mask]))
        record = {'source_by_y': groups, 'target': target, 'weighted_positive_rate': None}
        result['groups'][name] = record
        if not target['n']:
            continue
        if min(group['n'] for group in groups) < min_cell or target['n'] < min_cell:
            result['reasons'].append(name + ': sparse_disagreement_group')
            continue
        mu0, mu1 = (group['mean_w'] for group in groups)
        if abs(mu1 - mu0) <= 1e-12:
            result['reasons'].append(name + ': indistinguishable_source_means')
            continue
        rate = (target['mean_w'] - mu0) / (mu1 - mu0)
        if not -1e-10 <= rate <= 1 + 1e-10:
            result['reasons'].append(name + ': target_outside_source_mixture_hull')
            continue
        rate = float(np.clip(rate, 0., 1.))
        record['weighted_positive_rate'] = rate
        moment += sign * target['mass'] * rate / len(ids)
    if result['reasons']:
        return result
    result.update(ce_optimum(s, v, moment, platt['slope'], platt['intercept']))
    result.update(status='estimated', estimated_ev_y=moment)
    return result


def apply_ce(model, batch):
    """Frozen per-graph native scores and natural argmax decisions. W is unused."""
    _, s, t, v = _scores(batch)
    alpha = float(model['alpha'])
    if not 0 <= alpha <= 1:
        raise ValueError('invalid CE coefficient')
    if alpha == 0:
        z = s.copy()
    elif alpha == 1:
        z = np.where(v == 0, s, t)
    else:
        z = s + alpha * v
    return z, (z > 0).astype(np.int8)


def ce_equal_budget(model, batch):
    """Second, evaluation-only S2 decision using the current batch's GINE budget."""
    scores, _ = apply_ce(model, batch)
    k = int(np.count_nonzero(np.asarray(batch['s']) > 0))
    return topk(batch['ids'], scores, k)
