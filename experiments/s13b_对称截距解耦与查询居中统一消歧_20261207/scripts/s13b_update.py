"""Symmetric intercept CV and query-centered fusion over frozen Step 4 fits."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from s11b_v2_update import ActiveFits, Margins, balanced, max_allowed_mu, minority_count, select_cv, simplex


def calibrate_intercept(scores, y):
    """Fit a balanced, damped intercept with slope fixed at one."""
    weights = balanced(y)
    damping = .01

    def gradient(bias):
        return weights @ (expit(scores + bias) - y) + damping * bias

    # The balanced data term has derivative in [-1, 1].
    bound = 2. / damping
    return float(brentq(gradient, -bound, bound))


def direction_evidence(anchor, uniform, cfg, rows, y, folds):
    n_min = minority_count(y)
    cap = max_allowed_mu(y)
    common = dict(n_min=n_min, single_class=n_min == 0)
    if n_min == 0 or folds is None or len(folds) < 2:
        return {}, dict(common, mu_cv=0., max_mu=0., cv={}, calibration={})

    zero = np.empty(len(y))
    # Keep the comparison's zero point at the frozen source anchor.
    anchor_scores = anchor.base_a[rows]
    calibration = {'0': []}
    for tr, va in folds:
        shift = calibrate_intercept(anchor_scores[tr], y[tr])
        zero[va] = anchor_scores[va] + shift
        calibration['0'].append(shift)

    raw, calibrated = {}, {}
    for mu in sorted(float(m) for m in cfg['mu'] if 0. < m <= cap):
        held = np.empty(len(y))
        shifts = np.empty(len(y))
        fold_shifts = []
        for tr, va in folds:
            fold_mu = min(mu, .25) if minority_count(y[tr]) == 0 else mu
            fitted = anchor.solve(uniform, rows[tr], y[tr], fold_mu)
            if fitted is None:
                break
            shift = calibrate_intercept(anchor.held(fitted, rows[tr]), y[tr])
            held[va] = anchor.held(fitted, rows[va])
            shifts[va] = shift
            fold_shifts.append(shift)
        else:
            raw[mu] = held
            calibrated[mu] = held + shifts
            calibration[f'{mu:g}'] = fold_shifts

    proposed, cv = select_cv(y, zero, calibrated, cfg['min_gain_se'])
    return raw, dict(common, mu_cv=proposed, max_mu=min(cap, float(max(cfg['mu']))),
                     cv=cv, calibration=calibration)


@dataclass(frozen=True)
class QueryCenter:
    mean: np.ndarray
    std: np.ndarray
    clip: float

    @classmethod
    def fit(cls, unlabeled_a, train_rows, clip):
        a = np.clip(unlabeled_a, -clip, clip)
        return cls(a[train_rows].mean(axis=0), a.std(axis=0), clip)

    def __call__(self, scores):
        return (np.clip(scores, -self.clip, self.clip) - self.mean) / (self.std + 1e-8)


class CenteredFits(ActiveFits):
    def dir_sym(self, ix, y, folds):
        anchor = self.an
        held, evidence = direction_evidence(anchor, self.uniform, self.cfg, ix, y, folds)
        proposed = evidence['mu_cv']
        fitted = anchor.solve(self.uniform, ix, y, proposed) if proposed > 0. else None
        if fitted is None:
            margins = Margins.logits(anchor.base_a, anchor.base_h)
            mu = 0.
        else:
            margins = anchor.margins(fitted)
            mu = proposed
        oof = held[mu] if mu > 0. and evidence['n_min'] >= 2 else anchor.base_a[ix]
        return margins, dict(evidence, mu=mu, fallback=mu == 0.), np.clip(oof, -self.clip, self.clip)

    def centered_oof(self, ix, y, folds, split, *, include_v2):
        """Select each dynamic fit inside its outer training fold, on unit scale."""
        if minority_count(y) < 2:
            return None, None
        main = np.empty((len(ix), 2))
        control = np.empty_like(main) if include_v2 else None
        for tr, va in folds:
            rows, labels = ix[tr], y[tr]
            inner = split(rows, labels)
            fitted = np.column_stack((self.dir_sym(rows, labels, inner)[0].la,
                                      self.reweight(rows, labels, inner)[0].la))
            main[va] = QueryCenter.fit(fitted, rows, self.clip)(fitted[ix[va]])
            if include_v2:
                v2 = self.dir_anchored(rows, labels, inner)[0].la
                control[va, 0] = QueryCenter.fit(v2, rows, self.clip)(v2[ix[va]])
        if include_v2:
            control[:, 1] = main[:, 1]
        return main, control

    def centered_matrices(self, hyp, ix, y, direction, reweight, oof):
        _, a, h, prior = self.unified_matrices(hyp, ix, y, direction, reweight)
        center = QueryCenter.fit(a, ix, self.clip)
        q = center(a[ix])
        if oof is not None:
            q[:, -2:] = oof
        return q, center(a), center(h), prior

    def centered_unified(self, matrices, y, direction, reweight, reference):
        unit_q, unit_a, unit_h, prior = matrices
        # Apply the common reference scale to the unit-scale columns.
        q, a, h = reference * unit_q, reference * unit_a, reference * unit_h
        weights, bias, ok = simplex(q, y, self.cfg['tau_uni'], prior)
        frozen = bool(np.allclose(weights, prior, atol=1e-12, rtol=0.) and bias == 0.)
        n_min = minority_count(y)
        return (Margins.logits(a @ weights + bias, h @ weights + bias),
                dict(weights=weights.tolist(), bias=bias, n_min=n_min, single_class=n_min == 0,
                     oof_reverted=n_min < 2, mu_star=direction[1]['mu'],
                     beta_star=reweight[1]['beta'], fallback=not ok or frozen),
                (a, h))
