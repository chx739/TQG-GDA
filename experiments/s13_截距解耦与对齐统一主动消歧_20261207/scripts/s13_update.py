"""S13 CV calibration and unlabeled A alignment over the frozen Step 4 fits."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from s11b_v2_update import ActiveFits, Margins, balanced, max_allowed_mu, minority_count, select_cv, simplex, smooth


def calibrate_zero(scores, y, method):
    """Fit the fold-training zero point with equal class mass and fixed damping."""
    if method not in ('intercept', 'platt'):
        raise ValueError(f'Unknown zero-point calibration {method}')
    w = balanced(y)
    damping = .01

    def intercept(slope):
        def gradient(bias):
            return w @ (expit(slope * scores + bias) - y) + damping * bias

        # Balanced weights sum to one, so the unregularized derivative lies in [-1, 1].
        bound = 2. / damping
        return brentq(gradient, -bound, bound)

    if method == 'intercept':
        return 1., intercept(1.)

    def profiled_gradient(slope):
        bias = intercept(slope)
        r = expit(slope * scores + bias) - y
        return (w * scores) @ r + damping * (slope - 1.)

    # The inner intercept optimum makes this the derivative of the strictly
    # convex profiled objective. Its nonnegative optimum is the boundary or a root.
    upper = 2. + (w @ np.abs(scores)) / damping
    slope = 0. if profiled_gradient(0.) >= 0. else brentq(profiled_gradient, 0., upper)
    return slope, intercept(slope)


@dataclass(frozen=True)
class Scale:
    mean: np.ndarray
    std: np.ndarray
    clip: float

    @classmethod
    def fit(cls, unlabeled_a, clip):
        a = np.clip(unlabeled_a, -clip, clip)
        return cls(a.mean(axis=0), a.std(axis=0), clip)

    def __call__(self, scores):
        return (np.clip(scores, -self.clip, self.clip) - self.mean) / (self.std + 1e-8)


def fold_positive_fit(anchor, uniform, ix, y, tr, mu):
    fold_mu = min(mu, 0.25) if minority_count(y[tr]) == 0 else mu
    return anchor.solve(uniform, ix[tr], y[tr], fold_mu)


class TargetAffine:
    """Compute each candidate's nonnegative affine part in unlabeled A score space."""

    def __init__(self, anchor):
        # Subtract an observed score first so a constant column has exactly
        # zero centered variance, even when its decimal value rounds in a sum.
        self.origin = float(anchor.base_a[0])
        relative = anchor.base_a - self.origin
        self.relative_mean = float(relative.mean())
        centered = relative - self.relative_mean
        denom = centered @ centered
        self.direction = centered @ anchor.a / denom if denom > 0. else None
        self.feature_mean = anchor.a.mean(axis=0)

    def __call__(self, fit, frozen_scores):
        scale = max(0., 1. + float(self.direction @ fit)) if self.direction is not None else 0.
        centered = (frozen_scores - self.origin) - self.relative_mean
        return scale * centered + (self.origin + self.relative_mean) + self.feature_mean @ fit


def numerical_affine(full, affine):
    # Frozen features are stored and source-standardized in float32. At that
    # resolution, rounding-equivalent logits carry no directional evidence.
    magnitude = np.maximum(1., np.maximum(np.abs(full), np.abs(affine)))
    return bool(np.all(np.abs(full - affine) <= np.finfo(np.float32).eps * magnitude))


def affine_on_validation(source, candidate):
    """Test whether the observed validation prediction contains directional evidence."""
    x = source - source[0]
    y = candidate - candidate[0]
    center_x, center_y = x - x.mean(), y - y.mean()
    denom = center_x @ center_x
    scale = max(0., float(center_x @ center_y / denom)) if denom > 0. else 0.
    fitted = candidate[0] + y.mean() + scale * center_x
    return numerical_affine(candidate, fitted)


def direction_evidence(an, uniform, cfg, ix, y, folds, method):
    """Derive the calibrated fold losses and the frozen 1-SE selection."""
    n_min = minority_count(y)
    cap = max_allowed_mu(y)
    common = dict(n_min=n_min, single_class=n_min == 0)
    if n_min == 0 or folds is None or len(folds) < 2:
        return {}, dict(common, mu_cv=0., max_mu=0., cv={}, calibration=[], affine_folds={}, direction_cv={})

    zero = np.empty(len(y))
    # The comparator freezes the source anchor direction. Its centered
    # source-only solution can move that direction under the WL penalty.
    anchor_scores = an.base_a[ix]
    calibration = []
    for tr, va in folds:
        slope, shift = calibrate_zero(anchor_scores[tr], y[tr], method)
        zero[va] = slope * anchor_scores[va] + shift
        calibration.append(dict(slope=float(slope), shift=shift))

    projection = TargetAffine(an)
    values, direction_cv, affine_folds = {}, {}, {}
    for mu in sorted(float(m) for m in cfg['mu'] if 0. < m <= cap):
        held = np.empty(len(y))
        affine_only = np.empty(len(y))
        affine = 0
        for tr, va in folds:
            fit = fold_positive_fit(an, uniform, ix, y, tr, mu)
            if fit is None:
                break
            held[va] = an.held(fit, ix[va])
            estimated = projection(fit, anchor_scores[va])
            pure_affine = numerical_affine(held[va], estimated) or affine_on_validation(anchor_scores[va], held[va])
            affine += pure_affine
            affine_only[va] = held[va] if pure_affine else estimated
        else:
            values[mu] = held
            _, diag = select_cv(y, affine_only, {mu: held}, cfg['min_gain_se'])
            direction_cv.update(diag)
            affine_folds[f'{mu:g}'] = affine

    multiplier = cfg['min_gain_se']
    eligible = {mu for mu in values if direction_passes(direction_cv[f'{mu:g}'], multiplier)}
    proposed, cv = select_cv(y, zero, values, multiplier, allowed_keys=eligible)
    return values, dict(common, mu_cv=proposed, max_mu=min(cap, float(max(cfg['mu']))), cv=cv,
                        calibration=calibration, affine_folds=affine_folds, direction_cv=direction_cv)


def legacy_fold_margins(fits, rows, y, folds, direction, reweight):
    """Reproduce both frozen v2 fold fits for the alignment-only ablation."""
    if minority_count(y) < 2:
        return
    mu, beta = direction[1]['mu'], reweight[1]['beta']
    for tr, va in folds:
        direction_fit = fold_positive_fit(fits.an, fits.uniform, rows, y, tr, mu) if mu > 0. else None
        direction_oof = (Margins.logits(fits.an.base_a, fits.an.base_h) if direction_fit is None
                         else fits.an.margins(direction_fit))
        rw_fit = None
        if beta > 0.:
            weights, kl = smooth(fits.impact(rows[tr], y[tr]), beta)
            if kl <= fits.cfg['kl']:
                rw_fit = fits.rw.solve(weights)
        rw_oof = Margins.logits(fits.rw.base_a, fits.rw.base_h) if rw_fit is None else fits.rw.margins(rw_fit)
        yield va, direction_oof, rw_oof


class AlignedFits(ActiveFits):
    def dir_calibrated(self, ix, y, folds, *, method):
        """Change the OOF zero comparator, then use the frozen refit and fallback."""
        an = self.an
        fallback = Margins.logits(an.base_a, an.base_h)
        values, diag = direction_evidence(an, self.uniform, self.cfg, ix, y, folds, method)
        proposed = diag['mu_cv']
        best = an.solve(self.uniform, ix, y, proposed) if proposed > 0. else None
        margins = an.margins(best) if best is not None else fallback
        mu = proposed if best is not None and not numerical_affine(
            margins.la, TargetAffine(an)(best, an.base_a),
        ) else 0.
        held = values[mu] if mu > 0. and diag['n_min'] >= 2 else an.base_a[ix]
        return (margins if mu else fallback,
                dict(diag, mu=mu, fallback=mu == 0.),
                np.clip(held, -self.clip, self.clip))

    def aligned_oof(self, ix, y, folds, fit, inner_folds):
        """Select and fit each model using only that outer fold's training labels."""
        if minority_count(y) < 2:
            return None
        transformed = np.empty(len(ix))
        for tr, va in folds:
            rows, labels = ix[tr], y[tr]
            fitted = fit(rows, labels, inner_folds(rows, labels))[0]
            transformed[va] = Scale.fit(fitted.la, self.clip)(fitted.la[ix[va]])
        return transformed

    def aligned_legacy_oof(self, ix, y, folds, direction, reweight):
        if minority_count(y) < 2:
            return None, None
        aligned_direction, aligned_reweight = np.empty(len(ix)), np.empty(len(ix))
        for va, dr, rw in legacy_fold_margins(self, ix, y, folds, direction, reweight):
            for margins, frozen, aligned in ((dr, direction, aligned_direction), (rw, reweight, aligned_reweight)):
                held = margins.la[ix[va]]
                if not np.allclose(np.clip(held, -self.clip, self.clip), frozen[2][va], atol=1e-12, rtol=1e-12):
                    raise PermissionError('Alignment-only fold predictions differ from frozen v2')
                aligned[va] = Scale.fit(margins.la, self.clip)(held)
        return aligned_direction, aligned_reweight

    def aligned_matrices(self, hyp, ix, y, dir_res, rw_res, aligned_dir, aligned_rw):
        q, a, h, prior = self.unified_matrices(hyp, ix, y, dir_res, rw_res)
        scale = Scale.fit(a, self.clip)
        q, a, h = scale(q), scale(a), scale(h)
        if aligned_dir is not None:
            q[:, -2] = aligned_dir
        if aligned_rw is not None:
            q[:, -1] = aligned_rw
        return q, a, h, prior

    def aligned_unified(self, matrices, y, dir_res, rw_res, *, drop_reweight=False):
        q, a, h, prior = matrices
        if drop_reweight:
            q, a, h, prior = q[:, :-1], a[:, :-1], h[:, :-1], prior[:-1]
        weight, bias, ok = simplex(q, y, self.cfg['tau_uni'], prior)
        frozen = bool(np.allclose(weight, prior, atol=1e-12, rtol=0.) and bias == 0.)
        n_min = minority_count(y)
        return (Margins.logits(a @ weight + bias, h @ weight + bias),
                dict(weights=weight.tolist(), bias=bias, n_min=n_min, single_class=n_min == 0,
                     oof_reverted=n_min < 2, mu_star=dir_res[1]['mu'],
                     beta_star=0. if drop_reweight else rw_res[1]['beta'], fallback=not ok or frozen),
                (a, h))


def direction_passes(directional, multiplier):
    return directional['gain'] > multiplier * directional['se']
