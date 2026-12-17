"""Label-free transfer summaries and numerical gates (§7.1)."""
import numpy as np
import torch
from scipy.stats import rankdata

from adjust12 import distribution


def corr(x, y, ranks=False):
    if ranks:
        x, y = rankdata(x), rankdata(y)
    if len(x) < 2 or min(x.std(), y.std()) <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def coordinate(x, ell):
    rho = corr(x, ell, True)
    return dict(**distribution(x), spearman=rho,
                reason="constant ranks or fewer than two rows" if rho is None else None)


def scales(vS, ell):
    if len(ell) == 0:
        return ell.copy(), dict(vS=None, vT=None, saturation=None, Full_vS=None,
                                DualScale_vS=None, DualScale_vT=None, reason="empty target")
    vT = (ell - ell.mean()) / ell.std() if ell.std() > 1e-8 else np.zeros_like(ell)
    return vT, dict(vS=coordinate(vS, ell), vT=coordinate(vT, ell),
                    saturation=float(np.mean(np.abs(vS) > .99)),
                    Full_vS=None, DualScale_vS=None, DualScale_vT=None)


def score_diag(scores):
    p = scores["Strong"]
    result = {}
    for key, x in scores.items():
        if not np.isfinite(x).all():
            raise ArithmeticError("non-finite scores")
        diff = x - p
        result[key] = dict(min=float(x.min()), max=float(x.max()),
                           outside=float(((x < 0) | (x > 1)).mean()),
                           positive_rate=float((x >= .5).mean()),
                           flip_rate=float(((x >= .5) != (p >= .5)).mean()),
                           mean_abs_diff=float(np.abs(diff).mean()), diff=distribution(diff))
    return result


def check(errors, name, value, scale=1.):
    error = float(np.max(np.abs(value)))
    if not np.isfinite(error) or error > 1e-10 * scale:
        raise ArithmeticError(f"{name} failed ({error})")
    errors[name] = error


def source_effects(E, W, w, B, families, u, p, A, P0, direct, errors):
    norm = np.linalg.norm
    first, second = p - P0 @ w, A @ w
    check(errors, "direct", direct - (first + second))
    coef = corr(first, second)
    singular = np.linalg.svd(B, compute_uv=False)
    gain = float(np.max(singular / (1 + singular**2)))
    w2, e2, u2 = map(float, [norm(w), norm(E), norm(u)])
    scale = e2 * w2
    check(errors, "max_gain_excess", max(0., gain - .5))
    check(errors, "weight_excess", max(0., w2 - .5))
    check(errors, "u_excess", max(0., u2 - scale), max(1., u2))
    return dict(E_norm=e2, EW_norm=float(norm(E @ W)), w_l1=float(norm(w, 1)), w_l2=w2,
                same_family_max=float(np.abs(W[np.equal.outer(families, families)]).max()),
                max_gain=gain, u_norm=u2, u=distribution(u),
                cancellation=u2/scale if scale else None,
                cancellation_reason=None if scale else "zero E or w norm",
                direct=dict(first_std=float(first.std()), second_std=float(second.std()),
                            pearson=coef, reason="constant component" if coef is None else None))


def spectrum(U, centered):
    left, singular, _ = np.linalg.svd(U, full_matrices=False)
    lam = singular**2
    shrink = lam / (lam + .05 * len(U))
    energy = (left.T @ centered)**2
    groups = []
    used = 0.
    i = 0
    while i < len(lam) and singular[i] > 1e-12 * singular[0]:
        j = i + 1
        while (j < len(lam) and singular[j] > 1e-12 * singular[0] and
               lam[i] - lam[j] <= 1e-12 * max(1., lam[0])):
            j += 1
        total = float(energy[i:j].sum())
        groups.append(dict(first=i, count=j-i, energy=total))
        used += total
        i = j
    return shrink, dict(singular_values=singular.tolist(), shrinkage=shrink.tolist(),
                        projection_groups=groups, orthogonal_energy=max(0., float(centered @ centered)-used))


def regression(ridge, ab, u, c, r, p, score):
    U, d = ridge.U.numpy(), ridge.d.numpy().ravel()
    centered = u - u.mean()
    shrink, spec = spectrum(U, centered)
    P, J = ridge.apply(torch.ones((len(U), 1), dtype=torch.float64))
    errors = {}
    check(errors, "U_mean", U.mean(0))
    check(errors, "r_mean", r.mean())
    check(errors, "c_mean", (score-p).mean()-c)
    check(errors, "P_rows", P.numpy()-1)
    check(errors, "J0_rows", J.numpy()-1)
    check(errors, "trace", d.sum()-1-shrink.sum())
    nr, nu = float(np.linalg.norm(r)), float(np.linalg.norm(centered))
    check(errors, "shrink_excess", max(0., nr-ab[1]*nu), max(1., np.linalg.norm(u)))
    return dict(**spec, checks=errors, trace=float(d.sum()), d_mean=float(d.mean()),
                d_p90=float(np.quantile(d, .9)), d_max=float(d.max()), min_margin=ridge.margin,
                condition=float(np.linalg.cond(ridge.C.numpy())), residual=ridge.residual,
                ratio=nr/nu if nu else None, ratio_reason=None if nu else "constant u",
                centered_u_norm=nu, r_norm=nr, u=distribution(u), r=distribution(r),
                c=c, c_energy=c*c, r_energy=float(np.mean(r*r)))
