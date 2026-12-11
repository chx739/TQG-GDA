"""Refine the new-fit V4 SPD solution using compensated FP64 residuals."""
import numpy as np
import scipy.linalg as la

from graphcpf_moments import SourceSolution, finite_gate, geometry, regularize

_SPLITTER = 134217729.


def split(values):
    big = _SPLITTER * values
    high = big - (big - values)
    return high, values - high


def precise_residual(matrix, weights, rhs, *, rhs_tail=None, twofold=False):
    """Evaluate rhs - matrix @ weights using error-free FP64 transforms."""
    m_hi, m_lo = split(matrix)
    w_hi, w_lo = split(weights)
    total = rhs.copy()
    low = np.zeros_like(rhs) if rhs_tail is None else rhs_tail.copy()
    for k in range(matrix.shape[1]):
        a, b = matrix[:, k, None], weights[k]
        ah, al, bh, bl = m_hi[:, k, None], m_lo[:, k, None], w_hi[k], w_lo[k]
        product = a * b
        product_error = ((ah * bh - product) + ah * bl + al * bh) + al * bl
        subtotal = total - product
        removed = subtotal - total
        addition_error = (total - (subtotal - removed)) - (product + removed)
        total = subtotal
        low += addition_error - product_error
    high = total + low
    if not twofold:
        return high
    rounded = high - total
    return high, (total - (high - rounded)) + (low - rounded)


def refined_solve(matrix, rhs, *, independent=False, rhs_tail=None):
    if independent:
        lu, pivots = la.lu_factor(matrix)
        solve = lambda value: la.lu_solve((lu, pivots), value)
    else:
        lower = la.cholesky(matrix, lower=True)
        solve = lambda value: la.cho_solve((lower, True), value)
    theta = solve(rhs)
    return theta + solve(precise_residual(matrix, theta, rhs, rhs_tail=rhs_tail))


def normalized_residual(matrix, theta, rhs, *, rhs_tail=None):
    error = precise_residual(matrix, theta, rhs, rhs_tail=rhs_tail)
    return float(la.norm(error) / (la.norm(matrix) * la.norm(theta) + la.norm(rhs) + 1e-30))


def new_source_solution(stats, tau):
    if stats is None:
        return None
    a, rhs = stats
    matrix = regularize(a, tau)
    theta = refined_solve(matrix, rhs)
    return SourceSolution(a, rhs, matrix, theta, geometry(a), geometry(matrix),
                          normalized_residual(matrix, theta, rhs))


def new_match_solution(source, target, tau, limits):
    if source is None or target is None:
        return None
    a_t, r_t = target
    a_mix = .5 * (source.a + a_t)
    rhs = .5 * (source.r + r_t)
    matrix = regularize(a_mix, tau)
    theta = refined_solve(matrix, rhs)
    delta = theta - source.theta
    # For the assembled FP64 system, this equals half the target normal
    # residual plus the remaining source residual and matrix assembly rounding.
    # Solve it independently of both Cholesky solutions.
    rhs_id, rhs_tail = precise_residual(matrix, source.theta, rhs, twofold=True)
    delta_id = refined_solve(matrix, rhs_id, independent=True, rhs_tail=rhs_tail)
    measurements = {
        "A_S": source.geometry_a, "A_S_ridge": source.geometry_matrix,
        "A_ST": geometry(a_mix), "A_ST_ridge": geometry(matrix),
        "e_id": float(np.max(np.abs(delta - delta_id))),
        "e_res_S": source.error, "e_res_ST": normalized_residual(matrix, theta, rhs),
        "e_res_id": normalized_residual(matrix, delta_id, rhs_id, rhs_tail=rhs_tail),
        "theta_S_fro": float(la.norm(source.theta)), "theta_ST_fro": float(la.norm(theta)),
        "delta_fro": float(la.norm(delta)),
    }
    measurements["delta_to_source"] = (measurements["delta_fro"] / measurements["theta_S_fro"]
                                       if measurements["theta_S_fro"] else None)
    finite_gate(measurements, limits)
    return source.theta, theta, delta, measurements
