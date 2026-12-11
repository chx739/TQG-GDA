"""Graph-balanced FP64 condition estimation and independent numerical checks."""
from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
import torch
from torch.nn.functional import gelu, linear


TAUS = {"1e-3": .001, "1e-2": .01, "1e-1": .1}


@dataclass(frozen=True)
class Rows:
    x: np.ndarray
    phi: np.ndarray
    residual: np.ndarray
    counts: np.ndarray

    def graphs(self, *arrays):
        bounds = np.cumsum(np.r_[0, self.counts])
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
            yield tuple(array[start:stop] for array in arrays)


def reference_rows(pool, psi):
    # Run these fixed statistics on CPU with one BLAS thread. The frozen FP32
    # graph encoder and classification replay stay on the source-bound device.
    x, z = pool.x.cpu().double(), pool.z.cpu().double()
    w1 = psi.w1.weight.detach().cpu().double()
    w2 = psi.w2.weight.detach().cpu().double()
    hidden = gelu(linear(z, w1), approximate="none")
    return x.numpy(), hidden.numpy(), (x - (z + linear(hidden, w2))).numpy()


def hidden_coordinates(hidden, counts):
    valid = counts > 0
    if not valid.any():
        return None
    weights = np.repeat(1 / counts[valid], counts[valid]) / valid.sum()
    mean = weights @ hidden
    centered = hidden - mean
    scale = max(1e-6, float(np.sqrt(weights @ np.square(centered).mean(axis=1))))
    return mean, scale


def fixed_rows(pool, raw, coordinates):
    x, hidden, residual = raw
    if coordinates is None:
        return None
    mean, scale = coordinates
    phi = np.column_stack(((hidden - mean) / scale, np.ones(len(hidden))))
    if any(not np.isfinite(value).all() for value in (x, phi, residual)):
        raise ArithmeticError("nonfinite frozen statistical rows")
    return Rows(x, phi, residual, pool.counts)


def moments(rows):
    if rows is None or not np.any(rows.counts):
        return None
    dim = rows.phi.shape[1]
    a = np.zeros((dim, dim))
    r = np.zeros((dim, rows.residual.shape[1]))
    for phi, error in rows.graphs(rows.phi, rows.residual):
        if len(phi):
            a += (phi.T @ phi) / len(phi)
            r += (phi.T @ error) / len(phi)
    n = np.count_nonzero(rows.counts)
    return (a + a.T) / (2 * n), r / n


def regularize(a, tau):
    return a + tau * np.eye(len(a))


def solve(matrix, rhs):
    lower = la.cholesky(matrix, lower=True)
    return la.cho_solve((lower, True), rhs)


def residual(matrix, theta, rhs):
    norm = la.norm
    return float(norm(matrix @ theta - rhs) / (norm(matrix) * norm(theta) + norm(rhs) + 1e-30))


def geometry(a):
    # SVD-based two-norm condition, also defined for a small negative eigenvalue
    # introduced by rounding the unregularized Gram matrix.
    values = la.eigvalsh(a)
    small = np.min(np.abs(values))
    condition = np.max(np.abs(values)) / small if small else np.inf
    return {"cond": float(condition) if np.isfinite(condition) else None, "lambda_min": float(values[0])}


@dataclass(frozen=True)
class SourceSolution:
    a: np.ndarray
    r: np.ndarray
    matrix: np.ndarray
    theta: np.ndarray
    geometry_a: dict
    geometry_matrix: dict
    error: float


def source_solution(source, tau, geometry_a=None):
    if source is None:
        return None
    a, r = source
    matrix = regularize(a, tau)
    theta = solve(matrix, r)
    return SourceSolution(a, r, matrix, theta, geometry_a if geometry_a is not None else geometry(a),
                          geometry(matrix), residual(matrix, theta, r))


def finite_gate(measurements, limits):
    names = ("e_id", "e_res_S", "e_res_ST", "e_res_id")
    if any(not np.isfinite(measurements[key]) or measurements[key] < 0 for key in names):
        raise ArithmeticError(f"invalid ridge diagnostics {measurements}")
    if limits is not None and (measurements["e_id"] > limits["e_id_max"]
                               or max(measurements[key] for key in names[1:]) > limits["e_res_max"]):
        raise ArithmeticError(f"ridge diagnostics exceed frozen limits {measurements}")


def match_solution(source, target, tau, limits=None, mix_geometry=None):
    if source is None or target is None:
        return None
    a_t, r_t = target
    a_mix = (source.a + a_t) * .5
    r_mix = (source.r + r_t) * .5
    matrix = regularize(a_mix, tau)
    theta = solve(matrix, r_mix)
    delta = theta - source.theta
    rhs_id = .5 * (r_t - regularize(a_t, tau) @ source.theta)
    # The independently constructed RHS uses the normal-equation residual
    # identity, with a general linear solver as a cross-check on the SPD path.
    delta_id = la.solve(matrix, rhs_id, assume_a="gen")
    diagnostics = {
        "A_S": source.geometry_a, "A_S_ridge": source.geometry_matrix,
        "A_ST": mix_geometry if mix_geometry is not None else geometry(a_mix),
        "A_ST_ridge": geometry(matrix),
        "e_id": float(np.max(np.abs(delta - delta_id))),
        "e_res_S": source.error, "e_res_ST": residual(matrix, theta, r_mix),
        "e_res_id": residual(matrix, delta_id, rhs_id),
        "theta_S_fro": float(la.norm(source.theta)), "theta_ST_fro": float(la.norm(theta)),
        "delta_fro": float(la.norm(delta)),
    }
    diagnostics["delta_to_source"] = (diagnostics["delta_fro"] / diagnostics["theta_S_fro"]
                                      if diagnostics["theta_S_fro"] else None)
    finite_gate(diagnostics, limits)
    return source.theta, theta, delta, diagnostics


def prepare_source(pool, psi):
    raw = reference_rows(pool, psi)
    coordinates = hidden_coordinates(raw[1], pool.counts)
    rows = fixed_rows(pool, raw, coordinates)
    stats = moments(rows)
    gram = geometry(stats[0]) if stats is not None else None
    return coordinates, rows, {key: source_solution(stats, tau, gram) for key, tau in TAUS.items()}


def prepare_match(pool, psi, coordinates, source, limits):
    rows = fixed_rows(pool, reference_rows(pool, psi), coordinates)
    stats = moments(rows)
    primary = source["1e-3"]
    gram = geometry(.5 * (primary.a + stats[0])) if primary is not None and stats is not None else None
    return rows, {key: match_solution(source[key], stats, tau, limits, gram) for key, tau in TAUS.items()}
