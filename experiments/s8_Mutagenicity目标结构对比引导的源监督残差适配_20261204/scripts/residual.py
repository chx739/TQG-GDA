"""Frozen ranks, source-only calibration and float64 residual optimization."""
from dataclasses import dataclass
from importlib import import_module
import warnings

import numpy as np
from scipy.optimize import line_search, minimize
from scipy.special import expit

from common import S7

ranking = import_module(f'experiments.{S7.name}.scripts.ranking')


def reference_values(reference, ids, gine, wl):
    cut = reference['cuts']['0.5']
    if cut['rule'] == 'ascending_key_inclusive':
        boundary = -float(cut['key'][0])
    else:
        boundary = {'all': -1., 'none': 2.}[cut['rule']]
    rank, base = ranking.predict(reference, ids, gine, wl, .5)
    return rank, base, boundary


def bce(logits, y):
    return np.logaddexp(0., np.where(y == 1, -logits, logits))


def probability_residual(logits, y):
    return np.where(y == 1, -expit(-logits), expit(logits))


def temperature_objective(alpha, centered_rank, y, penalty):
    logits = alpha[0] * centered_rank
    value = bce(logits, y).mean() + penalty * alpha[0] ** 2
    grad = probability_residual(logits, y) @ centered_rank / len(y) + 2 * penalty * alpha[0]
    return float(value), np.array([grad])


def fit_temperature(centered_rank, y, cfg):
    result = minimize(temperature_objective, np.array([cfg['initial']], dtype=np.float64),
                      args=(centered_rank, y, cfg['penalty']),
                      method='L-BFGS-B', jac=True, bounds=[(cfg['min'], None)],
                      options=dict(gtol=cfg['gtol'], ftol=0., maxiter=cfg['maxiter']))
    return dict(alpha=float(result.x[0]), converged=bool(result.success), status=int(result.status),
                nit=result.nit, nfev=result.nfev, objective=result.fun, gradient=result.jac,
                message=str(result.message))


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray
    kept: np.ndarray

    @classmethod
    def fit(cls, source, min_std=1e-8):
        source = np.asarray(source, dtype=np.float64)
        mean, std = source.mean(axis=0), source.std(axis=0, ddof=0)
        return cls(mean, std, std >= min_std)

    def transform(self, features):
        features = np.asarray(features, dtype=np.float64)
        return (features[:, self.kept] - self.mean[self.kept]) / self.std[self.kept]


def endpoint_weights(n, pairs, weights):
    return np.bincount(pairs.ravel(), weights.repeat(2), minlength=n)


@dataclass(frozen=True)
class Objective:
    z: np.ndarray
    base: np.ndarray
    y: np.ndarray
    rho: float
    strength: float = 0.
    pairs: np.ndarray | None = None
    pair_weights: np.ndarray | None = None
    node_weights: np.ndarray | None = None

    def __post_init__(self):
        for weights in (self.pair_weights, self.node_weights):
            if weights is not None and (not np.isfinite(weights).all() or np.any(weights < 0)):
                raise ValueError('Auxiliary weights must be finite and nonnegative')
        if self.pair_weights is not None and self.pair_weights.shape != (len(self.pairs),):
            raise ValueError('Expected one weight per pair')
        if self.node_weights is not None and self.node_weights.shape != self.y.shape:
            raise ValueError('Expected one weight per graph')
        if self.pair_weights is not None and self.node_weights is not None:
            raise ValueError('Specify one auxiliary loss')

    def __call__(self, theta):
        logits = self.base + self.z @ theta
        residual = probability_residual(logits, self.y)
        total = bce(logits, self.y).mean() + .5 * self.rho * (theta @ theta)
        slope = residual / len(self.y)
        auxiliary = 0.
        if self.strength and (self.pair_weights is not None or self.node_weights is not None):
            if self.pair_weights is not None:
                i, j = self.pairs.T
                delta = residual[i] - residual[j]
                weighted = self.pair_weights * delta
                auxiliary = float(weighted @ delta)
                residual_slope = 2 * (np.bincount(i, weighted, minlength=len(logits)) -
                                      np.bincount(j, weighted, minlength=len(logits)))
            else:
                weighted = self.node_weights * residual
                auxiliary = float(weighted @ residual)
                residual_slope = 2 * weighted
            slope += self.strength * residual_slope * expit(logits) * expit(-logits)
        return float(total + self.strength * auxiliary), self.z.T @ slope + self.rho * theta, auxiliary


def _lbfgs_direction(gradient, memory):
    q = gradient.copy()
    coefficients = []
    for s, y, inv_sy in reversed(memory):
        coefficient = inv_sy * (s @ q)
        coefficients.append(coefficient)
        q -= coefficient * y
    if memory:
        s, y, _ = memory[-1]
        q *= (s @ y) / (y @ y)
    for (s, y, inv_sy), coefficient in zip(memory, reversed(coefficients), strict=True):
        q += (coefficient - inv_sy * (y @ q)) * s
    return -q


def grad_norm(gradient):
    return float(np.max(np.abs(gradient), initial=0.))


def optimize(objective, initial, cfg, *, inactive_auxiliary=False):
    """Limited-memory BFGS, accepting only independently checked strong-Wolfe steps."""
    x = np.array(initial, dtype=np.float64, copy=True)
    last_x, last_result = None, None
    evaluations = 0

    def evaluate(x):
        nonlocal last_x, last_result, evaluations
        if last_x is None or not np.array_equal(last_x, x):
            last_x = x.copy()
            last_result = objective(x)
            evaluations += 1
        return last_result

    def value(x):
        return evaluate(x)[0]

    def gradient(x):
        return evaluate(x)[1]

    obj, grad, aux = evaluate(x)
    obj_start, aux_start = obj, aux
    memory, trace = [], []
    unsuccessful = 0
    status = 'inactive_auxiliary' if inactive_auxiliary else 'iteration_limit'
    for _ in range(0 if inactive_auxiliary else cfg['maxiter']):
        if grad_norm(grad) < cfg['gtol']:
            break
        direction = _lbfgs_direction(grad, memory)
        # Retry with steepest descent only after an unusable quasi-Newton search.
        for attempt in range(2 if memory else 1):
            if attempt or grad @ direction >= 0:
                memory.clear()
                direction = -grad
            before = float(grad @ direction)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='The line search algorithm did not converge')
                step, *_ = line_search(value, gradient, x, direction, gfk=grad, old_fval=obj,
                                       c1=cfg['c1'], c2=cfg['c2'], maxiter=cfg['line_search_maxiter'])
            if step is not None and step > 0 and np.isfinite(step):
                next_x = x + step * direction
                next_obj, next_grad, next_aux = evaluate(next_x)
                after = float(next_grad @ direction)
                armijo = obj + cfg['c1'] * step * before
                curvature = cfg['c2'] * abs(before)
                if before < 0 and next_obj <= armijo and abs(after) <= curvature:
                    break
            unsuccessful += 1
        else:
            status = 'line_search_failed'
            break

        s, y = next_x - x, next_grad - grad
        sy = float(s @ y)
        yy = float(y @ y)
        if sy > 1e-30 and yy > 1e-30:
            memory.append((s, y, 1 / sy))
            memory = memory[-cfg['history_size']:]
        trace.append(dict(step=step, obj_before=obj, obj_after=next_obj, aux_after=next_aux,
                          derivative_before=before, derivative_after=after,
                          grad_inf_norm=grad_norm(next_grad), nfev=evaluations))
        x, obj, grad, aux = next_x, next_obj, next_grad, next_aux
    converged = grad_norm(grad) < cfg['gtol']
    if converged and not inactive_auxiliary:
        status = 'converged'
    return x, dict(converged=converged, status=status, nit=len(trace), nfev=evaluations,
                   grad_inf_norm=grad_norm(grad), obj_start=obj_start, obj_end=obj,
                   aux_start=aux_start, aux_end=aux, gradient=grad, steps=trace,
                   failed_searches=unsuccessful,
                   history=[dict(s=s, y=y, inverse_curvature=inv_sy) for s, y, inv_sy in memory])


def fit_source(z, base, y, z_cal, base_cal, y_cal, plan):
    trials = []
    for rho in sorted(plan['rho_grid'], reverse=True):
        theta, state = optimize(Objective(z, base, y, rho), np.zeros(z.shape[1]), plan['optimizer'])
        ce = float(bce(base_cal + z_cal @ theta, y_cal).mean())
        trials.append(dict(rho=rho, theta=theta, calibration_ce=ce, optimizer=state))
    best = min(trials, key=lambda fit: (fit['calibration_ce'], -fit['rho']))
    return best, trials


def infer(theta, z, alpha, rank, cut, base_action):
    score = alpha * (rank - cut) + z @ theta
    natural = np.where(score == 0., base_action, score > 0.).astype(np.int8)
    return score, natural


def order_by(ids, score, *, rank=None, gine=None):
    keys = [np.asarray(ids, dtype=np.int64)]
    if gine is not None:
        keys.append(-np.asarray(gine))
    if rank is not None:
        keys.append(-np.asarray(rank))
    keys.append(-np.asarray(score))
    return np.lexsort(keys)


def prediction(score, logit, natural, order, budget):
    equal = np.zeros(len(score), dtype=np.int8)
    equal[order[:budget]] = 1
    return dict(score=score, logit=logit, natural=natural, order=order, equal=equal)
