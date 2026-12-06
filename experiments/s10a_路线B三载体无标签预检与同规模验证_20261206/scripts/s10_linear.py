"""Source-fitted linear bases and logistic readouts."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x):
        sd = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(sd > 1e-8, sd, 1.))

    def __call__(self, x):
        return (x - self.mean) / self.scale


@dataclass(frozen=True)
class Axes:
    scaler: Scaler
    vectors: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, x, dim):
        scaler = Scaler.fit(x)
        z = scaler(x)
        val, vec = np.linalg.eigh(z.T @ z / len(z))
        ids = np.argsort(val)[::-1][:min(dim, x.shape[1])]
        vectors = vec[:, ids]
        signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(len(ids))])
        return cls(scaler, vectors * signs, np.sqrt(np.maximum(val[ids], 1e-12)))

    def __call__(self, x):
        return self.scaler(x) @ self.vectors / self.scales


@dataclass(frozen=True)
class Head:
    coef: np.ndarray
    bias: float
    converged: bool

    def __call__(self, x):
        return x @ self.coef + self.bias


def nll(y, s):
    return np.logaddexp(0., np.where(np.asarray(y) > 0, -s, s))


def logistic_head(x, y, rho, extra=None, weights=None):
    if len(y) < 2 or np.unique(y).size != 2:
        raise ValueError('A source readout needs both classes')
    weights = np.full(len(y), 1. / len(y)) if weights is None else weights / weights.sum()

    def objective(p):
        w, b = p[:-1], p[-1]
        s = x @ w + b
        reg = rho * w
        if extra is not None:
            reg = reg + extra @ w
        residual = weights * (expit(s) - y)
        return float(weights @ nll(y, s) + .5 * w @ reg), np.r_[x.T @ residual + reg, residual.sum()]

    initial = np.r_[np.zeros(x.shape[1]), logit(np.clip(weights @ y, 1e-8, 1-1e-8))]
    result = minimize(objective, initial, method='L-BFGS-B', jac=True,
                      options={'maxiter': 300, 'gtol': 1e-8, 'ftol': 1e-13})
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ValueError('Nonfinite logistic fit')
    return Head(result.x[:-1], float(result.x[-1]), bool(result.success))


def select_ridge(x, y, cal, y_cal, grid):
    trials = []
    for rho in grid:
        head = logistic_head(x, y, rho)
        trials.append((float(nll(y_cal, head(cal)).mean()), float(rho), head))
    _, rho, head = min(trials, key=lambda r: r[:2])
    return rho, head
