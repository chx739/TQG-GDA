"""Single-threaded float64 alignment and logistic diagnostics."""
import base64

import numpy as np
import torch
from scipy.linalg.blas import daxpy, ddot
from scipy.optimize import minimize
from scipy.special import expit


def complement(basis):
    d, k = basis.shape
    columns = list(np.ascontiguousarray(basis.T))
    if k < d:
        for x in np.eye(d):
            for _ in range(2):
                for u in columns:
                    x = daxpy(u, x, a=-ddot(u, x))
            norm = np.linalg.norm(x)
            if norm > 1e-10:
                columns.append(x / norm)
                if len(columns) == d:
                    break
    if len(columns) != d:
        raise ArithmeticError("incomplete orthogonal complement")
    return np.stack(columns[k:], axis=1) if k < d else np.empty((d, 0))


def solve(c):
    u, s, vt = np.linalg.svd(c)
    k = int((s > s[0] * 1e-12).sum())
    a, b = u[:, :k], vt[:k].T
    q = a @ b.T + complement(a) @ complement(b).T if k else np.eye(len(c))
    orth = float(np.abs(q.T @ q - np.eye(len(q))).max())
    obj = float(abs((q * c).sum() - s.sum()) / max(1., s.sum()))
    if not (orth < 1e-8 and obj < 1e-8):
        raise ArithmeticError(f"invalid alignment {orth=} {obj=}")
    return q, dict(rank=k, spectrum=s.tolist(), orth_error=orth, objective_error=obj,
                   q_f64le_base64=base64.b64encode(q.astype("<f8").tobytes()).decode())


@torch.no_grad()
def align(left, right, source, target=None):
    domains = {"source": source}
    if target is not None:
        domains["target"] = target
    # Sufficient statistics for ||H_S Q - H_T||², graph means in ID order.
    c = np.zeros((4, 128, 128))
    moments = {}
    for name, data in domains.items():
        cross = np.zeros_like(c)
        energy = np.zeros(4)
        for batch in data.batches(data.ids.argsort(kind="stable")):
            a, b = [], []
            left(batch, collect=a)
            right(batch, collect=b)
            pair = torch.stack(a + b).cpu().double().numpy()
            start = 0
            for n in batch.counts:
                x, y = pair[:4, start:start+n], pair[4:, start:start+n]
                cross += (x.transpose(0, 2, 1) @ y) / n
                energy += (np.square(x).sum((1, 2)) + np.square(y).sum((1, 2))) / n
                start += n
        cross /= len(data.ids)
        moments[name] = cross, energy / len(data.ids)
        c += cross / len(domains)
    qs, rows = [], []
    for i, ci in enumerate(c):
        q, row = solve(ci)
        for name, (cross, energy) in moments.items():
            row[name] = dict(before=max(0., float((energy[i]-2*np.trace(cross[i])) / 128)),
                             after=max(0., float((energy[i]-2*(cross[i]*q).sum()) / 128)))
        qs.append(q)
        rows.append(row)
    return torch.from_numpy(np.stack(qs)), rows


@torch.no_grad()
def features(encoder, data):
    return torch.cat([encoder(b) for b in data.batches()]).cpu().double().numpy()


def objective(theta, x, y):
    w = theta[:-1]
    m = x @ w + theta[-1]
    r = expit(m) - y
    return (np.logaddexp(0., (1 - 2*y) * m).sum() + .5 * (w @ w),
            np.r_[x.T @ r + w, r.sum()])


def fit_probe(x, y):
    fit = minimize(objective, np.zeros(x.shape[1]+1), args=(x, y), jac=True,
                   method="L-BFGS-B", options=dict(maxiter=1000, ftol=1e-12, gtol=1e-6))
    if (not fit.success or fit.nit >= 1000
            or not np.isfinite(np.r_[fit.fun, fit.x, fit.jac]).all()):
        raise ArithmeticError(f"linear probe failed {fit.message}")
    return torch.from_numpy(fit.x), dict(iterations=int(fit.nit), loss=float(fit.fun))
