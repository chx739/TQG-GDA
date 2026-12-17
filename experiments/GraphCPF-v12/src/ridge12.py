"""FP64 task ridge and differentiable leave-one-graph-out operators."""
import numpy as np
import torch


def checked_solve(C, factor, rhs):
    x = torch.cholesky_solve(rhs, factor)
    with torch.no_grad():
        norm = torch.linalg.vector_norm
        err = float(norm(C @ x - rhs))
        scale = float(norm(C) * norm(x) + norm(rhs))
        residual = err / scale if scale else (0. if not err else np.inf)
        if not np.isfinite([err, scale, residual]).all() or residual > 1e-10:
            raise ArithmeticError("ridge residual out of bounds")
    return x, residual


def task_fit(B, targets):
    x, y = [torch.as_tensor(a, dtype=torch.float64) for a in (B, targets)]
    C = x.T @ x + torch.eye(x.shape[1], dtype=x.dtype)
    w, err = checked_solve(C, torch.linalg.cholesky(C), x.T @ y)
    return w.numpy(), err


def rebuild(B, families):
    W = np.zeros((len(families), len(families)))
    residual = 0.
    for family in np.unique(families):
        mask = families == family
        w, err = task_fit(B[:, ~mask], B[:, mask])
        W[np.ix_(~mask, mask)] = w
        residual = max(residual, err)
    return W, residual


def normalize(h):
    return h / torch.linalg.vector_norm(h, dim=1, keepdim=True).clamp_min(1.)


class Ridge:
    """One factorization for a fixed Z. All response arrays are matrices."""

    def __init__(self, Z):
        n, d = Z.shape
        if n < 2 or Z.dtype != torch.float64:
            raise ValueError("need at least two rows in FP64")
        self.n = n
        self.mean = Z.mean(0)
        self.U = U = Z - self.mean
        self.C = U.T @ U + .05 * n * torch.eye(d, dtype=Z.dtype, device=Z.device)
        self.factor = torch.linalg.cholesky(self.C)
        self.residual = 0.
        self.d = 1 / n + (U * self.solve(U.T).T).sum(1, keepdim=True)
        self.margin = float((1 - self.d.detach()).min())
        if not self.margin > 1e-10:
            raise ArithmeticError("unsafe leverage")

    def solve(self, rhs):
        x, err = checked_solve(self.C, self.factor, rhs)
        self.residual = max(self.residual, err)
        return x

    def coefficients(self, R):
        return self.solve(self.U.T @ R)

    def apply(self, R):
        avg = R.mean(0)
        F = avg + self.U @ self.coefficients(R)
        return (F - self.d * R) / (1 - self.d), (self.n * avg - R) / (self.n - 1)

    def predict(self, R, ab):
        P, J = self.apply(R)
        return ab[0] * J + ab[1] * (P - J)
