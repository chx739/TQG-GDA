"""FP64 probability heads, source-vocabulary WL counts and frozen PCA."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def metrics(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    if a.shape != p.shape or a.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("invalid auxiliary predictions")
    pos = int(a.sum())
    pairs = pos * (len(a) - pos)
    auc = float(100 * (rankdata(p) @ a - pos * (pos + 1) / 2) / pairs) if pairs else None
    acc = float(100 * np.mean((p >= 0.5) == a))
    e = a - p
    mse = float(np.mean(e**2))
    return dict(
        positive_rate=float(a.mean()),
        single_class=not pairs,
        acc_pct=acc,
        auc_pct=auc,
        mse=mse,
        ACC_pct=acc,
        AUC_pct=auc,
        raw_MSE=mse,
        residual_mean=float(e.mean()),
        residual_std=float(e.std()),
    )


def objective(theta, design, y):
    m = design @ theta
    if not np.isfinite(m).all():
        raise ArithmeticError("nonfinite source LR margin")
    w = theta.copy()
    w[-1] = 0
    value = np.logaddexp(0, (1 - 2 * y) * m).sum() + 0.5 * (w @ w)
    grad = design.T @ (expit(m) - y) + w
    if not (np.isfinite(value) and np.isfinite(grad).all()):
        raise ArithmeticError("nonfinite source LR")
    return value, grad


def logistic(x, y):
    if not x.shape[1] or y.min() == y.max():
        return dict(
            prior=float(y.mean()),
            diag=dict(reason="single_class" if y.min() == y.max() else "empty_features"),
        )
    ones = np.ones((len(y), 1))
    X = sparse.hstack((x, ones), format="csr") if sparse.issparse(x) else np.column_stack((x, ones))
    fit = minimize(
        objective,
        np.zeros(X.shape[1]),
        args=(X, y.astype(float)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1000, ftol=1e-12, gtol=1e-6),
    )
    if (
        not fit.success
        or fit.nit >= 1000
        or not np.isfinite(fit.x).all()
        or not np.isfinite(fit.fun)
        or not np.isfinite(fit.jac).all()
    ):
        raise ArithmeticError(f"source LR failed: {fit.message}")
    loss, grad = objective(fit.x, X, y)
    diag = dict(
        status=int(fit.status),
        message=str(fit.message),
        steps=int(fit.nit),
        objective=float(loss),
        grad_inf=float(abs(grad).max()),
    )
    return dict(theta=fit.x, diag=diag)


def probability(head, x):
    if "prior" in head:
        return np.full(x.shape[0], head["prior"])
    theta = head["theta"]
    margin = x @ theta[:-1] + theta[-1]
    if not np.isfinite(margin).all():
        raise ArithmeticError("nonfinite LR margin")
    return expit(margin)


def wl(graphs, tables=None):
    fit = tables is None
    if fit:
        tables = []
    colors = [g["x"][:, 0].tolist() for g in graphs]
    blocks = []
    for depth in range(4):
        if depth:
            for i, g in enumerate(graphs):
                around = [[] for _ in colors[i]]
                attr = g["edge_attr"]
                for j, (u, v) in enumerate(g["edge_index"].T.tolist()):
                    c = colors[i][u]
                    around[v].append(c if attr is None else (c, int(attr[j, 0])))
                colors[i] = [(c, tuple(sorted(a))) for c, a in zip(colors[i], around)]
        if fit:
            keys = sorted({key for row in colors for key in row})
            tables.append({key: j for j, key in enumerate(keys)})
        table = tables[depth]
        rows, cols = [], []
        for i, row in enumerate(colors):
            colors[i] = [table.get(key, -1) for key in row]
            for c in colors[i]:
                if c != -1:
                    rows.append(i)
                    cols.append(c)
        blocks.append(
            sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(graphs), len(table)))
        )
    counts = sparse.hstack(blocks, format="csr")
    lengths = np.sqrt(counts.multiply(counts).sum(axis=1).A1)
    return sparse.diags(1 / np.maximum(1.0, lengths)) @ counts, tables


def fit_pca(x):
    center = x.mean(axis=0)
    z = x - center
    vals, vecs = np.linalg.eigh(z.T @ z / len(x))
    vals, vecs = vals[::-1], vecs[:, ::-1]
    tol = 1e-12 * max(1.0, vals.max(initial=0.0))
    axes = np.zeros((x.shape[1], 7))
    j = k = 0
    while j < len(vals) and vals[j] > tol and k < 7:
        end = j + 1
        while end < len(vals) and vals[end] > tol and vals[j] - vals[end] <= tol:
            end += 1
        block = vecs[:, j:end]
        planes = block if end == j + 1 else block @ block.T
        start = k
        for col in planes.T:
            v = col.copy()
            for _ in range(2):
                basis = axes[:, start:k]
                v -= basis @ (basis.T @ v)
            norm = np.linalg.norm(v)
            if norm <= 1e-12:
                continue
            axes[:, k] = (v if v[abs(v).argmax()] > 0 else -v) / norm
            k += 1
            if k == 7 or k - start == end - j:
                break
        if k - start != min(7 - start, end - j):
            raise ArithmeticError("incomplete PCA basis")
        j = end
    return dict(center=center, axes=axes)


def pca(state, features):
    if state["single_class"]:
        return np.zeros((len(features), 7))
    params = state["pca"]
    return (features - params["center"]) @ params["axes"]
