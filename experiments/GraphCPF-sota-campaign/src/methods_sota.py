"""FP64 readouts. Row order throughout a fit is training, held-out, destination."""

from functools import lru_cache

import networkx as nx
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit

BASE, V15, ONE, TWO, THREE, STACK = (
    "base_e4_lr",
    "v15_sota",
    "top1_answer",
    "top2_bbse",
    "top3_operator",
    "stacked_sota",
)
GRID = (
    (0.01, 0.75, 0.1, 0.75, 0.55),
    (0.03, 0.5, 0.3, 0.5, 0.35),
    (0.003, 1, 0.1, 0.75, 0.55),
    (0.01, 0.75, 0.03, 1, 0.55),
    (0.01, 0.75, 0.1, 0.75, 0.85),
    (0.003, 0.75, 0.03, 0.75, 0.85),
)
TRACK1 = (
    (0.5, 0.4, 0.55),
    (0.25, 0.25, 0.35),
    (0.75, 0.4, 0.55),
    (0.5, 0.65, 0.55),
    (0.5, 0.4, 0.85),
    (0.75, 0.55, 0.85),
)
ROWS = {BASE: [0], V15: list(range(6)), STACK: list(range(6))}
for name, cols in ((ONE, slice(2)), (TWO, slice(4, None)), (THREE, slice(2, 4))):
    ROWS[name] = [i for i, row in enumerate(GRID) if row[cols] not in [r[cols] for r in GRID[:i]]]


def summary(graph):
    types = graph.get("x")
    n = len(types) if types is not None else graph["n"]
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from((int(i), int(j)) for i, j in zip(*graph["edges"]) if i != j)
    core, triangles = nx.core_number(g), nx.triangles(g)
    cut = set(nx.articulation_points(g))
    bridges = np.zeros(n)
    for i, j in nx.bridges(g):
        bridges[i] += 1
        bridges[j] += 1
    d = dict(g.degree())
    h = [
        sum(types[i] == types[j] for j in g[i]) / max(1, d[i]) if types is not None else 0
        for i in g
    ]
    rows = []
    for i in g:
        a = set(g[i])
        b = set().union(*(g[j] for j in a)) - a - {i}
        c = set().union(*(g[j] for j in b)) - a - b - {i}
        k = d[i]
        rows.append(
            (
                k,
                sum(d[j] for j in a) / max(1, k),
                len(b),
                len(c),
                triangles[i],
                triangles[i] / max(1, k * (k - 1) // 2),
                core[i],
                k > bridges[i],
                i in cut,
                bridges[i],
                h[i],
                sum(h[j] for j in a) / max(1, k),
            )
        )
    x = np.asarray(rows, float)
    return [nx.density(g), *np.stack((x.mean(0), x.std(0), x.max(0), (x != 0).mean(0)), 1).ravel()]


def dictionary(x, n):
    cuts = np.quantile(x[:n], np.arange(1, 10) / 10, axis=0).T
    bits = (x[:, :, None] > cuts).reshape(len(x), -1)
    bits = bits[:, bits[:n].any(0) & ~bits[:n].all(0)]
    if not bits.shape[1]:
        return bits.astype(float)
    _, idx = np.unique(np.packbits(bits[:n], axis=0), axis=1, return_index=True)
    bits = bits[:, np.sort(idx)]
    p = bits[:n].mean(0)
    return (bits - p) / (np.maximum(0.15, np.sqrt(p * (1 - p))) * np.sqrt(len(p)))


def solve(a, b):
    return cho_solve(cho_factor(a), b)


def optimum(fn, x, bounds=None):
    result = minimize(
        fn,
        x,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(gtol=1e-6, ftol=0.0, maxiter=500, maxls=50),
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ArithmeticError(result.message)
    return result.x


def lr(x, y, offset=None):
    d = x.shape[1]

    def objective(w):
        z = x @ w[:d] + (w[d] if offset is None else offset)
        r = expit(z) - y
        grad = x.T @ r + w[:d]
        if offset is None:
            grad = np.r_[grad, r.sum()]
        return np.logaddexp(0, (1 - 2 * y) * z).sum() + 0.5 * (w[:d] @ w[:d]), grad

    return optimum(objective, np.zeros(d + int(offset is None)))


def odds(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def e4(l):
    return odds(expit(l).mean(0))


def platt(z, y):
    if np.unique(y).size < 2:
        return 1.0, 0.0

    def objective(ab):
        a, b = ab
        l = a * z + b
        r = expit(l) - y
        return (
            np.logaddexp(0, (1 - 2 * y) * l).mean() + 0.005 * (a - 1) ** 2,
            np.array([(r * z).mean() + 0.01 * (a - 1), r.mean()]),
        )

    return optimum(objective, [1.0, 0.0], [(0.1, 3), (None, None)])


def shift(p, y, target, alpha):
    groups = [p[y == i] for i in (0, 1)]
    if not alpha or min(map(len, [target, *groups])) < 2:
        return 0.0
    c0, c1 = (g.mean() for g in groups)
    d = c1 - c0
    if d <= 0:
        return 0.0
    t, pi = target.mean(), y.mean()
    v = target.var(ddof=1) / len(target) + sum(
        (len(g) / len(p)) ** 2 * g.var(ddof=1) / len(g) for g in groups
    )
    L = d * d + v / 0.2**2 + 0.02**2
    prior = np.clip(pi + d * (t - p.mean()) / L, 0.02, 0.98)
    width = 0.03 + 2 * np.sqrt(v)
    return (
        alpha
        * d
        / np.sqrt(L)
        * width
        / (width + max(0, c0 - t, t - c1))
        * np.clip(odds(prior) - odds(pi), -np.log(5), np.log(5))
    )


def calibration(key, z, y):
    method, row = key
    if method == BASE:
        return lambda x: x
    alpha = TRACK1[row][-1] if method == V15 else GRID[row][-1] if method in (TWO, STACK) else 0
    a, b = platt(z, y)
    p = expit(a * z + b)

    def predict(x):
        l = a * x + b
        return expit(l + shift(p, y, expit(l), alpha))

    return predict


def orthogonal(A, B, H, n):
    root = np.sqrt(H)[:, None]
    return A - B @ (np.linalg.pinv(root * B[:n], rcond=1e-6) @ (root * A[:n]))


def answer(A, z, y, lam, beta, base=None):
    if not A.shape[1]:
        return z
    n = len(y)
    p = expit(z[:n])
    H = p * (1 - p)
    if base is not None:
        A = orthogonal(A, np.column_stack((np.ones(len(z)), base, z - base)), H, n)
    R = A[:n]
    theta = solve(R.T @ (H[:, None] * R) + n * lam * np.eye(R.shape[1]), R.T @ (y - p))
    return z + beta * np.clip(A @ theta, -1, 1)


def operators(W, C, n, t, eta):
    R = W[:n].mean(0)
    M = (R + W[-t:].mean(0)) / 2
    CR = C[:n].mean(0)
    CM = (CR + C[-t:].mean(0)) / 2
    tau = max(1e-5, eta * np.trace(R) / len(R), max(np.linalg.eigvalsh(x)[-1] for x in (R, M)) / 99)
    r, m = (x + tau * np.eye(len(R)) for x in (R, M))
    return solve(m, CM) - solve(r, CR), r, m


def operator(W, C, l, y, t, eta):
    n, r = len(y), W.shape[1]
    if r < 2:
        return np.zeros(len(l))
    delta, _, _ = operators(W, C, n, t, eta)
    f, b = (np.diagonal(x, axis1=1, axis2=2) for x in (C, W @ delta))
    s = np.maximum(0.05, f[:n].std(0))
    d = np.column_stack(
        ((f - f[:n].mean(0)) / s, (b - b[:n].mean(0)) / np.maximum(s, b[:n].std(0)))
    ) / np.sqrt(2 * r)
    return np.clip(d @ lr(d[:n], y, l[:n]), -1, 1)


def ridge(x, w, D, omega, size, n, a, gamma):
    lo, hi = np.quantile(size[:n], [0.1, 0.9])
    g = np.exp(-a * np.clip(size - size.clip(lo, hi), -np.log(2), np.log(2)))
    linear = x @ w[:-1]
    c, psi = (g - 1) * linear, g[:, None] * x[:, -128:]
    R = psi[:n]
    lhs = R.T @ R / n + 0.05 * np.eye(128)
    rhs = R.T @ c[:n] / n
    if omega:
        F = g[-len(D) :, None] * D
        I = F @ w[-129:-1]
        k = omega / (0.01 + np.mean(I**2))
        lhs += k * (F.T @ F) / len(F)
        rhs += k * gamma * (F.T @ I) / len(F)
    return linear + w[-1] + np.clip(c - psi @ solve(lhs, rhs), -1.25, 1.25)


def branches(members, graphs, y, t, rows):
    n = len(y)
    A = dictionary(np.array([g["summary"][1:] for g in graphs]), n)
    size = 0.5 * np.log([len(g["x"]) for g in graphs])
    l = np.stack([np.r_[m["offset"], m["x"][n:] @ m["w"][:-1] + m["w"][-1]] for m in members])
    base = e4(l)

    @lru_cache(None)
    def residual(eta):
        return np.stack([operator(m["W"], m["C"], z, y, t, eta) for m, z in zip(members, l)])

    @lru_cache(None)
    def track1(a, gamma):
        return e4([ridge(m["x"], m["w"], m["D"], m["omega"], size, n, a, gamma) for m in members])

    out = {}
    for name, indices in rows.items():
        for i in indices:
            lam, beta, eta, xi, _ = GRID[i]
            z = expit(l).mean(0) if name == BASE else base
            if name == V15:
                z = track1(*TRACK1[i][:2])
            if name in (THREE, STACK):
                z = e4(l + xi * residual(eta))
            if name in (ONE, STACK):
                z = answer(A, z, y, lam, beta, base if name == STACK else None)
            out[name, i] = z[n:]
    return out


def metrics(y, p):
    p = np.asarray(p)
    neg, pos = np.sort(p[y == 0]), p[y == 1]
    if not len(neg) or not len(pos):
        raise ValueError("undefined AUC")
    auc = (neg.searchsorted(pos, "left") + neg.searchsorted(pos, "right")).mean() / (2 * len(neg))
    return np.array(
        [
            ((p >= 0.5) == y).mean(),
            -np.log(np.where(y, p, 1 - p).clip(np.finfo(float).tiny, 1)).mean(),
            auc,
        ]
    )


def choose(scores):
    acc, nll, auc = scores[0]
    valid = [i for i, (_, l, u) in scores.items() if l <= nll + 0.01 and u >= auc - 0.005]
    best = min(valid, key=lambda i: (-scores[i][0], scores[i][1], i))
    return best if scores[best][0] >= acc + 0.002 else 0
