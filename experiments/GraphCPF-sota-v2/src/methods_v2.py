"""FP64 readouts. Row order throughout a fit is training, held-out, destination."""

from collections import Counter

import networkx as nx
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit

BASE, V15, ONE, TWO, THREE, STACK = (
    "base_e4_lr",
    "v15_sota_v2",
    "top1_answer_v2",
    "top2_bbse_v2",
    "top3_operator_v2",
    "stacked_sota_v2",
)
ACTIVE = {V15: [0, 1], ONE: [0, 2], TWO: [], THREE: [0, 3], STACK: [0, 2, 3]}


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
        sum(types[i] == types[j] for j in g[i]) / max(1, d[i])
        if types is not None
        else 0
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
    return [
        nx.density(g),
        *np.stack((x.mean(0), x.std(0), x.max(0), (x != 0).mean(0)), 1).ravel(),
    ]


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


def lr(x, y, offset=None, statuses=None):
    d = x.shape[1]

    def objective(w):
        z = x @ w[:d] + (w[d] if offset is None else offset)
        r = expit(z) - y
        grad = x.T @ r + w[:d]
        if offset is None:
            grad = np.r_[grad, r.sum()]
        return np.logaddexp(0, (1 - 2 * y) * z).sum() + 0.5 * (w[:d] @ w[:d]), grad

    if statuses is not None:
        return optimize(objective, np.zeros(d + int(offset is None)), statuses)
    return optimum(objective, np.zeros(d + int(offset is None)))


def odds(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def e4(l):
    return odds(expit(l).mean(0))


def operators(W, C, n, t, eta):
    R = W[:n].mean(0)
    M = (R + W[-t:].mean(0)) / 2
    CR = C[:n].mean(0)
    CM = (CR + C[-t:].mean(0)) / 2
    tau = max(
        1e-5,
        eta * np.trace(R) / len(R),
        max(np.linalg.eigvalsh(x)[-1] for x in (R, M)) / 99,
    )
    r, m = (x + tau * np.eye(len(R)) for x in (R, M))
    return solve(m, CM) - solve(r, CR), r, m


def metrics(y, p):
    p = np.asarray(p)
    neg, pos = np.sort(p[y == 0]), p[y == 1]
    if not len(neg) or not len(pos):
        raise ValueError("undefined AUC")
    auc = (neg.searchsorted(pos, "left") + neg.searchsorted(pos, "right")).mean() / (
        2 * len(neg)
    )
    return np.array(
        [
            ((p >= 0.5) == y).mean(),
            -np.log(np.where(y, p, 1 - p).clip(np.finfo(float).tiny, 1)).mean(),
            auc,
        ]
    )


def optimize(fn, x, statuses, bounds=None):
    res = minimize(
        fn,
        x,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(gtol=1e-6, ftol=1e-12, maxiter=1000, maxls=50),
    )
    statuses.append(
        dict(status=int(res.status), iterations=int(res.nit), message=str(res.message))
    )
    if not res.success or not np.isfinite(np.r_[res.fun, res.x, res.jac]).all():
        raise ArithmeticError(statuses[-1])
    return res.x


def motifs(g):
    keys = list(map(int, g["x"]))
    adj = [[] for _ in keys]
    u, v = g["edges"]
    for i, j, e in zip(u, v, g.get("edge_type", [-1] * len(u))):
        if i != j:
            adj[j].append((int(e), i))
    out = [Counter(keys)]
    for _ in range(2):
        keys = [
            (root, tuple(sorted((e, keys[i]) for e, i in incoming)))
            for root, incoming in zip(keys, adj)
        ]
        out.append(Counter(keys))
    return out


def motif_matrix(graphs, n):
    blocks = []
    sizes = np.array([len(g["x"]) for g in graphs])
    for radius in range(3):
        counts = [g["motifs"][radius] for g in graphs]
        df = Counter(k for c in counts[:n] for k in c)
        keys = sorted(
            (k for k, f in df.items() if max(5, np.ceil(0.01 * n)) <= f <= 0.95 * n),
            key=lambda k: (-df[k], k),
        )[:128]
        if keys:
            index = {k: i for i, k in enumerate(keys)}
            x = np.zeros((len(graphs), len(keys)))
            for i, c in enumerate(counts):
                for k, v in c.items():
                    if k in index:
                        x[i, index[k]] = v
            blocks.append(
                np.stack((x > 0, np.sqrt(x / sizes[:, None])), 2).reshape(len(x), -1)
            )
    if not blocks:
        return np.empty((len(graphs), 0))
    x = np.column_stack(blocks)
    x = x[:, np.ptp(x[:n], axis=0) > 0]
    if not x.shape[1]:
        return x
    # Counts are nonnegative and finite. Byte equality avoids sorting wide float records.
    columns = np.ascontiguousarray(x[:n].T)
    _, idx = np.unique(
        columns.view(np.dtype((np.void, columns.itemsize * n))), return_index=True
    )
    x = x[:, np.sort(idx)]
    return np.clip(
        (x - x[:n].mean(0)) / np.maximum(0.1, x[:n].std(0)), -4, 4
    ) / np.sqrt(len(idx))


def answer(x, p, y):
    if not x.shape[1]:
        return np.zeros(len(x))
    R = x[: len(y)]
    return x @ solve(
        R.T @ ((p * (1 - p))[:, None] * R) + 0.004 * len(y) * np.eye(x.shape[1]),
        R.T @ (y - p),
    )


def ridge(x, w, F, omega, offset, y):
    n = len(y)
    psi = x[:, -128:] - x[:n, -128:].mean(0)
    R = psi[:n]
    lhs = R.T @ R / n + 0.1 * np.eye(128)
    rhs = R.T @ (y - expit(offset)) / n
    if F is not None:
        I = F @ w[-129:-1]
        k = omega / (0.01 + np.mean(I**2))
        lhs += k * (F.T @ F) / len(F)
        rhs -= 0.15 * k * (F.T @ I) / len(F)
    return np.clip(psi @ solve(lhs, rhs), -0.6, 0.6)


def operator_features(W, C, n, t):
    r = W.shape[1]
    if r < 2:
        return np.empty((len(W), 0))
    delta, _, _ = operators(W, C, n, t, 0.1)
    B = W @ delta

    def features(i, j):
        f, b = C[:, i, j], B[:, i, j]
        s = np.maximum(0.05, f[:n].std(0))
        return np.column_stack(
            ((f - f[:n].mean(0)) / s, (b - b[:n].mean(0)) / np.maximum(s, b[:n].std(0)))
        ) / np.sqrt(2 * len(i))

    idx = np.arange(r)
    return np.column_stack(
        (features(idx, idx), 0.5 * features(*np.where(~np.eye(min(r, 8), dtype=bool))))
    )


def primitive(members, n):
    def logits(a, x, w):
        return a[x][n:] @ a[w][:-1] + a[w][-1]

    l = np.stack([logits(a, "x", "w") for a in members])
    u = np.stack([logits(a, "u", "wu") for a in members])
    return l, np.column_stack((e4(l), e4(u)))


def branches(members, graphs, y, t, statuses):
    n = len(y)
    l, views = primitive(members, n)
    offsets = np.stack([a["offset"] for a in members])
    X = np.column_stack(
        (
            dictionary(np.array([g["summary"][1:] for g in graphs]), n),
            motif_matrix(graphs, n),
        )
    )
    one = answer(X, expit(e4(offsets)), y)[n:]
    signed, op = [], []
    for a in members:
        signed.append(ridge(a["x"], a["w"], a["D"], a["omega"], a["offset"], y)[n:])
        d = operator_features(a["W"], a["C"], n, t)
        v = d @ lr(d[:n], y, a["offset"], statuses) if d.shape[1] else np.zeros(len(d))
        op.append(np.clip(v[n:], -1, 1))
    return np.column_stack(
        (
            views,
            e4(l + signed) - views[:, 0],
            one,
            e4(l + op) - views[:, 0],
            expit(l).mean(0),
        )
    )


def temperature(z, y):
    def derivative(a):
        return ((expit(a * z) - y) * z).mean() + 0.01 * (a - 1)

    lo, hi = 0.1, 3.0
    if derivative(lo) >= 0:
        return lo
    if derivative(hi) <= 0:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def design(raw, scales):
    a, u = scales
    z, h, v, one, three, _ = raw.T
    b = a * z
    M = np.clip(np.column_stack((u * h - b, a * v, one, a * three)), -1, 1)
    return b, M - M.mean(0)


def fusion(b, M, y, folds, cols, statuses):
    if not cols:
        return []
    x = M[:, cols]
    start = np.array([0.30, 0.50, 0.65, 0.65])[cols]
    groups = []
    for f in folds:
        pos, neg = f[y[f] == 1], f[y[f] == 0]
        if len(pos) and len(neg):
            groups.append((pos, neg))

    def objective(w):
        z = b + x @ w
        loss = np.logaddexp(0, (1 - 2 * y) * z).mean() + 0.01 * np.sum((w - start) ** 2)
        grad = (expit(z) - y) / len(y)
        for pos, neg in groups:
            diff = z[neg, None] - z[pos]
            loss += 0.25 * np.logaddexp(0, diff).mean() / len(groups)
            g = 0.25 * expit(diff) / (len(groups) * diff.size)
            grad[neg] += g.sum(1)
            grad[pos] -= g.sum(0)
        return loss, x.T @ grad + 0.02 * (w - start)

    return optimize(
        objective, start, statuses, [(0, 0.5 if i == 0 else 1) for i in cols]
    ).tolist()


def bbse(source, target, y, folds):
    """Probabilities in source order and (fold, target graph, view) order."""
    pi = y.mean()
    out = dict(pi=pi, q=None, alpha=0.0, views={}, reason=None)

    def stop(reason):
        out["reason"] = reason
        return out

    if target.shape[1] < 2 or any(
        np.bincount(y[f], minlength=2).min() < 2 for f in folds
    ):
        return stop("insufficient counts")
    w = np.array(list(map(len, folds))) / len(y)
    kept = []
    for h, name in enumerate(("A", "U")):
        p = target[:, :, h]
        t = w @ p
        groups = [[source[f[y[f] == c], h] for c in (0, 1)] for f in folds]
        cj = np.array([[g.mean() for g in row] for row in groups])
        c = w @ cj
        V = w**2 @ np.array([[g.var(ddof=1) / len(g) for g in row] for row in groups])
        d = c[1] - c[0]
        mj = p.mean(1) - cj @ np.array([1 - pi, pi])
        view = dict(
            c=c.tolist(),
            cj=cj.tolist(),
            V=V.tolist(),
            d=d,
            m=w @ mj,
            mj=mj.tolist(),
            target=t.mean(),
            variance=t.var(ddof=1) / len(t),
            v=None,
            reason=None,
        )
        out["views"][name] = view
        if d > 1.5 * np.sqrt(V.sum()):
            kept.append(view)
        else:
            view["reason"] = "weak separation"
    if not kept:
        return stop("no reliable view")
    q = pi
    for _ in range(2):
        for h in kept:
            h["v"] = (
                h["variance"] + (1 - q) ** 2 * h["V"][0] + q * q * h["V"][1] + 0.003**2
            )
        J = np.mean([h["d"] ** 2 / h["v"] for h in kept])
        q = np.clip(
            pi + np.mean([h["d"] * h["m"] / h["v"] for h in kept]) / (J + 1 / 0.4**2),
            0.02,
            0.98,
        )
    D = q - pi
    s = np.sign(D)
    eps = max(0.05, 1.5 / np.sqrt(J))
    votes = np.mean([h["d"] * np.array(h["mj"]) / h["v"] for h in kept], axis=0)
    agree = int((np.sign(votes) == s).sum())
    out.update(q=q, J=J, epsilon=eps, agree=agree)
    if abs(D) <= eps:
        return stop("small shift")
    if 0.45 <= pi <= 0.55 or 0.45 <= q <= 0.55:
        return stop("balanced")
    if any(s * h["m"] < -np.sqrt(h["v"]) for h in kept):
        return stop("contradictory views")
    if agree < 4:
        return stop("fold disagreement")
    discount = len(kept) == 1 or any(
        not h["c"][0] - 2 * np.sqrt(h["v"])
        <= h["target"]
        <= h["c"][1] + 2 * np.sqrt(h["v"])
        for h in kept
    )
    out["alpha"] = np.clip((abs(D) - eps) / 0.15, 0, 1) * (0.65 if discount else 1)
    return out


def feasible(hi, ok):
    if ok(hi):
        return hi
    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def shift(z, prior):
    q, pi, alpha = prior["q"], prior["pi"], prior["alpha"]
    if not alpha:
        return 0.0
    s = np.sign(q - pi)
    if s * (q - expit(z).mean()) <= 0:
        return 0.0
    L = min(np.log(5), abs(logit(q) - logit(pi)))
    x = alpha * feasible(L, lambda a: s * (expit(z + s * a).mean() - q) <= 0)
    cap = min(0.40, alpha * abs(q - pi))
    return s * feasible(x, lambda a: np.mean((z + s * a >= 0) != (z >= 0)) <= cap)


def probability(z):
    p = expit(z)
    return np.where((z < 0) & (p == 0.5), np.nextafter(0.5, 0.0), p)


def predict(raw, scales, weights, prior):
    b, M = design(raw, scales)
    predictions, diagnostics = {}, {}
    for name in (BASE, *ACTIVE):
        z = b if name == BASE else b + M[:, ACTIVE[name]] @ weights[name]
        delta = shift(z, prior) if name in (V15, TWO, STACK) else 0.0
        p = raw[:, -1] if name == BASE else probability(z + delta)
        if not np.isfinite(z).all() or not np.isfinite(p).all():
            raise ArithmeticError("nonfinite prediction")
        predictions[name + "/fixed"] = p.tolist()
        diagnostics[name] = dict(
            delta=delta,
            pre=(z >= 0).mean(),
            post=(p >= 0.5).mean(),
            flips=int(((z >= 0) != (p >= 0.5)).sum()),
        )
    return predictions, diagnostics
