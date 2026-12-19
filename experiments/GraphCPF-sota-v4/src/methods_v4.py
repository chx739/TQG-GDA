"""FP64 readouts. Row order throughout a fit is training, held-out, destination."""

from collections import Counter

import networkx as nx
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit

from scipy.special import gammaln
from scipy.stats import rankdata

V15, STACK = "v15_sota_v4", "stacked_sota_v4"
ACTIVE = {V15: [0, 1, 2], STACK: [0, 1, 3, 4]}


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
    return optimize(fn, np.zeros_like(x, dtype=float), [], bounds)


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


def e6(l):
    if len(l) != 6:
        raise ValueError("six members required")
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
        options=dict(gtol=1e-6, ftol=1e-12, maxiter=5000, maxfun=50000, maxls=50),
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


def local_counts(g):
    types = list(map(int, g["x"]))
    simple = [set() for _ in types]
    arcs = [[] for _ in types]
    u, v = g["edges"]
    for i, j, e in zip(u, v, g.get("edge_type", [-1] * len(u))):
        if i != j:
            simple[i].add(j)
            simple[j].add(i)
            arcs[i].append((int(e), j))
    nodes, one, two = Counter(), Counter(), Counter()
    for i, neighbors in enumerate(simple):
        second = set().union(*(simple[j] for j in neighbors)) - neighbors - {i}
        nodes[types[i], min(8, len(neighbors)), min(8, len(second))] += 1
        for e, j in arcs[i]:
            key = (types[i], e, types[j])
            one[key] += 1
            for f, k in arcs[j]:
                if k != i:
                    two[key + (f, types[k])] += 1
    return nodes, one, two


def support(graphs, field, families):
    n = len(graphs)
    local = field == "local"
    blocks = []
    for j in range(families):
        df = Counter(k for g in graphs for k in g[field][j])
        keys = sorted(
            (
                k
                for k, f in df.items()
                if f >= max(5, np.ceil(0.01 * n)) and (local or f <= 0.95 * n)
            ),
            key=lambda k: (-df[k], k),
        )[: 256 if local or j == 2 else 128]
        blocks.append([(k, df[k]) for k in keys])
    return blocks


def nested(key):
    return tuple(map(nested, key)) if isinstance(key, list) else key


def counts(graphs, field, j, block):
    index = {nested(k): i for i, (k, _) in enumerate(block)}
    x = np.zeros((len(graphs), len(index)))
    for row, g in zip(x, graphs):
        for k, value in g[field][j].items():
            if k in index:
                row[index[k]] = value
    return x


def local_matrix(graphs, blocks):
    parts = []
    for j, block in enumerate(blocks):
        total = np.array([max(1, sum(g["local"][j].values())) for g in graphs])
        parts.append(np.sqrt(counts(graphs, "local", j, block) / total[:, None]))
    return parts


def fit_local(graphs, y, statuses):
    blocks = support(graphs, "local", 3)
    parts = local_matrix(graphs, blocks)
    means = [x.mean(0) for x in parts]
    scales = [
        max(0.1, np.sqrt(np.mean(np.sum((x - mu) ** 2, 1))))
        for x, mu in zip(parts, means)
    ]
    x = np.column_stack(
        [(a - mu) / s for a, mu, s in zip(parts, means, scales)]
    ) / np.sqrt(3)
    beta = lr(x, y, statuses=statuses).tolist() if np.ptp(x, axis=0).any() else None
    return dict(
        blocks=blocks, means=[u.tolist() for u in means], scales=scales, beta=beta
    )


def local_logits(graphs, model):
    if model["beta"] is None:
        return np.zeros(len(graphs))
    parts = local_matrix(graphs, model["blocks"])
    x = np.column_stack(
        [(a - mu) / s for a, mu, s in zip(parts, model["means"], model["scales"])]
    )
    return x / np.sqrt(3) @ model["beta"][:-1] + model["beta"][-1]


def presence(n, c, h):
    n, c, h = np.broadcast_arrays(n, c, np.minimum(n, h))
    out = np.zeros(n.shape)
    out[(c > 0) & (n - c < h)] = 1
    mask = (c > 0) & (n - c >= h) & (h > 0)
    a, b, k = n[mask], (n - c)[mask], h[mask]
    log_ratio = (gammaln(b + 1) - gammaln(b - k + 1)) - (
        gammaln(a + 1) - gammaln(a - k + 1)
    )
    out[mask] = -np.expm1(np.minimum(0, log_ratio))
    return out


def radii(source_size):
    return 3 if 4 * source_size // 5 >= 512 else 2


def motif_raw(graphs, blocks, cap):
    sizes = np.array([len(g["x"]) for g in graphs])[:, None]
    parts = []
    for j, block in enumerate(blocks):
        x = counts(graphs, "motifs", j, block)
        parts.append(
            np.stack((presence(sizes, x, cap), np.sqrt(x / sizes)), 2).reshape(
                len(x), -1
            )
        )
    return np.column_stack(parts)


def unique_columns(x):
    active = np.flatnonzero(x.max(0) != x.min(0))
    if not len(active):
        return active
    columns = np.ascontiguousarray(x[:, active].T)
    _, idx = np.unique(
        columns.view(np.dtype((np.void, columns.itemsize * len(x)))), return_index=True
    )
    return active[np.sort(idx)]


def fit_dictionary(graphs, source_size):
    blocks = support(graphs, "motifs", radii(source_size))
    cap = max(len(g["x"]) for g in graphs)
    raw = motif_raw(graphs, blocks, cap)
    idx = unique_columns(raw)
    x = raw[:, idx]
    boundary = 2 * sum(min(len(block), 128) for block in blocks)
    core = int(np.sum(idx < boundary))
    topo = np.array([g["summary"][1:] for g in graphs])
    cuts = np.quantile(topo, np.arange(1, 10) / 10, axis=0).T
    bits = (topo[:, :, None] > cuts).reshape(len(graphs), -1)
    keep = unique_columns(bits)
    return dict(
        blocks=blocks,
        cap=cap,
        core=core,
        extension=len(idx) - core,
        idx=idx.tolist(),
        mu=x.mean(0).tolist(),
        sd=np.maximum(0.1, x.std(0)).tolist(),
        cuts=cuts.tolist(),
        keep=keep.tolist(),
        freq=bits[:, keep].mean(0).tolist(),
    )


def transform(graphs, model):
    x = motif_raw(graphs, model["blocks"], model["cap"])[:, model["idx"]]
    motifs = np.clip((x - model["mu"]) / model["sd"], -4, 4)
    core, extension = model["core"], model["extension"]
    motifs[:, :core] /= np.sqrt(max(1, core))
    motifs[:, core:] /= 2 * np.sqrt(max(1, core, extension))
    topo = np.array([g["summary"][1:] for g in graphs])
    bits = (topo[:, :, None] > model["cuts"]).reshape(len(graphs), -1)[:, model["keep"]]
    p = np.array(model["freq"])
    topology = (bits - p) / (
        np.maximum(0.15, np.sqrt(p * (1 - p))) * np.sqrt(max(1, len(p)))
    )
    return np.column_stack((topology, motifs))


def answer_weights(x, p, y):
    if not x.shape[1]:
        return np.empty(0)
    R = x[: len(y)]
    return solve(
        R.T @ ((p * (1 - p))[:, None] * R)
        + 0.004 * max(512, len(y)) * np.eye(x.shape[1]),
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
    return l, np.column_stack((e6(l), e6(u)))


def branches(members, graphs, y, t, statuses, split, X):
    n = len(y)
    l, views = primitive(members, n)
    local = local_logits(graphs, split["local"])
    one = X @ split["theta"]
    signed, op = [], []
    for a in members:
        signed.append(ridge(a["x"], a["w"], a["D"], a["omega"], a["offset"], y)[n:])
        d = operator_features(a["W"], a["C"], n, t)
        v = d @ lr(d[:n], y, a["offset"], statuses) if d.shape[1] else np.zeros(len(d))
        op.append(np.clip(v[n:], -1, 1))
    return np.column_stack(
        (
            views,
            e6(l + signed) - views[:, 0],
            one,
            e6(l + op) - views[:, 0],
            local,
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


def design(raw, scales, omitted=False):
    a, u, local = scales
    z, h, v, w, o, l = raw.T
    b, bu = a * z, u * h
    residual = np.clip(np.column_stack((local * l - b, a * v, w, a * o)), -1, 1)
    if omitted:
        residual[:, 0] = 0
    return b, bu, np.column_stack((bu - b, residual - residual.mean(0)))


def validate_folds(folds, n):
    if (
        len(folds) != 5
        or any(np.ndim(f) != 1 or not len(f) or np.asarray(f).dtype.kind not in "iu" for f in folds)
        or not np.array_equal(np.sort(np.concatenate(folds)), np.arange(n))
    ):
        raise ValueError("invalid OOF coverage")


def size_weights(sizes, target, folds, y):
    validate_folds(folds, len(y))
    h = np.clip(np.log2(np.median(target) / np.median(sizes)), -1, 1)
    weights = np.ones(len(y))
    for f in folds:
        for c in (0, 1):
            ids = f[y[f] == c]
            if len(ids):
                ranks = rankdata(sizes[ids], method="average")
                weights[ids] += 0.75 * h * (2 * ranks - len(ids) - 1) / len(ids)
    return weights


def pool_logits(b, bu, x, lam):
    return (1 - lam[0]) * b + lam[0] * bu + x[:, 1:] @ lam[1:]


def fold_loss(lam, b, bu, x, y, weights):
    z = pool_logits(b, bu, x, lam)
    loss = np.mean(weights * np.logaddexp(0, (1 - 2 * y) * z))
    grad = weights * (expit(z) - y) / len(y)
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    if len(pos) and len(neg):
        diff = z[neg, None] - z[pos]
        pair = 0.25 * weights[neg, None] * weights[pos]
        loss += np.mean(pair * np.logaddexp(0, diff))
        g = pair * expit(diff) / diff.size
        grad[neg] += g.sum(1)
        grad[pos] -= g.sum(0)
    return loss, x.T @ grad


def fusion(b, bu, M, y, folds, cols, weights, statuses):
    validate_folds(folds, len(y))
    groups = [(b[f], bu[f], M[f][:, cols], y[f], weights[f]) for f in folds]
    start = np.zeros(len(cols))
    grads = np.stack([fold_loss(start, *group)[1] for group in groups])
    e = np.sqrt(np.sum((grads - grads.mean(0)) ** 2, axis=0) / 20)

    def objective(lam):
        losses, gradients = zip(*(fold_loss(lam, *group) for group in groups))
        return (
            np.mean(losses) + 0.5 * e @ lam + 0.0001 * (lam @ lam),
            np.mean(gradients, axis=0) + 0.5 * e + 0.0002 * lam,
        )

    lam = optimize(objective, start, statuses, [(0, 1)] * len(cols))
    return lam.tolist(), e.tolist()


def bbse(source, target, y, folds):
    """U probabilities only. Target row j is the replay of the fit holding out V_j."""
    validate_folds(folds, len(y))
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (
        y.ndim != 1 or not np.isin(y, [0, 1]).all()
        or source.shape != y.shape
        or target.ndim != 2
        or len(target) != 5
        or not all(np.all((p >= 0) & (p <= 1)) for p in (source, target))
    ):
        raise ValueError("unmatched U probabilities")
    pi = y.mean()
    w = np.array(list(map(len, folds))) / len(y)
    groups = [[source[f[y[f] == c]] for c in (0, 1)] for f in folds]
    counts = [[len(g) for g in row] for row in groups]
    out = dict(
        pi=pi,
        Q=None,
        q=None,
        reason=None,
        counts=counts,
        weights=w.tolist(),
        c=None,
        cj=None,
        V=None,
        d=None,
        m=None,
        mj=None,
        target=None,
        variance=None,
        v=None,
        d_eff=None,
        agree=None, unanimous_votes=None, s=None, balanced=None, endpoint=None,
        F=None, d_r=None, sample_variances=None, target_means=None,
        passes=[],
    )

    def stop(reason):
        out["reason"] = reason
        return out

    if target.shape[1] < 2 or np.min(counts) < 2:
        return stop("insufficient counts")
    if not 0.02 <= pi <= 0.98:
        return stop("extreme source prior")
    t = w @ target
    cj = np.array([[g.mean() for g in row] for row in groups])
    c = w @ cj
    variances = np.array([[g.var(ddof=1) for g in row] for row in groups])
    V = w**2 @ (variances / counts)
    d = c[1] - c[0]
    mj = target.mean(1) - cj @ np.array([1 - pi, pi])
    m = w @ mj
    vt = t.var(ddof=1) / len(t)
    out.update(
        c=c.tolist(),
        cj=cj.tolist(),
        V=V.tolist(),
        d=d,
        m=m,
        mj=mj.tolist(),
        target=t.mean(),
        variance=vt,
        sample_variances=variances.tolist(),
        target_means=target.mean(1).tolist(),
    )
    if d <= 1.5 * np.sqrt(V.sum()):
        return stop("weak separation")
    return policy(out)


def policy(out):
    pi, m, d, V, vt = (out[k] for k in ("pi", "m", "d", "V", "variance"))
    Q = pi
    for _ in range(2):
        v = vt + (1 - Q) ** 2 * V[0] + Q**2 * V[1] + 0.003**2
        d_r = d + v / (0.4**2 * d)
        d_eff = max(1 / 3, d_r)
        Q = np.clip(pi + m / d_eff, 0.02, 0.98)
        out["passes"].append(dict(Q=Q, v=v, d_eff=d_eff, d_r=d_r))
    D = Q - pi
    s = int(np.sign(m))
    sigma = np.sqrt(v)
    votes = s * np.asarray(out["mj"])
    u = int(np.sum(votes > 0))
    a = int(np.sum(votes > d_eff * abs(0.5 - pi)))
    balanced = bool(0.45 <= pi <= 0.55)
    endpoint = bool(not balanced and u == 5 and
                    s * (out["target"] - out["c"][int(s > 0)]) >= -sigma)
    out.update(Q=Q, v=v, d_eff=d_eff, d_r=d_r, agree=a, unanimous_votes=u,
               s=s, balanced=balanced, endpoint=endpoint)
    for veto, reason in (
        (abs(m) < 3 * sigma, "weak moment"),
        (abs(D) <= 0.05, "small shift"),
        (u < 4, "fold disagreement"),
        (s * (Q - 0.5) <= 0, "no pooled reversal"),
        (not balanced and s * (0.5 - pi) <= 0, "reinforces majority"),
        (a < 4 and not endpoint, "insufficient reversals"),
        (balanced and u < 5, "balanced disagreement"),
    ):
        if veto:
            out["reason"] = reason
            return out
    if balanced:
        q, F = Q, 0.10
    elif endpoint:
        step = max(abs(D), (abs(m) - sigma) / max(1/6, d_r))
        q, F = np.clip(pi + s * step, 0.02, 0.98), 0.50
    else:
        q, F = pi + D * min(1, (abs(D) / 0.40)**2), 0.40
    out.update(q=q, F=F)
    return out


def action(z, prior):
    if not len(z) or not np.isfinite(z).all():
        raise ValueError("invalid logits")
    mu = expit(z).mean()
    s = prior.get("s")
    crossed = None if s is None else bool(s * (mu - 0.5) > 0)
    info = dict(delta=0., crossed=crossed, pre_mean=mu, reason=prior["reason"],
                epsilon=None, q_stop=None, L=None, f=None)
    if prior["reason"] is not None:
        return info
    pi, q = prior["pi"], prior["q"]
    if (prior["balanced"] or prior["agree"] < 4) and not crossed:
        info["reason"] = "uncorroborated"
        return info
    if s * (q - mu) <= 0:
        info["reason"] = "already reached"
        return info
    sigma = np.sqrt(prior["v"])
    ordinary = not prior["balanced"] and not prior["endpoint"]
    eps = 0.
    if ordinary and abs(prior["Q"] - pi) >= .40 and prior["d_r"] > 1/3 and crossed:
        eps = 1.5 * sigma / prior["d_eff"]
    stop = np.clip(q + s * eps, .02, .98)
    L = min(np.log(5), abs(logit(q) - logit(pi)))
    if not prior["c"][0] - 2*sigma <= prior["target"] <= prior["c"][1] + 2*sigma:
        L = min(L, np.log(3))
    cap = min(prior["F"], abs(q - pi), 2 * s * (stop - mu))
    info.update(epsilon=eps, q_stop=stop, L=L, f=cap)

    def feasible(x):
        return (
            s * (expit(z + s * x).mean() - stop) <= 0
            and np.mean((z + s * x >= 0) != (z >= 0)) <= cap
        )

    lo, hi = 0., L
    if feasible(L):
        lo = L
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            if feasible(mid):
                lo = mid
            else:
                hi = mid
    info["delta"] = s * lo
    return info


def shift(z, prior):
    return action(z, prior)["delta"]


def probability(z):
    p = expit(z)
    return np.where((z < 0) & (p == 0.5), np.nextafter(0.5, 0.0), p)


def predict(raw, scales, weights, prior, omitted=False):
    b, bu, M = design(raw, scales, omitted)
    predictions, diagnostics = {}, {}
    for name, cols in ACTIVE.items():
        z = pool_logits(b, bu, M[:, cols], weights[name])
        details = action(z, prior)
        delta = details["delta"]
        p = probability(z + delta)
        if not np.isfinite(z).all() or not np.isfinite(p).all():
            raise ArithmeticError("nonfinite prediction")
        predictions[name + "/fixed"] = p.tolist()
        diagnostics[name] = dict(
            **details,
            logits=z.tolist(),
            post_mean=p.mean(),
            pre=(z >= 0).mean(),
            post=(p >= 0.5).mean(),
            flips=int(((z >= 0) != (p >= 0.5)).sum()),
        )
    return predictions, diagnostics
