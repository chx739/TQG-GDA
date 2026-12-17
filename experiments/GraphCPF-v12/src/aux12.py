"""Source-only rule calibration, task ridge and conditional permutation reference."""

from collections import Counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

EPS = 1e-8


def binary(y, n):
    y = np.asarray(y)
    if not n or y.shape != (n,) or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid binary answers")
    return y.astype(np.int64)


def distances(n, edges):
    # Bitsets ignore parallel edges and keep disconnected pairs in the last bin.
    if n < 2:
        return np.zeros(4)
    adj = [0] * n
    for i, j in edges.T.tolist():
        adj[i] |= 1 << j
        adj[j] |= 1 << i
    counts = np.zeros(4)
    for i in range(n):
        seen = frontier = 1 << i
        for depth in range(3):
            near = 0
            while frontier:
                bit = frontier & -frontier
                near |= adj[bit.bit_length() - 1]
                frontier ^= bit
            frontier = near & ~seen
            seen |= frontier
            counts[depth] += frontier.bit_count()
        counts[3] += n - seen.bit_count()
    return counts / (n * (n - 1))


def vocab(cfg, graphs):
    result = {}
    for key, width in [
        ("x", len(cfg["node_categories"])),
        ("edge_attr", 3 if cfg["edge_categories"] else 0),
    ]:
        if width:
            raw = np.concatenate([g[key][:, 0] for g in graphs])
            result[key] = np.bincount(raw, minlength=width) > 0
    return result


def descriptor(g, seen):
    def freq(key, length):
        known = seen[key]
        raw = g[key][:length, 0]
        values = np.where(known[raw], raw, len(known))
        return np.bincount(values, minlength=len(known) + 1) / max(1, length)

    x = g["x"][:, 0]
    n = len(x)
    m = g["edge_index"].shape[1] // 2
    a, b = edges = g["edge_index"][:, :m]
    composition = [freq("x", n)]
    local = [np.mean(x[a] == x[b]) if m else 0.0]
    if g["continuous"] is not None:
        z = g["continuous"][:, 0]
        composition.append([z.mean(), z.std()])
        local.append(np.mean(np.abs(z[a] - z[b])) if m else 0.0)
    if "edge_attr" in seen:
        composition.append(freq("edge_attr", m))
    degree = np.bincount(edges.ravel(), minlength=n)
    degrees = np.bincount(degree.clip(max=5), minlength=6) / n
    return np.concatenate(composition), degrees, np.array(local), distances(n, edges)


def moments(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite source feature")
    mean, sd = x.mean(0), x.std(0)
    return dict(mean=mean, sd=sd, keep=sd > EPS, width=x.shape[1])


def standardize(x, stats):
    mask = stats["keep"]
    return (x[:, mask] - stats["mean"][mask]) / stats["sd"][mask]


def descriptors(bank, graphs, fit=False):
    raw = [np.stack(block) for block in zip(*(descriptor(g, bank["seen"]) for g in graphs))]
    if fit:
        bank["blocks"] = [moments(block) for block in raw]
    return np.column_stack(
        [
            np.tanh(standardize(block, stat)) / np.sqrt(max(1, stat["keep"].sum()))
            for block, stat in zip(raw, bank["blocks"], strict=True)
        ]
    )


def log_edges(graphs):
    return np.log1p([g["edge_index"].shape[1] // 2 for g in graphs])


def vS(bank, graphs):
    mu, sd = bank["size"]
    return np.tanh((log_edges(graphs) - mu) / sd) if sd > EPS else np.zeros(len(graphs))


def threshold(q, positives):
    values, counts = np.unique(q, return_counts=True)
    if len(values) < 2:
        return None
    j = np.argmin(abs(len(q) - counts.cumsum()[:-1] - positives))
    lower, upper = values[j], values[j + 1]
    midpoint = (lower + upper) / 2
    # A strict comparison must still include the upper group when rounding lands on it.
    if midpoint == upper:
        midpoint = np.nextafter(upper, lower)
    return float(midpoint)


def content(x, r, t):
    # Row-local reduction keeps ties independent of the other graphs in a batch.
    return (x * r).sum(1) + 0.5 * np.tanh((x * t).sum(1))


def answers(bank, x, v):
    out = np.empty((len(x), len(bank["rules"])))
    for j, rule in enumerate(bank["rules"]):
        r, t, mean, sd, b, cutoff = rule
        q = np.tanh((content(x, r, t) - mean) / sd) + b * v
        out[:, j] = q > cutoff
    return out


def labels(bank, graphs):
    return answers(bank, descriptors(bank, graphs), vS(bank, graphs))


def canonical(a):
    return (a != a[0]).tobytes()


def unique_mask(A):
    keys = [canonical(a) for a in A.T]
    counts = Counter(keys)
    return np.array([counts[k] == 1 for k in keys], bool)


def candidates(x, v, y):
    rng = np.random.Generator(np.random.PCG64(12026))
    rows, rules, cols, indices = [], [], [], []
    for family in range(1, 13):
        r = rng.choice([-1, 1], size=x.shape[1])
        t = rng.choice([-1, 1], size=x.shape[1])
        c = content(x, r, t)
        mean, sd = c.mean(), c.std()
        for b in (-0.5, 0.0, 0.5):
            row = dict(family=family, b=b, reason=None)
            rows.append(row)
            if y.min() == y.max():
                row["reason"] = "single_class"
            elif sd <= EPS:
                row["reason"] = "constant_content"
            else:
                q = np.tanh((c - mean) / sd) + b * v
                cut = threshold(q, y.sum())
                if cut is None or not 0 < (q > cut).sum() < len(y):
                    row["reason"] = "constant_answer"
                    continue
                rules.append((r, t, float(mean), float(sd), b, cut))
                cols.append(q > cut)
                indices.append(len(rows) - 1)
    A = np.column_stack(cols) if cols else np.empty((len(y), 0), bool)
    keep = unique_mask(A)
    for j in np.flatnonzero(~keep):
        rows[indices[j]]["reason"] = "duplicate_or_complement"
    return rows, A[:, keep], [(indices[j], rules[j]) for j in np.flatnonzero(keep)]


def normalize(a):
    z = a - a.mean(axis=0)
    return z / np.linalg.norm(z, axis=0)


def ridge(B, target, checks):
    if not B.shape[1]:
        return np.zeros((0,) + target.shape[1:])
    C = B.T @ B + np.eye(B.shape[1])
    rhs = B.T @ target
    w = cho_solve(cho_factor(C, lower=True), rhs)
    denom = np.linalg.norm(C) * np.linalg.norm(w) + np.linalg.norm(rhs)
    err = np.linalg.norm(C @ w - rhs)
    residual = float(err / denom if denom else err)
    if not np.isfinite(residual) or residual > 1e-10:
        raise ArithmeticError("task ridge residual")
    checks.append(residual)
    return w


def task_matrix(B, families, checks):
    W = np.zeros((len(families), len(families)))
    for g in np.unique(families):
        held = families == g
        W[np.ix_(~held, held)] = ridge(B[:, ~held], B[:, held], checks)
    return W


def basis(B):
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    return u[:, s > 1e-12 * s.max(initial=0)], s


def coverage(B, u, b, w):
    if not B.shape[1]:
        return 0.0, 0.0
    return float(np.linalg.norm(u.T @ b) ** 2), float(1 - np.linalg.norm(B @ w - b) ** 2)


def permutations(A, y, code, source, observed, checks):
    rng = np.random.default_rng([12026, code, source, 41])
    keys = [canonical(a) for a in A.T]
    B = normalize(A)
    u, _ = basis(B)
    results = []
    for _ in range(1000):
        perm = rng.permutation(y)
        key = canonical(perm)
        b = normalize(perm)
        X, Q = B, u
        if key in keys:
            X = B[:, [k != key for k in keys]]
            Q, _ = basis(X)
        results.append(coverage(X, Q, b, ridge(X, b, checks)))
    span, rs = np.array(results).T
    return dict(
        median=float(np.median(rs)),
        p95=float(np.quantile(rs, 0.95)),
        upper_tail=float((1 + (rs >= observed).sum()) / 1001),
        span_median=float(np.median(span)),
        span_p95=float(np.quantile(span, 0.95)),
    )


def tasks(cfg, graphs, y, source):
    ell = log_edges(graphs)
    bank = dict(seen=vocab(cfg, graphs), size=(float(ell.mean()), float(ell.std())))
    x, v = descriptors(bank, graphs, True), vS(bank, graphs)
    rows, A, candidates_ = candidates(x, v, y)
    keep = [canonical(a) != canonical(y) for a in A.T]
    rules, families, scales = [], [], []
    for ok, (i, rule) in zip(keep, candidates_, strict=True):
        if ok:
            rules.append(rule)
            families.append(rows[i]["family"])
            scales.append(rows[i]["b"])
        else:
            rows[i]["reason"] = "true_or_complement"
    selected = A[:, keep].astype(float)
    B = normalize(selected)
    single = bool(y.min() == y.max())
    b = np.zeros(len(y)) if single else normalize(y)
    f = np.array(families, int)
    checks = []
    w = ridge(B, b, checks)
    W = task_matrix(B, f, checks)
    bank.update(
        B=B,
        b_star=b,
        w_star=w,
        W=W,
        a_bar=selected.mean(0),
        rules=rules,
        families=f,
        b=np.array(scales, float),
        single_class=single,
    )
    if not np.array_equal(answers(bank, x, v), selected):
        raise ArithmeticError("source rule replay")
    u, singular = basis(B)
    span, rs = coverage(B, u, b, w)
    norm = float(np.linalg.norm(w))
    gain = float((singular / (1 + singular**2)).max(initial=0))
    if max(gain, norm) > 0.5 + 1e-10:
        raise ArithmeticError("source ridge gain bound")
    groups = np.unique(f)
    shares, drops = {}, {}
    for g in groups:
        shares[str(g)] = float(w[f == g] @ w[f == g] / norm**2) if norm else None
        rest = B[:, f != g]
        drops[str(g)] = rs - coverage(rest, basis(rest)[0], b, ridge(rest, b, checks))[1]
    perm = None if single else permutations(A, y, cfg["dataset_code"], source, rs, checks)
    reason = (
        "single_class"
        if single
        else "no_columns" if not len(f) else "one_family" if len(groups) == 1 else None
    )
    bank["diag"] = dict(
        M=len(f),
        n_families=len(groups),
        single_class=single,
        reason=reason,
        columns=rows,
        family_counts={str(g): int(sum(f == g)) for g in range(1, 13)},
        rank=u.shape[1],
        singular_values=singular.tolist(),
        effective_rank=float((singular**2).sum() ** 2 / (singular**4).sum()) if len(f) else 0.0,
        R_span=None if single else span,
        R_S=None if single else rs,
        permutation=perm,
        max_share=max(shares.values()) if norm else None,
        shares=shares,
        drop_R_S=drops,
        w_norm=norm,
        max_gain=gain,
        max_residual=max(checks, default=0.0),
        max_abs_corr=float(abs(B.T @ B - np.eye(len(f))).max()) if len(f) > 1 else None,
        max_abs_rho=float(abs(B.T @ b).max()) if len(f) else None,
        same_family_max=float(abs(W[f[:, None] == f]).max(initial=0)),
    )
    return bank, np.column_stack((x, v, selected))
