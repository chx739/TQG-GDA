"""V12 answer-only rules and source ridge, shared by AnswerDirect and E4Answer."""

from collections import Counter
from inputs13 import validate_view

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


def vocab(cfg, track, graphs):
    result = {}
    for key, width in [
        ("x", len(cfg["node_categories"])),
        ("edge_attr", 3 if cfg["tracks"][track]["edge_categories"] else 0),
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


def fit_answers(cfg, track, graphs, y):
    validate_view(cfg, track, graphs)
    y = binary(y, len(graphs))
    ell = log_edges(graphs)
    bank = dict(seen=vocab(cfg, track, graphs), size=(float(ell.mean()), float(ell.std())))
    x, v = descriptors(bank, graphs, True), vS(bank, graphs)
    rows, A, candidates_ = candidates(x, v, y)
    keep = [canonical(a) != canonical(y) for a in A.T]
    rules, families = [], []
    for ok, (i, rule) in zip(keep, candidates_, strict=True):
        if ok:
            rules.append(rule)
            families.append(rows[i]["family"])
        else:
            rows[i]["reason"] = "true_or_complement"
    selected = A[:, keep].astype(float)
    B = normalize(selected)
    single = bool(y.min() == y.max())
    b = np.zeros(len(y)) if single else normalize(y)
    f = np.array(families, int)
    checks = []
    w = ridge(B, b, checks)
    if np.linalg.norm(w) > 0.5 + 1e-10:
        raise ArithmeticError("source ridge gain bound")
    reason = "single_class" if single else "insufficient_families" if len(set(f)) < 2 else None
    bank.update(
        dataset=cfg["dataset"],
        track=track,
        rules=rules,
        families=f,
        w_star=w,
        a_bar=selected.mean(0),
        fallback=reason,
        diag=dict(columns=rows, residual=max(checks, default=0.0)),
    )
    if not np.array_equal(answers(bank, x, v), selected):
        raise ArithmeticError("source rule replay")
    return bank


def answer_delta(cfg, track, rules, graphs):
    if (cfg["dataset"], track) != (rules["dataset"], rules["track"]):
        raise ValueError("wrong rule bank")
    validate_view(cfg, track, graphs)
    if rules["fallback"] or len(graphs) < 2:
        return np.zeros(len(graphs))
    delta = (labels(rules, graphs) - rules["a_bar"]) @ rules["w_star"]
    if not np.isfinite(delta).all():
        raise ArithmeticError("nonfinite answer")
    return delta
