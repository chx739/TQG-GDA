"""Exact normalized Laplacian and graph-local FP64 message response."""

import math
from collections import Counter

import numpy as np
import torch


def require(condition, what):
    if not condition:
        raise ValueError(what)


def summary(values, reason="zero denominator"):
    a = np.asarray(values, dtype=np.float64)
    require(not np.isinf(a).any(), "infinite statistic")
    valid = a[~np.isnan(a)]
    mid, high = np.quantile(valid, [0.5, 0.9]).tolist() if valid.size else (None, None)
    return dict(
        mean=float(valid.mean()) if valid.size else None,
        median=mid,
        p90=high,
        valid=int(valid.size),
        null=int(a.size - valid.size),
        reason=reason if valid.size != a.size else None,
    )


def group_positive(values):
    a = np.array(values, dtype=np.float64)
    require(np.all((0 < a) & (a <= 2)) and np.all(np.diff(a) >= 0), "positive order")
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[j] - a[i] <= 1e-7:
            j += 1
        if j > i + 1:
            a[i:j] = a[i:j].mean()
        i = j
    return a


def _spectrum(graph, source):
    n = len(graph["x"])
    edges = np.asarray(graph["edge_index"])
    require(
        n > 0
        and edges.ndim == 2
        and edges.shape[0] == 2
        and edges.dtype == np.int64
        and np.all((0 <= edges) & (edges < n)),
        "endpoints",
    )
    a = np.zeros((n, n), np.float64)
    np.add.at(a, tuple(edges), 1)
    require(np.array_equal(a, a.T) and not a.diagonal().any(), "asymmetry or loop")
    if graph["edge_attr"] is not None:
        counts = Counter(
            (int(i), int(j), tuple(attr)) for (i, j), attr in zip(edges.T, graph["edge_attr"], strict=True)
        )
        require(all(counts[j, i, k] == v for (i, j, k), v in counts.items()), "reverse attr")
    d = a.sum(1)
    inv = np.divide(1.0, np.sqrt(d), out=np.zeros(n), where=d != 0)
    lap = (np.diag(d) - a) * inv[:, None] * inv
    # Per-component bases preserve block support even with coincident roots.
    seen = np.zeros(n, bool)
    u = np.zeros_like(a)
    vals = np.empty(n)
    c = start = 0
    for i in range(n):
        if seen[i]:
            continue
        nodes = [i]
        seen[i] = True
        for j in nodes:
            new = np.flatnonzero((a[j] > 0) & ~seen)
            seen[new] = True
            nodes.extend(new.tolist())
        stop = start + len(nodes)
        nodes.sort()
        vals[start:stop], u[nodes, start:stop] = np.linalg.eigh(lap[np.ix_(nodes, nodes)])
        start = stop
        c += 1
    order = np.argsort(vals, kind="stable")
    vals, u = vals[order], np.ascontiguousarray(u[:, order])
    require(
        np.max(abs(vals[:c])) <= 1e-8 and np.all(vals[c:] > 0) and vals[-1] <= 2 + 1e-8,
        "invalid Laplacian spectrum",
    )
    vals[:c] = 0
    vals = np.minimum(vals, 2)
    require(
        np.max(abs(u.T @ u - np.eye(n))) <= 1e-8 and np.max(abs((u * vals) @ u.T - lap)) <= 1e-8,
        "basis verification",
    )
    result = dict(id=int(graph["id"]), positive=group_positive(vals[c:]))
    if source:
        result.update(u=u, n=n, c=c, edges=edges.shape[1] // 2, isolates=int(sum(d == 0)))
    return result


def spectra(graphs, source=True):
    return [_spectrum(g, source) for g in graphs]


def spectrum_summary(src_spectra):
    out = {key: summary([g[key] for g in src_spectra]) for key in ("n", "c", "edges", "isolates")}
    pos = [np.asarray(g["positive"]) for g in src_spectra]
    out.update(positive_count=summary(list(map(len, pos))), no_positive=sum(len(p) == 0 for p in pos))

    def statistic(fn):
        return summary([fn(p) if len(p) else np.nan for p in pos], "no positive modes")

    def repeated(p):
        counts = np.unique(p, return_counts=True)[1]
        return sum(counts[counts > 1]) / len(p)

    out.update(
        repeated=statistic(repeated),
        positive_mean=statistic(np.mean),
        deciles=[statistic(lambda p: np.quantile(p, k / 10)) for k in range(1, 10)],
    )
    return out


class Bank:
    """Flat positive-mode storage, retaining each graph's own CDF."""

    def __init__(self, rows, source=False):
        self.ids = np.array([r["id"] for r in rows], np.int64)
        require(len(rows) and len(set(self.ids)) == len(rows), "bank identity")
        if not source:
            require(all(set(r) == {"id", "positive"} for r in rows), "positive-only donors")
        ps = [np.asarray(r["positive"]) for r in rows]
        require(
            all(
                p.ndim == 1
                and p.dtype == np.float64
                and np.all((p > 0) & (p <= 2))
                and np.all(p[1:] >= p[:-1])
                for p in ps
            ),
            "invalid positive bank",
        )
        self.m = np.asarray(list(map(len, ps)), np.int64)
        self.offset = self.m.cumsum() - self.m
        self.values = np.concatenate([*ps, np.zeros(1)])
        self.avg = np.array([p.mean() if p.size else 0.0 for p in ps])
        self.prefix = np.concatenate([np.r_[0.0, p.cumsum()] for p in ps])
        if source:
            self.n = np.array([r["n"] for r in rows])
            self.c = np.array([r["c"] for r in rows])
            self.u = [np.asarray(r["u"]) for r in rows]
            require(
                np.all(self.n == self.c + self.m)
                and np.all(self.c >= 1)
                and all(
                    u.dtype == np.float64 and u.shape == (n, n) and np.isfinite(u).all()
                    for u, n in zip(self.u, self.n)
                ),
                "source basis",
            )
            self.left = np.concatenate([p.searchsorted(p) for p in ps])
            self.right = np.concatenate([p.searchsorted(p, "right") for p in ps])
            self.group = np.concatenate([np.cumsum(np.arange(len(p)) == p.searchsorted(p)) - 1 for p in ps])
            self.groups = np.array([len(np.unique(p)) for p in ps], np.int64)


def quantile_index(left, right, m, mj):
    """Zero-based. Caller handles empty banks."""
    return ((left + right) * mj - 1) // (2 * m)


def _integral(bank, donors, m, x):
    # Integral from 0 to x/m of the donor empirical quantile function.
    mj = bank.m[donors]
    i, rem = np.divmod(x * mj, m)
    base = bank.offset[donors]
    return (bank.prefix[base + donors + i] + bank.values[base + i] * (rem / m)) / np.maximum(1, mj)


def gains(src, idx, donor, j, alpha, kappa, signs=None, mean=False, collect=True):
    """Vectorized across a minibatch. Signs include groups in identity graphs."""
    n, m, mj = src.n[idx], src.m[idx], donor.m[j]
    b = len(n)
    graph = np.repeat(np.arange(b), m)
    local = np.arange(len(graph)) - (m.cumsum() - m)[graph]
    p = src.offset[idx][graph] + local
    left, right = src.left[p], src.right[p]
    eligible = (m > 0) & (mj > 0) & (alpha > 0) & (src.ids[idx] != donor.ids[j])
    q = quantile_index(left, right, m[graph], mj[graph])
    target = donor.values[donor.offset[j][graph] + np.maximum(q, 0)]
    bound = alpha * math.log(2)
    raw = np.where(eligible[graph], kappa * 0.5 * bound[graph] * (src.values[p] - target), 0.0)
    clipped = np.clip(raw, -bound[graph], bound[graph])

    def average(x):
        return np.bincount(graph, weights=x, minlength=b) / np.maximum(m, 1)

    log_r = clipped
    if mean:
        log_r = average(clipped)[graph]
    if signs is not None:
        sizes = src.groups[idx]
        log_r = clipped * signs[(sizes.cumsum() - sizes)[graph] + src.group[p]]
    r = np.exp(log_r)
    active = np.bincount(graph[r != 1], minlength=b) > 0
    flat = np.ones(n.sum(), np.float64)
    flat[(n.cumsum() - m)[graph] + local] = r
    if not collect:
        return flat, active, None
    lo, hi = raw < -bound[graph], raw > bound[graph]

    def count(mask):
        return np.bincount(graph[mask], minlength=b)

    d = j[graph]
    integral_avg = (
        (_integral(donor, d, m[graph], right) - _integral(donor, d, m[graph], left))
        * m[graph]
        / (right - left)
    )
    bias = np.where(eligible[graph], integral_avg - target, 0.0)
    expected = np.where(eligible, kappa * 0.5 * bound * (src.avg[idx] - donor.avg[j]), 0.0)
    # Preserve both mode-weighted and equal-group discrepancies per graph.
    first = local == left
    groups = np.maximum(1, src.groups[idx])

    def group_average(x):
        return np.bincount(graph[first], weights=x[first], minlength=b) / groups

    metrics = dict(
        clip_lower=count(lo),
        clip_upper=count(hi),
        clip_denominator=m * eligible,
        eligible_graphs=eligible,
        clip_graphs=(count(lo) + count(hi)) > 0,
        alpha=alpha,
        identity=~active,
        no_positive=m == 0,
        donor_empty=mj == 0,
        raw_mean=average(raw),
        raw_rms=np.sqrt(average(raw**2)),
        clipped_mean=average(clipped),
        clipped_rms=np.sqrt(average(clipped**2)),
        log_mean=average(log_r),
        log_rms=np.sqrt(average(log_r**2)),
        operator_strength=np.sqrt(average((r - 1) ** 2) * m / n),
        mean_prediction=expected,
        raw_minus_prediction=average(raw) - expected,
        raw_minus_clipped=average(raw - clipped),
        integral_minus_midpoint=average(bias),
        integral_abs_bias=average(abs(bias)),
        group_integral_bias=group_average(bias),
        group_integral_abs_bias=group_average(abs(bias)),
    )
    return flat, active, metrics


class Response:
    """Pack a ragged batch in power-of-two buckets, preserving node order."""

    def __init__(self, src, idx, flat, active, device):
        self.identity = not active.any()
        self.blocks = []
        order = []

        def tensor(x):
            return torch.from_numpy(x).to(device, non_blocking=True)

        n = src.n[idx]
        starts = n.cumsum() - n
        bins = np.ceil(np.log2(n)).astype(int)
        for k in np.unique(bins):
            ids = np.flatnonzero(bins == k)
            width = int(n[ids].max())
            u = np.zeros((len(ids), width, width), np.float64)
            for row, i in enumerate(ids):
                u[row, : n[i], : n[i]] = src.u[idx[i]]
            col = np.arange(width)
            valid = col < n[ids, None]
            positions = np.where(valid, starts[ids, None] + col, 0)
            nullspace = col < src.c[idx[ids], None]
            order.append(np.where(valid, positions, -1).ravel())
            self.blocks.append(
                (tensor(u), tensor(positions), tensor(flat[positions][:, :, None]), tensor(nullspace))
            )
        order = np.concatenate(order)
        inverse = np.empty(n.sum(), np.int64)
        inverse[order[order >= 0]] = np.flatnonzero(order >= 0)
        self.restore = tensor(inverse)
        self.active = tensor(np.repeat(active, n)[:, None])

    def apply(self, message, energy=False):
        if self.identity and not energy:
            return message, None
        parts, zero = [], []
        for u, pos, r, mask in self.blocks:
            values = message.detach() if self.identity else message
            coeff = torch.bmm(u.transpose(1, 2), values[pos].double())
            if energy:
                zero.append((coeff.detach().square().sum(2) * mask).flatten())
            if not self.identity:
                parts.append(torch.bmm(u, r * coeff).flatten(0, 1))
        z = torch.cat(zero)[self.restore] if energy else None
        if self.identity:
            return message, z
        replay = torch.cat(parts)[self.restore].to(message.dtype)
        return torch.where(self.active, replay, message), z
