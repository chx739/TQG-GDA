"""V6 archive and direct support. Pair keys are global IDs throughout."""

from common import P, V6, digest, read, require, error, np, OLD, stats, monotonic
from geometry import old_key, source_key
from network import candidates, affinity, absorption, fuse
from transport import pair_key, compatible_distances
from scipy.special import expit, softmax
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from types import SimpleNamespace


def packed(row, shape, symmetric):
    ptr, idx, val = (np.asarray(row[k]) for k in ("indptr", "indices", "data"))
    require(
        tuple(row["shape"]) == shape
        and ptr.shape == (shape[0] + 1,)
        and ptr[0] == 0
        and ptr[-1] == len(val)
        and idx.shape == val.shape == (len(val),)
        and ptr.dtype.kind in "iu"
        and (not len(idx) or idx.dtype.kind in "iu")
        and (np.diff(ptr) >= 0).all()
        and ((idx >= 0) & (idx < shape[1])).all()
        and ((val > 0) & (val <= 1 + 1e-10)).all(),
        "CSR",
    )
    m = csr_matrix((val.astype(float), idx, ptr), shape=shape)
    m.check_format(full_check=True)
    require(m.has_canonical_format and (not symmetric or (not m.diagonal().any() and not (m != m.T).nnz)))
    return m


def history(i, s, t, src, tgt):
    key = old_key(i, s, t)
    require(s != t and not set(src) & set(tgt))
    for k in (key, key[:-4] + "net"):
        require(digest(V6 / k) == P["assets"][k], k)
    r = read(V6 / key)
    require(
        [
            r[k]
            for k in (
                "seed",
                "source",
                "target",
                "width",
                "source_ids",
                "ids",
                "source_model_sha256",
                "source_ready_sha256",
            )
        ]
        == [i, s, t, 64, src, tgt, P["assets"][source_key(i, s)], P["source_barrier"]],
        "history identity",
    )
    n = len(tgt)

    def vector(v):
        a = np.array(v, float)
        require(a.shape == (n,) and np.isfinite(a).all())
        return a

    p = {k: vector(r["prob"][k]) for k in [*OLD, "C_T"]}
    require(all(((v >= 0) & (v <= 1)).all() for v in p.values()))
    m = {k: vector(r["margin"][k]) for k in ["C", "C_T", "Prior-D", "Relation"]}
    d = 0.5 * r["diagnostics"]["training"]["prior"]["whole"]
    require(abs(d) <= np.log(3) / 2 + 1e-15)
    audit = {k: error(expit(m[k]), p[k], 1e-12, True) for k in ["C", "C_T", "Prior-D"]}
    audit["shift"] = error(m["Prior-D"] - m["C_T"], np.full(n, d), 1e-12, True)
    nets = read(V6 / (key[:-4] + "net"))
    K, Q, A = [
        [packed(x, (n, len(h)), j == 1) for j, (x, h) in enumerate(zip(nets[name], (src, tgt), strict=True))]
        for name in ("G-context", "Q-only", "V6")
    ]
    for j in range(2):
        diff = K[j].multiply(Q[j]) - A[j]
        audit["QK" + str(j)] = error(diff.data, np.zeros(diff.nnz), 1e-12, True)
    return SimpleNamespace(
        m=m["C"],
        temp=m["C_T"],
        relation=m["Relation"],
        p={k: p[k] for k in OLD},
        d=d,
        K=K,
        Q=Q,
        A=A,
        h=vector(r["h"]),
        z=vector(r["z"]),
        audit=audit,
    )


def inspect_history(i, s, t, ids):
    r = history(i, s, t, ids[s], ids[t])
    a, b = r.A
    mass = a.sum(1).A1
    h = 0.9 * mass / (1 + mass + b.sum(1).A1)
    c = r.p["C"]
    # Label-free check of §1.3 from archived probability mixtures only.
    raw = r.m + 2 * (r.p["OneHop"] - (1 - h) * c) - h
    return dict(
        raw_flips=int(((expit(raw) > 0.5) != (c > 0.5)).sum()),
        unit=[i, s, t],
        n=len(c),
        h=float(h.mean()),
        empty=int((h == 0).sum()),
        possible=int((abs(r.m) <= h).sum()),
        flips={k: int(((v > 0.5) != (c > 0.5)).sum()) for k, v in r.p.items()},
        errors=r.audit,
    )


def replay_votes(r, y):
    a = absorption(*r.A, y, cross_check=True)
    for k, v in dict(h=a.h, z=a.z).items():
        r.audit[k] = error(v, getattr(r, k), absolute=True)
    for k, v in {
        "C": expit(r.m),
        "Prior-D": expit(r.temp + r.d),
        "OneHop": fuse(r.p["C"], a.one_h, a.one_z),
        "Damp": fuse(r.p["C"], r.h, r.z, 0.5),
    }.items():
        r.audit[k] = error(v, r.p[k], 1e-12 if k == "C" else 1e-10, True)
        require(np.array_equal(v > 0.5, r.p[k] > 0.5), k)
    return a


def distance(g, h, sc):
    xy = [cdist(x, y, "chebyshev") / z for x, y, z in zip(g.evidence, h.evidence, sc[:2], strict=True)]
    require(np.isfinite(xy).all())
    return xy


def neighbors(g, h, xy):
    d = xy[0] + xy[1]
    ids = np.asarray(h.ids)
    order = np.lexsort((np.broadcast_to(ids, d.shape), d), axis=1)
    return {
        a: dict([(h.ids[j], float(d[k, j])) for j in js[:19] if h.ids[j] != a][:18])
        for k, (a, js) in enumerate(zip(g.ids, order, strict=True))
    }


def select(bank, a, b):
    return [j for j in bank[a] if j != a and j != b][:16]


def omega(bank, degree, a, b):
    def profile(x, y):
        js = select(bank, x, y)
        return dict(zip(js, softmax([-bank[x][j] for j in js]))) if js else {}

    u, v = profile(a, b), profile(b, a)
    keys = sorted(u.keys() & v.keys())
    value = sum(np.sqrt(u[j] * v[j] / (1 + degree[j] / 16)) for j in keys)
    require(0 <= value <= 1 + 1e-12)
    return value, len(keys)


def context(bank, ids, pairs):
    degree = dict.fromkeys(ids, 0)
    for a in ids:
        for b in select(bank, a, a):
            degree[b] += 1
    z = np.array([omega(bank, degree, *p) for p in pairs], float).reshape(-1, 2)
    return z[:, 0], z[:, 1], stats(list(degree.values()))


def solve(pool, edges, sc, pairs, kind):
    start = monotonic()
    answers, times = pool.solve(kind, pairs, edges, sc)
    meta = dict(
        seconds=monotonic() - start,
        worker_seconds=sum(times.values()),
        requested=len(pairs),
        new=len(answers),
        dedup=len(pairs) - len(answers),
        violation=max((r.violation for r in answers.values()), default=0.0),
        gap=max((r.gap for r in answers.values()), default=0.0),
        size=stats([len(edges[a]) * len(edges[b]) for a, b in answers]),
    )
    return {k: r.quality for k, r in answers.items()}, meta


def cross(pool, g, h, sc, r):
    # g is target, h is source.
    geo = candidates(h.ids, g.ids, h.evidence, g.evidence, sc[:2])[0][0]
    edges = g.edges | h.edges
    synthetic = r is None
    quality = {}
    weights = {}
    audit = {}
    if synthetic:
        r = SimpleNamespace(audit={}, K=affinity(geo), Q=[], A=[])
    else:
        r.audit["Relation"] = error(g.margin, r.relation, 1e-6, True)
    for j, (name, domain, items, k) in enumerate(
        zip(("TS", "TT"), (h, g), (geo.ts, geo.tt), affinity(geo), strict=True)
    ):
        keys = [pair_key(g.ids[u], domain.ids[v]) for u, v, _ in items]
        sample = sorted(keys) if synthetic else sorted(keys)[:32]
        replay, audit[name] = solve(pool, edges, sc[-1], sample, name)
        if synthetic:
            q = csr_matrix(k.shape).tolil()
            for (u, v, _), key in zip(items, keys):
                q[u, v] = replay[key]
                if j:
                    q[v, u] = replay[key]
            r.Q.append(q.tocsr())
            r.A.append(k.multiply(r.Q[j]).tocsr())
        q, a = r.Q[j], r.A[j]
        diff = k - r.K[j]
        require(
            np.array_equal(k.indptr, r.K[j].indptr) and np.array_equal(k.indices, r.K[j].indices),
            "candidate drift",
        )
        audit[name]["kernel"] = error(diff.data, np.zeros(diff.nnz), 1e-10, True)
        pos = {(u, v) for u, v, _ in items}
        if j:
            pos |= {(v, u) for u, v in pos}
        require(all(set(zip(*x.nonzero())) <= pos for x in (q, a)))
        qs = {key: float(q[u, v]) for (u, v, _), key in zip(items, keys)}
        e = max((abs(qs[key] - v) for key, v in replay.items()), default=0.0)
        require(e <= 1e-8, "Q replay")
        audit[name].update(
            positive_A=a.nnz,
            Q_error=e,
            reused=0 if synthetic else len(keys),
            positive=q.nnz,
            missing_K=len(pos) - k.nnz,
            missing_Q=len(pos) - q.nnz,
        )
        if not j:
            quality.update(qs)
            weights.update({key: float(a[u, v]) for (u, v, _), key in zip(items, keys)})
    r.audit.update(audit)
    return r, quality, weights


def coverage(left, right, scale):
    if scale is None or not len(left) or not len(right):
        return np.zeros(len(left)), np.zeros(len(right))
    d = compatible_distances(left, right, list(range(len(left))), list(range(len(right))))
    reward = np.maximum(1 - d / scale, 0)
    return reward.max(1), reward.max(0)


def centered(a, b, bank, cache, rho):
    js = select(bank, a, b)
    c, u, _ = cache[a, b]
    if not js:
        return np.zeros(16), 0.0, "empty"
    cs, us, w = map(np.asarray, zip(*(cache[a, j] for j in js)))
    uniform = not w.sum()
    w = np.full(len(w), 1 / len(w)) if uniform else w / w.sum()
    delta = u - w @ us
    alt = (w @ cs - c) @ rho
    actual = (w @ (cs - c)) @ rho
    e = float(max(np.max(abs(delta - alt)), np.max(abs(delta - actual))))
    require(e <= 1e-10)
    # Exact zero for coordinates with identical coverage across references.
    return actual, e, "uniform" if uniform else "weighted"


def signature_scale(delta):
    return np.array(
        [max(1e-8, np.median(x[x > 0])) if (x > 0).any() else 1.0 for x in abs(delta.reshape(-1, 16)).T]
    )


def build(pool, h, sc, source=None, g=None, r=None):
    # Source cache holds only directed SS coverage and Q-derived masses.
    ss = g is None
    if ss:
        g = h
    xy = distance(g, h, sc)
    bank = neighbors(g, h, xy)
    requested = [(a, b) for a in bank for b in list(bank[a])[:18]]
    pairs = sorted((a, b) for a in bank for b in select(bank, a, a))
    edges = g.edges | h.edges
    rho = g.rho | h.rho
    if ss:
        q, weights = {}, {}
        cache = {}
    else:
        r, q, weights = cross(pool, g, h, sc, r)
        require(set(q) == {pair_key(*p) for p in pairs})
        cache = source.cache.copy()
    extra = [p for p in requested if pair_key(*p) not in q]
    more, meta = solve(pool, edges, sc[-1], extra, "SS" if ss else "fill")
    q.update(more)
    meta.update(reused=len(requested) - len(extra), fill=len(requested) - len(pairs))
    start = monotonic()
    for a, b in sorted(q):
        key = a, b
        distance_ab = bank[a][b] if a in bank and b in bank[a] else bank[b][a]
        mass = weights.get(key, q[key] * np.exp(-distance_ab))
        for x, y, c in zip((a, b), (b, a), coverage(edges[a], edges[b], sc[-1])):
            cache[x, y] = (c, (1 - c) @ rho[x], mass)
    if not ss:
        bank.update(source.bank)
    meta["coverage_seconds"] = monotonic() - start
    start = monotonic()
    ix = {a: i for i, a in enumerate(g.ids)}
    jx = {b: j for j, b in enumerate(h.ids)}
    u = []
    delta = []
    geom = []
    mass = []
    meta.update(empty=0, uniform=0, weighted=0, identity_error=0.0)
    for a, b in pairs:
        i, j = ix[a], jx[b]
        geom.append(
            [
                q[pair_key(a, b)],
                *[d[i, j] / (1 + d[i, j]) for d in xy],
                np.tanh(np.log((1 + g.raw[a]) / (1 + h.raw[b]))),
            ]
        )
        mass.append(cache[a, b][2])
        for x, y in ((a, b), (b, a)):
            v, e, kind = centered(x, y, bank, cache, rho[x])
            meta[kind] += 1
            meta["identity_error"] = max(e, meta["identity_error"])
            u.append(cache[x, y][1])
            delta.append(v)
    geom = np.array(geom).reshape(-1, 4)
    delta = np.array(delta).reshape(-1, 32)
    scale = signature_scale(delta[geom[:, 0] > 0]) if ss else source.scale
    meta["center_seconds"] = monotonic() - start
    return SimpleNamespace(
        pairs=pairs,
        bank=bank,
        cache=cache if ss else None,
        geom=geom,
        mass=np.array(mass),
        u=np.array(u).reshape(-1, 32),
        scale=scale,
        delta=delta,
        xi=np.tanh(delta / np.tile(scale, 2)),
        i=np.array([ix[a] for a, b in pairs], int),
        j=np.array([jx[b] for a, b in pairs], int),
        meta=meta,
        history=r,
    )


def features(row, ctx, arm):
    z = ctx[0][:, None] if arm != "NoContext" else np.zeros((len(row.i), 1))
    x = row.xi if arm != "NoContent" else np.zeros_like(row.xi)
    return np.column_stack((row.geom, z, x, z * x, np.ones(len(x))))
