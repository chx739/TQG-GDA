"""Candidate retrieval, sparse absorption and fixed probability comparisons."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist, pdist

from transport import pair_key, positive_median


@dataclass(frozen=True)
class Geometry:
    source: np.ndarray
    target: np.ndarray
    ts: tuple
    tt: tuple
    tt_directed_count: int

    def keys(self):
        return [pair_key(int(self.target[t]), int(self.source[s])) for t, s, _ in self.ts] + [
            pair_key(int(self.target[t]), int(self.target[u])) for t, u, _ in self.tt]


def nearest(distance, ids, limit):
    return np.lexsort((np.broadcast_to(ids, distance.shape), distance), axis=1)[:, :limit]


def candidates(source_ids, target_ids, source_features, target_features, scale=None):
    source_ids, target_ids = np.asarray(source_ids), np.asarray(target_ids)
    if len(set(np.r_[source_ids, target_ids])) != len(source_ids) + len(target_ids):
        raise ValueError("candidate graph IDs must be distinct")
    if scale is None:
        scale = tuple(positive_median(pdist(x, metric="chebyshev")) for x in source_features)
    ts, tt = (
        [cdist(x, y, metric="chebyshev") / s for x, y, s in zip(target_features, views, scale, strict=True)]
        for views in (source_features, target_features))
    results = []
    for d_ts, d_tt in ((ts[0] + ts[1], tt[0] + tt[1]), (ts[0], tt[0])):
        near_s = nearest(d_ts, source_ids, min(16, len(source_ids)))
        np.fill_diagonal(d_tt, np.inf)
        near_t = nearest(d_tt, target_ids, min(16, len(target_ids) - 1))
        selected = {i: set(js) for i, js in enumerate(near_t)}
        ts_edges = tuple((i, j, float(d_ts[i, j])) for i, js in enumerate(near_s) for j in js)
        tt_edges = tuple((i, j, float(d_tt[i, j])) for i, js in enumerate(near_t) for j in js
                         if target_ids[i] < target_ids[j] and i in selected[j])
        results.append(Geometry(source_ids, target_ids, ts_edges, tt_edges, near_t.size))
    return results, scale


def affinity(geometry, quality=None, *, q_only=False):
    nt, ns = len(geometry.target), len(geometry.source)
    matrices = []
    for edges, ids, shape, symmetric in ((geometry.ts, geometry.source, (nt, ns), False),
                                          (geometry.tt, geometry.target, (nt, nt), True)):
        row, col, vals = [], [], []
        for i, j, distance in edges:
            base = 1. if q_only else np.exp(-distance)
            q = 1. if quality is None else quality[pair_key(int(geometry.target[i]), int(ids[j]))].quality
            a = base * q
            if a > 0:
                row.append(i)
                col.append(j)
                vals.append(a)
                if symmetric:
                    row.append(j)
                    col.append(i)
                    vals.append(a)
        matrices.append(csr_matrix((vals, (row, col)), shape=shape, dtype=np.float64))
    return tuple(matrices)


@dataclass(frozen=True)
class Absorption:
    h: np.ndarray
    z: np.ndarray
    one_h: np.ndarray
    one_z: np.ndarray
    reachable: np.ndarray
    residual: np.ndarray
    iterations: int
    source_mass: np.ndarray
    target_mass: np.ndarray
    effective: np.ndarray | None
    direct: np.ndarray | None


def reachable_rows(tt, source_mass):
    found = source_mass > 0
    queue = list(np.flatnonzero(found))
    incoming = tt.tocsc()
    for node in queue:
        for parent in incoming.indices[incoming.indptr[node]:incoming.indptr[node + 1]]:
            if not found[parent]:
                found[parent] = True
                queue.append(parent)
    return found


def absorption(ts, tt, labels, *, cross_check=False, effective=False, limit=500):
    if not np.isin(labels, (0, 1)).all() or len(labels) != ts.shape[1]:
        raise ValueError("invalid source votes")
    if np.any(tt.diagonal()) or (tt != tt.T).nnz:
        raise ValueError("target network must be symmetric with zero diagonal")
    if any(not np.isfinite(m.data).all() or (m.data < 0).any() for m in (ts, tt)):
        raise ValueError("invalid support network")
    s = np.asarray(ts.sum(axis=1)).ravel()
    t = np.asarray(tt.sum(axis=1)).ravel()
    denom = 1 + s + t
    rhs = .9 * np.column_stack((s, ts @ labels))
    p = diags(.9 / denom) @ tt
    b = rhs / denom[:, None]
    current = np.zeros_like(b)
    for iteration in range(1, limit + 1):
        current = b + p @ current
        residual = np.max(np.abs(current - b - p @ current), axis=0)
        if np.max(residual) < 1e-10:
            break
    else:
        raise ArithmeticError("absorption did not converge")
    h, z = current.T
    reachable = reachable_rows(tt, s)
    if (not np.isfinite(current).all() or np.any(current[~reachable] != 0)
            or (z < -1e-9).any() or (z > h + 1e-9).any() or (h > .9 + 1e-9).any()):
        raise ArithmeticError("absorption bounds or no-path contract violated")
    direct = None
    structure = None
    if cross_check or effective:
        lu = splu((diags(denom) - .9 * tt).tocsc())
        direct = lu.solve(rhs)
        if np.max(np.abs(direct - current)) >= 1e-8:
            raise ArithmeticError("symmetric system disagrees with fixed point")
        if effective:
            check = np.zeros_like(b)
            squares = np.zeros(len(h))
            for offset in range(0, ts.shape[1], 64):
                block = slice(offset, offset + 64)
                w = lu.solve(.9 * ts[:, block].toarray())
                check[:, 0] += w.sum(axis=1)
                check[:, 1] += w @ labels[block]
                squares += np.square(w).sum(axis=1)
            if np.max(np.abs(check - direct)) >= 1e-8:
                raise ArithmeticError("column-wise W disagrees with symmetric system")
            structure = np.divide(check[:, 0] ** 2, squares, out=np.full(len(h), np.nan), where=squares > 0)
    return Absorption(h, z, *b.T, reachable, residual, iteration, s, t, structure, direct)


def fuse(base, h, z, beta=1.):
    out = base + beta * (z - h * base)
    if (not np.isfinite(out).all() or (out < -1e-9).any() or (out > 1 + 1e-9).any()
            or (np.abs(out - base) > beta * h + 1e-9).any()):
        raise ArithmeticError("invalid fused probability")
    out[h == 0] = base[h == 0]
    return out


def matched(base, full, ordinary):
    h, hg = full.h, ordinary.h
    tiny = (h > 0) & (hg <= 1e-12)
    if tiny.any() and (ordinary.direct is None or not ordinary.reachable[tiny].all() or
                       not (ordinary.direct[tiny, 0] > 0).all() or (h[tiny] > 1e-9).any()):
        raise ArithmeticError("inconsistent H-match path or absorption")
    vote = np.divide(ordinary.z, hg, out=np.zeros_like(h), where=(h > 0) & ~tiny)
    result = fuse(base, h, h * vote)
    result[tiny] = base[tiny]
    full_support, matched_support = h > 0, (h > 0) & ~tiny
    def coverage(other):
        return {"n": len(h), "both": int((full_support & other).sum()),
                "only_v6": int((full_support & ~other).sum()),
                "only_other": int((~full_support & other).sum()),
                "neither": int((~full_support & ~other).sum())}

    return result, {"tiny_count": int(tiny.sum()), "tiny_max": float(h[tiny].max()) if tiny.any() else None,
                    "coverage": coverage(matched_support), "ordinary_network_coverage": coverage(hg > 0)}


def compare(geometries, quality, labels, base):
    main, no_max = geometries
    usual_ts, usual_tt = affinity(main)
    ts, tt = affinity(main, quality)
    direct = csr_matrix(tt.shape)
    networks = {"G-direct": (usual_ts, direct), "G-context": (usual_ts, usual_tt),
                "OT-direct": (ts, direct), "V6": (ts, tt), "NoMax": affinity(no_max, quality),
                "Q-only": affinity(main, quality, q_only=True)}
    solved = {name: absorption(a, b, labels, cross_check=(name in ("V6", "G-context")), effective=(name == "V6"))
              for name, (a, b) in networks.items()}
    full = solved["V6"]
    values = {name: fuse(base, result.h, result.z) for name, result in solved.items()}
    values["Damp"] = fuse(base, full.h, full.z, .5)
    values["OneHop"] = fuse(base, full.one_h, full.one_z)
    values["H-match"], weak = matched(base, full, solved["G-context"])
    return values, networks, solved, weak
