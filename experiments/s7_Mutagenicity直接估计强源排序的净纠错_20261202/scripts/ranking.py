"""Frozen graph-level decisions and the S2 binary log-odds ranking protocol."""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np


CANDIDATES = (0.0, 0.5, 1.0)


def _ids(ids):
    values = [str(item) for item in ids]
    if not values or len(set(values)) != len(values):
        raise ValueError("expected a nonempty collection of distinct graph IDs")
    return values


def _numeric_ids(ids):
    return all(i.isdecimal() and i == str(int(i)) for i in ids)


def _id_keys(ids, numeric):
    if numeric and not _numeric_ids(ids):
        raise ValueError("graph ID does not match the frozen numeric TU ID scheme")
    return [int(i) for i in ids] if numeric else ids


def _vector(values, n):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError("one finite score per graph is required")
    return values


def split_reference(ids, salt):
    """Stable half-split, independent of input order or any model output."""
    ids = _ids(ids)
    if len(ids) < 2:
        raise ValueError("the reference and judgment folds must both be nonempty")
    def key(i):
        payload = (str(salt) + "\0" + ids[i]).encode("utf-8")
        return hashlib.sha256(payload).digest(), ids[i]
    ordered = np.array(sorted(range(len(ids)), key=key), dtype=np.int64)
    split = len(ordered) // 2
    return ordered[:split], ordered[split:]


def structural_w(types, undirected_edges):
    """One visit per undirected edge. Each endpoint contributes one stub."""
    types = np.asarray(types)
    if types.ndim != 1:
        raise ValueError("one source-fixed coarse type is required per node")
    counts = Counter()
    m = heterogeneous = 0
    for u, v in undirected_edges:
        if not (0 <= u < len(types) and 0 <= v < len(types)):
            raise ValueError("edge endpoint outside node array")
        a, b = types[u], types[v]
        counts[a] += 1
        counts[b] += 1
        heterogeneous += int(a != b)
        m += 1
    if not m:
        return 0.5
    same_random = sum(k * (k - 1) for k in counts.values()) / (2 * m * (2 * m - 1))
    return float(0.5 * (heterogeneous / m + same_random))


def _ranking_keys(scores, secondary, ids, numeric):
    tie_ids = _id_keys(ids, numeric)
    if secondary is None:
        return [(-float(q), i) for q, i in zip(scores, tie_ids)]
    return [(-float(q), -float(s), i) for q, s, i in zip(scores, secondary, tie_ids)]


def topk(ids, scores, k, secondary=None):
    """Positive decisions at a fixed budget. Pass raw GINE as secondary for λ=.5."""
    ids = _ids(ids)
    scores = _vector(scores, len(ids))
    if secondary is not None:
        secondary = _vector(secondary, len(ids))
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 0 <= k <= len(ids):
        raise ValueError("invalid integer budget")
    keys = _ranking_keys(scores, secondary, ids, _numeric_ids(ids))
    order = sorted(range(len(ids)), key=keys.__getitem__)
    decision = np.zeros(len(ids), dtype=np.int8)
    decision[order[:k]] = 1
    return decision


def _score(ref, s, t, lam):
    if lam == 0:
        return s
    if lam == 1:
        return t
    if lam != 0.5:
        raise ValueError("only λ in {0, 0.5, 1} is defined")
    # A mid-percentile is (#strictly lower + half of #equal) / |Ar|.
    # Sum integers before dividing so mathematically tied averages stay tied.
    twice_ranks = np.zeros(len(s), dtype=np.int64)
    for key, value in (("s_sorted", s), ("t_sorted", t)):
        reference = ref[key]
        twice_ranks += np.searchsorted(reference, value, side="left")
        twice_ranks += np.searchsorted(reference, value, side="right")
    return twice_ranks / (4 * len(ref["s_sorted"]))


def fit_reference(ids, s, t):
    """Save both rank maps, S2 tie scheme, and inclusive kth-best reference keys."""
    ids = _ids(ids)
    s, t = _vector(s, len(ids)), _vector(t, len(ids))
    k = int(np.count_nonzero(s > 0.0))
    ref = dict(reference_ids=ids, s_sorted=np.sort(s).tolist(), t_sorted=np.sort(t).tolist(),
               k_r=k, n=len(ids), numeric_ids=_numeric_ids(ids), rank_rule="empirical_midpercentile",
               cuts={"0": {"rule": "raw_gine_logodds_strictly_positive"}})
    for name, lam in (("0.5", 0.5), ("1", 1.0)):
        if k in (0, len(ids)):
            ref["cuts"][name] = {"rule": "all" if k else "none"}
        else:
            scores = _score(ref, s, t, lam)
            keys = _ranking_keys(scores, s if lam == 0.5 else None, ids, ref["numeric_ids"])
            ref["cuts"][name] = {"rule": "ascending_key_inclusive", "key": list(sorted(keys)[k - 1])}
    return ref


def predict(ref, ids, s, t, lam):
    """Score and decide each graph using only its inputs and the serialized reference."""
    ids = _ids(ids)
    s, t = _vector(s, len(ids)), _vector(t, len(ids))
    scores = _score(ref, s, t, lam)
    if lam == 0:
        return scores, (s > 0.0).astype(np.int8)
    cut = ref["cuts"]["0.5" if lam == 0.5 else "1"]
    if cut["rule"] in ("all", "none"):
        return scores, np.full(len(ids), cut["rule"] == "all", dtype=np.int8)
    keys = _ranking_keys(scores, s if lam == 0.5 else None, ids, ref["numeric_ids"])
    boundary = tuple(cut["key"])
    return scores, np.asarray([key <= boundary for key in keys], dtype=np.int8)
