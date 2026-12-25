"""V27 FP64 ranking, prefix statistics and blind grid search. No label input."""

from dataclasses import dataclass
from itertools import product

import numpy as np


_SEVEN = ((2, 2, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4),
          (2, 0, 2), (0, 2, 2), (1, 1, 2))
_EXTRA = tuple(t for t in product(range(5), repeat=3)
               if sum(t) == 4 and t not in _SEVEN)
W = np.array(_SEVEN + _EXTRA, dtype=np.float64) / 4
EPS = 1e-8
FLOORS = (1, 5, 10)
WIDTHS = (1, 7, 15)


def ranks(z, count=7):
    """The same left-to-right FP64 formula in fitting, selection and decoding."""
    p, j, m = np.asarray(z, dtype=np.float64)
    if count not in WIDTHS or p.ndim != 1 or not p.size:
        raise ValueError("invalid direction count or score vectors")
    f0 = (p + j) / 2
    return np.stack([f0, p, j, m][:count] + [a*p + b*j + c*m for a, b, c in W[4:count]])


def midpoint(high, low):
    mid = (high + low) * 0.5
    return np.where((low < mid) & (mid <= high), mid, high)


@dataclass(frozen=True)
class Ranking:
    order: np.ndarray
    cuts: np.ndarray  # all ties respected, including 0 and n for fitting

    def feasible(self, floor=5, lock=None):
        n = self.order.size
        k = self.cuts
        keep = (floor*n <= 100*k) & (100*k <= (100-floor)*n)
        if lock is not None:
            keep &= k == lock
        return k[keep]

    def threshold(self, values, k):
        return midpoint(values[self.order[k-1]], values[self.order[k]])


def ranking(values):
    if not np.isfinite(values).all():
        raise ValueError("nonfinite rank scores")
    order = np.argsort(-values, kind="stable")
    sorted_values = values[order]
    cuts = np.r_[0, np.flatnonzero(sorted_values[:-1] > sorted_values[1:]) + 1,
                 len(values)]
    return Ranking(order, cuts)


def changed(order, k, d0):
    both = np.r_[0, np.cumsum(d0[order], dtype=np.int64)]
    return k + int(d0.sum()) - 2*both[k]


def _project(values, order, k, d0, unchanged):
    """c.T @ values / n, rows are independent estimators. Only interior cuts."""
    work = np.take(values, order, axis=1)
    np.cumsum(work, axis=1, out=work)
    out = np.take(work, k-1, axis=1)
    base = np.ascontiguousarray(values[:, d0]).sum(axis=1)
    out -= base[:, None]
    # Constant signals cancel exactly for every fixed-count reordering.
    same = np.all(values == values[:, :1], axis=1)
    if same.any():
        out[same] = values[same, :1] * (k - int(d0.sum()))
    out[:, unchanged] = 0.0
    return out / len(d0)


def evaluate(rank, s, o, d0, r, r_sh, lock=False):
    """Supplies both the selector and the frozen diagnostic reconstruction."""
    k = rank.feasible(lock=int(d0.sum()) if lock else None)
    unchanged = changed(rank.order, k, d0) == 0
    gain = _project(np.atleast_2d(s), rank.order, k, d0, unchanged)
    e = _project(o[None, :], rank.order, k, d0, unchanged)[0]
    u = gain + np.minimum(0., (r_sh-r)*e)
    if len(gain) == 1:
        return k, gain[0], u[0], e
    return k, gain.mean(axis=0), u.mean(axis=0) - .5*u.std(axis=0, ddof=1), e


def prefix(rank_scores, s, o, d0, r, r_sh, lock=False):
    rank = ranking(np.asarray(rank_scores, dtype=np.float64))
    return (rank.order, *evaluate(rank, np.asarray(s, dtype=np.float64),
                                  np.asarray(o, dtype=np.float64),
                                  np.asarray(d0, dtype=bool), r, r_sh, lock))


def scan_grid(scores, rankings, signals, coverage, power_id, deltas, valid):
    """One sorted prefix per direction and estimator, shared by all 27 rules.

    Row order is (fit, rho, floor, deploy_W). Snapshots after directions
    1/7/15 reproduce the sequential epsilon comparisons, including ties.
    """
    b = len(signals)
    d0 = scores[0] >= 0
    k0 = int(d0.sum())
    shape = (b, 3, 3)
    best = dict(rank_ref=np.zeros(shape, np.int16), k=np.full(shape, k0, np.int32),
                U=np.zeros(shape), Ghat=np.zeros(shape), E=np.zeros(shape))
    result = {key: np.empty((*shape, 3), v.dtype) for key, v in best.items()}
    counts = np.zeros(3, np.int32)
    result["candidates"] = np.zeros((*shape, 3), np.int32)
    # Bound peak temporary storage independently of the number of grid rows.
    batch = 96
    for ref, rank in enumerate(rankings):
        k = rank.feasible(FLOORS[0])
        if k.size:
            unchanged = changed(rank.order, k, d0) == 0
            e = _project(coverage, rank.order, k, d0, unchanged)
            spans = []
            for q, floor in enumerate(FLOORS):
                lo = np.searchsorted(100*k, floor*len(d0))
                hi = np.searchsorted(100*k, (100-floor)*len(d0), side="right")
                if hi > lo:
                    counts[q] += hi - lo
                    spans.append((q, lo, hi))
            for start in range(0, b, batch):
                sl = slice(start, start+batch)
                gain = _project(signals[sl], rank.order, k, d0, unchanged)
                u = deltas[sl, :, None] * e[power_id[sl], None, :]
                np.minimum(0., u, out=u)
                u += gain[:, None, :]
                rows = np.arange(len(gain))[:, None]
                rho = np.arange(3)[None, :]
                for q, lo, hi in spans:
                    at = u[:, :, lo:hi].argmax(axis=2) + lo
                    score = u[rows, rho, at]
                    ix = (sl, slice(None), q)
                    better = (score > best["U"][ix] + EPS) & valid[sl, None]
                    if not better.any():
                        continue
                    for field, val in (("rank_ref", ref), ("k", k[at]), ("U", score),
                                       ("Ghat", gain[rows, at]),
                                       ("E", e[power_id[sl, None], at])):
                        np.copyto(best[field][ix], val, where=better, casting="same_kind")
        if ref+1 in WIDTHS:
            wi = WIDTHS.index(ref+1)
            for field, val in best.items():
                result[field][..., wi] = val
            result["candidates"][..., wi] = counts * valid[:, None, None]
    result = {name: a.ravel() for name, a in result.items()}
    result["estimated"] = np.repeat(valid, 27)
    result["fallback"] = np.where(result["estimated"], result["U"] == 0, 2).astype(np.uint8)
    chosen = result["fallback"] == 0
    tau = np.zeros(b*27)
    for ref, rank in enumerate(rankings):
        use = chosen & (result["rank_ref"] == ref)
        if use.any():
            tau[use] = rank.threshold(scores[ref], result["k"][use])
    result["threshold"] = tau
    return result
