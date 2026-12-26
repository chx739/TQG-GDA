"""FP64 V28 count search. This module has no class or dataset inputs."""

import numpy as np

from v27_scan import EPS, midpoint, ranking


class Head:
    """All deployable thresholds on a single ranking, indexed by positive count."""

    def __init__(self, z):
        self.rank = ranking(z)
        self.n = len(z)
        self.zero = int((z >= 0).sum())
        self.allowed = np.zeros(self.n + 1, bool)
        self.threshold = np.zeros(self.n + 1)
        k = self.rank.cuts[1:-1]
        self.allowed[k] = True
        desc = z[self.rank.order]
        tau = midpoint(desc[k-1], desc[k])
        self.threshold[k] = tau
        # Check the >= count once per distinct threshold, before grid reuse.
        if not np.array_equal(np.searchsorted(-desc, -tau, side="right"), k):
            raise ArithmeticError("threshold changed the requested count")

    def legal(self, k, floor=5):
        return self.allowed[k] & (floor*self.n <= 100*k) & (100*k <= (100-floor)*self.n)


def relative_prefix(rank, values, anchor):
    """Cumulative gains for all k, interpolating *both* k and the anchor.

    The final axis runs from 0 to n. Only strict boundaries can subsequently
    be used for deployment, even when this estimator is a different head.
    """
    n = len(rank.order)
    sums = np.empty((*values.shape[:-1], n+1), dtype=np.float64)
    sums[..., 0] = 0.
    np.cumsum(np.take(values, rank.order, axis=-1), axis=-1, out=sums[..., 1:])
    if len(rank.cuts) != n+1:
        inside = np.ones(n+1, dtype=bool)
        inside[rank.cuts] = False
        k = np.flatnonzero(inside)
        idx = np.searchsorted(rank.cuts, k)
        left, right = rank.cuts[idx-1], rank.cuts[idx]
        fraction = (k-left)/(right-left)
        sums[..., k] = sums[..., left] + fraction*(sums[..., right]-sums[..., left])
    return (sums - sums[..., anchor, None]) / n


def gains(head, anchor, local, coverage, endpoints):
    """Factor both scenario sums through their shared local and O prefixes.

    For each candidate k the two totals differ only by eta times the change
    in total O. Taking the minimum here is a batch-level operation.
    """
    local_gain = relative_prefix(head.rank, local, anchor)
    change = relative_prefix(head.rank, coverage, anchor)
    offset = np.minimum(endpoints[:, 0, None]*change, endpoints[:, 1, None]*change)
    return local_gain, offset


def scan(deploy, anchor, curves, discounts, valid, floors):
    """Return k[discount, endpoint pair, fit, floor]. -1 means zero-head fallback.

    Each call shares a single deployment order. All fits (including the fixed
    vector) and endpoint pairs are processed together. The ascending floors
    let the same workspace serve all three successively narrower cut sets.
    """
    base, offset = curves
    result = np.full((len(discounts), len(offset), len(base), len(floors)), -1, np.int32)
    cuts = deploy.rank.feasible(floors[0])
    if not cuts.size:
        return result
    spans = [(int(np.searchsorted(100*cuts, q*deploy.n)),
              int(np.searchsorted(100*cuts, (100-q)*deploy.n, side="right")),
              deploy.legal(anchor, q)) for q in floors]
    local = np.take(base, cuts, axis=1)
    other = np.take(offset, cuts, axis=1)
    for i, discount in enumerate(discounts):
        # Bounds the main temporary at 15 endpoint pairs x 217 fits x n.
        utility = other[:, None, :] + (discount*local)[None, :, :]
        for j, (lo, hi, anchor_legal) in enumerate(spans):
            if hi <= lo:
                break
            utility[..., :lo] = -np.inf
            utility[..., hi:] = -np.inf
            best = np.argmax(utility, axis=-1)
            gain = np.take_along_axis(utility, best[..., None], axis=-1)[..., 0]
            # cuts are ascending. argmax resolves an exact tie to the smallest k.
            k = np.where(gain > EPS, cuts[best], anchor if anchor_legal else -1)
            result[i, :, :, j] = np.where(valid, k, -1)
    return result
