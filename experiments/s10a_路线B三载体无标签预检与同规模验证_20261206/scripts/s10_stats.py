"""Label-free rank bounds and label-authorized size-conditioned statistics."""
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def rank_gain_bounds(old, new, k=None):
    old, new = np.asarray(old), np.asarray(new)
    if old.ndim != 1 or old.shape != new.shape or not np.isfinite([old, new]).all():
        raise ValueError('Rank bounds require finite aligned vectors')
    n = len(old)
    if n < 2:
        return None
    d = np.sort(rankdata(new) - rankdata(old))
    ks = np.arange(1, n, dtype=np.int64)
    denom = ks * (n - ks)
    lower, upper = np.cumsum(d)[:-1] / denom, np.cumsum(d[::-1])[:-1] / denom
    if k is None:
        return lower, upper
    if not 1 <= k < n or int(k) != k:
        raise ValueError('Both classes must be represented')
    return float(lower[int(k) - 1]), float(upper[int(k) - 1])


def bounds_report(old, new, priors):
    bounds = rank_gain_bounds(old, new)
    if bounds is None:
        return None
    l, u = bounds
    n = len(old)
    scenarios = {}
    for p in priors:
        k = int(np.clip(np.floor(n * p + .5), 1, n - 1))
        scenarios[str(p)] = dict(k=k, lower=float(l[k-1]), upper=float(u[k-1]))
    return dict(all_lower=float(l.min()), all_upper=float(u.max()), scenarios=scenarios)


def q5(ids, sizes):
    return np.array_split(np.lexsort((ids, sizes)), 5)[-1]


def halves(n, rng):
    return tuple(np.sort(rows) for rows in np.array_split(rng.permutation(n), 2))


def independent_pairs(n, limit, rng):
    if n * n <= limit:
        return np.repeat(np.arange(n), n), np.tile(np.arange(n), n)
    return tuple(rng.integers(0, n, size=(2, limit)))


def same_size_pairs(sizes, limit, rng):
    order = np.argsort(sizes, kind='stable')
    groups = np.split(order, 1 + np.flatnonzero(np.diff(sizes[order])))
    widths = np.array([len(g) * (len(g)-1) // 2 for g in groups])
    total = int(widths.sum())
    if not total:
        return np.empty((2, 0), dtype=int)
    chosen = rng.choice(total, min(total, limit), replace=False)
    result = np.empty((2, len(chosen)), dtype=int)
    stops = np.r_[0, np.cumsum(widths)]
    for idx in np.unique(np.searchsorted(stops[1:], chosen, side='right')):
        group = groups[idx]
        use = (chosen >= stops[idx]) & (chosen < stops[idx+1])
        loc = chosen[use] - stops[idx]
        lengths = np.arange(len(group)-1, 0, -1, dtype=np.int64)
        bounds = np.r_[0, np.cumsum(lengths)]
        left = np.searchsorted(bounds[1:], loc, side='right')
        result[:, use] = np.array([group[left], group[left + 1 + loc - bounds[left]]])
    return result


def reorder(old, new, pairs):
    i, j = pairs
    return float(np.mean(np.sign(old[i] - old[j]) != np.sign(new[i] - new[j]))) if len(i) else None


def spearman(a, b):
    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.ptp(a) and np.ptp(b) else None


def auc(y, s):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(y) and y.min() < y.max() else None


class PairAUC:
    """Tied-score rank blocks with prefix scans over admissible size pairs.

    Counts are linear in graph count and admissible size pairs. Multiplicities
    let bootstrap draws reuse the rank order and score-tie boundaries.
    """
    def __init__(self, y, sizes, score, radius):
        self.y = np.asarray(y).astype(bool)
        self.pos = np.flatnonzero(self.y)
        self.neg = np.flatnonzero(~self.y)
        self.comparisons = []
        pos_sizes = {v: self.pos[idx] for v, idx in size_groups(sizes[self.pos])}
        neg_sizes = {v: self.neg[idx] for v, idx in size_groups(sizes[self.neg])}
        for v, p in pos_sizes.items():
            choices = range(v-radius, v+radius+1) if radius is not None else neg_sizes.keys()
            candidates = [neg_sizes[u] for u in choices if u in neg_sizes]
            if not candidates:
                continue
            n = np.concatenate(candidates)
            n = n[np.argsort(score[n], kind='stable')]
            l, r = (np.searchsorted(score[n], score[p], side=side) for side in ('left', 'right'))
            self.comparisons.append((p, n, l, r))

    def counts(self, w):
        many = w.ndim == 2
        weights = w if many else w[None, :]
        positive = np.zeros(len(weights), dtype=np.int64)
        den = np.zeros_like(positive)
        credit = np.zeros_like(positive, dtype=float)
        for p, n, left, right in self.comparisons:
            pw, nw = weights[:, p], weights[:, n]
            cum = np.pad(np.cumsum(nw, axis=1, dtype=np.int64), ((0, 0), (1, 0)))
            viable = cum[:, -1] > 0
            positive += viable * pw.sum(axis=1)
            den += pw.sum(axis=1) * cum[:, -1]
            credit += np.sum(pw * (cum[:, left] + cum[:, right]), axis=1) / 2
        return positive, den, credit

    def score(self):
        npos, pairs, credit = (z[0] for z in self.counts(np.ones(len(self.y), dtype=np.int64)))
        total = len(self.pos) * len(self.neg)
        return dict(auc=float(credit / pairs) if pairs else None, pairs=int(pairs), positives=int(npos),
                    coverage=float(pairs / total) if total else None)


def size_groups(sizes):
    order = np.argsort(sizes, kind='stable')
    for g in np.split(order, np.flatnonzero(np.diff(sizes[order])) + 1):
        if len(g):
            yield int(sizes[g[0]]), g


def metrics(y, sizes, score, raw_logit, natural, budget, ids, secondary=None):
    from sklearn.metrics import average_precision_score

    if not len(y):
        return {k: None for k in ('auc','ap','nll','brier','natural_acc','equal_acc','positive_rate')} | {
            k: dict(auc=None, coverage=None, pairs=0, positives=0) for k in ('same_v', 'near_v')}
    if isinstance(budget, (int, np.integer)):
        calls = np.zeros(len(y), dtype=int)
        tie_keys = (ids,) if secondary is None else (ids, -secondary)
        calls[np.lexsort((*tie_keys, -score))[:budget]] = 1
    else:
        calls = score >= budget
    two = y.min() < y.max()
    return dict(auc=auc(y, score), ap=float(average_precision_score(y, score)) if two else None,
                nll=float(np.logaddexp(0, np.where(y > 0, -raw_logit, raw_logit)).mean())
                if raw_logit is not None else None,
                brier=float(np.mean((expit(raw_logit) - y) ** 2)) if raw_logit is not None else None,
                natural_acc=float(np.mean(natural == y)),
                equal_acc=float(np.mean(calls == y)), positive_rate=float(y.mean()),
                same_v=PairAUC(y, sizes, score, 0).score(), near_v=PairAUC(y, sizes, score, 2).score())


def bootstrap_weights(n, replicates, rng):
    return np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(replicates)],
                    dtype=np.int32)


def bootstrap_delta(y, sizes, a, s, weight, radius):
    # Radius=None requires one pooled bucket, independent of size.
    if radius is None:
        sizes, radius = np.zeros_like(sizes), 0
    _, den, ca = PairAUC(y, sizes, a, radius).counts(weight)
    _, other, cs = PairAUC(y, sizes, s, radius).counts(weight)
    if not np.array_equal(den, other):
        raise ValueError('Paired bootstrap denominators differ')
    return np.divide(ca-cs, den, where=den > 0, out=np.full(len(den), np.nan))


def sampled_ap(y,score,w):
    order = np.argsort(-score,kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
    called = np.cumsum(w[:,order],axis=1)[:,ends]
    tp = np.cumsum(w[:,order] * y[order],axis=1)[:,ends]
    precision = np.divide(tp,called,out=np.zeros_like(tp,dtype=float),where=called>0)
    area = np.sum(np.diff(tp,axis=1,prepend=0)*precision,axis=1)
    both = (tp[:,-1]>0)&(tp[:,-1]<called[:,-1])
    return np.divide(area,tp[:,-1],out=np.full(len(w),np.nan),where=both)


def sampled_budget_accuracy(y,score,w,ids,budget,secondary):
    tie = (ids,) if secondary is None else (ids,-secondary)
    order = np.lexsort((*tie,-score))
    weights = w[:,order]
    previously = np.cumsum(weights,axis=1)-weights
    predicted = np.clip(budget[:,None]-previously,0,weights)
    correct = np.where(y[order]>0,predicted,weights-predicted)
    return correct.sum(axis=1) / w.sum(axis=1)


def interval(draws):
    valid = np.asarray(draws)
    valid = valid[np.isfinite(valid)]
    return dict(low=float(np.quantile(valid, .025)) if len(valid) else None,
                high=float(np.quantile(valid, .975)) if len(valid) else None, valid=len(valid))
