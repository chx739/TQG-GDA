"""Paired graph classification metrics. No filesystem dependencies."""
from fractions import Fraction
import numpy as np

METRICS = ("ACC_pct", "AUC_pct", "within_bin_AUC_pct", "NLL", "Brier")
DIRECTIONS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
UNITS = tuple((s, t, i) for s, t in DIRECTIONS for i in range(3))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def direction(dataset, s, t):
    return f"{dataset[0]}{s}->{dataset[0]}{t}"


def bce(y, x):
    p = x.clip(1e-6, 1-1e-6)
    return np.where(y == 1, -np.log(p), -np.log1p(-p))


def auc(y, x):
    """Count strict wins twice, ties once, by two binary searches per positive."""
    pos = x[y == 1]
    neg = np.sort(x[y == 0])
    pairs = len(pos) * len(neg)
    wins2 = int(neg.searchsorted(pos).sum() + neg.searchsorted(pos, 'right').sum())
    return dict(pairs=pairs, wins2=wins2, pct=50*wins2/pairs if pairs else None,
                reason=None if pairs else "no_positive_negative_pairs")


def measure(y, base, x, rank, pred, bins):
    n = len(y)
    if not n:
        return dict(n=0, reason="empty_bin", **dict.fromkeys(METRICS))
    before = (base >= .5) == y
    after = pred == y
    fixed = int((after & ~before).sum())
    broken = int((before & ~after).sum())
    correct = int(after.sum())
    require(correct == int(before.sum()) + fixed - broken, "ACC correction identity")
    a = auc(y, rank)
    parts = [auc(y[ix], rank[ix]) for ix in bins]
    pairs = sum(r["pairs"] for r in parts)
    wins2 = sum(r["wins2"] for r in parts)
    return dict(n=n, correct=correct, fixed=fixed, broken=broken, net=fixed-broken,
                fp=int((pred & ~after).sum()), fn=int((~pred & ~after).sum()),
                positive_rate=pred.mean(), truth_rate=y.mean(),
                outside=((x < 0) | (x > 1)).mean(),
                nll_clipped=((x < 1e-6) | (x > 1-1e-6)).mean(),
                ACC_pct=100*correct/n, AUC_pct=a["pct"], auc=a,
                within_pairs=pairs, within_wins2=wins2,
                within_bin_AUC_pct=50*wins2/pairs if pairs else None,
                within_reason=None if pairs else "no_within_bin_pairs",
                NLL=bce(y, x).mean(), Brier=((x.clip(0, 1)-y)**2).mean())


def score_unit(y, ids, edges, scores):
    """Keep the original ranking and move the threshold for translated arms."""
    base = scores["E4"]
    shift = (scores["Full"] - base).mean()
    order = np.lexsort((ids, edges))
    bins = np.array_split(order, 3)
    near = np.abs(base - .5) <= .1
    subsets = dict(zip(("small", "mid", "large"), bins))
    subsets.update(near=order[near[order]], rest=order[~near[order]])
    groups = {k: {} for k in subsets}
    methods = {}
    for key, x in scores.items():
        rank, threshold = x, .5
        if key in ("BiasOnly", "Centered"):
            rank, d = (base, shift) if key == "BiasOnly" else (scores["Full"], -shift)
            require(np.array_equal(x, rank+d), "incorrect translation")
            threshold -= d
        pred = rank >= threshold
        row = methods[key] = measure(y, base, x, rank, pred, bins)
        if rank is not x:
            row.update(rank_threshold=threshold, threshold_changes=int((pred != (x >= .5)).sum()))
        if key in ("E4", "Full", "BiasOnly", "Centered", "Single", "DomainPassive", "Tuned"):
            for label, ix in subsets.items():
                # Restrict the original size bins also within the threshold groups.
                parts = ([np.arange(len(ix))] if label in ("small", "mid", "large") else
                         [np.flatnonzero(np.isin(ix, z)) for z in bins])
                groups[label][key] = measure(y[ix], base[ix], x[ix], rank[ix], pred[ix], parts)
    methods["WrongAvg"] = {
        m: None if methods["Wrong1"][m] is None else
        (methods["Wrong1"][m]+methods["Wrong2"][m])/2 for m in METRICS}
    return methods, groups


def percentages(methods):
    out = {}
    for k, row in methods.items():
        if k == "WrongAvg":
            continue
        a, b = row["auc"], row["within_pairs"]
        out[k] = (Fraction(100*row["correct"], row["n"]),
                  Fraction(50*a["wins2"], a["pairs"]) if a["pairs"] else np.nan,
                  Fraction(50*row["within_wins2"], b) if b else np.nan)
    out["WrongAvg"] = tuple((a+b)/2 for a, b in zip(out["Wrong1"], out["Wrong2"]))
    return out


def oracle(rows, graph_correct):
    """Nested post hoc ACC only. Use integer grid indices for radius ties."""
    keys = sorted((f"G{i}{j}" for i in range(5) for j in range(5)),
                  key=lambda k: ((int(k[1])-2)**2+(int(k[2])-2)**2, k))
    def rates(row):
        def acc(k):
            r = row["methods"]["E4" if k == "G22" else k]
            return Fraction(100*r["correct"], r["n"])
        return [acc(k) for k in keys]
    grid = np.array([rates(r) for r in rows], dtype=object)
    out = {}
    last = None
    for level, groups in (("global", 1), ("source", 4), ("direction", 12), ("unit", 36), ("graph", None)):
        if groups:
            means = grid.reshape(groups, -1, 25).mean(axis=1)
            acc = sum(means.max(axis=1))/groups
            choices = [keys[j] for j in means.argmax(axis=1)]
        else:
            choices = None
            acc = sum(Fraction(100*int(c), r["methods"]["E4"]["n"])
                      for c, r in zip(graph_correct, rows, strict=True))/36
        require(last is None or acc >= last, "nonmonotone oracle")
        out[level] = dict(ACC_pct=float(acc), exact=str(acc), choices=choices,
                          increment=None if last is None else float(acc-last))
        last = acc
    return out
