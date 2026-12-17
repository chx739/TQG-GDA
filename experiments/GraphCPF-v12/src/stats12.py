"""Unit metrics and checks. All AUC keys use exact ties on the original scale."""
import numpy as np

from stats12_exact import percentages

KEYS = tuple(("Strong WL WL_Fusion Ensemble Descriptor_LR Descriptor_Fusion Direct "
              "AnswerDirect BiasOnly GraphOnly AnswerOnly FrozenFeature SelfExcluded "
              "DualScale Wrong1 Wrong2 Full").split())
METHODS = KEYS + ("WrongAvg",)
METRICS = ("ACC_pct", "AUC_pct", "within_bin_AUC_pct", "raw_MSE")
PAIRS = ([("Full", k) for k in METHODS if k != "Full"] +
         [(k, "Strong") for k in METHODS if k not in ("Full", "Strong")] +
         [("Direct", "AnswerDirect")])
BUCKET_KEYS = ("Strong", "BiasOnly", "GraphOnly", "Full", "DualScale")
FITS = ("Full", "DualScale", "AnswerOnly", "FrozenFeature")
TOL = 1e-10
EPS = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ranks(x):
    _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[idx]


def auc(y, x):
    """Mann-Whitney rank sum checked against an independent ascending scan."""
    npos = int(y.sum())
    pairs = npos * (len(y) - npos)
    if not pairs:
        return dict(pairs=0, wins=0, wins2=0, pct=None, error=None, reason="no_positive_negative_pairs")
    # Tied ranks are half integers. Sum doubled ranks as Python integers.
    wins2 = sum(map(int, 2*ranks(x)[y == 1])) - npos * (npos + 1)
    order = np.argsort(x, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(x[order]) != 0) + 1]
    pos = np.add.reduceat(y[order].astype(np.int64), starts)
    neg = np.diff(np.r_[starts, len(y)]) - pos
    counted2 = sum(int(a) * (2*int(b)-int(c)) for a, b, c in zip(pos, np.cumsum(neg), neg))
    error = 50 * abs(wins2 - counted2) / pairs
    require(wins2 == counted2 and error < TOL, "AUC mismatch")
    return dict(pairs=pairs, wins=wins2/2, wins2=wins2, pct=50 * wins2 / pairs, error=error)


def changes(y, p, x):
    pred = x >= .5
    old_ok = (p >= .5) == y
    ok = pred == y
    fixed = int((ok & ~old_ok).sum())
    broken = int((~ok & old_ok).sum())
    n = len(y)
    acc = 100 * int(ok.sum()) / n
    error = abs(acc - 100 * old_ok.mean() - 100 * (fixed - broken) / n)
    require(error < TOL, "ACC correction identity")
    return dict(n=n, ACC_pct=acc, acc_error=error, fixed=fixed, broken=broken,
                net=fixed - broken, net_rate=(fixed - broken) / n,
                positive_rate=pred.mean(), truth_rate=y.mean(),
                fp=(pred & (y == 0)).sum(), fn=(~pred & (y == 1)).sum())


def score_diagnostics(scores):
    p = np.asarray(scores["Strong"])
    result = {}
    for k in KEYS:
        x = np.asarray(scores[k])
        result[k] = dict(min=x.min(), max=x.max(), outside=((x < 0) | (x > 1)).mean(),
                         positive_rate=(x >= .5).mean(), mean_diff=(x-p).mean(),
                         mean_abs_diff=abs(x-p).mean(), flip_rate=((x >= .5) != (p >= .5)).mean())
    d = abs(np.asarray(scores["Full"]) - scores["SelfExcluded"])
    result["self_difference"] = dict(mean_abs=d.mean(), p90_abs=np.quantile(d, .9))
    return result


def auxiliary(A, P0, families, b):
    out = []
    for a, p, f, size in zip(np.asarray(A).T, np.asarray(P0).T, families, b, strict=True):
        err = a - p
        out.append(dict(family=f, b=size, positive_rate=a.mean(), single_class=a.min() == a.max(),
                        ACC_pct=100 * ((p >= .5) == a).mean(), AUC_pct=auc(a, p)["pct"],
                        raw_MSE=np.mean(err**2), residual_mean=err.mean(), residual_std=err.std()))
    return out


def measure(y, p, x, edges, bins, key):
    # A constant shift may merge neighbors or split ties due to evaluation order.
    order = np.argsort(key, kind="stable")
    split = np.diff(key[order]) == 0
    actual = np.diff(x[order])
    changed = int(np.sum(np.where(split, actual != 0, actual <= 0)))
    if key is not x:
        require(np.ptp(x - key) < TOL, "nonconstant score shift")
    ranked = auc(y, key)
    direct = auc(y, x) if changed else ranked
    buckets = []
    for ix in bins:
        a = auc(y[ix], key[ix])
        row = changes(y[ix], p[ix], x[ix]) if ix.size else dict(n=0, reason="empty_bin")
        row.update(auc=a, edges=[edges[ix].min(), edges[ix].max()] if ix.size else None)
        if changed:
            row["raw_auc"] = auc(y[ix], x[ix])
        buckets.append(row)
    pairs = sum(b["auc"]["pairs"] for b in buckets)
    within_wins2 = sum(b["auc"]["wins2"] for b in buckets)
    within = 50 * within_wins2 / pairs if pairs else None
    metrics = changes(y, p, x)
    below, above = x[x < .5], x[x > .5]
    metrics.update(AUC_pct=ranked["pct"], within_bin_AUC_pct=within, raw_MSE=np.mean((y-x)**2),
                   within_pairs=pairs, within_wins2=within_wins2, auc=ranked, nearest_below=below.max() if below.size else None,
                   nearest_above=above.min() if above.size else None, ties_at_threshold=(x == .5).sum(),
                   up=((p < .5) & (x >= .5)).sum(), down=((p >= .5) & (x < .5)).sum())
    if not pairs:
        metrics["within_reason"] = "no_within_bin_pairs"
    if key is not x:
        raw = 100 * sum(b.get("raw_auc", b["auc"])["wins"] for b in buckets) / pairs if pairs else None
        metrics["translation"] = dict(
            changed_neighbors=changed, reason="floating_point_ties" if changed else None,
            direct_auc=direct, direct_minus_ranked=direct["pct"]-ranked["pct"] if ranked["pairs"] else None,
            direct_within=raw, direct_within_minus_ranked=raw-within if pairs else None)
    return metrics, buckets


def metrics_for_unit(y, ids, edges, scores):
    require(set(scores) == set(KEYS), "17 keys required")
    scores = {k: np.asarray(scores[k]) for k in KEYS}
    for x in scores.values():
        require(x.shape == y.shape and x.dtype == np.float64 and np.isfinite(x).all(), "FP64 scores")
    p = scores["Strong"]
    bins = np.array_split(np.lexsort((ids, edges)), 3)
    metrics, bins_out = {}, {}
    for name, x in scores.items():
        anchor = {"BiasOnly": "Strong", "Full": "GraphOnly"}.get(name, name)
        metrics[name], rows = measure(y, p, x, edges, bins, scores[anchor])
        bins_out[name] = rows
    avg = {m: float(v) if v == v else None
           for m, v in zip(METRICS[:3], percentages(metrics)["WrongAvg"])}
    avg["raw_MSE"] = (metrics["Wrong1"]["raw_MSE"] + metrics["Wrong2"]["raw_MSE"])/2
    metrics["WrongAvg"] = avg
    return metrics, bins_out
