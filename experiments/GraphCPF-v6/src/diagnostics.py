"""Summaries shipped with blind predictions and metrics computed after sealing."""
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

from transport import pair_key

H_BINS = (0., .1, .3, .5, .9)


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return dict(n=0, mean=None, median=None, p90=None, maximum=None)
    return dict(n=len(finite), mean=float(finite.mean()), median=float(np.median(finite)),
                p90=float(np.quantile(finite, .9)), maximum=float(finite.max()))


def network_summary(geometry, quality, sizes):
    result = {}
    nt = len(geometry.target)
    for name, rows, keys in (("ts", geometry.ts, geometry.source), ("tt", geometry.tt, geometry.target)):
        distance, q, affinity, mass, ratio, capacity, size_ratio = [], [], [], [], [], [], []
        degrees = np.zeros(nt, dtype=int)
        zeros = 0
        for t, j, d in rows:
            left, right = int(geometry.target[t]), int(keys[j])
            data = quality[pair_key(left, right)]
            distance.append(d)
            q.append(data.quality)
            affinity.append(data.quality * np.exp(-d))
            mass.append(data.mass)
            ratio.append(data.quality / data.mass if data.mass > 0 else np.nan)
            capacity.append(data.type_capacity)
            if sizes[left] and sizes[right]:
                size_ratio.append(abs(np.log(sizes[left] / sizes[right])))
            else:
                zeros += 1
                size_ratio.append(np.nan)
            if affinity[-1] > 0:
                degrees[t] += 1
                if name == "tt":
                    degrees[j] += 1
        mask = np.isfinite(size_ratio)
        x, y = np.asarray(q)[mask], np.asarray(size_ratio)[mask]
        corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and x.std() > 0 and y.std() > 0 else None
        result[name] = {k: stats(v) for k, v in {"distance": distance, "quality": q, "affinity": affinity,
                                                "transport_mass": mass, "quality_per_mass": ratio,
                                                "type_capacity": capacity, "degrees": degrees,
                                                "unused_capacity": np.asarray(capacity) - mass}.items()}
        result[name].update(candidates=len(rows), zero_edge_pairs=zeros, size_correlation=corr, correlation_n=len(x))
    result["tt"]["mutual_rate"] = 2 * len(geometry.tt) / geometry.tt_directed_count if geometry.tt_directed_count else None
    return result


def ratio(num, denom):
    numerator, denominator = np.broadcast_arrays(num, denom)
    out = np.full(denominator.shape, np.nan, dtype=np.float64)
    return np.divide(numerator, denominator, out=out, where=denominator > 0, dtype=np.float64)


def support_summary(solved, base, final):
    full, ordinary = solved["V6"], solved["G-context"]
    fields = {"S": full.source_mass, "T": full.target_mass, "h": full.h, "h1": full.one_h,
              "indirect": full.h - full.one_h, "indirect_share": ratio(full.h - full.one_h, full.h),
              "h_g": ordinary.h, "source_vote": ratio(full.z, full.h), "effective_sources": full.effective,
              "delta_p": final - base}
    out = {key: stats(values) for key, values in fields.items()}
    out["h_buckets"] = {name: {key: stats(values[mask]) for key, values in fields.items()}
                        for name, mask in h_buckets(full.h).items()}
    out["no_path_rate"] = float((~full.reachable).mean())
    out["flips"] = int(((base > .5) != (final > .5)).sum())
    out["solver"] = {name: {"residual": val.residual.tolist(), "iterations": val.iterations}
                     for name, val in solved.items()}
    return out


def h_buckets(h):
    result = {"zero_support": h == 0}
    for i, (lo, hi) in enumerate(zip(H_BINS, H_BINS[1:])):
        result[f"h{i}"] = (h > 0) & (h >= lo) & ((h < hi) if hi < .9 else (h <= hi + 1e-9))
    return result


def metrics(prob, y, *, margin=None):
    if not len(y):
        return dict(n=0, n_positive=0, acc=None, auc=None, nll=None, brier=None, ece=None)
    threshold = prob > .5 if margin is None else margin > 0
    ranked = prob if margin is None else margin
    positive = y == 1
    pos, neg = int(positive.sum()), int((~positive).sum())
    auc = (rankdata(ranked)[positive].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else None
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    loss = (-np.where(positive, np.log(p), np.log1p(-p)) if margin is None else
            np.logaddexp(0., np.where(positive, -margin, margin)))
    k = np.clip(np.floor(10 * prob).astype(int), 0, 9)
    ece = sum(abs(float(np.sum(y[k == bin_id] - prob[k == bin_id]))) for bin_id in range(10)) / len(y)
    return dict(n=len(y), n_positive=pos, acc=float(100 * (threshold == y).mean()),
                auc=None if auc is None else float(auc * 100), nll=float(loss.mean()),
                brier=float(np.square(prob - y).mean()), ece=ece)


def effects(base, final, label):
    a, b = base > .5, final > .5
    before, after = a == label, b == label
    corrected, broken = int((~before & after).sum()), int((before & ~after).sum())
    return dict(n=len(label), corrected=corrected, broken=broken, net=corrected-broken,
                base_false_positive=int((a & (label == 0)).sum()),
                base_false_negative=int((~a & (label == 1)).sum()),
                base_positive_rate=float(a.mean()) if len(label) else None,
                false_positive=int((b & (label == 0)).sum()), false_negative=int((~b & (label == 1)).sum()),
                positive_rate=float(b.mean()) if len(label) else None)


def homophily(matrix, source, target):
    edges = matrix.tocoo(copy=False)
    keep = edges.data > 0
    if not np.any(keep):
        return dict(weighted=None, row_equal=None, coverage=0., random=None, arcs=0)
    row, col, weight = edges.row[keep], edges.col[keep], edges.data[keep]
    hits = target[row] == source[col]
    total = np.bincount(row, weights=weight, minlength=len(target))
    consistent = np.bincount(row, weights=weight * hits, minlength=len(target))
    rate = ratio(consistent, total)
    p, q = np.average(target[row], weights=weight), np.average(source[col], weights=weight)
    return dict(weighted=float(consistent.sum() / total.sum()), row_equal=float(np.nanmean(rate)),
                coverage=float((total > 0).mean()), random=float(p * q + (1-p) * (1-q)), arcs=len(weight))


def score_diagnostics(payload, target_labels, source_labels, networks):
    p = np.asarray(payload["prob"]["C"])
    f = np.asarray(payload["prob"]["V6"])
    margin = np.asarray(payload["margin"]["C"])
    h, z = map(np.asarray, (payload["h"], payload["z"]))
    sizes, ids = np.asarray(payload["sizes"]), np.asarray(payload["ids"])
    bins = h_buckets(h)
    bins.update(near_threshold=np.abs(margin) <= .5, high_confidence=np.maximum(p, 1. - p) >= .9)
    bins.update(away_from_threshold=~bins["near_threshold"], lower_confidence=~bins["high_confidence"])
    for j, take in enumerate(np.array_split(np.lexsort((ids, sizes)), 3)):
        bins[f"size_{j}"] = np.isin(np.arange(len(p)), take)
    result = {"slices": {name: effects(p[mask], f[mask], target_labels[mask]) for name, mask in bins.items()}}
    damp = np.asarray(payload["prob"]["Damp"])
    result["damp_slices"] = {name: effects(p[mask], damp[mask], target_labels[mask]) for name, mask in bins.items()}
    result["homophily"] = {
        name: {"TS": homophily(ts, source_labels, target_labels),
               "TT": homophily(tt, target_labels, target_labels)}
        for name, (ts, tt) in networks.items() if name in ("V6", "G-context")}
    mask = h > 0
    result["source_vote"] = {"vote": metrics(z[mask] / h[mask], target_labels[mask]),
                             "base": metrics(p[mask], target_labels[mask])}
    base_logits, final_logits = (logit(np.clip(a, 1e-12, 1 - 1e-12)) for a in (p, f))
    delta = final_logits - base_logits
    b = delta.mean()
    energy = np.square(delta).mean()
    result["shift"] = {"offset": float(b), "energy_fraction": float(b*b / energy) if energy else None,
                       "base": metrics(p, target_labels),
                       "offset_only": metrics(expit(base_logits + b), target_labels),
                       "without_offset": metrics(expit(final_logits - b), target_labels),
                       "full": metrics(f, target_labels)}
    return result
