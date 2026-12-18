"""Ordered, label-free partitions and a separate validation-only selector."""

from fractions import Fraction
import numpy as np
from scipy.stats import rankdata


def ids(graphs):
    x = np.array([g["id"] for g in graphs], dtype=np.int64)
    if len(np.unique(x)) != len(x):
        raise ValueError("duplicate graph id")
    return x


def holdout(graphs):
    edges = [g["edge_index"].shape[1] // 2 for g in graphs]
    order = np.lexsort((ids(graphs), edges))
    k = len(order) // 8
    cut = len(order) - k
    return np.sort(order[k:cut]), np.sort(order[:k]), np.sort(order[cut:])


def partitions(identity, info):
    n = len(identity)
    k = n // 4
    rng = np.random.Generator(np.random.PCG64(13001))
    queries = []
    for axis in (np.log1p(info["edges"]), info["zeta"], info["rho"]):
        order = np.lexsort((identity, rng.random(n), axis))
        queries.extend((order[:k], order[n - k :]))
    queries.extend(rng.permutation(n)[:k] for _ in range(2))
    result = []
    for q in queries:
        mask = np.zeros(n, dtype=bool)
        mask[q] = True
        result.append((np.flatnonzero(~mask), np.flatnonzero(mask)))
    return result


def episodes(graphs, depth):
    from ops13 import topology

    return partitions(ids(graphs), topology(graphs, depth))


def seeds(cfg, s, i, e, m, nested=False):
    if e not in range(9) or m not in range(4) or i not in range(3) or s not in range(4):
        raise ValueError("teacher coordinate")
    base = 13004 if e == 8 else 13003 if nested else 13002
    seq = np.random.SeedSequence([base, cfg["dataset_code"], s, i, e, m])
    return tuple(map(int, seq.generate_state(2, dtype=np.uint32)))


def labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or not np.isin(y, [0, 1]).all():
        raise ValueError("label coverage or encoding")
    return y.astype(np.int64)


def _measure(y, scores):
    p = np.asarray(scores, float)
    if p.shape != y.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid validation predictions")
    pos = int(y.sum())
    pairs = pos * (len(y) - pos)
    auc = float(100 * (rankdata(p) @ y - pos * (pos + 1) / 2) / pairs) if pairs else None
    acc = Fraction(100 * int(((p >= 0.5) == y).sum()), len(y))
    pc = p.clip(1e-6, 1 - 1e-6)
    nll = -np.where(y, np.log(pc), np.log1p(-pc)).mean()
    return acc, dict(ACC_pct=float(acc), AUC_pct=auc, NLL=float(nll))


def choose(accuracy, nll):
    best = max(accuracy.values())
    keep = [k for k, a in accuracy.items() if best - a <= Fraction(15, 100)]
    minimum = min(nll[k] for k in keep)
    tied = [k for k in keep if nll[k] - minimum <= 1e-12]
    chosen = "H09" if "H09" in tied else min(tied)
    return chosen, dict(
        best_ACC_pct=float(best),
        within_acc=sorted(keep),
        minimum_NLL=minimum,
        within_nll=sorted(tied),
    )


def select(cfg, plan, track, s, predictions, y_low, y_high, commitments):
    if len(predictions) != 3 or not isinstance(commitments, dict) or not commitments:
        raise ValueError("incomplete search evidence")
    identity = predictions[0]["ids"]
    for i, pred in enumerate(predictions):
        if (pred["dataset"], pred["track"], pred["source"], pred["seed"]) != (
            cfg["dataset"],
            track,
            s,
            i,
        ) or identity != pred["ids"]:
            raise ValueError("validation identity")
    for side in ("low", "high"):
        if side in commitments and not np.array_equal(commitments[side], identity[side]):
            raise ValueError("label shard and validation order differ")
    all_ids = identity["H"] + identity["low"] + identity["high"]
    n = len(all_ids)
    if len(set(all_ids)) != n or any(len(identity[k]) != n // 8 for k in ("low", "high")):
        raise ValueError("invalid partition")
    ys = [labels(y_low, n // 8), labels(y_high, n // 8)]
    lock = dict(
        dataset=cfg["dataset"],
        track=track,
        source=s,
        ids=identity,
        commitments=commitments,
        available=False,
        selected="H09",
        metrics={},
        means={},
        reason="empty_validation",
    )
    if n < 8:
        return lock
    if not all(p["available"] for p in predictions):
        lock["reason"] = "unavailable_inner_fit"
        return lock
    keys = {f"H{i:02}" for i in range(22)}
    if set(plan["search"]["candidates"]) != keys:
        raise ValueError("invalid candidate grid")
    accuracy, nll = {}, {}
    for key in sorted(keys):
        total, entries = Fraction(), []
        for i, pred in enumerate(predictions):
            if len(pred["scores"]) != 2:
                raise ValueError("validation sides")
            for j, side in enumerate(("low", "high")):
                scores = pred["scores"][j]
                if set(scores) != keys:
                    raise ValueError("missing candidate")
                acc, values = _measure(ys[j], scores[key])
                total += acc
                entries.append(dict(seed=i, side=side, **values))
        lock["metrics"][key] = entries
        accuracy[key] = total / 6
        nll[key] = sum(a["NLL"] for a in entries) / 6
        auc = [a["AUC_pct"] for a in entries]
        lock["means"][key] = dict(
            ACC_pct=float(total / 6), NLL=nll[key], AUC_pct=None if None in auc else sum(auc) / 6
        )
    lock["selected"], lock["selection"] = choose(accuracy, nll)
    lock.update(available=True, reason="ACC_then_NLL_then_H09_then_id")
    return lock
