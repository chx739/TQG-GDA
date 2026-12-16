"""GraphCPF-v10 score-time statistics. No filesystem access."""

from itertools import permutations

import numpy as np


DIRECTIONS = tuple(permutations(range(4), 2))
METRICS = ("ACC", "AUC", "NLL")
CONTROLS = ("TargetOnly", "DualSource", "Supervised")


def strata(prefix):
    return {
        "macro": list(range(12)),
        "up": [i for i, (s, t) in enumerate(DIRECTIONS) if s > t],
        "down": [i for i, (s, t) in enumerate(DIRECTIONS) if s < t],
        **{f"source{k}": [i for i, (s, _) in enumerate(DIRECTIONS) if s == k] for k in range(4)},
        **{f"{prefix}{s}->{prefix}{t}": [i] for i, (s, t) in enumerate(DIRECTIONS)},
    }


def metrics(y, m):
    """Average ranks with 1-based ranks, including exact margin ties."""
    pos = int(y.sum())
    auc = None
    if 0 < pos < len(y):
        _, index, counts = np.unique(m, return_inverse=True, return_counts=True)
        ranks = counts.cumsum() - (counts - 1) / 2
        wins = ranks[index][y == 1].sum() - pos * (pos + 1) / 2
        auc = 100 * wins / (pos * (len(y) - pos))
    return dict(
        ACC=100 * int(((m > 0) == y).sum()) / len(y),
        AUC=auc,
        NLL=np.logaddexp(0, np.where(y == 1, -m, m)).mean(),
    )


def errors(y, margins, ids, edges):
    groups = np.array_split(np.lexsort((ids, edges)), 3)
    result = {}
    for key, ix in zip(("all", "small", "medium", "large"), [np.arange(len(y)), *groups]):
        if not len(ix):
            result[key] = {"n": 0}
            continue
        labels = y[ix]
        scores = {a: metrics(labels, margins[a][ix]) for a in ("Full", *CONTROLS)}
        pred = {a: margins[a][ix] > 0 for a in scores}
        good = pred["Full"] == labels
        changes = {}
        for a in CONTROLS:
            other = pred[a] == labels
            fixed = int((good & ~other).sum())
            broken = int((~good & other).sum())
            changes[a] = dict(
                fixed=fixed, broken=broken, net=fixed - broken, delta_pp=100 * (fixed - broken) / len(ix)
            )
        result[key] = dict(
            n=len(ix),
            true_pct=100 * labels.mean(),
            pred_pct={a: 100 * p.mean() for a, p in pred.items()},
            scores=scores,
            changes=changes,
        )
    return result


def score_units(ds, rows, labels, names):
    """Validate the complete Cartesian product before doing any scoring."""
    prefix = ds["domain_prefix"]
    expected = {(s, t, i) for s, t in DIRECTIONS for i in range(3)}
    domains, ordered = {}, {}
    for row in rows:
        s, t, i = key = row["s"], row["t"], row["seed"]
        if key not in expected or row["unit"] != f"{i}-{prefix}{s}-{prefix}{t}":
            raise ValueError("unexpected unit")
        expected.remove(key)
        ids, edges = row["ids"], row["edges"]
        if (
            not len(ids)
            or len(set(ids)) != len(ids)
            or len(edges) != len(ids)
            or any(type(v) is not int or v < 0 for seq in (ids, edges) for v in seq)
            or domains.setdefault(t, (ids, edges)) != (ids, edges)
        ):
            raise ValueError("invalid target layout")
        if set(row["margin"]) != set(names):
            raise ValueError("incomplete prediction keys")
        ordered[key] = row
    if expected:
        raise ValueError("incomplete units")
    ids = [v for seq, _ in domains.values() for v in seq]
    if (
        len(set(ids)) != len(ids)
        or set(ids) != set(labels)
        or any(v not in (0, 1) for v in labels.values())
    ):
        raise ValueError("invalid label coverage")
    units, mistakes = {}, {}
    for key in sorted(ordered):
        row = ordered[key]
        unit = row["unit"]
        y = np.array([labels[g] for g in row["ids"]])
        margins = {a: np.asarray(row["margin"][a], dtype=np.float64) for a in names}
        if any(m.shape != y.shape or not np.isfinite(m).all() for m in margins.values()):
            raise ValueError("invalid margin")
        units[unit] = dict(
            s=row["s"],
            t=row["t"],
            seed=row["seed"],
            n=len(y),
            scores={a: metrics(y, m) for a, m in margins.items()},
        )
        mistakes[unit] = errors(y, margins, row["ids"], row["edges"])
    return units, mistakes, [len(domains[t][0]) for t in range(4)]


def wtl(x, tie):
    x = x[np.isfinite(x)]
    return [int((x > tie).sum()), int((np.abs(x) <= tie).sum()), int((x < -tie).sum())]


def summarize(values, groups, stat):
    """[direction, seed, series, metric]. Missing AUC depends only on target."""
    draws = np.random.default_rng(stat["seed"]).integers(3, size=tuple(stat["shape"]))
    directions = values.mean(axis=1)
    boot = np.stack([values[j][draws[s]].mean(axis=1) for j, (s, _) in enumerate(DIRECTIONS)])
    result = [{} for _ in range(values.shape[2])]
    for metric_id, metric in enumerate(METRICS):
        valid = np.isfinite(directions[:, 0, metric_id])
        sign = -1 if metric == "NLL" else 1
        for name, indices in groups.items():
            ix = [j for j in indices if valid[j]]
            if not ix:
                for series in result:
                    series.setdefault(metric, {})[name] = dict(
                        mean=None,
                        ci=None,
                        seeds=[None] * 3,
                        valid=0,
                        valid_units=0,
                        directions=[0] * 3,
                        units=[0] * 3,
                    )
                continue
            ds = directions[ix, :, metric_id]
            us = values[ix, :, :, metric_id]
            means = ds.mean(axis=0)
            seed_means = us.mean(axis=0)
            interval = np.quantile(
                boot[ix, :, :, metric_id].mean(axis=0), stat["quantiles"], axis=0, method="linear"
            )
            for j, series in enumerate(result):
                series.setdefault(metric, {})[name] = dict(
                    mean=means[j],
                    ci=interval[:, j].tolist(),
                    seeds=seed_means[:, j].tolist(),
                    valid=len(ix),
                    valid_units=3 * len(ix),
                    directions=wtl(sign * ds[:, j], stat["tie"]),
                    units=wtl(sign * us[:, :, j], stat["tie"]),
                )
    return result


def aggregate(plan, ds, units, names):
    pairs = [
        (q, a, b) for q in ("P", "Q1", "Q2", "Q3", "Q4", "Q5", "H") for a, b in plan["contrasts"][q]
    ]
    if len(set(names)) != 38 or len(set(pairs)) != 45:
        raise ValueError("wrong design dimensions")
    rows = sorted(units.values(), key=lambda r: (r["s"], r["t"], r["seed"]))
    x = np.array([[[r["scores"][a][m] for m in METRICS] for a in names] for r in rows], dtype=np.float64)
    delta = np.stack([x[:, names.index(a)] - x[:, names.index(b)] for _, a, b in pairs], axis=1)
    # Compute ACC differences directly from integer counts to avoid cancellation.
    n = np.array([r["n"] for r in rows])[:, None]
    delta[:, :, 0] = np.rint(delta[:, :, 0] * n / 100) * 100 / n
    values = np.concatenate([x, delta], axis=1).reshape(12, 3, -1, 3)
    result = summarize(values, strata(ds["domain_prefix"]), plan["statistics"])
    arms = dict(zip(names, result))
    for arm in arms.values():
        for metric in arm.values():
            for scope in metric.values():
                del scope["directions"], scope["units"]
    comparisons = {
        f"{a}-{b}": dict(group=q, left=a, right=b, **scores)
        for (q, a, b), scores in zip(pairs, result[len(names) :])
    }
    return arms, comparisons


def gate(score, plan):
    rules = plan["decision"]
    positive = sum(x > plan["statistics"]["tie"] for x in score["seeds"])
    low, high = score["ci"]
    checks = {
        "宏差≥0.50": score["mean"] >= rules["min_delta_pp"],
        "下界>0": low > rules["lower_strictly_above"],
        "方向胜≥7": score["directions"][0] >= rules["min_positive_directions"],
        "正种子≥2": positive >= rules["min_positive_seeds"],
    }
    failed = [key for key, ok in checks.items() if not ok]
    verdict = (
        "退化"
        if high < 0
        else "未观察到统计确定增益" if low <= 0 else "正增益未达推进线" if failed else "过线"
    )
    return dict(
        positive_seeds=int(positive),
        failed=failed,
        meets=not failed,
        verdict=verdict,
        degradation=bool(high < 0),
    )


def decide(pairs, plan):
    q1, q2 = [gate(pairs[f"Full-{a}"]["ACC"]["macro"], plan) for a in CONTROLS[:2]]
    return dict(
        Q1=q1,
        Q2=q2,
        Q2_descriptive_only=not q1["meets"],
        supports=q1["meets"] and q2["meets"],
        veto=q1["degradation"] or q2["degradation"],
    )


def cross_dataset(verified_decisions, plan):
    """Caller supplies only independently rescored datasets."""
    if set(verified_decisions) != set(plan["dataset_order"]):
        return None
    decisions = list(verified_decisions.values())
    return sum(d["supports"] for d in decisions) >= plan["decision"][
        "min_datasets_passing_both"
    ] and not any(d["veto"] for d in decisions)
