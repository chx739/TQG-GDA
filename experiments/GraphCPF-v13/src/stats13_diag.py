"""Aggregate sealed probes. Keep all per-graph and per-query identifiers private."""
import numpy as np
from stats13 import bce, require, DIRECTIONS, direction, METRICS


def describe(x):
    x = np.asarray(x, float).ravel()
    if not x.size:
        return dict(n=0, mean=None, reason="empty")
    return dict(n=len(x), mean=x.mean(), p10_p50_p90=np.quantile(x, [.1, .5, .9]),
                zero=(np.abs(x) <= 1e-8).mean())


def ranks(x):
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts-1)/2)[inv]


def association(x, y):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    reason = "insufficient" if len(x) < 2 else "constant" if min(np.ptp(x), np.ptp(y)) == 0 else None
    out = dict(n=len(x), pearson=None, spearman=None, reason=reason,
               sign_agreement=(np.sign(x) == np.sign(y)).mean() if len(x) else None)
    if not reason:
        out.update(pearson=np.corrcoef(x, y)[0, 1], spearman=np.corrcoef(ranks(x), ranks(y))[0, 1])
    return out


def join(rows, key):
    return np.concatenate([r[key] for r in rows])


def gains(probes, labels):
    if not probes:
        return dict(n=0, reason="unavailable", joint=None)
    y = np.array([labels[i] for r in probes for i in r["ids"]], float)
    base, full = (join(probes, k) for k in ("E4", "Full"))
    loss = bce(y, base)
    joint = loss-bce(y, full)
    result = dict(n=len(y), joint=describe(joint), signed_change=describe((2*y-1)*(full-base)))
    for j, op in enumerate("RD"):
        a = join(probes, "coef")[:, j]
        p, m = [loss-bce(y, join(probes, k)[:, j]) for k in ("plus", "minus")]
        diff = p-m
        subsets = np.array_split(np.argsort(a, kind="stable"), 4)
        sign = {}
        for k, mask in (("positive", a > 0), ("negative", a < 0)):
            sign[k] = dict(n=int(mask.sum()), hit=(a[mask]*diff[mask] > 0).mean() if mask.any() else None,
                           reason=None if mask.any() else "empty")
        result[op] = dict(plus=describe(p), minus=describe(m), association=association(a, diff), sign=sign,
                          quartiles=[dict(n=len(ix), coefficient=a[ix].mean(), plus=p[ix].mean(),
                                          minus=m[ix].mean(), contrast=diff[ix].mean(), joint=joint[ix].mean())
                                     if len(ix) else dict(n=0, reason="empty", joint=None) for ix in subsets])
    return result


def topology_summary(topo):
    out = {k: describe(topo[k]) for k in ("nodes", "edges", "components", "rho", "zeta", "covered")}
    out["fully_covered"] = int(np.sum(topo["covered"]))
    for op in "RD":
        valid = topo["valid_"+op].astype(bool)
        out["cos2_"+op] = describe(topo["cos2_"+op][valid])
        out["undefined_"+op] = int((~valid).sum())
    return out


def rho_groups(cfg, domains, diags, synthetic):
    # Rebuild all eight raw changes, including any unusable teacher episodes.
    out, summary = [], {}
    top = {}
    for t in range(4):
        d = next(v for (s, target, i), v in diags.items() if target == t)
        top[t] = {k: np.asarray(x) for k, x in d["topology"].items()}
        require(np.array_equal(top[t]["edges"], domains[t][1]), "topology edge order")
        summary[str(t)] = topology_summary(top[t])
    summary["all"] = topology_summary({k: join(list(top.values()), k) for k in top[0]})
    ranges = {}
    for s, src in top.items():
        ids, edges = domains[s]
        rng = np.random.default_rng(13001)
        n, k = len(ids), len(ids)//4
        groups = []
        for key in (np.log1p(edges), src["zeta"], src["rho"]):
            order = np.lexsort((ids, rng.random(n), key))
            groups.extend([order[:k], order[-k:]])
        groups.extend(rng.permutation(n)[:k] for _ in range(2))
        shifts = []
        for ix in groups:
            mask = np.zeros(n, bool)
            mask[ix] = True
            shifts.append(src["rho"][mask].mean()-src["rho"][~mask].mean())
        ranges[str(s)] = shifts
        for t in range(4):
            if t == s:
                continue
            delta = top[t]["rho"].mean()-src["rho"].mean()
            outside = not min(shifts) <= delta <= max(shifts)
            for i in range(3):
                d = diags[s, t, i]
                require(abs(d["rho_delta"]-delta) < 1e-12 and bool(d["rho_out"]) == outside and
                        np.allclose(d["rho_range"], [min(shifts), max(shifts)], atol=1e-12, rtol=0),
                        "rho extrapolation mismatch")
            if outside:
                out.append(direction(cfg["dataset"], s, t))
    expected = {"NCI1": ("02", "03", "10", "13", "20", "23", "30", "31"),
                "PROTEINS": ("02", "03", "13", "20", "23", "30", "31", "32")}
    if not synthetic and cfg["dataset"] in expected:
        require(out == [direction(cfg["dataset"], *d) for d in expected[cfg["dataset"]]],
                "rho directions differ from design")
    return out, dict(topology=summary, rho_shifts=ranges, outside=out)


def response(diags):
    members = {k: join([d["members"] for d in diags], k) for k in diags[0]["members"]}
    p = {k: x.mean(axis=1) for k, x in members.items()}
    base = p["zero"]
    stats = {k: dict(probability=describe(p[k]), disagreement=describe(x.std(axis=1)),
                     delta=describe(p[k]-base), flip=((p[k] >= .5) != (base >= .5)).mean())
             for k, x in members.items()}
    for op in "RD":
        plus, minus = p[op+"+"], p[op+"-"]
        stats[op] = dict(slope=describe((plus-minus)/.5), curvature=describe((plus+minus-2*base)/.0625),
                         same_direction=((plus-base)*(minus-base) > 0).mean())
    for key in ("++", "+-", "-+", "--"):
        stats[key]["interaction"] = describe(p[key]-p["R"+key[0]]-p["D"+key[1]]+base)
    ops = {k: join([d["operators"] for d in diags], k) for k in diags[0]["operators"]}
    operators = {}
    for key, x in ops.items():
        if key.startswith("cos_"):
            _, a, b = key.split("_")
            valid = (ops["norm_"+a] > 0) & (ops["norm_"+b] > 0)
            operators[key] = dict(cosine=describe(x[valid]), undefined=(~valid).mean(),
                                  association=association(p[a+"+"]-base, p[b+"+"]-base))
        else:
            operators[key] = dict(summary=describe(x), zero_rate=(x == 0).mean())
    for kind in ("max_changed", "margin_delta"):
        for k in diags[0][kind]:
            vals = join([d[kind] for d in diags], k)
            operators[kind+"_"+k] = (describe(vals) if kind == "max_changed" else
                                     [describe(vals[..., i]) for i in range(2)])
    return dict(response=stats, operators=operators)


def domain(d, scores, donor_diags, plan):
    delta, lo, hi, g = [np.asarray(d[k]) for k in ("delta", "lo", "hi", "g")]
    a = np.asarray(d["coef"])
    def replace(other, x):
        return dict(coefficient_abs=np.abs(a-other).mean(axis=0),
                    probability_abs=np.abs(scores["Full"]-x).mean(),
                    flip=((scores["Full"] >= .5) != (x >= .5)).mean())
    changes = {"masked": replace(d["masked_coef"], d["masked_score"])}
    for j, (t, donor) in enumerate(donor_diags.items(), 1):
        k = f"Wrong{j}"
        row = d["wrong"][k]
        require(row["donor"] == t, "wrong donor")
        changes[k] = dict(replace(row["coef"], scores[k]), donor=t, g_L2=np.linalg.norm(g-donor["g"]),
                          identical=(g == donor["g"]).mean())
    coeff = {}
    for k, x in d["coefs"].items():
        spec = plan["search"]["candidates"].get(k, plan["controller"]["default"])
        x = np.asarray(x)
        coeff[k] = dict(mean=x.mean(axis=0), abs_mean=abs(x).mean(axis=0), positive=(x > 0).mean(axis=0), negative=(x < 0).mean(axis=0),
                        saturated=(abs(x)/spec["cap"] >= .95).mean(axis=0),
                        extrapolated=(abs(x) > spec["epsilon"]).mean(axis=0))
    return dict(delta=delta, lo=lo, hi=hi, scale=d["scale"], g=g, low=delta < lo, high=delta > hi,
                at_boundary=(delta == lo) | (delta == hi), unseen=(g == 0) & (delta != 0),
                terms_abs=np.abs(d["terms"]).mean(axis=0), changes=changes, coefficients=coeff)


def bucket_summary(rows):
    result = {}
    for group in rows[0]["buckets"]:
        result[group] = {}
        for key in rows[0]["buckets"][group]:
            cells = [r["buckets"][group][key] for r in rows]
            counts = {k: sum(r.get(k, 0) for r in cells)
                      for k in ("n", "fp", "fn", "fixed", "broken", "net", "within_pairs")}
            counts["pairs"] = sum(r.get("auc", {}).get("pairs", 0) for r in cells)
            for k in (*METRICS, "truth_rate", "positive_rate"):
                values = [r.get(k) for r in cells]
                counts[k] = None if None in values else np.mean(values)
            if None in counts.values():
                counts["reason"] = "empty_or_no_pairs_in_required_seed"
            result[group][key] = counts
    return result


def diagnostics(cfg, plan, domains, diags, scores, rows, y_by_id, synthetic):
    outside, result = rho_groups(cfg, domains, diags, synthetic)
    result.update(directions={}, sources={}, domains={})
    unique_sources = [diags[s, (s+1)%4, i] for s in range(4) for i in range(3)]
    result["gains_by_population"] = {
        kind: gains([probe for d in unique_sources for probe in d[kind]], y_by_id)
        for kind in ("query", "validation")}
    result["gains_by_population"]["target"] = gains(list(diags.values()), y_by_id)
    for j, (s, t) in enumerate(DIRECTIONS):
        ds = [diags[s, t, i] for i in range(3)]
        name = direction(cfg["dataset"], s, t)
        result["directions"][name] = dict(response(ds), gains=gains(ds, y_by_id),
                                          buckets=bucket_summary(rows[3*j:3*j+3]))
        for i, d in enumerate(ds):
            donors = {u: diags[s, u, i] for u in range(4) if u not in (s, t)}
            result["domains"][f"{name}#{i}"] = domain(d, scores[s, t, i], donors, plan)
            sid = f"{s}#{i}"
            if sid not in result["sources"]:
                train = {k: d["training"][k] for k in ("overlap", "coverage", "valid", "policies")}
                train["query_counts"] = describe(d["training"]["counts"])
                train["source_minus_query"] = {
                    key: np.asarray(r["source"])-r["query_mean"] if r["steps"] else None
                    for key, r in train["policies"].items()}
                for key in ("query", "validation"):
                    require(all(set(r["ids"]) <= set(domains[s][0]) for r in d[key]), "source probe ids")
                    train[key] = gains(d[key], y_by_id)
                result["sources"][sid] = train
    return outside, result
