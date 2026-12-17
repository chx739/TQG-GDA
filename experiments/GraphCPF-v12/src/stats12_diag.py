"""Post-freeze diagnostics. Reduce inside a unit first, then across seeds and directions."""
import numpy as np

from stats12 import EPS, FITS, TOL, changes, ranks, require


def corr(x, y):
    if len(x) < 2 or x.std() <= EPS or y.std() <= EPS:
        return None
    dx, dy = x - x.mean(), y - y.mean()
    return dx @ dy / (np.linalg.norm(dx) * np.linalg.norm(dy))


def association(x, y, weights=None):
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = x[valid], y[valid]
    mask = (abs(a) > EPS) & (abs(b) > EPS)
    hit = np.sign(a[mask]) == np.sign(b[mask])
    pearson = corr(a, b)
    out = dict(pearson=pearson, spearman=corr(ranks(a), ranks(b)), n=len(a),
               sign_rate=hit.mean() if hit.size else None, sign_n=hit.size,
               zero=(~mask).sum(), undefined=(~valid).sum())
    if pearson is None:
        out["corr_reason"] = "n<2" if len(a) < 2 else "constant"
    if not hit.size:
        out["sign_reason"] = "no_nonzero_pairs"
    if weights is not None:
        w = abs(weights[valid][mask])
        out["weight_sum"] = w.sum()
        out["weighted_sign"] = w @ hit / w.sum() if w.sum() else None
        if not w.sum():
            out["weight_reason"] = "zero_total_weight"
    return out


def tasks(detail, e):
    E = np.asarray(detail["E"], float)
    rs, w, fam, size = (np.asarray(detail[k]) for k in ("rhoS", "w_star", "families", "b"))
    size = size.astype(float)
    require(E.shape == (len(e), len(w)) and all(x.shape == (len(w),) for x in (rs, w, fam, size))
            and all(np.isfinite(x).all() for x in (rs, w, fam, size, E)), "task columns")
    rt = np.asarray([corr(x, e) for x in E.T], float)
    opposite = (abs(rs) > EPS) & (abs(rt) > EPS) & (np.sign(rs) != np.sign(rt))
    columns = [dict(column=i, family=fam[i], b=size[i], rhoS=rs[i], weight=w[i],
                    rhoT=rt[i] if np.isfinite(rt[i]) else None, opposite=opposite[i])
               for i in range(len(w))]
    rev = sorted(np.flatnonzero(opposite), key=lambda i: -abs(w[i]))

    def by(group):
        return {str(k): dict(association(rs[group == k], rt[group == k], w[group == k]),
                             total=(group == k).sum(), opposite=opposite[group == k].sum())
                for k in np.unique(group)}
    return dict(columns=columns, opposite=[columns[i] for i in rev],
                relationship=association(rs, rt, w), weight=association(w, rt),
                family=by(fam), b=by(size))


def decompose(y, p, x, c, r):
    e = y - p
    require(r.shape == y.shape and abs(r.mean()) < TOL and
            np.max(abs(x - (p + c + r))) < TOL, "score components")
    bias_align = 2 * c * e.mean()
    graph_align = 2 * np.mean((e-e.mean()) * r)
    graph_cost = np.mean(r**2)
    graph_gain = graph_align - graph_cost
    total = bias_align - c*c + graph_gain
    direct = np.mean(e**2) - np.mean((y-x)**2)
    error = abs(total-direct)
    require(error < TOL, "MSE decomposition")
    return dict(e=e.mean(), c=c, bias_align=bias_align, bias_cost=c*c, bias_gain=bias_align-c*c,
                graph_align=graph_align, graph_cost=graph_cost, graph_gain=graph_gain,
                total=total, direct=direct, error=error, bias_correct=bias_align > 0,
                covers_cost=graph_gain >= 0, excessive=0 < graph_align < graph_cost)


def posthoc(y, ids, edges, scores, detail):
    p = np.asarray(scores["Strong"])
    x = np.asarray(scores["Full"])
    e = y-p
    components = detail["components"]
    mse = {k: decompose(y, p, np.asarray(scores[k]), components[k]["c"],
                        np.asarray(components[k]["r"])) for k in FITS}
    r = np.asarray(components["Full"]["r"])
    delta = components["Full"]["c"] + r
    u = np.asarray(detail["u"])
    require(u.shape == e.shape and np.max(abs(scores["Direct"] - (p+u))) < TOL and
            np.max(abs(scores["BiasOnly"] - (p+components["Full"]["c"]))) < TOL and
            np.max(abs(scores["GraphOnly"] - (p+r))) < TOL, "split scores")

    def group(ix):
        if not ix.size:
            return dict(n=0, reason="empty_group")
        return dict(changes(y[ix], p[ix], x[ix]), e=e[ix].mean(), u=u[ix].mean(),
                    r=r[ix].mean(), delta=delta[ix].mean(), strong_positive=(p[ix] >= .5).mean())

    quartiles = {name: [group(ix) for ix in np.array_split(np.lexsort((ids, z)), 4)]
                 for name, z in (("u", u), ("r", r))}
    near = abs(p-.5) <= .1
    basis, s, _ = np.linalg.svd(np.column_stack((np.ones(len(p)), p, np.log1p(edges))), full_matrices=False)
    q = basis[:, s > EPS*s[0]]
    partial = corr(r - q @ (q.T @ r), e - q @ (q.T @ e))
    graph = {k: association(z, e) for k, z in (("u", u), ("delta", delta), ("r", r))}
    return dict(tasks=tasks(detail, e), graph=graph, mse=mse, partial=partial,
                partial_reason="constant_residual_or_n<2" if partial is None else None,
                quartiles=quartiles, near=group(np.flatnonzero(near)), far=group(np.flatnonzero(~near)))


def stats(xs):
    valid = [x for x in xs if x is not None]
    if not valid:
        return dict(mean=None, median=None, n=0, total=len(xs), reason="no_valid_values")
    return dict(mean=np.mean(valid), median=np.median(valid), n=len(valid), total=len(xs),
                positive=sum(x > 0 for x in valid), negative=sum(x < 0 for x in valid),
                maximum=max(valid))


def post_values(post):
    out = {"partial": post["partial"]}
    for key, choices in (("family", range(1, 13)), ("b", (-.5, 0., .5))):
        for value in choices:
            table = post["tasks"][key].get(str(value), {})
            for m in ("pearson", "spearman", "weighted_sign", "sign_rate", "opposite", "total"):
                out[f"{key}.{value}.{m}"] = table.get(m)
    for name, obj in [("task", post["tasks"]["relationship"]), ("weight", post["tasks"]["weight"]),
                      *post["graph"].items()]:
        for k in ("pearson", "spearman", "sign_rate", "sign_n", "n", "zero", "undefined"):
            out[name+"."+k] = obj[k]
    out["task.weighted_sign"] = post["tasks"]["relationship"]["weighted_sign"]
    for name, parts in post["mse"].items():
        for k, v in parts.items():
            out[name+"."+k] = v
    for name, groups in [*post["quartiles"].items(), ("threshold", [post["near"], post["far"]])]:
        for j, row in enumerate(groups):
            for k in ("n", "e", "delta", "r", "u", "positive_rate", "fixed", "broken", "net",
                      "net_rate", "fp", "fn"):
                out[f"{name}{j+1}.{k}"] = row.get(k)
    return out


def blind_values(blind):
    transfer, h = blind["transfer"], blind["holdout"]
    scale = transfer["scale"]
    out = dict(target_single_class=transfer["target_single_class"], saturation=scale["saturation"])
    for k in ("vS", "vT", "Full_vS", "DualScale_vS", "DualScale_vT"):
        out[k] = (scale.get(k) or {}).get("std")
        out[k+".spearman"] = (scale.get(k) or {}).get("spearman")
    out["direct.terms_pearson"] = transfer.get("direct", {}).get("pearson")
    curve = transfer["arms"].get("Full", {}).get("checkpoints", {})
    losses = [curve[i]["loss"] for i in sorted(curve, key=int)]
    out["loss_drop"] = losses[0]-losses[-1] if losses else None
    summary = h["summary"] or {}
    for k in ("zero", "direct", "bias", "full"):
        for m in ("mse", "pearson", "spearman", "sign_rate"):
            out[k+"."+m] = summary.get(k, {}).get(m)
    for k in ("gain_zero", "gain_direct"):
        out[k] = summary.get(k)
        out["both."+k] = summary.get(k) if h["n_families"] == 2 else None
    for f in (11, 12):
        group = h.get("by_family", {}).get(str(f), {})
        for k in ("gain_zero", "gain_direct"):
            out[f"family{f}."+k] = group.get(k)
        out[f"family{f}"] = sum(c["family"] == f for c in h["columns"])
    return out


def reduce_diagnostics(names, rows):
    by_direction = {}
    for i, name in enumerate(names):
        part = rows[3*i:3*i+3]
        by_direction[name] = {k: stats([r[k] for r in part]) for k in rows[0]}
    macro = {}
    for k in rows[0]:
        entries = [v[k] for v in by_direction.values()]
        macro[k] = dict(stats([r["mean"] for r in entries]), valid_units=sum(r["n"] for r in entries))
    return dict(by_direction=by_direction, macro=macro)


def mechanism(blind, post):
    tested = [s for s in blind["sources"].values() if s["permutation"] is not None]
    count = sum(s["R_S"] > s["permutation"]["p95"] for s in tested)
    bm, pm = blind["summary"]["macro"], post["summary"]["macro"]
    measures = {k: bm[k] for k in ("both.gain_zero", "both.gain_direct")}
    measures.update({k: pm[k] for k in ("task.spearman", "Full.graph_gain", "u.pearson", "r.pearson",
                                        "u.spearman", "r.spearman")})
    required = ("both.gain_zero", "both.gain_direct", "task.spearman", "Full.graph_gain")
    missing = [k for k, v in measures.items() if v["n"] < 12]
    conflict = [k for k in required if measures[k]["mean"] is not None and measures[k]["mean"] <= 0]
    return dict(coverage_above_p95=count, coverage_tested=len(tested), measures=measures,
                missing=missing, conflict=conflict, consistent=not missing and not conflict)
