"""Paired, source-clustered inference for the fixed V11 design."""

import numpy as np

TU = ("Mutagenicity", "NCI1", "PROTEINS")
DIRECTIONS = [(s, t) for s in range(4) for t in range(4) if s != t]
INDEX = [(s, t, i) for s, t in DIRECTIONS for i in range(3)]
TIE = 1e-12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def strata(up):
    require(up in ("s>t", "s<t"), "edge shift")
    return dict(
        macro=list(range(12)),
        up=[i for i, (s, t) in enumerate(DIRECTIONS) if (s > t) == (up == "s>t")],
        down=[i for i, (s, t) in enumerate(DIRECTIONS) if (s < t) == (up == "s>t")],
        **{f"source{s}": list(range(3 * s, 3 * s + 3)) for s in range(4)},
        **{f"{s}->{t}": [i] for i, (s, t) in enumerate(DIRECTIONS)},
    )


def sign(ci):
    return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0


def wtl(x):
    w, l = int((x > TIE).sum()), int((x < -TIE).sum())
    return [w, x.size - w - l, l]


def interval(x):
    return np.quantile(x, [0.025, 0.975], axis=0, method="linear").T


def summarize(series, up):
    """Columns are (estimand,metric). Undefined inputs invalidate their entire stratum."""
    keys = list(series)
    a = np.array(list(series.values()), float).T.reshape(12, 3, -1)
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    # Chunk columns to bound memory. Average seeds within direction before directions.
    out = {k: {} for k in keys}
    for start in range(0, len(keys), 32):
        chunk = keys[start : start + 32]
        x = a[:, :, start : start + 32]
        means = x.mean(axis=1)
        reps = np.array([row[draws[i // 3]].mean(axis=1) for i, row in enumerate(x)])
        sync = interval(np.array([row[draws[0]].mean(axis=1) for row in x]).mean(axis=0))
        for name, idx in strata(up).items():
            ci = interval(reps[idx].mean(axis=0))
            point = means[idx].mean(axis=0)
            seeds = x[idx].mean(axis=0)
            for j, k in enumerate(chunk):
                if np.isnan(point[j]):
                    out[k][name] = None
                    continue
                r = dict(
                    mean=float(point[j]),
                    ci=ci[j].tolist(),
                    seeds=seeds[:, j].tolist(),
                    directions=wtl(means[idx, j]),
                    units=wtl(x[idx, :, j]),
                )
                if name == "macro":
                    r.update(
                        omit_source=[float(means[np.arange(12) // 3 != s, j].mean()) for s in range(4)],
                        omit_seed=[
                            float(x[:, np.arange(3) != i, j].mean(axis=1).mean()) for i in range(3)
                        ],
                        synchronous=sync[j].tolist(),
                        unstable=sign(ci[j]) != sign(sync[j]),
                    )
                out[k][name] = r
    return out


def estimates(cfg, plan, rows):
    metrics = list(rows[0]["metrics"]["Target"])
    arms = {
        k: np.array([[r["metrics"][k][m] for r in rows] for m in metrics], float)
        for k in rows[0]["metrics"]
    }
    tracks = plan["tracks"]
    tu = cfg["batch"] == "A"
    pairs = (
        plan["search"]["pairs"] + tracks["Strong"]["pairs"] + tracks["cross_track"]["pairs"]
        if tu
        else plan["default_pairs"]
    )
    diffs = {a + "-" + b: arms[a] - arms[b] for a, b in pairs}
    require(len(diffs) == cfg["comparisons"], "pair count")
    increments, kappas = {}, {}
    if tu:
        for item in tracks["cross_track"]["increments"]:
            increments[item["question"]] = (
                diffs["-".join(item["strong"])] - diffs["-".join(item["main"])]
            )
        require(
            np.allclose(
                diffs["Strong_Target-Target"],
                diffs["Strong_Init-Init"] + increments["Q6"],
                rtol=0,
                atol=TIE,
                equal_nan=True,
            ),
            "track identity",
        )
        cells = {g["id"]: g for g in plan["search"]["grid"]}
        for cell, g in cells.items():
            if g["kappa"] == 1:
                continue
            base = cells[cell.split("_")[0] + "_K1"]
            dt, ds = [arms[g[k]] - arms[base[k]] for k in ("target", "source")]
            d = diffs[g["target"] + "-" + g["source"]] - diffs[base["target"] + "-" + base["source"]]
            require(np.allclose(d, dt - ds, rtol=0, atol=TIE, equal_nan=True), "kappa identity")
            kappas[cell] = {"delta_T": dt, "delta_S": ds, "D": dt - ds}
    groups = {"arms": arms, "pairs": diffs, "increments": increments, **kappas}
    series = {
        (g, k, m): v[i]
        for g, data in groups.items()
        for k, v in data.items()
        for i, m in enumerate(metrics)
    }
    stats = summarize(series, cfg["up"])

    def table(g):
        return {k: {m: stats[g, k, m] for m in metrics} for k in groups[g]}

    return dict(
        arms=table("arms"),
        pairs=table("pairs"),
        increments=table("increments"),
        kappa={cell: table(cell) for cell in kappas},
    )


def grid_summary(plan, stats, metric):
    cells = {}
    for g in plan["search"]["grid"]:
        a = g["target"]
        q1, q2 = [stats["pairs"][a + "-" + g[b]][metric]["macro"]["mean"] for b in ("native", "source")]
        cells[g["id"]] = dict(
            Q1=q1,
            Q2=q2,
            double_positive=min(q1, q2) > TIE,
            target=stats["arms"][a][metric]["macro"]["mean"],
            nll=stats["arms"][a]["nll"]["macro"]["mean"],
            Q6=stats["pairs"][a + "-Init"][metric]["macro"]["mean"],
        )
    n = sum(v["double_positive"] for v in cells.values())
    stable = n >= 6 and all(cells[c]["double_positive"] for c in ("L3_K1", "L1_K1", "L10_K1", "L3_K2"))
    return dict(
        cells=cells,
        count=n,
        stable=stable,
        range_summary={
            q: dict(
                minimum=min(v[q] for v in cells.values()),
                median=float(np.median([v[q] for v in cells.values()])),
            )
            for q in ("Q1", "Q2")
        },
    )


def decide(pairs, metric, prefix=""):
    result = {}
    for i, b in enumerate(("Native", "Source", "Mean", "Random", "WrongAvg", "Init"), 1):
        k = prefix + "Target-" + prefix + b
        r = pairs[k][metric]["macro"]
        positive = sum(x > TIE for x in r["seeds"])
        checks = dict(lower=r["ci"][0] > 0)
        if i <= 2:
            checks.update(gain=r["mean"] >= 0.5, directions=r["directions"][0] >= 7, seeds=positive >= 2)
        active = not prefix and (
            i in (1, 6) or result["Q1"]["passed"] and (i == 2 or result["Q2"]["passed"])
        )
        result[f"Q{i}"] = dict(
            pair=k,
            criteria=checks,
            positive_seeds=positive,
            passed=all(checks.values()) if active else None,
            interval_sign=sign(r["ci"]),
        )
    return result


def cross_dataset(aggregates, verified):
    """Call only with separate receipt verification evidence, never during scoring."""
    eligible = {}
    for name in TU:
        a = aggregates.get(name, {})
        if (
            verified.get(name) is not True
            or a.get("dataset") != name
            or a.get("smoke") is not False
            or a.get("complete") is not True
            or a.get("metric") != "acc"
        ):
            continue
        eligible[name] = decide(a["pairs"], "acc")
    if len(eligible) < 3:
        return dict(status="pending", missing=[n for n in TU if n not in eligible])
    yes = [n for n, r in eligible.items() if r["Q2"]["passed"]]
    veto = [n for n, r in eligible.items() if any(r[q]["interval_sign"] < 0 for q in ("Q1", "Q2"))]
    advance = len(yes) >= 2 and not veto
    return dict(
        status="decided",
        positive=yes,
        veto=veto,
        advance=advance,
        upgrade=advance and sum(eligible[n]["Q6"]["passed"] for n in yes) >= 2,
        historical={
            n: aggregates[n]["pairs"]["Target-Strong_Init"]["acc"]["macro"]["ci"][0] > 0 for n in TU
        },
    )
