"""Paired direction and source-cluster summaries. Only score and verify call render."""

from assets import *
import warnings

SCORES = ["results_units.json", "results_aggregate.json", "paired_units.json", "errors.json", "REPORT.md"]
METRICS = ("acc", "auc", "nll")
NAMES = [f"{ID[0]}{s}->{ID[0]}{t}" for s, t in DIRS]
GROUPS = {name: [j] for j, name in enumerate(NAMES)}
GROUPS.update(
    up=[j for j, (s, t) in enumerate(DIRS) if s > t],
    down=[j for j, (s, t) in enumerate(DIRS) if s < t],
    macro=list(range(12)),
)
for d in D:
    GROUPS[f"source{d}"] = [j for j, (s, t) in enumerate(DIRS) if s == d]
    GROUPS[f"omit{d}"] = [j for j, (s, t) in enumerate(DIRS) if s != d]
DRAW = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))


def validate(row, key, ids):
    i, s, t = key
    require(
        row["unit"] == unit(*key) and row["ids"] == ids[t] and row["source_ids"] == ids[s], "unit identity"
    )
    require(len(row["edges"]) == len(ids[t]) and all(type(j) == int and j >= 0 for j in row["edges"]))
    require(set(row["margin"]) == set(C["keys"]))
    z = np.asarray(list(row["margin"].values()))
    require(z.shape == (len(C["keys"]), len(ids[t])) and np.isfinite(z).all())


def metrics(z, y):
    z = np.asarray(z, float)
    require(z.shape == y.shape and np.isfinite(z).all() and np.isin(y, [0, 1]).all())
    pos = z[y == 1]
    neg = np.sort(z[y == 0])
    auc = None
    if len(pos) and len(neg):
        wins = neg.searchsorted(pos, "left") + neg.searchsorted(pos, "right")
        auc = float(wins.sum() / (2 * len(pos) * len(neg)) * 100)
    return dict(
        acc=100 * float(((z > 0) == y).mean()),
        auc=auc,
        nll=float(np.logaddexp(0, np.where(y == 1, -z, z)).mean()),
    )


def errors(row, y):
    order = np.lexsort((row["ids"], row["edges"]))
    groups = {"all": order, **{str(k): v for k, v in enumerate(np.array_split(order, 3))}}
    out = {}
    for k, ix in groups.items():
        v = y[ix]
        base = np.asarray(row["margin"]["D2W64.R5"])[ix] > 0
        part = dict(n=len(v), positive=float(v.mean()))
        for a in ["D2W64", "D3W64"] + ([] if M else ["GIN2W64"]):
            z = np.asarray(row["margin"][a + ".R5"])[ix]
            pred = z > 0
            part[a] = dict(
                **metrics(z, v),
                predicted=float(pred.mean()),
                fp=int((pred & (v == 0)).sum()),
                fn=int((~pred & (v == 1)).sum()),
                fixed=int(((base != v) & (pred == v)).sum()),
                broken=int(((base == v) & (pred != v)).sum()),
            )
        out[k] = part
    return out


def contrasts(x):
    a, b, c, d = C["arms"][:4]
    out = {}
    for h in A["heads"]:
        out["B-A." + h] = x[b + "." + h] - x[a + "." + h]
        if not M:
            out["G-A." + h] = x["GIN2W64." + h] - x[a + "." + h]
    for h in ("R5", "R5_energy"):
        aa, bb = x[a + ".R5"], x[b + ".R5"]
        cc, dd = x[c + "." + h], x[d + "." + h]
        for key, v in zip(
            ("C-A", "D-B", "D-C", "D-A", "interaction"),
            (cc - aa, dd - bb, dd - cc, dd - aa, (dd - cc) - (bb - aa)),
        ):
            out[key + "." + h] = v
    out["depth.R5-R1"] = out["B-A.R5"] - out["B-A.R1"]
    for arm in C["arms"]:
        for h, k in (("R3", "R0"), ("R3", "R1"), ("R16", "R5")):
            out[f"{arm}.{h}-{k}"] = x[arm + "." + h] - x[arm + "." + k]
    return out


def wtl(x, m):
    v = x[np.isfinite(x)] * (-1 if m == "nll" else 1)
    return [int((v > 1e-12).sum()), int((abs(v) <= 1e-12).sum()), int((v < -1e-12).sum())]


def number(x):
    return float(x) if np.isfinite(x) else None


def summarize(x, m, paired):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmean(x, 1)
        seeds = np.nanmean(x, 0)
        out = dict(
            means={name: number(np.nanmean(d[ix])) for name, ix in GROUPS.items()},
            seeds=list(map(number, seeds)),
            seed_sd=number(np.nanstd(seeds, ddof=1)),
            direction_sd=list(map(number, np.nanstd(x, axis=1, ddof=1))),
        )
        if paired:
            draws = np.stack([x[j, DRAW[s]] for j, (s, t) in enumerate(DIRS)])
            dist = np.nanmean(np.nanmean(draws, 2), 0)
            out.update(
                ci=np.nanquantile(dist, [0.025, 0.975]).tolist() if np.isfinite(dist).any() else None,
                unit_wtl=wtl(x, m),
                direction_wtl=wtl(d, m),
            )
    return out


def verdict(stat):
    lo, hi = stat["ci"]
    if lo > 0:
        if (
            stat["means"]["macro"] >= 0.5
            and stat["direction_wtl"][0] >= 7
            and sum(v > 0 for v in stat["seeds"]) >= 2
        ):
            return "通过"
        return "正增益未达推进线"
    return "退化" if hi < 0 else "未观察到统计确定增益"


def replay_scores(units):
    peaks = {m: 0.0 for m in METRICS}
    require(len(OLD) == 2)
    for p in OLD:
        old = read(p, PUBLIC[p])["units"]
        require(set(old) == set(units))
        for key, row in units.items():
            for h in ["R16"] if p.parent.name == "stage05" else A["heads"][:-1]:
                for m in METRICS:
                    err = abs(row["D2W64." + h][m] - old[key][h][m])
                    require(err == 0 if m == "acc" else err < 1e-9, f"replay {key} {h} {m} {err}")
                    peaks[m] = max(peaks[m], err)
    return peaks


def render(rows, labels, synthetic, diag):
    units = {}
    audit = {}
    for i, s, t in KEYS:
        key = unit(i, s, t)
        row = rows[key]
        units[key] = {a: metrics(z, labels[t]) for a, z in row["margin"].items()}
        audit[key] = errors(row, labels[t])
    replay = None if synthetic else replay_scores(units)
    x = {
        a: np.array([[r[a][m] for m in METRICS] for r in units.values()], float).reshape(12, 3, 3)
        for a in C["keys"]
    }
    delta = contrasts(x)

    def table(data, paired):
        return {
            a: {m: summarize(z[:, :, j], m, paired) for j, m in enumerate(METRICS)} for a, z in data.items()
        }

    arms = table(x, False)
    pairs = table(delta, True)
    ledger = {
        key: {a: dict(zip(METRICS, map(number, z.reshape(36, 3)[j]))) for a, z in delta.items()}
        for j, key in enumerate(units)
    }
    reference = {}
    for name, values in C["public_acc_pct"].items():
        v = np.array([values[k] for k in NAMES])
        means = {k: float(v[ix].mean()) for k, ix in GROUPS.items()}
        reference[name] = dict(
            acc=means,
            gaps={
                a: {k: r["acc"]["means"][k] - val for k, val in means.items()}
                for a, r in arms.items()
                if a.endswith((".R0", ".R5"))
            },
        )
    primary = pairs["B-A.R5"]["acc"]
    decision = verdict(primary)
    advance = (
        decision == "通过"
        and max(pairs[k]["acc"]["means"]["macro"] for k in ["B-A.R1", "B-A.R3"]) > 0
        and pairs["B-A.R5"]["nll"]["ci"][0] <= 0
    )
    costs = {}
    for a in C["arms"]:
        source = [r[a] for k, r in diag["states"].items() if k.startswith("src")]
        infer = [r[a]["elapsed"] for k, r in diag["states"].items() if k.startswith("pair")]
        costs[a] = dict(
            parameters=source[0]["parameters"],
            updates=sum(r.get("steps", 0) for r in source),
            train_s=sum(r.get("seconds", 0) for r in source),
            peak_bytes=max(r.get("peak_bytes", 0) for r in source),
            infer_s=sum(infer),
            infer_sd=float(np.std(infer, ddof=1)),
        )
    report = [
        f"# {ID} · 骨干对照",
        "",
        f"主比较 D3W64.R5 − D2W64.R5 为 {primary['means']['macro']:+.5f} pp，95% CI {primary['ci']}。{decision}。",
        f"方向与单元胜平负分别为 {primary['direction_wtl']} 和 {primary['unit_wtl']}。剔除源 3 后为 {primary['means']['omit3']:+.5f} pp。",
        "仅主比较用于裁决。区间仅反映固定划分的种子波动。公开参照仅列跨协议点差。",
        "",
        "|输出|宏 ACC %|AUC %|NLL nat|",
        "|---|---:|---:|---:|",
    ]
    for a, r in arms.items():
        report.append("|" + a + "|" + "|".join(str(r[m]["means"]["macro"]) for m in METRICS) + "|")
    if primary["means"]["omit3"] <= 0:
        report.append("\n剔除源 3 后无正收益，需警惕收益集中。")
    report.extend(
        [
            "",
            "逐单元指标见 results_units.json，单元内配对差见 paired_units.json。分层、交互、成本、历史回放与公开点差见 results_aggregate.json。分桶错误见 errors.json。",
        ]
    )
    summary = dict(
        dataset=ID,
        arms=arms,
        pairs=pairs,
        public=reference,
        replay=replay,
        costs=costs,
        decision=decision,
        advance=advance,
        candidates={k: verdict(pairs[k]["acc"]) for k in ["C-A.R5", "D-B.R5"] + ([] if M else ["G-A.R5"])},
    )
    return dict(
        zip(
            SCORES,
            [
                encode(units),
                encode(summary),
                encode(ledger),
                encode(audit),
                ("\n".join(report) + "\n").encode(),
            ],
        )
    )
