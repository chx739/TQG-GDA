"""Deterministic paired ledgers. Direction means always precede macro means."""

from common import P, D, DIRS, EXP, OLD, ARMS, np, read, encode, sha, require, error, unit, ratio, stats
from common import KEYS as OUTPUTS, SPEC
from diagnostics import metrics, effects
from scoring import strata
from model import groups, expit
import warnings

MEASURES = SPEC["statistics"]["metrics"]
BANDS = strata(DIRS)
KEYS = [(i, s, t) for s, t in DIRS for i in range(3)]


def average(x, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=axis)


def wtl(values, metric):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)] * (1 if metric in ("acc", "auc") else -1)
    return [int((x > 1e-12).sum()), int((abs(x) <= 1e-12).sum()), int((x < -1e-12).sum())]


def scalar(x):
    return float(x) if np.isfinite(x) else None


def summarize(values, draw, metric, paired, interaction=False, compact=False):
    x = np.asarray(values, float).reshape(12, 3)
    d = average(x, 1)
    boot = average(np.stack([x[j, draw[s]] for j, (s, t) in enumerate(DIRS)]), 2)
    out = {}
    for name, dirs in BANDS.items():
        ix = [DIRS.index(direction) for direction in dirs]
        rows = x[ix]
        trials = average(boot[ix], 0)
        trials = trials[np.isfinite(trials)]
        result = dict(
            mean=scalar(average(d[ix], 0)),
            ci=np.quantile(trials, [0.025, 0.975]).tolist() if len(trials) else None,
            n_units=int(np.isfinite(rows).sum()),
            n_directions=int(np.isfinite(d[ix]).sum()),
            n_boot=len(trials),
        )
        if not compact:
            seeds = average(rows, 0)
            valid = seeds[np.isfinite(seeds)]
            src = np.array([s for s, t in dirs])
            result.update(
                seeds=[scalar(v) for v in seeds],
                seed_range=float(np.ptp(valid)) if len(valid) else None,
                by_source=[scalar(average(d[ix][src == s], 0)) for s in D],
                leave_one_source=[scalar(average(d[ix][src != s], 0)) for s in D],
            )
            if paired:
                if interaction:
                    result.update(direction_sign=wtl(d[ix], "acc"), unit_sign=wtl(rows, "acc"))
                else:
                    result.update(direction_wtl=wtl(d[ix], metric), unit_wtl=wtl(rows, metric))
        out[name] = result
    return out


def external(models):
    table = SPEC["disrfm_table22"]["directions"]
    gaps = {}
    for a in SPEC["external_models"]:
        gaps[a] = {}
        for b in ("DisRFM-E", "DisRFM-H", "DisRFM-S"):
            gaps[a][b] = {}
            for key, ds in BANDS.items():
                baseline = float(np.mean([table[f"M{s}->M{t}"][b]["mean_pct"] for s, t in ds]))
                gaps[a][b][key] = dict(
                    n=len(ds), baseline=baseline, gap=models[a]["acc"][key]["mean"] - baseline
                )
    return gaps


def replay(units, models):
    old = EXP / "GraphCPF-v6/reports"
    rows = read(old / "results_units.json")
    agg = read(old / "results_aggregate.json")["models"]
    peak = 0.0
    count = 0
    for a in OLD:
        for metric in MEASURES:
            pairs = [
                (u["scores"][a][metric], rows[k]["64"]["scores"]["D64/" + a][metric], k)
                for k, u in units.items()
            ]
            pairs.extend(
                (r["mean"], agg["D64/" + a][metric][key]["mean"], key) for key, r in models[a][metric].items()
            )
            for x, y, k in pairs:
                require(
                    abs(x - y) < 1e-10,
                    f"historical discrepancy {a} {k} {metric} {x} {y}; check ID order, probability precision and ties",
                )
                peak = max(peak, abs(x - y))
                count += 1
    return dict(max_abs=peak, checks=count)


def compare(p, q, y):
    out = effects(p, q, y)
    c, b = out["corrected"], out["broken"]
    out.update(
        efficiency=ratio(c, c + b),
        damage_rate=ratio(b, ((p > 0.5) == y).sum()),
        positive_change=float((q > 0.5).mean() - (p > 0.5).mean()) if len(y) else None,
    )
    return out


def buckets(row):
    h, m = np.array(row["h"]), abs(np.array(row["m"]))
    ids = row["ids"]
    masks = {}
    for k, v in [("size", row["sizes"]), ("support", h)]:
        for j, ix in enumerate(np.array_split(np.lexsort((ids, v)), 3)):
            masks[k + str(j)] = ix
    masks.update(
        low=m <= 0.5,
        mid=(m > 0.5) & (m <= 1),
        high=m > 1,
        context=np.array(row["context"]),
        none=~np.array(row["context"]),
        unsupported=h == 0,
    )
    for flag in (True, False, None):
        masks["outside_" + str(flag)] = (h > 0) & np.array([v is flag for v in row["extrapolated"]])
    return masks


def relations(pairs, y, source):
    mask = pairs["X"][:, 0] > 0
    i = pairs["i"][mask]
    a, b = y[i], source[pairs["j"][mask]]
    z = pairs["eta"][mask][np.arange(len(i)), b]
    r = (a == b).astype(int)
    w, counts = groups(i, a, b)
    out = dict(
        groups=counts,
        balanced_bce=(
            float(w @ (np.logaddexp(0, z) - z * r)) if all(v["queries"] for v in counts.values()) else None
        ),
    )
    for j in range(2):
        v = z[b == j]
        out[str(j)] = metrics(expit(v), r[b == j], margin=v)
    return out


def score_unit(row, y):
    p = {k: np.asarray(v) for k, v in row["prob"].items()}
    c = p["C"]
    correct = (c > 0.5) == y
    m, h = np.asarray(row["m"]), np.asarray(row["h"])
    can = (abs(m) <= h) & np.where(c > 0.5, m - h <= 0, m + h > 0)
    scores = {k: metrics(v, y) for k, v in p.items()}
    changes = {k: compare(c, v, y) for k, v in p.items()}
    for k, v in changes.items():
        require(abs(v["net"] / len(y) - (scores[k]["acc"] - scores["C"]["acc"]) / 100) < 1e-12)
    slices = {}
    for k, ix in buckets(row).items():
        slices[k] = dict(
            n=len(y[ix]),
            base_error=ratio((~correct[ix]).sum(), len(y[ix])),
            scores={
                a: dict(**metrics(v[ix], y[ix]), net=effects(c[ix], v[ix], y[ix])["net"])
                for a, v in p.items()
            },
        )
    f = p["Full"] > 0.5
    disagreement = {}
    for k in ["Damp", "RawBound", "Shared-only"]:
        other = p[k] > 0.5
        diff = f != other
        disagreement[k] = dict(
            n=int(diff.sum()),
            full=ratio((f[diff] == y[diff]).sum(), diff.sum()),
            other=ratio((other[diff] == y[diff]).sum(), diff.sum()),
        )
    prior = {}
    for k, l in [("C", "C-shift"), ("Full", "Full+Prior-Last"), ("Damp", "Damp+Prior-Last")]:
        _, a = np.unique(p[k], return_counts=True)
        _, b = np.unique(p[l], return_counts=True)
        prior[k] = dict(
            before_tied_pairs=int((a * (a - 1)).sum() // 2),
            after_tied_pairs=int((b * (b - 1)).sum() // 2),
            auc_change=scores[l]["auc"] - scores[k]["auc"] if scores[k]["auc"] is not None else None,
        )
    for k, l in [("Full", "C-shift"), ("Full", "Full+Prior-Last"), ("C-shift", "Full+Prior-Last")]:
        prior[k + " vs " + l] = dict(
            overlap=int((((p[k] > 0.5) != (c > 0.5)) & ((p[l] > 0.5) != (c > 0.5))).sum()),
            **compare(p[k], p[l], y),
        )
    d = row["d"]
    u = np.asarray(row["graph"]["Full"]["delta"])
    prior.update(
        d=d,
        mean_delta=u.mean(),
        same_sign=bool(np.sign(u.mean()) == np.sign(d)),
        opposed=int((u * d < 0).sum()),
        cancellation=int(((f != (c > 0.5)) & ((p["Full+Prior-Last"] > 0.5) == (c > 0.5))).sum()),
    )
    return (
        dict(
            scores=scores,
            effects=changes,
            disagreement=disagreement,
            prior=prior,
            ceiling=dict(
                reachable=int(can.sum()),
                errors=int((can & ~correct).sum()),
                acc=100 * float((correct | can).mean()),
            ),
        ),
        slices,
    )


def aggregate(units, synthetic):
    require(set(units) == {unit(*x) for x in KEYS})
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    rows = [units[unit(*x)] for x in KEYS]
    values = {a: np.array([[r["scores"][a][k] for k in MEASURES] for r in rows], float) for a in OUTPUTS}

    def table(matrix, paired):
        return {k: summarize(matrix[:, j], draw, k, paired) for j, k in enumerate(MEASURES)}

    models = {a: table(x, False) for a, x in values.items()}
    accounts = {}
    comp = {}
    for book, pairs in SPEC["accounts_left_minus_right"].items():
        accounts[book] = []
        for a, b in pairs:
            k = a + " - " + b
            accounts[book].append(k)
            comp[k] = table(values[a] - values[b], True)
    accounts["5"].append("I")
    comp["I"] = table((values["Full+Prior-Last"] - values["Full"]) - (values["C-shift"] - values["C"]), True)
    require(len(comp) == 29 and len(BANDS) == 19)
    gaps = external(models)
    active = True
    verdict = {}
    for j, keys in enumerate(SPEC["gates_in_order"], 1):
        tests = {}
        for b in keys:
            lo, hi = comp["Full - " + b]["acc"]["macro"]["ci"]
            tests[b] = "gain" if lo > 0 else "degradation" if hi < 0 else "no established gain"
        passed = all(v == "gain" for v in tests.values())
        verdict["Q" + str(j)] = dict(confirmatory=active, components=tests, passed=passed)
        active = active and passed
    return dict(
        models=models,
        paired=comp,
        accounts=accounts,
        external=gaps,
        gates=verdict,
        historical=None if synthetic else replay(units, models),
        reached_H=gaps["Full"]["DisRFM-H"]["macro"]["gap"] >= 0,
        coverage=dict(units=36, fits=96, predictions=540),
    )


def fmt(x):
    if x is None:
        return "null"
    return f"{0 if abs(x)<.000005 else x:.5f}"


def report(agg):
    lines = [
        "# GraphCPF-v8 · Mutagenicity Edge Shift",
        "",
        "Full 为唯一主输出。该数据用于多轮开发。四门顺序检验仅覆盖固定任务内的源检查点随机性。",
        "",
    ]
    for k, g in agg["gates"].items():
        lines.append(
            f"- {k} "
            + ("检验" if g["confirmatory"] else "描述")
            + " "
            + ("通过" if g["passed"] else "未过")
            + " · "
            + " / ".join(a + " " + v for a, v in g["components"].items())
        )
    lines += [
        "",
        "## 方向等权宏值",
        "",
        "|模型|ACC %|AUC %|NLL nat|Brier|ECE|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, row in agg["models"].items():
        lines.append("|" + a + "|" + "|".join(fmt(row[k]["macro"]["mean"]) for k in MEASURES) + "|")
    lines += [
        "",
        "## 六笔账 · ACC 差及配对 95% 区间（pp）",
        "",
        "|账|左减右|差|下界|上界|方向 W/T/L|单元 W/T/L|",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for book, keys in agg["accounts"].items():
        for k in keys:
            a = agg["paired"][k]["acc"]["macro"]
            lines.append(
                "|"
                + book
                + "|"
                + k
                + "|"
                + "|".join(fmt(x) for x in [a["mean"], *a["ci"]])
                + "|"
                + "|".join("/".join(map(str, a[m + "_wtl"])) for m in ["direction", "unit"])
                + "|"
            )
    lines += [
        "",
        "## 公开 Table 22 跨协议点差",
        "",
        "Full " + ("达到" if agg["reached_H"] else "未达到") + " H 宏值。公开方向均值只作定位。",
        "",
        "|方向|Full %|H %|差 pp|胜负|",
        "|---|---:|---:|---:|---|",
    ]
    for k, row in agg["external"]["Full"]["DisRFM-H"].items():
        if k == "macro" or "->" in k:
            gap = row["gap"]
            lines.append(
                "|"
                + k
                + "|"
                + "|".join(map(fmt, [agg["models"]["Full"]["acc"][k]["mean"], row["baseline"], gap]))
                + "|"
                + ("胜" if gap > 0 else "负" if gap < 0 else "平")
                + "|"
            )
    lines += [
        "",
        "源端关系精度为训练内检查，存在选择和拟合偏差。图对不能作为独立置信样本。附账不替换主模型。三种子区间分辨率有限，跨零不能证明等效。",
        "四门即使全部通过，仍需在其他数据集验证。性能门未过时停止本数据调参。辅助头分摊不代表 C 的因果归因。",
        "",
        "[单元](results_units.json) · [全层台账](results_aggregate.json) · [盲诊断](diagnostic_summary.json) · [评分诊断](scored_diagnostics.json)",
        "",
    ]
    return "\n".join(lines).encode()


def render(payloads, labels, expected, pairs, synthetic):
    units = {}
    diagnostics = {}
    for name, row in payloads.items():
        y = labels(name, "target", row["ids"])
        units[name], slices = score_unit(row, y)
        diagnostics[name] = dict(
            slices=slices, relations=relations(pairs(name), y, labels(name, "source", row["source_ids"]))
        )
    agg = aggregate(units, synthetic)
    files = {
        "results_units.json": encode(units),
        "results_aggregate.json": encode(agg),
        "REPORT.md": report(agg),
        "scored_diagnostics.json": encode(diagnostics),
    }
    files["diagnostic_manifest.json"] = encode(
        dict(blind_sha256=expected, files={k: sha(v) for k, v in files.items()}, units=36, predictions=540)
    )
    return files
