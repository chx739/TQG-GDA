"""Independent score calculation and deterministic output rendering."""
import numpy as np
from scipy.stats import rankdata

from graphcpf_entry import json_bytes
from graphcpf_storage import directions
from pool_adapt import ADAPTERS
from pool_heads import HEADS, TEMPERATURE_COMBOS, TEMPERATURE_KEY, UPSTREAM, nll
from pool_stages import BASELINE, MAIN, adapt_combos, combo_key

METRICS = ("ACC", "AUC", "NLL")
PRIMARY = "V3_g0p01_C"
B = "V3_g0p01_B"
SEED = 81011


def metrics(m, y):
    pos = y == 1
    p, n = int(pos.sum()), int((~pos).sum())
    if not len(y):
        return dict.fromkeys(METRICS)
    auc = (rankdata(m)[pos].sum() - p * (p + 1) / 2) * 100 / (p * n) if p and n else None
    return {"ACC": float(((m > 0) == y).mean() * 100), "AUC": None if auc is None else float(auc),
            "NLL": nll(m, y)}


def bins(ids, edges):
    return np.array_split(np.lexsort((ids, edges)), 3)


def near(old, new, labels):
    mask = np.abs(old) <= .5
    a, b, y = old[mask] > 0, new[mask] > 0, labels[mask]
    flips = a != b
    fix, break_ = int((flips & (b == y)).sum()), int((flips & (a == y)).sum())
    return {"n": len(y), "flip_rate": float(flips.mean()) if len(y) else None,
            "wrong_to_correct": fix, "correct_to_wrong": break_, "net_correct": fix - break_}


def per_bin(values, labels):
    pred, pos = values > 0, labels == 1
    return {**metrics(values, labels), "n": len(labels), "positive_rate": float(pos.mean()) if len(labels) else None,
            "fp": int((pred & ~pos).sum()), "fn": int((~pred & pos).sum())}


def pools(plan):
    pairs = directions(plan)
    return {"macro": pairs, "upscale": [(s, t) for s, t in pairs if s > t],
            "downscale": [(s, t) for s, t in pairs if s < t],
            **{f"source_M{s}": [(d, t) for d, t in pairs if d == s] for s in plan["domains"]},
            **{f"M{s}->M{t}": [(s, t)] for s, t in pairs}}


def numbers(x):
    return {"wins": int((x > 1e-12).sum()), "ties": int((np.abs(x) <= 1e-12).sum()),
            "losses": int((x < -1e-12).sum())}


def summary(rows, draws, *, paired=False, lower_better=False):
    good_rows = [(source, a) for source, a in rows if np.isfinite(a).any()]
    if not good_rows:
        return {"mean": None, "ci95": None, "directions": 0, "units": 0,
                **({"direction_wtl": numbers(np.array([])), "unit_wtl": numbers(np.array([]))} if paired else {})}
    points = np.array([np.nanmean(a) for _, a in good_rows])
    raw = np.concatenate([a[np.isfinite(a)] for _, a in good_rows])
    samples = np.stack([a[draws[src]] for src, a in good_rows])
    counts = np.isfinite(samples).sum(axis=2)
    means = np.divide(np.nansum(samples, axis=2), counts, where=counts > 0, out=np.full(counts.shape, np.nan))
    n = np.isfinite(means).sum(axis=0)
    macro = np.nansum(means, axis=0)[n > 0] / n[n > 0]
    s = {"mean": float(points.mean()), "ci95": np.quantile(macro, [.025, .975]).tolist() if len(macro) else None,
         "directions": len(points), "units": len(raw)}
    if paired:
        sign = -1 if lower_better else 1
        s.update(direction_wtl=numbers(sign * points), unit_wtl=numbers(sign * raw))
    return s


def model(combo, arm=None):
    return combo_key(combo) + (f"/{arm}" if arm else "")


def comparisons(all_combos):
    accounts = {str(i): {} for i in range(1, 7)}

    def add(account, new, old, *, plus=(), minus=()):
        name = f"{new} - {old}" if not plus else f"({new} - {old}) - ({minus[0]} - {plus[0]})"
        accounts[str(account)][name] = ((new, 1), (old, -1),
                                        *((key, 1) for key in plus), *((key, -1) for key in minus))

    base = model(BASELINE)
    main = model(MAIN)
    ref = model(BASELINE, PRIMARY)
    pairs = [("U1", "U0"), ("U2", "U0"), ("U3", "U0"), ("U1", "U2"), ("U3", "U2")]
    for a, b in pairs:
        add(1, model((a, "R1")), model((b, "R1")))
        for arm in (None, "M_ref", "V3_g0p5_C", PRIMARY, "V4", "V4_u0"):
            add(2, model((a, "R1"), arm), model((b, "R1"), arm))
    for u in UPSTREAM:
        for a, b in (("R2", "R1"), ("R2", "R3"), ("R2", "R3_shared_scale"), ("R4", "R2")):
            add(1, model((u, a)), model((u, b)))
    add(1, base, "historical/A_mu")

    for key in (MAIN, ("U0", "R2"), ("LOCAL", "LOCKED")):
        for arm in (None, *ADAPTERS):
            for other in (BASELINE, (key[0], "R1")):
                add(3, model(key, arm), model(other, arm))
    add(3, model(MAIN, PRIMARY), ref)
    for key in (*all_combos, ("LOCAL", "LOCKED")):
        for a, b in (("M_ref", None), (PRIMARY, "M_ref"), (PRIMARY, B),
                     ("V4", "M_ref"), ("V4", "V4_S_corr"), ("V4_ST_corr", "V4_S_corr"),
                     ("V4", "V4_ST_corr"), ("V4", "V4_u0"), ("V3_g0p5_C", "V3_g0p5_B"),
                     ("V3_g0p5_C", "M_ref")):
            add(4, model(key, a), model(key, b))
        add(4, model(key, PRIMARY), model(key, B), plus=(model(BASELINE, B),), minus=(ref,))
    for key in TEMPERATURE_COMBOS:
        add(5, model(key, TEMPERATURE_KEY), model(key, PRIMARY))
        add(5, model(key, TEMPERATURE_KEY), model(key, "V3_g0p5_C"))
    add(6, main, base)
    add(6, model(MAIN, PRIMARY), ref)
    return accounts


def compute(plan, units, labels, lock, blind_digest, lock_digest):
    rng = np.random.default_rng(SEED)
    k = len(plan["seeds"])
    draws = {s: rng.integers(k, size=(plan["settings"]["bootstrap_replicates"], k)) for s in plan["domains"]}
    source_choices = {s: tuple(lock["sources"][str(s)]["local"]) for s in plan["domains"]}
    all_combos = sorted({p for s in source_choices.values() for p in adapt_combos(s)})
    acts = comparisons(all_combos)
    unit_stats, diagnostics = {}, {}
    stripped = {}
    focus = ("M3->M1", "M2->M3", "M3->M0")

    for name, row in sorted(units.items()):
        s, t, seed = (row[x] for x in ("source", "target", "seed"))
        y = labels[t]
        local = source_choices[s]
        m = {**{a: np.asarray(v) for a, v in row["grid"].items()},
             **{f"{combo}/{arm}": np.asarray(values) for combo, arms in row["adaptation"].items()
                for arm, values in arms.items()},
             "historical/A_mu": np.asarray(row["historical"]["A_mu"])}
        for arm in (None, *ADAPTERS):
            m[model(("LOCAL", "LOCKED"), arm)] = m[model(local, arm)]
            m[model(("LOCAL", "R1"), arm)] = m[model((local[0], "R1"), arm)]
        for combo in TEMPERATURE_COMBOS:
            old, new = m[model(combo, PRIMARY)], m[model(combo, TEMPERATURE_KEY)]
            if not np.array_equal(old > 0, new > 0) or not np.array_equal(rankdata(old), rankdata(new)):
                raise ArithmeticError(f"temperature changed category or rank: {name} {combo}")
        unit_stats[s, t, seed] = {tag: metrics(values, y) for tag, values in m.items()}
        stripped[name] = unit_stats[s, t, seed]
        diffs = {key: terms for acct in acts.values() for key, terms in acct.items()
                 if len(terms) == 2 and all(tag in m for tag, _ in terms)}
        edges = np.asarray(row["edge_counts"])
        ids = np.asarray(row["ids"])
        ordered = bins(ids, edges)
        diagnostics[name] = {"near_threshold": {key: near(m[terms[1][0]], m[terms[0][0]], y)
                                                 for key, terms in diffs.items()},
                             "historical_new_fit_max_abs": float(np.max(np.abs(m["U0+R1"] - m["historical/A_mu"])))}
        diagnostics[name]["edge_bins"] = {
            tag: {"ids": ids[idx].tolist(), "min_edges": int(edges[idx].min()) if len(idx) else None,
                  "max_edges": int(edges[idx].max()) if len(idx) else None,
                  "scores": {key: per_bin(margin[idx], y[idx]) for key, margin in m.items()},
                  "near_threshold": {key: near(m[terms[1][0]][idx], m[terms[0][0]][idx], y[idx])
                                     for key, terms in diffs.items()}}
            for tag, idx in zip(("low", "mid", "high"), ordered, strict=True)}

    def evaluate(terms, metric, grid):
        def read(s, t, seed):
            stat = unit_stats[s, t, seed]
            values = [stat.get(name, {}).get(metric) for name, _ in terms]
            if any(v is None for v in values):
                return np.nan
            return sum(v * sign for v, (_, sign) in zip(values, terms, strict=True))
        return [(s, np.array([read(s, t, seed) for seed in plan["seeds"]])) for s, t in grid]

    output = {}
    tags = sorted({tag for measures in unit_stats.values() for tag in measures})
    table = plan["disrfm_table22"]
    strata = pools(plan)

    def community_reference(grid):
        if grid == strata["macro"]:
            return table["macro_mean_pct"]
        return {key: float(np.mean([table["directions"][f"M{s}->M{t}"][key]["mean_pct"] for s, t in grid]))
                for key in table["macro_mean_pct"]}

    for stratum, grid in strata.items():
        accuracy_rows = {tag: evaluate(((tag, 1),), "ACC", grid) for tag in tags}
        scores = {tag: {metric: summary(accuracy_rows[tag] if metric == "ACC"
                                       else evaluate(((tag, 1),), metric, grid), draws)
                        for metric in METRICS} for tag in tags}
        accounts = {account: {tag: {metric: summary(evaluate(expr, metric, grid), draws, paired=True,
                                                   lower_better=metric == "NLL")
                                    for metric in METRICS} for tag, expr in pairs.items()}
                    for account, pairs in acts.items()}
        community = community_reference(grid)
        covered, gaps = {}, {}
        for tag in tags:
            accuracy = scores[tag]["ACC"]
            if accuracy["mean"] is None:
                continue
            observed = [pair for pair, (_, values) in zip(grid, accuracy_rows[tag], strict=True)
                        if np.isfinite(values).any()]
            reference = community_reference(observed)
            covered[tag] = [f"M{s}->M{t}" for s, t in observed]
            gaps[tag] = {key: accuracy["mean"] - value for key, value in reference.items()}
        accounts["6"]["community_ACC_gaps_pp"] = gaps
        accounts["6"]["community_ACC_directions"] = covered
        output[stratum] = {"scores": scores, "accounts": accounts, "community_ACC_pct": community}

    m = output["macro"]
    gate_1 = m["accounts"]["2"][f"U1+R1/{PRIMARY} - U0+R1/{PRIMARY}"]["ACC"]
    gate_2 = m["accounts"]["3"][f"U1+R2/{PRIMARY} - U0+R1/{PRIMARY}"]["ACC"]
    gates = {str(i): {**gate, "observed_gain": bool(gate["ci95"][0] > 0)}
             for i, gate in enumerate((gate_1, gate_2), 1)}
    main_acc = m["scores"][model(MAIN, PRIMARY)]["ACC"]["mean"]
    benchmark = table["macro_mean_pct"]["DisRFM-H"]
    gates["3"] = {"ACC": main_acc, "DisRFM-H": benchmark, "reaches": main_acc >= benchmark}
    aggregate = {"schema": 1, "blind_sha256": blind_digest, "stage1a_sha256": lock_digest,
                 "global_development_only": lock["global_development_only"], "strata": output,
                 "gates": gates, "units": stripped}
    report = ["# GraphCPF-pool-readout", "", f"Blind SHA-256 `{blind_digest}`.", "",
              f"Stage 1A SHA-256 `{lock_digest}`.", "", "## Primary decisions", ""]
    for i in ("1", "2"):
        g = gates[i]
        status = "观察到统计确定增益" if g["observed_gain"] else "未观察到统计确定增益（区间跨零）"
        report.append(f"- 门槛 {i}  {g['mean']:.6f} pp, 95% CI [{g['ci95'][0]:.6f}, {g['ci95'][1]:.6f}] pp。{status}。")
    status = "达到公开标尺" if gates["3"]["reaches"] else "低于公开标尺"
    report.extend([f"- 门槛 3  {main_acc:.6f}% 对照 DisRFM-H {benchmark:.4f}%。{status}。", ""])
    report.extend(["## 基础读出 20 + 4 格", "", "| Model | ACC % | AUC % | NLL nat |",
                   "| --- | ---: | ---: | ---: |"])
    for u in UPSTREAM:
        for r in ("R0", *HEADS, "R3_shared_scale"):
            tag = model((u, r))
            values = [m["scores"][tag][key]["mean"] for key in METRICS]
            report.append("| " + " | ".join([tag, *("—" if v is None else f"{v:.6f}" for v in values)]) + " |")
    report.append("")
    for account, pairs in m["accounts"].items():
        report.extend([f"## 账 {account}", "", "| Comparison | ACC pp | AUC pp | NLL nat |",
                       "| --- | ---: | ---: | ---: |"])
        for name, scores in pairs.items():
            if name in ("community_ACC_gaps_pp", "community_ACC_directions"):
                continue
            columns = ["—" if scores[key]["mean"] is None else f"{scores[key]['mean']:.6f}" for key in METRICS]
            report.append("| " + " | ".join((name, *columns)) + " |")
        if account == "6":
            report.extend(["", "| Model | Covered directions | DisRFM-E pp | DisRFM-H pp | DisRFM-S pp |",
                           "| --- | ---: | ---: | ---: | ---: |"])
            for tag, diff in pairs["community_ACC_gaps_pp"].items():
                count = len(pairs["community_ACC_directions"][tag])
                report.append("| " + " | ".join([tag, str(count), *(f"{diff[f'DisRFM-{stem}']:.6f}" for stem in "EHS")]) + " |")
        report.append("")
    report.extend(["## 重点方向边数分桶", "", "| Direction | Bin | Baseline ACC | Main ACC | Δ ACC pp |",
                   "| --- | --- | ---: | ---: | ---: |"])
    for direction in focus:
        s, t = (int(d[1:]) for d in direction.split("->"))
        for name in ("low", "mid", "high"):
            rows = [stat["edge_bins"][name]["scores"] for unit, stat in diagnostics.items()
                    if units[unit]["source"] == s and units[unit]["target"] == t]
            a = np.mean([r[model(BASELINE, PRIMARY)]["ACC"] for r in rows])
            b = np.mean([r[model(MAIN, PRIMARY)]["ACC"] for r in rows])
            report.append(f"| {direction} | {name} | {a:.6f} | {b:.6f} | {b-a:.6f} |")
    report.extend(["", "Positive temperature scaling preserved every predicted class and rank.", ""])
    diag = {"schema": 1, "blind_sha256": blind_digest, "units": diagnostics, "focus_directions": focus}
    return {"results_aggregate.json": json_bytes(aggregate), "diagnostic_summary.json": json_bytes(diag),
            "REPORT.md": ("\n".join(report) + "\n").encode()}
