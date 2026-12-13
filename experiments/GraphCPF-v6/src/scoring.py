"""Deterministic paired reporting over fixed checkpoint clusters."""
import json
from pathlib import Path

import numpy as np

from assets import EXPERIMENTS, archived_json, unit_key
from diagnostics import metrics, score_diagnostics
from graphcpf_entry import json_bytes

MEASURES = ("acc", "auc", "nll", "brier", "ece")
V3 = "V3_g0p01_C_T"
PRIOR_HISTORY = "GraphCPF-prior/reports/results_aggregate.json"


def strata(directions):
    return {
        "macro": directions,
        "upscale": [d for d in directions if d[0] > d[1]],
        "downscale": [d for d in directions if d[0] < d[1]],
        **{f"source_M{s}": [d for d in directions if d[0] == s] for s in range(4)},
        **{f"M{s}->M{t}": [(s, t)] for s, t in directions},
    }


def account_definitions(config):
    def arm(width, name):
        return f"D{width}/{name}"

    books = {name: {} for name in ("prediction_path", "target_context", "edge_matching",
                                    "max_and_damping", "width", "performance_position")}

    def add(book, name, positive, negative):
        books[book][name] = [*((k, 1) for k in positive), *((k, -1) for k in negative)]

    for width in (64, 128):
        path = ("A0", "A_mu", "M_ref", "B_pair", "C", "V6")
        for book, pairs in (
            ("prediction_path", [*zip(path[1:], path), ("B_can", "M_ref"), ("Relation", "A_mu"),
                                 *(("Relation", x) for x in ("Node", "Edge", "Mean", "Max"))]),
            ("target_context", [("V6", "OT-direct"), ("G-context", "G-direct"),
                                ("V6", "OneHop"), ("OneHop", "OT-direct")]),
            ("edge_matching", [("OT-direct", "G-direct"), ("V6", "G-context"), ("V6", "H-match")]),
            ("max_and_damping", [("V6", "NoMax"), ("V6", "Q-only"), ("Damp", "V6"), ("Damp", "C")]),
        ):
            for a, b in pairs:
                add(book, f"D{width}/{a}-{b}", [arm(width, a)], [arm(width, b)])
        add("edge_matching", f"D{width}/OT-context interaction", [arm(width, "V6"), arm(width, "G-direct")],
            [arm(width, "OT-direct"), arm(width, "G-context")])
    for name in config["main_models"]:
        add("width", f"{name}/128-64", [arm(128, name)], [arm(64, name)])
    for control in ("C", "OT-direct", "H-match"):
        add("width", f"increment 128-64 over {control}", [arm(128, "V6"), arm(64, control)],
            [arm(64, "V6"), arm(128, control)])
    f = {(64, 64): "D64/V6", (128, 128): "D128/V6",
         (64, 128): "Cross-B64-N128", (128, 64): "Cross-B128-N64"}
    for width in (64, 128):
        add("width", f"network effect at base {width}", [f[width, 128]], [f[width, 64]])
        add("width", f"base effect at network {width}", [f[128, width]], [f[64, width]])
    add("width", "crossed base-network interaction", [f[128,128], f[64,64]], [f[128,64], f[64,128]])
    for a, b in (("V6", "C_T"), ("V6", "Prior-D"), ("V6", "Prior-N"), ("V6-T", "C_T"),
                 ("V6-Prior-D", "Prior-D")):
        add("performance_position", f"D64/{a}-{b}", [arm(64, a)], [arm(64, b)])
    add("performance_position", "calibrated increment minus original increment",
        ["D64/V6-Prior-D", "D64/C"], ["D64/Prior-D", "D64/V6"])
    return books


def wtl(values, measure):
    finite = np.asarray([v for v in values if v is not None])
    if measure in ("nll", "brier", "ece"):
        finite = -finite
    return [int((finite > 1e-12).sum()), int((np.abs(finite) <= 1e-12).sum()),
            int((finite < -1e-12).sum())]


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def summarize(rows, directions, samples, measure, *, paired):
    matrix = {d: np.asarray([np.nan if rows[i, *d] is None else rows[i, *d] for i in range(3)])
              for d in directions}
    if not matrix:
        return dict(mean=None, ci=None, n_units=0, n_directions=0)
    direction = {d: mean([x for x in v if np.isfinite(x)]) for d, v in matrix.items()}
    boot = np.stack([v[samples[s]] for (s, _), v in matrix.items()], axis=0)
    # Nulls occur only when AUC is undefined in all seeds of a synthetic direction.
    with np.errstate(invalid="ignore", divide="ignore"):
        dir_trials = np.nansum(boot, axis=2) / np.isfinite(boot).sum(axis=2)
        trials = np.nansum(dir_trials, axis=0) / np.isfinite(dir_trials).sum(axis=0)
    trials = trials[np.isfinite(trials)]
    seeds = [mean([v[k] for v in matrix.values() if np.isfinite(v[k])]) for k in range(3)]
    finite = [v for v in seeds if v is not None]
    src = {f"M{s}": mean([v for d, v in direction.items() if d[0] == s]) for s in range(4)}
    leave = {f"M{s}": mean([v for d, v in direction.items() if d[0] != s]) for s in range(4)}
    result = dict(mean=mean(list(direction.values())), ci=np.quantile(trials, [.025, .975]).tolist() if len(trials) else None,
                  n_units=sum(int(np.isfinite(v).sum()) for v in matrix.values()),
                  n_directions=sum(v is not None for v in direction.values()), seeds=seeds,
                  seed_range=[min(finite), max(finite)] if finite else None, by_source=src, leave_one_source=leave)
    if paired:
        result["direction_wtl"] = wtl(list(direction.values()), measure)
        result["unit_wtl"] = wtl([x for v in matrix.values() for x in v if np.isfinite(x)], measure)
    return result


def accounts(config, scores):
    directions = [(s, t) for s in config["domains"] for t in config["domains"] if s != t]
    split = strata(directions)
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    arms = sorted(next(iter(scores.values())))

    def aggregate(combination, paired):
        out = {}
        for measure in MEASURES:
            rows = {}
            for key, unit in scores.items():
                values = [(unit[arm][measure], sign) for arm, sign in combination]
                rows[key] = sum(value * sign for value, sign in values) if all(value is not None for value, _ in values) else None
            out[measure] = {name: summarize(rows, subset, draws, measure, paired=paired)
                            for name, subset in split.items()}
        return out

    comparisons = account_definitions(config)
    tables = {book: {name: aggregate(terms, True) for name, terms in rows.items()}
              for book, rows in comparisons.items()}
    absolutes = {arm: aggregate([(arm, 1)], False) for arm in arms}
    geography = {}
    baseline = config["disrfm_table22"]["directions"]
    selected = [f"D{w}/{a}" for w in (64, 128) for a in ("C", "V6", "Damp")]
    selected += [f"D64/{a}" for a in config["calibrated_models"]]
    for arm in selected:
        geography[arm] = {}
        for benchmark in ("DisRFM-E", "DisRFM-H", "DisRFM-S"):
            geography[arm][benchmark] = {}
            for split_name, resolved in split.items():
                covered = [(s, t) for s, t in resolved if f"M{s}->M{t}" in baseline]
                gap = {d: mean([scores[i, *d][arm]["acc"] for i in range(3)])
                       - baseline[f"M{d[0]}->M{d[1]}"][benchmark]["mean_pct"] for d in covered}
                geography[arm][benchmark][split_name] = {"delta_acc_pp": mean(list(gap.values())), "directions": len(covered)}
    for width in (64, 128):
        for unit in scores.values():
            for metric in ("acc", "auc", "nll"):
                v, one, direct = [unit[f"D{width}/{a}"][metric] for a in ("V6", "OneHop", "OT-direct")]
                if all(x is not None for x in (v, one, direct)) and not np.isclose((v-one)+(one-direct), v-direct, rtol=0., atol=1e-12):
                    raise ArithmeticError("target context accounting does not close")
    for unit in scores.values():
        for metric in ("acc", "auc", "nll"):
            a, b, c, d = [unit[a][metric] for a in ("D128/V6", "D64/V6", "D128/C", "D64/C")]
            if all(x is not None for x in (a, b, c, d)) and not np.isclose((c-d)+(a-c)-(b-d), a-b, rtol=0., atol=1e-12):
                raise ArithmeticError("width accounting does not close")
    return {"models": absolutes, "comparisons": tables, "disrfm": geography}


def compare_prior(config, aggregate):
    old = archived_json([PRIOR_HISTORY, config["historical_pins"][PRIOR_HISTORY]])
    for arm, historic in (("Prior-D", "SD"), ("Prior-N", "NS")):
        for measure in ("acc", "nll"):
            rows = aggregate["historical_margin"][f"D64/{arm}"][measure]
            delta = abs(rows["macro"]["mean"] - old["macro"]["C_T"][historic][measure])
            if delta > 1e-5:
                raise ArithmeticError(f"prior replay mismatch for {arm}/{measure}: {delta}")
            for direction, data in old["C_T_directions"][historic].items():
                key = direction if direction.startswith("M") else f"M{direction[0]}->M{direction[-1]}"
                if abs(rows[key]["mean"] - data[measure]) > 1e-5:
                    raise ArithmeticError(f"prior replay mismatch for {arm}/{measure}/{direction}")


def verdicts(aggregate):
    table = aggregate["comparisons"]
    comparisons = (
        table["prediction_path"]["D64/V6-C"],
        table["target_context"]["D64/V6-OT-direct"],
        table["edge_matching"]["D64/V6-H-match"],
        table["width"]["increment 128-64 over C"],
        table["performance_position"]["D64/V6-Prior-D"],
    )
    passed = True
    result = {}
    for number, comparison in enumerate(comparisons, 1):
        summary = comparison["acc"]["macro"]
        lo, hi = summary["ci"]
        outcome = "positive" if lo > 0 else "degradation" if hi < 0 else "uncertain"
        confirmatory = passed if number <= 3 else False
        if number <= 3:
            passed = passed and lo > 0
        result[f"Q{number}"] = {"summary": summary, "outcome": outcome, "fixed_sequence": confirmatory,
                                "interpretation": "descriptive" if number <= 3 and not confirmatory else
                                "secondary_unadjusted" if number > 3 else "confirmatory"}
    return result


def format_number(value):
    return "null" if value is None else f"{0. if abs(value) < .000005 else value:.5f}"


def report(aggregate):
    lines = ["# GraphCPF-v6", "", "Primary metric is ACC % over the twelve fixed directions.",
             "Intervals describe source-checkpoint variation on these tasks.", "",
             "| Question | ΔACC pp | 95% interval | Outcome |",
             "|---|---:|---:|---|"]
    for key, row in aggregate["questions"].items():
        stat = row["summary"]
        ci = ", ".join(map(format_number, stat["ci"]))
        lines.append(f"| {key} | {format_number(stat['mean'])} | [{ci}] | {row['outcome']} ({row['interpretation']}) |")
    q3 = aggregate["questions"]["Q3"]["support_coverage"]["macro"]
    lines += ["", f"Q3 support proportions were {format_number(q3['both'])} for both arms, "
              f"{format_number(q3['only_v6'])} for V6 only, and "
              f"{format_number(q3['only_other'])} for H-match only."]
    lines += ["", "| Model | ACC % | ROC-AUC % | NLL nat |", "|---|---:|---:|---:|"]
    for key, row in aggregate["models"].items():
        cells = [format_number(row[m]["macro"]["mean"]) for m in ("acc", "auc", "nll")]
        lines.append(f"| {key} | {' | '.join(cells)} |")
    lines += ["", "The [aggregate ledger](results_aggregate.json) covers 19 strata and six comparison accounts.",
              "The [unit ledger](results_units.json) includes support, shifts, and error breakdowns.", ""]
    return "\n".join(lines).encode()


def render(config, payloads, read, network, manifest_sha, *, synthetic):
    units = {}
    scores = {}
    legacy = {}
    coverage = {}
    for seed in config["seeds"]:
        for source in config["domains"]:
            for target in config["domains"]:
                if source == target:
                    continue
                key = seed, source, target
                name = unit_key(*key)
                widths = payloads[name]
                target_y = read(target, widths[64]["ids"])
                source_y = read(source, widths[64]["source_ids"])
                entry = {}
                scores[key] = score = {}
                legacy[key] = {}
                coverage[key] = {}
                for width, payload in widths.items():
                    values = {f"D{width}/{arm}": metrics(np.asarray(v), target_y) for arm, v in payload["prob"].items()}
                    score.update(values)
                    original = {arm: metrics(np.asarray(payload["prob"][arm]), target_y, margin=np.asarray(v))
                                for arm, v in payload["margin"].items()}
                    legacy[key].update({f"D{width}/{arm}": row for arm, row in original.items()})
                    clipping = {arm: values[f"D{width}/{arm}"]["nll"] - row["nll"] for arm, row in original.items()}
                    diagnostic = score_diagnostics(payload, target_y, source_y, network(width, name))
                    support = payload["diagnostics"]["h_match"]
                    coverage[key][width] = {name: support[name] for name in ("coverage", "ordinary_network_coverage")}
                    entry[str(width)] = {"scores": values, "historical_margin": original,
                                         "probability_minus_historical_nll": clipping,
                                         "diagnostics": diagnostic, "q3_support": coverage[key][width]}
                for arm, p in widths[64]["cross"].items():
                    score[arm] = metrics(np.asarray(p), target_y)
                entry["cross"] = {arm: score[arm] for arm in widths[64]["cross"]}
                h0, h1 = (np.asarray(widths[w]["h"]) > 0 for w in (64, 128))
                entry["coverage_cross_width"] = {"both": float((h0 & h1).mean()), "only_64": float((h0 & ~h1).mean()),
                                                 "only_128": float((~h0 & h1).mean())}
                units[name] = entry
    aggregate = accounts(config, scores)
    directions = [(s, t) for s in config["domains"] for t in config["domains"] if s != t]
    bands = strata(directions)
    draws = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    aggregate["historical_margin"] = {
        arm: {metric: {name: summarize({unit: rows[arm][metric] for unit, rows in legacy.items()},
                                      members, draws, metric, paired=False)
                       for name, members in bands.items()} for metric in MEASURES}
        for arm in next(iter(legacy.values()))
    }

    def coverage_summary(width, field):
        result = {}
        for name, members in bands.items():
            rows = [unit[width][field] for (_, s, t), unit in coverage.items() if (s, t) in members]
            total = sum(row["n"] for row in rows)
            result[name] = {"n": total, **{key: mean([row[key] / row["n"] for row in rows if row["n"]])
                                           for key in ("both", "only_v6", "only_other", "neither")}}
        return result

    aggregate["q3_support"] = {f"D{width}": {field: coverage_summary(width, field)
                                for field in ("coverage", "ordinary_network_coverage")} for width in (64, 128)}
    if not synthetic:
        compare_prior(config, aggregate)
    aggregate["questions"] = verdicts(aggregate)
    aggregate["questions"]["Q3"]["support_coverage"] = aggregate["q3_support"]["D64"]["coverage"]
    return {"results_units.json": json_bytes(units), "results_aggregate.json": json_bytes(aggregate),
            "REPORT.md": report(aggregate), "diagnostic_manifest.json": json_bytes({"blind_sha256": manifest_sha,
            "unit_count": len(units), "widths": [64, 128], "predictions": sum(map(len, scores.values()))})}
