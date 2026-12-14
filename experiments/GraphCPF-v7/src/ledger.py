"""Deterministic paired ledgers. Direction means always precede macro means."""

from common import P, D, DIRS, EXP, OLD, ARMS, np, read, encode, sha, require, error, unit, ratio, stats
from moments import thirds, average
from diagnostics import metrics
from scoring import strata
from comparator import PROBES

MEASURES = ("acc", "auc", "nll", "brier", "ece")
FULL = "Fuse/Full"
SLICED = [
    "C",
    "Fuse/Query",
    "Fuse/Source32",
    "Fuse/S16Half",
    "Prior-D",
    "Damp",
    "Fuse/TypeRef",
    *["Probe/" + p + "/Fuse" for p in PROBES],
]
BANDS = strata(DIRS)
KEYS = [(i, s, t) for s, t in DIRS for i in range(3)]


def definitions():
    books = {str(i): [] for i in range(1, 7)}
    terms = {}

    def add(book, left, right):
        name = left + " - " + right
        terms[name] = {left: 1, right: -1}
        books[str(book)].append(name)
        return name

    for a in ARMS:
        r, f = "R/" + a, "Fuse/" + a
        add(1, r, "C")
        books["5"].extend([add(1, f, "C"), add(1, f, r)])
    for p in ("R", "Fuse"):
        f, q, x, h, t = [p + "/" + a for a in ARMS]
        add(1, f, q)
        add(2, f, x)
        add(2, f, h)
        add(2, x, h)
        u, v = [f"Swap/Source32/{k}/{p}" for k in ("01", "10")]
        for k, coefs in dict(
            T0=[-1, 0, 1, 0],
            T1=[0, -1, 0, 1],
            I0=[-1, 1, 0, 0],
            I1=[0, 0, -1, 1],
            J=[1, -1, -1, 1],
            train=[-0.5, -0.5, 0.5, 0.5],
            inference=[-0.5, 0.5, -0.5, 0.5],
        ).items():
            name = p + "/" + k
            books["2"].append(name)
            terms[name] = {a: c for a, c in zip((x, u, v, f), coefs) if c}
        add(3, f, t)
        add(3, t, q)
        probes = [f"Probe/{k}/{p}" for k in PROBES]
        for k in probes:
            add(4, f, k)
        add(4, probes[2], probes[1])
    for a in OLD[1:]:
        add(6, FULL, a)
    return terms, books


TERMS, BOOKS = definitions()


def effects(a, b, y):
    old, new = a > 0.5, b > 0.5
    before, after = old == y, new == y
    fix, breaks = int((~before & after).sum()), int((before & ~after).sum())
    n = len(y)
    if n:
        error((fix - breaks) * 100 / n, 100 * after.mean() - 100 * before.mean(), absolute=True)
    return dict(
        n=n,
        correct=int(after.sum()),
        wrong=int((~after).sum()),
        fixed=fix,
        broken=breaks,
        net=fix - breaks,
        flips=fix + breaks,
        fp=int((new & (y == 0)).sum()),
        fn=int((~new & (y == 1)).sum()),
        actual=ratio(y.sum(), n),
        predicted=ratio(new.sum(), n),
        repair_rate=ratio(fix, (~before).sum()),
        damage_rate=ratio(breaks, before.sum()),
        damage_all=ratio(breaks, n),
        damage_flips=ratio(breaks, fix + breaks),
    )


def complement(p, m, y, a):
    c, r, f = p["C"] > 0.5, p["R/" + a] > 0.5, p["Fuse/" + a] > 0.5
    diff = c != r
    left, right = abs(m["C"]), abs(m["R/" + a])
    mask = diff & (left != right)
    ok, good = c == y, r == y
    return dict(
        both=int((ok & good).sum()),
        neither=int((~ok & ~good).sum()),
        only_C=int((ok & ~good).sum()),
        only_R=int((~ok & good).sum()),
        posthoc_oracle=float((ok | good).mean()),
        disagree=int(diff.sum()),
        agreement=int((~diff).sum()),
        disagreement_acc_pct={
            k: ratio(100 * (v[diff] == y[diff]).sum(), diff.sum())
            for k, v in dict(C=c, R=r, Fuse=f).items()
        },
        larger_n=int(mask.sum()),
        follow_larger=ratio((f[mask] == np.where(left > right, c, r)[mask]).sum(), mask.sum()),
        follow_R=ratio((f[diff] == r[diff]).sum(), diff.sum()),
    )


def masks(row, p, m):
    n = len(row["ids"])
    near = abs(m["C"]) <= 0.5
    high = np.maximum(p["C"], 1 - p["C"]) >= 0.9
    rho = np.asarray(row["rho"], float)
    by_size = thirds(row["sizes"], row["ids"])
    return dict(
        all=np.arange(n),
        **by_size,
        near=np.flatnonzero(near),
        high=np.flatnonzero(high),
        other=np.flatnonzero(~(near | high)),
        empty=np.flatnonzero(~np.isfinite(rho)),
        **{
            f"rho_{i}": np.flatnonzero((rho >= i / 4) & (rho < ((i + 1) / 4 if i < 3 else 1.01))) for i in D
        },
    )


def check_algebra(x):
    errors = []
    for path in ("R", "Fuse"):

        def d(a, b):
            return x[path + "/" + a + " - " + (b if b == "C" else path + "/" + b)]

        def z(k):
            return x[path + "/" + k]

        total = d("Full", "Source32")
        pairs = [
            (d("Full", "C"), d("Full", "Query") + d("Query", "C")),
            (d("Full", "Query"), d("Full", "TypeRef") + d("TypeRef", "Query")),
            (total, d("Full", "S16Half") - d("Source32", "S16Half")),
            (total, z("T0") + z("I1")),
            (total, z("T1") + z("I0")),
            (total, z("T0") + z("I0") + z("J")),
            (total, z("train") + z("inference")),
        ]
        errors.extend(error(a, b, absolute=True)["absolute"] for a, b in pairs)
    return max(errors)


def score_unit(row, y):
    p = {k: np.asarray(v) for k, v in row["prob"].items()}
    m = {k: np.asarray(v) for k, v in row["margin"].items()}
    slices = {}
    for label, ids in masks(row, p, m).items():
        q = {k: v[ids] for k, v in p.items()}
        yy = y[ids]
        scores = {k: {**metrics(v, yy), **effects(q["C"], v, yy)} for k, v in q.items()}
        slices[label] = dict(
            scores=scores,
            full_vs={k: effects(q[k], q[FULL], yy) for k in SLICED},
            unmatched=stats(1 - np.asarray(row["rho"], float)[ids]),
            prediction_shift=stats(q[FULL] - q["C"]),
        )
    scores = slices.pop("all")
    pairs = {}
    for metric in MEASURES:
        values = {k: r[metric] for k, r in scores["scores"].items()}
        result = {
            key: (
                sum(values[a] * c for a, c in terms.items())
                if all(values[a] is not None for a in terms)
                else None
            )
            for key, terms in TERMS.items()
        }
        if all(v is not None for v in result.values()):
            scores.setdefault("algebra_error", {})[metric] = check_algebra(result)
        pairs[metric] = result
    swaps = {}
    for path in ("R", "Fuse"):
        cells = [path + "/Source32", f"Swap/Source32/01/{path}", f"Swap/Source32/10/{path}", path + "/Full"]
        swaps[path] = {
            a + " to " + b: effects(p[a], p[b], y)
            for a, b in (
                (cells[0], cells[1]),
                (cells[0], cells[2]),
                (cells[1], cells[3]),
                (cells[2], cells[3]),
                (cells[0], cells[3]),
            )
        }
    return dict(
        **scores,
        slices=slices,
        paired=pairs,
        swaps=swaps,
        complement={a: complement(p, m, y, a) for a in ARMS},
    )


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
    table = P["disrfm_table22"]["directions"]
    gaps = {}
    for a in OLD + ["R/Full", "Fuse/Query", "Fuse/Source32", FULL]:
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
                (r["mean"], agg["D64/" + a][metric][key]["mean"], key)
                for key, r in models[a][metric].items()
            )
            for x, y, k in pairs:
                require(
                    abs(x - y) < 1e-10,
                    f"historical discrepancy {a} {k} {metric} {x} {y}; check ID order, probability precision and ties",
                )
                peak = max(peak, abs(x - y))
                count += 1
    return dict(max_abs=peak, checks=count)


def verdict(comp, gaps):
    active = True
    out = {}
    for j, arms in enumerate(
        [["C"], ["Fuse/Query"], ["Fuse/Source32", "Fuse/S16Half"], ["Fuse/TypeRef"], ["Prior-D"]], 1
    ):
        results = {}
        for a in arms:
            low, high = comp[FULL + " - " + a]["acc"]["macro"]["ci"]
            results[a] = "gain" if low > 0 else "degradation" if high < 0 else "no established gain"
        passed = all(x == "gain" for x in results.values())
        out["Q" + str(j)] = dict(
            components=results,
            positive=passed,
            role="secondary unadjusted" if j == 5 else "gate" if active else "descriptive",
        )
        active = active and passed
    out["Q5"]["reached_H"] = gaps[FULL]["DisRFM-H"]["macro"]["gap"] >= 0
    return out


def aggregate(units, synthetic):
    require(set(units) == {unit(*k) for k in KEYS})
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    rows = [units[unit(*key)] for key in KEYS]
    models = {
        a: {m: summarize([r["scores"][a][m] for r in rows], draw, m, False) for m in MEASURES}
        for a in P["keys"]
    }
    hist = None if synthetic else replay(units, models)
    comp = {
        a: {
            m: summarize([r["paired"][m][a] for r in rows], draw, m, True, a.endswith("/J"))
            for m in MEASURES
        }
        for a in TERMS
    }
    gaps = external(models)
    totals = {
        a: {
            k: sum(r["scores"][a][k] for r in rows)
            for k in ("n", "correct", "wrong", "fixed", "broken", "net", "fp", "fn", "flips")
        }
        for a in models
    }
    slices = {}
    for bucket in rows[0]["slices"]:
        sub = [r["slices"][bucket] for r in rows]
        # All keys use the same fixed mask. Single-class AUC is absent for both sides.
        slices[bucket] = {}
        for a in SLICED:
            group = {}
            for m in ("acc", "auc", "nll"):
                vals = [(r["scores"][FULL][m], r["scores"][a][m]) for r in sub]
                group[m] = summarize(
                    [x - y if x is not None and y is not None else None for x, y in vals],
                    draw,
                    m,
                    True,
                    compact=True,
                )
            group["counts"] = {
                key: {
                    k: sum(r["full_vs"][a][k] for r, (_, s, t) in zip(sub, KEYS) if (s, t) in dirs)
                    for k in ("n", "fixed", "broken", "net")
                }
                for key, dirs in BANDS.items()
            }
            slices[bucket][a] = group
    return dict(
        models=models,
        comparisons=comp,
        accounts=BOOKS,
        terms=TERMS,
        disrfm=gaps,
        questions=verdict(comp, gaps),
        historical=hist,
        graph_occurrences=totals,
        slice_full_minus=slices,
        coverage=dict(units=36, predictions=972, fits=108),
        worst=min(list(BANDS)[7:], key=lambda k: comp[FULL + " - C"]["acc"][k]["mean"]),
    )


def fmt(v):
    if v is None:
        return "—"
    s = f"{v:.5f}"
    return "0.00000" if s == "-0.00000" else s


def markdown(agg, diagnostics):
    lines = [
        "# GraphCPF V7 · Mutagenicity Edge Shift D64",
        "",
        "K=0 transductive. Primary endpoint is direction-macro ACC (%). Differences are left minus right. Cluster intervals cover seed variation on fixed tasks only. Secondary contrasts are unadjusted. No external significance or generalization claim.",
        "",
        "|Question|Role|Full minus|ACC pp|95% CI|Finding|",
        "|---|---|---|---:|---|---|",
    ]
    for q, row in agg["questions"].items():
        for a, result in row["components"].items():
            r = agg["comparisons"][FULL + " - " + a]["acc"]["macro"]
            lines.append(f"|{q}|{row['role']}|{a}|{fmt(r['mean'])}|{', '.join(map(fmt,r['ci']))}|{result}|")
    lines += [
        "",
        f"Gap to DisRFM-H (pp) {fmt(agg['disrfm'][FULL]['DisRFM-H']['macro']['gap'])}. Worst transfer vs C {agg['worst']}.",
        "",
        "|Macro|ACC %|AUC %|NLL|Brier|ECE|Fixed vs C|Broken vs C|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, v in agg["models"].items():
        e = agg["graph_occurrences"][a]
        lines.append(
            "|"
            + a
            + "|"
            + "|".join(fmt(v[m]["macro"]["mean"]) for m in MEASURES)
            + f"|{e['fixed']}|{e['broken']}|"
        )
    for path in ("R", "Fuse"):
        cols = ["C", *[path + "/" + a for a in ARMS], "Prior-D"]
        lines += [
            "",
            f"## {path} ACC (%)",
            "",
            "|Stratum|" + "|".join(cols) + "|Full − C|H gap (Fuse)|",
            "|---|" + "---:|" * (len(cols) + 2),
        ]
        for k in BANDS:
            lines.append(
                "|"
                + k
                + "|"
                + "|".join(fmt(agg["models"][a]["acc"][k]["mean"]) for a in cols)
                + "|"
                + fmt(agg["comparisons"][path + "/Full - C"]["acc"][k]["mean"])
                + "|"
                + fmt(agg["disrfm"][FULL]["DisRFM-H"][k]["gap"])
                + "|"
            )
    lines += [
        "",
        "## Cross-domain differences",
        "",
        "Negative cosines describe aggregate directions only. Coverage is an association. Fixed interventions change inference inputs. Swap effects include distribution changes.",
        "",
        "|Direction|d|ρd|v|mixed|Full − DropD pp|Fixed|Broken|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in diagnostics["cosines"].items():
        diff = agg["comparisons"][FULL + " - Probe/DropD/Fuse"]["acc"][k]["mean"]
        e = agg["dropD_counts"][k]
        lines.append(
            "|"
            + k
            + "|"
            + "|".join(fmt(v[a]["mean"]) for a in ("d", "rho_d", "v", "mixed"))
            + f"|{fmt(diff)}|{e['fixed']}|{e['broken']}|"
        )
    lines += [
        "",
        "[Unit slices, swaps and disagreement](results_units.json) · [Six accounts and sensitivity](results_aggregate.json) · [Blind diagnostics](diagnostic_summary.json)",
        "",
    ]
    return "\n".join(lines).encode()


def render(payloads, labels, blind, diagnostics, synthetic):
    units = {k: score_unit(row, labels(k, row["ids"])) for k, row in payloads.items()}
    agg = aggregate(units, synthetic)
    agg["dropD_counts"] = {
        k: {
            key: sum(
                units[unit(i, s, t)]["full_vs"]["Probe/DropD/Fuse"][key] for i in range(3) for s, t in dirs
            )
            for key in ("n", "fixed", "broken")
        }
        for k, dirs in BANDS.items()
    }
    agg["cosines"] = diagnostics["cosines"]
    files = {
        "results_units.json": encode(units),
        "results_aggregate.json": encode(agg),
        "REPORT.md": markdown(agg, diagnostics),
    }
    files["diagnostic_manifest.json"] = encode(
        dict(
            blind_sha256=blind,
            units=36,
            predictions=972,
            keys=27,
            fits=108,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    return files
