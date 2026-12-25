"""Per-registration V27 reports. Only for independent post-freeze roles."""

import csv
import gzip
import io
import json
import re
from pathlib import Path

import numpy as np

from v27_scan import prefix
from v27_score import (ALIASES, ALL_KEYS, CORE, DEFAULT, DIRECTIONS, F_KEYS, G_KEYS, HEADS,
                       INDEX, METRICS, REPEATS, SEEDS, SOURCES, _compact_metrics, _layout,
                       load_block, require)


TIE = 1e-7
HERE = Path(__file__).resolve()
PLAN = json.loads((HERE.parents[1]/"configs"/"plan.json").read_bytes())
NA = float("nan")


def _field(v):
    if isinstance(v, (float, np.floating)):
        return "NA" if np.isnan(v) else format(v, ".15g")
    return v


def table(path, rows):
    """Stream records, fixing line endings, gzip mtime and gzip file name."""
    with path.open("xb") as raw:
        sink = gzip.GzipFile(fileobj=raw, filename="", mode="wb", compresslevel=3,
                             mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(sink, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            header = None
            for row in rows:
                if header is None:
                    header = tuple(row)
                    writer.writerow(header)
                require(tuple(row) == header, "inconsistent report schema")
                writer.writerow(map(_field, row.values()))


def _identity(s, t, seed=None):
    info = dict(source=s, target=t)
    if seed is not None:
        info["seed"] = seed
    return info


def _candidate_diagnostics(block, y, i, actual):
    """Reconstruct gains of already frozen candidates. Never export argmax."""
    key = CORE[i]
    if key not in block["diag"]:
        return dict.fromkeys(("max_abs_Ghat_error_pp", "max_abs_U_error_pp",
                              "oracle_gain_pp", "BACC_safe_oracle_gain_pp", "regret_pp"), NA)
    d = block["diag"][key]
    d0 = block["scores"][0] >= 0
    pos, n = int(y.sum()), len(y)
    base_tp = int((d0 & y).sum())
    base_fp = int((d0 & ~y).sum())
    count, upper, safe, err_g, err_u = 0, 0., 0., 0., 0.
    found = block["fallback"][i] == 1
    for ref in d["refs"]:
        order, cuts, gain, u, e = prefix(block["scores"][ref], d["s"], d["o"], d0,
                                         d["r"], d["r_sh"], d["lock"])
        if not len(cuts):
            continue
        count += len(cuts)
        tp = np.cumsum(y[order])[cuts-1]
        more_tp, more_fp = tp - base_tp, cuts - tp - base_fp
        true = 100*(more_tp-more_fp)/n
        upper = max(upper, true.max())
        if 0 < pos < n:
            ok = more_tp*(n-pos) >= more_fp*pos
            safe = max(safe, true[ok].max(initial=0.))
        err_g = max(err_g, np.abs(100*gain-true).max())
        err_u = max(err_u, np.abs(100*u-true).max())
        if not found and ref == block["rank_ref"][i]:
            hit = np.flatnonzero(cuts == block["k"][i])
            require(len(hit) == 1, "selected cut outside feasible set")
            j = hit[0]
            got = np.array([true[j], gain[j], u[j], e[j]])
            want = np.array([actual, block["Ghat"][i], block["U"][i], block["E"][i]])
            require(np.allclose(got, want, atol=1e-11, rtol=0.), "frozen candidate inconsistency")
            found = True
    require(found and upper >= actual and count == block["candidates"][i], "bad candidate set")
    return dict(max_abs_Ghat_error_pp=err_g, max_abs_U_error_pp=err_u, oracle_gain_pp=upper,
                BACC_safe_oracle_gain_pp=safe if 0 < pos < n else NA, regret_pp=upper-actual)


def _same_k(base, y, k, actual):
    order = np.argsort(-base, kind="stable")
    if 0 < k < len(y) and base[order[k-1]] == base[order[k]]:
        return NA, NA
    correct = y[order[:k]].sum() + (~y[order[k:]]).sum()
    threshold = 100*(correct-((base >= 0) == y).sum())/len(y)
    ranking = actual-threshold
    return threshold, ranking


def _diagnostics(block, y, values, identity):
    result = []
    base = block["scores"][0]
    o10, o50, o90 = np.quantile(block["o"], [.1, .5, .9])
    raw = block["r_raw"][96]
    for i, name in enumerate(CORE):
        row = dict(**identity, key=name, n=len(y), **dict(zip(METRICS, values[i])))
        gain = row["G_pp"]
        estimated = bool(block["estimated"][i])
        k = int(block["k"][i])
        g_hat, u, e = (block[m][i] if estimated else NA for m in ("Ghat", "U", "E"))
        thr, rank = _same_k(base, y, k, gain)
        if not np.isnan(thr):
            require(abs((thr+rank)-(row["ACC"]-values[0, 0])) < 1e-10, "equal-k decomposition")
        d = block["diag"].get(name, {})
        r, shrunk = d.get("r", NA), d.get("r_sh", NA)
        ref = block["rank_ref"][i]
        row.update(k0=block["k"][0], k=k, fallback=block["fallback"][i], estimated=int(estimated),
                   rank_ref=ref, threshold=block["threshold"][i],
                   tied_excess=len(y)-np.unique(block["scores"][ref]).size,
                   r_raw=raw, r_S=block["r_S"], r=r, r_sh=shrunk,
                   bf2=block["bf2"][96], events=block["events"][96],
                   o10=o10, o50=o50, o90=o90, o_constant=int(np.ptp(block["o"]) == 0),
                   shrink_penalty_pp=100*np.minimum(0., (shrunk-r)*e),
                   candidates=block["candidates"][i], Ghat_pp=100*g_hat, U_pp=100*u, E=e,
                   Ghat_error_pp=100*g_hat-gain, U_error_pp=100*u-gain,
                   same_k_valid=int(not np.isnan(thr)), threshold_pp=thr, rerank_pp=rank,
                   **_candidate_diagnostics(block, y, i, gain))
        result.append(row)
    return result


def _protection(block, y, identity):
    raw, evidence, prior = block["r_raw"][96], block["bf2"][96], block["r_S"]
    for repeat in REPEATS:
        a, b = (INDEX[f"{repeat}.A{j:02}"] for j in (1, 11))
        protected, plain = (block["scores"][block["rank_ref"][i]] >= block["threshold"][i]
                            for i in (a, b))
        changed = protected != plain
        valid = block["estimated"][a] and block["estimated"][b]
        penalty = min(0., (np.clip((raw+prior)/2, -1, 1)-np.clip(raw, -1, 1))*block["E"][b])
        c = int((changed & (protected == y)).sum())
        h = int((changed & (plain == y)).sum())
        yield dict(**identity, repeat=repeat, valid=int(valid), no_events=int(block["events"][96] == 0),
                   no_evidence=int(evidence == 0), weak=int(0 < evidence < 1e-12),
                   double_saturated=int(raw >= 2-prior or raw <= -2-prior),
                   E_zero=int(block["E"][b] == 0) if valid else NA,
                   triggered=int(penalty < 0) if valid else NA, penalty_pp=100*penalty if valid else NA,
                   decision_changed=int(changed.any()), corrected=c, harmed=h, delta_pp=100*(c-h)/len(y))


def _risk_tables(out, records, protection):
    table(out/"core_units.csv.gz", records)
    table(out/"protection.csv", protection)
    stats, bins = [], []
    for name in CORE:
        rows = [r for r in records if r["key"] == name]
        est = [r for r in rows if r["estimated"]]
        valid = [r for r in rows if r["same_k_valid"]]
        positive = [r for r in est if r["U_pp"] > 0]
        bad = [r for r in positive if r["G_pp"] < 0]
        gains = np.array([r["G_pp"] for r in rows])
        mean = lambda group, key: np.mean([r[key] for r in group]) if group else NA
        stats.append(dict(key=name, n=len(rows), n_risk=len(est), n_positive_U=len(positive),
                          n_false_positive=len(bad), false_rate=len(bad)/len(positive) if positive else NA,
                          false_rate_all_risk=len(bad)/len(est) if est else NA,
                          false_worst_pp=min((r["G_pp"] for r in bad), default=NA),
                          fallback_fraction=np.mean([r["fallback"] != 0 for r in rows]),
                          insufficient=sum(r["fallback"] == 2 for r in rows),
                          negative_fraction=(gains < 0).mean(), worst_pp=gains.min(), best_pp=gains.max(),
                          p05_pp=np.quantile(gains, .05), p95_pp=np.quantile(gains, .95),
                          n_same_k=len(valid), same_k_fraction=len(valid)/len(rows),
                          threshold_pp=mean(valid, "threshold_pp"), rerank_pp=mean(valid, "rerank_pp"),
                          comparable_gain_pp=mean(valid, "G_pp"), all_gain_pp=gains.mean(),
                          **{k: mean(est, k) for k in ("Ghat_error_pp", "U_error_pp", "regret_pp",
                              "oracle_gain_pp", "BACC_safe_oracle_gain_pp", "max_abs_Ghat_error_pp",
                              "max_abs_U_error_pp")}))
        for i, label in enumerate(("0", "(0,0.5]", "(0.5,1]", "(1,2]", "(2,5]", "(5,inf)")):
            group = [r for r in est if np.searchsorted([0, .5, 1, 2, 5], r["U_pp"]) == i]
            bins.append(dict(key=name, U_bin_pp=label, n=len(group), mean_U_pp=mean(group, "U_pp"),
                             mean_G_pp=mean(group, "G_pp"), n_negative=sum(r["G_pp"] < 0 for r in group)))
    table(out/"risk_summary.csv", stats)
    table(out/"calibration.csv", bins)


def _paired(deltas):
    """Last two axes are direction, then full-source seed. Units are pp."""
    directions = deltas.mean(axis=-1)
    seeds = deltas.mean(axis=-2)
    result = dict(delta_pp=directions.mean(axis=-1), seed_std_pp=seeds.std(axis=-1, ddof=1),
                  positive_seeds=(seeds > TIE).sum(axis=-1), wins=(directions > TIE).sum(axis=-1),
                  ties=(np.abs(directions) <= TIE).sum(axis=-1), losses=(directions < -TIE).sum(axis=-1),
                  worst_pp=directions.min(axis=-1), best_pp=directions.max(axis=-1))
    for j, label in enumerate(("source", "target")):
        means = np.stack([directions[..., [pair[j] != d for pair in DIRECTIONS]].mean(axis=-1)
                          for d in range(4)])
        result[f"drop_{label}_min_pp"] = means.min(axis=0)
        result[f"drop_{label}_max_pp"] = means.max(axis=0)
    return result


def _stable(r0, r1, r2):
    return ((r0["delta_pp"] >= .2) & (r0["wins"] >= 8) & (r0["positive_seeds"] >= 7)
            & (r0["worst_pp"] >= -2.) & (r1["delta_pp"] > TIE) & (r2["delta_pp"] > TIE))


def _core_tables(out, means, directions, acc, flags):
    summary, by_dir, by_seed = [], [], []
    for i, name in enumerate(CORE):
        observed = np.isfinite(directions[i, :, METRICS.index("AUROC")])
        summary.append(dict(key=name, n_directions=12, n_binary_directions=int(observed.sum()),
                            **dict(zip(METRICS, means[i])), seed_std_ACC=acc[i].mean(0).std(ddof=1),
                            worst_ACC=directions[i, :, 0].min(), **_paired(acc[i]-acc[0])))
        for j, pair in enumerate(DIRECTIONS):
            by_dir.append(dict(**_identity(*pair), key=name, binary=int(observed[j]),
                               **dict(zip(METRICS, directions[i, j])),
                               delta_F00_pp=(acc[i, j]-acc[0, j]).mean(),
                               delta_F01_pp=(acc[i, j]-acc[1, j]).mean()))
        for j, seed in enumerate(SEEDS):
            by_seed.append(dict(seed=seed, key=name, ACC=acc[i, :, j].mean(),
                                delta_F00_pp=(acc[i, :, j]-acc[0, :, j]).mean(),
                                delta_F01_pp=(acc[i, :, j]-acc[1, :, j]).mean()))
    table(out/"summary.csv", summary)
    table(out/"directions.csv", by_dir)
    table(out/"seeds.csv", by_seed)
    comparisons = [("F01", k) for k in ("F00", "F02", "F03")]
    for repeat in REPEATS:
        keys = [f"{repeat}.A{i:02}" for i in range(1, 23)]
        comparisons.extend((keys[0], k) for k in ["F01", "F00", *keys[1:]])
        comparisons.extend((keys[a-1], keys[b-1]) for a, b in
                           ((4, 5), (4, 6), (7, 8), (7, 9), (11, 12), (2, 16)))
    results, paired_dirs, paired_seeds = [], [], []
    primary = []
    for lhs, rhs in comparisons:
        a, b = INDEX[lhs], INDEX[rhs]
        delta = acc[a]-acc[b]
        stats = _paired(delta)
        valid = (flags[a] != 2) & (flags[b] != 2)
        bacc, auc, extreme = (means[a, i]-means[b, i] for i in (1, 2, 10))
        row = dict(method=lhs, comparator=rhs, **stats,
                   n_valid=int(valid.sum()), valid_subset_pp=delta[valid].mean() if valid.any() else NA,
                   BACC_pp=bacc, AUROC_pp=auc, extreme_pp=100*extreme,
                   class_risk=int(bacc <= -1 or auc <= -1 or 100*extreme >= 5),
                   binary_coverage_complete=int(np.isfinite(auc)),
                   meets_net_win=int(stats["delta_pp"] >= .1 and stats["wins"] >= 7))
        results.append(row)
        if lhs.endswith("A01") and rhs == "F01":
            primary.append(row)
        for j, pair in enumerate(DIRECTIONS):
            paired_dirs.append(dict(method=lhs, comparator=rhs, **_identity(*pair),
                                    delta_pp=delta[j].mean()))
        for j, seed in enumerate(SEEDS):
            paired_seeds.append(dict(method=lhs, comparator=rhs, seed=seed, delta_pp=delta[:, j].mean()))
    table(out/"comparisons.csv", results)
    table(out/"paired_directions.csv", paired_dirs)
    table(out/"paired_seeds.csv", paired_seeds)
    budget = next(r for r in results if r["method"] == "R0.A01" and r["comparator"] == "R0.A22")
    table(out/"primary.csv", [dict(**primary[0], R1_pp=primary[1]["delta_pp"],
                                   R2_pp=primary[2]["delta_pp"], stable=int(_stable(*primary)),
                                   net_win_A22=budget["meets_net_win"])])


def _external(out, reference, means, directions):
    table_id = reference["table"]
    doc = (HERE.parents[3]/"docs"/"disrfm_baseline.md").read_text(encoding="utf-8")
    section = doc.split(f"## Table {table_id}：")[1].split("## ")[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for line in section.splitlines() if line.startswith("| ")]
    labels = rows[0][1:-1]
    order = [tuple(map(int, re.findall(r"\d+", key))) for key in labels]
    require(len(order) == 12 and set(order) == set(DIRECTIONS)
            and rows[0][-1] == "Avg (computed)", "invalid DisRFM direction headers")
    data = {row[0]: [float(cell.split("±")[0]) for cell in row[1:]]
            for row in rows if row[0] in reference["rows"]}
    require(set(data) == {"DisRFM-E", "DisRFM-S", "DisRFM-H"}
            and data["DisRFM-H"][-1] == reference["H_avg"], "invalid reference")
    output = []
    for j, pair in enumerate([*DIRECTIONS, None]):
        idx = order.index(pair) if pair else -1
        measured = directions[:, j, 0] if pair else means[:, 0]
        base = {k: format(v[idx], ".1f" if pair else ".2f") for k, v in data.items()}
        score = {k: measured[INDEX[k]] for k in ("R0.A01", "F01", "F00")}
        gaps = {f"{key}_minus_{r}_pp": value-data[r][idx] for key, value in score.items() for r in data}
        output.append(dict(table=table_id, **_identity(*(pair or ("Avg", "Avg"))),
                           **score, **base, **gaps))
    table(out/"disrfm.csv", output)


def _ranks(values):
    # Rank is defined relative to each row, avoiding non-transitive tie groups.
    return 1 + len(values) - np.searchsorted(np.sort(values), values+TIE, side="right")


def _quartiles(values):
    q1, median, q3 = np.quantile(values, [.25, .5, .75], method="linear")
    return dict(q1=q1, median=median, q3=q3)


def _effects(name, measure, axes, values, axis_rows, interactions, neighbours, keys):
    shape = tuple(len(v) for v in axes.values())
    grid = values.reshape(shape)
    names = list(axes)
    default = [levels.index(PLAN["defaults"][axis]) for axis, levels in axes.items()]
    for j, (axis, levels) in enumerate(axes.items()):
        change = np.diff(grid, axis=j)
        for k in range(len(levels)-1):
            diff = change.take(k, axis=j)
            axis_rows.append(dict(series=name, measure=measure, axis=axis, low=levels[k],
                                  high=levels[k+1], pairs=diff.size, mean=diff.mean(), **_quartiles(diff)))
        for ix in (default[j]-1, default[j]+1):
            if 0 <= ix < len(levels):
                alt = default.copy()
                alt[j] = ix
                neighbours.append(dict(series=name, measure=measure, axis=axis, value=levels[ix],
                                       key=keys[np.ravel_multi_index(tuple(alt), shape)],
                                       delta_pp=grid[tuple(alt)]-grid[tuple(default)]))
    for a, b in (("alpha", "lambda"), ("o_power", "rho"), ("floor", "deploy_W"),
                 ("events", "o_power"), ("updates", "lr"), ("kernel", "projection")):
        if a not in axes or b not in axes:
            continue
        x, y = names.index(a), names.index(b)
        effects = np.moveaxis(np.diff(np.diff(grid, axis=x), axis=y), (x, y), (0, 1))
        for ix, iy in np.ndindex(effects.shape[:2]):
            cell = effects[ix, iy]
            interactions.append(dict(series=name, measure=measure, axis_a=a, axis_b=b,
                                     a_low=axes[a][ix], a_high=axes[a][ix+1],
                                     b_low=axes[b][iy], b_high=axes[b][iy+1],
                                     rectangles=cell.size, interaction_pp=cell.mean()))
    return np.ravel_multi_index(tuple(default), shape)


def _match_fixed():
    g, f = (PLAN["grids"][letter]["axes"] for letter in "GF")
    axes = list(g)
    require(all(f[k] == g[k] for k in f), "mismatched fixed axes")
    coords = np.unravel_index(np.arange(17496), tuple(map(len, g.values())))
    return np.ravel_multi_index(tuple(coords[axes.index(k)] for k in f), tuple(map(len, f.values())))


def _grid_tables(out, means, directions, acc, flags):
    ids = np.arange(len(ALL_KEYS))
    learned = ids[len(CORE):len(CORE)+len(G_KEYS)].reshape(3, -1)
    fixed = ids[len(CORE)+len(G_KEYS):len(CORE)+len(G_KEYS)+len(F_KEYS)]
    source = ids[-len(HEADS)*len(SOURCES):].reshape(-1, len(HEADS))
    match = fixed[_match_fixed()]
    stats = [_paired(acc[ix]-acc[match]) for ix in learned]
    passed = _stable(*stats)
    g_scores = means[learned, 0]
    g_ranks = np.stack([_ranks(scores) for scores in g_scores])
    increments = np.stack([r["delta_pp"] for r in stats])
    increment_ranks = np.stack([_ranks(values) for values in increments])
    table(out/"repeat_stability.csv.gz", (
        dict(key=f"G{i:05}", stable=int(passed[i]), min_ACC=g_scores[:, i].min(),
             ACC_std=g_scores[:, i].std(), min_delta_pp=increments[:, i].min(),
             delta_std_pp=increments[:, i].std(),
             **{f"{r}_{field}": a[j, i] for j, r in enumerate(REPEATS) for field, a in (
                 ("ACC", g_scores), ("rank", g_ranks), ("delta_pp", increments),
                 ("delta_rank", increment_ranks))}) for i in range(len(passed))))
    summary, effects, interactions, neighbours, selected = [], [], [], [], []

    def rows():
        series = [(f"{r}.G", "G", learned[j], match, stats[j]) for j, r in enumerate(REPEATS)]
        series.append(("F", "F", fixed, np.zeros_like(fixed), None))
        for j, head in enumerate(HEADS):
            base = source[:, 1 if head.startswith("R") else 0]
            series.append((f"S.{head}", "S", source[:, j], base, None))
        for name, family, ix, ref, pairs in series:
            if pairs is None:
                pairs = _paired(acc[ix]-acc[ref])
            keys = [ALL_KEYS[i] for i in ix]
            axes = PLAN["grids"][family]["axes"]
            ranks = {}
            for measure, values in (("ACC", means[ix, 0]), ("delta_pp", pairs["delta_pp"])):
                ranks[measure] = _ranks(values)
                default = _effects(name, measure, axes, values, effects, interactions, neighbours, keys)
                winners = np.flatnonzero(ranks[measure] == 1)
                peak = winners[0]
                summary.append(dict(series=name, measure=measure, n=len(ix), default=keys[default],
                                    default_value=values[default], default_rank=ranks[measure][default],
                                    best=values.max(), representative=keys[peak], n_best=len(winners),
                                    gap=values.max()-values[default], **_quartiles(values),
                                    stable_fraction=passed.mean() if family == "G" else NA))
                for label, j in (("default", default), ("peak", peak)):
                    a, b = ix[j], ref[j]
                    measured = acc[a] if measure == "ACC" else acc[a]-acc[b]
                    sensitive = {k: v for k, v in _paired(measured).items() if k.startswith("drop_")}
                    for d, pair in enumerate(DIRECTIONS):
                        selected.append(dict(series=name, measure=measure, role=label, key=keys[j],
                                             comparator=ALL_KEYS[b], **_identity(*pair),
                                             ACC=directions[a, d, 0], delta_pp=(acc[a, d]-acc[b, d]).mean(),
                                             **sensitive))
            for j, i in enumerate(ix):
                yield dict(series=name, key=keys[j], comparator=ALL_KEYS[ref[j]],
                           canonical=ALIASES.get(keys[j], keys[j]),
                           rank_ACC=ranks["ACC"][j], rank_delta=ranks["delta_pp"][j],
                           stable=int(passed[j]) if family == "G" else NA,
                           **dict(zip(METRICS, means[i])), worst_ACC=directions[i, :, 0].min(),
                           binary_directions=np.isfinite(directions[i, :, 2]).sum(),
                           ACC_seed_std=acc[i].mean(axis=0).std(ddof=1),
                           n_fallback=np.count_nonzero(flags[i]), n_insufficient=np.count_nonzero(flags[i] == 2),
                           **{k: v[j] for k, v in pairs.items()})

    table(out/"grid.csv.gz", rows())
    table(out/"grid_summary.csv", summary)
    table(out/"grid_selected_directions.csv", selected)
    table(out/"axis_effects.csv", effects)
    table(out/"interactions.csv", interactions)
    table(out/"neighbours.csv", neighbours)


def _records(out, source, target, seed, paths, y, core_rows, protections):
    info = _identity(source, target, seed)
    values = []
    seen = set()
    lookup = np.full(len(ALL_KEYS), -1, dtype=np.int32)
    fallback = np.empty(len(ALL_KEYS), dtype=np.uint8)
    offset = 0
    for key in SOURCES:
        block = load_block(paths[source, target, seed, key], key)
        data, inv, actions = _compact_metrics(block, y)
        seen.update(actions)
        indexes = _layout(key)[4]
        lookup[indexes] = offset + inv
        fallback[indexes] = block["fallback"]
        offset += len(data)
        values.append(data)
        if key == DEFAULT:
            core_rows.extend(_diagnostics(block, y, data[inv[:len(CORE)]], info))
            protections.extend(_protection(block, y, info))
            events = {f"events_{c}": block["events"][c] for c in (48, 96, 192)}
    require((lookup >= 0).all(), "incomplete key index")
    data = np.vstack(values)
    # Each row of lookup is a zero-based index into data. Per-key fallback
    # flags are kept separately because distinct estimators can choose d0.
    archive = out/f"records_{source}_{target}_{seed}.npz"
    with archive.open("xb") as stream:
        np.savez_compressed(stream, data=data, columns=np.array(METRICS), lookup=lookup,
                            fallback=fallback)
    count = len(ALL_KEYS)-len(ALIASES)
    row = dict(**info, n=len(y), logical=len(ALL_KEYS), aliases=len(ALIASES),
               canonical=count, unique_hard_actions=len(seen), overlap_fraction=1-len(seen)/count,
               **events, missing=0)
    return data[lookup], fallback, row


def report(paths, labels, out, reference):
    out.mkdir(parents=True, exist_ok=False)
    shape = (len(ALL_KEYS), len(DIRECTIONS))
    directions = np.zeros((*shape, len(METRICS)))
    acc = np.empty((*shape, len(SEEDS)))
    flags = np.empty(acc.shape, dtype=np.uint8)
    coverage, core, protection = [], [], []
    for j, (source, target) in enumerate(DIRECTIONS):
        for k, seed in enumerate(SEEDS):
            obs, fb, counts = _records(out, source, target, seed, paths, labels[target],
                                       core, protection)
            coverage.append(counts)
            directions[:, j] += obs
            acc[:, j, k] = obs[:, 0]
            flags[:, j, k] = fb
    directions /= len(SEEDS)
    # Plain means intentionally propagate missing binary-class metrics.
    means = directions.mean(axis=1)
    table(out/"coverage.csv", coverage)
    table(out/"keys.csv.gz", (dict(index=i, key=k, canonical=ALIASES.get(k, k))
                             for i, k in enumerate(ALL_KEYS)))
    _risk_tables(out, core, protection)
    _core_tables(out, means, directions, acc, flags)
    _grid_tables(out, means, directions, acc, flags)
    if reference is not None:
        _external(out, reference, means, directions)
