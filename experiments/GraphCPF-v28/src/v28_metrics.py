"""V28 paired reports and compressed complete grid, after joint blind freeze."""

import csv
import hashlib
import re

import numpy as np

from v28_protocol import CFG, REPO, SEEDS, need, put
from v28_score import (CORE, HEADS, SOURCES, DEFAULT, DIRECTIONS, REPEATS, METRICS, REGISTRY,
                       GRID, G, D, F, S, TOTAL, compact_metrics, load_indexed)


RULE = CFG["verdict"]
TIE = RULE["tie_pp"]
NA = float("nan")
E1 = (3, 4)
E2 = ((3, 6), (8, 3), (8, 6))
PAIRS = (E1, (3, 5), (3, 1), (3, 0), (3, 7), *E2, (8, 2), (8, 9), (9, 2), (5, 1), (1, 0))


def table(path, rows):
    def field(v):
        if isinstance(v, (float, np.floating)):
            return "NA" if np.isnan(v) else format(v, ".17g")
        return v

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        header = None
        for row in rows:
            if header is None:
                header = tuple(row)
                writer.writerow(header)
            need(tuple(row) == header, "inconsistent report schema")
            writer.writerow(map(field, row.values()))
        need(header, "empty table")


def _npz(path, **arrays):
    # NumPy's zip writer fixes member timestamps. No object arrays or pickles.
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _paired(delta):
    """Final dimensions are direction, seed. All tasks stay in the denominator."""
    directions, seeds = delta.mean(axis=-1), delta.mean(axis=-2)
    stats = dict(delta_pp=directions.mean(axis=-1), seed_std_pp=seeds.std(axis=-1, ddof=1),
                 positive_seeds=(seeds > TIE).sum(axis=-1), wins=(directions > TIE).sum(axis=-1),
                 losses=(directions < -TIE).sum(axis=-1), ties=(np.abs(directions) <= TIE).sum(axis=-1),
                 worst_pp=directions.min(axis=-1), best_pp=directions.max(axis=-1))
    for j, label in enumerate(("source", "target")):
        rest = np.stack([directions[..., [p[j] != omitted for p in DIRECTIONS]].mean(axis=-1)
                         for omitted in range(4)])
        stats[f"drop_{label}_min_pp"] = rest.min(axis=0)
        stats[f"drop_{label}_max_pp"] = rest.max(axis=0)
    return stats


def _net(delta, wins):
    return (delta >= RULE["mechanism_pp"]) & (wins >= RULE["mechanism_min_wins"])


def _stable(delta, wins, positive_seeds, worst, r1, r2):
    return ((delta >= RULE["stable_pp"]) & (wins >= RULE["stable_min_wins"])
            & (positive_seeds >= RULE["stable_min_seeds"])
            & (worst >= RULE["stable_min_direction_pp"]) & (r1 > TIE) & (r2 > TIE))


def _identity(s, t):
    return dict(source=s, target=t)


def _pair(a, b):
    return dict(method=CORE[a], comparator=CORE[b])


def _events(block, y, values, identity):
    ref, k, tau, fb = (block[key][:len(CORE)] for key in ("rank_ref", "k", "threshold", "fallback"))
    deployed = block["scores"][ref] >= tau[:, None]
    for a, b in (E1, *E2):
        plus = deployed[a] & ~deployed[b]
        minus = deployed[b] & ~deployed[a]
        into, out = int(plus.sum()), int(minus.sum())
        added, removed = int((plus & y).sum()), int((minus & y).sum())
        corrected, harmed = added+out-removed, removed+into-added
        gain = values[a, 0]-values[b, 0]
        need(abs(gain - 100*(corrected-harmed)/len(y)) < 1e-10, "correction identity")
        if ref[a] == ref[b]:
            need((k[a] != k[b] or into+out == 0) and
                 np.array_equal(values[a, 2], values[b, 2], equal_nan=True), "same-head mismatch")
        if (a, b) == E1:
            group = ("both_w", "one_fallback", "both_fallback")[int(fb[a]+fb[b])]
            strict = group == "both_w"
        else:
            strict = not (fb[3] or fb[a] or fb[b])
            group = "strict" if strict else "excluded"
            if strict:
                need(k[a] == k[b] == k[3] and into == out and
                     abs(gain-200*(added-removed)/len(y)) < 1e-10, "fixed-count identity")
        yield dict(**identity, **_pair(a, b), group=group, valid=int(strict),
                   A01_fallback=int(fb[3]), lhs_fallback=int(fb[a]), rhs_fallback=int(fb[b]),
                   lhs_k=int(k[a]), rhs_k=int(k[b]), swapped_in=into, swapped_out=out,
                   TP_in=added, TP_out=removed, delta_TP=added-removed,
                   corrected=corrected, harmed=harmed, delta_pp=gain)


def _mechanisms(out, events):
    table(out/"mechanism_units.csv", events)
    e1, e2, stats = [], [], {}
    for a, b in (E1, *E2):
        pair = _pair(a, b)
        rows = [r for r in events if all(r[k] == v for k, v in pair.items())]
        deltas, counts = [], []
        for s, t in DIRECTIONS:
            full = [r for r in rows if (r["source"], r["target"]) == (s, t)]
            need([r["seed"] for r in full] == SEEDS, "pairing order or coverage")
            valid = [r for r in full if r["valid"]]
            deltas.append(np.mean([r["delta_pp"] for r in valid]) if valid else NA)
            counts.append(len(valid))
            base = dict(**_identity(s, t), **pair)
            if (a, b) == E1:
                for group in ("all", "both_w", "one_fallback", "both_fallback"):
                    part = full if group == "all" else [r for r in full if r["group"] == group]
                    delta = [r["delta_pp"] for r in part]
                    diff = np.array([r["lhs_k"]-r["rhs_k"] for r in part])
                    e1.append(dict(**base, group=group, n=len(part), fraction=len(part)/len(full),
                                   lhs_k_total=sum(r["lhs_k"] for r in part),
                                   rhs_k_total=sum(r["rhs_k"] for r in part),
                                   same_k=(diff == 0).sum(), increased=(diff > 0).sum(),
                                   decreased=(diff < 0).sum(),
                                   change_rate=np.mean(diff != 0) if part else NA,
                                   corrected=sum(r["corrected"] for r in part),
                                   harmed=sum(r["harmed"] for r in part),
                                   delta_pp=np.mean(delta) if part else NA,
                                   contribution_pp=sum(delta)/len(full)))
            else:
                for name, part in (("all", full), ("strict", valid)):
                    e2.append(dict(**base, scope=name, n=len(part), valid=len(valid),
                                   A01_fallback=sum(r["A01_fallback"] for r in full),
                                   lhs_illegal=sum(r["lhs_fallback"] for r in full) if a != 3 else 0,
                                   rhs_illegal=sum(r["rhs_fallback"] for r in full) if b != 3 else 0,
                                   **{k: sum(r[k] for r in part) for k in
                                      ("swapped_in", "swapped_out", "TP_in", "TP_out", "delta_TP")},
                                   delta_pp=np.mean([r["delta_pp"] for r in part]) if part else NA))
        # Missing directions propagate to NA. There is no survivor-only mean.
        stats[a, b] = dict(**pair, n_valid=sum(counts), min_per_direction=min(counts),
                           sufficient=int(min(counts) >= RULE["strict_coverage_per_direction"]),
                           strict_pp=np.mean(deltas), strict_wins=sum(v > TIE for v in deltas),
                           full_pp=np.mean(np.array([r["delta_pp"] for r in rows]).reshape(12, 10).mean(1)))
    table(out/"E1_directions.csv", e1)
    table(out/"E2_directions.csv", e2)
    table(out/"strict.csv", stats.values())
    return stats


def _core(out, values, flags, strict, repeats):
    # shape is core x direction x seed x metric
    acc = values[..., 0]
    directions = values.mean(axis=2)
    means = directions.mean(axis=1)
    summary, by_direction, by_seed = [], [], []
    for i, name in enumerate(CORE):
        stats = _paired(acc[i])
        summary.append(dict(key=name, **dict(zip(METRICS, means[i])), seed_std_ACC=stats["seed_std_pp"],
                            worst_ACC=stats["worst_pp"], fallback_fraction=flags[i].mean(),
                            binary_directions=np.isfinite(directions[i, :, 2]).sum(),
                            **{k.removesuffix("_pp")+"_ACC": v for k, v in stats.items()
                               if k.startswith("drop_")}))
        for j, pair in enumerate(DIRECTIONS):
            by_direction.append(dict(**_identity(*pair), key=name, **dict(zip(METRICS, directions[i, j])),
                                     fallback_count=flags[i, j].sum(), seed_std_ACC=acc[i, j].std(ddof=1)))
        for k, seed in enumerate(SEEDS):
            by_seed.append(dict(seed=seed, key=name, ACC=acc[i, :, k].mean()))
    table(out/"summary.csv", summary)
    table(out/"directions.csv", by_direction)
    table(out/"seeds.csv", by_seed)
    results, paired_dirs, paired_seeds = {}, [], []
    for a, b in PAIRS:
        delta = acc[a]-acc[b]
        stats = _paired(delta)
        pair = _pair(a, b)
        diffs = {m+"_pp": means[a, i]-means[b, i] for i, m in enumerate(METRICS)
                 if m in ("AUROC", "BACC", "recall_0", "recall_1", "minority_recall")}
        results[a, b] = dict(**pair, **stats, **diffs, extreme_pp=100*(means[a, -1]-means[b, -1]),
                             tradeoff=int(stats["delta_pp"] > TIE and
                                          min(diffs["BACC_pp"], diffs["minority_recall_pp"]) < -TIE),
                             net_win=int(_net(stats["delta_pp"], stats["wins"])))
        for j, direction in enumerate(DIRECTIONS):
            paired_dirs.append(dict(**pair, **_identity(*direction), delta_pp=delta[j].mean(),
                                    BACC_pp=directions[a, j, 1]-directions[b, j, 1],
                                    minority_recall_pp=directions[a, j, -2]-directions[b, j, -2]))
        for j, seed in enumerate(SEEDS):
            paired_seeds.append(dict(**pair, seed=seed, delta_pp=delta[:, j].mean()))
    table(out/"comparisons.csv", results.values())
    table(out/"paired_directions.csv", paired_dirs)
    table(out/"paired_seeds.csv", paired_seeds)
    main = results[E1]
    need(abs(main["delta_pp"]-repeats[0]) < 1e-10, "default grid pairing")
    stable = _stable(main["delta_pp"], main["wins"], main["positive_seeds"], main["worst_pp"],
                     repeats[1], repeats[2])
    count = stable and strict[E1]["sufficient"] and strict[E1]["strict_pp"] > TIE

    def ranking(pair):
        r = strict[pair]
        return int(r["sufficient"] and _net(r["strict_pp"], r["strict_wins"]) and results[pair]["net_win"])

    direct, zero = results[3, 5]["net_win"], results[3, 1]["net_win"]
    order = ranking((3, 6))
    table(out/"primary.csv", [dict(**main, R1_pp=repeats[1], R2_pp=repeats[2], stable=int(stable),
                                   E1_coverage=strict[E1]["sufficient"], E1_both_w_pp=strict[E1]["strict_pp"],
                                   E1_count=int(count), net_win_A03=direct, net_win_B01=zero,
                                   negative_transfer=int(results[3, 1]["delta_pp"] < -TIE),
                                   E2_coverage=strict[3, 6]["sufficient"], E2_ranking=order,
                                   V19_coverage=strict[8, 3]["sufficient"], V19_replace=ranking((8, 3)),
                                   A06_net_win_B02=results[8, 2]["net_win"],
                                   A06_net_win_A07=results[8, 9]["net_win"],
                                   both_roles=int(count and order and direct and zero))])
    return means, directions


def _external(out, reference, means, directions):
    table_id = reference["table"]
    doc = (REPO/reference["document"]).read_text(encoding="utf-8")
    section = doc.split(f"## Table {table_id}：")[1].split("## ")[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for line in section.splitlines() if line.startswith("| ")]
    order = [tuple(map(int, re.findall(r"\d+", key))) for key in rows[0][1:-1]]
    need(len(order) == 12 and set(order) == set(DIRECTIONS)
         and rows[0][-1] == "Avg (computed)", "invalid DisRFM headers")
    data = {row[0]: [float(cell.split("±")[0]) for cell in row[1:]]
            for row in rows if row[0] in reference["rows"]}
    need(set(data) == {"DisRFM-E", "DisRFM-S", "DisRFM-H"}
         and data["DisRFM-H"][-1] == reference["H_avg"], "reference mismatch")
    records = []
    for j, pair in enumerate([*DIRECTIONS, None]):
        ix = order.index(pair) if pair else -1
        scores = dict(zip(CORE, directions[:, j, 0] if pair else means[:, 0]))
        base = {name: format(v[ix], ".1f" if pair else ".2f") for name, v in data.items()}
        gaps = {f"{key}_minus_{r}_pp": value-data[r][ix] for key, value in scores.items() for r in data}
        records.append(dict(table=table_id, **_identity(*(pair or ("Avg", "Avg"))), **scores, **base, **gaps))
    table(out/"disrfm.csv", records)


def _match_fixed():
    """Map each G cell to F with the same six deployment parameters."""
    g, f = (CFG["grids"][key]["axes"] for key in "GF")
    need(all(g[k] == f[k] for k in f), "mismatched fixed axes")
    coords = np.unravel_index(np.arange(GRID), tuple(map(len, g.values())))
    return np.ravel_multi_index(tuple(coords[list(g).index(k)] for k in f), tuple(map(len, f.values())))


def _candidates(out, means, directions):
    # Never rank or pool registrations here. Selection is a separate step
    # after all six score copies have individually passed byte verification.
    source = np.arange(S, TOTAL).reshape(-1, len(HEADS))
    source = np.delete(source, SOURCES.index(DEFAULT), axis=0)
    indices = np.vstack((np.column_stack((np.arange(G, G+GRID), np.arange(D, D+GRID))),
                         source[:, [4, 3]]))
    need(indices.shape == (CFG["exploratory_selection"]["candidates"], 2), "candidate pool")
    scores = np.empty((*indices.shape, 13))
    scores[:, :, 0] = means[indices]
    scores[:, :, 1:] = directions[indices]
    _npz(out/"candidates.npz", ACC=scores)


def _grid(out, directions, seeds):
    means = directions.mean(axis=1)
    g = means[G:D].reshape(3, GRID)
    d = means[D:F].reshape(3, GRID)
    delta = g-d
    need((delta[:, :GRID//5] == 0).all(), "G vs D negative control")
    primary = slice(G, G+GRID)
    direct = slice(D, D+GRID)
    by_direction = directions[primary]-directions[direct]
    by_seed = seeds[primary]-seeds[direct]
    stable = _stable(delta[0], (by_direction > TIE).sum(1), (by_seed > TIE).sum(1),
                     by_direction.min(1), delta[1], delta[2])
    _npz(out/"repeat_stability.npz", G_ACC=g, D_ACC=d, stable=stable)
    fixed = means[F+_match_fixed()]
    stats = []
    for i, repeat in enumerate(REPEATS):
        for strata, use in (("all", slice(None)), ("a=0", slice(0, GRID//5)), ("a>0", slice(GRID//5, None))):
            diffs = delta[i, use]
            stats.append(dict(repeat=repeat, stratum=strata, cells=len(diffs), mean_pp=diffs.mean(),
                              median_pp=np.median(diffs), positive_fraction=(diffs > TIE).mean(),
                              tie_fraction=(np.abs(diffs) <= TIE).mean(),
                              median_G_minus_F_pp=np.median(g[i, use]-fixed[use]),
                              positive_all_rounds=(delta[:, use] > TIE).all(axis=0).mean(),
                              stable_fraction=stable[use].mean()))
    table(out/"grid_paired.csv", stats)
    summary = []
    for name, start, step, n, default, width in [
            *((r+"."+family, ix+i*GRID, 1, GRID, 102088, 6)
              for family, ix in (("G", G), ("D", D)) for i, r in enumerate(REPEATS)),
            ("F", F, 1, 2700, 1417, 4),
            *(("S."+arm, S+i, 5, 243, 121, 3) for i, arm in enumerate(HEADS))]:
        ids = start + step*np.arange(n)
        v = means[ids]
        peak = int(np.argmax(v))
        summary.append(dict(series=name, cells=n, default_id=str(default).zfill(width),
                            default_ACC=v[default], median_ACC=np.median(v),
                            max_ACC=v[peak], max_id=str(peak).zfill(width),
                            max_tied=(v >= v[peak]-TIE).sum(),
                            max_seed_std_ACC=seeds[ids[peak]].std(ddof=1)))
    table(out/"grid_summary.csv", summary)
    _candidates(out, means, directions)
    return delta[:, 102088]


def _mapping(lookup, i, offset, local):
    """Task-wide key index shared by record writer and score reader."""
    if SOURCES[i] == DEFAULT:
        lookup[:S] = offset+local[:S]
    lookup[S+5*i:S+5*i+5] = offset+local[-5:]


def _fingerprint(lookup):
    return hashlib.sha256(lookup.astype("<i4", copy=False).tobytes()).hexdigest()


def read_grid(record_path, blind_paths, rows=slice(None)):
    """Read per-task scores in registry order with the exact frozen lookup.

    blind_paths maps Sxxx to the same (archive, offset, length) used by
    score_unit. Use rows for random access without a dense grid allocation.
    """
    with np.load(record_path, allow_pickle=False) as record:
        need(record["registry"].item() == REGISTRY and tuple(record["metrics"]) == METRICS,
             "wrong record registry")
        data, offsets = record["data"], record["offsets"]
        lookup = np.empty(TOTAL, dtype=np.int32)
        for i, key in enumerate(SOURCES):
            _, unique, local = load_indexed(blind_paths[key], key)
            need(len(unique) == offsets[i+1]-offsets[i], "wrong block metric count")
            _mapping(lookup, i, offsets[i], local)
        need(_fingerprint(lookup) == record["lookup_sha256"].item(), "wrong frozen lookup")
        return data[lookup[rows]]


def _records(out, paths, s, t, seed, y, core_rows, events):
    """Store all metrics once per unique decision. The full key-to-decision
    mapping already lives in the frozen archive. Bind that lookup by digest.
    """
    identity = dict(**_identity(s, t), seed=seed)
    lookup = np.full(TOTAL, -1, dtype=np.int32)
    parts, offsets = [], [0]
    for i, key in enumerate(SOURCES):
        block, rows, local = load_indexed(paths[s, t, seed, key], key)
        data = compact_metrics(block, rows, y)
        _mapping(lookup, i, offsets[-1], local)
        offsets.append(offsets[-1]+len(rows))
        parts.append(data)
        if key == DEFAULT:
            values = data[local[:len(CORE)]]
            flags = block["fallback"][:len(CORE)].copy()
            for pos, method in enumerate(CORE):
                core_rows.append(dict(**identity, key=method, n=len(y), **{field: block[field][pos]
                                      for field in ("rank_ref", "k", "threshold", "fallback")},
                                      **dict(zip(METRICS, values[pos]))))
            events.extend(_events(block, y, values, identity))
    need((lookup >= 0).all(), "missing logical keys")
    data = np.vstack(parts)
    _npz(out/f"records_{s}_{t}_{seed}.npz", data=data, metrics=np.array(METRICS),
         offsets=np.array(offsets, dtype="<i4"), registry=np.array(REGISTRY),
         lookup_sha256=np.array(_fingerprint(lookup)))
    coverage = dict(**identity, n=len(y), logical=TOTAL, unique_decisions=len(data), missing=0)
    return data[:, 0][lookup], values, flags, coverage


def _guide(out):
    put(out/"grid_index.json", dict(
        registry_sha256=REGISTRY, rows=TOTAL, directions=DIRECTIONS, seeds=SEEDS, metrics=METRICS,
        indexing="Zero based. Flatten each grid in plan.json axis order, rightmost axis fastest.",
        ranges=dict(core=dict(start=0, keys=CORE),
                    G=dict(start=G, repeats=REPEATS, length_per_repeat=GRID),
                    D=dict(start=D, repeats=REPEATS, length_per_repeat=GRID),
                    F=dict(start=F, length=S-F),
                    S=dict(start=S, sources=SOURCES, keys_per_source=HEADS)),
        aliases={"R0.A01": "R0.G102088", "R0.A02": "R0.D102088",
                 "S121": ["B00", "B01", "F1417", "R0.A02", "R0.A01"]},
        records="records_{source}_{target}_{seed}.npz stores data[unique, metric] in source-key order. "
                "Offsets delimit each source key. Use v28_metrics.read_grid(record_path, blind_paths, rows) "
                "with blind_paths mapping Sxxx to its frozen (archive, byte_offset, byte_length) from "
                "v28_jobs.slices. The returned rows follow the ranges above. The lookup digest must match. "
                "For each direction average ten seeds, then average twelve directions. NaNs propagate.",
        units="ACC, BACC, AUROC and recalls in percent. ECE and rates are fractions. NLL in nats. "
              "Minority recall is undefined for tied class counts or an absent class.",
        stability="repeat_stability.npz holds G_ACC and D_ACC [repeat, cell], stable [cell]. "
                  "Stable checks full R0 and R1/R2 signs only. Primary mechanism gates are in primary.csv.",
        candidates="candidates.npz ACC[all R0.G then S except S121, V28/direct, mean then 12 directions]"))


def report(paths, labels, out, reference):
    out.mkdir(parents=True, exist_ok=False)
    _guide(out)
    shape = (len(CORE), len(DIRECTIONS), len(SEEDS))
    values = np.empty((*shape, len(METRICS)))
    flags = np.empty(shape, dtype=np.uint8)
    # Keep only ACC densely, and collapse one dimension during streaming.
    by_direction = np.zeros((len(DIRECTIONS), TOTAL))
    by_seed = np.zeros((len(SEEDS), TOTAL))
    coverage, core_rows, events = [], [], []
    for j, (s, t) in enumerate(DIRECTIONS):
        for k, seed in enumerate(SEEDS):
            acc, values[:, j, k], flags[:, j, k], counts = _records(
                out, paths, s, t, seed, labels[t], core_rows, events)
            by_direction[j] += acc
            by_seed[k] += acc
            coverage.append(counts)
    by_direction /= len(SEEDS)
    by_seed /= len(DIRECTIONS)
    table(out/"coverage.csv", coverage)
    table(out/"core_units.csv", core_rows)
    strict = _mechanisms(out, events)
    repeats = _grid(out, by_direction.T, by_seed.T)
    means, directions = _core(out, values, flags, strict, repeats)
    if reference is not None:
        _external(out, reference, means, directions)
