"""V12 pure scoring interface. The caller verifies the freeze and identity before supplying y."""
import json
import re
from collections import Counter

import numpy as np

from report12 import render
from stats12 import KEYS, auxiliary, metrics_for_unit, require, score_diagnostics
from stats12_diag import blind_values, mechanism, post_values, posthoc, reduce_diagnostics
from stats12_pairs import DIRECTIONS, aggregate, decide, direction, qualification

__all__ = ["score", "decide", "auxiliary", "score_diagnostics"]


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return obj


def encode(obj):
    return (json.dumps(_plain(obj), sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def validate(cfg, units):
    require(cfg["K"] == 0 and cfg["task"] == "Edge Shift" and tuple(cfg["keys"]) == KEYS,
            "V12 plan")
    require([(r["s"], r["t"], r["seed"]) for r in units] ==
            [(s, t, i) for s, t in DIRECTIONS for i in range(3)], "36 distinct units required")
    rosters, sources = {}, {}
    for row in units:
        ids, edges, y = arrays = tuple(np.asarray(row[k]) for k in ("ids", "edges", "y"))
        require(all(x.shape == (len(ids),) and x.dtype.kind in "iu" for x in arrays)
                and len(ids) and np.unique(ids).size == len(ids) and ids.min() >= 0
                and edges.min() >= 0 and np.isin(y, (0, 1)).all(), "invalid target records")
        prior = rosters.setdefault(row["t"], arrays)
        require(all(np.array_equal(a, b) for a, b in zip(prior, arrays)), "target roster mismatch")
        bank = encode(row["source_diag"])
        require(sources.setdefault(row["s"], bank) == bank, "source diagnostic mismatch")
    all_ids = np.concatenate([r[0] for r in rosters.values()])
    require(np.unique(all_ids).size == len(all_ids), "overlapping target domains")
    return [dict(n=len(rosters[t][0]), median_edges=np.median(rosters[t][1])) for t in range(4)]


def blind_record(row):
    data = row["blind_diag"]
    detail = row["detail"]
    result = dict(transfer=data["transfer"], holdout=row["holdout"],
                  scores=data.get("scores", {}), ranges=score_diagnostics(row["scores"]))
    if "scores" in data:
        for key in KEYS:
            for field, value in result["ranges"][key].items():
                if field in data["scores"][key]:
                    require(value == data["scores"][key][field], "blind score diagnostic mismatch")
    for k in ("source_aux", "target_aux"):
        result[k] = [dict(item, family=f, b=b) for item, f, b in
                     zip(data[k], detail["families"], detail["b"], strict=True)]
    return result


def costs(units):
    result = Counter()
    by_source = {}
    for row in units:
        s, t = row["s"], row["t"]
        bank = row["source_diag"]
        source = by_source.setdefault(str(s), Counter())
        data = row["blind_diag"]
        counts = data.get("counts", {})
        if t == min(set(range(4)) - {s}):
            source.update(strong=counts.get("strong", int(not bank["single_class"])),
                          aux=counts.get("aux", bank["M"]), ensemble=counts.get("ensemble", bank["M"]))
            if row["seed"] == 0:
                source["static_lr"] = counts.get("static_lr", bank["static_lr"])
        active = int(not data["transfer"]["fallback"])
        hold = int(bool(row["holdout"].get("diag")) or row["holdout"]["n_families"] > 0)
        source.update(target_gnn=counts.get("target_gnn", 3*active + hold),
                      frozen_scalar=counts.get("frozen_scalar", active), full_target=active,
                      holdout=hold)
    for source in by_source.values():
        result.update(source)
    return dict(by_source=by_source, total=result, full_from_scratch=result["strong"]+result["aux"]+
                result["full_target"], extra_source_reuses=2*(result["strong"]+result["aux"]+result["ensemble"]),
                extra_static_reuses=8*result["static_lr"])


def score(cfg, units, blind_sha256):
    require(re.fullmatch("[0-9a-f]{64}", blind_sha256), "blind SHA-256")
    units = sorted(units, key=lambda u: (u["s"], u["t"], u["seed"]))
    domains = validate(cfg, units)
    meta = dict(dataset=cfg["dataset"], blind_sha256=blind_sha256)
    blind = dict(sources={}, units={})
    post = dict(units={})
    rows, fallbacks = [], []
    names = [direction(cfg["dataset"], *d) for d in DIRECTIONS]
    flags = {(r["s"], r["t"], r["seed"]): r["blind_diag"]["transfer"]["fallback"] for r in units}
    for row in units:
        s, t, i = row["s"], row["t"], row["seed"]
        name = direction(cfg["dataset"], s, t)
        uid = f"{name}#{i}"
        blind["sources"][str(s)] = row["source_diag"]
        b = blind["units"][uid] = blind_record(row)
        args = [np.asarray(row[k]) for k in ("y", "ids", "edges")]
        methods, buckets = metrics_for_unit(*args, row["scores"])
        post["units"][uid] = posthoc(*args, row["scores"], row["detail"])
        donors = {}
        for j, d in enumerate(sorted(set(range(4)) - {s, t}), 1):
            reason = flags[s, d, i] or ("n<2" if len(args[0]) < 2 else None)
            wrong = row["blind_diag"].get("wrong_fallback")
            if wrong is not None:
                require(bool(reason) == wrong[f"Wrong{j}"], "wrong donor fallback mismatch")
            donors[f"Wrong{j}"] = dict(domain=d, **domains[d], fallback=reason,
                                      n_diff=domains[d]["n"]-domains[t]["n"],
                                      median_diff=domains[d]["median_edges"]-domains[t]["median_edges"])
        if flags[s, t, i] or any(v["fallback"] for v in donors.values()):
            fallbacks.append(uid)
        rows.append(dict(s=s, t=t, seed=i, direction=name, id=uid, methods=methods,
                         buckets=buckets, donors=donors, fallback=b["transfer"]["fallback"]))
    blind["summary"] = reduce_diagnostics(names, [blind_values(r) for r in blind["units"].values()])
    post["summary"] = reduce_diagnostics(names, [post_values(r) for r in post["units"].values()])
    agg = aggregate(cfg, rows)
    hold = [r["holdout"]["n_families"] for r in blind["units"].values()]
    agg.update(meta, domains=domains, costs=costs(units), fallbacks=fallbacks,
               synthetic=units[0]["blind_diag"].get("epochs") == 2,
               holdout_counts={str(i): hold.count(i) for i in range(3)},
               mechanism=mechanism(blind, post), unit_count=len(rows), predictions=len(rows)*len(KEYS))
    agg["qualification"] = qualification(agg, fallbacks)
    diag = dict(meta, blind=blind, posthoc=post)
    report = render(cfg, rows, agg, diag, units[0]["blind_diag"].get("epochs"))
    return {"REPORT.md": report.encode(), "results_units.json": encode(dict(meta, units=rows)),
            "results_aggregate.json": encode(agg), "diagnostic_summary.json": encode(diag)}
