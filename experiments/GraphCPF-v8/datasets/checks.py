"""Unlabelled preflight and geometry-only CUDA checks."""

import shutil
from registry import (
    ID,
    NCI,
    PLAN,
    REPO,
    P,
    WORK,
    INPUTS,
    RAW,
    assets,
    verify_files,
    source_key,
    old_key,
    index,
    snapshot,
    sha,
    encode,
    read,
    unit,
    np,
    require,
)
from inputs import Graphs, Backbone
from base import source, archive, pair, unpack, Relation, Coordinates, torch
from geometry import extract, scales
from graphcpf_train import Conditioner
from support import checked_row, restore_support, cross, candidates
from isolation import guard, one, inventory, launch, cards
from exact import Pool
from transfer import solve
from common import D, DIRS, ROOT, monotonic
from workflow import workers


def check_inputs():
    paths = list(INPUTS)
    if NCI:
        paths.append(REPO / P["archive"]["manifest"])
    probes = guard(paths, [RAW], [], False)
    verify_files({p: assets()[p] for p in paths})
    if NCI:
        m = read(paths[-1])
        keys = {source_key(i, s) for i in range(3) for s in D}
        keys.update(
            old_key(i, s, t)[:-4] + ext for s, t in DIRS for i in range(3) for ext in ("pt", "json", "lp")
        )
        require(
            m["work"] == str(WORK)
            and m["mode"] == "formal"
            and m["units"] == 36
            and m["source_ready"] == P["archive"]["source_ready"]
            and {k: m["files"][k] for k in keys} == P["assets"]
        )
        require(
            m["assets"]["pins"]
            == {str(p.relative_to(REPO) if p.is_relative_to(REPO) else p): v for p, v in INPUTS.items()}
        )
    ids = [index(s) for s in D]
    require(sorted(sum(ids, [])) == list(range(P["graph_count"])))
    data = Graphs()
    stats = []
    for roster in ids:
        rows = data.domain(roster)["rows"]
        edges = [e.shape[1] // 2 for _, e, _, _ in rows]
        stats.append(
            dict(
                graphs=len(rows),
                nodes=sum(len(x) for x, *_ in rows),
                edges=sum(edges),
                empty=edges.count(0),
                largest=max(edges),
                largest_nodes=max(len(x) for x, *_ in rows),
                isolated=sum(len(x) - len(torch.unique(e)) for x, e, _, _ in rows),
            )
        )
    return dict(probes=probes, domains=stats, inputs=len(INPUTS), ids=ids)


def history_check(s, ids):
    allowed = [WORK / k for k in P["assets"] if k.startswith((f"source/N{s}/", f"blind/N{s}/"))]
    probes = guard(allowed, [RAW, *[WORK / k for k in P["assets"] if WORK / k not in allowed]], [], False)
    for i in range(3):
        r = archive(source_key(i, s))
        require((r["width"], r["seed"], r["source"], r["ids"]) == (64, i, s, ids[s]))
        for t in D:
            if t != s:
                row, _ = checked_row(i, s, t, ids[s], ids[t])
                require(row["temperature"] == r["temperature"])
                require({"B_pair", "C"} <= archive(old_key(i, s, t)[:-4] + "pt").keys())
    return probes


def preflight():
    info = one("inputs", check_inputs)
    ids = info.pop("ids")
    if NCI:
        info["history_probes"] = [one(f"history{s}", lambda: history_check(s, ids)) for s in D]
    code = snapshot()
    return dict(
        **info,
        dataset=ID,
        free_GiB=shutil.disk_usage(ROOT).free // 2**30,
        sources=12 if NCI else 0,
        networks=36 if NCI else 0,
        snapshot=sha(encode(code)),
        files=code,
    )


def replay(s):
    allowed = list(INPUTS) + [
        WORK / k for k in P["assets"] if k.startswith((f"source/N{s}/", f"blind/N{s}/"))
    ]
    probes = guard(allowed, [RAW, *[WORK / k for k in P["assets"] if WORK / k not in allowed]], [], True)
    data = Graphs()
    graphs = [data.domain(index(j)) for j in D]
    src = graphs[s]
    out = {}
    with Pool(workers(), denied=[RAW, *allowed], writable_probe=PLAN, phase="blind") as pool:
        for i in range(3 if NCI else 1):
            start = monotonic()
            if NCI:
                base = source(archive(source_key(i, s)), src, i, s, "cuda")
                nets = base.nets
            else:
                nets = (
                    Backbone(unpack(src)),
                    Conditioner(dict(d=64, hidden=112)),
                    Relation(64, 0),
                    Coordinates(torch.zeros(64), np.zeros(64), 1.0),
                    None,
                )
                for net in nets[:3]:
                    net.to("cuda").eval().requires_grad_(False)
            h = extract(nets, src, "cuda")
            sc = scales(h, nets[-1])
            for t, tgt in enumerate(graphs):
                if t == s:
                    continue
                g = extract(nets, tgt, "cuda")
                if NCI:
                    fwd = pair(base, src, tgt, None, i, s, t, False)
                    r = restore_support(i, s, t, h, g, sc, base, fwd)
                    cross(pool, g, h, sc, r)
                    audit = r.audit
                else:
                    geo = candidates(h.ids, g.ids, h.evidence, g.evidence, sc[:2])[0][0]
                    pairs = sorted(geo.keys())
                    edges = h.edges | g.edges
                    # Include the largest pair to expose pathological transport sizes.
                    _, audit = solve(
                        pool,
                        edges,
                        sc[-1],
                        pairs[:64] + [max(pairs, key=lambda p: len(edges[p[0]]) * len(edges[p[1]]))],
                        "sample",
                    )
                out[unit(i, s, t)] = dict(
                    audit=audit, source=h.audit, target=g.audit, elapsed=monotonic() - start
                )
    return dict(probes=probes, units=out)


def geometry():
    for j in range(0, 4, len(cards())):
        selected = inventory()
        batch = launch(
            [(f"replay{s}", card, lambda s=s: replay(s)) for s, card in zip(list(D)[j:], selected)]
        )
        for item in batch:
            print("GEOMETRY", encode(item).decode(), flush=True)
