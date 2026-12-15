from model import *


def graph_files(out, s):
    return out / f"{s}.pt"


def prepare_graphs(out, ids, synthetic=False, raw=RAW):
    guard([] if synthetic else [*INPUT, *(index(s) for s in D)], [RAW, raw, *PRIVATE, *OLD], [out])
    if not synthetic:
        require(ids == [roster(s) for s in D])
        graphs = raw_graphs()
    hashes = {}
    for s in D:
        rows = fixture(ids[s]) if synthetic else [graphs[j] for j in ids[s]]
        hashes[str(s)] = publish(graph_files(out, s), blob((ids[s], rows)))
    return hashes


def domain(path, h, ids):
    actual, rows = load(path, h)
    require(actual == ids and len(rows) == len(ids), "domain identity")
    return rows


def check_source(s, ids, path, h):
    own = [weight(a, i, s) for a in HIST for i in I]
    probes = guard(
        [path, index(s), *own],
        [RAW, *PRIVATE, *INPUT, *OLD, *(graph_files(path.parent, t) for t in D if t != s)],
    )
    require(ids == roster(s))
    rows = domain(path, h, ids)
    checks = {f"{a}.{i}": replay(a, i, rows, extract(a, i, s, ids)) for a in HIST for i in I}
    return dict(
        source=s,
        ids=sha(encode(ids)),
        nodes=sum(len(x) for x, _, _ in rows),
        edges=sum(edge_count(r) for r in rows),
        checks=checks,
        landlock=probes,
    )


def preflight(bench=False):
    require(A["design_sha256"] == digest(ROOT / "docs/EXPERIMENT_DESIGN.md"))
    for p, h in PUBLIC.items():
        get(p, h)
    require(
        C["keys"]
        == [
            a + "." + k
            for a in C["arms"]
            for k in A["heads"] + (A["width128_extra"] if a.endswith("128") else [])
        ]
    )
    require(len(C["keys"]) * 36 == C["predictions"] and len(PRIVATE) == 12 * len(HIST))
    ids = [roster(s) for s in D]
    coverage(ids, sum(C["domain_counts"]))
    (ROOT / "results").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=ROOT / "results"))
    hashes = one("prepare-graphs", lambda: prepare_graphs(out, ids))
    print("preflight", ID, len(PUBLIC), len(INPUT), len(PRIVATE), hashes, flush=True)
    print(
        launch(
            [
                (
                    f"replay{s}",
                    None,
                    lambda s=s: check_source(s, ids[s], graph_files(out, s), hashes[str(s)]),
                )
                for s in D
            ]
        ),
        flush=True,
    )
    if bench:
        temp = Path(tempfile.mkdtemp(dir=out))

        def benchmark():
            p = graph_files(out, 0)
            guard([p], [RAW, *PRIVATE, *INPUT, *OLD], [temp], cuda=True)
            rows = domain(p, hashes["0"], ids[0])
            y = np.arange(len(rows)) % 2
            return {
                a: train(Model(a, 0, rows), rows, y, schedule(0, 0, len(rows), 3), "cuda", True)
                for a in C["arms"]
                if a not in HIST
            }

        print("M0/N0/P0 synthetic labels", launch([("bench", inventory()[0], benchmark)]))
    shutil.rmtree(out)
    print("PREFLIGHT PASS", ID)
    return ids
