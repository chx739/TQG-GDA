"""Read-only graph checks and TU replay. No shard is created here."""

from flow11 import *
import inputs11 as inp


def preflight(folder):
    start = monotonic()
    folder.mkdir(mode=0o700)
    private(folder)
    require(not folder.is_relative_to(REPO))
    require(C["status"] in ("planned", "ready") and C["design_version"] == A["design_version"] == "1.3")
    for p, h in PUBLIC.items():
        get(p, h)
    for s in D:
        require(
            [sum(a[2] != "Strong_Init" for a in tasks(s, n)) for n in range(3)]
            == A["resources"]["benchmark"]["jobs_per_source"][C["batch"]]
        )
    raw = inp.raw_files(C, RAWROOT)
    denied = [inp.label_path(C, RAWROOT), ROOT / "README.md"]
    paths = [folder / str(s) for s in D]

    def prepare():
        access = guard(raw + INDEX, denied, [folder])
        all_graphs = inp.load_graphs(C, RAWROOT)
        counts = []
        for s in D:
            graphs = [all_graphs[i] for i in ids(s, False)]
            require([g["id"] for g in graphs] == ids(s, False))
            edges = [g["edge_index"].shape[1] // 2 for g in graphs]
            require(np.median(edges) == C["edge_medians"][s])
            counts.append(
                dict(
                    domain=s,
                    size=len(graphs),
                    max_nodes=max(len(g["x"]) for g in graphs),
                    max_edges=max(edges),
                    digest=publish(paths[s], blob(graphs)),
                )
            )
        return dict(access=access, domains=counts)

    evidence = one("assets", prepare)
    print("assets", evidence, flush=True)
    replay = []
    if C["batch"] == "A":
        import history11 as hist

        def check(s, i):
            access = guard(paths + hist.replay_files(C, REPO, s, i), denied + hist.metric_files(C, REPO))
            domains = [load(p, d["digest"]) for p, d in zip(paths, evidence["domains"])]
            return dict(rows=hist.replay(C, REPO, s, i, domains), access=access)

        results = launch([(f"replay{s}{i}", None, partial(check, s, i)) for s in D for i in I], 4)
        replay = [row for item in results for row in item["rows"]]
        require(len(replay) == 36 and max(r["max_abs"] for r in replay) < 1e-6)
    evidence.update(replay=replay, seconds=monotonic() - start, snapshot=sha(encode(snapshot())))
    publish(folder / "assets.json", encode(evidence))
    print("preflight", ID, "replayed", len(replay), "seconds", evidence["seconds"], flush=True)
    return evidence
