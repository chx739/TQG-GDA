"""Independent TU validation. No access to any graph classes."""

from runtime12 import *
import inputs12 as inp

INDEX = inp.index_files(C, REPO)
RAW = inp.raw_files(C, RAWROOT)
LABEL = inp.label_path(C, RAWROOT)
DENY = [LABEL, ROOT / "README.md"]
SAT = [[1085, 1084], [1029, 1027], [279, 279, 238]]


def private(path):
    require(
        path.resolve(strict=True) == path
        and path.is_dir()
        and path.stat().st_mode & 0o777 == 0o700
        and path.stat().st_uid == os.getuid(),
        "private directory",
    )


def ids(s, smoke):
    return inp.domain_ids(C, REPO, s, smoke).tolist()


def edges(g):
    return np.array([x["edge_index"].shape[1] // 2 for x in g], dtype=np.int64)


def external(p):
    require(p.is_absolute() and p.resolve() == p and not p.is_relative_to(REPO), "external path")
    return p


def preflight(folder):
    start = monotonic()
    external(folder).mkdir(mode=0o700)
    private(folder)
    require(
        C["keys"] == A["keys"]
        and C["predictions"] == 612
        and C["units"] == 36
        and C["acceptance"]["mode"] == "full"
        and C["dataset"] == A["datasets"][C["dataset_code"]]
    )

    def prepare():
        access = guard(RAW + INDEX, DENY, [folder])
        domains = inp.graphs(C)
        rows = []
        for s, g in enumerate(domains):
            e = edges(g)
            require([x["id"] for x in g] == ids(s, False) and np.median(e) == C["edge_medians"][s])
            rows.append(
                dict(
                    size=len(g),
                    ids=sha(encode(ids(s, False))),
                    nodes=sum(len(x["x"]) for x in g),
                    max_nodes=max(len(x["x"]) for x in g),
                    edges=int(sum(e)),
                    max_edges=int(max(e)),
                    median=float(np.median(e)),
                    digest=publish(folder / str(s), blob(g)),
                )
            )
        saturation = {}
        for k in C["hard_directions"]:
            s, t = int(k[1]), int(k[-1])
            a, b = [np.log1p(edges(domains[x])) for x in (s, t)]
            v = np.tanh((b - a.mean()) / a.std())
            saturation[k] = int(sum(abs(v) > 0.99))
        require(list(saturation.values()) == SAT[C["dataset_code"]], "scale")
        return dict(dataset=ID, domains=rows, access=access, saturation=saturation)

    r = one("preflight", prepare)
    r.update(
        snapshot=sha(encode(snapshot())),
        seconds=monotonic() - start,
        free=shutil.disk_usage(folder).free,
    )
    publish(folder / "assets.json", encode(r))
    print("preflight", r, flush=True)
    return r
