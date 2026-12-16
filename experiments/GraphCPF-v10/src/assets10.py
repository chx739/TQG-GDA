"""TU inputs. Keep the raw field whitelist independent of graph classes."""

from runtime10 import *


def index(s):
    return REPO / C["index_paths"][s]


def roster(s):
    p = index(s)
    a = np.load(io.BytesIO(get(p, PUBLIC[p])), allow_pickle=False)
    require(a.dtype.kind in "iu" and a.shape == (C["domain_counts"][s],), "index")
    return a.tolist()


def coverage(ids, n):
    require(len(ids) == 4 and sorted(sum(ids, [])) == list(range(n)), "coverage")


def raw_graphs():
    def field(k, dtype=np.int64):
        p = RAWROOT / f"{ID}_{k}.txt"
        return np.loadtxt(io.BytesIO(get(p, INPUT[p])), dtype=dtype, delimiter=",", comments=None)

    ind = field("graph_indicator") - 1
    n = sum(C["domain_counts"])
    require(
        ind.ndim == 1 and np.array_equal(np.unique(ind), np.arange(n)) and (np.diff(ind) >= 0).all(),
        "coverage",
    )
    bounds = np.r_[0, np.bincount(ind).cumsum()]
    x = field("node_labels")
    require(x.shape == ind.shape and np.isin(x, C["node_categories"]).all(), "category")
    x = (x - C["node_type_offset"]).astype(np.float64)[:, None]
    if ID == "PROTEINS":
        c = field("node_attributes", np.float64)
        require(c.shape == ind.shape and np.isfinite(c).all(), "scalar")
        x = np.column_stack((x, c))
    e = field("A") - 1
    require(e.ndim == 2 and e.shape[1] == 2 and e.min() >= 0 and e.max() < len(x), "adjacency")
    u, v = e.T
    group = ind[u]
    require(np.array_equal(group, ind[v]) and np.all(u != v), "cross/self")
    order = np.lexsort((v, u))
    code = u * len(x) + v
    require(
        (np.diff(code[order]) > 0).all() and np.array_equal(code[order], np.sort(v * len(x) + u)),
        "reverse/duplicate",
    )
    result = []
    for j, ix in enumerate(np.split(order, np.bincount(group, minlength=n).cumsum()[:-1])):
        lo, hi = bounds[j : j + 2]
        result.append((j, torch.from_numpy(x[lo:hi].copy()), torch.from_numpy((e[ix] - lo).T.copy())))
    return result


def fixture(j):
    n = 4 + j % 7
    x = ((torch.arange(n) + j) % len(C["node_categories"])).double()[:, None]
    if ID == "PROTEINS":
        x = torch.cat((x, torch.arange(n).double()[:, None] - 0.3 * j), 1)
    edges = sorted((a, b) for a in range(n - 1) for b in range(n - 1) if abs(a - b) == 1)
    return j, x, torch.tensor(edges).T.contiguous()


def check_graphs():
    probes = guard([*INPUT, *(index(s) for s in D)], FORBIDDEN)
    ids = [roster(s) for s in D]
    graphs = raw_graphs()
    coverage(ids, len(graphs))
    return dict(
        ids=ids,
        probes=probes,
        fields=list(C["raw_sha256"]),
        domains=[
            dict(
                count=len(domain),
                nodes=[min(sizes), max(sizes)],
                edges=[min(edges), max(edges)],
                ids=sha(encode(domain)),
                steps=(len(domain) + 63) // 64,
            )
            for domain in ids
            for sizes in [[len(graphs[j][1]) for j in domain]]
            for edges in [[graphs[j][2].shape[1] // 2 for j in domain]]
        ],
    )


def preflight():
    result = one("prepare-graphs audit", check_graphs)
    ids = result.pop("ids")
    print(ID, result, flush=True)
    return ids


def private_dir(p):
    require(
        p.is_absolute()
        and p.resolve() == p
        and p.is_dir()
        and stat.S_IMODE(p.stat().st_mode) == 0o700
        and p.owner() == Path.home().owner(),
        str(p),
    )


def create(p):
    require(p.is_absolute() and p.resolve() == p)
    p.mkdir(mode=0o700)
    private_dir(p)
    return p


def records(path, ids, n):
    require(len(set(ids)) == len(ids) and all(type(j) == int and 0 <= j < n for j in ids))
    with regular(path).open("rb", buffering=0) as f:
        require(os.fstat(f.fileno()).st_size == 2 * n, "record length")
        rows = [os.pread(f.fileno(), 2, 2 * j) for j in ids]
    codes = {f"{c}\n".encode(): i for i, c in enumerate(C["graph_classes"])}
    require(all(x in codes for x in rows), "record encoding")
    return bytes(codes[x] for x in rows)


def synthetic_ids(s):
    return [8 * s + j for j in (3, 1, 0, 2, 5, 7, 4, 6)]
