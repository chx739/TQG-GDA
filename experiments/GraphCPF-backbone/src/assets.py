from runtime import *
from collections import Counter
from types import SimpleNamespace
import graphcpf_model as original

for mod in (original, sys.modules["graphcpf_protection"]):
    require(Path(mod.__file__) in DEPS)
M = ID == "Mutagenicity"
P_DATA = ID == "PROTEINS"
HIST = C["private_sha256"]
OLD = [p for p in PUBLIC if p.name == "scores.json"]


def index(s):
    return REPO / f"data/idx_{ID}_{s}.npy"


def roster(s):
    p = index(s)
    ids = np.load(io.BytesIO(get(p, PUBLIC[p])), allow_pickle=False)
    require(ids.dtype.kind in "iu" and ids.shape == (C["domain_counts"][s],))
    return ids.tolist()


def coverage(ids, n):
    require(sorted(sum(ids, [])) == list(range(n)), "coverage")


def stage_edges(edges, attr):
    """Stage 0 order, permuting actual directed rows and their attributes together."""
    u, v = edges.T
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    # Graph.from_records emits sorted low-to-high pairs (including loops),
    # followed by their reverses. Keep every occurrence, even for parallel edges.
    keys = (hi, lo, u > v) if attr is None else (attr, hi, lo, u > v)
    order = np.lexsort(keys)
    return (
        torch.from_numpy(edges[order].T.copy()),
        None if attr is None else torch.from_numpy(attr[order, None]),
    )


def raw_graphs():
    def field(k, dtype=np.int64):
        p = RAWROOT / f"{ID}_{k}.txt"
        return np.loadtxt(io.BytesIO(get(p, INPUT[p])), dtype=dtype, delimiter=",")

    ind = field("graph_indicator") - 1
    n = sum(C["domain_counts"])
    require(np.array_equal(np.unique(ind), np.arange(n)) and (np.diff(ind) >= 0).all())
    bounds = np.r_[0, np.bincount(ind).cumsum()]
    x = field("node_labels")
    require(x.shape == ind.shape and np.isin(x, C["node_categories"]).all())
    x = (x - min(C["node_categories"]))[:, None]
    if P_DATA:
        attr = field("node_attributes", float)
        require(attr.shape == ind.shape and np.isfinite(attr).all())
        x = np.column_stack((x, attr))
    e = field("A") - 1
    require(e.shape[1] == 2 and e.min() >= 0 and e.max() < len(x))
    group = ind[e[:, 0]]
    require(np.array_equal(group, ind[e[:, 1]]))
    attr = None
    if C["edge_categories"]:
        attr = field("edge_labels")
        require(attr.shape == group.shape and np.isin(attr, C["edge_categories"][0]).all())
    order = np.argsort(group, kind="stable")
    result = []
    for j, ix in enumerate(np.split(order, np.bincount(group, minlength=n).cumsum()[:-1])):
        lo, hi = bounds[j : j + 2]

        edges, bond = stage_edges(e[ix] - lo, None if attr is None else attr[ix])
        result.append((torch.from_numpy(x[lo:hi].copy()), edges, bond))
    return result


def fixture(ids):
    rows = []
    for j in ids:
        n = 3 + j % 5
        x = (torch.arange(n)[:, None] + j) % len(C["node_categories"])
        if P_DATA:
            x = torch.column_stack((x, torch.arange(n).double() + j))
        e = torch.tensor([[0, 0, 1, 1, 2], [1, 1, 0, 0, 2]])[:, : 5 if j % 3 else 0]
        rows.append((x, e, torch.arange(e.size(1))[:, None] % 3 if M else None))
    return rows


def edge_count(row):
    edges = Counter(map(tuple, row[1].T.tolist()))
    return sum(max(edges[a, b], edges[b, a]) for a, b in {(min(u, v), max(u, v)) for u, v in edges})


def batch(rows, device="cpu"):
    x, e, a = zip(*rows)
    sizes = list(map(len, x))
    edges = torch.cat([z + int(k) for z, k in zip(e, np.cumsum([0] + sizes))], 1)
    attr = None if not M else torch.cat(a).to(device)
    return SimpleNamespace(
        x=torch.cat(x).to(device),
        edge_index=edges.to(device),
        edge_attr=SimpleNamespace(discrete=attr, continuous=None),
        sizes=sizes,
        batch=range(sum(sizes)),
    )


def weight(arm, i, s):
    end = f"checkpoint-seed{i}-M{s}.pt" if M else f"{i}-P{s}.base" if P_DATA else f"N{s}/seed{i}.pt"
    (p,) = [REPO / k for k in HIST[arm] if k.endswith("/" + end)]
    return p


def extract(arm, i, s, ids):
    p = weight(arm, i, s)
    ck = load(p, PRIVATE[p])
    require((ck["source"], ck["seed"]) == (s, i), "checkpoint")
    if not M or arm == "D2W128":
        require(ck["width"] == A["variants"][arm]["width"] and np.array_equal(ck["ids"], ids))
    state = ck["model" if M else "backbone"]
    require(all(torch.isfinite(v).all() for v in state.values()))
    return {k: v.clone() for k, v in state.items()}
