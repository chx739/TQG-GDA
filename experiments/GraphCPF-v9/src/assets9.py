"""Only pinned label-free inputs. Decode checkpoints in source-specific workers."""

from runtime9 import *
import core
from graph import Graph, canonical_edges
from graphcpf_data import EdgeAttributes
from graphcpf_train import Conditioner
from graphcpf_context import make_source, freeze_graphs, contexts, Context

for name in (
    "graph",
    "graphcpf_context",
    "graphcpf_data",
    "graphcpf_protection",
    "graphcpf_train",
    "graphcpf_model",
    "graphcpf_entry",
):
    require(Path(sys.modules[name].__file__) in DEPS, name)


def index(s):
    return REPO / f"data/idx_{ID}_{s}.npy"


def roster(s):
    p = index(s)
    ids = np.load(io.BytesIO(get(p, PUBLIC[p])), allow_pickle=False)
    require(ids.dtype.kind in "iu" and ids.shape == (C["domain_counts"][s],))
    return ids.tolist()


def coverage(ids, n):
    require(sorted(sum(ids, [])) == list(range(n)), "coverage")


def asset(end):
    (p,) = [p for p in PRIVATE if str(p).endswith("/" + end)]
    return p


def pack(s, target=False):
    return asset(("target" if target else "graphs") + str(s) + "/graphs.pt")


def weights(i, s):
    if ID == "NCI1":
        return [asset(f"source/N{s}/seed{i}.pt")]
    return [asset(f"checkpoint-seed{i}-M{s}.pt"), asset(f"M{s}/ref-U0-R1-seed{i}.pt")]


def history(i, s, t):
    return asset(unit(i, s, t) + ".pred")


def validate_old(row, key, ids):
    i, s, t = key
    require(
        row["unit"] == unit(*key) and row["ids"] == ids[t] and row["source_ids"] == ids[s], "old identity"
    )
    result = {k: row["prob"][a.split(".")[1]] for k, a in A["history"].items()}
    p = np.array(list(result.values()))
    require(p.shape == (3, len(ids[t])) and ((0 <= p) & (p <= 1)).all())
    return result


def old(key, ids):
    p = history(*key)
    return validate_old(read(p, PRIVATE[p]), key, ids)


def raw_graphs():
    def field(k):
        p = RAWROOT / f"{ID}_{k}.txt"
        return np.loadtxt(io.BytesIO(get(p, INPUT[p])), dtype=np.int64, delimiter=",")

    ind = field("graph_indicator") - 1
    n = sum(C["domain_counts"])
    require(np.array_equal(np.unique(ind), np.arange(n)) and (np.diff(ind) >= 0).all())
    bounds = np.r_[0, np.bincount(ind).cumsum()]
    x = field("node_labels")
    require(x.shape == ind.shape and np.isin(x, C["node_categories"]).all())
    x = (x - C["dataset_code"])[:, None]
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
        result.append(
            Graph.from_records(
                torch.from_numpy(x[lo:hi]),
                torch.from_numpy((e[ix] - lo).T),
                EdgeAttributes(None if attr is None else torch.from_numpy(attr[ix, None])),
            )
        )
    return result


def graphs(s, ids, target=False):
    path = pack(s, target)
    obj = load(path, PRIVATE[path])
    require(obj["ids"] == ids and len(obj["rows"]) == len(ids))
    return [Graph(x, e, EdgeAttributes(b, c)) for x, e, b, c in obj["rows"]]


def fixture(ids):
    rows = []
    for j in ids:
        n = 3 + j % 6
        u = torch.arange(n - 1 if j % 8 else 0)
        edge = torch.stack((u, u + 1))
        bond = None if ID == "NCI1" else (u % 3).repeat(2)[:, None]
        rows.append(
            Graph.from_records(
                ((torch.arange(n) + j) % 9)[:, None],
                torch.cat((edge, edge.flip(0)), 1),
                EdgeAttributes(bond),
            )
        )
    return rows


def extract(i, s, ids, synthetic=False):
    if synthetic:
        torch.random.default_generator.manual_seed(81011 + i * 4 + s)
        return dict(
            model=make_source(C).state_dict(),
            psi=Conditioner(dict(d=64, hidden=112)).state_dict(),
            replacement=torch.zeros(64),
            mu=torch.zeros(64, dtype=torch.double),
            sigma=1.0,
        )
    rows = [load(p, PRIVATE[p]) for p in weights(i, s)]
    ck, ref = rows[0], rows[-1]
    require((ck["source"], ck["seed"]) == (s, i), "source identity")
    if ID == "NCI1":
        require(ck["width"] == 64 and np.array_equal(ck["ids"], ids))
        model, c = ck["backbone"], ck["coords"]
    else:
        require(ref["key"] == ("U0", "R1", s, i))
        model, c = ck["model"], ref["coordinates"]
    require(c["mu"].shape == c["replacement"].shape == (64,) and 0 < float(c["sigma"]) < np.inf)
    return dict(
        model=model, psi=ref["psi"], mu=c["mu"], replacement=c["replacement"], sigma=float(c["sigma"])
    )


def networks(w):
    model = make_source(C)
    psi = Conditioner(dict(d=64, hidden=112))
    for net, k in [(model, "model"), (psi, "psi")]:
        net.load_state_dict(w[k], strict=True)
        require(all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in w[k].values()))
        net.eval().requires_grad_(False)
    return model, psi


def brute(model, g, replacement):
    centers = g.edges[1].unique(sorted=True)
    out = []
    for j in centers:
        r = g.inputs.clone()
        r[j] = replacement
        out.append(
            model.forward_from_node_emb(r, g.edges, g.attrs, torch.zeros(len(r), dtype=torch.long))[j]
        )
    return Context(centers, torch.stack(out) if out else g.inputs[:0])


@torch.no_grad()
def features(w, rows, device="cpu", audit=False):
    model, psi = networks(w)
    frozen = freeze_graphs(model, rows, 64, "cpu")
    ctx = contexts(model, frozen, w["replacement"], "cpu", 64)
    for j, g in enumerate(frozen):
        u, v = g.edges
        if (u == v).any() or len((u * len(g.inputs) + v).unique()) != len(u):
            ctx[j] = brute(model, g, w["replacement"])
        if audit and j < 2:
            ref = brute(model, g, w["replacement"])
            require(
                torch.equal(ctx[j].centers, ref.centers)
                and torch.allclose(ctx[j].masked, ref.masked, rtol=0, atol=9.999e-6),
                "cavity",
            )
    m = torch.tensor([len(c.centers) for c in ctx])
    require((m > 0).sum() >= 2)
    g = torch.repeat_interleave(torch.arange(len(m)), m)
    scale = lambda h: ((h.double() - w["mu"]) / w["sigma"]).float()
    x = scale(torch.cat([r.full[c.centers] for r, c in zip(frozen, ctx)]))
    z = scale(torch.cat([c.masked for c in ctx]))
    c0 = core.cov(x.double(), (z + psi(z)).double(), m, g)
    h = torch.cat([r.full for r in frozen])
    n = torch.tensor([len(r.full) for r in frozen])
    native = model.classify(h, n.tolist()).double()
    mu = core.mean(h.double(), n)
    std = core.mean((h.double() - mu.repeat_interleave(n, 0)).square(), n).sqrt()
    data = dict(
        x=x,
        z=z,
        m=m,
        g=g,
        c0=c0,
        mean=mu,
        H=mu * n.double().sqrt()[:, None],
        max=torch.segment_reduce(h.double(), "max", lengths=n),
        std_ddof0=std,
        R0=native[:, 1] - native[:, 0],
    )
    require(all(torch.isfinite(v).all() for v in data.values()))
    return {k: v.to(device) for k, v in data.items()}


def check_graphs():
    probes = guard([*INPUT, *PRIVATE, *(index(s) for s in D)], [RAW])
    ids = [roster(s) for s in D]
    coverage(ids, sum(C["domain_counts"]))
    for p, h in PRIVATE.items():
        get(p, h)
    raw = raw_graphs()
    for s in D:
        require(PRIVATE[pack(s)] == PRIVATE[pack(s, True)])
        for j, g in zip(ids[s], graphs(s, ids[s]), strict=True):
            r = raw[j]
            require(
                torch.equal(r.x, g.x)
                and torch.equal(r.edge_index, g.edge_index)
                and g.edge_attr.continuous is None
            )
            a, b = r.edge_attr.discrete, g.edge_attr.discrete
            require((a is b is None) or torch.equal(a, b))
    for key in KEYS:
        old(key, ids)
    return dict(probes=probes, private=len(PRIVATE), units=36, graphs=len(raw), inputs=len(INPUT), ids=ids)


def check_source(s, ids):
    guard([pack(s), *(p for i in I for p in weights(i, s))], [RAW, *(pack(t) for t in D if t != s)])
    rows = graphs(s, ids)
    for i in I:
        features(extract(i, s, ids), rows[:8], audit=True)
    return 3


def preflight():
    print(ID, env(), sha(encode(snapshot())), flush=True)
    data = one("graphs", check_graphs)
    ids = data.pop("ids")
    data["checkpoints"] = sum(
        launch([(f"extract{s}", None, lambda s=s: check_source(s, ids[s])) for s in D])
    )
    print(data, flush=True)
    return ids
