"""Frozen D64 feature path. No target-adapted conditioner is loaded."""

from dataclasses import dataclass
from scipy.spatial.distance import cdist, pdist
from common import P, V6, INPUTS, require, digest, load, tensor_sha, np, torch, error
from graph import Graph, Inputs, canonical_edges
from graphcpf_context import make_source, freeze_graphs
from graphcpf_data import EdgeAttributes
from graphcpf_train import Conditioner, Coordinates
from training import make_pool
from relation import Relation, relation_inputs, features
from transport import positive_median


def source_key(i, s):
    return f"source/M{s}/D64-seed{i}.pt"


def old_key(i, s, t):
    return f"blind/M{s}/D64-{i}-M{s}-M{t}.json"


def index(s):
    k = f"data/idx_Mutagenicity_{s}.npy"
    require(digest(INPUTS[k]) == P["pins"][k])
    ids = np.load(INPUTS[k], allow_pickle=False)
    require(ids.dtype.kind in "iu" and ids.shape == (P["counts"][s],))
    return ids.tolist()


def pack(graphs, ids):
    return dict(
        ids=ids, rows=[(g.x, g.edge_index, g.edge_attr.discrete, g.edge_attr.continuous) for g in graphs]
    )


def unpack(pack):
    return [Graph(x, e, EdgeAttributes(d, c)) for x, e, d, c in pack["rows"]]


def fixture(s):
    ids = [s * 4 + j for j in (3, 1, 0, 2)]
    graphs = []
    for j in ids:
        n = 2 + j % 3
        u = torch.arange(n - 1)
        e = torch.stack([u, u + 1])
        graphs.append(
            Graph.from_records(
                ((torch.arange(n) + j) % 3)[:, None],
                torch.cat([e, e.flip(0)], 1),
                EdgeAttributes(torch.zeros(2 * len(u), 1, dtype=torch.long)),
            )
        )
    return pack(graphs, ids)


def modules(i, s, ids, device, synthetic=False):
    torch.random.default_generator.manual_seed(81011 + i * 4 + s)
    model = make_source(P, 64)
    psi = Conditioner(dict(d=64, hidden=112))
    rel = Relation(64, i)
    if synthetic:
        coords = Coordinates(torch.zeros(64), np.zeros(64), 1.0)
        scales = None
    else:
        key = source_key(i, s)
        require(digest(V6 / key) == P["assets"][key], key)
        row = load(V6 / key)
        diag = row["diagnostics"]
        require(
            (row["width"], row["seed"], row["source"], row["ids"], diag["historical_backbone"])
            == (64, i, s, ids, P["backbones"][f"{i}-M{s}"]),
            "D64 identity",
        )
        for net, state in [
            (model, row["backbone"]),
            (psi, {k: row["b"]["psi." + k] for k in psi.state_dict()}),
            (rel, row["relation"]),
        ]:
            require(all(state[k].dtype == v.dtype for k, v in net.state_dict().items()))
            net.load_state_dict(state, strict=True)
        c = row["coords"]
        coords = Coordinates(c["replacement"], c["mu"].numpy(), c["sigma"])
        require(
            c["replacement"].shape == (64,)
            and c["replacement"].dtype == torch.float32
            and c["mu"].shape == (64,)
            and c["mu"].dtype == torch.float64
            and c["sigma"] > 0
        )
        tensor_sha(c)
        scales = (*diag["task_scales"], diag["edge_scale"])
        require(np.isfinite(scales).all() and min(scales) >= 1e-8)
    for net in (model, psi, rel):
        net.to(device).eval().requires_grad_(False)
        tensor_sha(net.state_dict())
    return model, psi, rel, coords, scales


@dataclass
class Domain:
    ids: list
    raw: torch.Tensor
    a: list
    q: list
    types: list
    evidence: tuple

    @property
    def sizes(self):
        return np.array(list(map(len, self.a)))

    def identity(self):
        return tensor_sha(
            dict(
                ids=self.ids,
                raw=self.raw,
                sizes=self.sizes,
                a=torch.cat(self.a),
                q=torch.cat(self.q),
                types=torch.cat(self.types),
                mean=self.evidence[0],
                maximum=self.evidence[1],
            )
        )


def pool(x):
    return torch.cat([x.mean(0), x.amax(0)]) if len(x) else x.new_zeros(2 * x.shape[1])


@torch.no_grad()
def extract(nets, archive, device, details=False):
    model, psi, rel, coords, _ = nets
    graphs = unpack(archive)
    ids = archive["ids"]
    frozen = freeze_graphs(model, graphs, 64, device)
    _, cache = make_pool(model, graphs, frozen, coords, np.zeros(65), device)
    data = relation_inputs(graphs, cache, psi, P["settings"]["schema"], device)
    ev, rows, _, _ = features(rel, data, ids)
    raw, a, q, types = [], [], [], []
    for i, g, c in zip(ids, data, cache, strict=True):
        u, v = g.x.cpu().double()[g.edges.cpu()].unbind(1)
        edge = torch.cat([(u + v) / 2, abs(u - v) / 2], 1)
        raw.append(torch.cat([pool(c.x), pool(edge).float()]))
        a.append(edge)
        q.append(torch.from_numpy(rows[i].q))
        types.append(
            torch.tensor(
                [
                    (l[0] if l else -1, r[0] if r else -1, b[0] if b else -1)
                    for (l, r), b in zip(g.endpoint, g.bond, strict=True)
                ],
                dtype=torch.long,
            ).reshape(-1, 3)
        )
    domain = Domain(ids, torch.stack(raw), a, q, types, ev)
    return (domain, data, cache, frozen) if details else domain


def scales(domain, anchor=None):
    valid = [q.numpy() for _, q in sorted(zip(domain.ids, domain.q)) if len(q)]
    require(len(valid) >= 2, "insufficient source edges")
    rng = np.random.default_rng(0)
    ds = []
    for _ in range(4096):
        i, j = rng.choice(len(valid), 2, replace=False)
        x, y = [valid[k][rng.integers(len(valid[k]))] for k in (i, j)]
        ds.append(min(((x - r) ** 2).sum(-1).sum() / 2 for r in (y, y[::-1])))
    measured = tuple(float(positive_median(pdist(x, "chebyshev"))) for x in domain.evidence) + (
        float(positive_median(ds)),
    )
    if anchor is not None:
        error(measured, anchor, absolute=True)
    return anchor if anchor is not None else measured


def fallback(src, tgt, c):
    reason = (
        "source"
        if len(src.ids) < 2
        else "target" if len(tgt.ids) < 2 else "edges" if sum(src.sizes > 0) < 2 else None
    )
    return dict(reason=reason, R=None, Fuse=c) if reason else None


def retrieve(g, h, scales, k):
    dist = sum(
        cdist(x, y, "chebyshev") / scale
        for x, y, scale in zip(g.evidence, h.evidence, scales[:2], strict=True)
    )
    require(np.isfinite(dist).all())
    ids = np.asarray(h.ids)
    dist[np.asarray(g.ids)[:, None] == ids] = np.inf
    order = np.lexsort((np.broadcast_to(ids, dist.shape), dist), axis=1)
    available = int(np.isfinite(dist).sum(1).min())
    n = min(k, available)
    return order[:, :n], np.take_along_axis(dist, order, axis=1)[:, : min(available, max(n, 17))]
