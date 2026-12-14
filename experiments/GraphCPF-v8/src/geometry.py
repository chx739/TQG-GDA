"""Frozen D64 feature path. No target-adapted conditioner is loaded."""

from types import SimpleNamespace
from io import BytesIO
from common import sha, regular
from scipy.spatial.distance import pdist
from common import P, V6, INPUTS, require, digest, load, tensor_sha, np, torch, error
from graph import Graph, Inputs, canonical_edges
from graphcpf_context import make_source, freeze_graphs
from graphcpf_data import EdgeAttributes
from graphcpf_train import Conditioner, Coordinates
from training import make_pool
from relation import Relation, relation_inputs, features
from transport import positive_median, edge_scale
from relation import svec


def source_key(i, s):
    return f"source/M{s}/D64-seed{i}.pt"


def old_key(i, s, t):
    return f"blind/M{s}/D64-{i}-M{s}-M{t}.json"


def index(s):
    k = f"data/idx_Mutagenicity_{s}.npy"
    data = regular(INPUTS[k]).read_bytes()
    require(sha(data) == P["pins"][k], "domain index digest")
    ids = np.load(BytesIO(data), allow_pickle=False)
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


@torch.no_grad()
def extract(nets, archive, device):
    model, psi, rel, coords, _ = nets
    graphs = unpack(archive)
    ids = archive["ids"]
    frozen = freeze_graphs(model, graphs, 64, device)
    _, cache = make_pool(model, graphs, frozen, coords, np.zeros(65), device)
    data = relation_inputs(graphs, cache, psi, P["settings"]["schema"], device)
    ev, rows, margins, _ = features(rel, data, ids)
    w = rel.head.weight.detach().cpu().double().numpy()[0, 32:].reshape(2, 136)
    raw = {j: len(canonical_edges(g.edge_index, g.edge_attr)) for j, g in zip(ids, graphs, strict=True)}
    rho = {}
    gap = rounding = 0.0
    for k, j in enumerate(ids):
        q = torch.from_numpy(rows[j].q)
        u, v = q.unbind(1)
        outer = u[:, :, None] * v[:, None, :]
        phi = svec((outer + outer.transpose(1, 2)) / 2).numpy()
        rho[j], pooled, e = allocate(phi, w)
        gap = max(e, gap)
        rounding = max(rounding, float(np.max(abs(pooled * w - np.array([x[k, 16:] for x in ev])))))
    tensor_sha(dict(mean=ev[0], maximum=ev[1], relation=margins["Relation"]))
    return SimpleNamespace(
        ids=ids,
        raw=raw,
        rho=rho,
        edges=rows,
        evidence=ev,
        margin=margins["Relation"],
        audit=dict(
            conservation=gap, fp32_weighted_block_error=rounding, empty=sum(not len(x) for x in rows.values())
        ),
    )


def allocate(phi, w):
    if not len(phi):
        return np.empty((0, 16)), np.zeros_like(w), 0.0
    pooled = np.stack([phi.mean(0), phi.max(0)])
    mask = phi == pooled[1]
    b = phi * (w[0] / len(phi) + w[1] * mask / mask.sum(0))
    i, j = np.triu_indices(16)
    split = (np.eye(16)[i] + np.eye(16)[j]) / 2
    rho = b @ split
    e = abs(float(rho.sum() - (pooled * w).sum()))
    require(e <= 1e-10)
    return rho, pooled, e


def scales(domain, anchor=None):
    measured = tuple(positive_median(pdist(x, "chebyshev")) for x in domain.evidence) + (
        edge_scale(domain.edges),
    )
    if anchor is not None:
        domain.audit["scale_error"] = error(measured, anchor, absolute=True)
        return anchor
    return measured
