"""Label-free TU inputs and single-record authorized reads."""

import os
from io import BytesIO
from registry import ID, P, NCI, INPUTS, Path, np, torch, regular, sha, require
from graph import Graph
from graphcpf_data import EdgeAttributes
from graphcpf_model import SourceGINE
from geometry import pack


class Graphs:
    def __init__(self):
        def raw(name, dtype=np.int64):
            p = Path(P["raw"]) / f"{ID}_{name}.txt"
            b = regular(p).read_bytes()
            require(sha(b) == INPUTS[p], name)
            return np.loadtxt(BytesIO(b), delimiter=",", dtype=dtype)

        membership = raw("graph_indicator") - 1
        require(
            np.array_equal(np.unique(membership), np.arange(P["graph_count"]))
            and np.all(np.diff(membership) >= 0)
        )
        self.offset = np.r_[0, np.cumsum(np.bincount(membership))]
        nodes = raw("node_labels")
        require(nodes.shape == membership.shape and np.isin(nodes, P["node_categories"]).all())
        self.x = (nodes - int(NCI))[:, None]
        if not NCI:
            attr = raw("node_attributes", float)
            require(attr.shape == nodes.shape and np.isfinite(attr).all())
            self.x = np.column_stack((nodes, attr))
        a = raw("A") - 1
        require(a.ndim == 2 and a.shape[1] == 2 and 0 <= a.min() and a.max() < len(nodes))
        u, v = a.T
        require(np.all(membership[u] == membership[v]) and np.all(u != v), "invalid edge")
        group = membership[u]
        self.edge = np.r_[0, np.cumsum(np.bincount(group, minlength=P["graph_count"]))]
        self.edges = a[np.argsort(group, kind="stable")]

    def domain(self, ids):
        graphs = []
        for j in ids:
            lo, hi = self.offset[j : j + 2]
            start, end = self.edge[j : j + 2]
            x = torch.from_numpy(self.x[lo:hi].copy())
            e = torch.from_numpy((self.edges[start:end] - lo).T.copy())
            graphs.append(Graph.from_records(x, e, EdgeAttributes()))
        return pack(graphs, ids)


def fixture(s):
    ids = [12 * s + j for j in (3, 1, 0, 2, 5, 7, 8, 11, 9, 4, 6, 10)]
    graphs = []
    for j in ids:
        n = 3 + j % 4
        x = (torch.arange(n) + j) % 3
        x = x[:, None] if NCI else torch.column_stack((x, torch.arange(n).double() + j))
        u = torch.arange(n - 1 if j % 12 else 0)
        a = torch.stack((u, u + 1))
        graphs.append(Graph.from_records(x, torch.cat((a, a.flip(0)), 1), EdgeAttributes()))
    return pack(graphs, ids)


class Backbone(SourceGINE):
    def __init__(self, graphs):
        super().__init__([len(P["node_categories"])], [], 64)
        if not NCI:
            v = torch.cat([g.x[:, 1] for g in graphs]).double()
            self.register_buffer("moments", torch.stack((v.mean(), v.std(correction=0).clamp_min(1e-6))))
            self.projection = torch.nn.Linear(1, 64, bias=False)

    def encode_inputs(self, graph):
        v = self.nodes(graph.x[:, :1].long(), None)
        if NCI:
            return v
        z = (graph.x[:, 1:2] - self.moments[0]) / self.moments[1]
        return v + self.projection(z.float())


def labels(path, ids, allowed, count):
    from common import encode

    require(
        encode(ids) == encode(allowed)
        and len(set(ids)) == len(ids)
        and all(type(j) is int and 0 <= j < count for j in ids),
        "unauthorized roster",
    )
    codes = {f"{k}\n".encode(): i for i, k in enumerate(P["graph_classes"])}
    with regular(path).open("rb", buffering=0) as f:
        require(os.fstat(f.fileno()).st_size == 2 * count, "TU record size")
        records = [os.pread(f.fileno(), 2, j * 2) for j in ids]
    require(all(r in codes for r in records), "invalid TU class")
    return np.array([codes[r] for r in records], dtype=np.int64)
