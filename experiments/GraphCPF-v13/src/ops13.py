"""Directed overlap, component-local transports and CPU replay of frozen tails."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.special import expit


def _one(graph, depth):
    n = len(graph["x"])
    edges = np.asarray(graph["edge_index"], dtype=np.int64)
    if n < 1 or depth not in (2, 3) or edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("invalid graph or depth")
    u, v = edges
    if (edges < 0).any() or (edges >= n).any() or (u == v).any():
        raise ValueError("invalid endpoints")
    # Keep multiplicities for the operator, use distinct identities for BFS.
    adj = [{} for _ in range(n)]
    for a, b in edges.T.tolist():
        adj[b][a] = adj[b].get(a, 0) + 1
    if any(adj[a].get(b) != k for b, row in enumerate(adj) for a, k in row.items()):
        raise ValueError("asymmetric messages")
    comp = np.full(n, -1, np.int64)
    count = 0
    for root in range(n):
        if comp[root] >= 0:
            continue
        todo = [root]
        comp[root] = count
        for b in todo:
            for a in adj[b]:
                if comp[a] == -1:
                    comp[a] = count
                    todo.append(a)
        count += 1
    balls = [{b} for b in range(n)]
    for _ in range(depth):
        prev = balls
        balls = [prev[b].union(*(prev[a] for a in row)) for b, row in enumerate(adj)]
    numer = np.fromiter((len(prev[a] & prev[b]) for a, b in zip(u, v)), np.int64)
    denom = np.array(list(map(len, prev)))[u]
    omega = numer / denom
    size = np.bincount(comp)[comp]
    far = size - np.array(list(map(len, balls)))
    rho = far / size
    degree = np.bincount(v, minlength=n).astype(float)
    # Near and far supports are disjoint. D has row sum zero, so its
    # product with the uniform component term in SimpleD vanishes.
    adj2 = np.array([sum(k * k for k in row.values()) for row in adj])
    d2 = degree**2
    dot = rho @ adj2
    norm_d2 = rho**2 @ (adj2 + d2 / np.maximum(far, 1))
    norm_simple2 = (adj2 - d2 / size).sum()
    valid = bool(norm_d2 > 0 and norm_simple2 > 0)
    info = dict(
        nodes=n,
        edges=len(u) // 2,
        components=count,
        rho=rho.mean(),
        covered=not far.any(),
        zeta=(numer == denom).mean() if len(u) else 0.0,
        valid_R=bool(len(u)),
        valid_D=valid,
        cos2_R=omega.sum() ** 2 / (len(u) * (omega @ omega)) if len(u) else 0.0,
        cos2_D=dot**2 / (norm_d2 * norm_simple2) if valid else 0.0,
    )
    return info, comp, balls, omega, far, degree, edges


def _columns(rows):
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def topology(graphs, depth):
    return _columns([_one(graph, depth)[0] for graph in graphs])


def _csr(rows, cols, shape):
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)


class Geometry:
    """A fixed graph order. Store sparse balls, never a dense far graph."""

    def __init__(self, graphs, depth, parts=None):
        self.parts = parts if parts is not None else [_one(g, depth) for g in graphs]
        self.info = _columns([p[0] for p in self.parts])
        self.sizes = self.info["nodes"]
        self.start = np.cumsum(self.sizes) - self.sizes
        self.batch = np.repeat(np.arange(len(self.sizes)), self.sizes)
        n = len(self.batch)
        comp, balls, omega, far, degree, edges = zip(*(p[1:] for p in self.parts))
        offsets = np.cumsum(self.info["components"]) - self.info["components"]
        self.comp = np.concatenate([c + i for c, i in zip(comp, offsets)])
        self.groups = _csr(self.comp, np.arange(n), (int(self.comp.max()) + 1, n))
        self.size = np.bincount(self.comp)[self.comp, None]
        self.far = np.concatenate(far)[:, None]
        self.degree = np.concatenate(degree)[:, None]
        u, v = np.concatenate([e + i for e, i in zip(edges, self.start)], axis=1)
        self.near = _csr(v, u, (n, n))
        self.recv = _csr(v, np.arange(len(v)), (n, len(v)))
        self.omega = np.concatenate(omega)[:, None]
        cols = np.fromiter(
            (
                i + a
                for i, sets in zip(self.start.tolist(), balls)
                for row in sets
                for a in sorted(row)
            ),
            dtype=np.int64,
        )
        rows = np.repeat(np.arange(n), (self.size - self.far).ravel())
        self.reach = _csr(rows, cols, (n, n))

    def subset(self, idx):
        return Geometry(None, None, [self.parts[i] for i in idx])

    def dot(self, x, y):
        return np.add.reduceat(np.einsum("ij,ij->i", x, y), self.start)

    def directions(self, h, msg, extra=True, diagnostics=False):
        h, msg = np.asarray(h, float), np.asarray(msg, float)
        group = (self.groups @ h)[self.comp]
        near = (self.near @ h) / np.maximum(self.degree, 1)
        far = (group - self.reach @ h) / np.maximum(self.far, 1)
        d = (self.far / self.size) * self.degree * (far - near)
        d[self.far.ravel() == 0] = 0.0
        ops = {"R": -(self.recv @ (self.omega * msg)), "D": d}
        diag = {}
        if extra:
            ops["SimpleR"] = -(self.recv @ msg)
            ops["SimpleD"] = self.degree * (group / self.size - near)
            norms = {k: np.sqrt(self.dot(x, x)) for k, x in ops.items()}
            for k in ("R", "D"):
                denom = norms["Simple" + k]
                failed = denom <= 1e-12
                ratio = np.divide(norms[k], denom, out=np.zeros_like(denom), where=~failed)
                ops["Matched" + k] = ops["Simple" + k] * ratio[self.batch, None]
                diag["failed_" + k] = failed
            if diagnostics:
                for k in ("MatchedR", "MatchedD"):
                    norms[k] = np.sqrt(self.dot(ops[k], ops[k]))
                for k, x in norms.items():
                    diag["norm_" + k] = x
                pairs = [("R", "D")]
                for op in ("Simple", "Matched"):
                    pairs.extend([("R", op + "R"), ("D", op + "D"), (op + "R", op + "D")])
                for a, b in pairs:
                    den = norms[a] * norms[b]
                    diag["cos_" + a + "_" + b] = np.divide(
                        self.dot(ops[a], ops[b]), den, out=np.zeros_like(den), where=den > 0
                    )
        return ops, diag


def features(x, sizes, name, scales):
    """Use NumPy on each original FP32 graph after conversion to double."""
    rows = [a.numpy() for a in x.double().split(sizes)]
    if name == "R2":
        return np.stack([r.max(0) for r in rows]) * scales["x"]
    means = np.stack([r.mean(0) for r in rows])
    if name == "R1":
        return means
    if name != "R16":
        raise ValueError(name)
    return np.column_stack(
        (
            means * np.sqrt(np.asarray(sizes)[:, None]) * scales["h"],
            np.stack([r.std(0) for r in rows]) * scales["d"],
        )
    )


class Replay:
    """Frozen CPU cache for one population and its four independent members."""

    @torch.no_grad()
    def __init__(
        self, cfg, track, models, graphs, geo=None, extra=True, diagnostics=False, verify_zero=True
    ):
        from host13 import prefix

        if len(models) != 4:
            raise ValueError("four members required")
        self.geo = (
            geo if geo is not None else Geometry(graphs, cfg["tracks"][track]["host"]["layers"])
        )
        self.ids = np.asarray([g["id"] for g in graphs], dtype=np.int64)
        self.structure = np.column_stack((self.geo.info["zeta"], self.geo.info["rho"]))
        self.index = torch.from_numpy(self.geo.batch)
        self.blocks = np.add.reduceat(self.geo.sizes, np.arange(0, len(graphs), 64)).tolist()
        self.members = []
        self.max_changed, self.margin_delta, self.refs = {}, {}, {}
        self.proteins = cfg["dataset"] == "PROTEINS"
        ops = []
        for model in models:
            p = prefix(cfg, track, model, graphs)
            if p["sizes"] != self.geo.sizes.tolist():
                raise ValueError("node counts")
            directions, diag = self.geo.directions(p.pop("h"), p.pop("msg"), extra, diagnostics)
            p["ops"] = {k: torch.from_numpy(x.astype(np.float32)) for k, x in directions.items()}
            ops.append(diag)
            self.members.append(p)
        self.operators = {k: np.column_stack([a[k] for a in ops]) for k in ops[0]}
        if not verify_zero:
            self.zero = np.column_stack([p["p"] for p in self.members])
            return
        self.zero = self.predict(np.zeros((len(graphs), 2)), record="zero" if diagnostics else None)
        for m, member in enumerate(self.members):
            if not np.array_equal(self.zero[:, m], member["p"]):
                raise ArithmeticError("controlled zero action differs from native prediction")

    @torch.no_grad()
    def predict(self, coef, op="", record=None):
        coef = np.broadcast_to(coef, (len(self.ids), 2))
        a, b = torch.tensor(coef, dtype=torch.float32)[self.index].split(1, 1)
        out, shifts, changes = [], [], []
        for m, p in enumerate(self.members):
            z = p["z0"] + a * p["ops"][op + "R"] + b * p["ops"][op + "D"]
            nodes = torch.cat([p["layer"](block) for block in z.split(self.blocks)])
            f = features(nodes, p["sizes"], p["name"], p["scales"])
            w = p["w"].numpy()
            margin = f @ w + p["c"]
            if not np.isfinite(margin).all():
                raise ArithmeticError("invalid LR margin")
            out.append(expit(margin))
            if record and self.proteins:
                x = nodes.numpy()
                maxima = x == np.maximum.reduceat(x, self.geo.start)[self.geo.batch]
                if record == "zero":
                    self.refs[m] = maxima
                else:
                    changes.append(
                        np.logical_or.reduceat(maxima != self.refs[m], self.geo.start).mean(1)
                    )
            if record and p["name"] == "R16":
                if record == "zero":
                    self.refs[m] = f
                else:
                    shifts.append(((f - self.refs[m]) * w).reshape(len(f), 2, -1).sum(2))
        if changes:
            self.max_changed[record] = np.column_stack(changes)
        if shifts:
            self.margin_delta[record] = np.stack(shifts, axis=1)
        return np.column_stack(out)
