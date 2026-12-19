"""Source-only training and streaming replay of frozen 3x128 quartets."""

import hashlib
import io
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch import nn
from torch.nn import functional as F

from . import methods_sota as m


def seed(dataset, source, role, index, member, operation):
    key = f"{dataset}/{source}/{role}/{index}/{member}/{operation}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


@dataclass
class Batch:
    x: torch.Tensor
    edges: torch.Tensor
    edge_type: torch.Tensor | None
    cont: torch.Tensor | None
    graph: torch.Tensor
    sizes: torch.Tensor


def batch(graphs, stats, device):
    sizes = np.array([len(g["x"]) for g in graphs])
    edges = np.concatenate([g["edges"] + i for g, i in zip(graphs, sizes.cumsum() - sizes)], 1)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def cat(k):
        return np.concatenate([g[k] for g in graphs])

    return Batch(
        tensor(cat("x")),
        tensor(edges),
        tensor(cat("edge_type")) if "edge_type" in graphs[0] else None,
        tensor(((cat("cont") - stats[0]) / stats[1]).astype("f4")) if len(stats) else None,
        tensor(np.repeat(np.arange(len(sizes)), sizes)),
        tensor(sizes),
    )


def block(layer, h, edges, e):
    src, dst = edges
    msg = h[src]
    if e is not None:
        msg = msg + e
    return layer(h + torch.zeros_like(h).index_add_(0, dst, msg.relu()))


def pool(h, graph, sizes):
    return h.new_zeros(len(sizes), 128).index_add_(0, graph, h) / sizes.float().sqrt()[:, None]


class Backbone(nn.Module):
    def __init__(self, nodes, edges, continuous):
        super().__init__()
        self.nodes = nn.Embedding(nodes, 128)
        self.edge = nn.Embedding(edges, 128) if edges else None
        self.cont = nn.Linear(1, 128, bias=False) if continuous else None
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU()
            )
            for _ in range(3)
        )
        self.head = nn.Linear(384, 2)

    def features(self, b):
        h = self.nodes(b.x)
        if self.cont is not None:
            h = h + self.cont(b.cont)
        e = self.edge(b.edge_type) if self.edge is not None else None
        pooled = []
        for i, layer in enumerate(self.layers):
            h = block(layer, h, b.edges, e)
            if i == 1:
                hidden = h
            pooled.append(pool(h, b.graph, b.sizes))
        return torch.cat(pooled, 1), hidden

    def forward(self, b):
        return self.head(self.features(b)[0])


def train(graphs, y, config, device, epochs, key):
    stats = np.array([])
    if config[2]:
        # Equal graph mass, uniform over nodes within each graph.
        mu = np.mean([g["cont"].mean(0) for g in graphs], 0)
        sd = np.sqrt(np.mean([((g["cont"] - mu) ** 2).mean(0) for g in graphs], 0))
        stats = np.stack((mu, np.maximum(sd, 1e-6)))
    torch.manual_seed(key)
    rng = np.random.default_rng(key)
    net = Backbone(*config).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for start in range(0, len(y), 128):
            idx = perm[start : start + 128]
            b = batch([graphs[i] for i in idx], stats, device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(b), torch.as_tensor(y[idx], device=device)).backward()
            opt.step()
    return net.eval().requires_grad_(False), stats


def encode(net, graphs, stats, device):
    X, H = [], []
    for i in range(0, len(graphs), 128):
        x, h = net.features(batch(graphs[i : i + 128], stats, device))
        X.append(x.cpu().numpy())
        H.append(h.cpu().numpy())
    return np.vstack(X).astype(float), np.vstack(H)


def whiten(h, sizes):
    weight = np.repeat(1.0 / sizes, sizes) / len(sizes)
    mu = weight @ h
    x = h - mu
    vals, U = np.linalg.eigh(x.T @ (weight[:, None] * x))
    idx = np.flatnonzero(vals > 1e-6 * vals[-1])[-16:][::-1]
    scale = np.sqrt(vals[idx])
    return mu, U[:, idx] / scale, U[:, idx] * scale


def moments(z, graphs):
    sizes = [len(g["x"]) for g in graphs]
    means, W, C = [], [], []
    for x, g in zip(np.split(z, np.cumsum(sizes)[:-1]), graphs):
        i, j = g["edges"]
        p = np.zeros_like(x)
        np.add.at(p, j, x[i])
        p /= np.bincount(j, minlength=len(x)).clip(1)[:, None]
        means.append(x.mean(0))
        Z = x - means[-1]
        W.append(Z.T @ Z / len(x))
        C.append(Z.T @ (p - p.mean(0)) / len(x))
    return dict(means=np.array(means), W=np.array(W), C=np.array(C))


def pairs(source, target, n, rng):
    t, r = target["means"].shape
    if min(r, n, t) < 2:
        return 0.0, None

    def components(data, count):
        means = data["means"][:count]
        b = means - means.mean(0)
        return data["W"][:count], b[:, :, None] * b[:, None, :]

    def tf(x):
        return x - np.trace(x, axis1=-2, axis2=-1)[..., None, None] * np.eye(r) / r

    D, E, q = [], [], []
    for a, b in zip(components(source, n), components(target, t)):
        D.append(tf(b.mean(0) - a.mean(0)))
        E.append(np.sum(D[-1] ** 2))
        noise = sum(np.sum(tf(x - x.mean(0)) ** 2) / (len(x) * (len(x) - 1)) for x in (a, b))
        q.append(max(0, 1 - noise / E[-1]) if E[-1] > 1e-10 else 0)
    energy = np.dot(q, E)
    if energy <= 1e-10:
        return 0.0, None
    vals, U = np.linalg.eigh(D)
    gaps = vals[:, :, None] - vals[:, None, :]
    ties = abs(gaps) <= 1e-13 * abs(vals).max(1)[:, None, None]
    mass = np.asarray(q)[:, None, None] * np.triu(np.where(ties, 0, gaps), 1) ** 2
    a, i, j = np.unravel_index(rng.choice(mass.size, t, p=mass.ravel() / mass.sum()), mass.shape)

    def direction(k):
        mask = ties[a, k]
        v = np.where(mask.sum(1, keepdims=True) == 1, mask, rng.normal(size=mask.shape) * mask)
        return np.einsum("nij,nj->ni", U[a], v / np.linalg.norm(v, axis=1, keepdims=True))

    return energy / sum(E), (direction(i), direction(j))


def probe(net, graphs, stats, device, h, z, L, center, dirs):
    outputs = []
    off = 0
    for start in range(0, len(graphs), 128):
        gs = graphs[start : start + 128]
        b = batch(gs, stats, device)
        N = len(b.x)
        H = h[off : off + N]
        Z = z[off : off + N] - center

        def perturb(u):
            U = np.repeat(u[start : start + len(gs)], [len(g["x"]) for g in gs], axis=0)
            return 0.5 * np.sum(Z * U, 1, keepdims=True) * (U @ L.T)

        du, dv = map(perturb, dirs)
        branches = torch.as_tensor(
            np.vstack((H - du, H - dv, H - du - dv)), dtype=torch.float32, device=device
        )
        edges = torch.cat([b.edges + k * N for k in range(3)], 1)
        graph = torch.cat([b.graph + k * len(gs) for k in range(3)])
        e = net.edge(b.edge_type.repeat(3)) if net.edge is not None else None
        last = block(net.layers[2], branches, edges, e)
        outputs.append(pool(last, graph, b.sizes.repeat(3)).cpu().numpy().reshape(3, len(gs), 128))
        off += N
    return np.concatenate(outputs, axis=1).astype(float)


def head(X, y):
    scale = max(1e-6, np.sqrt(np.mean(X**2)))
    return scale, m.lr(X / scale, y)


def fit(config, device, epochs, key, graphs, y):
    n = len(y)
    net, stats = train(graphs[:n], y, config, device, epochs, seed(*key, "train"))
    X, h = encode(net, graphs, stats, device)
    sizes = np.array([len(g["x"]) for g in graphs[:n]])
    mu, P, L = whiten(h[: sizes.sum()], sizes)
    data = moments((h - mu) @ P, graphs)
    scale, w = head(X[:n], y)
    offset = np.empty(n)
    cv = StratifiedKFold(4, shuffle=True, random_state=seed(*key[:4], 0, "headcv"))
    fold = np.empty(n, int)
    for j, (a, b) in enumerate(cv.split(X[:n], y)):
        s, v = head(X[a], y[a])
        offset[b] = X[b] / s @ v[:-1] + v[-1]
        fold[b] = j
    state = {"net." + k: v.cpu().numpy() for k, v in net.state_dict().items()}
    return dict(
        **state,
        **data,
        stats=stats,
        mu=mu,
        P=P,
        L=L,
        x=X / scale,
        w=w,
        scale=scale,
        offset=offset,
        headfold=fold,
    )


def replay(config, device, key, data, graphs, target):
    net = Backbone(*config)
    net.load_state_dict(
        {k[4:]: torch.from_numpy(v) for k, v in data.items() if k.startswith("net.")}
    )
    net.to(device).eval().requires_grad_(False)
    X, h = encode(net, graphs, data["stats"], device)
    z = (h - data["mu"]) @ data["P"]
    dest = moments(z, graphs)
    omega, dirs = pairs(
        data, dest, len(data["offset"]), np.random.default_rng(seed(*key, f"probe-{target}"))
    )
    D = None
    if dirs is not None:
        a, b, c = probe(
            net, graphs, data["stats"], device, h, z, data["L"], dest["means"].mean(0), dirs
        )
        D = (X[:, -128:] - a - b + c) / (0.25 * data["scale"])
    dest["x"] = X / data["scale"]
    return dict(
        **{k: np.concatenate((data[k], dest[k])) for k in ("W", "C", "x")},
        w=data["w"],
        offset=data["offset"],
        D=D,
        omega=omega,
    )


def subset(graphs, ids):
    return [graphs[i] for i in ids]


def proxy_splits(key, graphs, y, ids):
    order = np.lexsort((ids, [g["summary"][0] for g in graphs]))
    k = len(y) // 5
    splits = []
    for j, (v, rest) in enumerate(((order[:k], order[k:]), (order[-k:], order[:-k]))):
        split = StratifiedShuffleSplit(
            1, test_size=0.25, random_state=seed(*key, "proxy", j, 0, "split")
        )
        try:
            a, b = next(split.split(rest, y[rest]))
        except ValueError:
            return []
        R, C = rest[a], rest[b]
        if np.bincount(y[R], minlength=2).min() < 4 or np.unique(y[C]).size < 2:
            return []
        splits.append((R, C, v))
    return splits


def source_bank(key, graphs, y, ids, config, device, epochs, save):
    splits = proxy_splits(key, graphs, y, ids)
    scores = {}
    plan = {}

    def quartet(role, j, R, C, V=None):
        group = f"{role}-{j}"
        plan[group] = dict(R=R.tolist(), held=C.tolist(), target=[] if V is None else V.tolist())
        train_graphs = subset(graphs, np.r_[R, C])
        members = []
        for k in range(4):
            identity = (*key, role, j, k)
            data = fit(config, device, epochs, identity, train_graphs, y[R])
            buf = io.BytesIO()
            np.savez(buf, **data)
            save(f"{group}-{k}.npz", buf.getvalue())
            if V is not None:
                members.append(replay(config, device, identity, data, subset(graphs, V), j))
        if V is not None:
            raw = m.branches(members, train_graphs + subset(graphs, V), y[R], len(V), m.ROWS)
            preds = {k: m.calibration(k, z[: len(C)], y[C])(z[len(C) :]) for k, z in raw.items()}
            if np.unique(y[V]).size < 2:
                return
            for k, p in preds.items():
                scores.setdefault(k, []).append(m.metrics(y[V], p))

    for j, split in enumerate(splits):
        quartet("proxy", j, *split)
    valid = len(scores.get((m.BASE, 0), [])) == 2
    selected = {
        name: m.choose({i: np.mean(scores[name, i], 0) for i in rows}) if valid else 0
        for name, rows in m.ROWS.items()
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=seed(*key, "oof", 0, 0, "split"))
    for j, (R, V) in enumerate(cv.split(ids, y)):
        quartet("oof", j, R, V)
    for j in range(5):
        quartet("final", j, np.arange(len(y)), np.array([], int))
    return dict(
        plan=plan,
        selected=selected,
        fallback=not valid,
        proxy={f"{k}-{i}": np.array(v).tolist() for (k, i), v in scores.items()},
    )


def deploy(key, graphs, y, config, device, bank, target, t, load):
    rows = {name: sorted({0, i}) for name, i in bank["selected"].items()}

    def raw(role, j):
        group = f"{role}-{j}"
        split = bank["plan"][group]
        R, V = split["R"], split["held"]
        members = []
        for k in range(4):
            with np.load(io.BytesIO(load(f"{group}-{k}.npz"))) as file:
                members.append(replay(config, device, (*key, role, j, k), dict(file), target, t))
        return V, m.branches(members, subset(graphs, R + V) + target, y[R], len(target), rows)

    oof = {}
    for j in range(5):
        V, logits = raw("oof", j)
        for k, z in logits.items():
            oof.setdefault(k, np.empty(len(y)))[V] = z[: len(V)]
    maps = {k: m.calibration(k, z, y) for k, z in oof.items()}
    for j in range(5):
        _, logits = raw("final", j)
        pred = {k: maps[k](z).tolist() for k, z in logits.items()}
        yield (
            j,
            {
                f"{name}/{policy}": pred[name, i]
                for name, row in bank["selected"].items()
                for policy, i in (("fixed", 0), ("selected", row))
            },
        )
