"""Source-only training and streaming replay of frozen 3x128 ensembles."""

import hashlib
import io
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F

from . import methods_v4 as m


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
    edges = np.concatenate(
        [g["edges"] + i for g, i in zip(graphs, sizes.cumsum() - sizes)], 1
    )

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def cat(k):
        return np.concatenate([g[k] for g in graphs])

    return Batch(
        tensor(cat("x")),
        tensor(edges),
        tensor(cat("edge_type")) if "edge_type" in graphs[0] else None,
        tensor(((cat("cont") - stats[0]) / stats[1]).astype("f4"))
        if len(stats)
        else None,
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
    return (
        h.new_zeros(len(sizes), 128).index_add_(0, graph, h)
        / sizes.float().sqrt()[:, None]
    )


class Backbone(nn.Module):
    def __init__(self, nodes, edges, continuous):
        super().__init__()
        self.nodes = nn.Embedding(nodes, 128)
        self.edge = nn.Embedding(edges, 128) if edges else None
        self.cont = nn.Linear(1, 128, bias=False) if continuous else None
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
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

    def forward(self, b, n0):
        J = self.features(b)[0]
        M = J * (n0 / b.sizes.float()).sqrt()[:, None]
        return self.head(torch.cat((J, M))).chunk(2)


def learning_rate(e, epochs):
    u = max(0., 2 * e / epochs - 1)
    return 5e-5 + (1e-3 - 5e-5) * (1 + np.cos(np.pi * u)) / 2


def kappa(graphs, cap):
    sizes = np.array([len(g["x"]) for g in graphs], dtype=float)
    return np.sqrt(np.minimum(sizes, cap) / sizes)[:, None]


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
    n0 = float(np.median([len(g["x"]) for g in graphs]))
    sums = {k: torch.zeros_like(v) for k, v in net.named_parameters()}
    count = 0
    for e in range(1, epochs + 1):
        opt.param_groups[0]["lr"] = learning_rate(e, epochs)
        perm = rng.permutation(len(y))
        for start in range(0, len(y), 128):
            idx = perm[start : start + 128]
            b = batch([graphs[i] for i in idx], stats, device)
            opt.zero_grad(set_to_none=True)
            native, mean = net(b, n0)
            labels = torch.as_tensor(y[idx], device=device)
            loss = (F.cross_entropy(native, labels) + F.cross_entropy(mean, labels)) / 2
            loss.backward()
            opt.step()
        if 5 * e > 4 * epochs:
            with torch.no_grad():
                for name, value in net.named_parameters():
                    sums[name].add_(value)
            count += 1
    net.load_state_dict({k: v.div_(count) for k, v in sums.items()})
    net.average_count = count
    return net.eval().requires_grad_(False), stats


def encode(net, graphs, stats, device):
    # Observe frozen activations without changing the original FP32 forward.
    X, H, U = [], [], []
    layers = []
    hooks = [
        layer.register_forward_hook(lambda mod, args, h: layers.append(h))
        for layer in net.layers
    ]
    try:
        for i in range(0, len(graphs), 128):
            b = batch(graphs[i : i + 128], stats, device)
            layers.clear()
            x, h = net.features(b)
            X.append(x.cpu().numpy())
            H.append(h.cpu().numpy())
            sizes = b.sizes.cpu().numpy()
            idx = np.r_[0, sizes.cumsum()[:-1]]
            states = [a.cpu().numpy().astype(float) for a in layers]
            means = [np.add.reduceat(a, idx, axis=0) / sizes[:, None] for a in states]
            residual = states[-1] - np.repeat(means[-1], sizes, axis=0)
            sd = np.sqrt(np.add.reduceat(residual**2, idx, axis=0) / sizes[:, None])
            U.append(
                np.stack([*means, sd, np.maximum.reduceat(states[-1], idx, axis=0)], 1)
            )
    finally:
        for hook in hooks:
            hook.remove()
    return np.vstack(X).astype(float), np.vstack(H), np.vstack(U)


def scaled(U, rms):
    return np.sqrt(3 / 5) * (U / rms[None, :, None]).reshape(len(U), 640)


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
        noise = sum(
            np.sum(tf(x - x.mean(0)) ** 2) / (len(x) * (len(x) - 1)) for x in (a, b)
        )
        q.append(max(0, 1 - noise / E[-1]) if E[-1] > 1e-10 else 0)
    energy = np.dot(q, E)
    if energy <= 1e-10:
        return 0.0, None
    vals, U = np.linalg.eigh(D)
    gaps = vals[:, :, None] - vals[:, None, :]
    ties = abs(gaps) <= 1e-13 * abs(vals).max(1)[:, None, None]
    mass = np.asarray(q)[:, None, None] * np.triu(np.where(ties, 0, gaps), 1) ** 2
    a, i, j = np.unravel_index(
        rng.choice(mass.size, t, p=mass.ravel() / mass.sum()), mass.shape
    )

    def direction(k):
        mask = ties[a, k]
        v = np.where(
            mask.sum(1, keepdims=True) == 1, mask, rng.normal(size=mask.shape) * mask
        )
        return np.einsum(
            "nij,nj->ni", U[a], v / np.linalg.norm(v, axis=1, keepdims=True)
        )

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
        outputs.append(
            pool(last, graph, b.sizes.repeat(3)).cpu().numpy().reshape(3, len(gs), 128)
        )
        off += N
    return np.concatenate(outputs, axis=1).astype(float)


def head(X, y, statuses=None):
    scale = max(1e-6, np.sqrt(np.mean(X**2)))
    return scale, m.lr(X / scale, y, statuses=statuses)


def fit(config, device, epochs, key, graphs, y):
    n = len(y)
    net, stats = train(graphs[:n], y, config, device, epochs, seed(*key, "train"))
    X, h, U = encode(net, graphs, stats, device)
    sizes = np.array([len(g["x"]) for g in graphs[:n]])
    X *= kappa(graphs, sizes.max())
    mu, P, L = whiten(h[: sizes.sum()], sizes)
    data = moments((h - mu) @ P, graphs)
    statuses = []
    scale, w = head(X[:n], y, statuses)
    rms = np.maximum(1e-6, np.sqrt(np.mean(U[:n] ** 2, axis=(0, 2))))
    u = scaled(U, rms)
    wu = m.lr(u[:n], y, statuses=statuses)
    offset = np.empty(n)
    cv = StratifiedKFold(4, shuffle=True, random_state=seed(*key[:4], 0, "headcv"))
    fold = np.empty(n, int)
    for j, (a, b) in enumerate(cv.split(X[:n], y)):
        s, v = head(X[a], y[a], statuses)
        offset[b] = X[b] / s @ v[:-1] + v[-1]
        fold[b] = j
    state = {"net." + k: v.cpu().numpy() for k, v in net.state_dict().items()}
    return dict(
        **state,
        **data,
        stats=stats,
        n0=np.median(sizes),
        cap=sizes.max(),
        epochs=epochs,
        averaged=net.average_count,
        mu=mu,
        P=P,
        L=L,
        x=X / scale,
        u=u,
        wu=wu,
        rms=rms,
        solver_status=np.array([a["status"] for a in statuses]),
        iterations=np.array([a["iterations"] for a in statuses]),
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
    X, h, U = encode(net, graphs, data["stats"], device)
    z = (h - data["mu"]) @ data["P"]
    factor = kappa(graphs, data["cap"])
    dest = moments(z, graphs)
    omega, dirs = pairs(
        data,
        dest,
        len(data["offset"]),
        np.random.default_rng(seed(*key, f"probe-{target}")),
    )
    D = None
    if dirs is not None:
        a, b, c = probe(
            net,
            graphs,
            data["stats"],
            device,
            h,
            z,
            data["L"],
            dest["means"].mean(0),
            dirs,
        )
        D = factor * (X[:, -128:] - a - b + c) / (0.25 * data["scale"])
    dest["u"] = scaled(U, data["rms"])
    dest["x"] = factor * X / data["scale"]
    return dict(
        **{k: np.concatenate((data[k], dest[k])) for k in ("W", "C", "x", "u")},
        w=data["w"],
        wu=data["wu"],
        offset=data["offset"],
        D=D,
        omega=omega,
    )


def subset(graphs, ids):
    return [graphs[i] for i in ids]


def source_bank(key, graphs, y, ids, config, device, epochs, save):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed(*key, "oof", 0, 0, "split"))
    if np.bincount(y, minlength=2).min() < 5:
        raise ValueError("infeasible outer folds")
    splits = list(cv.split(ids, y))
    if any(np.bincount(y[R], minlength=2).min() < 4 for R, _ in splits):
        raise ValueError("infeasible head folds")
    plan = {}
    features = {}
    source = np.empty((len(y), 3))

    def ensemble(role, j, R, V):
        group = f"{role}-{j}"
        plan[group] = dict(R=R.tolist(), held=V.tolist())
        ordered = subset(graphs, np.r_[R, V])
        split = plan[group]
        split["local_solvers"] = []
        split["local"] = m.fit_local(ordered[: len(R)], y[R], split["local_solvers"])
        rows = tuple(R)
        if rows not in features:
            dictionary = m.fit_dictionary(ordered[:len(R)], len(y))
            features[rows] = dictionary, m.transform(ordered[:len(R)], dictionary)
        split["dictionary"], x = features[rows]
        members = []
        for k in range(6):
            data = fit(config, device, epochs, (*key, role, j, k), ordered, y[R])
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ArithmeticError(group)
            buf = io.BytesIO()
            np.savez(buf, **data)
            save(f"{group}-{k}.npz", buf.getvalue())
            members.append(data)
        offsets = np.stack([a["offset"] for a in members])
        split["theta"] = m.answer_weights(x, m.expit(m.e6(offsets)), y[R]).tolist()
        if len(V):
            source[V, :2] = m.primitive(members, len(R))[1]
            source[V, 2] = m.local_logits(ordered[len(R) :], split["local"])

    for j, (R, V) in enumerate(splits):
        ensemble("oof", j, R, V)
    scales = [m.temperature(z, y) for z in source.T]
    for j in range(5):
        ensemble("final", j, np.arange(len(y)), np.array([], int))
    return dict(plan=plan, temperatures=scales)


def deploy(key, graphs, y, config, device, bank, target, t, load):
    scales = bank["temperatures"]

    transforms = {}

    def raw(role, j, statuses):
        group = f"{role}-{j}"
        split = bank["plan"][group]
        R, V = split["R"], split["held"]
        members = []
        for k in range(6):
            with np.load(io.BytesIO(load(f"{group}-{k}.npz"))) as file:
                members.append(
                    replay(config, device, (*key, role, j, k), dict(file), target, t)
                )
        rows = subset(graphs, V) + target
        key_R = tuple(R)
        if key_R not in transforms:
            transforms[key_R] = m.transform(rows, split["dictionary"])
        result = m.branches(
            members, rows, y[R], len(target), statuses, split, transforms[key_R]
        )
        if not np.isfinite(result).all():
            raise ArithmeticError(group)
        return np.asarray(V, int), result

    statuses = []
    folds, matched = [], []
    oof = np.empty((len(y), 6))
    for j in range(5):
        V, rows = raw("oof", j, statuses)
        folds.append(V)
        oof[V] = rows[: len(V)]
        matched.append(m.expit(rows[len(V) :, 1] * scales[1]))
    prior = m.bbse(m.expit(oof[:, 1] * scales[1]), np.stack(matched), y, folds)
    b, bu = np.empty((2, len(y)))
    M = np.empty((len(y), 5))
    for j, V in enumerate(folds):
        omitted = bank["plan"][f"oof-{j}"]["local"]["beta"] is None
        b[V], bu[V], M[V] = m.design(oof[V], scales, omitted)
    size = lambda gs: np.array([len(g["x"]) for g in gs])
    mass = m.size_weights(size(graphs), size(target), folds, y)
    weights, errors = {}, {}
    for name, cols in m.ACTIVE.items():
        weights[name], errors[name] = m.fusion(b, bu, M, y, folds, cols, mass, statuses)
    for j in range(5):
        final = []
        _, rows = raw("final", j, final)
        omitted = bank["plan"][f"final-{j}"]["local"]["beta"] is None
        pred, changes = m.predict(rows, scales, weights, prior, omitted)
        yield (
            j,
            pred,
            dict(
                temperatures=scales,
                weights=weights,
                standard_errors=errors,
                prior=prior,
                changes=changes,
                oof_solvers=statuses,
                final_solvers=final,
            ),
        )
