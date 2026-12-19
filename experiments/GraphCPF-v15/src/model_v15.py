"""GraphCPF 15.1. Frozen geometry is estimated on CPU in double precision."""
from copy import deepcopy
from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Batch:
    x: torch.Tensor
    edges: torch.Tensor
    edge_type: torch.Tensor | None
    cont: torch.Tensor | None
    graph: torch.Tensor
    sizes: torch.Tensor


def batch(graphs, ids, device, stats=None):
    selected = [graphs[i] for i in ids]
    sizes = np.array([len(g["x"]) for g in selected])
    offsets = np.cumsum(sizes) - sizes
    edges = np.concatenate([g["edges"] + start for g, start in zip(selected, offsets)], 1)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def cat(key):
        return np.concatenate([g[key] for g in selected])

    return Batch(tensor(cat("x")), tensor(edges),
                 tensor(cat("edge_type")) if "edge_type" in selected[0] else None,
                 tensor(((cat("cont") - stats[0]) / stats[1]).astype("f4")) if stats else None,
                 tensor(np.repeat(np.arange(len(sizes)), sizes)), tensor(sizes))


def layer():
    return nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128),
                         nn.LayerNorm(128), nn.ReLU())


def propagate(mlp, h, b, edge):
    src, dst = b.edges
    msg = h[src]
    if edge is not None:
        msg = msg + edge
    return mlp(h + torch.zeros_like(h).index_add_(0, dst, msg.relu()))


class Upper(nn.Module):
    def __init__(self):
        super().__init__()
        self.third = layer()
        self.head = nn.Linear(384, 2)
        self.q = None

    def forward(self, h, b, edge):
        if self.q is not None:
            h = self.q(h)
        h = propagate(self.third, h, b, edge)
        total = h.new_zeros(len(b.sizes), 128).index_add_(0, b.graph, h)
        n = b.sizes[:, None].float()
        mx = torch.segment_reduce(h, "max", lengths=b.sizes)
        return self.head(torch.cat((total / n, total / n.sqrt(), mx), 1))


class Backbone(nn.Module):
    def __init__(self, nodes, edges, continuous):
        super().__init__()
        self.nodes = nn.Embedding(nodes, 128)
        self.edges = nn.Embedding(edges, 128) if edges else None
        self.cont = nn.Linear(1, 128, bias=False) if continuous else None
        self.lower = nn.ModuleList([layer(), layer()])
        self.upper = Upper()

    def encode(self, b):
        h = self.nodes(b.x)
        if self.cont is not None:
            h = h + self.cont(b.cont)
        edge = self.edges(b.edge_type) if self.edges is not None else None
        for mlp in self.lower:
            h = propagate(mlp, h, b, edge)
        return h, edge

    def forward(self, b):
        h, edge = self.encode(b)
        return self.upper(h, b, edge)


@dataclass
class Coordinates:
    mu: torch.Tensor
    P: torch.Tensor
    L: torch.Tensor
    C0: torch.Tensor

    def project(self, h):
        return (h.double().cpu() - self.mu) @ self.P.T


def coordinates(hidden):
    h = torch.cat(hidden).double().cpu()
    sizes = torch.tensor(list(map(len, hidden)))
    w = torch.repeat_interleave(1. / sizes.double(), sizes) / len(sizes)
    mu = w @ h
    x = h - mu
    values, vectors = torch.linalg.eigh(x.T @ (w[:, None] * x))
    ids = torch.where(values > 1e-6 * values[-1])[0][-16:].flip(0)
    scale = values[ids].sqrt()
    U = vectors[:, ids]
    P, L = (U / scale).T, U * scale
    z = x @ P.T
    C0 = z.T @ (w[:, None] * z)
    torch.testing.assert_close(C0, torch.eye(len(ids), dtype=torch.double), atol=1e-8, rtol=0)
    return Coordinates(mu, P, L, C0)


def moments(c, hidden):
    z = c.project(torch.cat(hidden))
    sizes = list(map(len, hidden))
    means = torch.stack([g.mean(0) for g in z.split(sizes)])
    center = means.mean(0)
    diff = means - center
    B = diff.unsqueeze(2) * diff.unsqueeze(1)
    residual = z - means.repeat_interleave(torch.tensor(sizes), 0)
    W = torch.stack([g.T @ g / len(g) for g in residual.split(sizes)])
    return center, (B, W)


def trace_free(x):
    return x - torch.diag_embed(x.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
                               .expand(x.shape[:-1]))


@dataclass
class Shift:
    omega: float = 0.
    energy: float = 0.
    weights: torch.Tensor | None = None
    D: torch.Tensor | None = None
    U: torch.Tensor | None = None
    pi: torch.Tensor | None = None
    ties: torch.Tensor | None = None
    center: torch.Tensor | None = None

    @property
    def beta(self):
        return .75 * self.omega

    def sample(self, count):
        # For each repeated root draw independently on its eigensphere.
        a, i, j = np.unravel_index(torch.multinomial(self.pi.flatten(), count, True).numpy(),
                                   self.pi.shape)
        def direction(idx):
            mask = self.ties[a, idx]
            coeff = torch.randn(mask.shape, dtype=torch.double) * mask
            coeff = torch.where(mask.sum(1, keepdim=True) == 1, mask.double(), coeff)
            return (self.U[a] @ F.normalize(coeff, dim=1).unsqueeze(2)).squeeze(2)
        return direction(i), direction(j)


def shift(c, source, target):
    if min(len(source), len(target), len(c.P)) < 2:
        return Shift()
    _, S = moments(c, source)
    center, T = moments(c, target)
    D, noise = [], []
    for s, t in zip(S, T):
        D.append(trace_free(t.mean(0) - s.mean(0)))
        noise.append(sum(trace_free(x - x.mean(0)).square().sum() /
                         (len(x) * (len(x) - 1)) for x in (s, t)))
    D = torch.stack(D)
    E = D.square().sum((1, 2))
    w = torch.zeros_like(E)
    valid = E > 1e-10
    w[valid] = (1 - torch.stack(noise)[valid] / E[valid]).clamp_min(0)
    star = float(w @ E)
    result = Shift(energy=star, weights=w, D=D, center=center)
    if star <= 1e-10:
        return result
    result.omega = min(1., star / float(E.sum()))
    delta, result.U = torch.linalg.eigh(D)
    gap = delta[:, :, None] - delta[:, None, :]
    result.ties = gap.abs() <= 1e-13 * delta.abs().amax(1)[:, None, None]
    mass = w[:, None, None] * gap.masked_fill(result.ties, 0).triu(1).square()
    result.pi = mass / mass.sum()
    return result


class Quadratic(nn.Module):
    def __init__(self, c, dtype=torch.float32):
        super().__init__()
        r = len(c.P)
        i, j = torch.triu_indices(r, r)
        self.register_buffer("i", i)
        self.register_buffer("j", j)
        self.register_buffer("scale", (1 + (i != j).to(dtype)).sqrt())
        for key in ("mu", "P", "C0"):
            self.register_buffer(key, getattr(c, key).to(dtype))
        self.packed = nn.Parameter(torch.zeros(128, len(i), dtype=dtype))

    def matrices(self):
        q = self.packed.new_zeros(128, len(self.P), len(self.P))
        q[:, self.i, self.j] = self.packed / self.scale
        q[:, self.j, self.i] = self.packed / self.scale
        return q

    def forward(self, h):
        z = (h - self.mu) @ self.P.T
        features = (z[:, self.i] * z[:, self.j] - self.C0[self.i, self.j]) * self.scale
        return h + .5 * torch.tanh(F.linear(features, self.packed) / sqrt(2))

    def penalty(self, s):
        base = self.packed.square().sum()
        if not s.beta:
            return base
        U, pi = s.U.to(base), s.pi.to(base)
        rotated = U.transpose(1, 2)[:, None] @ self.matrices() @ U[:, None]
        weighted = (rotated.square() * pi[:, None]).sum()
        return (1 - s.beta) * base + 2 * self.packed.shape[1] * s.beta * weighted


@torch.no_grad()
def stencil(h, b, c, s):
    z = (h - c.mu.to(h)) @ c.P.to(h).T - s.center.to(h)
    def displacement(direction):
        x = direction.to(h)[b.graph]
        return .5 * ((z * x).sum(1, keepdim=True) * x) @ c.L.to(h).T
    du, dv = map(displacement, s.sample(len(b.sizes)))
    return h, h - du, h - dv, h - du - dv


def response(model, branches, b, edge):
    def margin(h):
        logits = model(h, b, edge)
        return logits[:, 1] - logits[:, 0]
    m0, mu, mv, muv = map(margin, branches)
    return (m0 - mu - mv + muv) / .25


def chunks(ids, size=128):
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


@torch.no_grad()
def cache(model, graphs, device, stats):
    hidden = []
    for ids in chunks(np.arange(len(graphs))):
        b = batch(graphs, ids, device, stats)
        hidden.extend(model.encode(b)[0].cpu().split([len(graphs[i]["x"]) for i in ids]))
    return hidden


def stage_a(graphs, labels, config, seed, device, epochs=60):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Backbone(*config).to(device)
    stats = None
    if config[2]:
        x = np.concatenate([g["cont"] for g in graphs])
        stats = (x.mean(0), x.std(0).clip(min=1e-6))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    for _ in range(epochs):
        for ids in chunks(rng.permutation(len(graphs))):
            opt.zero_grad(set_to_none=True)
            logits = model(batch(graphs, ids, device, stats))
            F.cross_entropy(logits, torch.as_tensor(labels[ids], device=device)).backward()
            opt.step()
    frozen = deepcopy(model).eval().requires_grad_(False)
    return frozen, cache(frozen, graphs, device, stats), stats


def target_schedule(n, steps, rng):
    ids = rng.permutation(n)
    while len(ids) < steps:
        ids = np.concatenate((ids, rng.permutation(n)))
    return np.array_split(ids[:max(n, steps)], steps)


def stage_b(frozen, source, labels, hidden, stats, target, seed, device, epochs=140):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ref = frozen.upper
    student = deepcopy(ref).requires_grad_(True).train()
    target_h = cache(frozen, target, device, stats)
    c = coordinates(hidden)
    s = shift(c, hidden, target_h)
    groups = [dict(params=list(student.parameters()), lr=.0005, weight_decay=.0001)]
    if len(c.P) >= 2:
        student.q = Quadratic(c).to(device)
        groups.append(dict(params=student.q.parameters(), lr=.001, weight_decay=0.))
    opt = torch.optim.AdamW(groups)

    def inputs(graphs, hs, ids):
        b = batch(graphs, ids, device, stats)
        edge = frozen.edges(b.edge_type) if frozen.edges is not None else None
        return torch.cat([hs[i] for i in ids]).to(device), b, edge

    for _ in range(epochs):
        sources = list(chunks(rng.permutation(len(source))))
        targets = target_schedule(len(target), len(sources), rng)
        for ids, tids in zip(sources, targets):
            opt.zero_grad(set_to_none=True)
            logits = student(*inputs(source, hidden, ids))
            loss = F.cross_entropy(logits, torch.as_tensor(labels[ids], device=device))
            if student.q is not None:
                loss = loss + .005 * student.q.penalty(s)
            loss.backward()
            if s.omega:
                for part in chunks(tids, 32):
                    h, b, edge = inputs(target, target_h, part)
                    branches = stencil(h, b, c, s)
                    with torch.no_grad():
                        baseline = response(ref, branches, b, edge).abs()
                    excess = (response(student, branches, b, edge).abs() - baseline).relu()
                    hinge = F.huber_loss(excess, torch.zeros_like(excess), reduction="sum")
                    (.1 * s.omega * hinge / len(tids)).backward()
            opt.step()
    with torch.no_grad():
        outputs = [torch.stack([m(*inputs(target, target_h, ids)) for m in (ref, student.eval())])
                   for ids in chunks(np.arange(len(target)))]
        return torch.cat(outputs, 1).cpu().numpy(), dict(rank=len(c.P), omega=s.omega,
                                                        beta=s.beta, energy=s.energy)
