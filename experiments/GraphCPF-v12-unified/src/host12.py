"""One independent source learner per call, shared training and benchmark path."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from torch import nn

from aux12 import binary
from host12_linear import fit_pca, logistic, metrics, probability


def continuous(graphs):
    if graphs[0]["continuous"] is None:
        return None
    x = np.concatenate([g["continuous"] for g in graphs])
    return float(x.mean()), max(float(x.std()), 1e-6)


def batch(graphs, moments, device):
    sizes = [len(g["x"]) for g in graphs]
    if min(sizes) < 1:
        raise ValueError("empty graph")
    offsets = np.cumsum([0] + sizes[:-1])
    edges = np.concatenate([g["edge_index"] + offset for g, offset in zip(graphs, offsets)], axis=1)

    def field(key):
        return np.concatenate([g[key] for g in graphs])

    x = torch.as_tensor(field("x")[:, 0], device=device)
    z = None
    if moments is not None:
        z = torch.as_tensor(
            (field("continuous") - moments[0]) / moments[1], dtype=torch.float32, device=device
        )
    return x, torch.as_tensor(edges, device=device), z, sizes


def mean_pool(h, sizes):
    return torch.segment_reduce(
        h, "mean", lengths=torch.as_tensor(sizes, device=h.device), unsafe=True
    )


def update(width):
    return nn.Sequential(
        nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU()
    )


class GIN(nn.Module):
    def __init__(self, cfg, seed):
        super().__init__()
        spec = cfg["strong_host"]
        w = spec["width"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.nodes = nn.Embedding(len(cfg["node_categories"]), w)
            self.layers = nn.ModuleList([update(w) for _ in range(spec["layers"])])
            self.head = nn.Linear(w, 2)
            self.projection = nn.Linear(1, w, bias=False) if cfg["dataset"] == "PROTEINS" else None

    def encode(self, data):
        x, (src, dst), z, _ = data
        h = self.nodes(x)
        if self.projection is not None:
            h = h + self.projection(z)
        for layer in self.layers:
            h = layer(h + torch.zeros_like(h).index_add(0, dst, h[src]))
        return h

    def forward(self, data):
        return self.head(mean_pool(self.encode(data), data[-1]))


def readout(vectors, name, scales=None):
    if name != "R1" or scales not in (None, {"m": 1.0}):
        raise ValueError("only unscaled R1 is allowed")
    m = np.stack([v.mean(0, dtype=np.float64) for v in vectors])
    if not np.isfinite(m).all():
        raise ArithmeticError("nonfinite node summary")
    return m, {"m": 1.0}


@torch.no_grad()
def features(net, cfg, graphs, moments, scales=None):
    vectors = []
    for j in range(0, len(graphs), 64):
        data = batch(graphs[j : j + 64], moments, "cpu")
        h = net.encode(data)
        vectors.extend(v.double().numpy() for v in h.split(data[-1]))
    return readout(vectors, cfg["strong_host"]["head"], scales)


def snapshot(net):
    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    digest = sha256()
    for name, tensor in state.items():
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return state, digest.hexdigest()


def ensemble_seeds(seed, M):
    return [1000 + 100 * seed + j for j in range(1, M + 1)]


class Trainer:
    def __init__(self, cfg, graphs, y, s, seed, device):
        self.cfg, self.graphs, self.device = cfg, graphs, device
        self.y = binary(y, len(graphs))
        self.seed, self.s = int(seed), int(s)
        self.moments = continuous(graphs)
        self.net = GIN(cfg, seed)
        self.initial, self.initial_hash = snapshot(self.net)
        self.net.to(device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=0.001, weight_decay=0.0001, eps=1e-8, betas=(0.9, 0.999)
        )
        self.rng = np.random.default_rng([seed, s] if cfg["dataset"] == "PROTEINS" else seed)
        self.order_hash = sha256()
        self.updates = self.count = 0
        self.started = perf_counter()

    def step(self):
        n = len(self.graphs)
        if self.count in (0, n):
            self.count = 0
            self.total = 0.0
            self.order = self.rng.permutation(n)
            self.order_hash.update(self.order.tobytes())
        idx = self.order[self.count : self.count + 64]
        data = batch([self.graphs[i] for i in idx], self.moments, self.device)
        target = torch.as_tensor(self.y[idx], device=self.device)
        self.opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(self.net(data), target)
        loss.backward()
        self.opt.step()
        self.total += loss.detach() * len(idx)
        self.count += len(idx)
        self.updates += 1
        if self.count == n and not torch.isfinite(self.total):
            raise ArithmeticError("nonfinite CE")

    __call__ = step

    def finish(self, timings=None):
        ce = float(self.total / self.count)
        net = self.net.cpu().requires_grad_(False).eval()
        final, final_hash = snapshot(net)
        if not np.isfinite(ce) or not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ArithmeticError("nonfinite GIN")
        end = perf_counter()
        X, scales = features(net, self.cfg, self.graphs, self.moments)
        projection = fit_pca(X)
        read = perf_counter()
        head = logistic(X, self.y)
        p = probability(head, X)
        if timings is not None:
            timings.update(gnn=end - self.started, readout=read - end, head=perf_counter() - read)
        diag = dict(
            initial_sha256=self.initial_hash,
            final_sha256=final_hash,
            order_sha256=self.order_hash.hexdigest(),
            updates=self.updates,
            ce=ce,
            head=head["diag"],
            source_metrics=metrics(self.y, p),
            source_prediction_sha256=sha256(p.tobytes()).hexdigest(),
        )
        return dict(
            initial=self.initial,
            final=final,
            scales=scales,
            continuous=self.moments,
            head=head,
            pca=projection,
            seed=self.seed,
            s=self.s,
            diag=diag,
            single_class=False,
        )


def benchmark(cfg, graphs, y, s, seed, device):
    return Trainer(cfg, graphs, y, s, seed, device)


def fit(cfg, graphs, y, s, seed, device, epochs=200, timings=None):
    y = binary(y, len(graphs))
    if y.min() == y.max():
        if timings is not None:
            timings.update(gnn=0.0, readout=0.0, head=0.0)
        diag = dict(
            reason="single_class",
            initial_sha256=None,
            order_sha256=None,
            final_sha256=None,
            updates=0,
            ce=None,
            head=None,
            source_metrics=metrics(y, y),
        )
        return dict(single_class=True, prior=float(y[0]), diag=diag, seed=int(seed), s=int(s))
    trainer = benchmark(cfg, graphs, y, s, seed, device)
    for _ in range(epochs * ((len(y) + 63) // 64)):
        trainer.step()
    return trainer.finish(timings)


def predict(cfg, state, graphs):
    if state["single_class"]:
        return np.full(len(graphs), state["prior"]), np.empty((len(graphs), 0))
    net = GIN(cfg, state["seed"])
    net.load_state_dict(state["final"])
    X, _ = features(net.requires_grad_(False).eval(), cfg, graphs, state["continuous"], state["scales"])
    return probability(state["head"], X), X
