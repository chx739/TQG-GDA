"""V12 and V12-unified host blocks with deterministic V14 training."""

import numpy as np
import torch
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn


def batch(graphs, moments, device):
    sizes = [len(g["x"]) for g in graphs]
    if min(sizes) < 1:
        raise ValueError("empty graph")
    offsets = np.cumsum([0] + sizes[:-1])
    edges = np.concatenate(
        [g["edge_index"] + offset for g, offset in zip(graphs, offsets)], axis=1
    )

    def field(key):
        return np.concatenate([g[key] for g in graphs])

    x = torch.as_tensor(field("x")[:, 0], device=device)
    attr = (
        None
        if graphs[0]["edge_attr"] is None
        else torch.as_tensor(field("edge_attr")[:, 0], device=device)
    )
    z = None
    if moments is not None:
        z = torch.as_tensor(
            (field("continuous") - moments[0]) / moments[1],
            dtype=torch.float32,
            device=device,
        )
    return x, torch.as_tensor(edges, device=device), attr, z, sizes


def mean_max(h, sizes):
    means = torch.segment_reduce(
        h, "mean", lengths=torch.as_tensor(sizes, device=h.device), unsafe=True
    )
    maxima = torch.stack([part.amax(dim=0) for part in h.split(sizes)])
    return torch.cat((means, maxima), dim=1)


def update(width):
    return nn.Sequential(
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.LayerNorm(width),
        nn.ReLU(),
    )


class GINE(nn.Module):
    def __init__(self, cfg, seed):
        super().__init__()
        spec = cfg["strong_host"]
        w = spec["width"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.nodes = nn.Embedding(len(cfg["node_categories"]), w)
            self.edges = nn.Embedding(3, w) if cfg["edge_categories"] else None
            self.layers = nn.ModuleList([update(w), update(w)])
            self.head = nn.Linear(2 * w, 2)
            self.projection = (
                nn.Linear(1, w, bias=False) if cfg["dataset"] == "PROTEINS" else None
            )
            if spec["layers"] == 3:
                self.layers.append(update(w))

    def encode(self, data):
        x, (src, dst), attr, z, _ = data
        h = self.nodes(x)
        if self.projection is not None:
            h = h + self.projection(z)
        e = self.edges(attr) if self.edges is not None else None
        for layer in self.layers:
            msg = h[src]
            if e is not None:
                msg = msg + e
            h = layer(h + torch.zeros_like(h).index_add(0, dst, msg.relu()))
        return h

    def forward(self, data):
        return self.head(mean_max(self.encode(data), data[-1]))


def mean_pool(h, sizes):
    return torch.segment_reduce(
        h, "mean", lengths=torch.as_tensor(sizes, device=h.device), unsafe=True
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
            self.projection = (
                nn.Linear(1, w, bias=False) if cfg["dataset"] == "PROTEINS" else None
            )

    def encode(self, data):
        x, (src, dst), _, z, _ = data
        h = self.nodes(x)
        if self.projection is not None:
            h = h + self.projection(z)
        for layer in self.layers:
            h = layer(h + torch.zeros_like(h).index_add(0, dst, h[src]))
        return h

    def forward(self, data):
        return self.head(mean_pool(self.encode(data), data[-1]))


def objective(theta, design, y):
    m = design @ theta
    if not np.isfinite(m).all():
        raise ArithmeticError("nonfinite source LR margin")
    w = theta.copy()
    w[-1] = 0
    value = np.logaddexp(0, (1 - 2 * y) * m).sum() + 0.5 * (w @ w)
    grad = design.T @ (expit(m) - y) + w
    if not (np.isfinite(value) and np.isfinite(grad).all()):
        raise ArithmeticError("nonfinite source LR")
    return value, grad


def logistic(x, y):
    if not x.shape[1] or y.min() == y.max():
        return dict(
            prior=float(y[0]),
            diag=dict(
                reason="single_class" if y.min() == y.max() else "empty_features"
            ),
        )
    ones = np.ones((len(y), 1))
    X = (
        sparse.hstack((x, ones), format="csr")
        if sparse.issparse(x)
        else np.column_stack((x, ones))
    )
    fit = minimize(
        objective,
        np.zeros(X.shape[1]),
        args=(X, y.astype(float)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1000, ftol=1e-12, gtol=1e-6),
    )
    if (
        not fit.success
        or fit.nit >= 1000
        or not np.isfinite(fit.x).all()
        or not np.isfinite(fit.fun)
        or not np.isfinite(fit.jac).all()
    ):
        raise ArithmeticError(f"source LR failed: {fit.message}")
    loss, grad = objective(fit.x, X, y)
    diag = dict(
        status=int(fit.status),
        message=str(fit.message),
        steps=int(fit.nit),
        objective=float(loss),
        grad_inf=float(abs(grad).max()),
    )
    return dict(theta=fit.x, diag=diag)


def probability(head, x):
    if "prior" in head:
        return np.full(x.shape[0], head["prior"])
    theta = head["theta"]
    margin = x @ theta[:-1] + theta[-1]
    if not np.isfinite(margin).all():
        raise ArithmeticError("nonfinite LR margin")
    return expit(margin)


def network(track, seed):
    cfg = dict(
        strong_host=dict(width=64, layers=3),
        node_categories=range(14),
        edge_categories=track == "S",
        dataset="Mutagenicity",
    )
    return (GINE if track == "S" else GIN)(cfg, seed)


@torch.no_grad()
def encode(net, graphs):
    rows = []
    net.cpu().requires_grad_(False).eval()
    for j in range(0, len(graphs), 64):
        data = batch(graphs[j : j + 64], None, "cpu")
        rows.extend(
            v.double().numpy().mean(0) for v in net.encode(data).split(data[-1])
        )
    return np.stack(rows)


def fit(track, graphs, y, seeds, epochs=200, device="cuda"):
    if y.min() == y.max():
        return None, dict(
            prior=float(y[0]), diag=dict(reason="single_class", updates=0)
        )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed, order = map(int, seeds)
    net = network(track, seed).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    rng = np.random.default_rng(order)
    for _ in range(epochs):
        total = 0.0
        ids = rng.permutation(len(y))
        for j in range(0, len(y), 64):
            ix = ids[j : j + 64]
            data = batch([graphs[i] for i in ix], None, device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                net(data), torch.as_tensor(y[ix], device=device)
            )
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        if not torch.isfinite(total):
            raise ArithmeticError("CE")
        if device == "cuda" and torch.cuda.mem_get_info()[0] < 6552 * 2**20:
            raise MemoryError("GPU reserve")
    if not all(torch.isfinite(v).all() for v in net.parameters()):
        raise ArithmeticError("nonfinite final host")
    head = logistic(encode(net, graphs), y)
    return {k: t.numpy() for k, t in net.state_dict().items()}, head


def predict(track, model, graphs):
    state, head = model
    if state is None:
        return np.full(len(graphs), head["prior"])
    net = network(track, 0)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    return probability(head, encode(net, graphs))
