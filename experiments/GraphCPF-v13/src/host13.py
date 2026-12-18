"""Track-specific V12 backbones, temporary teachers and frozen CPU replay."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn

from answers13 import binary
from inputs13 import require, validate_view


def teacher_seeds(cfg, s, i, e, m, phase):
    require(s in range(4) and i in range(3) and m in range(4), "teacher identity")
    require(
        (phase in (13002, 13003) and e in range(8)) or (phase == 13004 and e == 8), "teacher phase"
    )
    sequence = np.random.SeedSequence([phase, cfg["dataset_code"], s, i, e, m])
    return tuple(map(int, sequence.generate_state(2, dtype=np.uint32)))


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
    ones = np.ones((len(y), 1))
    X = np.column_stack((x, ones))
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
    theta = head["theta"]
    margin = x @ theta[:-1] + theta[-1]
    if not np.isfinite(margin).all():
        raise ArithmeticError("nonfinite LR margin")
    return expit(margin)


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
    attr = (
        None
        if graphs[0]["edge_attr"] is None
        else torch.as_tensor(field("edge_attr")[:, 0], device=device)
    )
    z = None
    if moments is not None:
        z = torch.as_tensor(
            (field("continuous") - moments[0]) / moments[1], dtype=torch.float32, device=device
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
        nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU()
    )


class Backbone(nn.Module):
    def __init__(self, cfg, track, seed):
        super().__init__()
        spec = cfg["tracks"][track]["host"]
        self.track = track
        self.name = spec["head"]
        w = spec["width"]
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(int(seed))
            self.nodes = nn.Embedding(len(cfg["node_categories"]), w)
            self.edges = nn.Embedding(3, w) if cfg["tracks"][track]["edge_categories"] else None
            # The S third layer was appended after the training head and projection.
            self.layers = nn.ModuleList([update(w) for _ in range(3 if track == "U" else 2)])
            self.head = nn.Linear(w if track == "U" else 2 * w, 2)
            self.projection = nn.Linear(1, w, bias=False) if cfg["dataset"] == "PROTEINS" else None
            if track == "S" and spec["layers"] == 3:
                self.layers.append(update(w))
        require(self.nodes.weight.dtype == torch.float32, "FP32 initialization required")

    def inputs(self, data):
        x, (src, dst), attr, z, _ = data
        h = self.nodes(x)
        if self.projection is not None:
            h = h + self.projection(z)
        e = self.edges(attr) if self.edges is not None else None
        for j, layer in enumerate(self.layers):
            msg = h[src]
            if self.track == "S":
                msg = (msg if e is None else msg + e).relu()
            z0 = h + torch.zeros_like(h).index_add(0, dst, msg)
            if j == len(self.layers) - 1:
                return h, msg, z0
            h = layer(z0)

    def encode(self, data):
        return self.layers[-1](self.inputs(data)[2])

    def forward(self, data):
        h, sizes = self.encode(data), data[-1]
        if self.track == "S":
            return self.head(mean_max(h, sizes))
        return self.head(
            torch.segment_reduce(
                h, "mean", lengths=torch.as_tensor(sizes, device=h.device), unsafe=True
            )
        )


def summaries(vectors, name, scales=None, *, strong=False):
    m = np.stack([v.mean(0) for v in vectors])
    if name == "R1" and not strong and scales in (None, {"m": 1.0}):
        if not np.isfinite(m).all():
            raise ArithmeticError("nonfinite node summary")
        return m, {"m": 1.0}
    blocks = dict(
        m=m,
        x=np.stack([v.max(0) for v in vectors]),
        h=m * np.sqrt(np.array(list(map(len, vectors)))[:, None]),
        d=np.stack([v.std(axis=0, ddof=0) for v in vectors]),
    )
    if not all(np.isfinite(x).all() for x in blocks.values()):
        raise ArithmeticError("nonfinite node summary")
    if scales is None:
        rms = {k: max(1e-6, float(np.sqrt(np.mean(x * x)))) for k, x in blocks.items()}
        scales = {k: rms["m"] / r for k, r in rms.items()}
    keys = {"R1": "m", "R2": "x", "R16": "hd"}[name]
    return np.column_stack([blocks[k] * scales[k] for k in keys]), scales


@torch.no_grad()
def features(net, graphs, moments, scales=None):
    vectors = []
    for j in range(0, len(graphs), 64):
        data = batch(graphs[j : j + 64], moments, "cpu")
        h = net.encode(data)
        vectors.extend(v.double().numpy() for v in h.split(data[-1]))
    return summaries(vectors, net.name, scales, strong=net.track == "S")


def snapshot(net):
    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    digest = sha256()
    for name, tensor in state.items():
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return state, digest.hexdigest()


def shuffle(cfg, seed, s, batch_seed):
    if batch_seed is not None:
        return np.random.Generator(np.random.PCG64(batch_seed))
    return np.random.default_rng([seed, s] if cfg["dataset"] == "PROTEINS" else seed)


class Trainer:
    def __init__(self, cfg, track, graphs, y, s, seed, batch_seed, device):
        self.created = perf_counter()
        validate_view(cfg, track, graphs)
        self.cfg, self.graphs, self.device = cfg, graphs, device
        self.y = binary(y, len(graphs))
        require(self.y.min() != self.y.max(), "single-class fit")
        self.seed, self.s = int(seed), int(s)
        self.moments = continuous(graphs)
        self.net = Backbone(cfg, track, seed)
        _, self.initial_hash = snapshot(self.net)
        self.net.to(device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=0.001, weight_decay=0.0001, eps=1e-8, betas=(0.9, 0.999)
        )
        self.rng = shuffle(cfg, seed, s, batch_seed)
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

        return len(idx)

    def finish(self, timings=None):
        ce = float(self.total / self.count)
        net = self.net.cpu().requires_grad_(False).eval()
        final, final_hash = snapshot(net)
        if not np.isfinite(ce) or not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ArithmeticError("nonfinite backbone")
        end = perf_counter()
        X, scales = features(net, self.graphs, self.moments)
        read = perf_counter()
        head = logistic(X, self.y)
        p = probability(head, X)
        if timings is not None:
            timings.update(
                init=self.started - self.created,
                gnn=end - self.started,
                readout=read - end,
                head=perf_counter() - read,
            )
        diag = dict(
            initial_sha256=self.initial_hash,
            final_sha256=final_hash,
            order_sha256=self.order_hash.hexdigest(),
            updates=self.updates,
            ce=ce,
            head=head["diag"],
            source_prediction_sha256=sha256(p.tobytes()).hexdigest(),
        )
        return dict(
            dataset=self.cfg["dataset"],
            track=net.track,
            final=final,
            scales=scales,
            continuous=self.moments,
            head=head,
            seed=self.seed,
            s=self.s,
            diag=diag,
        )


def benchmark(cfg, track, graphs, y, s, seed, batch_seed, device="cpu"):
    return Trainer(cfg, track, graphs, y, s, seed, batch_seed, device)


def fit(cfg, track, graphs, y, s, seed, batch_seed, device="cpu", epochs=200, timings=None):
    require(epochs > 0, "epochs")
    trainer = benchmark(cfg, track, graphs, y, s, seed, batch_seed, device)
    for _ in range(epochs * ((len(graphs) + 63) // 64)):
        trainer.step()
    return trainer.finish(timings)


def _load_net(cfg, track, state):
    require(state["track"] == track and state["dataset"] == cfg["dataset"], "model identity")
    net = Backbone(cfg, track, state["seed"])
    net.load_state_dict(state["final"], strict=True)
    return net.requires_grad_(False).eval()


def frozen(cfg, track, state, graphs):
    validate_view(cfg, track, graphs)
    return _load_net(cfg, track, state)


class Resident:
    """One CPU classifier with its fitted readout. Never holds target data."""

    def __init__(self, cfg, track, state):
        self.net = _load_net(cfg, track, state)
        self.dataset = cfg["dataset"]
        theta = state["head"]["theta"].copy()
        self.params = dict(
            continuous=state["continuous"], scales=state["scales"].copy(), head=dict(theta=theta)
        )
        self.w = torch.from_numpy(theta[:-1])
        self.c = float(theta[-1])


def _resolve(cfg, track, state, graphs):
    if isinstance(state, Resident):
        require(state.dataset == cfg["dataset"] and state.net.track == track, "resident identity")
        validate_view(cfg, track, graphs)
        return state.net, state.params
    return frozen(cfg, track, state, graphs), state


@torch.no_grad()
def predict(cfg, track, state, graphs):
    net, params = _resolve(cfg, track, state, graphs)
    X, _ = features(net, graphs, params["continuous"], params["scales"])
    return probability(params["head"], X)


@torch.no_grad()
def prefix(cfg, track, state, graphs):
    """CPU native batches, with the unmodified final layer retained for autograd."""
    net, params = _resolve(cfg, track, state, graphs)
    parts, vectors = [], []
    for j in range(0, len(graphs), 64):
        data = batch(graphs[j : j + 64], params["continuous"], "cpu")
        parts.append(net.inputs(data))
        last = net.layers[-1](parts[-1][2])
        vectors.extend(v.double().numpy() for v in last.split(data[-1]))
    h, msg, z0 = (torch.cat(a) for a in zip(*parts))
    X, scales = summaries(vectors, net.name, params["scales"], strong=track == "S")
    theta = params["head"]["theta"]
    return dict(
        h=h,
        msg=msg,
        z0=z0,
        layer=net.layers[-1],
        name=net.name,
        scales=scales.copy(),
        w=state.w if isinstance(state, Resident) else torch.from_numpy(theta[:-1].copy()),
        c=state.c if isinstance(state, Resident) else float(theta[-1]),
        sizes=[len(g["x"]) for g in graphs],
        p=probability(params["head"], X),
    )


@torch.no_grad()
def readout(cache, node_tensor):
    """Apply the original FP64 NumPy readout to post-update node states."""
    vectors = [v.double().numpy() for v in node_tensor.cpu().split(cache["sizes"])]
    X, _ = summaries(vectors, cache["name"], cache["scales"])
    return probability({"theta": np.r_[cache["w"].numpy(), cache["c"]]}, X)
