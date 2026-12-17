"""GINE host, CPU snapshots and legacy Strong conversion. No file access."""

import hashlib
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from spectrum11 import require


def stream(cfg, source, seed, number):
    seq = np.random.SeedSequence([81011, 11, cfg["dataset_code"], seed, source, number])
    return np.random.Generator(np.random.PCG64(seq))


def batch(graphs, device="cpu"):
    sizes = np.array([len(g["x"]) for g in graphs])
    require(sizes.min() > 0, "empty graph")

    def tensor(x):
        return torch.from_numpy(x).to(device, non_blocking=True)

    def column(key):
        if graphs[0][key] is None:
            require(all(g[key] is None for g in graphs), "mixed attributes")
            return None
        return tensor(np.concatenate([g[key] for g in graphs]))

    edges = np.concatenate(
        [g["edge_index"] + offset for g, offset in zip(graphs, sizes.cumsum() - sizes)], axis=1
    )
    return SimpleNamespace(
        x=column("x"),
        continuous=column("continuous"),
        edge=column("edge_attr"),
        ij=tensor(edges),
        sizes=sizes.tolist(),
        lengths=tensor(sizes),
    )


class Encoder(nn.Module):
    def __init__(self, cards, width):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(k, width) for k in cards)
        self.register_buffer("continuous_scale", torch.empty(0))

    def forward(self, x):
        if not self.embeddings:
            require(x is None, "unexpected edge attributes")
            return None
        require(x.shape[1] == len(self.embeddings), "wrong attributes")
        return sum(layer(x[:, i]) for i, layer in enumerate(self.embeddings))


def moments(graphs):
    values = torch.from_numpy(np.concatenate([g["continuous"][:, 0] for g in graphs]))
    require(values.dtype == torch.float64, "continuous precision")
    return torch.stack((values.mean(), values.std(correction=0).clamp_min(1e-6)))


def neighbors(h, ij, edge):
    src, dst = ij
    values = h[src]
    if edge is not None:
        values = values + edge
    return torch.zeros_like(h).index_add(0, dst, values.relu())


def reduce_rows(x, lengths, op="sum"):
    return torch.segment_reduce(x, op, lengths=lengths, unsafe=True)


def pool(h, g, readout, scales):
    if readout == "mean":
        return reduce_rows(h, g.lengths, "mean")
    h = h.double()
    if readout == "R1":
        return reduce_rows(h, g.lengths, "mean") * scales[0]
    if readout == "R2":
        # segment_reduce(max) does not split ties correctly for every upstream sign.
        return (
            torch.stack([part.amax(0) for part in h.split(g.sizes)]) * scales[1]
            if h.device.type == "cpu"
            else padded_readout(h, g, readout, scales)
        )
    if h.device.type == "cpu":
        parts = h.split(g.sizes)
        avg = torch.stack([p.mean(0) for p in parts])
        std = torch.stack([p.std(0, correction=0) for p in parts])
        return torch.cat([avg * g.lengths.double().sqrt()[:, None] * scales[2], std * scales[3]], 1)
    return padded_readout(h, g, readout, scales)


def padded_readout(h, g, readout, scales):
    lengths = g.lengths[:, None]
    col = torch.arange(max(g.sizes), device=h.device)
    valid = col < lengths
    index = (lengths.cumsum(0) - lengths + col).masked_fill(~valid, 0)
    x = h[index]
    mask = valid[:, :, None]
    if readout == "R2":
        return x.masked_fill(~mask, -torch.inf).amax(1) * scales[1]
    avg = x.masked_fill(~mask, 0.0).sum(1) / lengths
    centered = (x - avg[:, None]).masked_fill(~mask, 0.0)
    var = centered.square().sum(1) / lengths
    constant = ((x == x[:, :1]) | ~mask).all(1) | (var == 0)
    std = var.masked_fill(constant, 1.0).sqrt().masked_fill(constant, 0.0)
    return torch.cat((avg * lengths.double().sqrt() * scales[2], std * scales[3]), 1)


class Host(nn.Module):
    def __init__(self, cfg, strong=False):
        super().__init__()
        spec = cfg["strong_host" if strong else "host"]
        w = spec["width"]
        self.track = "Strong" if strong else "Main"
        self.readout = spec["head"] if strong else "mean"
        if cfg["dataset"] == "molhiv":
            nc, ec = cfg["node_cardinalities"], cfg["edge_cardinalities"]
        else:
            nc, ec = [len(cfg["node_categories"])], list(map(len, cfg["edge_categories"]))
        self.nodes = Encoder(nc, w)
        if cfg["dataset"] == "PROTEINS":
            self.register_buffer("moments", torch.tensor([0.0, 1.0], dtype=torch.float64))
            self.projection = nn.Linear(1, w, bias=False)
        self.edges = Encoder(ec, w)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.LayerNorm(w), nn.ReLU())
            for _ in range(spec["layers"])
        )
        if strong:
            self.register_buffer("scales", torch.ones(4, dtype=torch.float64))
        self.head = nn.Linear(
            w * (2 if self.readout == "R16" else 1), 1, dtype=torch.float64 if strong else torch.float32
        )

    def forward(self, g, response=None, trace=None):
        h = self.nodes(g.x)
        if hasattr(self, "projection"):
            h = h + self.projection(((g.continuous - self.moments[0]) / self.moments[1]).float())
        edge = self.edges(g.edge)
        for block in self.layers:
            m = neighbors(h, g.ij, edge)
            rm, z = (m, None) if response is None else response.apply(m, energy=trace is not None)
            out = block(h + rm)
            if trace is not None:
                trace.append((h.detach(), m.detach(), rm.detach(), z, out.detach()))
            h = out
        vector = pool(h, g, self.readout, getattr(self, "scales", None))
        return self.head(vector).flatten(), vector


def new_host(cfg, source, seed, strong=False, graphs=None):
    init = int(stream(cfg, source, seed, 0).integers(2**32, dtype=np.uint32))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(init)
        net = Host(cfg, strong)
    if graphs is not None and hasattr(net, "moments"):
        net.moments.copy_(moments(graphs))
    return net


def synthetic_strong(cfg, graphs, source, seed):
    net = new_host(cfg, source, seed, True, graphs)
    w = cfg["strong_host"]["width"]
    model = {k: v for k, v in net.state_dict().items() if not k.startswith("head.") and k != "scales"}
    model.update({"C0.weight": torch.zeros(2, 2 * w), "C0.bias": torch.zeros(2)})
    return dict(
        model=model,
        scales=dict(m=1.0, x=0.65, h=0.45, d=1.25),
        head=torch.cat([net.head.weight.detach().flatten(), net.head.bias.detach()]).tolist(),
    )


def checked_load(net, model):
    schema = net.state_dict()
    require(model.keys() == schema.keys(), "wrong tensor names")
    for k, v in model.items():
        require(
            v.shape == schema[k].shape
            and v.dtype == schema[k].dtype
            and v.device.type == "cpu"
            and torch.isfinite(v).all(),
            "invalid state " + k,
        )
    net.load_state_dict(model, strict=True)
    return net


def legacy(cfg, raw, graphs=None):
    require(set(raw) == {"model", "scales", "head"} and "strong_host" in cfg, "legacy contract")
    net = new_host(cfg, 0, 0, True)
    model = dict(raw["model"])
    w = cfg["strong_host"]["width"]
    for k, shape in (("C0.weight", (2, 2 * w)), ("C0.bias", (2,))):
        old = model.pop(k)
        require(old.shape == shape and old.dtype == torch.float32 and torch.isfinite(old).all(), "C0")
    if graphs is not None and hasattr(net, "moments"):
        require(torch.equal(model["moments"], moments(graphs)), "source moments")
    scales = torch.tensor([raw["scales"][k] for k in "mxhd"], dtype=torch.float64)
    require(scales[0] == 1 and torch.all(scales > 0), "scales")
    coef = torch.as_tensor(raw["head"], dtype=torch.float64)
    require(coef.ndim == 1, "LR vector")
    model.update({"scales": scales, "head.weight": coef[:-1][None], "head.bias": coef[-1:]})
    return checked_load(net, model)


def snapshot(cfg, net, source, seed, key):
    return dict(
        dataset=cfg["dataset"],
        track=net.track,
        source=source,
        seed=seed,
        key=key,
        model={k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()},
    )


def state_sha256(state):
    sha = hashlib.sha256()
    for name, value in sorted(state["model"].items()):
        a = value.detach().cpu().numpy()
        require(np.isfinite(a).all(), "nonfinite weights")
        sha.update(str((name, a.dtype.str, a.shape)).encode())
        sha.update(a.tobytes())
    return sha.hexdigest()


def restore(cfg, state, track=None, source=None, seed=None, graphs=None):
    if "track" not in state:
        require(track in (None, "Strong"), "history forbidden")
        return legacy(cfg, state, graphs)
    strong = state["track"] == "Strong"
    require(
        state["dataset"] == cfg["dataset"]
        and state["track"] in cfg["tracks"]
        and state["key"] in cfg["keys"]
        and state["key"].startswith("Strong_") == strong,
        "checkpoint identity",
    )
    if track is not None:
        require(
            (state["track"], state["source"], state["seed"], state["key"])
            == (track, source, seed, "Strong_Init" if strong else "Init"),
            "wrong origin",
        )
    net = checked_load(new_host(cfg, 0, 0, strong), state["model"])
    if graphs is not None and hasattr(net, "moments"):
        require(torch.equal(net.moments, moments(graphs)), "source moments")
    return net


def assemble_strong(cfg, graphs, source, seed, raw_state):
    net = legacy(cfg, raw_state, graphs)
    g = batch(graphs[:64])
    margin, vector = net(g)
    grad = torch.autograd.grad(margin.sum(), (vector, net.head.weight, net.head.bias))
    require(
        torch.equal(grad[0], net.head.weight.expand_as(vector))
        and torch.allclose(grad[1], vector.sum(0, keepdim=True), rtol=1e-12, atol=1e-12)
        and grad[2].item() == len(margin),
        "historical head gradient",
    )
    state = snapshot(cfg, net, source, seed, "Strong_Init")
    digest = state_sha256(state)
    return state, dict(
        track="Strong",
        key="Strong_Init",
        steps=0,
        epochs=[],
        drift=0.0,
        initial_sha256=digest,
        final_sha256=digest,
        head_gradient_verified=True,
    )


@torch.no_grad()
def predict(cfg, graphs, state):
    net = restore(cfg, state).eval()
    rows = [net(batch(graphs[i : i + 64])) for i in range(0, len(graphs), 64)]
    margins = torch.cat([x for x, _ in rows]).double().numpy()
    require(np.isfinite(margins).all(), "nonfinite prediction")
    return margins
