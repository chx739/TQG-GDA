"""V12 strong readouts and source moments, V14 deterministic training and LR."""
import numpy as np
import torch
from torch import nn

from src.host14 import GINE, batch, logistic, probability
from data_ext import PLAN, require


def network(track, seed):
    require(track == "S", "track")
    return GINE(PLAN, seed)


def continuous(graphs):
    if graphs[0]["continuous"] is None:
        return None
    x = np.concatenate([g["continuous"] for g in graphs])
    return float(x.mean()), max(float(x.std()), 1e-6)


def readout(vectors, name, scales=None):
    m = np.stack([v.mean(0) for v in vectors])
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
def features(net, cfg, graphs, moments, scales=None):
    vectors = []
    for j in range(0, len(graphs), 64):
        data = batch(graphs[j : j + 64], moments, "cpu")
        h = net.encode(data)
        vectors.extend(v.double().numpy() for v in h.split(data[-1]))
    return readout(vectors, cfg["strong_host"]["head"], scales)


def fit(track, graphs, y, seeds, epochs=200, device="cuda"):
    if y.min() == y.max():
        return None, dict(
            prior=float(y[0]), diag=dict(reason="single_class", updates=0)
        )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed, order = seeds
    moments = continuous(graphs)
    net = network(track, seed).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    rng = np.random.default_rng(order)
    for _ in range(epochs):
        total = 0.0
        ids = rng.permutation(len(y))
        for j in range(0, len(y), 64):
            ix = ids[j : j + 64]
            data = batch([graphs[i] for i in ix], moments, device)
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
    net.cpu().requires_grad_(False).eval()
    X, scales = features(net, PLAN, graphs, moments)
    head = dict(logistic(X, y), scales=scales, moments=moments)
    return {k: t.numpy() for k, t in net.state_dict().items()}, head


def predict(track, model, graphs):
    state, head = model
    if state is None:
        return np.full(len(graphs), head["prior"])
    net = network(track, 0)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    net.eval()
    X, _ = features(net, PLAN, graphs, head["moments"], head["scales"])
    return probability(head, X)
