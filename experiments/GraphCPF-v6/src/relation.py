"""Source-only graph relation projection and immutable matching features."""
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graph import canonical_edges
from graphcpf_context import chunks
from graphcpf_train import update
from transport import EdgeRows

WIDTH = 16
FEATURES = 304
BLOCKS = (slice(0, 16), slice(16, 32), slice(32, 168), slice(168, 304))
ARMS = {"Relation": (0, 1, 2, 3), "Node": (0, 1), "Edge": (2, 3),
        "Mean": (0, 2), "Max": (1, 3)}


@dataclass(frozen=True)
class RelationGraph:
    x: torch.Tensor
    c: torch.Tensor
    edges: torch.Tensor
    endpoint: tuple
    bond: tuple


def svec(mat):
    inds = torch.triu_indices(WIDTH, WIDTH, device=mat.device)
    i, j = inds
    scales = torch.where(i == j, mat.new_tensor(1.), mat.new_tensor(math.sqrt(2)))
    return mat[..., i, j] * scales


def relation_inputs(graphs, cache, conditioner, schema, device):
    result = []
    with torch.no_grad():
        for graph_chunk, cache_chunk in zip(chunks(graphs, 64), chunks(cache, 64), strict=True):
            sizes = [len(g.centers) for g in cache_chunk]
            z = torch.cat([g.x_minus for g in cache_chunk]).to(device)
            condition = (z + conditioner(z)).split(sizes)
            for graph, cached, c in zip(graph_chunk, cache_chunk, condition, strict=True):
                index = {int(v): i for i, v in enumerate(cached.centers)}
                rows = [r for r in canonical_edges(graph.edge_index, graph.edge_attr)
                        if r[0] in index and r[1] in index]
                edges = torch.as_tensor([(index[u], index[v]) for u, v, _, _ in rows], dtype=torch.long,
                                        device=device).reshape(-1, 2)
                types = [tuple(int(graph.x[i, col]) for col in schema["node_types"])
                         for i in range(len(graph.x))]
                endpoint = tuple((types[u], types[v]) for u, v, _, _ in rows)
                bond = tuple(tuple(attr[col] for col in schema["bond_types"]) for _, _, attr, _ in rows)
                result.append(RelationGraph(cached.x[cached.centers].to(device), c, edges, endpoint, bond))
    return result


class Relation(nn.Module):
    def __init__(self, d, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.a = nn.Linear(d, WIDTH)
            self.b = nn.Linear(d, WIDTH)
            self.head = nn.Linear(FEATURES, 1)
            for layer in (self.a, self.b, self.head):
                nn.init.xavier_uniform_(layer.weight, gain=1.)
                nn.init.zeros_(layer.bias)
        self.register_buffer("upper", torch.triu_indices(WIDTH, WIDTH), persistent=False)

    def forward(self, graphs):
        x = torch.cat([g.x for g in graphs])
        c = torch.cat([g.c for g in graphs])
        ta, tb = self.a(x).tanh(), self.b(c).tanh()
        q = (ta * tb) / math.sqrt(WIDTH)
        nodes = [len(g.x) for g in graphs]
        edge_count = [len(g.edges) for g in graphs]
        offset = np.r_[0, np.cumsum(nodes)[:-1]]
        edges = torch.cat([g.edges + int(start) for g, start in zip(graphs, offset, strict=True)])
        u, v = q[edges[:, 0]], q[edges[:, 1]]
        i, j = self.upper
        r = (u[:, i] * v[:, j] + v[:, i] * u[:, j]) / 2
        scale = torch.where(i == j, 1., math.sqrt(2))
        n_mean, n_max = reduce_graph_rows(q, nodes)
        e_mean, e_max = reduce_graph_rows(r, edge_count)
        g = torch.cat((n_mean, n_max, e_mean * scale, e_max * scale), dim=1)
        return q, g, ta, tb


def reduce_graph_rows(values, lengths):
    lengths = torch.as_tensor(lengths, device=values.device, dtype=torch.long)
    sums = torch.segment_reduce(values, "sum", lengths=lengths)
    largest = torch.segment_reduce(values, "max", lengths=lengths)
    return (sums / lengths.clamp_min(1)[:, None],
            torch.where(lengths[:, None] > 0, largest, torch.zeros_like(largest)))


def seed_stream(seed, source):
    init, order = np.random.SeedSequence([81011, seed, source, 6]).spawn(2)
    return int(init.generate_state(1, dtype=np.uint32)[0]), np.random.default_rng(order)


def train(config, data, labels, width, seed, source, device):
    initial, rng = seed_stream(seed, source)
    model = Relation(width, initial).to(device)
    optimizer = torch.optim.AdamW([{"params": [model.a.weight, model.b.weight, model.head.weight],
                                    "weight_decay": config["settings"]["wd_psi"]},
                                   {"params": [model.a.bias, model.b.bias, model.head.bias], "weight_decay": 0.}],
                                  lr=.001)
    cfg = config["settings"]
    total_steps = int(np.ceil(len(data) / cfg["batch_size"])) * cfg["epochs"]
    step = 0
    losses = []
    schedule_hash = sha256()
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    for _ in range(cfg["epochs"]):
        epoch_loss = torch.zeros((), device=device)
        for ids in chunks(rng.permutation(len(data)), cfg["batch_size"]):
            lr = cfg["lr_min"] + (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * step / max(1, total_steps - 1))) / 2
            indexes = torch.as_tensor(ids, device=device)
            _, features, _, _ = model([data[i] for i in ids])
            loss = F.binary_cross_entropy_with_logits(model.head(features).flatten(), y[indexes])
            update(optimizer, loss, lr)
            epoch_loss += loss.detach() * len(ids)
            schedule_hash.update(np.asarray([len(ids), *ids], dtype="<i8").tobytes())
            schedule_hash.update(np.asarray(lr, dtype="<f8").tobytes())
            step += 1
        losses.append(float(epoch_loss / len(data)))
    if not np.isfinite(losses).all() or any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("nonfinite relation training")
    return model.eval().requires_grad_(False), {"loss": losses, "schedule_sha256": schedule_hash.hexdigest(),
                                                 "initial_seed": initial}


@torch.no_grad()
def features(model, graphs, ids):
    all_g, all_q, all_t = [], [], []
    rows = {}
    for part, graph_ids in zip(chunks(graphs, 64), chunks(ids, 64), strict=True):
        q, g, ta, tb = model(part)
        all_g.append(g.cpu().numpy())
        all_q.append(q.cpu().numpy())
        all_t.append(np.stack((ta.cpu().numpy(), tb.cpu().numpy())))
        for j, graph, qg in zip(graph_ids, part, q.split([len(item.x) for item in part]), strict=True):
            edge_q = qg[graph.edges].cpu().numpy().astype(np.float64)
            rows[int(j)] = EdgeRows(edge_q, graph.endpoint, graph.bond)
    g = np.concatenate(all_g).astype(np.float64)
    q = np.concatenate(all_q).astype(np.float64)
    tanh = np.concatenate(all_t, axis=1)
    w = model.head.weight.detach().cpu().double().numpy()[0]
    intercept = model.head.bias.detach().cpu().double().item()
    product = g * w
    margins = {name: sum(product[:, BLOCKS[i]].sum(axis=1) for i in blocks) + intercept
               for name, blocks in ARMS.items()}
    cov = (q - q.mean(axis=0)).T @ (q - q.mean(axis=0)) / len(q) if len(q) else np.zeros((16, 16))
    eig = np.linalg.eigvalsh(cov)
    total = np.square(eig).sum()
    diagnostics = {"block_rms": [float(np.sqrt(np.square(g[:, b]).mean())) for b in BLOCKS],
                   "weight_norm": [float(np.linalg.norm(w[b])) for b in BLOCKS],
                   "absolute_contribution": [float(np.abs(product[:, b]).mean()) for b in BLOCKS],
                   "saturation": (np.abs(tanh) > .99).mean(axis=(1, 2)).tolist() if len(q) else [0., 0.],
                   "participation_rate": float(eig.sum() ** 2 / total) if total else 0.}
    evid = tuple(np.concatenate([product[:, BLOCKS[i]] for i in indices], axis=1)
                 for indices in ((0, 2), (1, 3)))
    return evid, rows, margins, diagnostics
