"""GraphCPF v10 tensor kernels. All graph batches are disjoint unions."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def digest(*items):
    h = hashlib.sha256()
    for item in items:
        if isinstance(item, nn.Module):
            item = item.state_dict()
        if isinstance(item, dict):
            for key, value in item.items():
                h.update(key.encode())
                h.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(item)
    return h.hexdigest()


def snapshot(module):
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


class Streams:
    def __init__(self, ds, seed, source):
        self.prefix = [81011, ds["dataset_code"], seed, source]

    def sequence(self, stream, slot=4, *extra):
        return np.random.SeedSequence([*self.prefix, slot, stream, *extra])

    def rng(self, *args):
        return np.random.default_rng(self.sequence(*args))

    def init(self, module, stream):
        gen = torch.Generator().manual_seed(int(self.sequence(stream).generate_state(1)[0]))
        for layer in module.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(layer.weight, generator=gen)
                if getattr(layer, "bias", None) is not None:
                    nn.init.zeros_(layer.bias)
        return module


def offsets(counts):
    return counts.cumsum() - counts


def expand(counts):
    group = np.repeat(np.arange(len(counts)), counts)
    return group, np.arange(len(group)) - offsets(counts)[group]


def masks(counts, fraction, rng):
    # A random permutation restricted to each graph gives independent uniform subsets.
    take = np.maximum(1, np.floor(counts * fraction + .5).astype(np.int64))
    group = np.repeat(np.arange(len(counts)), counts)
    perm = rng.permutation(len(group))
    grouped = perm[group[perm].argsort(kind="stable")]
    owner, local = expand(take)
    return grouped[offsets(counts)[owner] + local], 1. / (len(counts) * take[owner])


class Domain:
    def __init__(self, ds, graphs, device, stats=None):
        self.device = device
        self.ids = np.array([g for g, _, _ in graphs])
        self.n = np.array([len(x) for _, x, _ in graphs])
        self.e = np.array([a.size(1) for _, _, a in graphs])
        self.starts = offsets(self.n)
        self.edges = offsets(self.e)
        self.arc = torch.cat([a for _, _, a in graphs], dim=1).numpy()
        self.vocab = len(ds["node_categories"])
        self.cont = ds["continuous"] != "none"
        raw = torch.cat([x for _, x, _ in graphs])
        cat = raw[:, 0].long()
        if (raw.shape != (self.n.sum(), 1 + self.cont) or not raw.isfinite().all()
                or not torch.equal(cat, raw[:, 0]) or cat.min() < 0 or cat.max() >= self.vocab
                or self.n.min() < 1):
            raise ValueError("invalid node fields")
        self.cat = cat.to(device)
        self.stats = stats
        self.scalar = None
        if self.cont:
            col = raw[:, 1:]
            if stats is None:
                self.stats = (float(col.mean()), max(float(col.std(correction=0)), 1e-6))
            z = ((col - self.stats[0]) / self.stats[1]).float()
            if not z.isfinite().all():
                raise ValueError("invalid continuous transform")
            self.scalar = z.to(device)

    def batches(self, order=None):
        if order is None:
            order = np.arange(len(self.ids))
        for start in range(0, len(order), 64):
            yield Batch(self, order[start:start+64])


class Batch:
    def __init__(self, data, order):
        self.ids = data.ids[order]
        self.counts = n = data.n[order]
        node, i = expand(n)
        edge, j = expand(data.e[order])
        arc = data.arc[:, data.edges[order][edge] + j] + offsets(n)[edge]
        # Pack index transfers. Every registered adjacency has both orientations.
        packed = np.concatenate([data.starts[order][node] + i, node, *arc, n, order])
        idx, self.group, self.src, self.dst, cnt, self.order = torch.from_numpy(
            packed).to(data.device, non_blocking=True).split(
                [len(i), len(i), len(j), len(j), len(n), len(n)])
        self.count = cnt[:, None]
        self.cat = data.cat.index_select(0, idx)
        self.scalar = None if not data.cont else data.scalar.index_select(0, idx)

    def neighbors(self, x):
        return torch.zeros_like(x).index_add_(0, self.dst, x.index_select(0, self.src))

    def mean(self, x):
        return x.new_zeros(len(self.ids), x.size(1)).index_add_(0, self.group, x) / self.count

    def masking(self, fraction, rng):
        ix, w = masks(self.counts, fraction, rng)
        return self._mask(ix, w)

    def evaluation(self, streams, slot, replica):
        parts = [masks(np.array([n]), .30, streams.rng(7, slot, int(g), replica))
                 for g, n in zip(self.ids, self.counts)]
        return self._mask(np.concatenate([p[0]+k for p, k in zip(parts, offsets(self.counts))]),
                          np.concatenate([p[1] for p in parts]) / len(parts))

    def _mask(self, ix, w):
        return (torch.from_numpy(ix).to(self.cat.device, non_blocking=True),
                torch.from_numpy(w.astype(np.float32)).to(self.cat.device, non_blocking=True))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128),
                                 nn.LayerNorm(128), nn.ReLU())

    def forward(self, x, b):
        return self.net((1 + self.eps) * x + b.neighbors(x))


class Encoder(nn.Module):
    def __init__(self, domain, streams):
        super().__init__()
        self.emb = nn.Embedding(domain.vocab, 128)
        self.scalar = nn.Linear(1, 128, bias=False) if domain.cont else None
        self.blocks = nn.ModuleList(Block() for _ in range(3))
        streams.init(self, 0)

    def project(self, b):
        x = self.emb(b.cat)
        return x if self.scalar is None else x + self.scalar(b.scalar)

    def forward(self, b, adapter=None, q=None, collect=None, ratios=None):
        x = self.project(b)
        if q is not None:
            x = x @ q[0].T
        if collect is not None:
            collect.append(x)
        for i, block in enumerate(self.blocks):
            base = block(x, b) if q is None else block(x @ q[i], b) @ q[i+1].T
            if adapter is None:
                x = base
            else:
                delta = adapter[i](x, b)
                if ratios is not None:
                    ratios.append((delta.norm(), base.norm()))
                x = base + delta
            if collect is not None:
                collect.append(x)
        return b.mean(x)


class Recovery(nn.Module):
    def __init__(self, domain, streams):
        super().__init__()
        self.encoder = Encoder(domain, streams)
        self.mask = nn.Parameter(torch.zeros(128))
        self.head = streams.init(nn.Linear(128, domain.vocab + domain.cont), 8)

    def logits(self, b, ix):
        x = self.encoder.project(b).index_copy(0, ix, self.mask.expand(len(ix), -1))
        for block in self.encoder.blocks:
            x = block(x, b)
        return self.head(x.index_select(0, ix))

    def forward(self, b, mask, evaluate=False):
        ix, w = mask
        pred = self.logits(b, ix)
        y = b.cat.index_select(0, ix)
        logits = pred if b.scalar is None else pred[:, :-1]
        loss = F.cross_entropy(logits, y, reduction="none") @ w
        mse = None
        if b.scalar is not None:
            mse = (pred[:, -1] - b.scalar.index_select(0, ix).flatten()).square() @ w
            loss = (loss + mse) / 2
        if not evaluate:
            return loss
        acc = (logits.argmax(1) == y).float() @ w
        return torch.stack([loss, acc] if mse is None else [loss, acc, mse])


class Adapter(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.v0 = nn.Linear(128, rank, bias=False)
        self.v1 = nn.Linear(128, rank, bias=False)
        self.u = nn.Linear(rank, 128, bias=False)

    def forward(self, x, b):
        return self.u(F.gelu(self.v0(x) + b.neighbors(F.gelu(self.v1(x)))))


class Task(nn.Module):
    def __init__(self, streams, rank):
        super().__init__()
        self.layers = None
        if rank:
            self.layers = streams.init(nn.ModuleList(Adapter(rank) for _ in range(3)), 5)
            for layer in self.layers:
                nn.init.zeros_(layer.u.weight)
        self.head = streams.init(nn.Linear(128, 2), 9)

    def forward(self, b, encoder, q=None, ratios=None):
        return self.head(encoder(b, self.layers, q, ratios=ratios))
