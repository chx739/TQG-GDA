"""One source fit, fixed source encoding and per-graph score derivatives (§3).

No I/O. The caller binds domain identities and graph order before giving the
source role its private labels or the blind role its current unlabeled graphs.
"""
import copy
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


SCHEDULE = (75, 25)
CURVE_EPOCHS = (1, 25, 50, 75)
BATCH = 96


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _labels(y, n):
    y = np.asarray(y)
    _check(y.shape == (n,) and np.isin(y, (0, 1)).all() and np.unique(y).size == 2,
           "both binary source classes required")
    return y.astype(np.int64)


def _values(g):
    x = np.asarray(g["attr"], np.float64)
    _check(len(g["nodes"]) and x.shape == (len(g["nodes"]),) and not np.isinf(x).any(),
           "invalid node columns")
    return x


def fit_stat(graphs):
    """Assign types in order of first source occurrence, invariant to renaming."""
    _check(len(graphs), "empty source")
    types = dict.fromkeys(int(t) for g in graphs for t in g["nodes"])
    vocab = {t: i for i, t in enumerate(types, 1)}
    x = np.concatenate([_values(g) for g in graphs])
    x = x[np.isfinite(x)]
    mean, std = (float(x.mean()), float(x.std()) or 1.) if x.size else (0., 1.)
    _check(math.isfinite(mean) and math.isfinite(std), "non-finite source statistics")
    return vocab, mean, std


def _encode(g, stat):
    vocab, mean, std = stat
    types = np.array([vocab.get(int(t), 0) for t in g["nodes"]], np.int64)
    val = _values(g)
    missing = np.isnan(val)
    x = np.where(missing, 0., (val - mean) / std).clip(-4, 4)
    edges = set()
    for i, j in g["edges"]:
        _check(0 <= i < len(types) and 0 <= j < len(types), "edge outside graph")
        if i != j:
            edges.update(((i, j), (j, i)))
    dst, src = np.asarray(sorted(edges), np.int64).reshape(-1, 2).T
    return (types, np.stack((x, missing), axis=1).astype(np.float32),
            src, np.bincount(dst, minlength=len(types)))


class _Graphs:
    def __init__(self, graphs, stat, device):
        self.n, self.device = len(graphs), device
        _check(self.n, "empty graph collection")
        self.rows = [_encode(g, stat) for g in graphs]
        self.sizes = np.array([len(row[0]) for row in self.rows], np.int64)
        self.blocks = [self.pack(np.arange(i, min(i + BATCH, self.n)))
                       for i in range(0, self.n, BATCH)]

    def pack(self, ix):
        typ, val, src, deg = zip(*(self.rows[i] for i in ix))
        sizes = self.sizes[ix]
        offsets = sizes.cumsum() - sizes
        arrays = (np.concatenate(typ), np.concatenate(val),
                  np.concatenate([s + off for s, off in zip(src, offsets)]),
                  np.concatenate(deg), sizes, np.repeat(np.arange(len(ix)), sizes))
        return tuple(torch.as_tensor(a, device=self.device) for a in arrays)


def make_graphs(graphs, stat, device="cpu"):
    return _Graphs(graphs, stat, device)


def _sum(x, lengths):
    return torch.segment_reduce(x, "sum", lengths=lengths, unsafe=True)


class _Layer(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        self.eps = nn.Parameter(torch.zeros(()))
        self.a = nn.Linear(128, 128)
        self.drop = nn.Dropout(.15)
        self.b = nn.Linear(128, 128)
        self.ln = nn.LayerNorm(128)

    def forward(self, h, src, degree, t=None, r=None):
        # For score derivatives t is zero with a separate variable per graph.
        # These terms implement theta + t*r with the ordinary forward at t=0.
        u = (1 + self.eps) * h + _sum(h.index_select(0, src), degree)
        if t is not None:
            u = u + t * (r["eps"] * h)
        a = self.a(u)
        if t is not None:
            a = a + t * F.linear(u, r["a.weight"], r["a.bias"])
        x = self.drop(F.relu(a))
        b = self.b(x)
        if t is not None:
            b = b + t * F.linear(x, r["b.weight"], r["b.bias"])
        z = self.ln(b)
        if t is not None:
            unit = F.layer_norm(b, self.ln.normalized_shape, eps=self.ln.eps)
            z = z + t * (unit * r["ln.weight"] + r["ln.bias"])
        return F.relu(z + self.residual * h)


class Model(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size + 1, 128, padding_idx=0)
        self.attr = nn.Linear(2, 128)
        self.layers = nn.ModuleList([_Layer(gamma) for gamma in (0., .5, .5)])
        self.head = nn.Linear(384, 1)

    def forward(self, batch, features=False, coeff=None, dirs=None):
        typ, val, src, degree, sizes, graph = batch
        h = self.token(typ) + self.attr(val.to(dtype=self.attr.weight.dtype))
        node_coeff = None if coeff is None else coeff.index_select(0, graph)
        states = []
        for i, layer in enumerate(self.layers):
            t = None if node_coeff is None else node_coeff[:, i:i+1]
            h = layer(h, src, degree, t, None if dirs is None else dirs[i])
            states.append(h)
        z = _sum(torch.cat(states, dim=1), sizes) / sizes.to(h.dtype).sqrt()[:, None]
        f = self.head(z).flatten()
        return (f, z) if features else f


def load_model(ck, tag, device="cpu"):
    model = Model(len(ck["stat"][0]))
    model.load_state_dict(ck["states"][tag], strict=True)
    return model.to(device).eval()


def _array(tensor):
    x = tensor.detach().cpu().double().numpy()
    _check(np.isfinite(x).all(), "non-finite model output")
    return x


@torch.no_grad()
def evaluate(model, data):
    """Return (representation, raw score) in the input order."""
    model.eval()
    logits, pooled = zip(*(model(b, features=True) for b in data.blocks))
    return _array(torch.cat(pooled)), _array(torch.cat(logits))


def features(model, data):
    return evaluate(model, data)[0]


@torch.enable_grad()
def directions(model, data, y):
    """Negative gradient of graph-uniform source BCE at the written reference."""
    model.eval()
    labels = torch.as_tensor(_labels(y, data.n), device=data.device,
                             dtype=model.head.weight.dtype)
    groups = tuple(dict(layer.named_parameters()) for layer in model.layers)
    dirs = tuple({k: torch.zeros_like(p) for k, p in group.items()} for group in groups)
    params = [p for group in groups for p in group.values()]
    outputs = [d for group in dirs for d in group.values()]
    start = 0
    for batch in data.blocks:
        logits = model(batch)
        end = start + len(logits)
        loss = F.binary_cross_entropy_with_logits(logits, labels[start:end], reduction="sum")
        grads = torch.autograd.grad(loss / data.n, params)
        for d, grad in zip(outputs, grads, strict=True):
            d.sub_(grad)
        start = end
    _check(start == data.n and torch.isfinite(torch.cat([g.flatten() for g in outputs])).all(),
           "invalid source gradient")
    return dirs


@torch.enable_grad()
def jvp(model, data, dirs):
    """Raw j_l. Disconnected graphs and node-wise LN imply no cross terms.

    d(sum_i f_i)/d coeff[g,l] = d f_g/d coeff[g,l] = <grad_l f_g, r_l>.
    One reverse pass per block avoids both a per-graph parameter Jacobian and
    forward-mode or higher-order differentiation through segment_reduce.
    """
    model.eval()
    blocks = []
    for batch in data.blocks:
        coeff = model.head.weight.new_zeros((len(batch[4]), 3), requires_grad=True)
        f = model(batch, coeff=coeff, dirs=dirs)
        blocks.append(torch.autograd.grad(f.sum(), coeff)[0])
    return _array(torch.cat(blocks))


@torch.no_grad()
def move(model, dirs, coeffs):
    """In-place layer writeback. The caller supplies alpha / c."""
    coeffs = np.asarray(coeffs, np.float64)
    _check(coeffs.shape == (3,) and np.isfinite(coeffs).all(), "invalid layer step")
    for layer, r, a in zip(model.layers, dirs, coeffs, strict=True):
        for name, param in layer.named_parameters():
            param.add_(r[name], alpha=float(a))


def _model_info(model):
    params = sum(p.numel() for p in model.parameters())
    return dict(vocab=model.token.num_embeddings - 1, params=params,
                active_params=params - model.token.embedding_dim, views=1,
                depth=3, width=128, node_columns=2, edge_features=0)


def _curve(model, data, y, weights, epoch):
    h, f = evaluate(model, data)
    sv = np.linalg.svd(h - h.mean(0), compute_uv=False)
    p = sv[sv > 0]
    if p.size:
        p = p / p.sum()
    rank = float(np.exp(-p @ np.log(p))) if p.size else 0.
    lengths = np.linalg.norm(h, axis=1)
    u = h[lengths > 0] / lengths[lengths > 0, None]
    n = len(u)
    cosine = (float((np.square(u.sum(0)).sum() - np.square(u).sum()) / (n * (n - 1)))
              if n > 1 else None)
    return dict(epoch=epoch, role="online", n_total=data.n, pos_rate=float(y.mean()),
                train_loss=float((weights * np.logaddexp(0., f * (1 - 2 * y))).mean()),
                train_acc=float(((f >= 0) == y).mean() * 100),
                train_abs_logit=float(np.abs(f).mean()), eff_rank=rank, mean_cosine=cosine,
                min_val_cls=None, val_loss=None, val_nll=None, val_acc=None, val_auroc=None,
                val_bal_acc=None, val_abs_logit=None, val_logit_std=None, **_model_info(model))


def _order(n, seed, epoch):
    rng = np.random.default_rng([seed, epoch - 1, 175])
    return np.array_split(rng.permutation(n), math.ceil(n / BATCH))


def _lr(epoch):
    return .0005 * min(1., epoch / 3) * (.55 + .45 * math.cos(math.pi * (epoch - 1) / 74))


def _snapshot(model):
    out = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
    _check(all(torch.isfinite(t).all() for t in out.values()), "non-finite checkpoint")
    return out


def fit_source(graphs, y, seed, device="cpu"):
    """Single source trajectory. Store no labels, class weights or graph tensors."""
    start = time.perf_counter()
    y = _labels(y, len(graphs))
    stat = fit_stat(graphs)
    data = make_graphs(graphs, stat, device)
    weights = data.n / (2 * np.bincount(y)[y])
    labels = torch.as_tensor(y, device=device, dtype=torch.float32)
    w = torch.as_tensor(weights, device=device, dtype=torch.float32)
    torch.manual_seed(int(seed))
    model = Model(len(stat[0])).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001, foreach=False)
    curves, states, steps = [], {}, 0
    total, early = SCHEDULE
    for epoch in range(1, total + 1):
        model.train()
        opt.param_groups[0]["lr"] = _lr(epoch)
        for ix in _order(data.n, seed, epoch):
            i = torch.as_tensor(ix, device=device)
            opt.zero_grad(set_to_none=True)
            f = model(data.pack(ix))
            loss = F.binary_cross_entropy_with_logits(f, labels[i], weight=w[i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for avg, p in zip(ema.parameters(), model.parameters(), strict=True):
                    avg.lerp_(p, .04)
            steps += 1
        if epoch in CURVE_EPOCHS:
            curves.append(_curve(model, data, y, weights, epoch))
        if epoch in (early, total):
            states[f"O{epoch}"] = _snapshot(model)
            states[f"A{epoch}"] = _snapshot(ema)
    cost = dict(**_model_info(model), fit_epochs=total, steps=steps, train_forwards=steps,
                eval_forwards=len(curves) * len(data.blocks), src_graphs=data.n * total,
                src_nodes=int(data.sizes.sum()) * total, training_copies=2, exit_code=0,
                fit_seconds=time.perf_counter() - start)
    return dict(seed=int(seed), schedule=SCHEDULE, stat=stat, states=states,
                curves=curves, cost=cost)
