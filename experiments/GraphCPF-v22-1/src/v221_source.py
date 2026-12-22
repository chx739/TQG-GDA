"""Single-source GIN. No file access, target fitting, or dataset dispatch."""
from collections import Counter
import hashlib
import json
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CANDIDATES = (5, 10, 15, 20, 30, 45, 60, 75, 90)


def _configure(device):
    if torch.device(device).type == "cuda":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _ordered(graphs, y):
    gids = [int(g["gid"]) for g in graphs]
    y = np.asarray(y)
    if not gids or len(set(gids)) != len(gids):
        raise ValueError("Expected unique graph IDs")
    if y.shape != (len(gids),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary source label per graph")
    order = np.argsort(gids)
    return [graphs[i] for i in order], y[order].astype(np.int64)


def _nodes(g):
    ids = g["node_ids"]
    attrs = g["attr"] if g["attr"] is not None else [None] * len(ids)
    if not ids or len(set(ids)) != len(ids) or len(ids) != len(g["nodes"]) or len(attrs) != len(ids):
        raise ValueError("Expected nonempty aligned nodes with unique identities")
    order = sorted(range(len(ids)), key=ids.__getitem__)
    return order, [int(g["nodes"][i]) for i in order], [attrs[i] for i in order]


def _encoder(graphs):
    vocab, values = {}, []
    for g in graphs:  # already ordered by gid
        _, nodes, attrs = _nodes(g)
        for node in nodes:
            vocab.setdefault(node, len(vocab))
        values.extend(a for a in attrs if a is not None)
    mean = float(np.mean(values, dtype=np.float64)) if values else 0.
    scale = float(np.std(values, dtype=np.float64)) if values else 1.
    if not np.isfinite([mean, scale]).all():
        raise ValueError("Nonfinite source statistics")
    return dict(vocab=vocab, mean=mean, scale=scale or 1.)


def _encode(g, enc, edges=None):
    order, nodes, attrs = _nodes(g)
    inverse = np.argsort(order)
    n = len(nodes)
    vocab = enc["vocab"]
    types = np.array([vocab.get(t, len(vocab)) for t in nodes], dtype=np.int64)
    values = np.array([[0. if a is None else (a - enc["mean"]) / enc["scale"],
                        float(a is None)] for a in attrs])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite node input")
    pairs = set()
    for a, b in g["edges"] if edges is None else edges:
        if not (0 <= a < n and 0 <= b < n):
            raise ValueError("Nonlocal edge")
        if a != b:
            i, j = inverse[a], inverse[b]
            pairs.update(((i, j), (j, i)))
    dst, src = np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2).T
    return types, values, src, np.bincount(dst, minlength=n), inverse


def _pack(rows, device):
    types, values, src, degree, _ = zip(*rows)
    sizes = np.array(list(map(len, types)), dtype=np.int64)
    offsets = sizes.cumsum() - sizes
    arrays = (np.concatenate(types), np.concatenate(values).astype(np.float32),
              np.concatenate([s + offset for s, offset in zip(src, offsets)]),
              np.concatenate(degree), sizes)
    return tuple(torch.as_tensor(a, device=device) for a in arrays)


def _sum(x, lengths):
    # Contiguous, canonical segments, including empty neighborhoods.
    return torch.segment_reduce(x, "sum", lengths=lengths, unsafe=True)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.LayerNorm(128))

    def forward(self, h, src, degree):
        neighbors = _sum(h.index_select(0, src), degree)
        return self.mlp((1 + self.eps) * h + neighbors)


class _GIN(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.embedding = nn.Embedding(k + 1, 128)
        self.attr = nn.Linear(2, 128)
        self.layers = nn.ModuleList(_Layer() for _ in range(3))
        self.head = nn.Linear(384, 1)

    def prefix(self, batch):
        types, values, src, degree, _ = batch
        h = self.embedding(types) + self.attr(values)
        h1 = self.layers[0](h, src, degree).relu()
        return h1, self.layers[1](h1, src, degree)

    def forward(self, batch, transform=None):
        _, _, src, degree, sizes = batch
        h1, u = self.prefix(batch)
        if transform is not None:
            p, mu, delta = transform
            u = u + ((u - mu) @ p @ delta.T) @ p.T
        h2 = u.relu()
        h3 = self.layers[2](h2, src, degree).relu()
        readout = _sum(torch.cat((h1, h2, h3), 1), sizes) / sizes.float().sqrt()[:, None]
        return self.head(readout).flatten(), readout


def _batches(rows, batch_size, device):
    for start in range(0, len(rows), batch_size):
        yield _pack(rows[start:start + batch_size], device)


@torch.no_grad()
def _predict(model, batches, transform=None, counts=None, key="prediction_batches"):
    results = []
    for batch in batches:
        results.append(model(batch, transform))
        if counts is not None:
            counts[key] += 1
    z, h = zip(*results)
    out = tuple(torch.cat(parts).cpu().numpy() for parts in (z, h))
    if not all(np.isfinite(a).all() for a in out):
        raise FloatingPointError("Nonfinite GIN output")
    return out


class Inference:
    """Frozen model from a plain dict compatible with torch.load(weights_only=True)."""
    def __init__(self, checkpoint, device):
        _configure(device)
        self.device = device
        self.encoder = checkpoint["encoder"]
        self.batch_size = checkpoint["batch_size"]
        with torch.random.fork_rng(devices=[]):
            self.model = _GIN(len(self.encoder["vocab"]))
        self.model.load_state_dict(checkpoint["state"])
        self.model.to(device).eval().requires_grad_(False)
        self._cache = {}
        self.forward_counts = Counter(feature_batches=0, prediction_batches=0)

    @torch.no_grad()
    def features(self, graphs, edge_sets=None):
        if edge_sets is None:
            edge_sets = [None] * len(graphs)
        rows = [_encode(g, self.encoder, e) for g, e in zip(graphs, edge_sets, strict=True)]
        k = len(self.encoder["vocab"])
        out = []
        for start in range(0, len(rows), self.batch_size):
            chunk = rows[start:start + self.batch_size]
            u = self.model.prefix(_pack(chunk, self.device))[1].cpu().numpy()
            self.forward_counts["feature_batches"] += 1
            if not np.isfinite(u).all():
                raise FloatingPointError("Nonfinite layer two")
            offset = 0
            for types, values, _, _, inverse in chunk:
                n = len(types)
                ref = np.zeros((n, k + 1))
                ref[np.arange(n), types] = 1 / np.sqrt(k)
                ref[:, k] = values[:, 0]  # also clears OOV sentinel
                out.append(dict(u2=u[offset:offset+n][inverse], ref=ref[inverse]))
                offset += n
        return out

    def predict(self, graphs, P=None, mu=None, Q=None):
        transform = None
        if any(x is not None for x in (P, mu, Q)):
            p, center, q = (np.asarray(x, dtype=float) for x in (P, mu, Q))
            if (p.ndim != 2 or p.shape[0] != 128 or center.shape != (128,)
                    or q.shape != (p.shape[1], p.shape[1])):
                raise ValueError("Invalid transform dimensions")
            delta = q - np.eye(len(q))
            if delta.any():
                transform = tuple(torch.as_tensor(a.copy(), device=self.device, dtype=torch.float32)
                                  for a in (p, center, delta))
        # Value keys prevent stale reuse after mutation or across same-ID graphs.
        key = tuple((tuple(g["node_ids"]), tuple(g["nodes"]),
                     None if g["attr"] is None else tuple(g["attr"]),
                     tuple(map(tuple, g["edges"]))) for g in graphs)
        if key not in self._cache:
            rows = [_encode(g, self.encoder) for g in graphs]
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = list(_batches(rows, self.batch_size, self.device))
        return _predict(self.model, self._cache[key], transform, self.forward_counts)


def _weights(y, mode):
    counts = np.bincount(y, minlength=2)
    if counts.min() == 0:
        raise ValueError("Both source classes are required")
    if mode == "balanced":
        return len(y) / (2 * counts[y])
    if mode == "natural":
        return np.ones(len(y))
    raise ValueError("Unknown source loss")


def _loss(z, y, weights):
    return (F.binary_cross_entropy_with_logits(z, y, reduction="none") * weights).mean()


def _nll(y, z):
    return np.logaddexp(0., (1 - 2*y) * z.astype(np.float64))


def _metrics(y, prediction, prefix, mode):
    z, h = (a.astype(np.float64) for a in prediction)
    nll = _nll(y, z)
    correct = (z >= 0) == y
    balanced = _weights(y, "balanced")
    metrics = dict(loss=float(np.mean(_weights(y, mode) * nll)),
                   balanced_loss=float(np.mean(balanced * nll)),
                   nll=float(nll.mean()), acc=float(correct.mean()),
                   bal_acc=float(np.mean(balanced * correct)),
                   abs_logit=float(np.abs(z).mean()), logit_std=float(z.std()),
                   pred_pos_rate=float((z >= 0).mean()))
    row = {prefix + "_" + key: value for key, value in metrics.items()}
    if prefix == "val":
        from sklearn.metrics import roc_auc_score
        power = np.linalg.svd(h - h.mean(0), compute_uv=False)**2
        power = power[power > 0]
        prob = power / power.sum() if len(power) else power
        norms = np.linalg.norm(h, axis=1)
        unit = h[norms > 0] / norms[norms > 0, None]
        pairs = (unit @ unit.T)[np.triu_indices(len(unit), 1)]
        row.update(val_auroc=float(roc_auc_score(y, z)),
                   eff_rank=float(np.exp(-prob @ np.log(prob))) if len(prob) else 0.,
                   mean_cosine=float(pairs.mean()) if len(pairs) else None,
                   zero_norm=int((norms == 0).sum()))
    return row


def _trajectory(graphs, y, seed, recipe, epochs, device, fold=0, validation=None, counts=None):
    counts = Counter() if counts is None else counts
    _configure(device)
    batch_size = int(recipe["batch_size"])
    mode = recipe["source_loss"]
    weights = _weights(y, mode)
    encoder = _encoder(graphs)
    rows = [_encode(g, encoder) for g in graphs]
    train_batches = list(_batches(rows, batch_size, device))
    if validation is not None:
        val_graphs, val_y = validation
        val_batches = list(_batches([_encode(g, encoder) for g in val_graphs], batch_size, device))
    init, shuffle = np.random.SeedSequence([int(seed), fold]).spawn(2)
    rng = np.random.default_rng(shuffle)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(init.generate_state(1, dtype=np.uint64)[0]))
        model = _GIN(len(encoder["vocab"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"],
                                  weight_decay=recipe["weight_decay"], betas=(.9, .999),
                                  eps=1e-8, foreach=False, fused=False)
    parameters = sum(p.numel() for p in model.parameters())
    embedding = model.embedding.weight.numel()
    counts.update(parameters=parameters, active_parameters=parameters - 128)
    diagnostics = dict(n_total=len(y), pos_rate=float(y.mean()), fold=fold,
                       branch="gin", layers=3, width=128, gates=0, views=1,
                       embedding_rows=model.embedding.num_embeddings,
                       embedding_parameters=embedding, parameters=parameters,
                       active_parameters=parameters - 128,  # OOV row absent in source fitting
                       non_embedding_parameters=parameters - embedding,
                       source_loss=mode, calibration=None, curves=[])
    checkpoints, heldout = {}, {}
    for epoch in range(1, max(epochs)+1):
        model.train()
        order = rng.permutation(len(y))
        losses = []
        for start in range(0, len(y), batch_size):
            idx = order[start:start + batch_size]
            batch = _pack([rows[i] for i in idx], device)
            labels = torch.as_tensor(y[idx], device=device, dtype=torch.float32)
            w = torch.as_tensor(weights[idx], device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)[0]
            counts["training_batches"] += 1
            loss = _loss(logits, labels, w)
            loss.backward()
            optimizer.step()
            counts["optimizer_steps"] += 1
            losses.append(loss.detach())
        if not torch.isfinite(torch.stack(losses)).all():
            raise FloatingPointError("Nonfinite source loss")
        counts["epochs"] += 1
        if epoch != 1 and epoch not in epochs and epoch not in CANDIDATES:
            continue
        model.eval()
        train_pred = _predict(model, train_batches, counts=counts, key="train_eval_batches")
        row = dict(epoch=epoch, **_metrics(y, train_pred, "train", mode))
        if validation is not None:
            prediction = _predict(model, val_batches, counts=counts, key="validation_batches")
            row.update(_metrics(val_y, prediction, "val", mode))
            heldout[epoch] = prediction[0]
        elif epoch in epochs:
            checkpoints[epoch] = dict(encoder=encoder, batch_size=batch_size,
                                      state={k: v.detach().cpu().clone()
                                             for k, v in model.state_dict().items()})
        diagnostics["curves"].append(row)
    diagnostics["counts"] = dict(counts)
    return checkpoints, diagnostics, heldout


def fit_source(graphs, y, seed, recipe, epochs, device, *, counts=None):
    """Capture requested epochs from one uninterrupted trajectory."""
    graphs, y = _ordered(graphs, y)
    epochs = {int(e) for e in epochs}
    if not epochs or min(epochs) < 1:
        raise ValueError("Positive checkpoint epochs required")
    checkpoints, diagnostics, _ = _trajectory(graphs, y, seed, recipe, epochs, device, counts=counts)
    return checkpoints, diagnostics


def _select(losses):
    threshold = min(losses[e] for e in CANDIDATES) + 1e-10
    return min(e for e in CANDIDATES if losses[e] <= threshold)


def source_cv(graphs, y, seed, recipe, device, *, attempt=None):
    """Fold diagnostics for every source. Caller controls deployment of selection."""
    import v221_cost as cost
    import sklearn
    from sklearn.model_selection import StratifiedKFold

    graphs, y = _ordered(graphs, y)
    counts = np.bincount(y, minlength=2)
    info = dict(sklearn_version=sklearn.__version__, n_total=len(y),
                pos_rate=float(y.mean()), class_counts=counts.tolist(), folds=[], curves=[])
    if counts.min() < 4:
        info["reason"] = "fewer_than_four_graphs_in_one_class"
        return None, info
    epochs = (1,) + CANDIDATES
    logits = np.full((len(epochs), len(y)), np.nan)
    seen = np.zeros(len(y), dtype=int)
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=int(seed))
    for fold, (train, val) in enumerate(splitter.split(np.arange(len(y)), y), 1):
        np.add.at(seen, val, 1)
        if np.intersect1d(train, val).size or np.unique(np.r_[train, val]).size != len(y):
            raise ValueError("Invalid train/validation split")
        with cost.stage(attempt, "fold", device, recipe_index=0, recipe=recipe, fold=fold) as counts:
            _, diag, heldout = _trajectory(
                [graphs[i] for i in train], y[train], seed, recipe, epochs, device, fold,
                ([graphs[i] for i in val], y[val]), counts=counts)
        members = json.dumps([int(graphs[i]["gid"]) for i in val], separators=(",", ":"))
        diag.update(val_ids_sha256=hashlib.sha256(members.encode()).hexdigest(),
                    train_counts=np.bincount(y[train]).tolist(),
                    val_counts=np.bincount(y[val]).tolist())
        info["folds"].append(diag)
        for j, epoch in enumerate(epochs):
            if heldout[epoch].shape != (len(val),):
                raise ValueError("Missing validation predictions")
            logits[j, val] = heldout[epoch]
    if len(info["folds"]) != 4 or not (seen == 1).all() or not np.isfinite(logits).all():
        raise ValueError("Invalid out-of-fold coverage or logits")
    info["min_val_cls"] = min(min(f["val_counts"]) for f in info["folds"])
    losses = {}
    for j, epoch in enumerate(epochs):
        losses[epoch] = float(np.add.accumulate(_nll(y, logits[j]), dtype=np.float64)[-1] / len(y))
        rows = [f["curves"][j] for f in info["folds"]]
        pooled = dict(epoch=epoch, oof_nll=losses[epoch])
        for key in rows[0].keys() - {"epoch"}:
            values = [r[key] for r in rows if r[key] is not None]
            pooled[key] = float(np.mean(values)) if values else None
        info["curves"].append(pooled)
    info["candidate_nll"] = {str(e): losses[e] for e in CANDIDATES}
    return _select(losses), info
