"""V24 source and student fits. No file I/O, target labels or model selection.

The checkpoint is source-private. All classifier forwards use V23 r0 arithmetic.
"""
import copy
import itertools
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


RADII = (0.125, 0.25, 0.50)
V23 = ("S02", "S03", "S28")
SOURCE_ARMS = ("S00", "S28")
SCHEDULE = (75, 25)


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _ids(graphs):
    # Synthetic fixtures without IDs use input positions. Production binds the
    # actual graph IDs and order to an authenticated domain index at the caller.
    present = ["gid" in g for g in graphs]
    _check(graphs and (all(present) or not any(present)), "missing graph IDs")
    ids = [int(g.get("gid", i)) for i, g in enumerate(graphs)]
    _check(len(set(ids)) == len(ids), "repeated graph ID")
    return ids


def _labels(y, n):
    y = np.asarray(y)
    _check(y.shape == (n,) and np.isin(y, [0, 1]).all(), "invalid source labels")
    return y.astype(np.int64)


def _split(ids, y, seed):
    _check(np.bincount(y, minlength=2).min() >= 2, "infeasible two-fold split")
    order = np.argsort(ids)
    rng = np.random.default_rng(seed)
    for attempt in range(1, 1001):
        p = rng.permutation(order)
        left, right = np.split(p, [len(p) // 2])
        if all(np.unique(y[a]).size == 2 for a in (left, right)):
            return [np.sort(left), np.sort(right)], attempt
    raise ValueError("two-fold split exhausted")


def _raw(graphs):
    out = []
    for g in graphs:
        nodes = tuple(int(t) for t in g["nodes"])
        n = len(nodes)
        val = np.asarray(g["attr"], dtype=np.float64)
        _check(n and val.shape == (n,), "invalid node columns")
        edges = set()
        for i, j in g["edges"]:
            _check(0 <= i < n and 0 <= j < n, "edge outside graph")
            if i != j:
                edges.update(((i, j), (j, i)))
        dst, src = np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 2).T
        out.append((nodes, val, src, np.bincount(dst, minlength=n)))
    return out


def _encoder(fit):
    vocab = {t: i + 1 for i, t in enumerate(sorted({t for g in fit for t in g[0]}))}
    xs = np.concatenate([g[1] for g in fit])
    xs = xs[np.isfinite(xs)]
    mean, std = (float(xs.mean()), float(xs.std()) or 1.) if len(xs) else (0., 1.)
    _check(math.isfinite(mean) and math.isfinite(std), "non-finite source statistics")
    return vocab, mean, std


def _encode(rows, stat):
    vocab, mean, std = stat
    out = []
    for nodes, val, src, deg in rows:
        missing = ~np.isfinite(val)
        x = np.stack([np.where(missing, 0., (val - mean) / std).clip(-4, 4), missing], 1)
        out.append((np.array([vocab.get(t, 0) for t in nodes], np.int64),
                    x.astype(np.float32), src, deg))
    return out


class _Graphs:
    def __init__(self, rows, stat, device):
        self.rows = _encode(rows, stat)
        self.device = device
        self.n = len(rows)
        self.sizes = np.array([len(g[0]) for g in rows], np.int64)
        self.blocks = [self.pack(np.arange(i, min(i + 96, self.n)))
                       for i in range(0, self.n, 96)]

    def pack(self, ix):
        typ, val, src, deg = zip(*(self.rows[i] for i in ix))
        sizes = self.sizes[ix]
        offsets = sizes.cumsum() - sizes
        arrays = (np.concatenate(typ), np.concatenate(val),
                  np.concatenate([s + off for s, off in zip(src, offsets)]),
                  np.concatenate(deg), sizes, np.repeat(np.arange(len(ix)), sizes))
        return tuple(torch.as_tensor(a, device=self.device) for a in arrays)


class _Source(_Graphs):
    def __init__(self, rows, y, stat, device):
        super().__init__(rows, stat, device)
        self.y = torch.as_tensor(y, dtype=torch.float32, device=device)
        counts = torch.bincount(self.y.long(), minlength=2).float()
        self.w = self.n / (2 * counts[self.y.long()])
        self.class_w = self.n / (2 * counts)


def _sum(x, lengths):
    return torch.segment_reduce(x, "sum", lengths=lengths, unsafe=True)


class Model(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size + 1, 128, padding_idx=0)
        self.attr = nn.Linear(2, 128)
        self.eps = nn.Parameter(torch.zeros(3))
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(.15),
                          nn.Linear(128, 128), nn.LayerNorm(128)) for _ in range(3)])
        self.head = nn.Linear(384, 1)

    def forward(self, batch, gain=None, fixed=False, features=False):
        typ, val, src, deg, sizes, gid = batch
        h = self.token(typ) + self.attr(val)
        states = []
        if gain is not None:
            gate = gain.reshape(-1, 3, 4).repeat_interleave(32, dim=2)
            if len(gate) > 1:
                gate = gate.index_select(0, gid)
        for l, layer in enumerate(self.layers):
            selfpart = (1 + self.eps[l]) * h
            neigh = _sum(h.index_select(0, src), deg)
            p = selfpart + neigh
            if gain is not None:
                p = p + gate[:, l, :] * (neigh - selfpart)
            u = layer(p)
            h = F.relu(u if l == 0 else u + .5 * h)
            states.append(h)
        z = _sum(torch.cat(states, dim=1), sizes) / sizes.float().sqrt()[:, None]
        f = (F.linear(z, self.head.weight.detach(), self.head.bias.detach())
             if fixed else self.head(z)).flatten()
        return (f, z) if features else f

    def body(self):
        return [p for k, p in self.named_parameters() if not k.startswith("head.")]


@torch.no_grad()
def _predict(model, graphs, gain=None):
    model.eval()
    outputs = [model(b, gain=gain, features=True) for b in graphs.blocks]
    f, h = (torch.cat(vals) for vals in zip(*outputs))
    _check(torch.isfinite(f).all() & torch.isfinite(h).all(), "non-finite prediction")
    return f, h


def _actions(model, graphs):
    f, h = _predict(model, graphs)
    by_radius = {}
    for r in RADII:
        cols = [f]
        for layer, sign in itertools.product(range(3), (1., -1.)):
            delta = f.new_zeros(3)
            delta[layer] = sign * r
            cols.append(_predict(model, graphs, delta.repeat_interleave(4))[0])
        by_radius[r] = torch.stack(cols, 1).cpu()
    return by_radius, h.cpu()


def _ce(f, y, w):
    return (F.binary_cross_entropy_with_logits(f, y, reduction="none") * w).mean()


def _jac(model, batch):
    gate = torch.zeros(len(batch[4]), 12, device=batch[0].device, requires_grad=True)
    z = model(batch, gate, True)
    return torch.autograd.grad(z.sum(), gate)[0].detach()


def _v23_direction(ja, jt, w, iso):
    # Preserve operation order of run_graphcpf_v23.sh, including CPU eigensolves.
    device = ja.device
    ja, jt, w = [v.detach().double().cpu().numpy() for v in (ja, jt, w)]
    jt = jt - jt.mean(0)
    ga = (ja.T * w) @ ja / w.sum()
    gt = jt.T @ jt / len(jt)
    h = np.eye(12) * (.25 / .50) ** 2 + ga
    l = np.linalg.solve(np.linalg.cholesky(h), np.eye(12))
    z = l @ gt @ l.T
    ev, v = np.linalg.eigh((z + z.T) * .5)
    if ev[-1] <= 1e-12:
        return torch.zeros(12, device=device)
    d = .25 * l.T @ v[:, -1]
    if iso:
        d = np.linalg.norm(d) * np.linalg.eigh((gt + gt.T) * .5)[1][:, -1]
    return torch.as_tensor(d, dtype=torch.float32, device=device)


def _v23_loss(model, source, ix, batch, ref, iso):
    a, q, u = np.array_split(ix, 3)
    _check(len(u) > 1, "V23 needs at least six graphs per source batch")
    A, B = source.pack(a), source.pack(q)
    ai, qi = [torch.as_tensor(i, device=source.device) for i in (a, q)]
    model.eval()
    d = _v23_direction(_jac(model, A), _jac(model, batch), source.w[ai], iso)
    b = .25
    with torch.no_grad():
        z, p, m = model(B), model(B, d), model(B, -d)
        y, w = source.y[qi], source.w[qi]
        debt = (torch.maximum(_ce(p, y, w), _ce(m, y, w)) - _ce(z, y, w)).clamp_min(0)
        trust = b * b / (b * b + 2 * debt)
        db = .5 * ((p - z).square().mean() + (m - z).square().mean())
    z, p, m = model(batch, fixed=True), model(batch, d, True), model(batch, -d, True)
    dt = .5 * ((p - z).var(unbiased=False) + (m - z).var(unbiased=False))
    risk = trust * torch.log1p(dt / (b * b + db))
    std0 = (ref.var(unbiased=False) + 1e-6).sqrt()
    guard = F.relu(.7 - (z.var(unbiased=False) + 1e-6).sqrt() / std0).square()
    return {"risk": risk, "guard": guard}


def _targets(key, aux, target):
    fields = {"w": (target.n,)}
    if key in ("S25", "S26"):
        fields.update(h=(target.n, 384), scale=())
        if key == "S25":
            fields["y"] = (target.n,)
    else:
        fields["t"] = (target.n,)
    _check(isinstance(aux, dict) and set(aux) == set(fields), "invalid auxiliary fields")
    out = {}
    for k, shape in fields.items():
        x = torch.as_tensor(aux[k], device=target.device).detach()
        _check(x.shape == shape and torch.isfinite(x).all(), "invalid auxiliary tensor")
        if k == "w":
            _check(((x >= 0) & (x <= 1)).all(), "invalid weights")
        if k == "scale":
            _check(x > 0, "invalid feature scale")
        if k == "y":
            _check(((x >= -1e-12) & (x <= 1 + 1e-12)).all(), "invalid soft label")
        # Keep the computed supervision at its supplied precision, including
        # very small positive weights. The GIN itself stays in float32.
        out[k] = x
    return out


def _student_loss(model, batch, j, aux):
    model.eval()
    z, h = model(batch, fixed=True, features=True)
    w = aux["w"][j]
    if "t" in aux:
        return {"step_loss": (w * (z - aux["t"][j]).square()).mean() / 2}
    dist = (h - aux["h"][j]).square().sum(1) / (2 * aux["scale"])
    parts = {"feature_loss": (w * dist).mean()}
    if "y" in aux:
        parts["label_loss"] = (w * (F.softplus(z) - aux["y"][j] * z)).mean()
    return parts


def _order(n, seed, epoch):
    return np.array_split(np.random.default_rng([seed, epoch, 175]).permutation(n),
                          math.ceil(n / 96))


def _stream(n, seed):
    rng = np.random.default_rng([seed, 371])
    while True:
        yield from rng.permutation(n)


def _batches(source, seed, start, end, pool=None, proxy=False):
    it = _stream(pool.n, seed) if pool is not None else None
    for epoch in range(start, end):
        batches = []
        for ix in _order(source.n, seed, epoch):
            i = torch.as_tensor(ix, device=source.device)
            batch = (ix, i, source.pack(ix))
            if pool is not None:
                u = np.array_split(ix, 3)[2]
                if not proxy:
                    u = np.array(list(itertools.islice(it, len(u))))
                batch += (torch.as_tensor(u, device=pool.device), pool.pack(u))
            batches.append(batch)
        yield epoch, batches


def _lr(epoch, total):
    return .0005 * min(1., (epoch + 1) / 3.) * (
        .55 + .45 * math.cos(math.pi * epoch / max(1, total - 1)))


def _cpu(x):
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_cpu(v) for v in x]
    return x.detach().to("cpu", copy=True) if torch.is_tensor(x) else x


def _state(stat, device, seed, warm=None):
    torch.manual_seed(seed)
    model = Model(len(stat[0])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001,
                                  foreach=False)
    ema = copy.deepcopy(model).requires_grad_(False)
    if warm is not None:
        model.load_state_dict(warm["model"])
        # CPU optimizer steps can alias load_state_dict inputs without the copy.
        optimizer.load_state_dict(copy.deepcopy(warm["optimizer"]))
        ema.load_state_dict(warm["ema"])
        torch.manual_seed(seed + 73001)
    return model, optimizer, ema


def _train(state, source, batches, total, save_epochs, key="S00", lam=0.,
           aux=None, ref=None):
    model, optimizer, ema = state
    snapshots = {}
    steps = aux_graphs = aux_nodes = 0
    for epoch, blocks in batches:
        for group in optimizer.param_groups:
            group["lr"] = _lr(epoch, total)
        for ix, i, batch, *other in blocks:
            steps += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = _ce(model(batch), source.y[i], source.w[i])
            if key != "S00":
                j, pool_batch = other
                aux_graphs += len(j)
                aux_nodes += len(pool_batch[0])
                if key in V23:
                    parts = _v23_loss(model, source, ix, pool_batch, ref[j], key == "S03")
                else:
                    parts = _student_loss(model, pool_batch, j, aux)
                loss = loss + lam * sum(parts.values())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for avg, x in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(x, .04)
        if epoch + 1 in save_epochs:
            snapshots[epoch + 1] = _cpu(model.state_dict())
    return snapshots, dict(steps=steps, aux_graphs=aux_graphs, aux_nodes=aux_nodes,
                           train_forwards=steps * (9 if key in V23 else 1 + (key != "S00")))


def _model_info(model):
    params = sum(p.numel() for p in model.parameters())
    return dict(vocab=model.token.num_embeddings - 1, params=params,
                active_params=params - model.token.embedding_dim, views=1,
                depth=3, width=128, node_columns=2, edge_features=0)


def _geometry(features):
    x = features.detach().cpu().double().numpy()
    sv = np.linalg.svd(x - x.mean(0), compute_uv=False)
    p = sv[sv > 0]
    rank = 0.
    if p.size:
        p = p / p.sum()
        rank = float(np.exp(-(p * np.log(p)).sum()))
    lens = np.linalg.norm(x, axis=1)
    u = x[lens > 0] / lens[lens > 0, None]
    n = len(u)
    # Sum over distinct ordered pairs without forming n^2 dot products.
    cosine = (float((np.square(u.sum(0)).sum() - np.square(u).sum()) / (n * (n - 1)))
              if n > 1 else None)
    return dict(eff_rank=rank, avg_cos=cosine)


def _auc(z, y):
    pos, neg = z[y == 1], np.sort(z[y == 0])
    lo = np.searchsorted(neg, pos, "left")
    hi = np.searchsorted(neg, pos, "right")
    return float((lo + hi).mean() * 50 / len(neg))


def _source_curve(model, source, epoch, role, fold, validation=None):
    f, _ = _predict(model, source)
    row = dict(epoch=epoch, role=role, fold=fold, n_total=source.n,
               pos_rate=float(source.y.double().mean()), min_val_cls=None,
               train_loss=float(_ce(f, source.y, source.w)),
               train_acc=float(((f >= 0) == source.y).double().mean() * 100),
               train_abs_logit=float(f.abs().mean()), val_loss=None, val_nll=None,
               val_acc=None, val_auroc=None, val_bal_acc=None, val_abs_logit=None,
               val_logit_std=None, eff_rank=None, avg_cos=None, temperature=1.,
               **_model_info(model))
    if validation is not None:
        graphs, y = validation
        f, h = _predict(model, graphs)
        t = torch.as_tensor(y, device=f.device, dtype=f.dtype)
        z = f.double().cpu().numpy()
        ok = (z >= 0) == y
        row.update(min_val_cls=int(np.bincount(y).min()),
                   val_loss=float(_ce(f, t, source.class_w[t.long()])),
                   val_nll=float(F.binary_cross_entropy_with_logits(f, t)),
                   val_acc=float(100 * ok.mean()), val_auroc=_auc(z, y),
                   val_bal_acc=float(50 * (ok[y == 0].mean() + ok[y == 1].mean())),
                   val_abs_logit=float(np.abs(z).mean()), val_logit_std=float(z.std()),
                   **_geometry(h))
    return row


def _target_curve(model, target):
    f, h = _predict(model, target)
    z = f.double().cpu().numpy()
    x = np.log(target.sizes)
    corr = float(np.corrcoef(z, x)[0, 1]) if np.ptp(z) and np.ptp(x) else None
    p10, p50, p90 = np.quantile(z, [.1, .5, .9]).tolist()
    return dict(p10=p10, p50=p50, p90=p90, std=float(z.std()),
                pred_pos_rate=float((z >= 0).mean()), corr_log_n=corr, **_geometry(h))


def _body_vector(model):
    return torch.cat([p.detach().flatten() for p in model.body()])


def _diagnostic_blocks(source, pool, seed, key):
    if key in V23:
        it = _stream(pool.n, seed)
        for ix in np.array_split(np.arange(source.n), math.ceil(source.n / 96)):
            u = np.array_split(ix, 3)[2]
            if key != "S28":
                u = np.array(list(itertools.islice(it, len(u))))
            yield ix, u, pool.pack(u)
    else:
        for i, batch in enumerate(pool.blocks):
            yield None, np.arange(i * 96, i * 96 + len(batch[4])), batch


def _adapt_diagnostics(model, source, src_loss, warm_body, key, lam, seed,
                       pool=None, aux=None, ref=None):
    # One fixed-state replay. Never writes .grad, optimizer buffers or the EMA.
    movement = (_body_vector(model) - warm_body).norm() / warm_body.norm()
    row = dict(src_loss=src_loss, rel_body_movement=float(movement), lam=float(lam),
               aux_loss=None, total_loss=src_loss, step_loss=None, feature_loss=None,
               label_loss=None, risk=None, guard=None, target_body_grad_norm=None,
               proxy_body_grad_norm=None, replay_coverage=None)
    if key == "S00":
        return row
    grad = torch.zeros_like(warm_body, dtype=torch.float64)
    totals, seen, count = {}, set(), 0
    for ix, u, batch in _diagnostic_blocks(source, pool, seed, key):
        j = torch.as_tensor(u, device=pool.device)
        if key in V23:
            parts = _v23_loss(model, source, ix, batch, ref[j], key == "S03")
        else:
            parts = _student_loss(model, batch, j, aux)
        grads = torch.autograd.grad(lam * sum(parts.values()), model.body())
        grad.add_(torch.cat([g.flatten() for g in grads]), alpha=len(j))
        for name, value in parts.items():
            totals[name] = totals.get(name, 0.) + float(value.detach()) * len(j)
        seen.update(u.tolist())
        count += len(j)
    means = {name: v / count for name, v in totals.items()}
    norm = float(grad.norm() / count)
    _check(all(map(math.isfinite, [norm, *means.values()])), "non-finite diagnostic")
    row.update(aux_loss=sum(means.values()), total_loss=src_loss + lam * sum(means.values()),
               replay_coverage=len(seen) / pool.n, **means)
    row["proxy_body_grad_norm" if key == "S28" else "target_body_grad_norm"] = norm
    return row


def _temperature(f, y):
    margins = np.asarray(f, np.float64) * (1 - 2 * y)
    return min((float(np.logaddexp(0., margins / (2. ** (k / 8))).mean()),
                abs(k), k, 2. ** (k / 8)) for k in range(-32, 33))[-1]


def _charge(cost, role, source, model, epochs, start, trained, counts, eval_forwards):
    record = dict(**counts, **_model_info(model), fit_epochs=epochs,
                  src_graphs=source.n * epochs, src_nodes=int(source.sizes.sum()) * epochs,
                  started=start, ended=time.time(), fit_seconds=trained - start,
                  diagnostic_seconds=time.time() - trained, eval_forwards=eval_forwards,
                  training_copies=2, exit_code=0)
    cost.update({role + "_" + k: v for k, v in record.items()})


def _probe(fit, yfit, seed, schedule, device):
    # Only the fitting subset and its own labels enter this function.
    total, warm = schedule
    stat = _encoder(fit)
    source = _Source(fit, yfit, stat, device)
    state = _state(stat, device, seed)
    snaps, counts = _train(state, source, _batches(source, seed, 0, warm),
                           total, range(1, warm + 1))
    torch.manual_seed(seed + 73001)
    post, count_post = _train(state, source, _batches(source, seed, warm, total),
                              total, range(warm + 1, total + 1))
    counts = {k: v + count_post[k] for k, v in counts.items()}
    return stat, source, state[0], state[2], {**snaps, **post}, counts


def _checkpoints(schedule):
    total, warm = schedule
    return (warm, (warm + total) // 2, total)


def fit_source(graphs, y, seed, device="cpu", schedule=SCHEDULE):
    """Produce a private CPU checkpoint for one source and seed.

    The production caller enforces SCHEDULE. Short schedules exercise the same
    code in synthetic tests. No raw y or per-graph class weights are retained.
    """
    total, warm = schedule
    _check(0 < warm < total - 1, "invalid schedule")
    ids = _ids(graphs)
    y = _labels(y, len(ids))
    rows = _raw(graphs)
    splits, attempts = _split(ids, y, seed)
    curves, probes, cost = [], [], {}
    ck = dict(seed=int(seed), schedule=list(schedule), ids=ids, attempts=attempts,
              probes=probes, curves=curves, cost=cost)
    oof = np.empty(len(y), np.float64)
    for m, held in enumerate(splits, 1):
        start = time.time()
        train = splits[2 - m]
        stat, source, model, ema, snaps, counts = _probe(
            [rows[i] for i in train], y[train], seed + 10000 * m, schedule, device)
        trained = time.time()
        # Frozen outputs precede any use of the held-out outcomes.
        val = _Graphs([rows[i] for i in held], stat, device)
        fs, hs = _actions(ema, val)
        oof[held] = fs[.25][:, 0].numpy()
        probes.append(dict(held_ids=[ids[i] for i in held], stat=stat,
                           ema=_cpu(ema.state_dict()), fs=fs, hs=hs))
        for epoch, params in snaps.items():
            model.load_state_dict(params)
            curves.append(_source_curve(model, source, epoch, "probe", m, (val, y[held])))
        _charge(cost, f"probe{m}", source, model, total, start, trained, counts,
                total * (len(source.blocks) + len(val.blocks)) + 19 * len(val.blocks))
        del snaps
    ck["temperature"] = _temperature(oof, y)
    cost["temperature_candidates"] = 65
    cost["probe_views"] = 19
    start = time.time()
    stat = ck["stat"] = _encoder(rows)
    source = _Source(rows, y, stat, device)
    state = _state(stat, device, seed)
    snaps, counts = _train(state, source, _batches(source, seed, 0, warm),
                           total, range(1, warm + 1))
    model, opt, ema = state
    ck["warm"] = _cpu(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                           ema=ema.state_dict()))
    trained = time.time()
    warm_body = _body_vector(model)
    warm_ref = _predict(model, source)[0]
    for epoch, params in snaps.items():
        model.load_state_dict(params)
        curves.append(_source_curve(model, source, epoch, "warm", 0))
    warm_loss = curves[-1]["train_loss"]
    _charge(cost, "warm", source, model, warm, start, trained, counts,
            (warm + 1) * len(source.blocks))
    marks = _checkpoints(schedule)
    for key in SOURCE_ARMS:
        start = time.time()
        proxy = key == "S28"
        lam = .15 if proxy else 0.
        pool = source if proxy else None
        state = _state(stat, device, seed, ck["warm"])
        model, _, ema = state
        batches = _batches(source, seed, warm, total, pool, proxy)
        snapshots, counts = _train(state, source, batches, total, range(warm + 1, total + 1),
                                   key, lam, ref=warm_ref)
        trained = time.time()
        branch = ck[key] = dict(snapshots={}, records={}, ema=_cpu(ema.state_dict()))
        for epoch in range(warm, total + 1):
            params = ck["warm"]["model"] if epoch == warm else snapshots[epoch]
            model.load_state_dict(params)
            loss = warm_loss
            if epoch > warm:
                curves.append(_source_curve(model, source, epoch, key, 0))
                loss = curves[-1]["train_loss"]
            if epoch in marks:
                branch["snapshots"][epoch] = params
                branch["records"][epoch] = _adapt_diagnostics(
                    model, source, loss, warm_body, key, lam, seed, pool, ref=warm_ref)
        _charge(cost, key, source, model, total - warm, start, trained, counts,
                (total - warm + 8 * len(marks) * proxy) * len(source.blocks))
        del snapshots
    return ck


class _Direction:
    def __init__(self, ck, graphs, y, target, device):
        start = time.time()
        ids, tids = _ids(graphs), _ids(target)
        _check(ids == ck["ids"], "source identity/order mismatch")
        if "gid" in graphs[0] or "gid" in target[0]:
            _check("gid" in graphs[0] and "gid" in target[0] and set(ids).isdisjoint(tids),
                   "missing or overlapping domain IDs")
        y = _labels(y, len(ids))
        self.ck, self.device, self.seed = ck, device, ck["seed"]
        self.total, self.warm = ck["schedule"]
        self.temperature = ck["temperature"]
        rows, unlabeled = _raw(graphs), _raw(target)
        self.source = _Source(rows, y, ck["stat"], device)
        self.target = _Graphs(unlabeled, ck["stat"], device)
        splits, attempts = _split(ids, y, self.seed)
        _check(attempts == ck["attempts"], "fold attempts changed")
        self.folds = []
        for probe, held in zip(ck["probes"], splits, strict=True):
            _check(probe["held_ids"] == [ids[i] for i in held], "held-out order mismatch")
            model = Model(len(probe["stat"][0])).to(device)
            model.load_state_dict(probe["ema"])
            ft, ht = _actions(model, _Graphs(unlabeled, probe["stat"], device))
            self.folds.append(dict(ys=y[held], hs=probe["hs"].numpy(), ht=ht.numpy(),
                                   fs={r: a.numpy() for r, a in probe["fs"].items()},
                                   ft={r: a.numpy() for r, a in ft.items()}))
        model = Model(len(ck["stat"][0])).to(device)
        model.load_state_dict(ck["warm"]["model"])
        self.warm_body = _body_vector(model)
        self.hs = _predict(model, self.source)[1].cpu().numpy()
        self.ref, ht = _predict(model, self.target)
        self.ft, self.ht = self.ref.cpu().numpy(), ht.cpu().numpy()
        self.cost = dict(**_model_info(model), seconds=time.time() - start,
                         eval_forwards=39 * len(self.target.blocks) + len(self.source.blocks),
                         target_probe_views=2 * 19, source_probe_views_reused=2 * 19)
        self.batches = None
        self.controls = {}

    def _source_arm(self, key):
        if key not in self.controls:
            branch = self.ck[key]
            model = Model(len(self.ck["stat"][0])).to(self.device)
            curves = []
            for epoch in _checkpoints(self.ck["schedule"]):
                model.load_state_dict(branch["snapshots"][epoch])
                curves.append(dict(role=key, epoch=epoch, fold=0, **branch["records"][epoch],
                                   **_target_curve(model, self.target)))
            model.load_state_dict(branch["ema"])
            self.controls[key] = _predict(model, self.target)[0].cpu().numpy(), curves
        return self.controls[key]

    def _continue(self, key, aux, lam):
        start = time.time()
        # All online arms use exactly the same two streams. Retain the packed
        # immutable tensors in this direction only, without caching any gradients.
        if self.batches is None:
            self.batches = list(_batches(self.source, self.seed, self.warm, self.total,
                                         self.target))
            self.observed = sum(len(j) for _, bs in self.batches for _, _, _, j, _ in bs)
            _check(tuple(self.ck["schedule"]) != SCHEDULE or self.observed >= self.target.n,
                   "incomplete target stream")
        state = _state(self.ck["stat"], self.device, self.seed, self.ck["warm"])
        model, _, ema = state
        marks = _checkpoints(self.ck["schedule"])
        snaps, counts = _train(state, self.source, self.batches, self.total, marks, key,
                               lam, aux, self.ref)
        trained = time.time()
        snaps[self.warm] = self.ck["warm"]["model"]
        curves = []
        for epoch in marks:
            model.load_state_dict(snaps[epoch])
            f = _predict(model, self.source)[0]
            src_loss = float(_ce(f, self.source.y, self.source.w))
            row = _adapt_diagnostics(model, self.source, src_loss, self.warm_body,
                                     key, lam, self.seed, self.target, aux, self.ref)
            curves.append(dict(role=key, epoch=epoch, fold=0, **row,
                               **_target_curve(model, self.target)))
        pred = _predict(ema, self.target)[0].cpu().numpy()
        ns, nt = len(self.source.blocks), len(self.target.blocks)
        diag_aux = ns * 8 if key in V23 else nt
        epochs = self.total - self.warm
        cost = dict(**counts, **_model_info(model), alias="", fit_epochs=epochs,
                    src_graphs=self.source.n * epochs, src_nodes=int(self.source.sizes.sum()) * epochs,
                    eval_forwards=len(marks) * (ns + nt + diag_aux) + nt,
                    target_observed=min(self.observed, self.target.n),
                    fit_seconds=trained - start, diagnostic_seconds=time.time() - trained,
                    started=start, ended=time.time(), training_copies=2, exit_code=0)
        return pred, curves, cost

    def student(self, key, aux=None, lam=.15):
        valid = (len(key) == 3 and key[0] == "S" and key[1:].isdigit() and int(key[1:]) <= 28
                 or len(key) == 4 and key[0] == "G" and key[1:].isdigit() and int(key[1:]) <= 323)
        _check(valid and math.isfinite(lam) and lam >= 0, "invalid student")
        lam = float(lam)
        if key in V23 or key == "S00":
            _check(aux is None and (key == "S00" or lam == .15), "invalid V23 options")
        else:
            aux = _targets(key, aux, self.target)
        alias = aux is not None and "t" in aux and not torch.any(aux["w"] != 0)
        if key in SOURCE_ARMS or alias:
            start = time.time()
            role = "S00" if alias else key
            cached = role in self.controls
            z, curves = self._source_arm(role)
            records = [row.copy() for row in curves]
            if alias:
                for row in records:
                    row.update(role=key, lam=lam, aux_loss=0., step_loss=0.,
                               target_body_grad_norm=0., replay_coverage=1.)
            cost = dict(alias="S00" if alias else "", fit_epochs=0, steps=0, train_forwards=0,
                        src_graphs=0, src_nodes=0, aux_graphs=0, aux_nodes=0,
                        eval_forwards=0 if cached else (len(records) + 1) * len(self.target.blocks),
                        diagnostic_seconds=time.time() - start, fit_seconds=0.,
                        started=start, ended=time.time(), views=1, exit_code=0)
            return z.copy(), records, cost
        return self._continue(key, aux, lam)


def prepare(checkpoint, graphs, y, target, device="cpu"):
    """One current unlabeled target. Source models are evaluated without refitting."""
    return _Direction(checkpoint, graphs, y, target, device)
