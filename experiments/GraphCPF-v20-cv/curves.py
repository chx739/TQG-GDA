"""One source, one outer split. Only inner LR metrics enter epoch selection."""
import math

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

EPOCHS = (10, 20, 30, 45, 60, 75, 90)


def choose(inner):
    """AUC is in percentage points. For D and E compare unrounded mean AUC."""
    grid = {(r['fold'], r['epoch']): r for r in inner}
    expected = {(j, e) for j in range(3) for e in EPOCHS}
    if set(grid) != expected or len(inner) != len(expected):
        raise ValueError('expected three complete inner curves')
    for r in inner:
        if not (0 <= r['auroc'] <= 100 and 0 <= r['nll'] < math.inf):
            raise ValueError('invalid inner metric')
    auc = {e: float(np.mean([grid[j, e]['auroc'] for j in range(3)])) for e in EPOCHS}
    nll = {e: float(np.mean([grid[j, e]['nll'] for j in range(3)])) for e in EPOCHS}

    def by_nll(epochs):
        return min(epochs, key=lambda e: (round(nll[e], 9), e))

    def within(delta):
        return by_nll(e for e in EPOCHS if auc[e] >= max(auc.values()) - delta)

    # Ordered epochs give the earliest maximum, including per-fold ties.
    winners = [max(EPOCHS, key=lambda e: grid[j, e]['auroc']) for j in range(3)]
    return dict(A=90, B=max(EPOCHS, key=auc.get), C=by_nll(EPOCHS),
                D=within(1.), E=within(.5), F=sorted(winners)[1])


def health(h):
    """Entropy rank of centered singular values and off-diagonal mean cosine."""
    sv = np.linalg.svd(h - h.mean(axis=0), compute_uv=False)
    sv = sv[sv > 1e-12]
    p = sv / sv.sum() if len(sv) else sv
    rank = float(np.exp(-p @ np.log(p))) if len(p) else 0.
    v = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    total = v.sum(axis=0)
    cosine = (total @ total - np.sum(v * v)) / (len(v) * (len(v) - 1))
    return dict(eff_rank=rank, avg_cos=float(cosine))


def checkpoint(net, head, tr, va, y, v, device):
    import models as vm

    h = vm.embedding(net, tr, device)
    hv = vm.embedding(net, va, device)
    mu = h.mean(0)
    scale = vm.row_scale(h, mu)
    probe = vm.logistic((h - mu) / scale, y, 8.0)
    lr = ((hv - mu) / scale) @ probe.coef_[0] + probe.intercept_[0]
    row = dict(auroc=float(roc_auc_score(v, lr) * 100.),
               nll=float((np.logaddexp(0., lr) - v * lr).mean()),
               lr_acc=float(100. * np.mean((lr >= 0) == v)),
               lr_bal_acc=float(100. * balanced_accuracy_score(v, lr >= 0)),
               **health(hv))
    # Training-head diagnostics use each measured partition's balanced BCE.
    w = head.weight.detach().cpu().numpy()[0].astype(np.float64)
    b = float(head.bias.detach().item())
    for side, matrix, labels in [('train', h, y), ('val', hv, v)]:
        z = matrix @ w + b
        loss = np.logaddexp(0., z) - labels * z
        row[side + '_loss'] = float(np.mean(vm.weights(labels) * loss))
        row[side + '_nll'] = float(loss.mean())
        row[side + '_acc'] = float(100. * np.mean((z >= 0) == labels))
        row[side + '_auroc'] = float(100. * roc_auc_score(labels, z))
        row[side + '_bal_acc'] = float(100. * balanced_accuracy_score(labels, z >= 0))
        row[side + '_abs_logit'] = float(np.abs(z).mean())
        row[side + '_logit_std'] = float(z.std())
    if not all(map(math.isfinite, row.values())):
        raise ValueError('nonfinite checkpoint')
    return row


def trajectory(train, valid, y, v, seed, fold, device):
    """One 90-epoch fit. All checkpoints share the same optimizer and RNG stream."""
    import torch
    from torch import nn
    import models as vm
    from features import SourceEncoder

    enc = SourceEncoder.fit(train)
    tr = list(map(enc.transform, train))
    va = list(map(enc.transform, valid))
    vm.deterministic(seed)
    net = vm.GINE(enc.sizes, vm.WIDTH).to(device)
    head = nn.Linear(vm.WIDTH * vm.DEPTH, 1).to(device)
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, **vm.BASE_OPT)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    wt = torch.as_tensor(vm.weights(y), dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    cap = vm.capacity(net)
    meta = dict(fold=fold, fit_seed=seed, n_train=len(y), n_val=len(v),
                min_val_cls=int(np.bincount(v, minlength=2).min()), pos_rate=float(100. * y.mean()),
                params=sum(p.numel() for p in params), input_embeddings=cap['input_embeddings'],
                width=cap['width'], depth=cap['layers'], pool='sum_sqrt', gates=0)
    rows = []
    for epoch in range(1, EPOCHS[-1] + 1):
        net.train()
        head.train()
        order = rng.permutation(len(y))
        for start in range(0, len(y), vm.BATCH):
            ix = order[start:start + vm.BATCH]
            batch = vm.Batch.pack([tr[i] for i in ix], device)
            logits = head(net(batch)).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target[ix], wt[ix])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite GINE loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in EPOCHS:
            net.eval()
            head.eval()
            with torch.random.fork_rng(devices=[device] if str(device).startswith('cuda') else []):
                metrics = checkpoint(net, head, tr, va, y, v, device)
            rows.append(dict(**meta, epoch=epoch, updates=epoch * math.ceil(len(y) / vm.BATCH),
                             **metrics))
    return rows


def evaluate(source, y, seed, k, device):
    """Use the original S_k inner splits, then independently measure H_k once."""
    y = np.asarray(y, dtype=np.int64)
    if (k not in range(4) or y.shape != (len(source),) or set(y) != {0, 1}
            or np.bincount(y).min() < 4 or len({g.graph.gid for g in source}) != len(y)):
        raise ValueError('invalid source or insufficient class counts')
    outer_cv = StratifiedKFold(4, shuffle=True, random_state=seed)
    train, hold = list(outer_cv.split(np.zeros(len(y)), y))[k]
    base = seed + 100 * k
    inner_cv = StratifiedKFold(3, shuffle=True, random_state=base + 777)

    def fit(a, b, fit_seed, fold):
        return trajectory([source[i] for i in a], [source[i] for i in b],
                          y[a], y[b], fit_seed, fold, device)

    inner = []
    for j, (a, b) in enumerate(inner_cv.split(np.zeros(len(train)), y[train])):
        inner.extend(fit(train[a], train[b], base + 17 * j, j))
    choices = choose(inner)
    outer = fit(train, hold, base, -1)
    return dict(inner=inner, outer=outer, choices=choices)
