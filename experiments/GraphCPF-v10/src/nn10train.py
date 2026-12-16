"""Training schedules and diagnostics. Finite checks reduced on device per epoch."""
import copy
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from nn10 import Task, digest, snapshot


def size(module):
    return sum(p.numel() for p in module.parameters())


class Updates:
    def __init__(self, params, lr, device):
        self.params = list(params)
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=.0001,
                                     fused=str(device).startswith("cuda"))
        self.steps = 0
        self.order = hashlib.sha256()
        self.pending = []
        self.last = None

    def update(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        # Infinity norms preserve NaN/Inf without overflowing for finite values.
        grads = [p.grad for p in self.params]
        with torch.no_grad():
            extrema = torch._foreach_norm(grads + self.params, float("inf"))
        self.pending.append(torch.stack([loss.detach(), *extrema]))
        self.steps += 1

    def check(self):
        values = torch.stack(self.pending).cpu().numpy()
        bad = np.argwhere(~np.isfinite(values))
        if len(bad):
            i, j = bad[0]
            kind = "loss" if not j else ("gradient" if j <= len(self.params) else "parameter")
            raise ArithmeticError(f"nonfinite {kind} step {self.steps-len(values)+i+1} field {j}")
        self.last = float(values[-1, 0])
        self.pending.clear()

    def summary(self):
        return dict(steps=self.steps, order=self.order.hexdigest(), loss=self.last,
                    finite=True, parameters=sum(p.numel() for p in self.params))


def schedule(n, rng, epochs, updates):
    for epoch in range(1, epochs+1):
        order = rng.permutation(n)
        updates.order.update(order.tobytes())
        yield epoch, order
        updates.check()


def train_ssl(model, data, streams, checkpoints, fraction=.30, slot=4, continuation=False):
    stream = 3 if continuation else 1
    shuffle, mask = streams.rng(stream, slot), streams.rng(stream+1, slot)
    model.requires_grad_(True)
    updates = Updates(model.parameters(), .001, data.device)
    states, records = {}, {}
    initial = digest(model)
    if 0 in checkpoints:
        states[0] = snapshot(model)
    for epoch, order in schedule(len(data.ids), shuffle, max(checkpoints), updates):
        for b in data.batches(order):
            updates.update(model(b, b.masking(fraction, mask)))
        if epoch in checkpoints:
            states[epoch] = snapshot(model)
            records[str(epoch)] = dict(state=digest(states[epoch]), steps=updates.steps,
                                       order=updates.order.hexdigest())
    return states, dict(**updates.summary(), initial=initial, fraction=fraction,
                        checkpoints=records, graphs=len(data.ids), nodes=int(data.n.sum()))


@torch.no_grad()
def recovery(model, batches, n):
    totals = [model(b, mask, True) * len(b.ids) for b, mask in batches]
    values = (torch.stack(totals).sum(0) / (3*n)).tolist()
    return dict(loss=values[0], accuracy=values[1], mse=values[2] if len(values) == 3 else None)


def margin(scores):
    return scores[:, 1] - scores[:, 0]


def classification(task, b, y, second, q, first, weight):
    right = F.cross_entropy(task(b, second, q), y)
    if first is None:
        return right
    return (1-weight) * F.cross_entropy(task(b, first), y) + weight * right


def gradient(task, b, y, first, second, q, epoch):
    losses, scores, ratios, grads = [], [], [], []
    for encoder, rotation in [(first, None), (second, q)]:
        pairs = []
        logits = task(b, encoder, rotation, pairs)
        ce = F.cross_entropy(logits, y)
        g = torch.autograd.grad(ce, tuple(task.layers.parameters()))
        grads.append(torch.cat([v.flatten() for v in g]).reshape(3, -1).double())
        losses.append(float(ce.detach()))
        scores.append(margin(logits.detach()))
        ratios.append([float(a.detach()/d.detach()) if float(d.detach()) else None for a, d in pairs])
    groups = {}
    for i, name in enumerate(["all", "L1", "L2", "L3"]):
        x, yvec = (g.flatten() if i == 0 else g[i-1] for g in grads)
        norms = [float(x.norm()), float(yvec.norm())]
        den = norms[0] * norms[1]
        groups[name] = dict(norms=norms, cosine=float((x @ yvec) / den) if den else None)
    return dict(epoch=epoch, ce=losses, margin_gap=float((scores[0]-scores[1]).abs().mean()),
                residual_ratio=ratios, groups=groups)


def conflicts(rows):
    result = {}
    for key in rows[0]["groups"]:
        values = [r["groups"][key]["cosine"] for r in rows]
        good = [v for v in values if v is not None]
        neg = sum(v < 0 for v in good)
        result[key] = dict(valid=len(good), negative=neg,
                           negative_fraction=neg/len(good) if good else None)
    return result


def fit(data, y, streams, epochs, second, q=None, first=None, rank=16,
        classifier_lr=.001, target_weight=.5, diagnostics=()):
    # rank zero denotes supervised end-to-end fitting with no Adapter.
    task = Task(streams, rank).to(data.device)
    train = list(task.parameters())
    if not rank:
        second = copy.deepcopy(second).requires_grad_(True)
        train.extend(second.parameters())
    frozen = [m for m in (first, second) if rank and m is not None]
    for m in frozen:
        m.requires_grad_(False)
    before = [digest(m) for m in frozen]
    initial, head, base = digest(task), digest(task.head), digest(second)
    updates = Updates(train, classifier_lr, data.device)
    labels = torch.as_tensor(y, device=data.device)
    rows = []
    for epoch, order in schedule(len(data.ids), streams.rng(6), epochs, updates):
        for b in data.batches(order):
            loss = classification(task, b, labels.index_select(0, b.order),
                                  second, q, first, target_weight)
            updates.update(loss)
        if epoch in diagnostics:
            b = next(data.batches())
            rows.append(gradient(task, b, labels[:len(b.ids)], first, second, q, epoch))
    after = [digest(m) for m in frozen]
    if before != after:
        raise ArithmeticError("frozen encoder changed")
    info = dict(**updates.summary(), deployment_parameters=size(second)+size(task),
                initial=initial, head=head, base=base, final=digest(task),
                final_base=digest(second), frozen_before=before, frozen_after=after,
                rank=rank, classifier_lr=classifier_lr,
                target_weight=target_weight if first is not None else 1.)
    return task, second, info, rows


@torch.no_grad()
def predict(data, task, encoder, q=None):
    return torch.cat([margin(task(b, encoder, q)) for b in data.batches()]).cpu().double().tolist()
