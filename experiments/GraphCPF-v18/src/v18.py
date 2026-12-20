"""V18. An opposite-half map is re-solved at every update and once after training."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from config import (CLIP, DEPTH, DIM, FROZEN, Method, REG, STEPS, STUDENT_OPT,
                    STUDENT_WIDTH, require, students)
from diagnostics import Usage, inputs
from features import SourceEncoder
from kernel import Basis, Kernel, view_stats
from models import Batch, GINE, capacity, deterministic, logistic, weights


def prior(bs, bt, y):
    pi = y.mean()
    p = expit(bs)
    m0, m1 = (p[y == i].mean() for i in (0, 1))
    g = max(m1 - m0, 0.)
    return float(np.clip(pi + g * (expit(bt).mean() - m0 - g * pi) / (g * g + .0025), .04, .96))


def partial(x, b, remove=True):
    centered = x - x.mean(0)
    if remove:
        u = b - b.mean()
        centered = centered - u[:, None] * ((u @ centered) / (u @ u + 1e-4 * len(u)))
    return centered / (centered.square().mean(0) + .04).sqrt()


def solve(u, a, alpha):
    x, target = u.double(), a.double()
    lhs = x.T @ x / len(x) + alpha * torch.eye(DIM, device=x.device, dtype=x.dtype)
    return torch.linalg.solve(lhs, x.T @ target / len(x)).float()


def correction(view, w, method):
    raw = view @ w
    return raw if method.key == 'free_update' else method.cap * torch.tanh(raw / method.cap)


def halves(n, rng, device):
    return tuple(torch.as_tensor(x, device=device) for x in np.array_split(rng.permutation(n), 2))


def shuffle_rows(a, seed):
    rng = np.random.default_rng(seed)
    return tuple(x[rng.permutation(len(x))] for x in a)


def restore(chunks, index):
    return torch.cat(chunks)[torch.argsort(torch.cat(index))]


def project(x, b, index, method):
    return tuple(partial(x[ix], b[ix], method.key != 'no_partial') for ix in index)


def objective(method, us, ut, a_s, a_t, w, bs, y, weight, ix_s, trace=None):
    """No target label. The auxiliary control transfers a source-fitted map to targets."""
    terms, maps, delta = [], [], []
    for k in range(2):
        j = 1 - k
        if method.key == 'direct_view':
            view = a_s[k]
            if trace is not None:
                trace.add(('none', ('kernel',)))
        else:
            use_source = method.key in ('source_map', 'ordinary_aux')
            u, a = (us, a_s) if use_source else (ut, a_t)
            W = solve(u[j], a[j], method.alpha)
            if trace is not None:
                trace.add(('source' if u is us else 'target', ('gine', 'kernel')))
            maps.append(W)
            view = us[k] @ (W.detach() if method.key == 'stop_task' else W)
            error = ut[k] @ W - a_t[k] if method.key == 'ordinary_aux' else us[k] @ W - a_s[k]
            terms.append(error.square().mean())
        delta.append(correction(view, w, method))
    logits = bs + restore(delta, ix_s)
    cls = F.binary_cross_entropy_with_logits(logits, y, weight)
    cross = torch.stack(terms).mean() if terms else w.new_zeros(())
    loss = cls + method.lam * cross + REG * w.square().sum()
    return loss, cls, cross, maps


class Student(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.net = GINE(sizes, STUDENT_WIDTH)
        self.out = nn.Linear(DEPTH * STUDENT_WIDTH, DIM)

    def forward(self, batch):
        return self.out(self.net(batch))


@dataclass
class Problem:
    sizes: tuple
    source: Batch
    target: Batch
    B_s: torch.Tensor
    B_t: torch.Tensor
    bs: torch.Tensor
    bt: torch.Tensor
    y: torch.Tensor
    weight: torch.Tensor
    ix_s: tuple
    ix_t: tuple
    observations: dict

    @classmethod
    def make(cls, source, target, y, bs, bt, seed, device):
        enc = SourceEncoder.fit(source)
        s, t = [list(map(enc.transform, domain)) for domain in (source, target)]
        kernel = Kernel.fit(s)
        basis = Basis(kernel.K)
        rows, stats = kernel.transform(t)
        rng = np.random.default_rng(seed)

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        return cls(enc.sizes, Batch.pack(s, device), Batch.pack(t, device),
                   tensor(basis.transform(kernel.K)), tensor(basis.transform(rows)),
                   tensor(bs), tensor(bt), tensor(y), tensor(weights(y)),
                   halves(len(s), rng, device), halves(len(t), rng, device),
                   dict(**inputs(s, enc.sizes, view_stats(kernel.source)), target=inputs(t, enc.sizes, stats)))


def fit_student(p, method, seed):
    deterministic(seed)
    device = p.bs.device
    direct = method.key == 'direct_view'
    net = None if direct else Student(p.sizes).to(device)
    w = nn.Parameter(torch.zeros(DIM, device=device))
    params = [w] if direct else [*net.parameters(), w]
    optimizer = torch.optim.AdamW(params, **STUDENT_OPT)
    usage = Usage(params)
    path_samples, trace = [], set()
    a_s = project(p.B_s, p.bs, p.ix_s, method)
    target_free = method.key in ('direct_view', 'source_map')

    def target_view():
        a = project(p.B_t, p.bt, p.ix_t, method)
        return shuffle_rows(a, seed) if method.key == 'shuffle_T' else a

    a_t = None if target_free else target_view()

    def forward(predict):
        fs = ft = us = ut = None
        if net is not None:
            fs = net(p.source)
            us = project(fs, p.bs, p.ix_s, method)
            if predict or not target_free:
                ft = net(p.target)
                ut = project(ft, p.bt, p.ix_t, method)
        terms = objective(method, us, ut, a_s, a_t, w, p.bs, p.y, p.weight, p.ix_s, trace)
        return terms, fs, ft, ut

    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        (loss, cls, _, _), _, _, target_u = forward(False)
        if step < 2:
            grads = () if target_u is None else torch.autograd.grad(
                cls, target_u, allow_unused=True, retain_graph=True)
            path_samples.append(dict(connected=any(g is not None for g in grads),
                                     norm=sum(g.detach().square().sum().item()
                                              for g in grads if g is not None) ** .5))
        loss.backward()
        usage.observe()
        nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
        optimizer.step()

    with torch.no_grad():
        (loss, cls, cross, maps), fs, ft, ut = forward(True)
        views = target_view() if direct else [ut[k] @ maps[k] for k in range(2)]
        delta = restore([correction(v, w, method) for v in views], p.ix_t)
        (mapping, consumed), = trace
        stats = dict(map_rank=[int(torch.linalg.matrix_rank(m).item()) for m in maps],
                     cls=cls.item(), cross=cross.item(), loss=loss.item(), steps=STEPS,
                     views=len(consumed), consumed_views=list(consumed),
                     **p.observations, **usage.stats(None if direct else net.net),
                     task_gradient_enabled=path_samples[0]['connected'], task_gradient_samples=path_samples,
                     map_source=mapping,
                     bound_hit_rate=None if method.key == 'free_update' else
                     float((delta.abs() >= method.cap).float().mean().item()),
                     bounded=method.key != 'free_update', cap=method.cap)
        require(stats['task_gradient_enabled'] == (method.key not in
                ('direct_view', 'source_map', 'ordinary_aux', 'stop_task')), 'unexpected task path')
        probe = None
        if net is not None:
            stats['backbone'] = capacity(net.net)
            scaler = StandardScaler()
            x = scaler.fit_transform(fs.cpu().numpy().astype(np.float64))
            model = logistic(x, p.y.cpu().numpy(), .1)
            stats['probe_iterations'] = int(model.n_iter_.max())
            probe = model.decision_function(scaler.transform(ft.cpu().numpy().astype(np.float64)))
    return delta.cpu().numpy().astype(np.float64), probe, stats


def output(evidence, bias, anchor, probe=None, stats=None):
    z = evidence + bias
    r = evidence - anchor
    z0 = anchor + bias
    info = dict(stats or {})
    cap = info.get('cap', 0.)
    protected = np.abs(z0) > cap
    flips = (z >= 0) != (z0 >= 0)
    if info.get('bounded'):
        require(np.max(np.abs(r)) <= cap + 1.e-7 and not (protected & flips).any(), 'cap violation')
    info.update(mean_abs_r=float(np.abs(r).mean()), max_abs_r=float(np.abs(r).max()),
                protected=int(protected.sum()), flips=int(flips.sum()),
                protected_flips=int((protected & flips).sum()))
    info.setdefault('map_rank', [])
    return dict(z=z.tolist(), evidence=evidence.tolist(),
                probe=(evidence if probe is None else probe).tolist(), diagnostics=info)


def adapt(frozen, source, target, y, seed, profile, device):
    deterministic(seed)
    fold_inputs = []
    scores_s, scores_t = frozen.predict(source, target, device, fold_inputs)
    bs, bt = scores_s[:, 2], scores_t[:, 2]
    pi = prior(bs, bt, y)
    bias = float(logit(pi))
    replay = dict(folds=fold_inputs, map_source='none', task_gradient_enabled=False, gating='none',
                  bound_hit_rate=None, parameters=0, effective_parameters=0, non_padding_parameters=0)
    for key in ('backbone_shape', 'input_table_rows', 'missing_rate', 'oov_rate', 'kernel_views'):
        replay[key] = [row[key] for row in fold_inputs]
    predictions = {}
    # All three share the same two scores and prior. Evidence uses one or both.
    for i, name in enumerate(FROZEN):
        consumed = [['gine'], ['kernel'], ['gine', 'kernel']][i]
        stats = dict(replay, shared_replay=['gine', 'kernel'], consumed_views=consumed, views=len(consumed))
        predictions[name] = output(scores_t[:, i], bias, bt, stats=stats)
    p = Problem.make(source, target, y, bs, bt, seed, device)
    for method in (Method('direct_view', lam=0.), *students(profile)):
        r, probe, stats = fit_student(p, method, seed)
        predictions[method.key] = output(bt + r, bias, bt, probe, stats)
    return dict(seed=seed, ids=[t.graph.gid for t in target], prior=pi, methods=predictions)
