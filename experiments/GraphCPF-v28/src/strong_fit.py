"""V19 source_ce for V28. All fitting and continuation happen inside the source role.

No held-out rows, labels, OOF scores, row indices, or per-source-graph caches
are carried by the exported model. The only query operation is infer().
"""
from dataclasses import dataclass
import math
import time
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F

from strong_features import Raw, SourceEncoder, fit_svc, structure
from v28_strong import require

# Frozen GraphCPF-v19/configs/plan.json and Method('source_ce') defaults.
WIDTH, DEPTH, FOLDS, EPOCHS, BATCH = 128, 3, 4, 90, 96
BASE_OPT = dict(lr=.001, weight_decay=.0001)
REG, CLIP, STEPS, CHUNK = .005, 2., 16, 128
BODY_LR, HEAD_LR, KEEP = .0001, .003, .5


def deterministic(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def architecture(net):
    return [[m.in_features, m.out_features] for layer in net.layers
            for m in layer if isinstance(m, torch.nn.Linear)]


class Usage:
    """Count scalar parameters with a nonzero pre-clip data/objective gradient on any step."""
    def __init__(self, parameters):
        self.params = list(parameters)
        self.used = [torch.zeros_like(p, dtype=torch.bool) for p in self.params]

    def observe(self):
        for p, mask in zip(self.params, self.used):
            if p.grad is not None:
                mask.logical_or_(p.grad != 0.)

    def check(self):
        require(bool(torch.stack([p.detach().isfinite().all() for p in self.params]).all()), 'nonfinite parameters')

    def stats(self, net):
        self.check()
        total = sum(p.numel() for p in self.params)
        padding = net.node.embedding_dim + net.edge.embedding_dim
        active = int(torch.stack([x.sum() for x in self.used]).sum().item())
        require(active <= total - padding, 'padding gradient')
        return dict(backbone_shape=architecture(net), gating='none', parameters=total,
                    non_padding_parameters=total - padding, effective_parameters=active)


def weights(y):
    counts = np.bincount(y, minlength=2)
    require(len(counts) == 2 and counts.min() > 0, 'both classes required')
    return len(y) / (2. * counts[y])


@dataclass
class Batch:
    nodes: torch.Tensor
    attrs: torch.Tensor
    edge_index: torch.Tensor
    types: torch.Tensor
    owner: torch.Tensor
    root_size: torch.Tensor

    @classmethod
    def pack(cls, graphs, device):
        sizes = np.array([len(g.nodes) for g in graphs], dtype=np.int64)
        starts = sizes.cumsum() - sizes

        def tensor(values, dtype=torch.long):
            return torch.as_tensor(values, dtype=dtype, device=device)

        return cls(tensor(np.concatenate([g.nodes for g in graphs])),
                   tensor(np.vstack([g.attrs for g in graphs]), torch.float32),
                   tensor(np.vstack([g.edges + offset for g, offset in zip(graphs, starts)]).T.copy()),
                   tensor(np.concatenate([g.types for g in graphs])),
                   tensor(np.repeat(np.arange(len(graphs)), sizes)),
                   tensor(np.sqrt(sizes[:, None]), torch.float32))


class GINE(nn.Module):
    def __init__(self, sizes, width):
        super().__init__()
        self.node = nn.Embedding(sizes[0], width, padding_idx=0)
        self.edge = nn.Embedding(sizes[1], width, padding_idx=0)
        self.attr = nn.Linear(9, width, bias=False)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width),
                          nn.LayerNorm(width), nn.ReLU()) for _ in range(DEPTH))

    def forward(self, batch):
        h = self.node(batch.nodes) + self.attr(batch.attrs)
        src, dst = batch.edge_index
        bond = self.edge(batch.types)
        pooled = []
        for layer in self.layers:
            message = F.relu(h.index_select(0, src) + bond)
            h = layer(h.index_add(0, dst, message))
            graph = h.new_zeros((len(batch.root_size), h.shape[1]))
            pooled.append(graph.index_add(0, batch.owner, h) / batch.root_size)
        return torch.cat(pooled, 1)


def train_base(graphs, sizes, y, seed, device):
    deterministic(seed)
    net = GINE(sizes, WIDTH).to(device)
    head = nn.Linear(WIDTH * DEPTH, 1).to(device)
    usage = Usage([*net.parameters(), *head.parameters()])
    optim = torch.optim.AdamW(usage.params, **BASE_OPT)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    weight = torch.as_tensor(weights(y), dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    curve = []
    for _ in range(EPOCHS):
        total = 0.
        order = rng.permutation(len(graphs))
        for start in range(0, len(graphs), BATCH):
            ix = order[start:start + BATCH]
            batch = Batch.pack([graphs[i] for i in ix], device)
            logits = head(net(batch)).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, target[ix], weight[ix])
            require(bool(torch.isfinite(loss)), 'nonfinite base loss')
            total += float(loss.detach()) * len(ix)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            usage.observe()
            optim.step()
        curve.append(total / len(graphs))
    return net.eval().requires_grad_(False), usage.stats(net), curve


@torch.no_grad()
def embedding(net, graphs, device):
    return np.vstack([net(Batch.pack(graphs[i:i + BATCH], device)).cpu().numpy()
                      for i in range(0, len(graphs), BATCH)]).astype(np.float64)


def logistic(x, y, C):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=C, class_weight='balanced', max_iter=2000,
                                   tol=1e-9, random_state=0).fit(x, y)
    require(np.all(model.n_iter_ < model.max_iter) and np.isfinite(model.coef_).all()
            and np.isfinite(model.intercept_).all(), 'LR did not converge')
    return model


def row_scale(h, mu):
    return np.linalg.norm(h - mu, axis=1).mean() or 1.


def calibrate(a, y, *, audit=None):
    require(np.isfinite(a).all(), 'nonfinite calibration inputs')
    x = np.column_stack((a, np.ones(len(y))))
    omega = weights(y) / len(y)

    def objective(beta):
        z = x @ beta
        loss = omega @ (np.logaddexp(0., z) - y * z) + REG * (beta @ beta)
        grad = x.T @ (omega * (expit(z) - y)) + 2 * REG * beta
        return loss, grad

    def solve(**extra):
        return minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                        bounds=[(0, 8)] * (x.shape[1] - 1) + [(-4, 4)],
                        options={'ftol': 1e-13, 'gtol': 1e-9, **extra})

    # Preserve V19's first solve exactly. Only an abnormal line-search stop
    # permits one restart from zero with more trials per iteration.
    first = result = solve()
    attempts = [first]
    if not first.success and first.status == 2 and str(first.message).startswith('ABNORMAL'):
        result = solve(maxls=100)
        attempts.append(result)
    require(result.success, result.message)
    require(np.isfinite(result.x).all() and np.isfinite(result.fun)
            and np.isfinite(result.jac).all(), 'nonfinite calibration result')
    if audit is not None:
        audit.update(calibration_retries=len(attempts) - 1,
                     calibration_evaluations=sum(int(r.nfev) for r in attempts))
    return result.x, sum(int(r.nit) for r in attempts)


def _load_net(state, device):
    net = GINE(state['encoder'].sizes, WIDTH)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state['network'].items()})
    return net.to(device)


def _snapshot(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def _base_fold(learn, held, y, seed, device):
    encoder = SourceEncoder.fit(learn)
    train_inputs = list(map(encoder.transform, learn))
    held_inputs = list(map(encoder.transform, held))
    net, usage, curve = train_base(train_inputs, encoder.sizes, y, seed, device)
    h = embedding(net, train_inputs, device)
    mu = h.mean(0)
    scale = row_scale(h, mu)
    lr = logistic((h - mu) / scale, y, 8.)
    svc, kernel_scores, info = fit_svc(train_inputs, held_inputs, y, seed, encoder.sizes)
    teacher_h = embedding(net, held_inputs, device)
    neural = ((teacher_h - mu) / scale) @ lr.coef_[0] + lr.intercept_[0]
    held_scores = np.column_stack((neural, kernel_scores))
    info.update(seed=seed, base=usage, lr_parameters=DEPTH * WIDTH + 1,
                lr_iterations=int(lr.n_iter_.max()), base_epochs=EPOCHS,
                base_steps=EPOCHS * math.ceil(len(y) / BATCH))
    state = dict(encoder=encoder, svc=svc, network=_snapshot(net),
                 mu=mu, scale=scale, bias=lr.intercept_[0])
    return state, info, curve, held_scores, teacher_h, lr.coef_[0]


def _chunks(graphs, device):
    return [Batch.pack(graphs[i:i + CHUNK], device) for i in range(0, len(graphs), CHUNK)]


def _tensor(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _floor(state, beta, kernel, device):
    a, b, c = beta
    return _tensor(b * kernel + c + a * state['bias'], device)


def _layers(coords, coef):
    return (coords * coef).view(len(coords), DEPTH, WIDTH).sum(-1)


def _continue(state, held, y, teacher_h, coef, raw, beta, device):
    """V19 update with align=0. Only the held source fold is accessible here."""
    def tensor(x):
        return _tensor(x, device)

    net = _load_net(state, device).train()
    batches = _chunks(list(map(state['encoder'].transform, held)), device)
    mu, scale = tensor(state['mu']), tensor(state['scale'])
    target, weight = tensor(y), tensor(weights(y))
    w = nn.Parameter(tensor(beta[0] * coef))
    floor = _floor(state, beta, raw[:, 1], device)
    frozen_coef = tensor(coef)
    initial_h = (tensor(teacher_h) - mu) / scale
    initial_z = tensor(raw @ beta[:2] + beta[2])
    initial = torch.cat((initial_z[:, None], _layers(initial_h, frozen_coef)), 1)
    spread = initial.std(0, unbiased=False).clamp_min(.25)

    group = list(net.parameters())
    usage = Usage([*group, w])
    opt = torch.optim.AdamW([dict(params=group, lr=BODY_LR), dict(params=[w], lr=HEAD_LR)],
                            weight_decay=0.)
    curve = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        h = (torch.cat([net(batch) for batch in batches]) - mu) / scale
        z = h @ w + floor
        evidence = torch.cat((z[:, None], _layers(h, frozen_coef)), 1)
        ce = F.binary_cross_entropy_with_logits(evidence[:, 0], target, weight=weight)
        keep = ((evidence - initial) / spread).square().mean()
        loss = ce + KEEP * keep
        loss.backward()
        usage.observe()
        nn.utils.clip_grad_norm_(usage.params, CLIP, error_if_nonfinite=True)
        opt.step()
        curve.append([float(v.detach()) for v in (ce, keep, loss)])
    state.update(network=_snapshot(net), w=w.detach().cpu().numpy())
    return usage.stats(net), curve


def train(graphs, y, seed, device):
    """One independent four-fold source fit and one joint OOF calibration."""
    y = np.asarray(y)
    require(y.shape == (len(graphs),) and np.isin(y, [0, 1]).all(), 'binary source labels')
    y = y.astype(np.int64)
    require(np.bincount(y, minlength=2).min() >= FOLDS, 'insufficient source classes')
    source = [structure(Raw(**row)) for row in graphs]
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=int(seed))
    oof = np.full((len(source), 2), np.nan)
    folds, private, stats, curves = [], [], [], []
    for k, (train_ids, val_ids) in enumerate(cv.split(oof, y)):
        start = time.monotonic()
        learn = [source[i] for i in train_ids]
        held = [source[i] for i in val_ids]
        state, info, curve, scores, teacher_h, coef = _base_fold(
            learn, held, y[train_ids], int(seed) + 100 * k, device)
        oof[val_ids] = scores
        folds.append(state)
        private.append((val_ids, held, teacher_h, coef))
        stats.append(dict(fold=k, base_seconds=time.monotonic() - start, **info))
        curves.append(dict(base_epoch_weighted_bce=curve))

    require(np.isfinite(oof).all(), 'incomplete OOF scores')
    calibration_cost = {}
    beta, iterations = calibrate(oof, y, audit=calibration_cost)
    require(beta.shape == (3,) and np.isfinite(beta).all(), 'joint calibration')
    for k, (ids, held, teacher_h, coef) in enumerate(private):
        start = time.monotonic()
        usage, curve = _continue(folds[k], held, y[ids], teacher_h, coef, oof[ids], beta, device)
        stats[k].update(continuation=usage, ce_steps=STEPS, ce_seconds=time.monotonic() - start)
        curves[k]['ce_keep_total'] = curve

    cost = dict(gine_fits=FOLDS, lr_fits=FOLDS, svc_fits=FOLDS,
                base_steps=sum(r['base_steps'] for r in stats),
                calibrations=1, calibration_parameters=3, calibration_iterations=iterations,
                **calibration_cost,
                continuations=FOLDS, ce_steps=FOLDS * STEPS, target_steps=0,
                views_per_fold=['gine', 'kernel'], folds=FOLDS, gating='none')
    ledger = dict(seed=int(seed), cost=cost, curves=curves, folds=stats)
    return dict(folds=folds, beta=beta), ledger


@torch.no_grad()
def infer(model, graphs, device):
    """Four individually fused FP32 logits averaged in FP64, as in V19."""
    require(len(model['folds']) == FOLDS and len(graphs) > 0, 'V19 prediction inputs')
    target = [structure(Raw(**row)) for row in graphs]
    outputs = []
    for state in model['folds']:
        encoded = list(map(state['encoder'].transform, target))
        net = _load_net(state, device).eval()
        h = torch.cat([net(batch) for batch in _chunks(encoded, device)])
        x = (h - _tensor(state['mu'], device)) / _tensor(state['scale'], device)
        floor = _floor(state, model['beta'], state['svc'].predict(encoded), device)
        z = x @ _tensor(state['w'], device) + floor
        outputs.append(z.cpu().numpy().astype(np.float64))
    scores = np.mean(outputs, axis=0)
    require(scores.shape == (len(graphs),) and np.isfinite(scores).all(), 'V19 output')
    return scores
