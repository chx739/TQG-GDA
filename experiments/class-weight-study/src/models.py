"""Shared GINE and a frozen four-fold source model, serialized as numeric arrays only."""
from dataclasses import dataclass
import io
import random
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
import torch
from torch import nn
from torch.nn import functional as F

from config import BASE_OPT, BATCH, DEPTH, EPOCHS, FOLDS, REG, WIDTH, require
from diagnostics import Usage, architecture, inputs
from features import SourceEncoder
from kernel import Kernel, view_stats
from storage import save, sha
from v20_config import BAL_NEURAL, BAL_HEAD, BAL_CAL


def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def balanced_weights(y):
    counts = np.bincount(y, minlength=2)
    require(len(counts) == 2 and counts.min() > 0, 'both classes required')
    return len(y) / (2. * counts[y])


def weights(y):
    """Neural BCE weights shared by source training and V19 episodes."""
    balanced = balanced_weights(y)
    return balanced if BAL_NEURAL else np.ones_like(balanced)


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


def capacity(net):
    total = sum(p.numel() for p in net.parameters())
    return dict(total=total, non_padding=total - 2 * net.node.embedding_dim,
                input_embeddings=net.node.weight.numel() + net.edge.weight.numel(),
                width=net.node.embedding_dim, layers=len(net.layers))


def train_base(graphs, sizes, y, seed, device):
    deterministic(seed)
    net = GINE(sizes, WIDTH).to(device)
    head = nn.Linear(WIDTH * DEPTH, 1).to(device)
    usage = Usage([*net.parameters(), *head.parameters()])
    optim = torch.optim.AdamW(usage.params, **BASE_OPT)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    weight = torch.as_tensor(weights(y), dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        order = rng.permutation(len(graphs))
        for start in range(0, len(graphs), BATCH):
            ix = order[start:start + BATCH]
            batch = Batch.pack([graphs[i] for i in ix], device)
            logits = head(net(batch)).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, target[ix], weight[ix])
            require(bool(torch.isfinite(loss)), 'nonfinite base loss')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            usage.observe()
            optim.step()
            usage.check()
    return net.eval().requires_grad_(False), usage.stats(net)


@torch.no_grad()
def embedding(net, graphs, device):
    return np.vstack([net(Batch.pack(graphs[i:i + BATCH], device)).cpu().numpy()
                      for i in range(0, len(graphs), BATCH)]).astype(np.float64)


def logistic(x, y, C):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=C, class_weight='balanced' if BAL_HEAD else None, max_iter=2000,
                                   tol=1e-9, random_state=0).fit(x, y)
    require(np.all(model.n_iter_ < model.max_iter) and np.isfinite(model.coef_).all()
            and np.isfinite(model.intercept_).all(), 'LR did not converge')
    return model


def row_scale(h, mu):
    return np.linalg.norm(h - mu, axis=1).mean() or 1.


def calibrate(a, y):
    x = np.column_stack((a, np.ones(len(y))))
    balanced = balanced_weights(y)
    omega = (balanced if BAL_CAL else np.ones_like(balanced)) / len(y)

    def objective(beta):
        z = x @ beta
        loss = omega @ (np.logaddexp(0., z) - y * z) + REG * (beta @ beta)
        grad = x.T @ (omega * (expit(z) - y)) + 2 * REG * beta
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      bounds=[(0, 8)] * (x.shape[1] - 1) + [(-4, 4)],
                      options={'ftol': 1e-13, 'gtol': 1e-9})
    require(result.success, result.message)
    return result.x


def fit_fold(source, y, seed, device):
    enc = SourceEncoder.fit(source)
    graphs = list(map(enc.transform, source))
    net, usage = train_base(graphs, enc.sizes, y, seed, device)
    h = embedding(net, graphs, device)
    mu = h.mean(0)
    scale = row_scale(h, mu)
    lr = logistic((h - mu) / scale, y, 8.)
    kernel = Kernel.fit(graphs)
    svm = SVC(kernel='precomputed', C=4., class_weight='balanced' if BAL_HEAD else None,
              random_state=seed).fit(kernel.K, y)
    dual = np.zeros(len(y))
    dual[svm.support_] = svm.dual_coef_[0]
    params = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    params.update(mu=mu, scale=scale, coef=lr.coef_[0], bias=lr.intercept_[0],
                  dual=dual, intercept=svm.intercept_[0])
    info = dict(capacity=capacity(net), tokens=len(kernel.dictionary), sizes=enc.sizes,
                head=DEPTH * WIDTH + 1, svm_support=len(svm.support_), train_graphs=len(y))
    info.update(**usage, **inputs(graphs, enc.sizes, view_stats(kernel.source)), map_source='none',
                task_gradient_enabled=False, bound_hit_rate=None, lr_iterations=int(lr.n_iter_.max()))
    return params, info


def score_fold(params, source, query, device, diagnostic=None):
    enc = SourceEncoder.fit(source)
    net = GINE(enc.sizes, WIDTH)
    net.load_state_dict({k: torch.from_numpy(params[k]) for k in net.state_dict()})
    net.to(device).eval().requires_grad_(False)
    query = list(map(enc.transform, query))
    h = embedding(net, query, device)
    neural = ((h - params['mu']) / params['scale']) @ params['coef'] + params['bias']
    kernel = Kernel.fit(list(map(enc.transform, source)))
    rows, stats = kernel.transform(query)
    if diagnostic is not None:
        diagnostic.append(dict(**inputs(query, enc.sizes, stats), backbone_shape=architecture(net)))
    svm = rows @ params['dual'] + params['intercept']
    return np.column_stack((neural, svm))


@dataclass
class Frozen:
    folds: list
    oof: np.ndarray
    beta: np.ndarray

    @classmethod
    def fit(cls, source, y, seed, device):
        require(np.bincount(y, minlength=2).min() >= FOLDS, 'insufficient source classes')
        cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        oof = np.empty((len(source), 2))
        folds, stats = [], []
        for k, (train, val) in enumerate(cv.split(oof, y)):
            learn = [source[i] for i in train]
            params, info = fit_fold(learn, y[train], seed + 100 * k, device)
            held = []
            oof[val] = score_fold(params, learn, [source[i] for i in val], device, held)
            info['held_out'] = held[0]
            folds.append(dict(train=train, **params))
            stats.append(info)
        b1, b2 = (calibrate(oof[:, i], y) for i in range(2))
        beta = np.array([[b1[0], 0., b1[1]], [0., b2[0], b2[1]], calibrate(oof, y)])
        return cls(folds, oof, beta), stats

    def predict(self, source, target, device, diagnostic=None):
        a = np.mean([score_fold(f, [source[i] for i in f['train']], target, device, diagnostic)
                     for f in self.folds], axis=0)
        return tuple(x @ self.beta[:, :2].T + self.beta[:, 2] for x in (self.oof, a))

    def save(self, path):
        buf = io.BytesIO()
        np.savez(buf, oof=self.oof, beta=self.beta,
                 **{f'{k}/{name}': a for k, f in enumerate(self.folds) for name, a in f.items()})
        return save(path, buf.getvalue())

    @classmethod
    def load(cls, path, expected):
        raw = path.read_bytes()
        require(sha(raw) == expected, 'damaged frozen model')
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            folds = [{name.split('/', 1)[1]: arrays[name] for name in arrays if name.startswith(f'{k}/')}
                     for k in range(FOLDS)]
            return cls(folds, arrays['oof'], arrays['beta'])
