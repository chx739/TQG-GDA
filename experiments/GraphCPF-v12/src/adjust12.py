"""Independent target GINE and full-domain optimization. Linear algebra stays on CPU."""
import numpy as np
import torch
from torch import nn

from ridge12 import Ridge, normalize


def distribution(x):
    x = np.asarray(x, dtype=np.float64)
    a, b, c = np.quantile(x, [.05, .5, .95])
    return dict(mean=float(x.mean()), std=float(x.std()), var=float(x.var()),
                q05=float(a), q50=float(b), q95=float(c))


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.node = nn.Embedding(len(cfg["node_categories"]), 64)
        self.edge = nn.Embedding(3, 64) if cfg["edge_categories"] else None
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64),
                          nn.LayerNorm(64), nn.ReLU()) for _ in range(2))
        self.cont = nn.Linear(1, 64, bias=False) if cfg["continuous"] != "none" else None
        self.head = nn.Linear(64, 7)

    def forward(self, batch):
        x, a, b, edge, cont, owner, counts = batch
        h = self.node(x)
        if self.cont is not None:
            h = h + self.cont(cont)
        e = self.edge(edge) if self.edge is not None else 0.
        for block in self.blocks:
            msg = torch.relu(h.index_select(0, a) + e)
            h = block(h + torch.zeros_like(h).index_add_(0, b, msg))
        pooled = h.new_zeros((len(counts), 64)).index_add_(0, owner, h)
        return self.head(pooled / counts)


def encoder(cfg, s, seed, device):
    init = np.random.SeedSequence([12026, cfg["dataset_code"], s, seed, 51])
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(int(init.generate_state(1)[0]))
        net = Encoder(cfg)
    return net.to(device=device, dtype=torch.float32)


def pack(graphs, cont, device):
    def tensor(x, dtype=torch.long):
        return torch.as_tensor(x, dtype=dtype, device=device)

    def field(name):
        return np.concatenate([g[name] for g in graphs]).reshape(-1)

    counts = np.array([len(g["x"]) for g in graphs])
    offsets = counts.cumsum() - counts
    a, b = np.concatenate([g["edge_index"] + k for g, k in zip(graphs, offsets)], axis=1)
    owner = np.repeat(np.arange(len(graphs)), counts)
    edge = tensor(field("edge_attr")) if graphs[0]["edge_attr"] is not None else None
    values = None
    if graphs[0]["continuous"] is not None:
        mu, sd = cont
        values = tensor((field("continuous")[:, None] - mu) / max(sd, 1e-6), torch.float32)
    return (tensor(field("x")), tensor(a), tensor(b), edge, values, tensor(owner),
            tensor(counts[:, None], torch.float32))


def batches(graphs, cont, device):
    return [pack(graphs[k:k+64], cont, device) for k in range(0, len(graphs), 64)]


@torch.no_grad()
def collect(net, inputs):
    return torch.cat([net(batch) for batch in inputs])


def replay(net, inputs, outputs, grad):
    offset = 0
    for batch in inputs:
        value = net(batch)
        rows = slice(offset, offset + len(value))
        if not torch.equal(value.detach().view(torch.int32), outputs[rows].view(torch.int32)):
            raise ArithmeticError("encoder replay mismatch")
        value.backward(grad[rows])
        offset += len(value)


class Trainer:
    """One optimizer step per target domain. No access to Strong or w_star."""

    def __init__(self, cfg, graphs, s, seed, E, W, scales, cont, device, pca=None):
        self.E = torch.as_tensor(E, dtype=torch.float64)
        self.R = self.E @ torch.as_tensor(W, dtype=torch.float64)
        self.scales = torch.as_tensor(scales, dtype=torch.float64)
        self.ab = nn.Parameter(torch.full((2,), .5, dtype=torch.float64))
        groups = [dict(params=[self.ab], lr=.01, weight_decay=0.)]
        self.net = None
        if pca is None:
            self.net = encoder(cfg, s, seed, device)
            self.inputs = batches(graphs, cont, device)
            groups.append(dict(params=self.net.parameters(), lr=.001, weight_decay=.0001))
        else:
            self.fixed = torch.as_tensor(pca, dtype=torch.float64)
        self.opt = torch.optim.AdamW(groups, foreach=False)
        self.steps = 0
        self.hits = np.zeros(2, dtype=int)
        self.curve = {}
        self.margin = 1.
        self.residual = 0.
        self.condition = 0.

    def evaluate(self, record):
        self.opt.zero_grad(set_to_none=True)
        if self.net is None:
            g = self.fixed
        else:
            out = collect(self.net, self.inputs)
            g = out.to(device="cpu", dtype=torch.float64).requires_grad_()
        h = torch.cat([g, self.scales], dim=1)
        Z = normalize(h)
        ridge = Ridge(Z)
        loss = (ridge.predict(self.R, self.ab) - self.E).square().mean()
        loss.backward()
        gradients = [self.ab.grad]
        if self.net is not None:
            replay(self.net, self.inputs, out, g.grad.to(out))
            gradients.append(torch.cat([p.grad.flatten() for p in self.net.parameters()]))
        grad_norms = [float(torch.linalg.vector_norm(x.double())) for x in gradients]
        cond = float(torch.linalg.cond(ridge.C.detach()))
        if not np.isfinite([float(loss.detach()), cond, *grad_norms]).all():
            raise ArithmeticError("non-finite adjustment")
        self.condition = max(self.condition, cond)
        self.margin = min(self.margin, ridge.margin)
        self.residual = max(self.residual, ridge.residual)
        if record:
            value = float(loss.detach())
            zero = float(self.E.square().mean())
            self.curve[str(self.steps)] = dict(
                loss=value, zero_loss=zero, gain_zero=zero-value,
                alpha=float(self.ab[0].detach()), beta=float(self.ab[1].detach()),
                scalar_gradient=self.ab.grad.tolist(), encoder_grad_norm=grad_norms[1]
                if self.net is not None else None, boundary_hits=self.hits.tolist(),
                h_norm=distribution(torch.linalg.vector_norm(h.detach(), dim=1)),
                z_norm=distribution(torch.linalg.vector_norm(Z.detach(), dim=1)),
                z_mean=Z.detach().mean(0).tolist(), z_std=Z.detach().std(0, correction=0).tolist(),
                condition=cond, min_margin=ridge.margin, residual=ridge.residual)
        return Z.detach()

    def step(self):
        self.evaluate(self.steps in (0, 1, 20, 50, 100))
        self.opt.step()
        with torch.no_grad():
            if not torch.isfinite(self.ab).all():
                raise ArithmeticError("non-finite coefficients")
            self.ab.clamp_(0., 1.)
            self.hits += ((self.ab == 0) | (self.ab == 1)).numpy()
        self.steps += 1

    __call__ = step

    def finish(self):
        Z = self.evaluate(True)
        state = {} if self.net is None else {
            k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        return dict(Z=Z.numpy(), phi=state, ab=self.ab.detach().numpy().copy(),
                    diag=dict(updates=self.steps, checkpoints=dict(self.curve),
                              boundary_hits=self.hits.tolist(), max_condition=self.condition,
                              min_margin=self.margin, max_residual=self.residual))

    def fit(self, steps):
        for _ in range(steps):
            self.step()
        return self.finish()
