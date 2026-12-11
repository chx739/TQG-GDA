"""Source references and matched adaptation in frozen GINE coordinates."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, cos, pi

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graphcpf_context import cache_no_edge, chunks, contexts, freeze_graphs
from graphcpf_model import AttributeEncoder


def configure_torch(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("workers require exactly one visible GPU")


def mean_margins(frozen, head):
    return np.stack([g.mean.numpy() for g in frozen]) @ head[:-1] + head[-1]


def logits(margins):
    margins = np.asarray(margins)
    return np.column_stack((np.zeros(len(margins)), margins))


@dataclass(frozen=True)
class Coordinates:
    replacement: torch.Tensor
    mu2: np.ndarray
    sigma2: float

    @classmethod
    def restore(cls, row):
        return cls(row["replacement"], row["mu2"].numpy(), row["sigma2"])


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    z: torch.Tensor
    sizes: torch.Tensor
    groups: torch.Tensor
    first: torch.Tensor
    mean: torch.Tensor
    frozen: torch.Tensor | None
    frozen_margin: torch.Tensor | None


def graph_average(values, batch):
    sums = values.new_zeros((len(batch.sizes), *values.shape[1:])).index_add(0, batch.groups, values)
    return sums / batch.sizes.clamp_min(1).reshape(-1, *([1] * (values.ndim - 1)))


def centered(values, batch):
    translated = values - values[batch.first]
    return translated - graph_average(translated, batch)[batch.groups]


def covariance(batch, predicted):
    return graph_average(centered(batch.x, batch) * centered(predicted, batch), batch)


def mse_per_graph(batch, predicted):
    return graph_average((predicted - batch.x).square().mean(dim=1), batch)


def condition_loss(batch, predicted):
    return mse_per_graph(batch, predicted).sum() / (batch.sizes > 0).sum().clamp_min(1)


class Pool:
    """Pack eligible node rows once and gather graph batches in registered order."""

    def __init__(self, graphs, means, device):
        self.counts = np.array([len(g.centers) for g in graphs])
        self.offsets = np.r_[0, self.counts.cumsum()]
        self.x = torch.cat([g.x[g.centers] for g in graphs]).to(device)
        self.z = torch.cat([g.x_minus for g in graphs]).to(device)
        self.mean = torch.as_tensor(means, device=device)
        self.frozen = None
        self.frozen_margin = None

    def __len__(self):
        return len(self.counts)

    def batch(self, ids):
        sizes = self.counts[ids]
        offsets = np.cumsum(sizes) - sizes
        groups = np.repeat(np.arange(len(ids)), sizes)
        first = offsets[groups]
        nodes = np.repeat(self.offsets[ids] - offsets, sizes) + np.arange(len(groups))
        size_t, group_t, first_t, index, node_t = (
            torch.as_tensor(a, device=self.z.device) for a in (sizes, groups, first, ids, nodes))
        return Batch(self.x[node_t], self.z[node_t], size_t, group_t, first_t, self.mean[index],
                     None if self.frozen is None else self.frozen[node_t],
                     None if self.frozen_margin is None else self.frozen_margin[index])

    @torch.no_grad()
    def cache_reference(self, model, size, weight):
        self.frozen_margin = None
        ranges = tuple(chunks(np.arange(len(self)), size))
        self.frozen = torch.cat([model(self.batch(ids).z) for ids in ranges])
        self.frozen_margin = torch.cat([source_margin(self.batch(ids), weight) for ids in ranges])


def freeze_pool(backbone, graphs, saved, device):
    frozen = freeze_graphs(backbone, graphs, 64, device)
    coords = Coordinates.restore(saved["coordinates"])
    cached = cache_no_edge(frozen, contexts(backbone, frozen, coords.replacement, device, 64), coords)
    return Pool(cached, mean_margins(frozen, saved["mean_head"].numpy()), device)


class Conditioner(nn.Module):
    def __init__(self, settings):
        super().__init__()
        d, hidden = settings["d"], settings["hidden"]
        self.w1, self.w2 = nn.Linear(d, hidden, bias=False), nn.Linear(hidden, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, z):
        return self.w2(F.gelu(self.w1(z)))


def new_conditioner(plan, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        # Match the historical noedge W1 initialization stream.
        nn.init.normal_(torch.empty(32, 32), std=0.1)
        nn.init.normal_(torch.empty(32, 32), std=0.1)
        AttributeEncoder([len(v) for v in plan["edge_categories"]], 32)
        nn.Linear(64, 32, bias=False)
        nn.Linear(96, 64, bias=False)
        nn.Linear(64, 64, bias=False)
        return Conditioner(plan["settings"]).to(device)


@dataclass(frozen=True)
class Variant:
    target: bool
    train_u: bool
    step: bool
    direct: bool = False


VARIANTS = {
    "B3": Variant(False, True, True),
    "C3": Variant(True, True, True),
    "B3_u0": Variant(False, False, True),
    "C3_u0": Variant(True, False, True),
    "B3_rho0": Variant(False, True, False),
    "C3_rho0": Variant(True, True, False),
    "V2_cont_B": Variant(False, True, False, True),
    "V2_cont_C": Variant(True, True, False, True),
}

PAIRS = (("B3", "C3"), ("B3_u0", "C3_u0"), ("B3_rho0", "C3_rho0"), ("V2_cont_B", "V2_cont_C"))


class Adaptation(nn.Module):
    def __init__(self, reference, w_source, variant):
        super().__init__()
        self.psi = deepcopy(reference).requires_grad_(True).train()
        self.register_buffer("w_source", w_source.detach().clone())
        self.variant = variant
        zero = torch.zeros_like(w_source)
        if variant.train_u:
            self.u = nn.Parameter(zero)
        else:
            self.register_buffer("u", zero)

    @property
    def weight(self):
        return self.w_source + self.u

    def branch(self, batch, *, residual=None):
        if residual is None:
            residual = self.psi(batch.z)
        predicted = batch.z + residual
        delta = covariance(batch, residual - batch.frozen)
        return predicted, delta

    def margin(self, batch, predicted, delta):
        if self.variant.direct:
            return batch.mean + covariance(batch, predicted) @ self.weight
        base = source_margin(batch, self.w_source)
        return base + delta @ self.weight


def source_margin(batch, w_source):
    if batch.frozen_margin is not None:
        return batch.frozen_margin
    return batch.mean + covariance(batch, batch.z + batch.frozen) @ w_source


def step_loss(delta_source, delta_second, weight):
    frozen_weight = weight.detach()
    return ((delta_source @ frozen_weight).square().mean()
            + (delta_second @ frozen_weight).square().mean()) / 4


def adaptation_losses(model, source, second, labels):
    r_s, r_d = model.psi(source.z), model.psi(second.z)
    p_s, p_d = source.z + r_s, second.z + r_d
    d_s = None if model.variant.direct else covariance(source, r_s - source.frozen)
    margin = model.margin(source, p_s, d_s)
    cls = F.binary_cross_entropy_with_logits(margin, labels)
    cond = (condition_loss(source, p_s) + condition_loss(second, p_d)) / 2
    if model.variant.step:
        d_d = covariance(second, r_d - second.frozen)
        step = step_loss(d_s, d_d, model.weight)
    else:
        step = cls.new_zeros(())
    return cls, cond, step


def continuous_indices(generator, count):
    while True:
        yield from generator.permutation(count)


def batches(generator, count, size):
    while True:
        yield from chunks(generator.permutation(count), size)


def schedule(source_count, settings, seed_key, target_count=None):
    """Stage S has two independent source streams and no target-dependent inputs."""
    size = settings["batch_size"]
    source, replacement, target = (np.random.default_rng(item)
                                   for item in np.random.SeedSequence(seed_key).spawn(3))
    per_epoch = max(ceil(source_count / size), ceil((target_count or source_count) / size))
    steps = per_epoch * settings["epochs"]
    other = continuous_indices(replacement, source_count)
    for epoch in range(settings["epochs"]):
        source_batches = batches(source, source_count, size)
        target_batches = batches(target, target_count, size) if target_count is not None else None
        for i in range(per_epoch):
            s = next(source_batches)
            t = next(target_batches) if target_batches is not None else None
            b = np.fromiter(other, dtype=np.int64, count=len(t) if t is not None else len(s))
            fraction = (epoch * per_epoch + i) / max(steps - 1, 1)
            lr = settings["lr_min"] + (settings["lr"] - settings["lr_min"]) * (1 + cos(pi * fraction)) / 2
            yield s, b, t, lr


def optimizer_for(psi, weight, settings):
    groups = [{"params": psi.parameters(), "weight_decay": settings["wd_psi"]}]
    if weight.requires_grad:
        groups.append({"params": [weight], "weight_decay": 0.})
    return torch.optim.AdamW(groups, lr=settings["lr"])


def update(optimizer, loss, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def fit_reference(plan, pool, labels, seed, source, device):
    settings = plan["settings"]
    psi = new_conditioner(plan, seed, device)
    w = nn.Parameter(torch.zeros(settings["d"], device=device))
    opt = optimizer_for(psi, w, settings)
    for ids, other, _, lr in schedule(len(pool), settings, [seed, source]):
        first, second = pool.batch(ids), pool.batch(other)
        pred = first.z + psi(first.z)
        margin = first.mean + covariance(first, pred) @ w
        cls = F.binary_cross_entropy_with_logits(margin, labels[ids])
        cond = (condition_loss(first, pred) + condition_loss(second, second.z + psi(second.z))) / 2
        update(opt, cls + settings["lambda_cond"] * cond, lr)
    return psi.eval().requires_grad_(False), w.detach()


def fit_adaptation(model, source, target, labels, steps, settings):
    opt = optimizer_for(model.psi, model.u, settings)
    for s, b, t, lr in steps:
        second = target.batch(t) if model.variant.target else source.batch(b)
        cls, cond, step = adaptation_losses(model, source.batch(s), second, labels[s])
        update(opt, cls + settings["lambda_cond"] * cond + settings["rho"] * step, lr)
    return model.eval().requires_grad_(False)



def regularized_model(reference, weight, gamma, *, target):
    return Adaptation(reference, weight, Variant(target=target, train_u=gamma != "inf", step=False))


def explicit_penalty(model, gamma):
    return (gamma / 2) * model.u.square().sum()


def fit_regularized(model, source, target, labels, steps, settings, gamma):
    if gamma == 0:
        # Preserve the historical v3 rho=0 update, including its expression order.
        return fit_adaptation(model, source, target, labels, steps, settings)
    opt = optimizer_for(model.psi, model.u, settings)
    for s, b, t, lr in steps:
        second = target.batch(t) if model.variant.target else source.batch(b)
        cls, cond, _ = adaptation_losses(model, source.batch(s), second, labels[s])
        loss = cls + settings["lambda_cond"] * cond
        if gamma != "inf":
            loss = loss + explicit_penalty(model, gamma)
        update(opt, loss, lr)
    return model.eval().requires_grad_(False)
