"""Paired adapter fitting and graph-level predictions over frozen graph caches."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, cos, pi

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from graphcpf_context import chunks
from graphcpf_data import EdgeAttributes
from graphcpf_model import AttributeEncoder


def configure_torch(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable")


def fit_mean_head(means, labels, settings):
    """Use D3c's raw-feature L-BFGS objective and stopping criterion."""
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("the source Mean head requires both source classes")
    x = np.asarray(means, dtype=np.float64)
    c = settings["a_mu_C"]

    def objective(weights):
        margin = x @ weights[:-1] + weights[-1]
        error = expit(margin) - labels
        penalty = (weights[:-1] @ weights[:-1]) / (2 * c)
        loss = np.logaddexp(0, np.where(labels == 1, -margin, margin)).sum() + penalty
        return loss, np.r_[x.T @ error + weights[:-1] / c, error.sum()]

    max_iter = settings["a_mu_max_iter"]
    result = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": max_iter, "ftol": 1e-12})
    if not np.isfinite(result.x).all() or (not result.success and result.nit < max_iter):
        raise ArithmeticError(f"source logistic probe failed: {result.message}")
    return result.x


def mean_margins(graphs, head):
    return np.stack([g.mean.numpy() for g in graphs]) @ head[:-1] + head[-1]


@dataclass(frozen=True)
class ConditionalBatch:
    x: torch.Tensor
    x_minus: torch.Tensor
    sizes: torch.Tensor
    groups: torch.Tensor
    first: torch.Tensor
    receiver: torch.Tensor
    degree: torch.Tensor
    xi_neighbor: torch.Tensor
    center_code: tuple
    neighbor_code: tuple
    attrs: EdgeAttributes


def conditional_batch(graphs, device):
    def join(values):
        return torch.cat(list(values)).to(device)

    sizes = torch.tensor([len(g.centers) for g in graphs], dtype=torch.long)
    offsets = sizes.cumsum(0) - sizes
    receiver = torch.cat([g.receiver + int(o) for g, o in zip(graphs, offsets)])
    degree = torch.bincount(receiver, minlength=int(sizes.sum()))
    groups = torch.repeat_interleave(torch.arange(len(graphs)), sizes)
    return ConditionalBatch(
        join(g.x[g.centers] for g in graphs), join(g.x_minus for g in graphs),
        sizes.to(device), groups.to(device), offsets[groups].to(device), receiver.to(device), degree.to(device),
        join(g.xi_neighbor for g in graphs),
        tuple(join(g.center_code[i] for g in graphs) for i in range(2)),
        tuple(join(g.neighbor_code[i] for g in graphs) for i in range(2)),
        EdgeAttributes(*(None if getattr(graphs[0].attrs, field) is None else
                         join(getattr(g.attrs, field) for g in graphs) for field in ("discrete", "continuous"))),
    )


def graph_average(values, batch):
    result = values.new_zeros((len(batch.sizes), *values.shape[1:])).index_add(0, batch.groups, values)
    shape = (-1, *([1] * (values.ndim - 1)))
    return result / batch.sizes.clamp_min(1).reshape(shape)


def centered(values, batch):
    # Translation before the mean makes the constant-prediction identity exact.
    translated = values - values[batch.first]
    return translated - graph_average(translated, batch)[batch.groups]


def relationship(batch, predicted):
    return graph_average(centered(batch.x, batch) * centered(predicted, batch), batch)


def mse_per_graph(batch, predicted):
    return graph_average((predicted - batch.x.detach()).square().mean(dim=1), batch)


class Adapter(nn.Module):
    def __init__(self, kind, settings, edge_cardinalities, continuous_scale=()):
        super().__init__()
        self.kind = kind
        d, k, r = (settings[key] for key in ("d", "K", "R"))
        self.w_R = nn.Parameter(torch.zeros(d))
        if kind == "B_var":
            return
        if kind == "B_no_edge":
            hidden = settings["no_edge_hidden_dim"]
            self.w1, self.w2 = nn.Linear(d, hidden, bias=False), nn.Linear(hidden, d, bias=False)
        else:
            self.U = nn.Parameter(torch.empty(k, r))
            self.V_p = nn.Parameter(torch.empty(k, r))
            nn.init.normal_(self.U, std=0.1)
            nn.init.normal_(self.V_p, std=0.1)
            self.chi = AttributeEncoder(edge_cardinalities, r, continuous_scale)
            self.value = nn.Linear(d, r, bias=False)
            self.w1 = nn.Linear(d + r, d, bias=False)
            self.w2 = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def edge_field(self, batch):
        def route(code, parameters):
            indices, weights = code
            return (parameters.sigmoid()[indices] * weights.unsqueeze(-1)).sum(dim=1)

        gate = self.chi(batch.attrs.discrete, batch.attrs.continuous)
        values = route(batch.neighbor_code, self.U) * self.value(batch.xi_neighbor)
        if gate is not None:
            values = values * gate.sigmoid()
        total = values.new_zeros((len(batch.x_minus), values.shape[1])).index_add(0, batch.receiver, values)
        return route(batch.center_code, self.V_p) * (total / batch.degree.unsqueeze(-1))

    def predict(self, batch):
        if self.kind == "B_var":
            return batch.x
        values = batch.x_minus
        if self.kind != "B_no_edge":
            values = torch.cat((values, self.edge_field(batch)), dim=1)
        return batch.x_minus + self.w2(F.gelu(self.w1(values)))

    def margin(self, mean, relation):
        return mean + (relation @ self.w_R).to(mean.dtype)


def initial_adapters(settings, edge_cardinalities, seed, pilot, device):
    torch.manual_seed(seed)
    pair = Adapter("B_2", settings, edge_cardinalities)
    models = {"B_var": Adapter("B_var", settings, edge_cardinalities), "B_2": pair, "C_2": deepcopy(pair)}
    if pilot:
        models["B_no_edge"] = Adapter("B_no_edge", settings, edge_cardinalities)
    return {name: model.to(device) for name, model in models.items()}


@dataclass(frozen=True)
class PairedStep:
    source: np.ndarray
    target: np.ndarray
    second_source: np.ndarray
    lr: float


def paired_steps(n_source, n_target, settings, rng_seed):
    source, target, replacement = (np.random.default_rng(seed) for seed in np.random.SeedSequence(rng_seed).spawn(3))
    size = settings["batch_size"]
    per_epoch = max(ceil(n_source / size), ceil(n_target / size))
    total = per_epoch * settings["epochs"]

    def shuffled_batches(rng, count):
        while True:
            yield from chunks(rng.permutation(count), size)

    def replacement_graphs():
        while True:
            yield from replacement.permutation(n_source)

    stream = replacement_graphs()
    for epoch in range(settings["epochs"]):
        s_batches, t_batches = shuffled_batches(source, n_source), shuffled_batches(target, n_target)
        for i in range(per_epoch):
            s, t = next(s_batches), next(t_batches)
            other = np.fromiter(stream, dtype=np.int64, count=len(t))
            step = epoch * per_epoch + i
            fraction = step / (total - 1) if total > 1 else 0
            lr = settings["lr_min"] + (settings["lr"] - settings["lr_min"]) * (1 + cos(pi * fraction)) / 2
            yield PairedStep(s, t, other, lr)


def training_batches(name, schedule, applicable):
    for step in schedule:
        use_target = name == "C_2" and applicable
        yield step.source, step.target if use_target else step.second_source, use_target, step.lr


def fit_adapter(name, model, source, target, source_mean, labels, schedule, settings, device, applicable):
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    for ids, second, use_target, lr in training_batches(name, schedule, applicable):
        for group in optimizer.param_groups:
            group["lr"] = lr
        source_batch = conditional_batch([source[i] for i in ids], device)
        predicted = model.predict(source_batch)
        margin = model.margin(torch.as_tensor(source_mean[ids], device=device), relationship(source_batch, predicted))
        loss = F.binary_cross_entropy_with_logits(margin, torch.as_tensor(labels[ids], device=device, dtype=margin.dtype))
        if name != "B_var":
            second_batch = conditional_batch([(target if use_target else source)[i] for i in second], device)
            losses = []
            for batch, prediction in ((source_batch, predicted), (second_batch, model.predict(second_batch))):
                valid = batch.sizes > 0
                if valid.any():
                    losses.append(mse_per_graph(batch, prediction)[valid].mean())
            if losses:
                loss = loss + settings["lambda_cond"] * torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def inference(models, graphs, means, size, device):
    records = {key: {"relations": [], "mse": [], "margins": []} for key in ("A_mu", *models)}
    for ids in chunks(np.arange(len(graphs)), size):
        batch = conditional_batch([graphs[i] for i in ids], device)
        base = torch.as_tensor(means[ids], device=device)
        for name, row in records.items():
            model = models.get(name)
            predicted = batch.x_minus if model is None else model.predict(batch)
            relation = relationship(batch, predicted)
            margin = base if model is None else model.margin(base, relation)
            for field, value in (("relations", relation), ("mse", mse_per_graph(batch, predicted)), ("margins", margin)):
                row[field].append(value.cpu().numpy())
    return {name: {field: np.concatenate(values) for field, values in row.items()}
            for name, row in records.items()}
