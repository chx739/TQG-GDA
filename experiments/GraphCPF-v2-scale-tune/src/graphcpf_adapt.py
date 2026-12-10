"""Paired adapter fitting and graph-level predictions over frozen graph caches."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, cos, pi

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graphcpf_context import chunks
from graphcpf_model import AttributeEncoder


def configure_torch(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable")


def mean_margins(graphs, head):
    return np.stack([g.mean.numpy() for g in graphs]) @ head[:-1] + head[-1]


@dataclass(frozen=True)
class NoEdgeBatch:
    x: torch.Tensor
    x_minus: torch.Tensor
    sizes: torch.Tensor
    groups: torch.Tensor
    first: torch.Tensor


def conditional_batch(graphs, device):
    def join(values):
        return torch.cat(list(values)).to(device)

    sizes = torch.tensor([len(g.centers) for g in graphs], dtype=torch.long)
    offsets = sizes.cumsum(0) - sizes
    groups = torch.repeat_interleave(torch.arange(len(graphs)), sizes)
    return NoEdgeBatch(join(g.x[g.centers] for g in graphs), join(g.x_minus for g in graphs),
                       sizes.to(device), groups.to(device), offsets[groups].to(device))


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
    def __init__(self, kind, settings):
        super().__init__()
        self.kind = kind
        d = settings["d"]
        self.w_R = nn.Parameter(torch.zeros(d))
        if kind == "B_var":
            return
        if kind != "B_no_edge":
            raise ValueError(f"unknown adapter kind {kind}")
        hidden = settings["no_edge_hidden_dim"]
        self.w1, self.w2 = nn.Linear(d, hidden, bias=False), nn.Linear(hidden, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def predict(self, batch):
        if self.kind == "B_var":
            return batch.x
        return batch.x_minus + self.w2(F.gelu(self.w1(batch.x_minus)))

    def margin(self, mean, relation):
        return mean + (relation @ self.w_R).to(mean.dtype)


def initial_pair(settings, edge_cardinalities, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        # Preserve the historical no-edge initialization stream, which first
        # initialized the routed model's two factors, edge encoder and MLPs.
        d, k, r = (settings[key] for key in ("d", "K", "R"))
        nn.init.normal_(torch.empty(k, r), std=0.1)
        nn.init.normal_(torch.empty(k, r), std=0.1)
        AttributeEncoder(edge_cardinalities, r)
        nn.Linear(d, r, bias=False)
        nn.Linear(d + r, d, bias=False)
        nn.Linear(d, d, bias=False)
        model = Adapter("B_no_edge", settings).to(device)
    return {"B_no_edge": model, "C_no_edge": deepcopy(model)}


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


def training_batches(name, schedule):
    for step in schedule:
        use_target = name == "C_no_edge"
        yield step.source, step.target if use_target else step.second_source, use_target, step.lr


def relation_penalty(weight, gamma, source_count):
    return gamma * weight.square().sum() / (2 * source_count)


def adapter_optimizer(model, settings, relation_wd=0.):
    psi = [param for name, param in model.named_parameters() if name != "w_R"]
    groups = [{"params": [model.w_R], "weight_decay": relation_wd, "name": "relation"}]
    if psi:
        groups.append({"params": psi, "weight_decay": settings["wd_psi"], "name": "psi"})
    return torch.optim.AdamW(groups, lr=settings["lr"])


def fit_adapter(name, model, source, target, source_mean, labels, schedule, settings, device):
    optimizer = adapter_optimizer(model, settings)
    for ids, second, use_target, lr in training_batches(name, schedule):
        for group in optimizer.param_groups:
            group["lr"] = lr
        source_batch = conditional_batch([source[i] for i in ids], device)
        predicted = model.predict(source_batch)
        margin = model.margin(torch.as_tensor(source_mean[ids], device=device), relationship(source_batch, predicted))
        loss = F.binary_cross_entropy_with_logits(margin, torch.as_tensor(labels[ids], device=device, dtype=margin.dtype))
        loss = loss + relation_penalty(model.w_R, settings["gamma_R"], len(source))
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
