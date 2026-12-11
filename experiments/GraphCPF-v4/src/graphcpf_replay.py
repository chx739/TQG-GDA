"""Archived GraphCPF-v3 FP32 forward and cached cavity representations."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graphcpf_context import cache_no_edge, chunks, contexts, freeze_graphs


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


def source_margin(batch, w_source):
    if batch.frozen_margin is not None:
        return batch.frozen_margin
    return batch.mean + covariance(batch, batch.z + batch.frozen) @ w_source


