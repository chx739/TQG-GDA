"""Fixed source coordinates, sparse primitive codes, and masked recovery."""
from dataclasses import dataclass, fields
from fractions import Fraction
import math
from numbers import Integral

import numpy as np
from scipy.spatial.distance import cdist
import torch

from graphcpf_data import batch_graphs


def weighted_median(values, weights):
    """Find the first value whose exact cumulative weight reaches half the total."""
    if len(values) == 0 or len(values) != len(weights):
        raise ValueError("weighted median requires one weight per value")
    exact = [int(w) if isinstance(w, Integral) else Fraction(*w.as_integer_ratio()) for w in weights]
    if any(w <= 0 for w in exact):
        raise ValueError("weighted median requires positive weights")
    total = sum(exact)
    cumulative = 0
    for index in np.argsort(values, kind="stable"):
        cumulative += exact[index]
        if 2 * cumulative >= total:
            return float(values[index])


def graph_balanced_weighted_median(values, sizes):
    # Each graph contributes the same integer mass. The common scale cancels in the median.
    common = math.lcm(*sizes)
    node_weights = np.repeat(np.array([common // size for size in sizes], dtype=object), sizes)
    return weighted_median(values, node_weights)


def weighted_kmeans(values, weights, k, max_iter, seed):
    """Weighted K-means++ over all source nodes, with exact duplicate compression."""
    unique, inverse = np.unique(values, axis=0, return_inverse=True)
    mass = np.bincount(inverse, weights=weights, minlength=len(unique))
    k = min(k, len(unique))
    if k < 1 or not 0 < max_iter <= 50:
        raise ValueError("K-means requires points and 1 to 50 Lloyd iterations")
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(len(unique), p=mass / mass.sum())]
    nearest = np.full(len(unique), np.inf)
    for _ in range(k - 1):
        nearest = np.minimum(nearest, cdist(unique, unique[chosen[-1:]], "sqeuclidean")[:, 0])
        probabilities = mass * nearest
        chosen.append(rng.choice(len(unique), p=probabilities / probabilities.sum()))
    centers = unique[chosen].copy()
    previous = None
    for _ in range(max_iter):
        assignment = cdist(unique, centers, "sqeuclidean").argmin(axis=1)
        if previous is not None and np.array_equal(assignment, previous):
            break
        previous = assignment
        totals = np.bincount(assignment, weights=mass, minlength=k)
        sums = np.zeros_like(centers)
        np.add.at(sums, assignment, mass[:, None] * unique)
        populated = totals > 0
        centers[populated] = sums[populated] / totals[populated, None]
    return centers


@dataclass(frozen=True)
class SourceCoordinates:
    mu: torch.Tensor
    sigma: torch.Tensor
    r_bar: torch.Tensor
    centers: torch.Tensor
    tau: float

    def to(self, device):
        return SourceCoordinates(self.mu.to(device), self.sigma.to(device), self.r_bar.to(device),
                                 self.centers.to(device), self.tau)

    def state_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @torch.no_grad()
    def code(self, hidden):
        standardized = (hidden - self.mu) / self.sigma
        if len(self.centers) == 1:
            return (hidden.new_zeros((len(hidden), 1), dtype=torch.long), hidden.new_ones((len(hidden), 1)))
        # The direct Euclidean kernel avoids cancellation between large norms.
        distances = torch.cdist(
            standardized, self.centers, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
        indices = distances.argsort(dim=1, stable=True)[:, :2]
        nearest = distances.gather(1, indices)
        weights = (-(nearest - nearest[:, :1]) / self.tau).softmax(dim=1)
        return indices, weights


def fit_coordinates(hidden_groups, input_groups, settings, seed):
    if (not hidden_groups or len(hidden_groups) != len(input_groups)
            or any(not len(h) or len(h) != len(r) for h, r in zip(hidden_groups, input_groups))):
        raise ValueError("source representation and input groups must contain the same nonempty graphs")
    sizes = [len(group) for group in hidden_groups]
    weights = np.concatenate([np.full(size, 1 / (len(sizes) * size)) for size in sizes])
    hidden = torch.cat(hidden_groups).detach().cpu()
    inputs = torch.cat(input_groups).detach().cpu()
    dtype = hidden.dtype
    hidden64 = hidden.numpy().astype(np.float64)
    mu = np.average(hidden64, axis=0, weights=weights)
    residual = hidden64 - mu
    sigma = max(settings["sigma_min"], np.sqrt(np.average((residual ** 2).mean(axis=1), weights=weights)))
    r_bar = np.average(inputs.numpy().astype(np.float64), axis=0, weights=weights)
    mu = torch.as_tensor(mu, dtype=dtype)
    sigma = torch.as_tensor(sigma, dtype=dtype)
    standardized = ((hidden - mu) / sigma).numpy().astype(np.float64)
    centers = torch.as_tensor(weighted_kmeans(standardized, weights, settings["K"],
                                              settings["kmeans_max_iter"], seed), dtype=dtype)
    tau = settings["tau_min"]
    if len(centers) > 1:
        # Use the same distance arithmetic and tie rule as subsequent encoding.
        distances = torch.cdist(torch.from_numpy(standardized).to(dtype), centers,
                                compute_mode="donot_use_mm_for_euclid_dist").square()
        nearest = distances.sort(dim=1, stable=True).values[:, :2]
        tau = max(tau, graph_balanced_weighted_median((nearest[:, 1] - nearest[:, 0]).numpy(), sizes))
    return SourceCoordinates(mu, sigma, torch.as_tensor(r_bar, dtype=dtype), centers, tau)


@torch.no_grad()
def extract_coordinates(model, graphs, settings, seed, device):
    input_groups, hidden_groups = [], []
    for start in range(0, len(graphs), settings["batch_size"]):
        graph = batch_graphs(graphs[start:start + settings["batch_size"]], device)
        r_v = model.encode_inputs(graph)
        h_v = model.forward_from_node_emb(r_v, graph.edge_index, graph.edge_attr, graph.batch)
        input_groups.extend(r_v.cpu().split(graph.sizes))
        hidden_groups.extend(h_v.cpu().split(graph.sizes))
    return fit_coordinates(hidden_groups, input_groups, settings, seed)


def sample_masks(graphs, ratio, rng):
    """Draw a uniform subset with floor(ratio * eligible) nodes, subject to bounds."""
    masks = []
    for graph in graphs:
        eligible = graph.eligible.numpy()
        count = min(len(graph.x) - 1, len(eligible), max(1, math.floor(ratio * len(eligible))))
        masks.append(tuple(sorted(rng.choice(eligible, size=count, replace=False).tolist())))
    return tuple(masks)


@torch.no_grad()
def masked_representations(model, coordinates, graph, masks):
    offsets = np.r_[0, np.cumsum(graph.sizes)]
    positions = torch.as_tensor([int(start) + index for start, mask in zip(offsets, masks) for index in mask],
                                dtype=torch.long, device=graph.x.device)
    r_v = model.encode_inputs(graph)
    replacements = coordinates.r_bar.expand(len(positions), -1).contiguous()
    r_v = r_v.index_copy(0, positions, replacements)
    hidden = model.forward_from_node_emb(r_v, graph.edge_index, graph.edge_attr, graph.batch)
    return hidden, positions


def recovery(model, module, coordinates, graph, masks, full_hidden=None):
    counts = [len(mask) for mask in masks if mask]
    if not counts:
        return None
    with torch.no_grad():
        if full_hidden is None:
            full_hidden = model.node_representations(graph)
        masked_hidden, positions = masked_representations(model, coordinates, graph, masks)
        target = (full_hidden[positions] - masked_hidden[positions]) / coordinates.sigma
    delta = module(coordinates.code(masked_hidden), graph)[positions]
    node_mse = (delta - target).square().mean(dim=1)
    return torch.stack([group.mean() for group in node_mse.split(counts)]).mean()
