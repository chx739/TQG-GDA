"""Frozen GINE passes, single-center contexts, and source-only coordinates."""
from dataclasses import dataclass

import numpy as np
import torch

from graphcpf_data import EdgeAttributes, batch_graphs
from graphcpf_entry import node_vocabularies
from graphcpf_model import SourceGINE


def make_source(plan):
    return SourceGINE([len(v) for v in node_vocabularies(plan)],
                      [len(v) for v in plan["edge_categories"]], plan["graphcpf"]["d"])


def message(state, edge):
    return state.relu() if edge is None else (state + edge).relu()


@dataclass(frozen=True)
class Context:
    centers: torch.Tensor
    receiver: torch.Tensor
    center_state: torch.Tensor
    neighbor_state: torch.Tensor
    masked: torch.Tensor


def single_center(model, r, edge_index, attrs, replacement):
    src, dst = edge_index
    # Accumulate in float64 so subtracting a large original center message does
    # not erase the other inputs. The frozen nonlinear maps retain their dtype.
    r64 = r.double()
    edge = model.edges(attrs.discrete, attrs.continuous)
    edge64 = None if edge is None else edge.double()
    incoming = message(r64[src], edge64)
    a = r64 + torch.zeros_like(r64).index_add(0, dst, incoming)
    centers = torch.bincount(dst, minlength=len(r)).nonzero().flatten()
    receiver = torch.searchsorted(centers, dst)
    center = model.layers[0]((a[centers] - r64[centers] + replacement.double()).to(r.dtype))
    # Each u->v row has the same bond attributes as its v->u reverse.
    neighbor = model.layers[0]((a[src] - message(r64[dst], edge64)
                                + message(replacement.double(), edge64)).to(r.dtype))
    aggregate = torch.zeros_like(center).index_add(0, receiver, message(neighbor, edge))
    return Context(centers, receiver, center, neighbor, model.layers[1](center + aggregate))


def chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


@dataclass(frozen=True)
class FrozenGraph:
    inputs: torch.Tensor
    full: torch.Tensor
    mean: torch.Tensor
    edges: torch.Tensor
    attrs: EdgeAttributes


@torch.no_grad()
def freeze_graphs(model, graphs, size, device):
    rows = []
    for part in chunks(graphs, size):
        batch = batch_graphs(part, device)
        r = model.encode_inputs(batch)
        full = model.forward_from_node_emb(r, batch.edge_index, batch.edge_attr, batch.batch)
        means = torch.segment_reduce(full, "mean", lengths=torch.tensor(batch.sizes, device=device))
        for graph, inputs, h, mean in zip(part, r.cpu().split(batch.sizes), full.cpu().split(batch.sizes), means.cpu()):
            rows.append(FrozenGraph(inputs, h, mean, graph.edge_index, graph.edge_attr))
    return rows


@torch.no_grad()
def contexts(backbone, graphs, replacement, device, batch_size):
    # Batch disconnected graphs to amortize frozen MLPs. Preserve their original
    # edge and center ordering when splitting the cached rows back into graphs.
    result = []
    for part in chunks(graphs, batch_size):
        offsets = np.cumsum([0, *(len(graph.inputs) for graph in part)])
        e_sizes = [graph.edges.shape[1] for graph in part]
        edges = torch.cat([g.edges + int(o) for g, o in zip(part, offsets)], dim=1).to(device)
        def attributes(field):
            values = [getattr(graph.attrs, field) for graph in part]
            return None if values[0] is None else torch.cat(values).to(device)

        attrs = EdgeAttributes(attributes("discrete"), attributes("continuous"))
        r = torch.cat([g.inputs for g in part]).to(device)
        ctx = single_center(backbone, r, edges, attrs, replacement.to(device))
        centers = ctx.centers.cpu()
        c_bounds = torch.searchsorted(centers, torch.as_tensor(offsets)).tolist()
        e_bounds = np.cumsum([0, *e_sizes])
        center_states, neighbor_states, masked, receiver = (
            ctx.center_state.cpu(), ctx.neighbor_state.cpu(), ctx.masked.cpu(), ctx.receiver.cpu()
        )
        for index, offset in enumerate(offsets[:-1]):
            c0, c1 = c_bounds[index:index + 2]
            e0, e1 = e_bounds[index:index + 2]
            result.append(Context(centers[c0:c1] - int(offset), receiver[e0:e1] - c0,
                                  center_states[c0:c1], neighbor_states[e0:e1], masked[c0:c1]))
    return result


def distribution(groups):
    values = np.concatenate([array for array, _ in groups]).astype(np.float64)
    weights = np.concatenate([np.full(len(array), mass / len(array)) for array, mass in groups])
    return values, weights / weights.sum()


def moments(values, weights, floor):
    mean = weights @ values
    sigma = np.sqrt(weights @ np.square(values - mean).mean(axis=1))
    return mean, max(floor, float(sigma))


def distances(values, centers):
    return np.maximum(0, np.square(values).sum(axis=1)[:, None] + np.square(centers).sum(axis=1)
                      - 2 * (values @ centers.T))


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    midpoint = weights.sum() / 2
    return float(values[order[np.searchsorted(np.cumsum(weights[order]), midpoint)]])


def dictionary(values, weights, settings, seed):
    rng = np.random.default_rng(seed)
    centers = [values[rng.choice(len(values), p=weights / weights.sum())]]
    nearest = np.square(values - centers[0]).sum(axis=1)
    for _ in range(1, settings["K"]):
        mass = weights * nearest
        if not mass.any():
            break
        selected = values[rng.choice(len(values), p=mass / mass.sum())]
        centers.append(selected)
        nearest = np.minimum(nearest, np.square(values - selected).sum(axis=1))
    centers = np.stack(centers)
    for _ in range(settings["kmeans_max_iter"]):
        assignment = distances(values, centers).argmin(axis=1)
        updated = centers.copy()
        for index in range(len(centers)):
            members = assignment == index
            if members.any():
                updated[index] = np.average(values[members], axis=0, weights=weights[members])
        if np.array_equal(centers, updated):
            break
        centers = updated
    tau = settings["tau_min"]
    if len(centers) >= 2:
        first, second = np.partition(distances(values, centers), 1, axis=1)[:, :2].T
        tau = max(tau, weighted_median(second - first, weights))
    return centers, tau


@dataclass(frozen=True)
class Coordinates:
    replacement: torch.Tensor
    mu2: np.ndarray
    sigma2: float
    mu1: np.ndarray
    sigma1: float
    primitives: np.ndarray
    tau: float

    def code(self, values):
        dists = distances(values, self.primitives)
        indices = np.argsort(dists, axis=1, kind="stable")[:, :2]
        kept = np.take_along_axis(dists, indices, axis=1)
        weights = np.exp(-(kept - kept[:, :1]) / self.tau)
        weights /= weights.sum(axis=1, keepdims=True)
        return torch.from_numpy(indices), torch.from_numpy(weights).float()

    def state_dict(self):
        return {**vars(self), "mu2": torch.from_numpy(self.mu2), "mu1": torch.from_numpy(self.mu1),
                "primitives": torch.from_numpy(self.primitives)}


def source_coordinates(backbone, source, settings, seed, device, batch_size):
    replacement = torch.stack([g.inputs.double().mean(dim=0) for g in source]).mean(dim=0).float()
    values, weights = distribution([(g.full.numpy(), 1) for g in source])
    mu2, sigma2 = moments(values, weights, settings["sigma_min"])
    states = contexts(backbone, source, replacement, device, batch_size)
    groups = [(array.numpy(), 0.5) for c in states if len(c.centers)
              for array in (c.center_state, c.neighbor_state)]
    if not groups:
        raise ValueError("source domain has no edged graphs for fitting the conditional dictionary")
    values, weights = distribution(groups)
    mu1, sigma1 = moments(values, weights, settings["sigma_min"])
    primitives, tau = dictionary((values - mu1) / sigma1, weights, settings, seed)
    return Coordinates(replacement, mu2, sigma2, mu1, sigma1, primitives, tau), states


@dataclass(frozen=True)
class CachedGraph:
    x: torch.Tensor
    x_minus: torch.Tensor
    centers: torch.Tensor
    receiver: torch.Tensor
    xi_center: torch.Tensor
    xi_neighbor: torch.Tensor
    center_code: tuple
    neighbor_code: tuple
    attrs: EdgeAttributes


def cache_graphs(graphs, states, coords):
    def transform(states, mean, sigma):
        return (states.numpy().astype(np.float64) - mean) / sigma

    def tensor(values):
        return torch.from_numpy(values).float()

    result = []
    for graph, ctx in zip(graphs, states, strict=True):
        center = transform(ctx.center_state, coords.mu1, coords.sigma1)
        neighbor = transform(ctx.neighbor_state, coords.mu1, coords.sigma1)
        result.append(CachedGraph(
            tensor(transform(graph.full, coords.mu2, coords.sigma2)),
            tensor(transform(ctx.masked, coords.mu2, coords.sigma2)),
            ctx.centers, ctx.receiver, tensor(center), tensor(neighbor),
            coords.code(center), coords.code(neighbor), graph.attrs,
        ))
    return result
