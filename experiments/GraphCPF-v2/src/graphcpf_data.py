"""Label-free TU graph inputs, edge normalization, and graph batching."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from graphcpf_entry import raw_asset
from graphcpf_entry import node_vocabularies


@dataclass(frozen=True)
class EdgeAttributes:
    discrete: torch.Tensor | None = None
    continuous: torch.Tensor | None = None

    def take(self, index):
        return EdgeAttributes(*(value[index] if value is not None else None
                                for value in (self.discrete, self.continuous)))

    def to(self, device):
        return EdgeAttributes(*(value.to(device) if value is not None else None
                                for value in (self.discrete, self.continuous)))


def undirected_edges(edge_index, attrs, num_nodes):
    """Coalesce equal records and share one attribute row across both orientations."""
    if num_nodes < 1:
        raise ValueError("empty graph")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
        raise ValueError("edge_index must be a 2 x E integer tensor")
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= num_nodes):
        raise ValueError("edge endpoint outside graph")
    for values in (attrs.discrete, attrs.continuous):
        if values is not None and (values.ndim != 2 or len(values) != edge_index.shape[1]):
            raise ValueError("edge attribute rows must align with edge_index")
    src, dst = edge_index
    real = src != dst
    src, dst = src[real], dst[real]
    attrs = attrs.take(real)
    keys = torch.minimum(src, dst) * num_nodes + torch.maximum(src, dst)
    order = keys.argsort(stable=True)
    keys = keys[order]
    first = torch.ones(len(keys), dtype=torch.bool, device=keys.device)
    first[1:] = keys[1:] != keys[:-1]
    for values in (attrs.discrete, attrs.continuous):
        if values is not None:
            sorted_values = values[order]
            if (sorted_values[1:][~first[1:]] != sorted_values[:-1][~first[1:]]).any():
                raise ValueError("conflicting undirected edge attributes (parallel edges unsupported)")
    keys = keys[first]
    low, high = keys // num_nodes, keys % num_nodes
    edges = torch.stack((torch.cat((low, high)), torch.cat((high, low))))
    attr_rows = order[first]
    return edges, attrs.take(attr_rows.repeat(2))


@dataclass(frozen=True)
class Graph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: EdgeAttributes = EdgeAttributes()

    def __post_init__(self):
        edges, attrs = undirected_edges(self.edge_index, self.edge_attr, len(self.x))
        object.__setattr__(self, "edge_index", edges)
        object.__setattr__(self, "edge_attr", attrs)

    @cached_property
    def eligible(self):
        return torch.unique(self.edge_index[1], sorted=True)


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: EdgeAttributes
    batch: torch.Tensor
    sizes: tuple[int, ...]


def batch_graphs(graphs, device):
    sizes = tuple(len(graph.x) for graph in graphs)
    if not sizes:
        raise ValueError("empty graph batch")
    counts = torch.as_tensor(sizes, dtype=torch.long)
    offsets = counts.cumsum(0) - counts
    attrs = {}
    for field in ("discrete", "continuous"):
        columns = [getattr(graph.edge_attr, field) for graph in graphs]
        if any(col is not None for col in columns):
            if any(col is None for col in columns):
                raise ValueError("inconsistent edge attribute schema within batch")
            attrs[field] = torch.cat(columns)
    return Batch(
        torch.cat([graph.x for graph in graphs]).to(device),
        torch.cat([graph.edge_index + offset for graph, offset in zip(graphs, offsets)], dim=1).to(device),
        EdgeAttributes(**attrs).to(device),
        torch.repeat_interleave(torch.arange(len(sizes)), counts).to(device),
        sizes,
    )


def load_rosters(repo, plan):
    rosters = {}
    for domain in plan["domains"]:
        ids = np.load(repo / "data" / f"idx_Mutagenicity_{domain}.npy", allow_pickle=False)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
                or len(set(ids.tolist())) != len(ids) or (ids < 0).any()
                or (ids >= plan["graph_count"]).any()):
            raise ValueError(f"invalid graph IDs in M{domain}")
        rosters[domain] = ids.astype(np.int64)
    combined = np.concatenate(list(rosters.values()))
    if len(combined) != len(set(combined.tolist())):
        raise ValueError("overlapping graph IDs across domains")
    return rosters


def categorical(rows, vocabularies, feature):
    """Encode only the supplied TU rows using each column's registered order."""
    if not rows:
        return np.empty((0, len(vocabularies)), dtype=np.int64)
    values = np.loadtxt(rows, delimiter=",", dtype=np.int64, converters=int, ndmin=2)
    if len(values) != len(rows):
        raise ValueError(f"missing {feature} category record")
    if values.shape[1] != len(vocabularies):
        raise ValueError(f"unexpected number of {feature} category columns")
    encoded = np.empty_like(values)
    for index, ids in enumerate(vocabularies):
        vocab = np.asarray(ids)
        order = vocab.argsort()
        positions = vocab.searchsorted(values[:, index], sorter=order)
        if (positions == len(vocab)).any() or (vocab[order[positions]] != values[:, index]).any():
            raise ValueError(f"{feature} category outside the registered vocabulary in column {index}")
        encoded[:, index] = order[positions]
    return encoded


class GraphInputs:
    """Build graphs on demand from pinned raw features indexed by graph ID."""

    def __init__(self, plan):
        indicator = np.loadtxt(raw_asset(plan, "graph_indicator"), dtype=np.int64, ndmin=1) - 1
        count = plan["graph_count"]
        if (indicator.ndim != 1 or not len(indicator) or (indicator < 0).any()
                or (indicator >= count).any() or np.any(indicator[1:] < indicator[:-1])):
            raise ValueError("invalid TU graph indicator")
        self.node_bounds = np.r_[0, np.cumsum(np.bincount(indicator, minlength=count))]
        if np.any(np.diff(self.node_bounds) == 0):
            raise ValueError("empty graph in TU data")
        self.node_categories = node_vocabularies(plan)
        self.edge_categories = plan["edge_categories"]
        # Keep category records as bytes until the requested graphs are known.
        self.node_rows = raw_asset(plan, "node_labels").read_bytes().splitlines()
        if len(self.node_rows) != len(indicator):
            raise ValueError("node labels do not align with the TU indicator")

        edges = np.loadtxt(raw_asset(plan, "A"), delimiter=",", dtype=np.int64, ndmin=2) - 1
        if not edges.size:
            edges = edges.reshape(0, 2)
        if edges.shape[1] != 2 or (edges < 0).any() or (edges >= len(indicator)).any():
            raise ValueError("invalid TU edge endpoint")
        src, dst = edges.T
        edge_graphs = indicator[src]
        if not np.array_equal(edge_graphs, indicator[dst]):
            raise ValueError("TU edge spans two graphs")
        self.edge_order = np.argsort(edge_graphs, kind="stable")
        self.edge_bounds = np.r_[0, np.cumsum(np.bincount(edge_graphs, minlength=count))]
        self.edges = edges[self.edge_order] - self.node_bounds[edge_graphs[self.edge_order], None]
        self.edge_rows = None
        if self.edge_categories:
            self.edge_rows = raw_asset(plan, "edge_labels").read_bytes().splitlines()
            if len(self.edge_rows) != len(edges):
                raise ValueError("TU edge labels do not align with the edges")

    def graphs(self, ids):
        graphs = []
        for graph_id in ids:
            n0, n1 = self.node_bounds[graph_id:graph_id + 2]
            e0, e1 = self.edge_bounds[graph_id:graph_id + 2]
            nodes = categorical(self.node_rows[n0:n1], self.node_categories, "node")
            attrs = EdgeAttributes()
            if self.edge_rows is not None:
                rows = [self.edge_rows[index] for index in self.edge_order[e0:e1]]
                attrs = EdgeAttributes(torch.from_numpy(categorical(rows, self.edge_categories, "edge")))
            graphs.append(Graph(torch.from_numpy(nodes), torch.from_numpy(self.edges[e0:e1].T), attrs))
        return graphs
