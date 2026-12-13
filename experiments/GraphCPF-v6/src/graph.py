"""Undirected graph records and exact masked context for parallel bonds."""
from dataclasses import dataclass

import numpy as np
import torch

from graphcpf_context import Context, message, single_center
from graphcpf_data import EdgeAttributes, GraphInputs, categorical


def canonical_edges(edges, attrs):
    """Return one sorted row for each real undirected edge, including multiplicity."""
    from collections import Counter
    src, dst = edges.cpu().numpy()
    columns = tuple(None if x is None else x.cpu().numpy() for x in (attrs.discrete, attrs.continuous))
    counts = Counter()
    for i, (u, v) in enumerate(zip(src, dst, strict=True)):
        attr = tuple(tuple(col[i].tolist()) if col is not None else () for col in columns)
        counts[int(u), int(v), attr] += 1
    rows = []
    for (u, v, attr), count in sorted(counts.items()):
        if u != v and counts[v, u, attr] != count:
            raise ValueError("missing reverse edge or mismatched reverse bond attributes")
        if u <= v:
            rows.extend([(u, v, *attr)] * count)
    return rows


@dataclass(frozen=True)
class Graph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: EdgeAttributes

    @classmethod
    def from_records(cls, x, edge_index, attrs):
        canonical = canonical_edges(edge_index, attrs)
        pair = np.asarray([(r[0], r[1]) for r in canonical], dtype=np.int64).reshape(-1, 2)
        reverse = pair[:, 0] != pair[:, 1]
        directed = torch.from_numpy(np.concatenate((pair, pair[reverse, ::-1])).T.copy())
        features = []
        for col, original in enumerate((attrs.discrete, attrs.continuous), 2):
            if original is None:
                features.append(None)
            else:
                vals = np.asarray([row[col] for row in canonical]).reshape(len(canonical), original.shape[1])
                vals = np.concatenate((vals, vals[reverse]))
                features.append(torch.as_tensor(vals, dtype=original.dtype))
        return cls(x, directed, EdgeAttributes(*features))


class Inputs(GraphInputs):
    """Read only TU feature fields and preserve all registered real edge rows."""

    def graphs(self, ids):
        graphs = []
        for graph_id in ids:
            n0, n1 = self.node_bounds[graph_id:graph_id + 2]
            e0, e1 = self.edge_bounds[graph_id:graph_id + 2]
            nodes = categorical(self.node_rows[n0:n1], self.node_categories, "node")
            bond = None
            if self.edge_rows is not None:
                rows = [self.edge_rows[i] for i in self.edge_order[e0:e1]]
                bond = torch.from_numpy(categorical(rows, self.edge_categories, "edge"))
            graphs.append(Graph.from_records(torch.from_numpy(nodes), torch.from_numpy(self.edges[e0:e1].T),
                                             EdgeAttributes(bond)))
        return graphs


def general_center(model, r, edge_index, attrs, replacement):
    """Apply all messages from the masked center when parallel bonds exist."""
    src, dst = edge_index
    keys = src * len(r) + dst
    if torch.unique(keys).numel() == len(keys) and not torch.any(src == dst):
        return single_center(model, r, edge_index, attrs, replacement)
    r64 = r.double()
    edge = model.edges(attrs.discrete, attrs.continuous)
    edge64 = None if edge is None else edge.double()
    forward = message(r64[src], edge64)
    incoming = torch.zeros_like(r64).index_add(0, dst, forward)
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    changes = message(replacement.double(), edge64) - forward
    by_pair = r64.new_zeros((len(unique), r64.shape[1])).index_add(0, inverse, changes)
    centers = torch.bincount(dst, minlength=len(r)).nonzero().flatten()
    receiver = torch.searchsorted(centers, dst)
    reverse = torch.searchsorted(unique, dst * len(r) + src)
    neighbor_input = r64[src] + incoming[src] + by_pair[reverse]
    loops = src == dst
    neighbor_input[loops] += replacement.double() - r64[src[loops]]
    neighbor = model.layers[0](neighbor_input.to(r.dtype))
    center_input = incoming[centers] + replacement.double()
    center_input = center_input.index_add(0, receiver[loops], changes[loops])
    first = model.layers[0](center_input.to(r.dtype))
    aggregate = torch.zeros_like(first).index_add(0, receiver, message(neighbor, edge))
    return Context(centers, model.layers[1](first + aggregate))
