"""Domain-local structures. Only SourceEncoder.fit constructs a vocabulary or estimates scale."""
from dataclasses import dataclass
import numpy as np

from data import Raw


@dataclass
class Structure:
    graph: Raw
    neighbors: list
    degree: np.ndarray
    rings: np.ndarray


def alternative(adj, start, end):
    # Removing both orientations is equivalent to skipping the first hop and
    # never revisiting start. The last useful frontier has distance four.
    visited = {start}
    frontier = adj[start] - {end}
    for depth in range(1, 5):
        if not frontier:
            break
        if not frontier.isdisjoint(adj[end]):
            return depth + 2
        if depth < 4:
            visited.update(frontier)
            frontier = set().union(*(adj[i] for i in frontier)) - visited
    return None


def structure(graph):
    n = len(graph.nodes)
    adj = [set() for _ in range(n)]
    neighbors = [[] for _ in range(n)]
    for j, (u, v) in enumerate(graph.edges):
        adj[u].add(v)
        neighbors[u].append((v, j))
    rings = np.zeros((n, 4), dtype=np.int64)
    for u, links in enumerate(adj):
        for v in links:
            if u < v:
                length = alternative(adj, u, v)
                if length is not None:
                    rings[u, length - 3] += 1
                    rings[v, length - 3] += 1
    return Structure(graph, neighbors, np.array(list(map(len, adj))), rings)


@dataclass
class Encoded:
    nodes: np.ndarray
    edges: np.ndarray
    types: np.ndarray
    attrs: np.ndarray
    neighbors: list
    joint: list


def edge_types(g):
    # None is reserved for the common missing-edge-type category. OOV is index 0.
    return g.types if g.types is not None else [None] * len(g.edges)


def vocabulary(tokens):
    return {value: i for i, value in enumerate(dict.fromkeys(tokens), 1)}


@dataclass
class SourceEncoder:
    nodes: dict
    edges: dict
    median: float
    scale: float

    @classmethod
    def fit(cls, source):
        x = vocabulary(t for item in source for t in item.graph.nodes)
        e = vocabulary(t for item in source for t in edge_types(item.graph))
        vals = [a for item in source for a in (item.graph.attr or [])]
        q1, med, q3 = np.quantile(vals or [0.], [0.25, 0.5, 0.75])
        return cls(x, e, float(med), float(q3 - q1) or 1.)

    @property
    def sizes(self):
        return len(self.nodes) + 1, len(self.edges) + 1

    def transform(self, item):
        g, d, counts = item.graph, item.degree, item.rings
        x = np.array([self.nodes.get(v, 0) for v in g.nodes], dtype=np.int64)
        e = np.array([self.edges.get(v, 0) for v in edge_types(g)], dtype=np.int64)
        attr = np.zeros((len(x), 9))
        if g.attr is not None:
            attr[:, 0] = np.clip((np.asarray(g.attr) - self.median) / self.scale, -4, 4)
            attr[:, 1] = 1
        attr[:, 2] = int(g.types is not None)
        attr[:, 3] = np.log1p(d)
        attr[:, 4] = 1. / (1. + d)
        attr[:, 5:] = np.log1p(counts)
        bins = np.digitize(attr[:, 0], [-0.75, 0., 0.75])
        joint = list(zip(x.tolist(), *(counts > 0).T.tolist(), d.clip(max=8).tolist(), bins.tolist()))
        return Encoded(x, np.asarray(g.edges, dtype=np.int64).reshape(-1, 2), e,
                       attr, item.neighbors, joint)
