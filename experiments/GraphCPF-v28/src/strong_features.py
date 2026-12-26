"""V19 structures, fold-local encoders and the three-view mixed WL kernel."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from v28_strong import require


@dataclass
class Raw:
    gid: int
    nodes: list[int]
    edges: list[list[int]]
    types: list[int] | None
    attr: list[float] | None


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


def tokens(graph, dictionary, fit):
    def intern(token):
        if fit:
            return dictionary.setdefault(token, len(dictionary) + 1)
        return dictionary.get(token, 0)

    colors = [intern((0, x)) for x in graph.nodes.tolist()]
    rows = Counter(colors)
    for depth in range(1, 4):
        colors = [intern((depth, colors[i], tuple(sorted((int(graph.types[e]), colors[v])
                                                        for v, e in neighbors))))
                  for i, neighbors in enumerate(graph.neighbors)]
        rows.update(colors)
    rows.update(intern(('joint', tok)) for tok in graph.joint)
    rows.pop(0, None)
    return rows


def views(graphs, dictionary, fit=False):
    data, cols, ptr, h = [], [], [0], []
    for graph in graphs:
        row = tokens(graph, dictionary, fit)
        data.extend(row.values())
        cols.extend(k - 1 for k in row)
        ptr.append(len(data))
        a = graph.attrs
        h.append(np.r_[a.mean(0), a.std(0), np.quantile(a, [.1, .5, .9], axis=0).ravel()])
    f = csr_matrix((np.sqrt(data), cols, ptr), shape=(len(h), len(dictionary)))
    p = f.copy()
    p.data.fill(1.)
    return normalize(f), normalize(p), np.stack(h)


def view_stats(matrices):
    f, p, h = matrices
    return dict(n_graphs=h.shape[0], f_columns=f.shape[1], p_columns=p.shape[1], h_columns=h.shape[1],
                f_nnz=int(f.nnz), p_nnz=int(p.nnz), h_nnz=int(np.count_nonzero(h)))


def gram(left, right):
    f, p, h = left
    g, q, j = right
    return (.4 * (f @ g.T).toarray() + .4 * (p @ q.T).toarray()
            + .2 * np.exp(-cdist(h, j, 'sqeuclidean') / 45.))


def inputs(graphs, sizes, stats):
    a = np.vstack([g.attrs for g in graphs])
    x, e = (np.concatenate([getattr(g, key) for g in graphs]) for key in ('nodes', 'types'))
    return dict(input_table_rows=list(sizes), graphs=len(graphs), nodes=len(x), edges=len(e),
                missing_rate=dict(continuous=float(np.mean(a[:, 1] == 0)), edge_type=float(np.mean(a[:, 2] == 0))),
                oov_rate=dict(node=float(np.mean(x == 0)), edge=float(np.mean(e == 0)) if len(e) else 0.),
                nonzero_attribute_columns=np.any(a != 0., axis=0).tolist(),
                kernel_views=stats)


@dataclass
class SVCHead:
    """Deploy the V19 SVC without training rows, source IDs, or aligned duals.

    The two linear terms use dictionary-space coefficients. RBF support
    centers are sorted by feature vector and coalesced. The only changes
    to the formula are FP64 summation order, checked on every held-out fold.
    """
    dictionary: dict
    mean: np.ndarray
    scale: np.ndarray
    counts: np.ndarray
    presence: np.ndarray
    centers: np.ndarray
    weights: np.ndarray
    intercept: float

    @classmethod
    def collapse(cls, dictionary, mean, scale, src, dual, intercept):
        counts, presence, dense = src
        support = dual != 0
        centers, inverse = np.unique(dense[support], axis=0, return_inverse=True)
        weights = np.bincount(inverse.ravel(), weights=dual[support])
        return cls(dictionary, mean, scale, counts.T @ dual, presence.T @ dual,
                   centers, weights, float(intercept))

    def predict_views(self, query):
        counts, presence, dense = query
        rbf = np.exp(-cdist(dense, self.centers, 'sqeuclidean') / 45.)
        return (.4 * (counts @ self.counts) + .4 * (presence @ self.presence)
                + .2 * (rbf @ self.weights) + self.intercept)

    def predict(self, graphs):
        f, p, h = views(graphs, self.dictionary)
        return self.predict_views((f, p, np.clip((h - self.mean) / self.scale, -4., 4.)))


def fit_svc(train, held, y, seed, sizes):
    dictionary = {}
    f, p, h = views(train, dictionary, fit=True)
    mean, scale = h.mean(0), h.std(0).clip(min=.05)
    src = f, p, np.clip((h - mean) / scale, -4., 4.)
    svm = SVC(kernel='precomputed', C=4., class_weight='balanced',
              random_state=seed).fit(gram(src, src), y)
    require(svm.fit_status_ == 0 and np.isfinite(svm.dual_coef_).all(), 'SVC fit')
    dual = np.zeros(len(y))
    dual[svm.support_] = svm.dual_coef_[0]
    bias = svm.intercept_[0]
    model = SVCHead.collapse(dictionary, mean, scale, src, dual, bias)
    g, q, j = views(held, dictionary)
    query = g, q, np.clip((j - mean) / scale, -4., 4.)
    original = gram(query, src) @ dual + bias
    np.testing.assert_allclose(model.predict_views(query), original, rtol=1e-10, atol=1e-10)
    info = dict(train=inputs(train, sizes, view_stats(src)),
                held=inputs(held, sizes, view_stats(query)),
                svm_support=len(svm.support_), svm_iterations=int(svm.n_iter_.sum()),
                svm_rbf_centers=len(model.centers), svm_parameters=len(svm.support_) + 1,
                svm_inference_coefficients=2 * len(dictionary) + len(model.weights) + 1)
    return model, original, info
