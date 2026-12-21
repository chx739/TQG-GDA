"""Source dictionary, sparse WL counts, fixed Gram kernel and out-of-sample coordinates."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize

from config import DIM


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


@dataclass
class Kernel:
    dictionary: dict
    source: tuple
    mean: np.ndarray
    scale: np.ndarray
    K: np.ndarray

    @classmethod
    def fit(cls, graphs):
        dictionary = {}
        f, p, h = views(graphs, dictionary, True)
        mean, scale = h.mean(0), h.std(0).clip(min=.05)
        src = f, p, np.clip((h - mean) / scale, -4., 4.)
        return cls(dictionary, src, mean, scale, gram(src, src))

    def transform(self, graphs):
        f, p, h = views(graphs, self.dictionary)
        query = f, p, np.clip((h - self.mean) / self.scale, -4., 4.)
        return gram(query, self.source), view_stats(query)


class Basis:
    def __init__(self, K):
        self.mean = K.mean(0)
        eta, vectors = np.linalg.eigh(self.center(K))
        eta = eta[::-1][:DIM]
        scale = np.sqrt(eta**2 + (.005 * max(eta[0], 1e-5))**2)
        self.projection = np.sqrt(len(K)) * vectors[:, ::-1][:, :DIM] / scale

    def center(self, rows):
        return rows - rows.mean(1, keepdims=True) - self.mean + self.mean.mean()

    def transform(self, rows):
        coords = np.clip(self.center(rows) @ self.projection, -6., 6.)
        return np.pad(coords, ((0, 0), (0, DIM - coords.shape[1])))
