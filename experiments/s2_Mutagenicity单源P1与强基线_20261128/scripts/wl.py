"""Bond-aware WL features, frozen inference, and the source-only SVM training API."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


MODEL_VERSION = "cela-p1-wl-svm-v1"
WL_PYTHON = str(Path.home() / "anaconda3/bin/python")


def _raw_graph(graph, edge_values):
    # Graph.node_type retains TU categories. Graph.edge_type instead indexes the
    # frozen preprocessing vocabulary, which need not contain contiguous TU IDs.
    edge_indices = graph.edge_type.tolist()
    if any(i < 0 or i >= len(edge_values) for i in edge_indices):
        raise ValueError(f"graph {graph.id} uses an index outside the frozen bond vocabulary")
    return dict(id=str(graph.id), atoms=graph.node_type.tolist(),
                bonds=[[u, v, edge_values[i]] for (u, v), i in
                       zip(graph.edges.tolist(), edge_indices, strict=True)])


class WLFeatures:
    """An exact, round-specific dictionary of source signatures.

    Known colors have nonnegative indices. Each inference graph independently
    interns its novel structural signatures with negative indices at each round.
    Equal novel signatures still accumulate together in that graph's full norm.
    """

    def __init__(self, atom_values, tables):
        self.atom_values = list(atom_values)
        self.atoms = {t: idx for idx, t in enumerate(self.atom_values)}
        self.tables = tables

    @classmethod
    def fit(cls, graphs, height):
        atom_values = sorted({a for graph in graphs for a in graph["atoms"]})
        features = cls(atom_values, [{} for _ in range(height)])
        counts = [features.count(graph, learn=True) for graph in graphs]
        return features, counts

    def count(self, graph, *, learn=False):
        colors = [self.atoms.get(atom, -1) for atom in graph["atoms"]]
        adj = [[] for _ in colors]
        for u, v, bond in graph["bonds"]:
            adj[u].append((bond, v))
            adj[v].append((bond, u))
        counts = [Counter(colors)]
        for table in self.tables:
            novel = {}
            updated = []
            for color, neighbors in zip(colors, adj, strict=True):
                # Flat integer tuples encode (self, bond_1, neighbor_1, ...).
                pairs = sorted((bond, colors[v]) for bond, v in neighbors)
                signature = (color, *(item for pair in pairs for item in pair))
                index = table.get(signature)
                if index is None:
                    if learn:
                        index = table[signature] = len(table)
                    else:
                        index = novel.setdefault(signature, -len(novel) - 1)
                updated.append(index)
            colors = updated
            counts.append(Counter(colors))
        return counts

    def sizes(self, height):
        return [len(self.atoms)] + [len(table) for table in self.tables[:height]]

    def state(self, height):
        # The insertion order of each dictionary is the assigned color order.
        return dict(atom_values=self.atom_values, signatures=[list(table) for table in self.tables[:height]])

    @classmethod
    def restore(cls, state):
        return cls(state["atom_values"], [{tuple(sig): i for i, sig in enumerate(table)}
                                          for table in state["signatures"]])


def project_counts(counts, sizes, normalization):
    """Return sparse source indices and weights after full-signature normalization."""
    if normalization not in ("raw", "l2"):
        raise ValueError("unknown WL normalization")
    offset = 0
    squared_norm = 0
    columns, values = [], []
    for count, size in zip(counts[:len(sizes)], sizes, strict=True):
        for color, n in count.items():
            squared_norm += n * n
            if color >= 0:
                if color >= size:
                    raise ValueError("WL color outside round vocabulary")
                columns.append(offset + color)
                values.append(n)
        offset += size
    values = np.asarray(values, dtype=np.float64)
    if normalization == "l2":
        values /= math.sqrt(squared_norm)
    return np.asarray(columns, dtype=np.int64), values


def _logp(z):
    """Column one is the positive raw class at preprocessing.class_values[1]."""
    z = np.asarray(z, dtype=np.float64)
    return np.column_stack((-np.logaddexp(0., z), -np.logaddexp(0., -z)))


@dataclass(frozen=True)
class FrozenWL:
    preprocessing: dict
    features: WLFeatures
    normalization: str
    weights: np.ndarray
    intercept: float
    slope: float
    calibration_intercept: float


def load_wl(root):
    state = json.loads((Path(root) / "wl_model.json").read_text(encoding="utf-8"))
    if state["version"] != MODEL_VERSION:
        raise ValueError("unrecognized WL checkpoint version")
    features = WLFeatures.restore(state["features"])
    weights = np.asarray(state["weights"], dtype=np.float64)
    h = state["selected"]["height"]
    pre = state["preprocessing"]
    if (features.atom_values != pre["node_values"] or len(pre["class_values"]) != 2
            or h != len(features.tables) or weights.shape != (sum(features.sizes(h)),)
            or not np.isfinite(weights).all()):
        raise ValueError("inconsistent WL checkpoint")
    return FrozenWL(pre, features, state["selected"]["normalization"], weights,
                    state["intercept"], state["platt"]["slope"], state["platt"]["intercept"])


def predict_wl(obj, graphs):
    sizes = obj.features.sizes(len(obj.features.tables))
    margins = []
    for graph in graphs:
        raw = _raw_graph(graph, obj.preprocessing["edge_values"])
        indices, values = project_counts(obj.features.count(raw), sizes, obj.normalization)
        margins.append(obj.intercept + np.dot(values, obj.weights[indices]))
    return _logp(obj.slope * np.asarray(margins, dtype=np.float64) + obj.calibration_intercept)


def train_wl(task, plan, root, seed):
    """Publish a checkpoint/audit pair together after the isolated source fit."""
    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(root)
    pre = task.preprocessing
    if (set(task.graphs) != {"train", "val"} or set(task.labels) != {"train", "val"}
            or not pre["typed_edges"] or not pre["has_node_types"] or len(pre["class_values"]) != 2):
        raise ValueError("P1 WL requires typed, labeled source train/val roles and two source classes")
    roles = {}
    for role, graphs in task.graphs.items():
        labels = task.labels[role].tolist()
        if not graphs or len(graphs) != len(labels) or set(labels) - {0, 1}:
            raise ValueError(f"invalid WL {role} labels")
        roles[role] = dict(graphs=[_raw_graph(g, pre["edge_values"]) for g in graphs], labels=labels)
    train_ids = [graph["id"] for graph in roles["train"]["graphs"]]
    val_ids = [graph["id"] for graph in roles["val"]["graphs"]]
    if (train_ids != list(map(str, pre["fit_ids"]))
            or len(set(train_ids + val_ids)) != len(train_ids) + len(val_ids)):
        raise ValueError("WL source roles overlap or differ from preprocessing identities")
    root.parent.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("wl_worker.py").resolve()
    with TemporaryDirectory(dir=root.parent, prefix=".wl-fit-") as tmp:
        request, result = Path(tmp) / "source.json", Path(tmp) / "result"
        request.write_text(json.dumps(dict(config=plan.get("wl_svm", plan), seed=int(seed), preprocessing=pre,
                                           roles=roles), allow_nan=False), encoding="utf-8")
        result.mkdir()
        # -I isolates this sklearn interpreter from the torch environment's site paths.
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([WL_PYTHON, "-I", str(worker), str(request), str(result)], check=True, env=env)
        result.rename(root)
