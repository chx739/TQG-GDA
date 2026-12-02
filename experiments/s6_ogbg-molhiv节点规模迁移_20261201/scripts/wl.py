"""Fit a bond-aware WL subtree linear SVM using only labeled source graphs."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from itertools import chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


HEIGHTS = (1, 2, 3, 4)
C_VALUES = (0.1, 1.0, 10.0)
NORMALIZATIONS = ("l2", "raw")


class Graphs:
    def __init__(self, archive):
        self.atoms = archive["x"][:, 0].copy()
        self.bonds = archive["edge_attr"][:, 0].copy()
        self.edges = archive["edge_index"]
        self.node_ptr = archive["node_ptr"]
        self.edge_ptr = archive["edge_ptr"]
        if (len(self.node_ptr) != len(self.edge_ptr) or self.edges.shape != (2, len(self.bonds))
                or self.node_ptr[-1] != len(self.atoms) or self.edge_ptr[-1] != len(self.bonds)):
            raise ValueError("inconsistent packed graph dimensions")

    def read(self, graph_id):
        if not 0 <= graph_id < len(self.node_ptr) - 1:
            raise ValueError(f"graph ID outside archive: {graph_id}")
        n0, n1 = self.node_ptr[graph_id:graph_id + 2]
        e0, e1 = self.edge_ptr[graph_id:graph_id + 2]
        atoms = self.atoms[n0:n1].tolist()
        neighbors = [[] for _ in atoms]
        # The archive already stores both directions with graph-local endpoints.
        for (u, v), bond in zip(self.edges[:, e0:e1].T.tolist(), self.bonds[e0:e1].tolist(), strict=True):
            neighbors[u].append((bond, v))
        return atoms, neighbors


def assign_colors(signatures, table, learn):
    # Distinct novel colors at every round preserve exact within-graph counts.
    # A negative color cannot match a signature fitted on source training graphs.
    novel = {}
    colors = []
    for signature in signatures:
        color = table.get(signature)
        if color is None:
            if learn:
                color = table[signature] = len(table)
            else:
                color = novel.setdefault(signature, -1 - len(novel))
        colors.append(color)
    return colors


def refine(colors, neighbors):
    for center, adjacent in zip(colors, neighbors, strict=True):
        pairs = sorted((bond, colors[v]) for bond, v in adjacent)
        yield (center, *chain.from_iterable(pairs))


def collect(graphs, ids, tables, *, learn):
    """Build one source-projected sparse block and one full norm per WL round."""
    indices = [array("i") for _ in tables]
    values = [array("i") for _ in tables]
    pointers = [[0] for _ in tables]
    squared_norms = np.zeros((len(ids), len(tables)), dtype=np.float64)
    for row, graph_id in enumerate(ids):
        atoms, neighbors = graphs.read(graph_id)
        colors = atoms
        for level, table in enumerate(tables):
            signatures = atoms if level == 0 else refine(colors, neighbors)
            colors = assign_colors(signatures, table, learn)
            counts = Counter(colors)
            squared_norms[row, level] = sum(n * n for n in counts.values())
            for color, n in counts.items():
                if color >= 0:
                    indices[level].append(color)
                    values[level].append(n)
            pointers[level].append(len(values[level]))
    blocks = []
    for cols, vals, ptr, table in zip(indices, values, pointers, tables, strict=True):
        block = csr_matrix((vals, cols, ptr), shape=(len(ids), len(table)), dtype=np.float64)
        block.sort_indices()
        blocks.append(block)
    return blocks, squared_norms


def matrix(collected, height, normalization):
    blocks, squared_norms = collected
    x = hstack(blocks[:height + 1], format="csr")
    if normalization == "l2":
        norms = np.sqrt(squared_norms[:, :height + 1].sum(axis=1))
        inv = np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)
        x.data *= np.repeat(inv, np.diff(x.indptr))
    return x


def select(train, val, ytrain, yval):
    best_order = None
    for height in HEIGHTS:
        for norm in NORMALIZATIONS:
            xtrain = matrix(train, height, norm)
            xval = matrix(val, height, norm)
            for c in C_VALUES:
                svm = LinearSVC(C=c, penalty="l2", loss="squared_hinge", dual=False,
                                class_weight=None, tol=1e-4, max_iter=10000, random_state=3405)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    svm.fit(xtrain, ytrain)
                margins = svm.decision_function(xval)
                auc = float(roc_auc_score(yval, margins))
                print(f"WL h={height} C={c:g} norm={norm} source_val_roc_auc={auc:.9f}", flush=True)
                # Source ROC-AUC, then smaller height, smaller C, and L2 first.
                order = (-auc, height, c, NORMALIZATIONS.index(norm))
                if best_order is None or order < best_order:
                    best_order = order
                    best = (svm, dict(height=height, C=c, normalization=norm), auc, margins)
    return best


def run(root):
    data = root / "data"
    roles = json.loads((data / "roles.json").read_text(encoding="utf-8"))
    labels = json.loads((data / "source_labels.json").read_text(encoding="utf-8"))
    train_ids, val_ids = roles["train"], roles["val"]
    source = train_ids + val_ids
    if set(labels) != {str(i) for i in source}:
        raise ValueError("Expected only the source label capability")
    if len(set(source)) != len(source) or any(set(source).intersection(roles[role])
            for role in ("H0_A", "H0_H", "H3_A", "H3_H")):
        raise ValueError("duplicate source IDs or source/target overlap")
    ytrain = np.asarray([labels[str(i)] for i in train_ids])
    yval = np.asarray([labels[str(i)] for i in val_ids])
    if set(ytrain) != {0, 1} or set(yval) != {0, 1}:
        raise ValueError("source train and validation each require both binary classes")
    with np.load(data / "graphs.npz", allow_pickle=False) as archive:
        graphs = Graphs(archive)
    tables = [{} for _ in range(max(HEIGHTS) + 1)]
    train = collect(graphs, train_ids, tables, learn=True)
    val = collect(graphs, val_ids, tables, learn=False)
    with threadpool_limits(limits=1):
        svm, params, auc, val_margins = select(train, val, ytrain, yval)
    scores = {"val": dict(ids=val_ids, score=val_margins.tolist())}
    height = params["height"]
    for role in ("H0_H", "H3_H"):
        ids = roles[role]
        heldout = collect(graphs, ids, tables[:height + 1], learn=False)
        margins = svm.decision_function(matrix(heldout, height, params["normalization"]))
        scores[role] = dict(ids=ids, score=margins.tolist())
    result = dict(model="wl", validation_roc_auc=auc, selected_params=params, scores=scores)
    out = root / "models" / "wl" / "predictions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=out.parent, encoding="utf-8", delete=False) as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    Path(stream.name).replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run(parser.parse_args().run)
