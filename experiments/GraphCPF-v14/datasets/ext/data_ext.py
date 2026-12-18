"""V14 unlabeled TU inputs. Source normalization belongs exclusively to the host."""
import io
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.data14 import CFG, ROOT, REPO, checked, layout, publish, require, sha, split
from src.v14_core import features as phi

ID = os.environ["GRAPHCPF_DATASET"]
require(ID in ("NCI1", "PROTEINS"), "dataset")
REG = ROOT / "datasets" / ID
PLAN = json.loads((REG / "plan.json").read_text())
require(PLAN["dataset"] == ID, "plan")
RAW = Path(os.getenv(PLAN["raw_root_env"], PLAN["raw_root_default_note"]))
IDX = [REPO / f"data/idx_{ID}_{s}.npy" for s in range(4)]
WIDTH = len(PLAN["node_categories"])


def indices():
    ids = [
        np.load(io.BytesIO(checked(p, PLAN["pins"][str(p.relative_to(REPO))])))
        for p in IDX
    ]
    require(
        list(map(len, ids)) == PLAN["domain_counts"]
        and np.array_equal(
            np.sort(np.concatenate(ids)), np.arange(sum(PLAN["domain_counts"]))
        ),
        "coverage",
    )
    return ids


def raw_paths(track):
    require(track == "S", "track")
    fields = ["A", "graph_indicator", "node_labels"]
    if ID == "PROTEINS":
        fields.append("node_attributes")
    return [RAW / f"{ID}_{field}.txt" for field in fields]


def graphs(track):
    data = {
        p.stem[len(ID)+1:]: np.loadtxt(
            io.BytesIO(checked(p, PLAN["raw_sha256"][p.name])),
            dtype=float if p.stem.endswith("_attributes") else np.int64,
            delimiter=",",
        )
        for p in raw_paths(track)
    }
    g = data["graph_indicator"] - 1
    x = data["node_labels"] - min(PLAN["node_categories"])
    z = data.get("node_attributes")
    if z is not None:
        require(z.shape == g.shape and np.isfinite(z).all(), "continuous")
    u, v = (data["A"] - 1).T
    require(
        x.shape == g.shape and g.ndim == 1
        and np.all(np.diff(g) >= 0)
        and np.array_equal(np.unique(g), np.arange(sum(PLAN["domain_counts"])))
        and x.min() >= 0 and x.max() < WIDTH,
        "TU vocabulary",
    )
    require(
        min(u.min(), v.min()) >= 0 and max(u.max(), v.max()) < len(g)
        and np.all(u != v) and np.all(g[u] == g[v]), "invalid edge",
    )
    # V12 canonical order, including multiplicity and the reverse half.
    order = np.lexsort((np.maximum(u, v), np.minimum(u, v), u > v, g[u]))
    bounds = np.searchsorted(g, np.arange(g[-1] + 2))
    offsets = np.searchsorted(g[u[order]], np.arange(g[-1] + 2))
    result = []
    for i, start in enumerate(bounds[:-1]):
        ix = order[offsets[i] : offsets[i + 1]]
        a, b = np.split(ix, 2)
        require(np.array_equal(u[a], v[b]) and np.array_equal(v[a], u[b]), "reverse")
        result.append(
            dict(
                x=x[start : bounds[i + 1], None],
                edge_index=np.stack([u[ix], v[ix]]) - start,
                edge_attr=None,
                continuous=None if z is None else z[start : bounds[i + 1], None],
            )
        )
    return result


def describe(graph):
    x = graph["x"][:, 0]
    n = len(x)
    u, v = graph["edge_index"]
    m = len(u) // 2
    adj = np.zeros((n, n))
    adj[u, v] = 1
    k = connected_components(csr_matrix(adj), directed=False, return_labels=False)
    c = np.sqrt(np.bincount(x, minlength=WIDTH) / n)
    attributes = np.eye(WIDTH)[x]
    if graph["continuous"] is not None:
        value = np.tanh(np.log1p(np.maximum(0, graph["continuous"])) / 3)
        c = np.r_[c, value.mean(), value.std()]
        attributes = np.column_stack((attributes, value))
    deg = np.minimum(np.bincount(u, minlength=n), 5)
    d = np.r_[
        np.sqrt(np.bincount(deg, minlength=6) / n), k / n, (m - n + k) / max(m, 1)
    ]
    return c, d, m, *layout(adj, attributes)


def cache(track, folder=None):
    gs = graphs(track)
    splits = {}
    for s, ids in enumerate(indices()):
        group = [gs[i] for i in ids]
        m = np.array([g["edge_index"].shape[1] // 2 for g in group])
        require(np.median(m) == PLAN["edge_medians"][s], "domain")
        parts = split(ids, m)
        splits[s] = {"": ids, **{"_" + k: ids[ix] for k, ix in parts.items()}}
        if folder is None:
            continue
        fields = dict(
            zip(("C", "D", "m", "A1", "A2"), map(np.stack, zip(*map(describe, group))))
        )
        fields.update(ids=ids, graphs=np.array(group, dtype=object))
        for part, ix in [
            ("", np.arange(len(ids))),
            *(("_" + k, v) for k, v in parts.items()),
        ]:
            b = io.BytesIO()
            np.savez(b, **{k: v[ix] for k, v in fields.items()})
            publish(folder / f"domain_{s}{part}.npz", b.getvalue())
    return splits
