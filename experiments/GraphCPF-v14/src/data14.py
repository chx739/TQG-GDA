"""Pinned TU inputs, canonical multigraphs and V14 descriptor caches."""

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import rankdata


def layout(adjacency, attributes):
    """Unweighted distances on a symmetric adjacency. No graph labels."""
    x = np.asarray(attributes, dtype=float)
    n, p = x.shape
    if n < 2:
        return np.zeros((2, p * (p + 1) // 2))
    i, j = np.triu_indices(n, 1)
    dist = shortest_path(csr_matrix(adjacency), directed=False, unweighted=True)
    r = (rankdata(dist[i, j], method="average") - 0.5) / len(i)
    out = []
    for v in [1 - 2 * r, 6 * r * (1 - r) - 1]:
        h = np.zeros((n, n))
        h[i, j] = h[j, i] = v - v.mean()
        out.append((x.T @ (h @ x))[np.triu_indices(p)] / (n * (n - 1)))
    return np.stack(out)


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PLAN = json.loads((ROOT / "datasets/Mutagenicity/plan.json").read_text())
CFG = json.loads((ROOT / "configs/plan.json").read_text())
RAW = Path(os.getenv("GRAPHCPF_MUTAGENICITY_RAW", PLAN["raw_root_default_note"]))
LABEL = RAW / "Mutagenicity_graph_labels.txt"
IDX = [REPO / f"data/idx_Mutagenicity_{s}.npy" for s in range(4)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(path, digest):
    b = path.read_bytes()
    require(sha(b) == digest, path)
    return b


def publish(path, b):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.link(f.name, path)
    os.unlink(f.name)
    d = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)
    return sha(b)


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
    return [
        RAW / k for k in PLAN["raw_sha256"] if track == "S" or "edge_labels" not in k
    ]


def graphs(track):
    data = {
        p.stem[13:]: np.loadtxt(
            io.BytesIO(checked(p, PLAN["raw_sha256"][p.name])),
            dtype=np.int64,
            delimiter=",",
        )
        for p in raw_paths(track)
    }
    g = data["graph_indicator"] - 1
    x = data["node_labels"]
    u, v = (data["A"] - 1).T
    a = data.get("edge_labels", np.zeros_like(u))
    require(
        len(g) == len(x)
        and len(a) == len(u)
        and np.all(np.diff(g) >= 0)
        and np.array_equal(np.unique(g), np.arange(sum(PLAN["domain_counts"])))
        and x.min() >= 0
        and x.max() < 14
        and a.min() >= 0
        and a.max() < 3,
        "TU vocabulary",
    )
    require(
        min(u.min(), v.min()) >= 0 and np.all(u != v) and np.all(g[u] == g[v]),
        "invalid edge",
    )
    order = np.lexsort((a, v, u, u > v, g[u]))
    rev = np.lexsort((a, u, v, v > u, g[v]))
    require(
        np.array_equal(u[order], v[rev])
        and np.array_equal(v[order], u[rev])
        and np.array_equal(a[order], a[rev]),
        "reverse edges",
    )
    bounds = np.searchsorted(g, np.arange(g[-1] + 2))
    offsets = np.searchsorted(g[u[order]], np.arange(g[-1] + 2))
    result = []
    for i, start in enumerate(bounds[:-1]):
        ix = order[offsets[i] : offsets[i + 1]]
        result.append(
            dict(
                x=x[start : bounds[i + 1], None],
                edge_index=np.stack([u[ix], v[ix]]) - start,
                edge_attr=a[ix, None] if track == "S" else None,
                continuous=None,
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
    c = np.sqrt(np.bincount(x, minlength=14) / n)
    if graph["edge_attr"] is not None:
        c = np.r_[
            c,
            np.sqrt(np.bincount(graph["edge_attr"][:, 0], minlength=3) / max(2 * m, 1)),
        ]
    deg = np.minimum(np.bincount(u, minlength=n), 5)
    d = np.r_[
        np.sqrt(np.bincount(deg, minlength=6) / n), k / n, (m - n + k) / max(m, 1)
    ]
    return c, d, m, *layout(adj, np.eye(14)[x])


def split(ids, m):
    ix = np.lexsort((ids, m))
    k = len(ix) // 8
    return dict(
        H=np.sort(ix[k : len(ix) - k]),
        Vlow=np.sort(ix[:k]),
        Vhigh=np.sort(ix[len(ix) - k :]),
    )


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
