"""V11 graph inputs. The caller installs role-specific Landlock before I/O."""

import gzip
import hashlib
import io
import os
from pathlib import Path
import stat

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular(path):
    path = Path(path).absolute()
    require(
        path.resolve(strict=True) == path and stat.S_ISREG(path.stat().st_mode), "regular file required"
    )
    return path.open("rb", buffering=0)


def verified(path, digest):
    with regular(path) as handle:
        data = handle.read()
    require(hashlib.sha256(data).hexdigest() == digest, f"SHA256 mismatch {Path(path).name}")
    return data


def dataset(cfg):
    name = cfg["dataset"]
    require(name in ("Mutagenicity", "PROTEINS", "NCI1", "molhiv") and cfg["K"] == 0, "dataset or K")
    return name


def check_domain(domain):
    require(type(domain) is int and domain in range(4), "invalid domain")


def index_files(cfg, repo):
    return [Path(repo) / f"data/idx_{dataset(cfg)}_{d}.npy" for d in range(4)]


def domain_ids(cfg, repo, domain, smoke=False):
    check_domain(domain)
    if smoke:
        return np.arange(8, dtype=np.int64) + 8 * domain
    counts = cfg["domain_counts"]
    require(len(counts) == 4 and min(counts) > 0, "domain sizes")
    rosters = []
    for path, n in zip(index_files(cfg, repo), counts):
        raw = verified(path, cfg["pins"][path.relative_to(repo).as_posix()])
        ids = np.load(io.BytesIO(raw), allow_pickle=False)
        require(ids.shape == (n,) and ids.dtype.kind in "iu", "index shape or dtype")
        rosters.append(ids.astype(np.int64))
    require(np.array_equal(np.sort(np.concatenate(rosters)), np.arange(sum(counts))), "index coverage")
    return rosters[domain]


def raw_files(cfg, raw_root):
    name = dataset(cfg)
    if name == "molhiv":
        fields = ("edge", "edge-feat", "node-feat", "num-edge-list", "num-node-list")
        names = [f"{f}.csv.gz" for f in fields]
    else:
        fields = ["A", "graph_indicator", "node_labels"]
        if name == "Mutagenicity":
            fields.append("edge_labels")
        if name == "PROTEINS":
            fields.append("node_attributes")
        names = [f"{name}_{f}.txt" for f in fields]
    require(set(names) == set(cfg["raw_sha256"]), "unexpected raw fields")
    return [Path(raw_root) / file for file in names]


def _table(data, columns, continuous=False):
    # Reject fractional fields, including integer-looking floats parsed by loadtxt.
    if not continuous and data.translate(None, b"0123456789, \t\r\n"):
        raise ValueError("non-integer field")
    if not data:
        return np.empty((0, columns), dtype=np.float64 if continuous else np.int64)
    values = np.loadtxt(
        io.BytesIO(data),
        dtype=np.float64 if continuous else np.int64,
        delimiter=",",
        comments=None,
        ndmin=2,
    )
    require(values.shape[1] == columns and np.isfinite(values).all(), "field shape or nonfinite")
    return values


def _tu_edges(edges, attr):
    u, v = edges.T
    require(np.all(u != v), "self-loop")
    keys = (np.maximum(u, v), np.minimum(u, v), u > v)
    order = np.lexsort(keys if attr is None else (attr[:, 0], *keys))
    edges = edges[order]
    mid = len(edges) // 2
    require(np.array_equal(edges[:mid], edges[mid:, ::-1]), "unpaired edges")
    if attr is not None:
        attr = attr[order]
        require(np.array_equal(attr[:mid], attr[mid:]), "unpaired attributes")
    return edges.T.copy(), attr


def _tu(cfg, data):
    def field(key, columns=1, continuous=False):
        return _table(data[f"{cfg['dataset']}_{key}.txt"], columns, continuous)

    count = sum(cfg["domain_counts"])
    ind = field("graph_indicator")[:, 0] - 1
    require(np.array_equal(np.unique(ind), np.arange(count)) and (np.diff(ind) >= 0).all(), "node groups")
    offsets = np.r_[0, np.bincount(ind).cumsum()]
    x = field("node_labels")
    require(len(x) == len(ind) and np.isin(x, cfg["node_categories"]).all(), "node categories")
    x -= min(cfg["node_categories"])
    cont = None
    if cfg["dataset"] == "PROTEINS":
        cont = field("node_attributes", continuous=True)
        require(len(cont) == len(ind), "attribute count")
    edges = field("A", 2) - 1
    require(np.all((edges >= 0) & (edges < len(x))), "endpoint bounds")
    group = ind[edges[:, 0]]
    require(np.array_equal(group, ind[edges[:, 1]]), "cross-graph edge")
    attr = None
    if cfg["dataset"] == "Mutagenicity":
        attr = field("edge_labels")
        require(
            len(attr) == len(group) and np.isin(attr, cfg["edge_categories"][0]).all(), "bond categories"
        )
    order = np.argsort(group, kind="stable")
    for j, ix in enumerate(np.split(order, np.bincount(group, minlength=count).cumsum()[:-1])):
        lo, hi = offsets[j : j + 2]
        edge_index, bond = _tu_edges(edges[ix] - lo, None if attr is None else attr[ix])
        yield dict(
            id=j,
            x=x[lo:hi].copy(),
            continuous=None if cont is None else cont[lo:hi].copy(),
            edge_index=edge_index,
            edge_attr=bond,
        )


def _mol(cfg, data):
    def field(key, columns=1):
        return _table(gzip.decompress(data[f"{key}.csv.gz"]), columns)

    count = sum(cfg["domain_counts"])
    nodes = field("num-node-list")[:, 0]
    bonds = field("num-edge-list")[:, 0]
    require(len(nodes) == len(bonds) == count and np.all(nodes > 0) and np.all(bonds >= 0), "counts")
    x = field("node-feat", 9)
    edges = field("edge", 2)
    attr = field("edge-feat", 3)
    require(sum(map(int, nodes)) == len(x) and sum(map(int, bonds)) == len(edges) == len(attr), "totals")
    for values, caps in ((x, cfg["node_cardinalities"]), (attr, cfg["edge_cardinalities"])):
        require(np.all((values >= 0) & (values < caps)), "categorical bounds")
    i = k = 0
    for j, (n, m) in enumerate(zip(nodes, bonds)):
        e = edges[k : k + m]
        a = attr[k : k + m]
        require(np.all(e < n) and np.all(e >= 0) and np.all(e[:, 0] != e[:, 1]), "local endpoints")
        require(len({tuple(sorted(pair)) for pair in e.tolist()}) == m, "duplicate bond")
        yield dict(
            id=j,
            x=x[i : i + n].copy(),
            continuous=None,
            edge_index=np.vstack((e, e[:, ::-1])).T.copy(),
            edge_attr=np.vstack((a, a)),
        )
        i += n
        k += m


def load_graphs(cfg, raw_root):
    data = {p.name: verified(p, cfg["raw_sha256"][p.name]) for p in raw_files(cfg, raw_root)}
    return list((_mol if cfg["dataset"] == "molhiv" else _tu)(cfg, data))


def fixture(cfg, domain, n=8):
    check_domain(domain)
    name = dataset(cfg)
    rng = np.random.default_rng([81011, cfg["dataset_code"], domain])
    nodes = cfg["node_cardinalities"] if name == "molhiv" else [len(cfg["node_categories"])]
    bonds = cfg["edge_cardinalities"] if name == "molhiv" else list(map(len, cfg["edge_categories"]))
    result = []
    for i in range(n):
        size = 3 + (i + domain) % 5
        x = rng.integers(nodes, size=(size, len(nodes)), dtype=np.int64)
        cont = rng.normal(domain, 1, (size, 1)) if name == "PROTEINS" else None
        pairs = [(u, u + 1) for u in range(size - 1)]
        if i % 2:
            pairs.append((0, size - 1))
        edges = np.asarray(sorted(pairs), dtype=np.int64)
        attr = rng.integers(bonds, size=(len(edges), len(bonds)), dtype=np.int64) if bonds else None
        result.append(
            dict(
                id=domain * n + i,
                x=x,
                continuous=cont,
                edge_index=np.vstack((edges, edges[:, ::-1])).T.copy(),
                edge_attr=None if attr is None else np.vstack((attr, attr)),
            )
        )
    return result


def label_path(cfg, raw_root):
    name = dataset(cfg)
    return Path(raw_root) / ("graph-label.csv.gz" if name == "molhiv" else f"{name}_graph_labels.txt")


def source_labels(cfg, repo, raw_root, domain):
    """Only the authorized TU preparation process may use this function."""
    require(dataset(cfg) != "molhiv", "compressed labels require trusted service")
    ids = domain_ids(cfg, repo, domain)
    codes = {f"{c}\n".encode(): i for i, c in enumerate(cfg["graph_classes"])}
    with regular(label_path(cfg, raw_root)) as handle:
        fd = handle.fileno()
        require(os.fstat(fd).st_size == 2 * sum(cfg["domain_counts"]), "TU record size")
        rows = [os.pread(fd, 2, 2 * int(j)) for j in ids]
    require(all(row in codes for row in rows), "TU class encoding")
    return np.array([codes[row] for row in rows], dtype=np.int64)


def strong_state(cfg, repo, source, seed):
    from history11 import strong_state as extract

    return extract(cfg, repo, source, seed)
