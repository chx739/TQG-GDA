"""Trusted identity split. Records contain only verbatim TU fields and local endpoints."""
from dataclasses import asdict, dataclass
import io

import numpy as np

from config import ADAPTERS, COUNTS, PREFIX, require
from storage import sha

PINS = {name: value for ds in ADAPTERS.values() for name, value in ds['raw'].items()}
PINS.update({name: value for ds in ADAPTERS.values() for shift in ds['shifts'].values()
             for name, value in shift['index'].items()})
SUFFIX = ('graph_indicator', 'node_labels', 'A', 'edge_labels', 'node_attributes')


@dataclass
class Raw:
    gid: int
    nodes: list[int]
    edges: list[list[int]]
    types: list[int] | None
    attr: list[float] | None


def label_path(plan, unit):
    ds, _ = unit.split('_')
    return plan.data / ds / f'{ds}_graph_labels.txt'


def paths(plan, unit):
    ds, shift = unit.split('_')
    files = {k: plan.data / ds / f'{ds}_{k}.txt' for k in SUFFIX}
    for key, path in list(files.items()):
        if path.name not in PINS:
            require(key in SUFFIX[3:] and not path.exists(), f'unregistered input {path}')
            del files[key]
    for i in range(4):
        files[i] = plan.repo / 'data' / f'{PREFIX[shift]}_{ds}_{i}.npy'
    for path in files.values():
        require(path == path.resolve(strict=True) and path.is_file(), f'bad input {path}')
    return files


def pinned(path):
    raw = path.read_bytes()
    require(sha(raw) == PINS[path.name], f'input digest mismatch {path}')
    return io.BytesIO(raw)


def indices(files, ds):
    groups = [np.load(pinned(files[i]), allow_pickle=False) for i in range(4)]
    require(all(a.ndim == 1 and a.dtype.kind in 'iu' and a.size for a in groups), 'bad index')
    require(np.array_equal(np.sort(np.concatenate(groups)), np.arange(COUNTS[ds])), 'bad partition')
    return [a.tolist() for a in groups]


def parse(files, ds):
    def column(name, dtype=np.int64):
        return np.loadtxt(pinned(files[name]), dtype=dtype, delimiter=',', ndmin=1)

    indicator = column('graph_indicator') - 1
    x = column('node_labels')
    a = column('node_attributes', np.float64) if 'node_attributes' in files else None
    edges = column('A') - 1
    e = column('edge_labels') if 'edge_labels' in files else None
    require(indicator.ndim == 1 and x.shape == indicator.shape and indicator[0] == 0
            and indicator[-1] == COUNTS[ds] - 1 and np.isin(np.diff(indicator), (0, 1)).all(),
            'bad node identity/order')
    require(a is None or (a.shape == x.shape and np.isfinite(a).all()), 'bad node attributes')
    require(edges.ndim == 2 and edges.shape[1] == 2 and edges.min() >= 0
            and edges.max() < x.size, 'bad edges')
    require(e is None or e.shape == (len(edges),), 'bad edge types')
    u, v = edges.T
    require(np.all(u != v) and np.array_equal(indicator[u], indicator[v]), 'invalid endpoint')
    starts = np.r_[0, np.flatnonzero(np.diff(indicator)) + 1, x.size]
    records = [Raw(i, x[l:r].tolist(), [], None if e is None else [],
                   None if a is None else a[l:r].tolist())
               for i, (l, r) in enumerate(zip(starts, starts[1:]))]
    ids = indicator[u]
    local_edges = edges - starts[ids, None]
    for j, (i, pair) in enumerate(zip(ids.tolist(), local_edges.tolist())):
        records[i].edges.append(pair)
        if e is not None:
            records[i].types.append(int(e[j]))
    for graph in records:
        pairs = {(u, v): None if graph.types is None else graph.types[j]
                 for j, (u, v) in enumerate(graph.edges)}
        require(len(pairs) == len(graph.edges)
                and all((v, u) in pairs and pairs[v, u] == t for (u, v), t in pairs.items()),
                'TU input must be simple and symmetric')
    return records


def split(records, group):
    require(all(records[i].gid == i for i in group), 'graph order')
    return [asdict(records[i]) for i in group]
