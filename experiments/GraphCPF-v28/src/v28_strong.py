"""V28 API for the independently trained V19 source_ce comparison.

The trusted splitter only materializes the registered, unlabeled TU fields.
No learned transform or model import is needed at this boundary.
"""
import hashlib
import io
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def split_graphs(reg, index):
    """Return index-ordered JSON rows per domain, without any fitted vocabulary.

    gid is the zero-based TU graph number, nodes are raw integer type IDs,
    edges are local [u,v] pairs in TU file order (both orientations), types
    are edge-aligned integer IDs or None, attr is one float per node or None.
    """
    spec = reg['inputs']
    root, name, count = Path(spec['raw_root']), spec['tu_dataset'], spec['graphs']
    required = ('graph_indicator', 'node_labels', 'A')
    optional = ('node_attributes', 'edge_labels')
    names = {k: f'{name}_{k}.txt' for k in required + optional}
    pins = reg['v19_raw_sha256']
    require(set(spec['raw_sha256']) == {names[k] for k in required}
            and spec['node_type_field'] == names['node_labels']
            and all(pins.get(f) == h for f, h in spec['raw_sha256'].items()),
            'V19 shared TU schema')
    extras = set(reg['v19_only_extra_inputs'])
    require(extras <= {names[k] for k in optional}
            and set(pins) == set(spec['raw_sha256']) | extras, 'V19 optional TU schema')
    require(sorted(i for group in index.values() for i in group) == list(range(count)),
            'V19 partition coverage')
    files = {k: f for k, f in names.items() if f in pins}

    def column(key, dtype=np.int64):
        filename = files[key]
        raw = (root / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pins[filename], f'V19 raw pin {filename}')
        return np.loadtxt(io.BytesIO(raw), dtype=dtype, delimiter=',', ndmin=1)

    indicator = column('graph_indicator') - 1
    x = column('node_labels')
    a = column('node_attributes', np.float64) if 'node_attributes' in files else None
    edges = column('A') - 1
    e = column('edge_labels') if 'edge_labels' in files else None
    require(indicator.ndim == 1 and x.shape == indicator.shape and indicator[0] == 0
            and indicator[-1] == count - 1 and np.isin(np.diff(indicator), (0, 1)).all(),
            'bad node identity/order')
    require(a is None or (a.shape == x.shape and np.isfinite(a).all()), 'bad node attributes')
    require(edges.ndim == 2 and edges.shape[1] == 2 and edges.min() >= 0
            and edges.max() < x.size, 'bad edges')
    require(e is None or e.shape == (len(edges),), 'bad edge types')
    u, v = edges.T
    require(np.all(u != v) and np.array_equal(indicator[u], indicator[v]), 'invalid endpoint')
    starts = np.r_[0, np.flatnonzero(np.diff(indicator)) + 1, x.size]
    records = [dict(gid=i, nodes=x[l:r].tolist(), edges=[], types=None if e is None else [],
                    attr=None if a is None else a[l:r].tolist())
               for i, (l, r) in enumerate(zip(starts, starts[1:]))]
    ids = indicator[u]
    local_edges = edges - starts[ids, None]
    for j, (i, pair) in enumerate(zip(ids.tolist(), local_edges.tolist())):
        records[i]['edges'].append(pair)
        if e is not None:
            records[i]['types'].append(int(e[j]))
    for graph in records:
        pairs = {(u, v): None if graph['types'] is None else graph['types'][j]
                 for j, (u, v) in enumerate(graph['edges'])}
        require(len(pairs) == len(graph['edges'])
                and all((v, u) in pairs and pairs[v, u] == t for (u, v), t in pairs.items()),
                'TU input must be simple and symmetric')
    return {domain: [records[i] for i in ids] for domain, ids in index.items()}


def fit(graphs, y, seed, device):
    """Return (inference model, private training ledger) for one source and seed."""
    from strong_fit import train
    return train(graphs, y, seed, device)


def predict(model, graphs, device):
    """Apply the four frozen fold heads to a single unlabeled target in input order."""
    from strong_fit import infer
    return infer(model, graphs, device)
