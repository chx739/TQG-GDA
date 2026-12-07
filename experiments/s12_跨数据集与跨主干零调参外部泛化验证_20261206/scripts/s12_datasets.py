"""SHA-256 verified dataset preparation with strict physical isolation of S, A, and H labels."""
from __future__ import annotations

import gzip
from itertools import chain
from io import BytesIO
import json
from pathlib import Path
import warnings
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from s12_io import (
    DATA_DIR,
    DATASETS_DIR,
    S6_DATA,
    check_pin,
    digest_file,
    load_json,
    read_pinned,
    rng_for,
    save_json,
    save_npz,
)


ATOM_DIMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
BOND_DIMS = (5, 6, 2)


def _read_columns(source, width: int, *, delimiter=None, dtype=np.int64) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='loadtxt: input contained no data')
        rows = np.loadtxt(source, delimiter=delimiter, dtype=dtype, ndmin=2)
    if not len(rows):
        return np.empty((0, width), dtype=dtype)
    if rows.shape[1] != width:
        raise ValueError(f'Expected {width} columns in {source}')
    return rows


def _tu_columns(folder, member: str, width: int, *, delimiter=None) -> np.ndarray:
    with (folder / member).open('r', encoding='utf-8') as f:
        return _read_columns(f, width, delimiter=delimiter)


def _ogb_columns(folder, member: str, width: int, *, dtype=np.int64) -> np.ndarray:
    with (folder / member).open('rb') as compressed, gzip.open(compressed, 'rt') as f:
        return _read_columns(f, width, delimiter=',', dtype=dtype)


def _load_tu_graph_pack(name: str, folder: Path | ZipPath):
    """Read TU graph structure from an extracted folder or an archive member path."""
    gi = _tu_columns(folder, f'{name}_graph_indicator.txt', 1)[:, 0]
    if not len(gi) or gi.min() != 1:
        raise ValueError(f'{name}: expected nonempty 1-indexed graph_indicator')
    n_graphs = int(gi.max())
    if n_graphs > len(gi):
        raise ValueError(f'{name}: invalid graph_indicator')
    node_counts = np.bincount(gi, minlength=n_graphs + 1)[1:]
    if np.any(node_counts == 0):
        raise ValueError(f'{name}: graph_indicator contains missing graph IDs')
    # Ensure nodes are contiguous by graph or remap deterministically
    order = np.argsort(gi, kind='mergesort')
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order), dtype=np.int64)

    nl = _tu_columns(folder, f'{name}_node_labels.txt', 1)[:, 0]
    if len(nl) != len(gi):
        raise ValueError(f'{name}: node_labels length mismatch')
    nl_sorted = nl[order].astype(np.int64)
    node_ptr = np.r_[0, np.cumsum(node_counts, dtype=np.int64)]

    raw_edges = _tu_columns(folder, f'{name}_A.txt', 2, delimiter=',')
    if np.any((raw_edges < 1) | (raw_edges > len(gi))):
        raise ValueError(f'{name}: edge endpoint outside node roster')
    # 1-indexed global node IDs -> sorted global indices
    u_g = inv_order[raw_edges[:, 0] - 1]
    v_g = inv_order[raw_edges[:, 1] - 1]
    g_u = gi[order[u_g]] - 1
    g_v = gi[order[v_g]] - 1
    if not np.array_equal(g_u, g_v):
        raise ValueError(f'{name}: cross-graph edge detected')
    # Remove self-loops and deduplicate directed edges per graph while ensuring undirected symmetry
    mask = u_g != v_g
    u_g, v_g, g_u = u_g[mask], v_g[mask], g_u[mask]
    u_loc = u_g - node_ptr[g_u]
    v_loc = v_g - node_ptr[g_u]
    lo = np.minimum(u_loc, v_loc)
    hi = np.maximum(u_loc, v_loc)
    # Deduplicate undirected pairs per graph
    max_n = int(node_counts.max()) + 1
    keys = g_u * (max_n * max_n) + lo * max_n + hi
    _, uniq_idx = np.unique(keys, return_index=True)
    uniq_idx.sort()
    g_e = g_u[uniq_idx]
    lo_e = lo[uniq_idx]
    hi_e = hi[uniq_idx]
    # Sort by graph then (lo, hi), then expand both directions
    sort_e = np.lexsort((hi_e, lo_e, g_e))
    g_e, lo_e, hi_e = g_e[sort_e], lo_e[sort_e], hi_e[sort_e]
    undir_counts = np.bincount(g_e, minlength=n_graphs).astype(np.int64)
    edge_ptr = np.r_[0, np.cumsum(2 * undir_counts, dtype=np.int64)]

    # Interleave both directions per graph
    src = np.empty(2 * len(g_e), dtype=np.int64)
    dst = np.empty(2 * len(g_e), dtype=np.int64)
    src[0::2] = lo_e
    dst[0::2] = hi_e
    src[1::2] = hi_e
    dst[1::2] = lo_e
    edge_index = np.vstack((src, dst))
    edge_attr = np.zeros((edge_index.shape[1], 1), dtype=np.int64)

    return dict(
        x=nl_sorted[:, None],
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_ptr=node_ptr,
        edge_ptr=edge_ptr,
        sizes=node_counts.astype(np.int64),
        is_ogb=np.asarray(False),
    )


def _validate_ogb_graph_pack(x, edges, attr, node_ptr, edge_ptr, source):
    if (node_ptr.ndim != 1 or len(node_ptr) < 2 or node_ptr.shape != edge_ptr.shape
            or node_ptr[0] != 0 or edge_ptr[0] != 0
            or np.any(np.diff(node_ptr) < 1) or np.any(np.diff(edge_ptr) < 0)
            or x.shape != (node_ptr[-1], len(ATOM_DIMS))
            or edges.shape != (2, edge_ptr[-1]) or attr.shape != (edge_ptr[-1], len(BOND_DIMS))
            or any(not np.issubdtype(a.dtype, np.integer) for a in (x, edges, attr, node_ptr, edge_ptr))):
        raise ValueError(f'Invalid OGB counts or feature widths in {source}')
    if np.any((x < 0) | (x >= ATOM_DIMS)) or np.any((attr < 0) | (attr >= BOND_DIMS)):
        raise ValueError(f'Invalid OGB feature category in {source}')
    limit = np.repeat(np.diff(node_ptr), np.diff(edge_ptr))
    if np.any((edges < 0) | (edges >= limit)) or np.any(edges[0] == edges[1]):
        raise ValueError(f'Invalid graph-local bond endpoint in {source}')


def _load_ogb_csv_pack(raw_dir: Path | ZipPath):
    """Read OGB graph structure without opening the graph label member."""
    nodes = _ogb_columns(raw_dir, 'num-node-list.csv.gz', 1)[:, 0]
    bonds = _ogb_columns(raw_dir, 'num-edge-list.csv.gz', 1)[:, 0]
    x = _ogb_columns(raw_dir, 'node-feat.csv.gz', len(ATOM_DIMS))
    attr = _ogb_columns(raw_dir, 'edge-feat.csv.gz', len(BOND_DIMS))
    edge = _ogb_columns(raw_dir, 'edge.csv.gz', 2)
    node_ptr = np.r_[0, np.cumsum(nodes)]
    raw_ptr = np.r_[0, np.cumsum(bonds)]
    _validate_ogb_graph_pack(x, edge.T, attr, node_ptr, raw_ptr, raw_dir)

    edges, features, edge_ptr = [], [], [0]
    for lo, hi in zip(raw_ptr[:-1], raw_ptr[1:], strict=True):
        directions = {tuple(uv): j for j, uv in enumerate(edge[lo:hi], start=lo)}
        if len(directions) != hi - lo:
            raise ValueError(f'Duplicate directed OGB bond in {raw_dir}')
        for (u, v), j in directions.items():
            edges.append((u, v))
            features.append(attr[j])
            reverse = directions.get((v, u))
            if reverse is None:
                edges.append((v, u))
                features.append(attr[j])
            elif not np.array_equal(attr[j], attr[reverse]):
                raise ValueError(f'Inconsistent reverse OGB bond features in {raw_dir}')
        edge_ptr.append(len(edges))

    return dict(
        x=x,
        edge_index=np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
        edge_attr=np.asarray(features, dtype=np.int64).reshape(-1, len(BOND_DIMS)),
        node_ptr=node_ptr,
        edge_ptr=np.asarray(edge_ptr, dtype=np.int64),
        sizes=nodes,
        is_ogb=np.asarray(True),
    )


def _load_s6_graph_pack(path):
    """Read the frozen S6 structure cache, whose bonds are already bidirectional."""
    source = BytesIO(path) if isinstance(path, bytes) else path
    with np.load(source, allow_pickle=False) as z:
        graphs = {key: z[key] for key in ('x', 'edge_index', 'edge_attr', 'node_ptr', 'edge_ptr')}
    _validate_ogb_graph_pack(
        graphs['x'], graphs['edge_index'], graphs['edge_attr'],
        graphs['node_ptr'], graphs['edge_ptr'], path,
    )
    graph_edges = graphs['edge_index']
    if (np.any(graphs['edge_ptr'] % 2) or not np.array_equal(graph_edges[:, ::2], graph_edges[::-1, 1::2])
            or not np.array_equal(graphs['edge_attr'][::2], graphs['edge_attr'][1::2])):
        raise ValueError(f'Invalid S6 reverse bond pairs in {path}')
    return dict(graphs, sizes=np.diff(graphs['node_ptr']), is_ogb=np.asarray(True))


def _read_raw_label_subset(kind: str, source, ids: np.ndarray, n_graphs: int) -> np.ndarray:
    """Decode only explicitly selected graph labels; all other target rows are skipped as bytes."""
    ids = np.asarray(ids, dtype=np.int64)
    if (ids.ndim != 1 or len(np.unique(ids)) != len(ids) or np.any(ids < 0)
            or np.any(ids >= n_graphs)):
        raise ValueError('Selected label IDs must be unique and within the graph roster')
    wanted = set(map(int, ids))
    found = {}
    n_rows = 0
    if kind == 'tu':
        archive_path, member = source
        archive = ZipFile(BytesIO(archive_path)) if isinstance(archive_path, bytes) else ZipFile(archive_path)
        with archive, archive.open(member, 'r') as stream:
            for i, line in enumerate(stream):
                n_rows = i + 1
                if i in wanted:
                    found[i] = int(line.strip())
    else:
        archive = raw_stream = None
        if kind == 'ogb_zip':
            archive_path, member = source
            archive = ZipFile(BytesIO(archive_path)) if isinstance(archive_path, bytes) else ZipFile(archive_path)
            raw_stream = BytesIO(archive.read(member)) if isinstance(archive_path, bytes) else archive.open(member, 'r')
            stream_context = gzip.GzipFile(fileobj=raw_stream)
        else:
            stream_context = gzip.GzipFile(fileobj=BytesIO(source)) if isinstance(source, bytes) else gzip.open(Path(source), 'rb')
        with stream_context as stream:
            first = stream.readline()
            if not first:
                raise ValueError(f'Empty OGB label archive: {source}')
            # Frozen S6 labels are one value per graph with no header; OGB CSV has
            # a textual header. Detect only the header shape and preserve graph 0.
            first_token = first.lstrip().split(b',', 1)[0].strip().lower()
            if first_token in (b'graph_label', b'label'):
                rows = stream
            else:
                rows = chain((first,), stream)
            for i, line in enumerate(rows):
                n_rows = i + 1
                if i in wanted:
                    try:
                        value = float(line.split(b',', 1)[0].strip())
                        if not np.isfinite(value) or value not in (0.0, 1.0):
                            raise ValueError('binary label expected')
                        found[i] = int(value)
                    except (ValueError, IndexError) as exc:
                        raise ValueError(f'Invalid OGB label row {i} in {source}') from exc
        if raw_stream is not None:
            raw_stream.close()
            archive.close()
    if len(found) != len(wanted) or len(found) > n_graphs or n_rows != n_graphs:
        raise ValueError(f'Incomplete selected label roster: found {len(found)}/{len(wanted)} rows')
    return np.asarray([found[int(i)] for i in ids], dtype=np.int64)


def _stratified_source_split(ids: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    """Stratified 70/15/15 source train/val/cal split using ONLY source labels."""
    train_l, val_l, cal_l = [], [], []
    for cls in (0, 1):
        idx = ids[y == cls].copy()
        rng.shuffle(idx)
        n = len(idx)
        if n < 3:
            raise ValueError(f'Too few class-{cls} source graphs ({n}) for train/val/cal split')
        n_val = max(1, int(round(0.15 * n)))
        n_cal = max(1, int(round(0.15 * n)))
        n_tr = n - n_val - n_cal
        if n_tr < 1:
            raise ValueError(f'Insufficient class-{cls} source train graphs')
        train_l.append(idx[:n_tr])
        val_l.append(idx[n_tr:n_tr + n_val])
        cal_l.append(idx[n_tr + n_val:])
    return (
        np.sort(np.concatenate(train_l)).astype(np.int64),
        np.sort(np.concatenate(val_l)).astype(np.int64),
        np.sort(np.concatenate(cal_l)).astype(np.int64),
    )


def _label_free_ah_split(ids: np.ndarray, rng: np.random.Generator):
    """Deterministic 50/50 target A/H split touching ZERO target labels."""
    perm = np.asarray(ids, dtype=np.int64).copy()
    perm.sort()
    rng.shuffle(perm)
    half = len(perm) // 2
    return np.sort(perm[:half]).astype(np.int64), np.sort(perm[half:]).astype(np.int64)


def _validate_role_rosters(name, n_graphs, source_ids, val_ids, cal_ids, a_ids, h_ids, veto_ids):
    arrays = [np.asarray(x, dtype=np.int64) for x in
              (source_ids, val_ids, cal_ids, a_ids, h_ids, veto_ids)]
    for ids in arrays:
        if (ids.ndim != 1 or len(np.unique(ids)) != len(ids) or np.any(ids < 0)
                or np.any(ids >= n_graphs)):
            raise PermissionError(f'{name}: invalid pre-label role roster')
    source, val, cal, a, h, veto = map(set, (x.tolist() for x in arrays))
    if (source & a or source & h or val & a or val & h or cal & a or cal & h
            or a & veto or not h <= veto):
        raise PermissionError(f'{name}: pre-label role overlap')


def prepare_all_datasets(plan: dict, assets_dir: Path) -> dict:
    """Verify raw datasets, extract graph archives, and physically isolate S/A/H labels."""
    pins = plan['dataset_pins']
    graphs_dir = assets_dir / 'graphs'
    splits_dir = assets_dir / 'splits'
    labels_dir = assets_dir / 'labels'
    for d in (graphs_dir, splits_dir, labels_dir):
        d.mkdir(parents=True, exist_ok=True)

    receipt = dict(datasets={}, splits={}, labels={})

    for ds_name, ds_cfg in plan['datasets'].items():
        kind = ds_cfg['kind']
        if kind == 'tu':
            archive_path = read_pinned(DATASETS_DIR / ds_name / f'{ds_name}.zip', pins[f'{ds_name}.zip'])
            domains = []
            for d in range(4):
                raw_domain = read_pinned(DATA_DIR / f'node_{ds_name}_{d}.npy', pins[f'node_{ds_name}_{d}.npy'])
                domains.append(np.load(BytesIO(raw_domain), allow_pickle=False))
            with ZipFile(BytesIO(archive_path)) as archive:
                folder = ZipPath(archive, f'{ds_name}/')
                graphs = _load_tu_graph_pack(ds_name, folder)
            n_graphs = len(graphs['sizes'])
            label_source = ('tu', (archive_path, f'{ds_name}/{ds_name}_graph_labels.txt'))

            if (any(d.ndim != 1 or not len(d) or not np.issubdtype(d.dtype, np.integer) for d in domains)
                    or not np.array_equal(np.sort(np.concatenate(domains)), np.arange(n_graphs))):
                raise PermissionError(f'{ds_name}: domain indices do not partition the graph roster')
            # Order domains by ascending median |V| so small->large is unambiguous
            meds = [float(np.median(graphs['sizes'][dom])) for dom in domains]
            asc_order = np.argsort(meds, kind='mergesort')
            ordered_domains = [domains[int(i)] for i in asc_order]
        elif kind == 'ogb':
            archive_path = read_pinned(DATASETS_DIR / 'ogbg-molbbbp' / 'bbbp.zip', pins['bbbp.zip'])
            with ZipFile(BytesIO(archive_path)) as archive:
                raw_dir = ZipPath(archive, 'bbbp/raw/')
                graphs = _load_ogb_csv_pack(raw_dir)
            label_source = ('ogb_zip', (archive_path, 'bbbp/raw/graph-label.csv.gz'))
            order = np.argsort(graphs['sizes'], kind='mergesort')
            ordered_domains = [arr.astype(np.int64) for arr in np.array_split(order, 4)]
        elif kind == 's6_molhiv':
            s6_graphs_path = read_pinned(S6_DATA / 'graphs.npz', pins['s6_graphs.npz'])
            s6_roles_raw = read_pinned(S6_DATA / 'roles.json', pins['s6_roles.json'])
            s6_src_y_raw = read_pinned(S6_DATA / 'source_labels.json', pins['s6_source_labels.json'])
            raw_label_path = read_pinned(
                DATASETS_DIR / 'ogbg-molhiv/hiv/raw/graph-label.csv.gz',
                pins['molhiv_raw_label'],
            )
            graphs = _load_s6_graph_pack(s6_graphs_path)
            s6_roles = json.loads(s6_roles_raw)
            s6_src_y = json.loads(s6_src_y_raw)
            label_source = ('ogb', raw_label_path)
            if set(map(int, s6_src_y)) != set(map(int, s6_roles['train'] + s6_roles['val'])):
                raise PermissionError('S6 source-only label roster does not match train/val IDs')
            ordered_domains = None
        else:
            raise ValueError(f'Unknown dataset kind: {kind}')

        g_path = save_npz(graphs_dir / f'{ds_name}.npz', graphs)
        receipt['datasets'][ds_name] = dict(
            path=g_path.relative_to(assets_dir).as_posix(),
            sha256=digest_file(g_path),
            n_graphs=int(len(graphs['sizes'])),
            is_ogb=bool(graphs['is_ogb']),
        )

        direction_rosters = {}
        if kind != 's6_molhiv':
            shared_source = np.sort(np.concatenate([ordered_domains[1], ordered_domains[2]]))
            for d in ds_cfg['directions']:
                target_domain = {'up': 3, 'down': 0}.get(d)
                if target_domain is None:
                    raise ValueError(f'Unknown direction: {d}')
                a_part, h_part = _label_free_ah_split(
                    np.sort(ordered_domains[target_domain]),
                    rng_for(plan, 'target_ah', ds_name, d),
                )
                direction_rosters[d] = (shared_source, a_part, h_part)
            global_h = np.sort(np.concatenate([row[2] for row in direction_rosters.values()]))
            for d, (src, a_part, h_part) in direction_rosters.items():
                _validate_role_rosters(ds_name, len(graphs['sizes']), src, src[:0], src[:0],
                                       a_part, h_part, global_h)
                save_json(splits_dir / f'{ds_name}_{d}.json', dict(
                    dataset=ds_name, direction=d, protocol_scope=f'{ds_name}/{d}',
                    n_graphs=int(len(graphs['sizes'])), source_ids=src.tolist(),
                    a_ids=a_part.tolist(), h_ids=h_part.tolist(), global_h_ids=global_h.tolist(),
                ))

        for direction in ds_cfg['directions']:
            split_key = f'{ds_name}_{direction}'
            if kind == 's6_molhiv':
                if direction != 'up':
                    raise ValueError('s6_molhiv only defines up (H3) direction')
                tr_ids = np.sort(np.asarray(s6_roles['train'], dtype=np.int64))
                va_ids = np.sort(np.asarray(s6_roles['val'], dtype=np.int64))
                # Match S6/S10a/S11B-v2 exact protocol: cal = val on molhiv
                ca_ids = va_ids.copy()
                a_ids = np.asarray(s6_roles['H3_A'], dtype=np.int64)
                h_ids = np.asarray(s6_roles['H3_H'], dtype=np.int64)
                veto_h_ids = np.asarray(s6_roles['H0_H'] + s6_roles['H3_H'], dtype=np.int64)
                global_h_ids = h_ids.copy()
                source_ids = np.sort(np.asarray(s6_roles['train'] + s6_roles['val'], dtype=np.int64))
                _validate_role_rosters(ds_name, len(graphs['sizes']), tr_ids, va_ids, ca_ids,
                                       a_ids, h_ids, veto_h_ids)
                save_json(splits_dir / f'{split_key}.json', dict(
                    dataset=ds_name, direction=direction, protocol_scope=f'{ds_name}/{direction}',
                    n_graphs=int(len(graphs['sizes'])), train_ids=tr_ids.tolist(),
                    val_ids=va_ids.tolist(), a_ids=a_ids.tolist(), h_ids=h_ids.tolist(),
                    veto_h_ids=veto_h_ids.tolist(), global_h_ids=global_h_ids.tolist(),
                ))
                source_y = np.asarray([s6_src_y[str(int(i))] for i in source_ids], dtype=np.int64)
                label_by_id = dict(zip(map(int, source_ids), map(int, source_y), strict=True))
                y_s = np.asarray([label_by_id[int(i)] for i in tr_ids], dtype=np.int64)
                y_val = np.asarray([label_by_id[int(i)] for i in va_ids], dtype=np.int64)
                y_cal = y_val.copy()
                positive_label = 1
                a_raw = _read_raw_label_subset('ogb', label_source[1], a_ids, len(graphs['sizes']))
                if not np.isin(a_raw, (0, 1)).all():
                    raise ValueError('Invalid OGB A label subset')
                a_y = a_raw.astype(np.int64)
            else:
                src_ids, a_ids, h_ids = direction_rosters[direction]
                veto_h_ids = global_h
                global_h_ids = global_h
                label_kind, label_source_value = label_source
                raw_source_y = _read_raw_label_subset(label_kind, label_source_value, src_ids, len(graphs['sizes']))
                classes = np.unique(raw_source_y)
                allowed_pairs = {(0, 1), (-1, 1), (1, 2)} if label_kind == 'tu' else {(0, 1)}
                if tuple(map(int, classes)) not in allowed_pairs:
                    raise ValueError(f'{ds_name}: source labels must contain both binary classes')
                positive_label = int(classes[-1])
                source_y = (raw_source_y == positive_label).astype(np.int64)
                label_by_id = dict(zip(map(int, src_ids), map(int, source_y), strict=True))
                tr_ids, va_ids, ca_ids = _stratified_source_split(
                    src_ids, source_y, rng_for(plan, 'source_split', ds_name, direction),
                )
                y_s = np.asarray([label_by_id[int(i)] for i in tr_ids], dtype=np.int64)
                y_val = np.asarray([label_by_id[int(i)] for i in va_ids], dtype=np.int64)
                y_cal = np.asarray([label_by_id[int(i)] for i in ca_ids], dtype=np.int64)
                a_raw = _read_raw_label_subset(label_kind, label_source_value, a_ids, len(graphs['sizes']))
                if not np.isin(a_raw, classes).all():
                    raise ValueError(f'{ds_name}: target A labels contain a class absent from source')
                a_y = (a_raw == positive_label).astype(np.int64)
                veto_h_ids = global_h

            for ids in (tr_ids, va_ids, ca_ids, a_ids, h_ids, veto_h_ids):
                if (ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids)
                        or ids.min() < 0 or ids.max() >= len(graphs['sizes'])):
                    raise PermissionError(f'Invalid role roster in {split_key}')
            s_set = set(tr_ids.tolist()) | set(va_ids.tolist()) | set(ca_ids.tolist())
            a_set = set(a_ids.tolist())
            h_set = set(veto_h_ids.tolist())
            if (s_set & a_set) or (s_set & h_set) or (a_set & h_set):
                raise PermissionError(f'Role overlap detected in {split_key}')

            split_doc = dict(
                dataset=ds_name,
                direction=direction,
                protocol_scope=f'{ds_name}/{direction}',
                n_graphs=int(len(graphs['sizes'])),
                train_ids=tr_ids.tolist(),
                val_ids=va_ids.tolist(),
                cal_ids=ca_ids.tolist(),
                a_ids=a_ids.tolist(),
                h_ids=h_ids.tolist(),
                veto_h_ids=veto_h_ids.tolist(),
                global_h_ids=global_h_ids.tolist(),
                train_y=y_s.tolist(),
                val_y=y_val.tolist(),
                cal_y=y_cal.tolist(),
                positive_label=int(positive_label),
                label_classes=(np.unique(raw_source_y).tolist() if kind != 's6_molhiv' else [0, 1]),
                median_size_s=float(np.median(graphs['sizes'][tr_ids])),
                median_size_a=float(np.median(graphs['sizes'][a_ids])),
                median_size_h=float(np.median(graphs['sizes'][h_ids])),
            )
            s_path = save_json(splits_dir / f'{split_key}.json', split_doc)
            la_path = save_npz(
                labels_dir / f'{split_key}_A.npz',
                dict(ids=a_ids, y=a_y.astype(np.int64)),
                mode=0o600,
            )
            receipt['splits'][split_key] = dict(
                path=s_path.relative_to(assets_dir).as_posix(),
                sha256=digest_file(s_path),
                n_train=int(len(tr_ids)),
                n_val=int(len(va_ids)),
                n_cal=int(len(ca_ids)),
                n_a=int(len(a_ids)),
                n_h=int(len(h_ids)),
                median_size_s=split_doc['median_size_s'],
                median_size_a=split_doc['median_size_a'],
            )
            receipt['labels'][f'{split_key}_A'] = dict(
                path=la_path.relative_to(assets_dir).as_posix(),
                sha256=digest_file(la_path),
            )

    return receipt
