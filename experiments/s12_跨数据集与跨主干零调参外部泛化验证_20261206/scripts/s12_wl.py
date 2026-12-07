"""Source-only WL subtree LinearSVC, S9 fixed_fusion calibration, and depth-2 WL operator cache."""
from __future__ import annotations

from array import array
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

from s12_io import digest_file, read_pinned, save_npz
from s10_laplacian import feature_counts, wl_features
from s9_math import platt


HEIGHTS = (1, 2, 3, 4)
C_VALUES = (0.1, 1.0, 10.0)
NORMALIZATIONS = ('l2', 'raw')


class RawGraphReader:
    """Minimal graph reader compatible with S6 WL and S10a wl_features."""

    def __init__(self, graph_npz):
        source = BytesIO(graph_npz) if isinstance(graph_npz, bytes) else graph_npz
        with np.load(source, allow_pickle=False) as z:
            self.atoms = z['x'][:, 0].astype(np.int64)
            self.bonds = z['edge_attr'][:, 0].astype(np.int64)
            self.edges = z['edge_index'].astype(np.int64)
            self.node_ptr = z['node_ptr'].astype(np.int64)
            self.edge_ptr = z['edge_ptr'].astype(np.int64)
            self.sizes = z['sizes'].astype(np.int64)

    def read(self, graph_id: int):
        n0, n1 = int(self.node_ptr[graph_id]), int(self.node_ptr[graph_id + 1])
        e0, e1 = int(self.edge_ptr[graph_id]), int(self.edge_ptr[graph_id + 1])
        atoms = self.atoms[n0:n1].tolist()
        neighbors = [[] for _ in atoms]
        if e1 > e0:
            us = self.edges[0, e0:e1].tolist()
            vs = self.edges[1, e0:e1].tolist()
            bs = self.bonds[e0:e1].tolist()
            for u, v, b in zip(us, vs, bs):
                neighbors[u].append((b, v))
        return atoms, neighbors

    def operator_graphs(self, gids):
        """Yield the undirected graph tuples used by the frozen WL operator."""
        for gid in gids:
            n0, n1 = self.node_ptr[gid:gid + 2]
            e0, e1 = self.edge_ptr[gid:gid + 2]
            u, v = self.edges[:, e0:e1]
            pairs = {}
            for a, b, bond in zip(u, v, self.bonds[e0:e1], strict=True):
                pairs[min(a, b), max(a, b)] = bond
            yield gid, (self.atoms[n0:n1], list(pairs), list(pairs.values()))


def _assign_colors(signatures, table, learn: bool):
    novel = {}
    colors = []
    for sig in signatures:
        c = table.get(sig)
        if c is None:
            if learn:
                c = table[sig] = len(table)
            else:
                c = novel.get(sig)
                if c is None:
                    c = novel[sig] = -(len(novel) + 1)
        colors.append(c)
    return colors


def _wl_counts(reader: RawGraphReader, gids: np.ndarray, max_height: int, tables: list[dict], learn: bool, *, return_norms=False):
    rows = [array('i') for _ in range(max_height + 1)]
    cols = [array('i') for _ in range(max_height + 1)]
    vals = [array('d') for _ in range(max_height + 1)]
    norm_sq = np.zeros((len(gids), max_height + 1), dtype=np.float64)
    for row_i, g in enumerate(gids):
        atoms, neighbors = reader.read(int(g))
        colors = _assign_colors(atoms, tables[0], learn)
        for h in range(max_height + 1):
            if h > 0:
                sigs = [
                    (colors[u], tuple(sorted((b, colors[v]) for b, v in neighbors[u])))
                    for u in range(len(atoms))
                ]
                colors = _assign_colors(sigs, tables[h], learn)
            cnt = Counter(colors)
            norm_sq[row_i, h] = float(sum(k * k for k in cnt.values()))
            for c, k in cnt.items():
                if c < 0:
                    continue
                rows[h].append(row_i)
                cols[h].append(c)
                vals[h].append(float(k))
    mats = []
    for h in range(max_height + 1):
        mats.append(csr_matrix((vals[h], (rows[h], cols[h])), shape=(len(gids), len(tables[h])), dtype=np.float64))
    return (mats, norm_sq) if return_norms else mats


def _normalize_csr(mat: csr_matrix, mode: str, norm: np.ndarray | None = None) -> csr_matrix:
    if mode == 'raw':
        return mat
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel()) if norm is None else np.asarray(norm, dtype=np.float64)
    norms = np.where(norms > 0, norms, 1.0)
    return mat.multiply(1.0 / norms[:, None]).tocsr()


def _fit_wl_for_split(reader: RawGraphReader, split: dict, depth: int):
    tr_ids = np.asarray(split['train_ids'], dtype=np.int64)
    va_ids = np.asarray(split['val_ids'], dtype=np.int64)
    ca_ids = np.asarray(split['cal_ids'], dtype=np.int64)
    a_ids = np.asarray(split['a_ids'], dtype=np.int64)
    h_ids = np.asarray(split['h_ids'], dtype=np.int64)
    tr_y = np.asarray(split['train_y'], dtype=np.int64)
    va_y = np.asarray(split['val_y'], dtype=np.int64)
    if np.unique(tr_y).size < 2:
        raise ValueError('WL source training requires both classes')
    if np.unique(va_y).size != 2:
        raise ValueError('WL validation selection requires both source classes')

    max_height = max(HEIGHTS)
    tables = [{} for _ in range(max_height + 1)]
    tr_blocks, tr_norm_sq = _wl_counts(reader, tr_ids, max_height, tables, learn=True, return_norms=True)
    va_blocks, va_norm_sq = _wl_counts(reader, va_ids, max_height, tables, learn=False, return_norms=True)
    ca_blocks, ca_norm_sq = _wl_counts(reader, ca_ids, max_height, tables, learn=False, return_norms=True)
    a_blocks, a_norm_sq = _wl_counts(reader, a_ids, max_height, tables, learn=False, return_norms=True)
    h_blocks, h_norm_sq = _wl_counts(reader, h_ids, max_height, tables, learn=False, return_norms=True)

    best_order = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for h in HEIGHTS:
            x_tr_raw = hstack(tr_blocks[:h + 1], format='csr')
            x_va_raw = hstack(va_blocks[:h + 1], format='csr')
            for norm in NORMALIZATIONS:
                selected = slice(0, h + 1)
                x_tr = _normalize_csr(x_tr_raw, norm, np.sqrt(tr_norm_sq[:, selected].sum(axis=1)))
                x_va = _normalize_csr(x_va_raw, norm, np.sqrt(va_norm_sq[:, selected].sum(axis=1)))
                for c_val in C_VALUES:
                    clf = LinearSVC(C=c_val, random_state=3405, max_iter=10000, dual=False)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always', ConvergenceWarning)
                        clf.fit(x_tr, tr_y)
                    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                        raise RuntimeError(f'WL LinearSVC did not converge: height={h}, norm={norm}, C={c_val}')
                    s_va = clf.decision_function(x_va)
                    score = float(roc_auc_score(va_y, s_va))
                    order = (-score, h, c_val, NORMALIZATIONS.index(norm))
                    if best_order is None or order < best_order:
                        best_order = order
                        best_auc = score
                        best_key = (h, norm, c_val)
                        best_model = clf

    h_best, norm_best, c_best = best_key
    hs = slice(0, h_best + 1)
    x_tr = _normalize_csr(hstack(tr_blocks[:h_best + 1], format='csr'), norm_best, np.sqrt(tr_norm_sq[:, hs].sum(axis=1)))
    x_ca = _normalize_csr(hstack(ca_blocks[:h_best + 1], format='csr'), norm_best, np.sqrt(ca_norm_sq[:, hs].sum(axis=1)))
    x_a = _normalize_csr(hstack(a_blocks[:h_best + 1], format='csr'), norm_best, np.sqrt(a_norm_sq[:, hs].sum(axis=1)))
    x_h = _normalize_csr(hstack(h_blocks[:h_best + 1], format='csr'), norm_best, np.sqrt(h_norm_sq[:, hs].sum(axis=1)))

    wl_rows = feature_counts(reader.operator_graphs(np.r_[np.sort(tr_ids), a_ids]), depth)
    d2_tr, d2_a = wl_features(wl_rows, tr_ids, a_ids, depth)

    return dict(
        train_wl=best_model.decision_function(x_tr).astype(np.float64),
        cal_wl=best_model.decision_function(x_ca).astype(np.float64),
        a_wl=best_model.decision_function(x_a).astype(np.float64),
        h_wl=best_model.decision_function(x_h).astype(np.float64),
        wl_val_auc=np.asarray(best_auc, dtype=np.float64),
        wl_height=np.asarray(h_best, dtype=np.int64),
        wl_norm=np.asarray(norm_best),
        wl_c=np.asarray(c_best, dtype=np.float64),
        d2_tr_data=d2_tr.data,
        d2_tr_indices=d2_tr.indices,
        d2_tr_indptr=d2_tr.indptr,
        d2_tr_shape=np.asarray(d2_tr.shape, dtype=np.int64),
        d2_a_data=d2_a.data,
        d2_a_indices=d2_a.indices,
        d2_a_indptr=d2_a.indptr,
        d2_a_shape=np.asarray(d2_a.shape, dtype=np.int64),
    )


def fit_rank_calibrator(rank_scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit monotone Platt calibration alpha * r + intercept on source calibration split."""
    x = np.asarray(rank_scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return platt(x, y)


def prepare_all_wl(plan: dict, assets_dir: Path, dataset_receipt: dict) -> dict:
    """Fit source-only WL models once per (dataset, direction) split and cache depth-2 WL features."""
    wl_dir = assets_dir / 'wl'
    wl_dir.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for ds_name, ds_cfg in plan['datasets'].items():
        graph_info = dataset_receipt['datasets'][ds_name]
        reader = RawGraphReader(read_pinned(assets_dir / graph_info['path'], graph_info['sha256']))
        for direction in ds_cfg['directions']:
            split_key = f'{ds_name}_{direction}'
            split_info = dataset_receipt['splits'][split_key]
            split = json.loads(read_pinned(assets_dir / split_info['path'], split_info['sha256']))
            out = _fit_wl_for_split(reader, split, depth=int(plan['wl_depth']))
            p = save_npz(wl_dir / f'{split_key}_wl.npz', out)
            receipt[split_key] = dict(
                path=p.relative_to(assets_dir).as_posix(),
                sha256=digest_file(p),
                wl_val_auc=round(float(out['wl_val_auc']), 4),
                height=int(out['wl_height']),
                norm=str(out['wl_norm']),
                c=float(out['wl_c']),
            )
    return receipt
