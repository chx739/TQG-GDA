"""Stage-A GPU trainer for GCN, GIN, and GINE + inductive TENT (bfn4jet PyTorch/PyG)."""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, GINEConv

from s12_io import (EXP, artifact_writer_lock, digest_file, json_text, read_pinned,
                    save_npz, verify_registered_plan)


ATOM_DIMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
BOND_DIMS = (5, 6, 2)


def fast_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pool_meanmax(h: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    group = torch.repeat_interleave(torch.arange(len(counts), device=h.device), counts)
    maximum = h.new_full((len(counts), h.shape[1]), -torch.inf).scatter_reduce(
        0, group[:, None].expand_as(h), h, reduce='amax', include_self=True,
    )
    mean = torch.segment_reduce(h, 'mean', lengths=counts)
    return mean, maximum


class AtomEncoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(d, width) for d in ATOM_DIMS])
        for e in self.embs:
            nn.init.xavier_uniform_(e.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.embs[0](x[:, 0])
        for j in range(1, len(ATOM_DIMS)):
            out = out + self.embs[j](x[:, j])
        return out


class BondEncoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(d, width) for d in BOND_DIMS])
        for e in self.embs:
            nn.init.xavier_uniform_(e.weight)

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        out = self.embs[0](edge_attr[:, 0])
        for j in range(1, len(BOND_DIMS)):
            out = out + self.embs[j](edge_attr[:, j])
        return out


class GraphBackbone(nn.Module):
    """Unified 2-layer width-128 GCN / GIN / GINE with multi-layer mean+max readout (512-dim)."""

    def __init__(self, backbone: str, width: int, layers: int, is_ogb: bool, tu_vocab_size: int):
        super().__init__()
        self.backbone = backbone
        self.is_ogb = is_ogb
        self.width = width
        if is_ogb:
            self.node_enc = AtomEncoder(width)
            self.bond_enc = BondEncoder(width) if backbone == 'gine' else None
        else:
            self.node_enc = nn.Embedding(tu_vocab_size, width)
            nn.init.xavier_uniform_(self.node_enc.weight)
            self.const_edge = nn.Parameter(torch.zeros(1, width)) if backbone == 'gine' else None

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if backbone == 'gcn':
                self.convs.append(GCNConv(width, width, cached=False, normalize=True, add_self_loops=True))
            elif backbone == 'gin':
                mlp = nn.Sequential(
                    nn.Linear(width, width),
                    nn.LayerNorm(width),
                    nn.ReLU(),
                    nn.Linear(width, width),
                )
                self.convs.append(GINConv(mlp, train_eps=True))
            elif backbone == 'gine':
                mlp = nn.Sequential(
                    nn.Linear(width, width),
                    nn.LayerNorm(width),
                    nn.ReLU(),
                    nn.Linear(width, width),
                )
                self.convs.append(GINEConv(mlp, edge_dim=width, train_eps=True))
            else:
                raise ValueError(f'Unsupported backbone: {backbone}')
            self.norms.append(nn.LayerNorm(width))
        self.head = nn.Linear(2 * layers * width, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, counts: torch.Tensor):
        h = self.node_enc(x) if self.is_ogb else self.node_enc(x[:, 0])
        if self.backbone == 'gine':
            if self.is_ogb:
                ea = self.bond_enc(edge_attr)
            else:
                ea = self.const_edge.expand(edge_index.shape[1], -1)
        else:
            ea = None

        pooled = []
        for conv, norm in zip(self.convs, self.norms):
            if self.backbone == 'gine':
                h = norm(conv(h, edge_index, ea)).relu()
            else:
                h = norm(conv(h, edge_index)).relu()
            pooled.extend(pool_meanmax(h, counts))
        feat = torch.cat(pooled, dim=1)
        logit = self.head(feat).squeeze(-1)
        return feat, logit


class PackedStore:
    def __init__(self, graph_npz, tu_remap: dict[int, int] | None = None):
        source = BytesIO(graph_npz) if isinstance(graph_npz, bytes) else graph_npz
        with np.load(source, allow_pickle=False) as z:
            x = z['x'].astype(np.int64)
            self.is_ogb = bool(z['is_ogb'])
            self.edge_index = z['edge_index'].astype(np.int64)
            self.edge_attr = z['edge_attr'].astype(np.int64)
            self.node_ptr = z['node_ptr'].astype(np.int64)
            self.edge_ptr = z['edge_ptr'].astype(np.int64)
        if not self.is_ogb and tu_remap is not None:
            mapped = np.zeros(len(x), dtype=np.int64)
            col = x[:, 0]
            for raw_val, idx in tu_remap.items():
                mapped[col == raw_val] = idx
            x = mapped[:, None]
        self.x = x

    def batch(self, gids: np.ndarray, device: torch.device):
        x_list, e_list, ea_list, counts = [], [], [], []
        offset = 0
        for g in gids:
            g = int(g)
            n0, n1 = int(self.node_ptr[g]), int(self.node_ptr[g + 1])
            e0, e1 = int(self.edge_ptr[g]), int(self.edge_ptr[g + 1])
            x_list.append(self.x[n0:n1])
            if e1 > e0:
                e_list.append(self.edge_index[:, e0:e1] + offset)
                ea_list.append(self.edge_attr[e0:e1])
            counts.append(n1 - n0)
            offset += (n1 - n0)
        x_t = torch.from_numpy(np.concatenate(x_list, axis=0)).to(device, non_blocking=True)
        if e_list:
            e_t = torch.from_numpy(np.concatenate(e_list, axis=1)).to(device, non_blocking=True)
            ea_t = torch.from_numpy(np.concatenate(ea_list, axis=0)).to(device, non_blocking=True)
        else:
            e_t = torch.empty((2, 0), dtype=torch.long, device=device)
            ea_t = torch.empty((0, self.edge_attr.shape[1]), dtype=torch.long, device=device)
        c_t = torch.tensor(counts, dtype=torch.long, device=device)
        return x_t, e_t, ea_t, c_t


def microbatch_slices(store: PackedStore, gids: np.ndarray, max_nodes: int, max_edges: int):
    """Split an unchanged logical graph batch by strict node and edge budgets."""
    if not hasattr(store, 'node_ptr') or not hasattr(store, 'edge_ptr'):
        yield 0, len(gids)
        return
    if max_nodes < 1 or max_edges < 0:
        raise ValueError('Invalid graph microbatch limits')
    start = 0
    nodes = edges = 0
    for i, gid in enumerate(gids):
        gid = int(gid)
        n = int(store.node_ptr[gid + 1] - store.node_ptr[gid])
        e = int(store.edge_ptr[gid + 1] - store.edge_ptr[gid])
        if n > max_nodes or e > max_edges:
            raise ValueError(f'Graph {gid} exceeds the registered microbatch limits')
        if i > start and (nodes + n > max_nodes or edges + e > max_edges):
            yield start, i
            start, nodes, edges = i, 0, 0
        nodes += n
        edges += e
    if start < len(gids):
        yield start, len(gids)


@torch.no_grad()
def predict_role(model: GraphBackbone, store: PackedStore, ids: np.ndarray, batch_size: int, device: torch.device,
                 max_nodes: int = 12000, max_edges: int = 160000):
    model.eval()
    if not len(ids):
        return np.empty((0, model.head.in_features), dtype=np.float32), np.empty(0, dtype=np.float64)
    feats, logits = [], []
    for i in range(0, len(ids), batch_size):
        b_ids = ids[i:i + batch_size]
        for lo, hi in microbatch_slices(store, b_ids, max_nodes, max_edges):
            x_t, e_t, ea_t, c_t = store.batch(b_ids[lo:hi], device)
            f, z = model.encode(x_t, e_t, ea_t, c_t)
            feats.append(f.cpu().numpy().astype(np.float32))
            logits.append(z.cpu().numpy().astype(np.float64))
    return np.concatenate(feats, axis=0), np.concatenate(logits, axis=0)


@torch.enable_grad()
def run_inductive_tent(
    model: GraphBackbone,
    store: PackedStore,
    a_ids: np.ndarray,
    h_ids: np.ndarray,
    batch_size: int,
    lr: float,
    steps: int,
    device: torch.device,
    max_nodes: int = 12000,
    max_edges: int = 160000,
) -> tuple[np.ndarray, np.ndarray]:
    """Inductive LayerNorm-only entropy minimization on unlabeled A, evaluated frozen on H."""
    adapted = copy.deepcopy(model).to(device)
    adapted.eval()
    for p in adapted.parameters():
        p.requires_grad_(False)
        p.grad = None
    ln_params = []
    for m in adapted.modules():
        if isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                m.weight.requires_grad_(True)
                ln_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                ln_params.append(m.bias)
    if not ln_params:
        _, la = predict_role(adapted, store, a_ids, batch_size, device)
        _, lh = predict_role(adapted, store, h_ids, batch_size, device)
        return la, lh

    opt = torch.optim.Adam(ln_params, lr=lr)
    ordered_a = np.sort(a_ids)
    for _ in range(int(steps)):
        for i in range(0, len(ordered_a), batch_size):
            b_ids = ordered_a[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            valid = True
            for lo, hi in microbatch_slices(store, b_ids, max_nodes, max_edges):
                x_t, e_t, ea_t, c_t = store.batch(b_ids[lo:hi], device)
                _, logits = adapted.encode(x_t, e_t, ea_t, c_t)
                abs_z = logits.abs()
                ent = F.softplus(-abs_z) + abs_z * torch.sigmoid(-abs_z)
                loss = ent.sum() / len(b_ids)
                if torch.isfinite(loss):
                    loss.backward()
                else:
                    valid = False
                    break
            if valid:
                torch.nn.utils.clip_grad_norm_(ln_params, max_norm=5.0)
                opt.step()

    _, la = predict_role(adapted, store, a_ids, batch_size, device)
    _, lh = predict_role(adapted, store, h_ids, batch_size, device)
    return la, lh


def train_one_unit(plan: dict, assets_dir: Path, unit: dict, device: torch.device,
                   dataset_manifest: dict, force: bool = False):
    ds = unit['dataset']
    direction = unit['direction']
    backbone = unit['backbone']
    seed = int(unit['seed'])
    unit_name = f'{ds}-{direction}-{backbone}-{seed}'
    out_path = assets_dir / 'units' / f'{unit_name}_gnn.npz'
    split_info = dataset_manifest['splits'][f'{ds}_{direction}']
    graph_info = dataset_manifest['datasets'][ds]
    split_bytes = read_pinned(assets_dir / split_info['path'], split_info['sha256'])
    graph_bytes = read_pinned(assets_dir / graph_info['path'], graph_info['sha256'])
    ds_cfg = plan['datasets'][ds]
    gnn_cfg = plan['gnn']
    cache_key = sha256(json_text(dict(
        unit=unit_name, dataset=ds_cfg, gnn=gnn_cfg, graphs=graph_info['sha256'],
        split=split_info['sha256'], trainer=digest_file(Path(__file__)), device=str(device),
    )).encode('utf-8')).hexdigest()
    split = json.loads(split_bytes)
    tr_ids = np.asarray(split['train_ids'], dtype=np.int64)
    va_ids = np.asarray(split['val_ids'], dtype=np.int64)
    ca_ids = np.asarray(split['cal_ids'], dtype=np.int64)
    a_ids = np.asarray(split['a_ids'], dtype=np.int64)
    h_ids = np.asarray(split['h_ids'], dtype=np.int64)
    tr_y = np.asarray(split['train_y'], dtype=np.float32)
    va_y = np.asarray(split['val_y'], dtype=np.int64)
    epochs = int(ds_cfg['epochs'])
    if (epochs < 1 or len(tr_ids) == 0 or len(va_ids) == 0
            or set(np.unique(tr_y).tolist()) != {0.0, 1.0}
            or set(np.unique(va_y).tolist()) != {0, 1}):
        raise ValueError(f'{unit_name}: training and validation require both binary classes and positive epochs')

    tu_remap = None
    tu_vocab_size = 1
    with np.load(BytesIO(graph_bytes), allow_pickle=False) as z_meta:
        is_ogb = bool(z_meta['is_ogb'])
        if not is_ogb:
            # Reserve 0 for node labels absent from source training graphs.
            x_col = z_meta['x'][:, 0]
            nptr = z_meta['node_ptr']
            seen = set()
            for g in tr_ids:
                seen.update(x_col[nptr[g]:nptr[g + 1]].tolist())
            tu_remap = {val: i + 1 for i, val in enumerate(sorted(seen))}
            tu_vocab_size = len(tu_remap) + 1

    store = PackedStore(graph_bytes, tu_remap=tu_remap)
    batch_size = int(ds_cfg['batch_size'])
    max_batch_nodes = int(gnn_cfg.get('max_batch_nodes', 12000))
    max_batch_edges = int(gnn_cfg.get('max_batch_edges', 160000))

    set_seed(seed)
    model = GraphBackbone(
        backbone=backbone,
        width=int(gnn_cfg['width']),
        layers=int(gnn_cfg['layers']),
        is_ogb=is_ogb,
        tu_vocab_size=tu_vocab_size,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(gnn_cfg['lr']),
        weight_decay=float(gnn_cfg['weight_decay']),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    rng = np.random.default_rng(seed)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_ids))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            batch_ids = tr_ids[idx]
            optimizer.zero_grad(set_to_none=True)
            for lo, hi in microbatch_slices(store, batch_ids, max_batch_nodes, max_batch_edges):
                x_t, e_t, ea_t, c_t = store.batch(batch_ids[lo:hi], device)
                y_t = torch.from_numpy(tr_y[idx[lo:hi]]).to(device, non_blocking=True)
                _, logits = model.encode(x_t, e_t, ea_t, c_t)
                loss = F.binary_cross_entropy_with_logits(logits, y_t) * (hi - lo) / len(batch_ids)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()

        _, val_logits = predict_role(model, store, va_ids, batch_size, device, max_batch_nodes, max_batch_edges)
        if not np.isfinite(val_logits).all():
            raise FloatingPointError(f'{unit_name}: non-finite source validation logits')
        val_auc = fast_roc_auc(va_y, val_logits)
        if not np.isfinite(val_auc):
            raise FloatingPointError(f'{unit_name}: non-finite source validation AUC')
        if val_auc > best_auc + 1e-12:
            best_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_epoch < 1 or not np.isfinite(best_auc) or best_auc < 0:
        raise RuntimeError(f'{unit_name}: no valid source validation checkpoint was selected')
    model.load_state_dict(best_state)
    tr_feat, tr_logit = predict_role(model, store, tr_ids, batch_size, device, max_batch_nodes, max_batch_edges)
    va_feat, va_logit = predict_role(model, store, va_ids, batch_size, device, max_batch_nodes, max_batch_edges)
    ca_feat, ca_logit = predict_role(model, store, ca_ids, batch_size, device, max_batch_nodes, max_batch_edges)
    a_feat, a_logit = predict_role(model, store, a_ids, batch_size, device, max_batch_nodes, max_batch_edges)
    h_feat, h_logit = predict_role(model, store, h_ids, batch_size, device, max_batch_nodes, max_batch_edges)

    tent_a, tent_h = run_inductive_tent(
        model, store, a_ids, h_ids, batch_size,
        lr=float(gnn_cfg['tent_lr']),
        steps=int(gnn_cfg['tent_steps']),
        device=device,
        max_nodes=max_batch_nodes,
        max_edges=max_batch_edges,
    )

    save_npz(out_path, dict(
        cache_key=np.asarray(cache_key),
        train_feat=tr_feat,
        val_feat=va_feat,
        cal_feat=ca_feat,
        a_feat=a_feat,
        h_feat=h_feat,
        train_gnn=tr_logit,
        val_gnn=va_logit,
        cal_gnn=ca_logit,
        a_gnn=a_logit,
        h_gnn=h_logit,
        a_tent=tent_a,
        h_tent=tent_h,
        val_auc=np.asarray(best_auc, dtype=np.float64),
        best_epoch=np.asarray(best_epoch, dtype=np.int64),
    ))
    elapsed = time.perf_counter() - t0
    return dict(unit=unit_name, val_auc=round(best_auc, 4), best_epoch=best_epoch, sec=round(elapsed, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--assets-dir', type=Path, required=True)
    parser.add_argument('--dataset-manifest', type=Path, required=True)
    parser.add_argument('--dataset-manifest-sha256', type=str, required=True)
    parser.add_argument('--unit', type=str, default=None)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--writer-lock-fd', type=int, default=None)
    args = parser.parse_args()

    plan = verify_registered_plan(args.plan)
    dataset_manifest = json.loads(read_pinned(args.dataset_manifest, args.dataset_manifest_sha256))
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was required for Stage A, but no visible CUDA device is available')
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    all_units = []
    for ds, cfg in plan['datasets'].items():
        for direction in cfg['directions']:
            for backbone in cfg['backbones']:
                for seed in cfg['seeds']:
                    u = dict(dataset=ds, direction=direction, backbone=backbone, seed=int(seed))
                    name = f'{ds}-{direction}-{backbone}-{seed}'
                    if args.unit is None or args.unit == name:
                        all_units.append(u)

    exp_dir = args.plan.resolve().parents[1]
    with artifact_writer_lock(exp_dir, exclusive=True, inherited_fd=args.writer_lock_fd):
        if (exp_dir / 'blind_manifest.json').exists():
            raise PermissionError('GNN assets are immutable after BLIND FREEZE')
        t_start = time.perf_counter()
        print(f'[s12_gnn] device={device}, units={len(all_units)}', flush=True)
        for idx, u in enumerate(all_units, 1):
            rec = train_one_unit(plan, args.assets_dir, u, device, dataset_manifest, force=True)
            print(f'[{idx:02d}/{len(all_units):02d}] {rec}', flush=True)
        print(f'[s12_gnn] done in {time.perf_counter() - t_start:.2f}s', flush=True)


if __name__ == '__main__':
    main()
