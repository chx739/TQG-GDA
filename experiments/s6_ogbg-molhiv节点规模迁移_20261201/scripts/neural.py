"""Phase A full-graph GIN and GINE. Only train and val have a label capability."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, GINConv, GINEConv


# OGB ogb/utils/features.py: atomic number, chirality, degree, formal charge,
# hydrogens, radical electrons, hybridization, aromaticity, ring membership.
ATOM_DIMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
# Bond type, bond stereo, conjugation. Three separate categorical fields.
BOND_DIMS = (5, 6, 2)
SEED, WIDTH, BATCH, EPOCHS, PATIENCE = 3405, 128, 64, 100, 20
ROLES = ('train', 'val', 'H0_A', 'H0_H', 'H3_A', 'H3_H')
SCORED = ('val', 'H0_H', 'H3_H')


class GraphStore:
    """Raw directed-edge arrays. Only selected graph rows enter a minibatch."""

    def __init__(self, path, use_bonds, device):
        self.device = device
        with np.load(path, allow_pickle=False) as graphs:
            self.x = graphs['x']
            self.bonds = graphs['edge_attr'] if use_bonds else None
            self.edges = graphs['edge_index']
            self.node_ptr = graphs['node_ptr'].astype(np.int64)
            self.edge_ptr = graphs['edge_ptr'].astype(np.int64)
        if (self.x.shape != (self.node_ptr[-1], len(ATOM_DIMS))
                or self.edges.shape != (2, self.edge_ptr[-1])
                or (use_bonds and self.bonds.shape != (self.edge_ptr[-1], len(BOND_DIMS)))
                or self.node_ptr.shape != self.edge_ptr.shape
                or self.node_ptr[0] != 0 or self.edge_ptr[0] != 0
                or np.any(np.diff(self.node_ptr) < 1) or np.any(np.diff(self.edge_ptr) < 0)):
            raise ValueError('Inconsistent packed graph dimensions or pointers')

    @staticmethod
    def rows(ptr, ids):
        counts = ptr[ids + 1] - ptr[ids]
        ends = np.cumsum(counts)
        starts = ends - counts
        rows = np.arange(ends[-1]) + np.repeat(ptr[ids] - starts, counts)
        return rows, counts, starts

    def batch(self, ids):
        node_rows, counts, starts = self.rows(self.node_ptr, ids)
        edge_rows, edge_counts, _ = self.rows(self.edge_ptr, ids)
        edges = self.edges[:, edge_rows].astype(np.int64, copy=False)
        edges = edges + np.repeat(starts, edge_counts)
        def tensor(array):
            return torch.as_tensor(array, dtype=torch.long, device=self.device)
        bonds = tensor(self.bonds[edge_rows]) if self.bonds is not None else None
        return tensor(self.x[node_rows]), tensor(edges), bonds, tensor(counts)


class Classifier(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.typed = model == 'gine'
        # Disjoint table ranges are equivalent to one embedding per field summed
        # per atom. Xavier initialization is applied independently to each range.
        self.register_buffer('offsets', torch.tensor(np.cumsum((0, *ATOM_DIMS[:-1]))))
        self.atoms = nn.EmbeddingBag(sum(ATOM_DIMS), WIDTH, mode='sum')
        with torch.no_grad():
            for table in self.atoms.weight.split(ATOM_DIMS):
                nn.init.xavier_uniform_(table)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(2 if self.typed else 3):
            # S5 GINE concatenates log(1+graph degree) before its first layer.
            inputs = WIDTH + int(self.typed and i == 0)
            def norm():
                return nn.LayerNorm(WIDTH) if self.typed else BatchNorm(WIDTH, allow_single_element=True)
            mlp = (nn.Sequential(nn.Linear(inputs, WIDTH), norm(), nn.ReLU(), nn.Linear(WIDTH, WIDTH))
                   if self.typed else nn.Sequential(nn.Linear(inputs, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH)))
            conv = (GINEConv(mlp, edge_dim=sum(BOND_DIMS), train_eps=True) if self.typed
                    else GINConv(mlp, eps=0.0, train_eps=False))
            self.layers.append(conv)
            self.norms.append(norm())
        self.head = nn.Linear((4 if self.typed else 1) * WIDTH, 2)

    def forward(self, x, edges, bonds, counts):
        h = self.atoms(x + self.offsets)
        pools = []
        if self.typed:
            degree = torch.zeros((len(h), 1), dtype=h.dtype, device=h.device)
            degree.index_add_(0, edges[1], h.new_ones((edges.size(1), 1)))
            h = torch.cat((h, degree.log1p()), dim=1)
            # Each GINEConv projects these one-hot fields with its own edge map.
            attributes = torch.cat([F.one_hot(bonds[:, i], dim)
                                    for i, dim in enumerate(BOND_DIMS)], dim=1).to(h)
        for conv, norm in zip(self.layers, self.norms):
            h = conv(h, edges, attributes) if self.typed else conv(h, edges)
            h = norm(h).relu()
            if self.typed:
                pools.extend(torch.segment_reduce(h, op, lengths=counts) for op in ('mean', 'max'))
        if self.typed:
            return self.head(torch.cat(pools, dim=1))
        return self.head(torch.segment_reduce(h, 'sum', lengths=counts))


def auc(labels, scores):
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite ranking score')
    pos = np.asarray(labels) == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if min(n_pos, n_neg) == 0:
        raise ValueError('Source validation ROC-AUC needs both classes')
    ranks = rankdata(scores, method='average')
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.inference_mode()
def predict(model, graphs, ids):
    model.eval()
    parts = []
    for start in range(0, len(ids), BATCH):
        logits = model(*graphs.batch(ids[start:start + BATCH])).double()
        parts.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    scores = np.concatenate(parts) if parts else np.empty(0)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite frozen scores')
    return scores


def digest(path):
    with path.open('rb') as stream:
        hasher = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_state(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def run(args, out):
    data = args.run / 'data'
    roster = json.loads((data / 'roles.json').read_text())
    ids = {role: np.asarray(roster[role], dtype=np.int64) for role in ROLES}
    labels = json.loads((data / 'source_labels.json').read_text())
    expected = {str(i) for i in np.concatenate((ids['train'], ids['val']))}
    if set(labels) != expected or any(type(y) is not int or y not in (0, 1) for y in labels.values()):
        raise ValueError('Expected exactly the train and val IDs and integer binary source labels')
    graphs = GraphStore(data / 'graphs.npz', args.model == 'gine', args.device)
    all_ids = np.concatenate(list(ids.values()))
    if (len(np.unique(all_ids)) != len(all_ids) or np.any(all_ids < 0)
            or np.any(all_ids >= len(graphs.node_ptr) - 1)):
        raise ValueError('Invalid or overlapping split IDs')
    train_y = torch.tensor([labels[str(i)] for i in ids['train']], device=args.device)
    val_y = np.array([labels[str(i)] for i in ids['val']])
    if min(train_y.numel(), len(val_y)) == 0 or len(np.unique(val_y)) != 2:
        raise ValueError('Expected nonempty source train and two-class validation')

    torch.set_num_threads(args.threads)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    model = Classifier(args.model).to(args.device)
    lr, decay = (1e-4, 1e-12) if args.model == 'gin' else (1e-3, 0.)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
    shuffle = torch.Generator().manual_seed(SEED)
    inputs = {name: digest(data / name) for name in ('graphs.npz', 'roles.json', 'source_labels.json')}
    identity = dict(model=args.model, inputs=inputs, script=digest(Path(__file__)),
                    device=args.device, threads=args.threads, seed=SEED, torch=str(torch.__version__),
                    batch_size=BATCH, max_epochs=EPOCHS, patience=PATIENCE, lr=lr, weight_decay=decay)
    latest = out / 'latest.pt'
    best, history, selected_epoch, best_auc = None, [], 0, -1.
    if latest.exists():
        cp = torch.load(latest, map_location='cpu', weights_only=True)
        if cp['identity'] != identity:
            raise ValueError(f'Checkpoint inputs or settings differ in {out}')
        model.load_state_dict(cp['model'])
        optimizer.load_state_dict(cp['optimizer'])
        shuffle.set_state(cp['shuffle'])
        best, history = cp['best'], cp['history']
        selected_epoch, best_auc = cp['selected_epoch'], cp['validation_roc_auc']
    for epoch in range(len(history) + 1, EPOCHS + 1):
        if history and len(history) - selected_epoch >= PATIENCE:
            break
        start = time.monotonic()
        model.train()
        epoch_loss = torch.zeros((), device=args.device)
        for batch in torch.randperm(len(train_y), generator=shuffle).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*graphs.batch(ids['train'][batch.numpy()]))
            loss = F.cross_entropy(logits, train_y.index_select(0, batch.to(args.device)))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(batch)
        train_ce = (epoch_loss / len(train_y)).item()
        if not np.isfinite(train_ce):
            raise FloatingPointError(f'Nonfinite training CE at epoch {epoch}')
        value = auc(val_y, predict(model, graphs, ids['val']))
        if value > best_auc:
            selected_epoch, best_auc = epoch, value
            best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        history.append(dict(epoch=epoch, train_ce=train_ce, validation_roc_auc=value))
        save_state(latest, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                shuffle=shuffle.get_state(), best=best, history=history,
                                selected_epoch=selected_epoch, validation_roc_auc=best_auc))
        print(f'{args.model} epoch={epoch} train_ce={train_ce:.6f} val_auc={value:.7f} '
              f'best_epoch={selected_epoch} seconds={time.monotonic() - start:.2f}', flush=True)

    model.load_state_dict(best)
    model.requires_grad_(False).eval()
    checkpoint = out / 'selected.pt'
    if not checkpoint.exists():
        save_state(checkpoint, dict(identity=identity, model=best, selected_epoch=selected_epoch,
                                    validation_roc_auc=best_auc, history=history))
    scores = {role: dict(ids=ids[role].tolist(), score=predict(model, graphs, ids[role]).tolist())
              for role in SCORED}
    if auc(val_y, scores['val']['score']) != best_auc:
        raise RuntimeError('Frozen scores do not reproduce selected validation ROC-AUC')
    tmp = out / 'predictions.json.tmp'
    tmp.write_text(json.dumps(dict(model=args.model, selected_epoch=selected_epoch,
                                   validation_roc_auc=best_auc, scores=scores), allow_nan=False) + '\n')
    tmp.replace(out / 'predictions.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--model', required=True, choices=('gin', 'gine'))
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    out = args.run / 'models' / args.model
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, out)


if __name__ == '__main__':
    main()
