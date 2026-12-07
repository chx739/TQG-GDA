"""Read fixed TU domains and train one model per source and seed."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_mean_pool


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
REPO = ROOT.parents[1]
RAW = Path("/home/hxchen/research/GDA/TQG/data/Mutagenicity_official_20261026/Mutagenicity/raw")
IDX = [REPO / "data" / f"idx_Mutagenicity_{i}.npy" for i in range(4)]
DEVICE = "cuda"
SEEDS = (0, 1, 2)


def raw_file(field):
    return RAW / f"Mutagenicity_{field}.txt"


def labels(ids, authorized):
    """Read only authorized two-byte records (digit and LF) from the TU label file."""
    ids = np.asarray(ids)
    assert np.isin(ids, authorized).all()
    with raw_file("graph_labels").open("rb", buffering=0) as handle:
        assert os.fstat(handle.fileno()).st_size == 2 * 4337
        codes = [os.pread(handle.fileno(), 2, 2 * int(i)) for i in ids]
    assert all(code in (b"0\n", b"1\n") for code in codes)
    return np.array([code[0] - ord("0") for code in codes])


class Inputs:
    def __init__(self):
        def load(field, **kwargs):
            return np.loadtxt(raw_file(field), dtype=np.int64, **kwargs)

        owner = load("graph_indicator") - 1
        atom = load("node_labels")
        edge = load("A", delimiter=",") - 1
        bond = load("edge_labels")
        self.domains = [np.load(p, allow_pickle=False) for p in IDX]
        assert np.array_equal(np.sort(np.concatenate(self.domains)), np.arange(4337))
        assert len(edge) == len(bond) and np.array_equal(owner[edge[:, 0]], owner[edge[:, 1]])
        assert np.array_equal(np.unique(atom), np.arange(14))
        assert np.array_equal(np.unique(bond), np.arange(3))
        bounds = np.searchsorted(owner, np.arange(4338))
        self.size = np.diff(bounds)
        erows = np.argsort(owner[edge[:, 0]], kind="stable")
        edge, bond = edge[erows], bond[erows]
        ebounds = np.searchsorted(owner[edge[:, 0]], np.arange(4338))
        self.edge_size = np.diff(ebounds) // 2
        for left, right in zip(self.domains, self.domains[1:]):
            assert self.edge_size[left].min() >= self.edge_size[right].max()
        self.graphs, self.chem = [], []
        for gid in range(4337):
            start, end = bounds[gid:gid+2]
            lo, hi = ebounds[gid:gid+2]
            pairs = edge[lo:hi] - start
            types = bond[lo:hi]
            choose = pairs[:, 0] < pairs[:, 1]
            assert choose.sum() * 2 == len(pairs)
            assert len(np.unique(pairs, axis=0)) == len(pairs)
            self.chem.append((atom[start:end], pairs[choose], types[choose]))
            self.graphs.append(Data(
                x=F.one_hot(torch.from_numpy(atom[start:end]), 14).float(),
                edge_index=torch.from_numpy(pairs.T.copy()),
                edge_attr=F.one_hot(torch.from_numpy(types), 3).float(),
            ))

    def batch(self, ids, y=None):
        graphs = [self.graphs[i] for i in ids]
        batch = Batch.from_data_list(graphs).to(DEVICE)
        if y is not None:
            batch.y = torch.as_tensor(y, device=DEVICE)
        return batch


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            GINEConv(nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 128)), edge_dim=3)
            for n in (14, 128, 128)
        )
        self.readout = nn.Linear(128, 2)

    @property
    def last(self):
        return self.layers[-1].nn[-1]

    def forward(self, batch):
        h = batch.x
        for layer in self.layers:
            h = layer(h, batch.edge_index, batch.edge_attr).relu()
        return self.readout(global_mean_pool(h, batch.batch, size=batch.num_graphs))


def checkpoint(seed, source):
    return CACHE / f"seed{seed}_M{source}.pt"


def train(data, seed, source):
    path = checkpoint(seed, source)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    roster = data.domains[source]
    y = labels(roster, roster)
    valid = []
    for cls in (0, 1):
        group = rng.permutation(np.flatnonzero(y == cls))
        valid.extend(group[:round(len(group) * 0.15)])
    valid = np.sort(valid)
    fit = np.setdiff1d(np.arange(len(roster)), valid)
    # Fixed graph batches are shuffled as entire batches at each epoch.
    batches = [data.batch(roster[ix], y[ix]) for ix in np.array_split(
        rng.permutation(fit), int(np.ceil(len(fit) / 128))
    )]
    validation = data.batch(roster[valid], y[valid])
    model = Model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    best = float("inf")
    start = perf_counter()
    for epoch in range(1, 101):
        model.train()
        for ix in rng.permutation(len(batches)):
            batch = batches[ix]
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(batch), batch.y).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = F.cross_entropy(model(validation), validation.y).item()
        assert np.isfinite(value)
        if value < best:
            best, best_epoch = value, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 20:
            break
    temp = path.with_suffix(".tmp")
    torch.save(dict(state=state, fit=roster[fit].tolist(), val=roster[valid].tolist(),
                    best_epoch=best_epoch, epochs=epoch, val_nll=best), temp)
    temp.replace(path)
    print(f"TRAIN seed={seed} M{source} best={best_epoch}/{epoch} nll={best:.4f} {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    torch.set_float32_matmul_precision("high")
    started = perf_counter()
    data = Inputs()
    for seed in SEEDS:
        for source in range(4):
            train(data, seed, source)
    (CACHE / "train_time.json").write_text(json.dumps(perf_counter() - started))
