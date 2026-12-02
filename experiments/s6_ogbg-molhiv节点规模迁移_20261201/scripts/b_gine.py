"""S6B same-input GINE trained from scratch on the frozen H1 split."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv

import neural


METHOD = "gine_same"
RATE = 1e-3


class ProjectedGraphs(neural.GraphStore):
    def __init__(self, path, device):
        super().__init__(path, use_bonds=True, device=device)
        self.x = self.x[:, :1].copy()
        self.bonds = self.bonds[:, :1].copy()


def pool_meanmax(h, counts):
    # scatter_reduce distributes either sign of gradient equally across ties.
    group = torch.repeat_interleave(torch.arange(len(counts), device=h.device), counts)
    maximum = h.new_full((len(counts), h.shape[1]), -torch.inf).scatter_reduce(
        0, group[:, None].expand_as(h), h, reduce="amax", include_self=True)
    return torch.segment_reduce(h, "mean", lengths=counts), maximum


class GINE(nn.Module):
    """Two GINE layers with a mean/max readout from each layer."""
    def __init__(self):
        super().__init__()
        width = neural.WIDTH
        self.atoms = nn.Embedding(neural.ATOM_DIMS[0], width)
        nn.init.xavier_uniform_(self.atoms.weight)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(2):
            mlp = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                                nn.ReLU(), nn.Linear(width, width))
            self.layers.append(GINEConv(mlp, edge_dim=neural.BOND_DIMS[0], train_eps=True))
            self.norms.append(nn.LayerNorm(width))
        self.head = nn.Linear(4 * width, 2)

    def forward(self, x, edges, bonds, counts):
        h = self.atoms(x[:, 0])
        attributes = F.one_hot(bonds[:, 0], neural.BOND_DIMS[0]).to(h)
        pooled = []
        for conv, norm in zip(self.layers, self.norms):
            h = norm(conv(h, edges, attributes)).relu()
            pooled.extend(pool_meanmax(h, counts))
        return self.head(torch.cat(pooled, dim=1))


def run(data, out, device, threads):
    roster = json.loads((data / "roles.json").read_bytes())
    ids = {k: np.asarray(roster[k], dtype=np.int64) for k in neural.ROLES}
    graphs = ProjectedGraphs(data / "graphs.npz", device)
    all_ids = np.concatenate(list(ids.values()))
    if (set(roster) != set(neural.ROLES) or len(np.unique(all_ids)) != len(all_ids)
            or np.any(all_ids < 0) or np.any(all_ids >= len(graphs.node_ptr) - 1)):
        raise ValueError("Expected disjoint native train, val and target rosters")
    labels = json.loads((data / "source_labels.json").read_bytes())
    if (set(labels) != {str(i) for i in np.concatenate((ids["train"], ids["val"]))}
            or any(type(y) is not int or y not in (0, 1) for y in labels.values())):
        raise ValueError("Expected binary labels for exactly the source IDs")
    y_train = torch.tensor([labels[str(i)] for i in ids["train"]], device=device)
    y_val = np.asarray([labels[str(i)] for i in ids["val"]])
    if not len(y_train) or set(y_val) != {0, 1}:
        raise ValueError("Empty training split or undefined validation ROC-AUC")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(neural.SEED)
    model = GINE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    shuffle = torch.Generator().manual_seed(neural.SEED)
    identity = dict(model=METHOD, seed=neural.SEED, lr=RATE, weight_decay=0,
                    batch_size=neural.BATCH, max_epochs=neural.EPOCHS, patience=neural.PATIENCE,
                    width=neural.WIDTH, atom_columns=[0], bond_columns=[0], device=device,
                    threads=threads, torch=str(torch.__version__), script=neural.digest(Path(__file__)),
                    utilities=neural.digest(Path(neural.__file__)),
                    inputs={n: neural.digest(data / n) for n in ("graphs.npz", "roles.json", "source_labels.json")})
    latest = out / "latest.pt"
    selected = out / "selected.pt"
    history, epoch_best, auc_best, best = [], 0, -1., None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Same-feature GINE resume identity differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        shuffle.set_state(state["shuffle"])
        best, history = state["best"], state["history"]
        epoch_best, auc_best = state["selected_epoch"], state["validation_roc_auc"]
    elif selected.exists():
        raise FileExistsError("Existing selected GINE checkpoint is missing its training history")
    for epoch in range(len(history) + 1, neural.EPOCHS + 1):
        if history and len(history) - epoch_best >= neural.PATIENCE:
            break
        begin = time.monotonic()
        model.train()
        epoch_ce = torch.zeros((), device=device)
        for positions in torch.randperm(len(y_train), generator=shuffle).split(neural.BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*graphs.batch(ids["train"][positions.numpy()]))
            loss = F.cross_entropy(logits, y_train.index_select(0, positions.to(device)))
            loss.backward()
            optimizer.step()
            epoch_ce += len(positions) * loss.detach()
        train_ce = float(epoch_ce / len(y_train))
        if not np.isfinite(train_ce):
            raise FloatingPointError(f"Invalid train loss at epoch {epoch}")
        value = neural.auc(y_val, neural.predict(model, graphs, ids["val"]))
        if value > auc_best:
            epoch_best, auc_best = epoch, value
            best = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        history.append(dict(epoch=epoch, train_ce=train_ce, validation_roc_auc=value))
        neural.save_state(latest, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                      shuffle=shuffle.get_state(), best=best, history=history,
                                      selected_epoch=epoch_best, validation_roc_auc=auc_best))
        print(f"{METHOD} epoch={epoch} train_ce={train_ce:.6f} val_auc={value:.7f} "
              f"best_epoch={epoch_best} seconds={time.monotonic()-begin:.2f}", flush=True)

    if selected.exists():
        state = torch.load(selected, map_location="cpu", weights_only=True)
        if (state["identity"] != identity or state["selected_epoch"] != epoch_best
                or state["history"] != history or state["validation_roc_auc"] != auc_best
                or any(not torch.equal(state["model"][k], v) for k, v in best.items())):
            raise ValueError("Archived selected GINE differs from training state")
    else:
        neural.save_state(selected, dict(identity=identity, model=best, history=history,
                                         selected_epoch=epoch_best, validation_roc_auc=auc_best))
    model.load_state_dict(best)
    model.eval().requires_grad_(False)
    scores = {role: dict(ids=ids[role].tolist(), score=neural.predict(model, graphs, ids[role]).tolist())
              for role in neural.SCORED}
    if neural.auc(y_val, scores["val"]["score"]) != auc_best:
        raise ValueError("Frozen GINE prediction disagrees with source validation")
    result = dict(model=METHOD, selected_epoch=epoch_best, validation_roc_auc=auc_best,
                  score_type="log_odds", checkpoint_sha256=neural.digest(selected), scores=scores)
    path = out / "predictions.json"
    if path.exists():
        if json.loads(path.read_bytes()) != result:
            raise ValueError("Archived GINE predictions differ")
    else:
        tmp = out / "predictions.json.tmp"
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Frozen phase A data directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.out.resolve().is_relative_to(args.data.resolve().parent):
        raise ValueError("Choose an output directory outside the frozen phase A run")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.data, args.out, args.device, args.threads)


if __name__ == "__main__":
    main()
