"""Source-only fitting and frozen inference for the SCDA S1 GINE."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool


class SourceGINE(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config["pooling"] != "global_add_pool":
            raise ValueError("SCDA S1 requires sum pooling")
        hidden = config["hidden"]
        widths = [14] + [hidden] * config["layers"]
        self.layers = nn.ModuleList(
            GINEConv(nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                     edge_dim=config["edge_dim"])
            for dim in widths[:-1]
        )
        self.readout = nn.Linear(hidden, 2)

    def embed(self, batch):
        x = batch.x
        for layer in self.layers:
            x = layer(x, batch.edge_index, batch.edge_attr).relu()
        return global_add_pool(x, batch.batch, size=batch.num_graphs)

    def forward(self, batch):
        return self.readout(self.embed(batch))


def stratified_split(roster, labels, fraction, seed):
    y = np.asarray([labels[int(i)] for i in roster])
    rng = np.random.default_rng(seed)
    negatives, positives = [rng.permutation(roster[y == value]) for value in (0, 1)]
    n_val = math.ceil(len(roster) * fraction)
    low, high = max(1, n_val - len(negatives) + 1), min(n_val - 1, len(positives) - 1)
    if len(negatives) < 2 or len(positives) < 2 or low > high:
        raise ValueError("source split requires both classes in training and validation")
    n_positive = min(high, max(low, round(n_val * len(positives) / len(roster))))
    n_negative = n_val - n_positive
    fit = rng.permutation(np.concatenate((negatives[n_negative:], positives[n_positive:])))
    val = rng.permutation(np.concatenate((negatives[:n_negative], positives[:n_positive])))
    return fit, val


def fit_source(graphs, roster, labels, config, seed, device):
    if set(labels) != set(roster):
        raise PermissionError("training label roster crosses the source boundary")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision(config["float32_matmul_precision"])
    fit, val = stratified_split(roster, labels, config["val_fraction"], seed)

    def loader(ids, shuffle=False):
        examples = [graphs[int(i)].clone() for i in ids]
        for graph, i in zip(examples, ids):
            graph.y = torch.tensor([labels[int(i)]], dtype=torch.long)
        return DataLoader(examples, batch_size=config["batch_size"], shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed))

    source_train, source_val = loader(fit, shuffle=True), loader(val)
    model = SourceGINE(config).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["wd"],
                                 fused=config["fused_adam"])
    best, best_nll, best_accuracy, best_epoch = None, float("inf"), 0.0, 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        for batch in source_train:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y)
            if not math.isfinite(loss.item()):
                raise ArithmeticError("non-finite source training loss")
            loss.backward()
            optimizer.step()

        model.eval()
        loss_sum, correct = 0.0, 0
        with torch.inference_mode():
            for batch in source_val:
                batch = batch.to(device)
                logits = model(batch)
                if not torch.isfinite(logits).all():
                    raise ArithmeticError("non-finite source validation logits")
                loss_sum += F.cross_entropy(logits, batch.y, reduction="sum").item()
                correct += (logits.argmax(dim=1) == batch.y).sum().item()
        val_nll = loss_sum / len(val)
        if not math.isfinite(val_nll):
            raise ArithmeticError("non-finite source validation NLL")
        accuracy = correct / len(val)
        if val_nll < best_nll:
            best = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            best_nll, best_accuracy, best_epoch = val_nll, accuracy, epoch
        if epoch - best_epoch >= config["patience"]:
            break
    if best is None:
        raise ValueError("source training produced no checkpoint")
    return {"state": best, "fit": fit.tolist(), "val": val.tolist(),
            "best_epoch": best_epoch, "epochs": epoch, "val_nll": best_nll, "val_accuracy": best_accuracy}


def extract_frozen(graphs, state, config, device):
    model = SourceGINE(config).to(device=device, dtype=torch.float64).requires_grad_(False).eval()
    model.load_state_dict(state, strict=True)
    loader = DataLoader(graphs, batch_size=config["batch_size"], shuffle=False)
    features, native = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            batch.x, batch.edge_attr = batch.x.double(), batch.edge_attr.double()
            h = model.embed(batch)
            y = model.readout(h)
            features.append(h.cpu())
            native.append((y[:, 1] - y[:, 0]).cpu())
    return (torch.cat(features), torch.cat(native),
            model.readout.weight.detach().cpu(), model.readout.bias.detach().cpu())
