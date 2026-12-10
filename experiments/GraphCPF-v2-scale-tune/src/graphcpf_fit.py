"""Source-only fitting, width-specific settings and fold-local quantities."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.nn import functional as F

from graphcpf_context import chunks, freeze_graphs, make_source
from graphcpf_data import batch_graphs


def settings_for(plan, width, recipe):
    return {**plan["graphcpf"], "d": width, "no_edge_hidden_dim": 7 * width // 4,
            "epochs": recipe["epochs"], "gamma_R": recipe["gamma_R"],
            "lambda_cond": recipe["lambda"], "wd_psi": recipe["wd_psi"]}


def logits(margins):
    return np.column_stack((np.zeros(len(margins)), margins))


def fit_mean_head(means, labels, settings):
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("the source Mean head requires both classes")
    x = np.asarray(means, dtype=np.float64)
    c = settings["a_mu_C"]

    def objective(weights):
        margin = x @ weights[:-1] + weights[-1]
        error = expit(margin) - labels
        penalty = (weights[:-1] @ weights[:-1]) / (2 * c)
        loss = np.logaddexp(0, np.where(labels == 1, -margin, margin)).sum() + penalty
        return loss, np.r_[x.T @ error + weights[:-1] / c, error.sum()]

    maximum = settings["a_mu_max_iter"]
    result = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": maximum, "ftol": 1e-12})
    if not np.isfinite(result.x).all() or (not result.success and result.nit < maximum):
        raise ArithmeticError(f"source logistic probe failed: {result.message}")
    return result.x


@dataclass(frozen=True)
class CenterStatistics:
    replacement: torch.Tensor
    mu2: np.ndarray
    sigma2: float

    def snapshot(self):
        return {"replacement": self.replacement, "mu2": torch.from_numpy(self.mu2), "sigma2": self.sigma2}

    @classmethod
    def restore(cls, data):
        return cls(data["replacement"], data["mu2"].numpy(), data["sigma2"])


def source_statistics(frozen, settings):
    replacement = torch.stack([g.inputs.double().mean(dim=0) for g in frozen]).mean(dim=0).float()
    states = [g.full.numpy().astype(np.float64) for g in frozen]
    mean = np.stack([h.mean(axis=0) for h in states]).mean(axis=0)
    sigma = float(np.sqrt(np.mean([np.square(h - mean).mean() for h in states])))
    return CenterStatistics(replacement, mean, max(settings["sigma_min"], sigma))


def fit_source(graphs, labels, plan, seed, device):
    # The v1 loop uses a fresh seeded GINE, a NumPy permutation per epoch,
    # unweighted CE, and constant AdamW. The width is the stage-2 intervention.
    settings = plan["source_train"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_source(plan, 128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    y = torch.as_tensor(labels, device=device)
    trace = []
    for _ in range(settings["epochs"]):
        total = 0.
        for ids in chunks(rng.permutation(len(graphs)), settings["batch_size"]):
            batch = batch_graphs([graphs[i] for i in ids], device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[torch.as_tensor(ids, device=device)])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        trace.append(total / len(graphs))
    return model.freeze(), trace


def freeze_source(model, graphs, device):
    return freeze_graphs(model, graphs, 64, device)


@torch.no_grad()
def a0_logits(model, frozen, device):
    outputs = []
    for group in chunks(frozen, 64):
        sizes = tuple(len(g.full) for g in group)
        outputs.append(model.classify(torch.cat([g.full for g in group]).to(device), sizes).cpu().numpy())
    return np.concatenate(outputs)
