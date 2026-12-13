"""The frozen-width R1, source reference and matched V3 training paths."""
from hashlib import sha256
import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from graphcpf_context import cache_no_edge, chunks, contexts, freeze_graphs
from graphcpf_train import (Conditioner, Coordinates, Pool, adaptation_losses, condition_loss,
                             covariance, explicit_penalty, new_conditioner, optimizer_for,
                             regularized_model, schedule, update)
from pool_heads import logistic_objective
from replay import original_mean, settings
from graph import general_center


def fit_r1(config, frozen, labels):
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("R1 requires two source classes")
    x = np.column_stack((original_mean(frozen), np.ones(len(frozen))))
    penalty = np.r_[np.ones(x.shape[1] - 1), 0.]
    cfg = config["new_fit"]
    result = minimize(logistic_objective, np.zeros(x.shape[1]), args=(x, labels, np.zeros(len(x)), penalty),
                      method=cfg["solver"], jac=True, options={k: cfg[k] for k in ("maxiter", "ftol", "gtol")})
    if (not result.success or result.nit >= cfg["maxiter"] or
            any(not np.isfinite(v).all() for v in (result.x, result.fun, result.jac))):
        raise ArithmeticError(f"R1 failed after {result.nit} iterations: {result.message}")
    return result.x, {"iterations": result.nit, "status": result.status,
                      "objective": float(result.fun), "gradient_max": float(np.max(np.abs(result.jac)))}


def coordinates(frozen):
    replacement = np.stack([g.inputs.numpy().astype(np.float64).mean(axis=0) for g in frozen]).mean(axis=0)
    mu = np.stack([g.full.numpy().astype(np.float64).mean(axis=0) for g in frozen]).mean(axis=0)
    sigma = max(1e-6, float(np.sqrt(np.mean([np.square(g.full.numpy().astype(np.float64) - mu).mean()
                                           for g in frozen]))))
    return Coordinates(torch.from_numpy(replacement).float(), mu, sigma)


@torch.no_grad()
def make_pool(model, graphs, frozen, coords, head, device):
    masked = contexts(model, frozen, coords.replacement, device, 64)
    for i, g in enumerate(frozen):
        directed = g.edges
        if len(torch.unique(directed[0] * len(g.inputs) + directed[1])) != directed.shape[1] or torch.any(directed[0] == directed[1]):
            result = general_center(model, g.inputs.to(device), directed.to(device), g.attrs.to(device),
                                    coords.replacement.to(device))
            masked[i] = type(result)(result.centers.cpu(), result.masked.cpu())
    cache = cache_no_edge(frozen, masked, coords)
    return Pool(cache, original_mean(frozen) @ head[:-1] + head[-1], device), cache


def schedule_hash(steps):
    keys, lr = sha256(), sha256()
    for s, b, t, rate in steps:
        for batch in (s, b, t):
            keys.update(np.asarray([-1] if batch is None else [len(batch), *batch], dtype="<i8").tobytes())
        lr.update(np.asarray(rate, dtype="<f8").tobytes())
    return {"indices_sha256": keys.hexdigest(), "lr_sha256": lr.hexdigest(), "steps": len(steps)}


def train_reference(config, width, source, seed, pool, labels, device):
    cfg = settings(config, width)
    psi = new_conditioner({**config, "settings": cfg}, seed, device)
    w = torch.nn.Parameter(torch.zeros(width, device=device))
    opt = optimizer_for(psi, w, cfg)
    steps = tuple(schedule(len(pool), cfg, [seed, source]))
    y = torch.as_tensor(labels, device=device, dtype=torch.float64)
    trace = []
    for s, b, _, lr in steps:
        left, right = pool.batch(s), pool.batch(b)
        fit = left.z + psi(left.z)
        cls = F.binary_cross_entropy_with_logits(left.mean + covariance(left, fit) @ w, y[s])
        cond = (condition_loss(left, fit) + condition_loss(right, right.z + psi(right.z))) / 2
        loss = cls + cfg["lambda_cond"] * cond
        update(opt, loss, lr)
        trace.append(loss.detach())
    return psi.eval().requires_grad_(False), w.detach(), fit_report(trace, steps, cfg)


def fit_report(trace, steps, cfg):
    loss = torch.stack(trace).reshape(cfg["epochs"], -1).mean(dim=1).cpu().numpy()
    if not np.isfinite(loss).all():
        raise ArithmeticError("nonfinite source training")
    return {"loss": loss.tolist(), **schedule_hash(steps)}


@torch.no_grad()
def difference_error(model, pool):
    maximum = 0.
    for ids in chunks(np.arange(len(pool)), 64):
        batch = pool.batch(ids)
        diff = model.psi(batch.z) - batch.frozen
        observed = covariance(batch, diff).cpu().numpy()
        rows = []
        x, d = batch.x.cpu().double().numpy(), diff.cpu().double().numpy()
        offset = 0
        for size in batch.sizes.tolist():
            stop = offset + size
            a, b = x[offset:stop], d[offset:stop]
            rows.append(((a - a.mean(axis=0)) * (b - b.mean(axis=0))).mean(axis=0)
                        if size >= 2 else np.zeros(x.shape[1]))
            offset = stop
        maximum = max(maximum, float(np.max(np.abs(observed - np.stack(rows)))))
    return maximum


def train_adapt(config, width, source, seed, pool, labels, psi, w, *, target=None, target_id=None, use_target=False):
    cfg = settings(config, width)
    gamma = config["optimizer"]["gamma"]
    model = regularized_model(psi, w, gamma, target=use_target)
    steps = tuple(schedule(len(pool), cfg, [seed, source] if target_id is None else [seed, source, target_id],
                           None if target is None else len(target)))
    y = torch.as_tensor(labels, device=w.device, dtype=torch.float64)
    max_init = 0.
    with torch.no_grad():
        for data in (pool,) if target is None else (pool, target):
            for ids in chunks(np.arange(len(data)), 64):
                batch = data.batch(ids)
                max_init = max(max_init, float((model.margin(batch, *model.branch(batch)) -
                                                batch.frozen_margin).abs().max()))
    if max_init >= config["numerics"]["init_error"]:
        raise ArithmeticError(f"V3 initial margin error: {max_init}")
    opt = optimizer_for(model.psi, model.u, cfg)
    trace = []
    for s, b, t, lr in steps:
        second = target.batch(t) if use_target else pool.batch(b)
        cls, cond, _ = adaptation_losses(model, pool.batch(s), second, y[s])
        loss = cls + cfg["lambda_cond"] * cond + explicit_penalty(model, gamma)
        update(opt, loss, lr)
        trace.append(loss.detach())
    report = fit_report(trace, steps, cfg)
    error = difference_error(model, pool)
    if error >= config["numerics"]["difference_error"]:
        raise ArithmeticError(f"V3 covariate difference FP64 error: {error}")
    return model.eval().requires_grad_(False), {**report, "init_error": max_init, "difference_error": error}


def state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def restore(config, width, device, row):
    cfg = settings(config, width)
    psi = Conditioner(cfg).to(device)
    psi.load_state_dict(row["psi"], strict=True)
    psi.eval().requires_grad_(False)
    w = row["w"].to(device)
    b = regularized_model(psi, w, config["optimizer"]["gamma"], target=False)
    b.load_state_dict(row["b"], strict=True)
    return psi, w, b.eval().requires_grad_(False)
