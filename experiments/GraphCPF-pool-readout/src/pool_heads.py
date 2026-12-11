"""Upstream pools, frozen source-only features, and binary FP64 fitting."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from graphcpf_context import chunks
from graphcpf_data import batch_graphs
from graphcpf_entry import node_vocabularies
from graphcpf_model import SourceGINE, mean_max

UPSTREAM = ("U0", "U1", "U2", "U3")
HEADS = ("R1", "R2", "R3", "R4")
GRID = tuple((u, r) for u in ("U1", "U2", "U0", "U3") for r in ("R2", "R1", "R3", "R4"))
FULL_HEADS = ("R0", *HEADS, "R3_shared_scale")
TEMPERATURE_KEY = "V3_g0p01_C_T"
TEMPERATURE_COMBOS = (("U1", "R2"), ("U0", "R1"))
MAXITER = 1000
SOLVER = {"maxiter": MAXITER, "ftol": 1e-12, "gtol": 1e-6}
NEW_FIT = {"solver": "L-BFGS-B", "C": 1., **SOLVER}
TEMPERATURE = {"solver": "L-BFGS-B", "parameter": "inverse_temperature", "bounds": [.1, 10.],
               "maxiter": 1000, "ftol": 1e-15, "gtol": 1e-10, "folds": 5, "seed": 81011,
               "key": TEMPERATURE_KEY}
CV_LOCK = {"acc_tolerance_pp": .15, "nll_tolerance": 1e-12,
           "upstream_order": ["U1", "U2", "U0", "U3"], "readout_order": ["R2", "R1", "R3", "R4"]}


def validate_numerics(plan):
    if (plan["new_fit"], plan["temperature"], plan["cv_lock"]) != (NEW_FIT, TEMPERATURE, CV_LOCK):
        raise ValueError("plan does not match the preregistered solvers and lock rule")


def upstream_pool(h, sizes, arm):
    if arm == "U0":
        return mean_max(h, sizes)
    if arm not in UPSTREAM or not sizes or min(sizes) < 1:
        raise ValueError("invalid upstream arm or graph sizes")
    length = torch.as_tensor(sizes, device=h.device)
    values = torch.segment_reduce(h, "sum", lengths=length, unsafe=True)
    if arm != "U3":
        values = values / length.to(h.dtype).sqrt()[:, None]
    if arm == "U1":
        values = torch.cat((values, torch.stack([chunk.amax(dim=0) for chunk in h.split(sizes)])), dim=1)
    return values


class GINE(SourceGINE):
    def __init__(self, plan, arm):
        super().__init__([len(v) for v in node_vocabularies(plan)],
                         [len(v) for v in plan["edge_categories"]], 64)
        self.arm = arm
        if arm in ("U2", "U3"):
            self.C0 = nn.Linear(64, 2)

    def classify(self, node_repr, sizes):
        return self.C0(upstream_pool(node_repr, sizes, self.arm))


def batch_order(size, seed, epochs, batch_size):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        yield tuple(chunks(rng.permutation(size), batch_size))


def train_backbone(plan, arm, graphs, labels, seed, device):
    cfg = plan["source_train"]
    torch.manual_seed(seed)
    model = GINE(plan, arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    trace = []
    for epoch in batch_order(len(graphs), seed, cfg["epochs"], cfg["batch_size"]):
        total = 0.
        for ids in epoch:
            batch = batch_graphs([graphs[i] for i in ids], device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[torch.as_tensor(ids, device=device)])
            value = float(loss.detach())
            if not np.isfinite(value):
                raise ArithmeticError(f"nonfinite {arm} source loss")
            loss.backward()
            optimizer.step()
            total += value * len(ids)
        trace.append(total / len(graphs))
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError(f"nonfinite {arm} checkpoint")
    return model.freeze(), trace


@torch.no_grad()
def native_margins(model, graphs, device):
    rows = []
    for part in chunks(graphs, 64):
        out = model(batch_graphs(part, device))
        rows.append((out[:, 1].double() - out[:, 0].double()).cpu().numpy().astype(np.float64))
    return np.concatenate(rows)


def raw_features(frozen, mu):
    rows = [g.full.numpy().astype(np.float64) for g in frozen]
    sizes = np.array([len(row) for row in rows])[:, None]
    total = np.stack([row.sum(axis=0) for row in rows])
    centered = total - sizes * mu
    return {"R1": total / sizes, "R2": centered / np.sqrt(sizes),
            "R3": total / np.sqrt(sizes), "R4": centered}


def rms(values):
    return max(1e-6, float(np.sqrt(np.square(values).mean())))


@dataclass(frozen=True)
class Readout:
    mu: np.ndarray
    scales: dict

    @classmethod
    def from_source(cls, frozen):
        mu = np.stack([g.full.numpy().astype(np.float64).mean(axis=0) for g in frozen]).mean(axis=0)
        rows = raw_features(frozen, mu)
        scales = {r: rms(rows["R1"]) / rms(rows[r]) for r in HEADS}
        return cls(mu, {**scales, "R3_shared_scale": scales["R2"]})

    def features(self, frozen):
        rows = raw_features(frozen, self.mu)
        rows["R3_shared_scale"] = rows["R3"]
        return {key: values * self.scales[key] for key, values in rows.items()}


def logistic_objective(theta, x, y, offset, penalty):
    margin = offset + x @ theta
    loss = np.logaddexp(0, np.where(y == 1, -margin, margin)).sum()
    return loss + .5 * ((theta * penalty) @ theta), x.T @ (expit(margin) - y) + penalty * theta


def fit_logistic(design, labels, *, offset=None, intercept=True, solver=NEW_FIT):
    x, y = np.asarray(design, dtype=np.float64), np.asarray(labels)
    offset = np.zeros(len(x)) if offset is None else np.asarray(offset, dtype=np.float64)
    if (x.ndim != 2 or not len(x) or offset.shape != (len(x),) or y.shape != offset.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(x).all() or not np.isfinite(offset).all()):
        raise ValueError("invalid logistic inputs")
    if intercept:
        if len(np.unique(y)) != 2:
            raise ValueError("free intercept requires both source classes")
        x = np.column_stack((x, np.ones(len(x))))
    penalty = np.full(x.shape[1], 1 / solver["C"])
    if intercept:
        penalty[-1] = 0.
    args = x, y, offset, penalty
    result = minimize(logistic_objective, np.zeros(x.shape[1]), args=args, jac=True,
                      method=solver["solver"], options={k: solver[k] for k in SOLVER})
    if (not result.success or not 0 <= result.nit < solver["maxiter"] or
            not all(np.isfinite(x).all() for x in (result.fun, result.x, result.jac))):
        raise ArithmeticError(f"L-BFGS failure: {result.message}, nit={result.nit}")
    value, grad = logistic_objective(result.x, *args)
    if not np.isfinite(value) or not np.isfinite(grad).all():
        raise ArithmeticError("nonfinite recomputed L-BFGS endpoint")
    return result.x


def margins(features, head):
    return features @ head[:-1] + head[-1]


def split_by_edges(ids, edges):
    order = np.lexsort((ids, edges))
    return tuple(np.array_split(order, 2))


def select_local(grid):
    if set(grid) != set(GRID) or not np.isfinite(list(grid.values())).all():
        raise ValueError("invalid lock grid")
    acc = max(row[0] for row in grid.values())
    candidates = [key for key in GRID if grid[key][0] >= acc - CV_LOCK["acc_tolerance_pp"]]
    best_nll = min(grid[key][1] for key in candidates)
    return next(key for key in candidates if grid[key][1] <= best_nll + CV_LOCK["nll_tolerance"])


def nll(m, y):
    return float(np.logaddexp(0, np.where(y == 1, -m, m)).mean())


def temperature(margins, labels, settings=TEMPERATURE):
    m, y = np.asarray(margins, dtype=np.float64), np.asarray(labels)
    if (m.ndim != 1 or not len(m) or not np.isfinite(m).all() or
            y.shape != m.shape or not np.isin(y, [0, 1]).all()):
        raise ValueError("invalid OOF predictions")

    def objective(x):
        scaled = x[0] * m
        return (np.logaddexp(0, np.where(y == 1, -scaled, scaled)).sum(),
                np.array([m @ (expit(scaled) - y)]))

    low, high = settings["bounds"]
    result = minimize(objective, np.array([1.]), method=settings["solver"], jac=True,
                      bounds=[(1 / high, 1 / low)], options={k: settings[k] for k in SOLVER})
    if (not result.success or result.nit >= settings["maxiter"] or
            not all(np.isfinite(v).all() for v in (result.x, result.fun, result.jac))):
        raise ArithmeticError(f"temperature L-BFGS-B failure: {result.message}, nit={result.nit}")
    optimum = float(1 / result.x[0])
    if not low <= optimum <= high:
        raise ArithmeticError("temperature escaped its preregistered bounds")
    return optimum
