"""FP64 head parameterization, constraints and loss functions."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn import functional as F


DTYPE = torch.float64


@dataclass(frozen=True)
class Graphs:
    z: torch.Tensor
    q: torch.Tensor
    old: torch.Tensor
    native: torch.Tensor | None = None

    def subset(self, rows):
        return Graphs(self.z[rows], self.q[rows], self.old[rows],
                      None if self.native is None else self.native[rows])

    @property
    def source_margin(self):
        return self.old if self.native is None else self.native


@dataclass(frozen=True)
class Unit:
    source: Graphs
    validation: Graphs
    target: Graphs
    y: torch.Tensor
    y_val: torch.Tensor
    s: torch.Tensor
    u: torch.Tensor
    b: torch.Tensor
    source_pairs: torch.Tensor
    target_pairs: torch.Tensor
    anchor: dict
    equivalence: dict
    fallback: str | None


def tensor(values):
    return torch.as_tensor(values, dtype=DTYPE)


def rms(values):
    return values.square().mean().sqrt()


def ce(margin, y):
    # Algebraically softplus(margin) - y*margin, without cancellation for y=1.
    return F.softplus((1 - 2 * y) * margin)


def variance(margin):
    shifted = margin - margin[0]
    return (shifted - shifted.mean()).square().mean()


def central(graphs, s, u, b):
    return s * (graphs.z @ u) + b


def size_coordinates(sizes, log_anchor):
    if not torch.isfinite(sizes).all() or (sizes[:, 0] < 1).any() or (sizes[:, 1] < 0).any():
        raise ValueError("invalid graph sizes")
    logs = torch.stack((sizes[:, 0].log(), sizes[:, 1].log1p()), dim=1)
    r = logs - log_anchor
    return r / (1 + r.square().sum(dim=1, keepdim=True)).sqrt()


def sample_pairs(n, count, seed):
    if n < 2:
        raise ValueError("pair sampling needs at least two graphs")
    total = n * (n - 1) // 2
    # Row i in the upper triangle starts at offset i*(2*n-i-1)/2.
    offsets = np.arange(n, dtype=np.int64)
    offsets *= (2 * n - offsets - 1)
    offsets //= 2
    ranks = np.random.default_rng(seed).choice(total, min(count, total), replace=False)
    left = np.searchsorted(offsets, ranks, side="right") - 1
    right = left + 1 + ranks - offsets[left]
    return torch.from_numpy(np.stack((left, right), axis=1))


def seeded(plan, key, identity, repeat=None):
    base = plan["rng"][key]
    if repeat is not None:
        base = base[repeat]
    # Source-only random paths use a two-part identity without the target ID.
    return int(np.random.SeedSequence([base, *identity]).generate_state(1)[0])


def make_unit(h, sizes, labels, weight, bias, plan, identity, native=None):
    cfg = plan["algorithm"]
    h = tuple(map(tensor, h))
    sizes = tuple(map(tensor, sizes))
    weight, bias = tensor(weight), tensor(bias)
    y, y_val = map(tensor, labels)
    if not all(torch.isfinite(x).all() for x in (*h, weight, bias)):
        raise ValueError("nonfinite frozen features or head")
    if any(set(t.tolist()) != {0, 1} for t in (y, y_val)):
        raise ValueError("both classes are required in each GINE source split")
    mu = h[0].mean(dim=0)
    sigma = rms(h[0] - mu)
    w_h = weight[1] - weight[0]
    b_h = bias[1] - bias[0]
    s = torch.linalg.vector_norm(sigma * w_h)
    b = b_h + w_h @ mu
    fallback = None
    if not torch.isfinite(sigma) or sigma <= 0:
        fallback = "source_rms_parameterization"
    elif not torch.isfinite(s) or s <= 0:
        fallback = "head_norm_parameterization"
    scale = sigma if torch.isfinite(sigma) and sigma > 0 else 1.0
    u = sigma * w_h / s if fallback is None else torch.zeros_like(w_h)
    log_anchor = torch.stack((sizes[0][:, 0].log().mean(), sizes[0][:, 1].log1p().mean()))
    graphs = tuple(Graphs((x - mu) / scale, size_coordinates(sz, log_anchor), x @ w_h + b_h,
                          None if native is None else tensor(native[i]))
                   for i, (x, sz) in enumerate(zip(h, sizes)))
    old_logits = F.linear(h[0], weight, bias)
    old = graphs[0].old
    ce_errors = torch.stack((
        (F.cross_entropy(old_logits, y.long(), reduction="none") - (F.softplus(old) - y * old)),
        (ce(old, y) - (F.softplus(old) - y * old)),
    )).abs().max().item()
    logits_error = (old_logits[:, 1] - old_logits[:, 0] - old).abs().max().item()
    if not (ce_errors < 1e-8 and logits_error < 1e-8):
        raise ArithmeticError("E0-a FP64 binary logit/CE equivalence failed")
    margin_errors, v_extended, v_centered, verified_ref = None, None, None, None
    native_errors = None if native is None else [
        (tensor(m) - g.old).abs().max().item() for m, g in zip(native, graphs)]
    if native_errors is not None and not max(native_errors) < 1e-8:
        raise ArithmeticError("E0-a FP64 frozen GINE forward margin equivalence failed")
    if fallback is None:
        margin_errors = [max((central(g, s, u, b) - m).abs().max().item() for m in (g.old, g.source_margin))
                         for g in graphs]
        if not max(margin_errors) < 1e-8:
            raise ArithmeticError("E0-a FP64 margin reparameterization failed")
        v_actual = variance(central(graphs[2], s, u, b)).item()
        verified_ref = v_actual
        if v_actual <= 100 * cfg["eps"]:
            wide = np.longdouble
            wide_h = h[2].numpy().astype(wide)
            old_wide = (wide_h - wide_h[0]) @ w_h.numpy().astype(wide)
            v_extended = float(np.var(old_wide, dtype=wide))
            v_centered = variance(central(graphs[2], s, u, torch.zeros_like(b))).item()
            if v_extended <= 100 * cfg["eps"]:
                fallback = "target_reference_variance"
            elif not np.isclose(v_centered, v_extended, rtol=1e-5, atol=0):
                fallback = "target_reference_variance_fp64_unstable"
            elif not np.isclose(v_actual, v_centered, rtol=1e-5, atol=0):
                # A stable centered variance alone cannot restore an ordering
                # that rounded to constant in the actual FP64 inference margins.
                fallback = "target_inference_margin_fp64_unstable"
            else:
                verified_ref = v_extended
    return Unit(*graphs, y, y_val, s, u, b,
                sample_pairs(len(y), cfg["pair_count"], seeded(plan, "source_pairs", identity[:2])),
                sample_pairs(len(graphs[2].old), cfg["pair_count"], seeded(plan, "target_pairs", identity)),
                {"mean": mu, "rms": sigma.item(), "nodes": log_anchor[0].exp().item(),
                 "edges_plus_one": log_anchor[1].exp().item()},
                {"max_margin_error_by_role": margin_errors, "max_ce_error": ce_errors,
                 "max_logit_margin_error": logits_error, "max_gine_fp64_forward_error_by_role": native_errors,
                 "reference_variance_fp64": variance(graphs[2].old).item(),
                 "verified_target_reference_variance": verified_ref,
                 "reference_variance_extended": v_extended,
                 "reference_variance_centered_fp64": v_centered}, fallback)


def shuffled(graphs, seed):
    rows = np.random.default_rng(seed).permutation(len(graphs.old))
    return replace(graphs, q=graphs.q[rows])


def offset(graphs, s, a):
    if a.ndim == 1:
        return s * (graphs.z @ a)
    return s * ((graphs.z @ a) * graphs.q).sum(dim=1)


def group_harm(graphs, y, s, u, b, a):
    m = central(graphs, s, u, b)
    change = offset(graphs, s, a)
    signs = m.new_tensor([1, -1])[:, None]
    damage = (ce(m + signs * change, y) - ce(m, y)).clamp_min(0)
    return torch.stack([damage[:, y == label].mean(dim=1) for label in (0, 1)], dim=1)


@torch.no_grad()
def feasible(a, source, y, s, u, b, cfg, constrained=True):
    norm = torch.linalg.vector_norm(a).item()
    if not np.isfinite(norm):
        raise ArithmeticError("nonfinite perturbation")
    ball = a * min(1.0, cfg["rho"] / norm) if norm else a
    before = group_harm(source, y, s, u, b, ball).max().item() if constrained else None
    gamma = min(1.0, cfg["source_budget"] / before) if before else 1.0
    final = gamma * ball
    harm = group_harm(source, y, s, u, b, final)
    norm = torch.linalg.vector_norm(final).item()
    if not torch.isfinite(harm).all() or norm > cfg["rho"] + 1e-10:
        raise ArithmeticError("perturbation failed finite/Frobenius feasibility check")
    if constrained and harm.max().item() > cfg["source_budget"] + 1e-10:
        raise ArithmeticError("perturbation failed source feasibility check")
    return final, harm, gamma


def standardize(scores, eps):
    residual = scores - scores.mean(dim=-1, keepdim=True)
    return residual / (residual.square().mean(dim=-1, keepdim=True) + eps).sqrt()


def pair_scores(standard, pairs):
    return standard[..., pairs[:, 0]] - standard[..., pairs[:, 1]]


def discrepancy_terms(responses, pairs, cfg):
    preference = (pair_scores(standardize(responses, cfg["eps"]), pairs) / cfg["tau"]).sigmoid()
    # Identical response rows have exactly zero discrepancy and gradient.
    # Vectorized sigmoid tails can otherwise round equal values differently.
    identical = (responses[1:] == responses[0]).all(dim=-1, keepdim=True)
    delta = (preference[1:] - preference[0]).masked_fill(identical, 0)
    return delta.square().mean(dim=0)


def responses(graphs, s, u, b, a):
    m = central(graphs, s, u, b)
    change = offset(graphs, s, a)
    return torch.stack((m, m + change, m - change))


def discrepancy(graphs, s, u, b, a, pairs, cfg):
    return discrepancy_terms(responses(graphs, s, u, b, a), pairs, cfg).mean()


def var_loss(m, reference, cfg):
    return (1 - variance(m) / (cfg["kappa"] * reference + cfg["eps"])).clamp_min(0).square()


def effective(gradient, u):
    gu, gb = gradient
    return torch.cat((gu - (gu @ u) * u, gb.reshape(1)))


def cosine(a, b, eps=1e-12):
    product = a.norm() * b.norm()
    return None if a.norm() <= eps or b.norm() <= eps else ((a @ b) / product).clamp(-1, 1).item()


def rank_loss(m, y):
    return F.softplus(m[y == 0][None, :] - m[y == 1][:, None]).mean()
