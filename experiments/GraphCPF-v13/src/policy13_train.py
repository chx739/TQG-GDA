"""Packed episodic tails. Only the 17-dimensional controller requires gradients."""

import numpy as np
import torch
from torch.nn import functional as F


def _segment(x, lengths, kind="sum"):
    return torch.segment_reduce(x, kind, lengths=lengths, axis=1, unsafe=True)


class _Max(torch.autograd.Function):
    """Split both positive and negative derivatives equally across all maxima."""

    @staticmethod
    def forward(ctx, x, lengths, node_graph):
        peak = _segment(x, lengths, "max")
        tie = x == peak.gather(1, node_graph.expand_as(x))
        counts = _segment(tie.to(x.dtype), lengths)
        ctx.save_for_backward(tie, counts, node_graph)
        return peak

    @staticmethod
    def backward(ctx, grad):
        tie, counts, node_graph = ctx.saved_tensors
        return (grad / counts).gather(1, node_graph.expand_as(tie)) * tie, None, None


class _Center(torch.autograd.Function):
    """Segment centering is its own adjoint.

    Use segmented sums in both passes. The generic deterministic CUDA backward
    of gather would sort one index per node and channel for the padded batch.
    """

    @staticmethod
    def forward(ctx, x, lengths, node_graph, n):
        ctx.save_for_backward(lengths, node_graph, n)
        mu = _segment(x, lengths) / n
        return x - mu.gather(1, node_graph.expand_as(x)), mu

    @staticmethod
    def backward(ctx, grad_x, grad_mu):
        lengths, node_graph, n = ctx.saved_tensors
        adjustment = (grad_mu - _segment(grad_x, lengths)) / n
        return grad_x + adjustment.gather(1, node_graph.expand_as(grad_x)), None, None, None


def pool(x, lengths, node_graph, name, scales):
    """Input [episode*member,node,channel], segment IDs include a padding graph."""
    x = x.double()
    if name == "R2":
        return _Max.apply(x, lengths, node_graph) * scales["x"]
    n = lengths.unsqueeze(-1).double()
    if name == "R1":
        return _segment(x, lengths) / n
    if name != "R16":
        raise ValueError(name)
    residual, mu = _Center.apply(x, lengths, node_graph, n)
    variance = _segment(residual.square(), lengths) / n
    flat = variance == 0
    sigma = variance.masked_fill(flat, 1.0).sqrt().masked_fill(flat, 0.0)
    return torch.cat((n.sqrt() * mu * scales["h"], sigma * scales["d"]), dim=2)


class Packed:
    """One batched matmul per linear map. No cross-episode or member normalization."""

    def __init__(self, caches, device, extra=True):
        members = [m for cache in caches for m in cache.members]
        self.e = len(caches)
        self.n = max(len(c.index) for c in caches) + 1
        self.name = members[0]["name"]
        self.eps = members[0]["layer"][3].eps
        self.device = torch.device(device)

        def stack(seq):
            return torch.stack(list(seq)).to(self.device)

        def padded(seq):
            return stack(F.pad(x, (0, 0, 0, self.n - len(x))) for x in seq)

        self.z = padded(m["z0"] for m in members)
        self.ops = {
            k: padded(m["ops"][k] for m in members)
            for k in members[0]["ops"]
            if extra or len(k) == 1
        }
        self.weights = {i: stack(m["layer"][i].weight.detach() for m in members) for i in (0, 2, 3)}
        self.bias = {
            i: stack(m["layer"][i].bias.detach() for m in members)[:, None, :] for i in (0, 2, 3)
        }
        self.w = stack(m["w"] for m in members)
        self.c = torch.tensor([m["c"] for m in members], dtype=torch.double, device=self.device)[
            :, None
        ]
        self.scales = {
            k: torch.tensor(
                [m["scales"][k] for m in members], dtype=torch.double, device=self.device
            )[:, None, None]
            for k in members[0]["scales"]
        }
        self.lengths = torch.tensor(
            [m["sizes"] + [self.n - sum(m["sizes"])] for m in members],
            device=self.device,
            dtype=torch.long,
        )
        self.lookup = stack(
            F.pad(c.index, (0, self.n - len(c.index)), value=len(c.ids)) for c in caches
        )[:, :, None]
        self.node_graph = self.lookup.repeat_interleave(4, 0)

    def __call__(self, coef, op="", diagnostic=False):
        z = self.z
        act = F.pad(coef.to(z.dtype), (0, 0, 0, 1)).gather(1, self.lookup.expand(-1, -1, 2))
        for j, key in enumerate(("R", "D")):
            msg = self.ops[op + key].view(self.e, 4, self.n, -1)
            z = z + (act[:, None, :, j : j + 1] * msg).flatten(0, 1)
        for i in (0, 2):
            z = torch.baddbmm(self.bias[i], z, self.weights[i].transpose(1, 2))
            if i == 0:
                z = z.relu()
        z = F.layer_norm(z, (z.shape[2],), eps=self.eps)
        z = (z * self.weights[3][:, None, :] + self.bias[3]).relu()
        f = pool(z, self.lengths, self.node_graph, self.name, self.scales)[:, :-1]
        p = ((f * self.w[:, None, :]).sum(2) + self.c).sigmoid().view(self.e, 4, -1)
        if diagnostic:
            return p, z, f
        return p.mean(1)


@torch.no_grad()
def compare(caches, packed):
    """Same CPU prefixes, unchanged coefficients, device-specific tails."""
    from ops13 import features

    coef = torch.zeros(
        (len(caches), len(caches[0].ids), 2), dtype=torch.double, device=packed.device
    )
    p, nodes, feats = [x.cpu().numpy() for x in packed(coef, diagnostic=True)]
    result = dict(
        feature_max=0.0,
        readout_max=0.0,
        probability_max=0.0,
        threshold_changes=0,
        order_changes=0,
        graphs=0,
    )
    from scipy.special import expit

    for e, cache in enumerate(caches):
        for m, member in enumerate(cache.members):
            idx = 4 * e + m
            f = features(
                torch.from_numpy(nodes[idx, : len(cache.index)]),
                member["sizes"],
                member["name"],
                member["scales"],
            )
            ref = expit(f @ member["w"].numpy() + member["c"])
            prob = p[e, m]
            native = cache.zero[:, m]
            for key, diff in (
                ("feature_max", f - feats[idx]),
                ("readout_max", ref - prob),
                ("probability_max", native - prob),
            ):
                result[key] = max(result[key], float(abs(diff).max()))
            result["graphs"] += len(native)
            result["threshold_changes"] += int(((prob >= 0.5) != (native >= 0.5)).sum())
            result["order_changes"] += int(
                (prob.argsort(kind="stable") != native.argsort(kind="stable")).sum()
            )
    if not np.isfinite(p).all() or not np.isfinite(feats).all():
        raise ArithmeticError("nonfinite packed forward")
    if not (result["feature_max"] < 1e-9 and result["readout_max"] < 1e-9):
        raise ArithmeticError(f"differentiable readout mismatch {result}")
    return result


def rank_loss(p, y, block=256):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return p.sum() * 0
    return sum(F.softplus(-4 * (row[:, None] - neg)).sum() for row in pos.split(block)) / (
        len(pos) * len(neg)
    )


def all_pairs(q, mask, count):
    pairs = F.softplus(-4 * (q[:, :, None] - q[:, None, :]))
    return pairs.masked_fill(~mask, 0.0).sum((1, 2)) / count


def coefficients(design, theta, cap):
    return cap * torch.tanh((design * theta).sum(-1))


def train(packed, x, y, h, op, steps):
    device = packed.device
    design = torch.as_tensor(x, dtype=torch.double, device=device)
    # The full pair matrix uses a fixed positive-negative mask per episode.
    y = torch.as_tensor(y, dtype=torch.double, device=device)
    mask = (y[:, :, None] * (1 - y[:, None, :])).bool()
    count = mask.sum((1, 2)).clamp_min(1)
    theta = torch.zeros(17, device=device, dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.Adam(
        [theta], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False
    )
    trace = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        q = packed(coefficients(design, theta, h["cap"]), op)
        pc = q.clamp(1e-6, 1 - 1e-6)
        bce = -(y * pc.log() + (1 - y) * torch.log1p(-pc)).mean(1)
        rank = all_pairs(q, mask, count)
        penalty = h["l2"] * theta.square().sum()
        loss = sum((bce + h["rank"] * rank).unbind()) / len(q) + penalty
        loss.backward()
        trace.append(
            torch.stack(
                [
                    bce.detach().mean(),
                    rank.detach().mean(),
                    penalty.detach(),
                    loss.detach(),
                    theta.grad.norm(),
                ]
            )
        )
        optimizer.step()
    log = torch.stack(trace).cpu().numpy()
    weights = theta.detach().cpu().numpy()
    if not np.isfinite(log).all() or not np.isfinite(weights).all():
        raise ArithmeticError("nonfinite policy training")
    keys = ("bce", "rank", "l2", "total", "grad_norm")
    return weights, dict(zip(keys, log[0].tolist())), dict(zip(keys, log[-1].tolist()))
