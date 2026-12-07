"""Exact node outer products, WL grouping, and fixed-logit-RMS updates."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from model import DEVICE

BLOCKS = ("W_cls", "W_L")
GRID = (0.05, 0.10, 0.20, 0.40)
TOL = 1e-7


def inferr(a, b):
    error = (a - b).abs().max().item()
    assert error < TOL, error
    return error


def wl_inputs(data):
    """Canonical collision-free refinement, with dictionaries shared across all inputs."""
    vocab = [{}, {}, {}]
    node_colors, names = [], [{}, {}, {}]
    for atoms, pairs, bonds in data.chem:
        neighbors = [[] for _ in atoms]
        for (a, b), bond in zip(pairs, bonds, strict=True):
            neighbors[a].append((int(bond), b))
            neighbors[b].append((int(bond), a))
        signatures = list(map(int, atoms))
        levels = []
        for depth, lookup in enumerate(vocab):
            colors = np.array([lookup.setdefault(key, len(lookup)) for key in signatures])
            levels.append(colors)
            if depth < 2:
                signatures = [(int(colors[i]), tuple(sorted((bond, int(colors[j])) for bond, j in adj)))
                              for i, adj in enumerate(neighbors)]
        node_colors.append(levels)
    for d, lookup in enumerate(vocab):
        for sig, code in lookup.items():
            if d == 0:
                names[d][code] = sig
            else:
                center, adj = sig
                names[d][code] = [names[d-1][center], [[bond, names[d-1][c]] for bond, c in adj]]
    return node_colors, names


def to_gpu(values):
    return torch.as_tensor(values, device=DEVICE)


def pool(hidden, lengths):
    return torch.segment_reduce(hidden, "mean", lengths=lengths)


@dataclass
class Capture:
    m: torch.Tensor
    pre: torch.Tensor
    lengths: torch.Tensor
    owner: torch.Tensor
    logits: torch.Tensor
    pool: torch.Tensor
    mean_max: np.ndarray
    wc: torch.Tensor
    bc: torch.Tensor
    gradient: dict
    factors: dict
    node_labels: torch.Tensor | None


def capture(model, batch, y=None):
    """Only the diagnostic/source callers pass labels. The two hooks capture m and δ."""
    stored = {}

    def last_hook(_module, args, output):
        stored["m"], stored["pre"] = args[0].detach(), output.detach()
        if y is not None:
            output.register_hook(lambda delta: stored.update(delta=delta.detach()))

    handle = model.last.register_forward_hook(last_hook)
    try:
        batch.x = batch.x.double()
        batch.edge_attr = batch.edge_attr.double()
        with torch.set_grad_enabled(y is not None):
            out = model(batch)
            if y is not None:
                grad = torch.autograd.grad(F.cross_entropy(out, to_gpu(y), reduction="sum"),
                                           [model.readout.weight, model.last.weight])
    finally:
        handle.remove()

    pre = stored["pre"]
    lengths = batch.ptr.diff()
    h = pre.relu()
    pooled = pool(h, lengths)
    wc, bc = model.readout.weight.detach(), model.readout.bias.detach()
    logit = out.detach()
    inferr(logit, pooled @ wc.T + bc)
    features = torch.cat([pooled, torch.segment_reduce(h, "max", lengths=lengths)], dim=1)
    if y is None:
        return Capture(stored["m"], pre, lengths, batch.batch, logit, pooled,
                       features.cpu().numpy(), wc, bc, {}, {}, None)
    y = to_gpu(y)
    # Convert the lengths before division, preserving FP64 for the 1/|V| factor.
    inv = lengths[batch.batch].double().reciprocal()
    resid = logit.softmax(dim=1) - F.one_hot(y, 2)
    factors = {
        "W_cls": (resid[batch.batch] * inv[:, None], h),
        "W_L": (stored["delta"], stored["m"]),
    }
    return Capture(stored["m"], pre, lengths, batch.batch, logit, pooled, features.cpu().numpy(),
                   wc, bc, dict(zip(BLOCKS, (g / len(y) for g in grad), strict=True)),
                   factors, y[batch.batch])


def frequencies(cap, colors):
    ids, inv = np.unique(colors, return_inverse=True)
    weights = cap.lengths[cap.owner].double().reciprocal() / len(cap.logits)
    counts = weights.new_zeros(len(ids)).index_add_(0, to_gpu(inv), weights)
    assert abs(counts.sum().item() - 1) < 1e-12
    return ids, inv, counts, weights


def context_products(cap, block, inverse, k, by_label):
    """Compute each color/class sum via grouped matrix multiplies."""
    left, right = cap.factors[block]
    keys = inverse
    groups = k
    if by_label:
        keys = inverse * 2 + cap.node_labels.cpu().numpy()
        groups = k * 2
    if block == "W_cls":
        outer = left[:, :, None] * right[:, None, :]
        products = left.new_zeros((groups, 2, 128)).index_add_(0, to_gpu(keys), outer)
    else:
        order = np.argsort(keys, kind="stable")
        counts = np.bincount(keys, minlength=groups)
        starts = np.cumsum(counts) - counts
        products = left.new_zeros((groups, 128, 128))
        positive = np.flatnonzero(counts)
        buckets = np.ceil(np.log2(counts[positive])).astype(int)
        for power in np.unique(buckets):
            selected = positive[buckets == power]
            width = int(counts[selected].max())
            for group_ix in np.array_split(selected, int(np.ceil(len(selected) / 384))):
                offsets = np.arange(width)[None, :]
                valid = offsets < counts[group_ix, None]
                index = to_gpu(order[starts[group_ix, None] + np.where(valid, offsets, 0)])
                a = left[index] * to_gpu(valid)[:, :, None]
                products[to_gpu(group_ix)] = torch.bmm(a.transpose(1, 2), right[index])
    products /= len(cap.logits)
    return products.unflatten(0, (k, 2)) if by_label else products


def stats(cap, colors, block, by_label=False):
    ids, inverse, mass, node_mass = frequencies(cap, colors)
    products = context_products(cap, block, inverse, len(ids), by_label)
    class_mass = None
    if by_label:
        keys = to_gpu(inverse) * 2 + cap.node_labels
        class_mass = mass.new_zeros(len(ids) * 2).index_add_(0, keys, node_mass).reshape(-1, 2)
        inferr(class_mass.sum(1), mass)
    sums = products.sum(1) if by_label else products
    psi = sums / mass[:, None, None]
    total = combine(psi, mass)
    error = inferr(total, cap.gradient[block])
    return ids, mass, products, class_mass, error


def reweight(cap, block, alpha):
    left, right = cap.factors[block]
    return (left * to_gpu(alpha)[cap.owner, None]).T @ right


def target_ratios(source_ids, source_mass, target_ids, target_mass):
    _, si, ti = np.intersect1d(source_ids, target_ids, assume_unique=True, return_indices=True)
    ratios = torch.zeros_like(source_mass)
    ratios[si] = target_mass[ti] / source_mass[si]
    cov = target_mass[ti].sum().item()
    assert 0 < cov <= 1 + 1e-12
    return ratios, cov


def combine(products, weights):
    return torch.tensordot(weights, products, dims=1)


def updated_logits(cap, block, gradient):
    """Return the grid of label-free target logit matches along the negative gradient."""
    if block == "W_cls":
        change = -(cap.pool @ gradient.T)
        rate = change.square().mean().sqrt().item()
        return [make_step(cap, cap.logits + (d / rate) * change, d / rate, d) for d in GRID]

    change = -(cap.m @ gradient.T)

    def at(step):
        return pool((cap.pre + step * change).relu(), cap.lengths) @ cap.wc.T + cap.bc

    tangent = pool(change * (cap.pre > 0), cap.lengths) @ cap.wc.T
    rate = tangent.square().mean().sqrt().item()
    hi = GRID[0] / max(rate, 1e-12)
    lo = 0.0
    results = []
    for desired in GRID:
        logits = at(hi)
        rms = rms_change(cap, logits)
        for _ in range(50):
            if rms >= desired:
                break
            lo, hi = hi, 2 * hi
            logits = at(hi)
            rms = rms_change(cap, logits)
        else:
            raise RuntimeError(f"Could not bracket logit RMS {desired}")
        for _ in range(60):
            step = (lo + hi) / 2
            logits = at(step)
            rms = rms_change(cap, logits)
            if abs(rms - desired) < 2e-5:
                break
            if rms < desired:
                lo = step
            else:
                hi = step
        results.append(make_step(cap, logits, step, desired))
        lo, hi = step, max(step * 1.5, hi)
    return results


def rms_change(cap, logits):
    return (cap.logits - logits).square().mean().sqrt().item()


def make_step(cap, logits, step, desired):
    rms = rms_change(cap, logits)
    assert abs(rms - desired) < 1e-4, (rms, desired)
    return dict(eta=step, rms=rms, logits=logits.cpu().numpy())
