"""Vector diagnostics on the sealed predictions and supervised target audit."""
from itertools import combinations

import numpy as np
import torch

from gradients import combine, inferr

EPS = 1e-12


def dot(a, b):
    return (a * b).sum().item()


def norm(a):
    return torch.linalg.vector_norm(a).item()


def cosine(a, b):
    den = norm(a) * norm(b)
    return dot(a, b) / den if den > EPS ** 2 else None


def vector_parts(total, parts):
    assert len(parts) >= 2
    closure = inferr(sum(parts.values()), total)
    squared = dot(total, total)
    assert squared > EPS ** 2
    proj = {k: dot(v, total) / squared for k, v in parts.items()}
    assert abs(sum(proj.values()) - 1.) < 1e-7
    return dict(total_norm=norm(total), closure=closure, projection=proj,
                norms={k: norm(v) for k, v in parts.items()},
                cosine={f"{a}__{b}": cosine(parts[a], parts[b]) for a, b in combinations(parts, 2)})


def direction(gs, gt, candidate):
    total = gt - gs
    correction, residual = candidate - gs, gt - candidate
    return dict(
        cosine_source=cosine(gs, gt),
        cosine_candidate=cosine(candidate, gt),
        cosine_correction=cosine(correction, total),
        squared_error_ratio=dot(residual, residual) / dot(total, total),
        descent_source_projection=dot(gs, gt) / norm(gt),
        descent_candidate_projection=dot(candidate, gt) / norm(gt),
        descent_projection_gain=dot(correction, gt) / norm(gt),
        gradient_norm=dict(source=norm(gs), target=norm(gt), candidate=norm(candidate)),
        decomposition=vector_parts(total, dict(frequency=correction, remainder=residual)),
    )


def conditionals(source, target, color_names):
    s_ids, sw, sprod, smass, err_s = source
    t_ids, tw, tprod, tmass, err_t = target
    shared, si, ti = np.intersect1d(s_ids, t_ids, assume_unique=True, return_indices=True)
    unseen = ~np.isin(t_ids, shared)
    ws, wt = sw[si], tw[ti]
    cov = wt.sum().item()
    single = (smass[si] == 0).any(1)
    zero = smass[si] == 0
    ps, pt = smass[si] / ws[:, None], tmass[ti] / wt[:, None]
    # Missing source classes use a zero extension and their true target vectors
    # are accounted for by the separate single-class-support term.
    s_by = sprod[si] / smass[si].masked_fill(zero, 1.)[:, :, None, None]
    t_by = tprod[ti] / tmass[ti].masked_fill(tmass[ti] == 0, 1.)[:, :, None, None]
    sc = sprod[si].sum(1) / ws[:, None, None]
    tc = tprod[ti].sum(1) / wt[:, None, None]
    raw = combine(sc, wt)
    unseen_term = tprod[unseen].sum((0, 1))
    label_term = combine(combine_classes(s_by, pt - ps), wt)
    readout_term = combine(combine_classes(t_by - s_by, pt.masked_fill(zero, 0)), wt)
    support_term = combine(combine_classes(t_by, pt.masked_fill(~zero, 0)), wt)

    src = sc.flatten(1)
    tgt = tc.flatten(1)
    vals = response_stats(src, tgt)
    same = response_stats(s_by.flatten(0, 1).flatten(1), t_by.flatten(0, 1).flatten(1))
    crossed = response_stats(s_by.flatten(0, 1).flatten(1), t_by.flip(1).flatten(0, 1).flatten(1))
    class_target_weights = wt[:, None] * pt
    same_weights = class_target_weights.masked_fill(zero, 0).flatten()
    crossed_weights = class_target_weights.flip(1).masked_fill(zero, 0).flatten()
    total = tprod.sum((0, 1))
    gs = sprod.sum((0, 1))
    # Compare raw and normalized candidates on the same fixed true gradients.
    diag = dict(
        coverage=cov, n_shared=len(shared), unseen_mass=tw[unseen].sum().item(),
        support_mismatch_mass=dot(wt[:, None] * pt, zero),
        mass_source_single_class=wt[single].sum().item(),
        checks=dict(source=err_s, target=err_t),
        raw=direction(gs, total, raw),
        normalized=direction(gs, total, raw / cov),
        error=vector_parts(total - raw, dict(unseen=unseen_term, label=label_term,
                                             readout=readout_term, single_class_support=support_term)),
        conditional=average_responses(vals, wt),
        conditional_same_label=average_responses(same, same_weights),
        conditional_cross_label=average_responses(crossed, crossed_weights),
    )
    order = np.lexsort((shared, -wt.cpu().numpy()))[:20]
    diag["top20"] = [dict(color=int(shared[i]), signature=color_names[int(shared[i])],
                           source_mass=ws[i].item(), target_mass=wt[i].item(),
                           source_class_mass=ps[i].cpu().tolist(), target_class_mass=pt[i].cpu().tolist(),
                           **{k: v[i].item() if torch.isfinite(v[i]) else None for k, v in vals.items()})
                     for i in order]
    return diag


def combine_classes(v, p):
    return (v * p[:, :, None, None]).sum(1)


def response_stats(a, b):
    an, bn = a.norm(dim=1), b.norm(dim=1)
    den = an * bn
    c = torch.where((an > EPS) & (bn > EPS), (a * b).sum(1) / den, torch.nan)
    active = (a.abs() > EPS) & (b.abs() > EPS)
    count = active.sum(1)
    flipped = (active & ((a > 0) != (b > 0))).sum(1).double() / count
    return dict(cosine=c, rel_bias=(a - b).norm(dim=1) / (an + EPS),
                flip=torch.where(count > 0, flipped.double(), torch.nan),
                anti_aligned=torch.where(torch.isfinite(c), (c < 0).double(), torch.nan))


def average_responses(values, mass):
    summary = {}
    for key, value in values.items():
        keep = value.isfinite()
        weight = mass[keep]
        total = weight.sum().item()
        summary[key] = dot(value[keep], weight) / total if total > 0 else None
        summary[f"{key}_mass"] = total
    return summary
