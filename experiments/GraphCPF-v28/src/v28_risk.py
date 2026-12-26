"""Source-only V28 risk fits and blind count transfer for one target at a time."""

from itertools import product

import numpy as np

import v27_risk as v27
from v27_scan import EPS, changed, evaluate
from v28_protocol import CFG
from v28_scan import Head, gains, scan


AXES = CFG["grids"]["G"]["axes"]
DEFAULTS = CFG["defaults"]
BETA0 = np.asarray(CFG["risk"]["beta0"], dtype=np.float64)
REPEATS = ("R0", "R1", "R2")
S_KEYS = frozenset(f"S{i:03}" for i in range(CFG["grids"]["S"]["rows"]))
FIT_AXES = ("o_power", "alpha", "ridge", "g_scale", "splits")
FITS = tuple(product(*(AXES[k] for k in FIT_AXES)))
MAIN = tuple(DEFAULTS[k] for k in FIT_AXES)
MAIN_FIT = FITS.index(MAIN)
MAIN_G = int(CFG["grids"]["G"]["default_id"][1:])
MAIN_F = int(CFG["grids"]["F"]["default_id"][1:])
# Score rows: f, w, h19, v.25, v.75, m, p, j, (p+m)/2, (j+m)/2.
DEPLOY = (0, 3, 1, 4, 5)
BRIDGE = (0, 6, 7, 5, 8, 9, 1)
FIELDS = dict(rank_ref=np.uint8, threshold=np.float64, k=np.int32, fallback=np.uint8)


def freeze_episode(features, full=True):
    """Freeze all seven source orders before pairing with hidden source labels.

    The same seven orders apply to every V28 fit, including narrow S blocks.
    Only the A05 bridge needs the frozen half-source event projection at 96.
    """
    return v27.freeze_episode(features, full=False)


def _moments(ep, t, power):
    """Point and set quadratic forms on [X,t], with g unscaled until solving."""
    n = len(t)
    f, p, j, m = ep.scores[:4]
    q = np.column_stack((p, j, m, ep.g, (ep.o**power)*f, t))
    d0 = f >= 0
    reference = q[d0].sum(0)
    action = np.zeros((6, 6))
    for rank in ep.ranked:
        k = rank.cuts
        changes = changed(rank.order, k, d0)
        prefix = np.vstack((np.zeros((1, 6)), q[rank.order].cumsum(axis=0)))
        u = prefix[k] - reference
        u[changes == 0] = 0.
        weights = 1. / (n*len(k)*np.maximum(1, changes))
        action += u.T @ (weights[:, None]*u)
    return np.stack((q.T @ q/n, action/len(ep.ranked)))


def _solve(moments, alpha, ridge, scale):
    factors = np.array([1., 1., 1., scale, 1., 1.])
    point, sets = moments * np.outer(factors, factors)
    mixed = (1.-alpha)*point + alpha*sets
    system = mixed[:5, :5] + ridge*np.eye(5)
    rhs = mixed[:5, 5] + ridge*BETA0
    beta = np.linalg.solve(system, rhs)
    if not np.isfinite(beta).all():
        raise ArithmeticError("nonfinite V28 risk fit")
    residual = np.r_[beta, -1.]
    return beta, dict(point=float(residual @ point @ residual),
                      sets=float(residual @ sets @ residual),
                      residual=float(np.linalg.norm(system @ beta-rhs, ord=np.inf)),
                      distance=float(np.linalg.norm(beta-BETA0)))


def _aggregate(splits, moments, lengths):
    # First average available directions of the same split. A skipped split
    # remains in its original slot, including for the first-three ablation.
    by_split = [np.mean([moments(ep, t) for ep, t in pair], axis=0) if pair else None
                for pair in splits]
    return {n: v27._combine(by_split[:n]) for n in lengths}


def fit(episodes, full=False, bridge=None):
    """Fit one source and simulation repeat. Export only small coefficient arrays."""
    if bridge is None:
        bridge = full
    if (bridge and not full) or len(episodes) != 5 or any(len(pair) > 2 for pair in episodes):
        raise ValueError("expected five source splits with at most two directions")
    splits = []
    for pair in episodes:
        rows = []
        for ep, y in pair:
            if not isinstance(ep, v27.Episode) or len(ep.ranked) != 7:
                raise ValueError("freeze seven orders before revealing source labels")
            y = np.asarray(y, dtype=np.float64)
            if y.shape != ep.o.shape or not np.isin(y, (0., 1.)).all():
                raise ValueError("invalid hidden source labels")
            rows.append((ep, 2*y-1))
        splits.append(rows)
    power_axis = AXES["o_power"] if full else [DEFAULTS["o_power"]]
    lengths = AXES["splits"] if full else [DEFAULTS["splits"]]
    archive = {c: _aggregate(splits, lambda ep, t: _moments(ep, t, c), lengths)
               for c in power_axis}
    configs = FITS if full else (MAIN,)
    beta = np.zeros((len(configs), 5))
    valid = np.zeros(len(configs), dtype=bool)
    solves = []
    for i, (c, alpha, ridge, scale, length) in enumerate(configs):
        m = archive[c][length]
        if m is not None:
            beta[i], stats = _solve(m, alpha, ridge, scale)
            valid[i] = True
            solves.append(dict(fit=i if full else MAIN_FIT, **stats))
    old_log = []
    old_beta = None
    if bridge:
        # A05 alone uses V27's A=(1-o)X and t-o*r. Reuse exactly its default
        # moments and solver on these same R0 half-source models.
        old = _aggregate(splits, v27._moments, (5,))[5]
        if old is not None:
            old_beta = v27._solve(old_log, "A05", old)
    diagnostics = dict(fits=int(valid.sum()), skipped=int((~valid).sum()),
                       valid_splits=sum(map(bool, splits)), sides=list(map(len, splits)),
                       solves=solves, bridge=len(old_log), bridge_solves=old_log)
    return dict(full=full, beta=beta, valid=valid, bridge=old_beta, diagnostics=diagnostics)


def _local(f, p, j, m, g, o, beta, scale):
    """Clip before outer mixing. Fixed FP64 order for single and batched fits."""
    z = (p*beta[:, 0, None] + j*beta[:, 1, None] + m*beta[:, 2, None]
         + (scale[:, None]*g)*beta[:, 3, None] + (o*f)*beta[:, 4, None])
    if not np.isfinite(z).all():
        raise ArithmeticError("nonfinite local evidence")
    return (1.-o)*np.clip(z, -1., 1.)


def _endpoints(features, full):
    prior = float(features["r_S"])
    caps = AXES["events"] if full else [DEFAULTS["events"]]
    rho = np.asarray(AXES["rho"] if full else [DEFAULTS["rho"]])
    raw = np.asarray([float(features["r_raw"][cap]) for cap in caps])[:, None]
    if not -1 <= prior <= 1 or not np.isfinite(raw).all():
        raise ValueError("invalid source prior or event projection")
    shrunk = (1.-rho)*raw + rho*prior
    return np.clip(np.column_stack((np.repeat(raw, len(rho)), shrunk.ravel())), -1., 1.)


def _bridge(ep, prior, beta):
    """V27 G13486 with the original sequential comparison across seven heads."""
    baseline = ep.scores[0] >= 0
    best = 0.
    row = (0, 0., int(baseline.sum()), 1)
    if beta is not None:
        raw = ep.raw[96]
        r = np.clip(raw, -1., 1.)
        shrunk = np.clip(.5*(raw+prior), -1., 1.)
        signal = v27._signal(ep, beta, ep.o, r)
        for ref, values, rank in zip(BRIDGE, ep.scores, ep.ranked, strict=True):
            cuts, _, utility, _ = evaluate(rank, signal, ep.o, baseline, r, shrunk)
            if cuts.size:
                i = utility.argmax()
                if utility[i] > best + EPS:
                    best = utility[i]
                    k = cuts[i]
                    row = (ref, float(rank.threshold(values, k)), int(k), 0)
    return row


def _grids(inputs, heads, bundles, endpoints, full):
    """Return uncompiled counts in registered G, D, F order and the two direct arms.

    One O power at a time. The 72 solves in that slice are shared by every
    deployment weight, discount, endpoint pair and floor, in both G and D.
    The last fit row uses the fixed beta, independent of the number of splits.
    """
    f, p, j, m, g, o = inputs
    axes = AXES if full else {k: [DEFAULTS[k]] for k in AXES}
    refs = DEPLOY if full else (1,)
    repeats = REPEATS if full else ("R0",)
    floors = [round(100*q) for q in axes["floor"]]
    powers = axes["o_power"]
    batch = np.asarray(axes["batch_power"])
    inner = tuple(product(*(axes[k] for k in FIT_AXES[1:])))
    scale = np.asarray([s for _ in repeats for _, _, s, _ in inner] + [DEFAULTS["g_scale"]])
    shape = (len(repeats), len(refs), len(batch), len(powers), len(endpoints),
             len(inner), len(floors))
    G = np.empty(shape, np.int32)
    D = np.empty_like(G)
    F = np.empty((len(refs), len(batch), len(powers), len(endpoints), len(floors)), np.int32)
    direct = {}
    anchor = heads[0].zero
    for ci, power in enumerate(powers):
        sl = slice(ci*len(inner), (ci+1)*len(inner))
        beta = np.vstack([bundles[r]["beta"][sl] for r in repeats] + [BETA0])
        valid = np.concatenate([bundles[r]["valid"][sl] for r in repeats] + [[True]])
        coverage = o**power
        discounts = (1.-coverage.mean())**batch  # includes 0**0 == 1
        local = _local(f, p, j, m, g, coverage, beta, scale)
        reference = gains(heads[0], anchor, local, coverage, endpoints)
        # G has the same curves across weights. Identical whole-block cuts
        # give the same counts. Thresholds are still looked up per actual head.
        by_cuts = {}
        for ai, ref in enumerate(refs):
            head = heads[ref]
            key = head.rank.cuts.tobytes()
            if key not in by_cuts:
                by_cuts[key] = scan(head, anchor, reference, discounts, valid, floors)
            left = by_cuts[key]
            if ref == 0:
                right = left
            else:
                own = gains(head, anchor, local[:-1], coverage, endpoints)
                right = scan(head, anchor, own, discounts, valid[:-1], floors)
            F[ai, :, ci] = left[:, :, -1, :]
            for dest, data in ((G, left), (D, right)):
                # [discount, endpoint, repeat*fit, floor] -> repeat first.
                shaped = data[:, :, :len(repeats)*len(inner), :].reshape(
                    len(batch), len(endpoints), len(repeats), len(inner), len(floors))
                dest[:, ai, :, ci] = shaped.transpose(2, 0, 1, 3, 4)
        if full and power == DEFAULTS["o_power"]:
            # A03 and A07 change both the prefix order and the anchor. Both
            # use the exact local evidence and scenario pair of R0.A01.
            row = MAIN_FIT - sl.start
            for ref in (1, 2):
                head = heads[ref]
                curves = gains(head, head.zero, local[[row]], coverage, endpoints[[7]])
                direct[ref] = int(scan(head, head.zero, curves, discounts[[2]],
                                       valid[[row]], [5]).item())
    if full and not np.array_equal(G[:, 0], D[:, 0]):
        raise ArithmeticError("a=0 must have identical G and D counts")
    return G, D, F, direct


def _decision(heads, ref, k, fallback_ref=0):
    if k < 0:
        return fallback_ref, 0., heads[fallback_ref].zero, 1
    return ref, float(heads[ref].threshold[k]), int(k), 0


def _compile_grid(block, start, counts, heads):
    """Map all grid decisions to their actual score rows, counts and thresholds."""
    shape = counts.shape
    end = start + counts.size
    view = {k: block[k][start:end].reshape(shape) for k in FIELDS}
    for i, ref in enumerate(DEPLOY):
        k = counts[:, i]
        fallback = k < 0
        view["rank_ref"][:, i] = np.where(fallback, 0, ref)
        view["threshold"][:, i] = heads[ref].threshold[np.maximum(k, 0)]
        view["k"][:, i] = np.where(fallback, heads[0].zero, k)
        view["fallback"][:, i] = fallback
    return end


def select(features, bundles, source_key="S121", strong=None):
    """Blind selection. Compact columns follow the plan, including logical aliases."""
    full = source_key == "S121"
    if source_key not in S_KEYS or full != (strong is not None):
        raise ValueError("wrong source grid key or strong head scope")
    if set(bundles) != (set(REPEATS) if full else {"R0"}):
        raise ValueError("wrong set of simulation repeats")
    width = len(FITS) if full else 1
    if any(b["full"] != full or b["beta"].shape != (width, 5)
           or b["valid"].shape != (width,) for b in bundles.values()):
        raise ValueError("wrong source simulation grid")
    p, j, m, g, o = (np.asarray(features[k], dtype=np.float64) for k in ("p", "j", "m", "g", "o"))
    if (p.ndim != 1 or not p.size or any(v.shape != p.shape for v in (j, m, g, o))
            or not np.all((0 <= o) & (o <= 1))):
        raise ValueError("invalid task vectors")
    f = (p+j)/2
    w = (f+m)/2
    scores = [f, w]
    if full:
        scores.extend((np.asarray(strong, dtype=np.float64), .75*f+.25*m, .25*f+.75*m,
                       m, p, j, (p+m)/2, (j+m)/2))
    scores = np.stack(scores)
    heads = [Head(z) for z in scores]
    endpoints = _endpoints(features, full)
    G, D, F, direct = _grids((f, p, j, m, g, o), heads, bundles, endpoints, full)
    size = 10 + G.size + D.size + F.size + 5 if full else 5
    block = dict(source_key=source_key, scores=scores,
                 **{k: np.empty(size, dtype=dtype) for k, dtype in FIELDS.items()})
    f0, w0 = [(i, 0., heads[i].zero, 0) for i in (0, 1)]
    a01, a02 = [_decision(heads, 1, table.ravel()[MAIN_G if full else 0]) for table in (G, D)]
    fixed = _decision(heads, 1, F.ravel()[MAIN_F if full else 0])
    source = [f0, w0, fixed, a02, a01]
    if full:
        # E2 transfers A01's actual count. An illegal cut falls back to the
        # receiving head's zero threshold, never to a neighbouring count.
        k = a01[2]
        a04, a06 = [_decision(heads, ref, k if heads[ref].legal(k) else -1, ref)
                    for ref in (0, 2)]
        ep = freeze_episode(features)
        if not np.array_equal(scores[list(BRIDGE)], ep.scores):
            raise ArithmeticError("V27 head basis changed")
        a05 = _bridge(ep, float(features["r_S"]), bundles["R0"]["bridge"])
        core = [f0, w0, (2, 0., heads[2].zero, 0), a01, a02,
                _decision(heads, 1, direct[1], 1), a04, a05, a06,
                _decision(heads, 2, direct[2], 2)]
        offset = len(core)
        for counts in (G, D, F[None, ...]):
            offset = _compile_grid(block, offset, counts, heads)
        if offset != size-5:
            raise ArithmeticError("incorrect decision layout")
    for i, field in enumerate(FIELDS):
        if full:
            block[field][:10] = [row[i] for row in core]
        block[field][-5:] = [row[i] for row in source]
    return block
