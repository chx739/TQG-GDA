"""Source-cached representations, S11A size-WL operator parity, and annealed divdis_v2 hypotheses."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from s11b_v2_io import ANCHORS, rng_for
from s10_laplacian import feature_counts, scale_operator, wl_features
from s10_linear import Head, Scaler, logistic_head, nll, select_ridge
from s11_operators import one_geometry, supported_operator


def fit_penalized_head(z, y, rho, op, lam, base):
    if op is None or not np.any(op) or lam == 0.:
        return base
    eig, basis = np.linalg.eigh(op)
    eig = np.maximum(eig, 0.)
    inv = np.reciprocal(np.sqrt(rho + lam * eig))
    fit = logistic_head((z @ basis) * inv, y, 1.)
    return Head(basis @ (fit.coef * inv), fit.bias, fit.converged)


def groups_by_size(size, ids, min_exact, min_merged):
    order = np.lexsort((ids, size))
    homogeneous = np.split(order, np.flatnonzero(np.diff(size[order])) + 1)
    groups = [rows for rows in homogeneous if len(rows) >= min_exact]
    rare = [rows for rows in homogeneous if len(rows) < min_exact]
    merged, pending = [], []
    for rows in rare:
        pending.extend(rows.tolist())
        if len(pending) >= min_merged:
            merged.append(np.asarray(pending))
            pending = []
    if pending and merged:
        merged[-1] = np.r_[merged[-1], pending]
    elif pending:
        while groups and len(pending) < min_merged:
            enough = [i for i, g in enumerate(groups) if len(g) + len(pending) >= min_merged]
            center = np.median(size[pending])
            near = min(enough or range(len(groups)), key=lambda i: abs(size[groups[i][0]] - center))
            pending.extend(groups.pop(near).tolist())
        merged.append(np.asarray(pending))
    return sorted(groups + merged, key=lambda g: (int(size[g].min()), int(ids[g].min())))


def same_center(x, groups):
    c = np.empty_like(x)
    for i in groups:
        c[i] = x[i] - x[i].mean(0)
    return c


def same_rank_corr(scores, groups):
    r = np.empty_like(scores, dtype=float)
    for rows in groups:
        r[rows] = (rankdata(scores[rows], axis=0) - .5) / len(rows) - .5
    dot = r.T @ r
    norms = np.sqrt(np.diag(dot))
    scale = norms[:, None] * norms[None, :]
    out = np.divide(dot, scale, out=np.full_like(dot, np.nan), where=scale > 0)
    upper = out[np.triu_indices(out.shape[0], 1)]
    valid = np.isfinite(upper)
    return [[float(v) if np.isfinite(v) else None for v in row] for row in out], (
        float(np.abs(upper[valid]).mean()) if valid.any() else None
    )


def corr_cost(w, gram, old_vectors, old_norm, eps):
    if not len(old_norm):
        return 0., np.zeros_like(w)
    pw = gram @ w
    norm = np.sqrt(max(0., float(w @ pw)))
    denominator = norm * old_norm + eps
    c = old_vectors @ w / denominator
    jac = old_vectors / denominator[:, None]
    if norm > 0.:
        jac -= ((c * old_norm / denominator) / norm)[:, None] * pw
    return float(c @ c), 2 * c @ jac


def _solve_div_objective(x, y, gram, rho, start, d_vecs, u_norms, eta, eps):
    def objective(theta):
        w, b = theta[:-1], theta[-1]
        s = x @ w + b
        err = expit(s) - y
        val, grad = corr_cost(w, gram, d_vecs, u_norms, eps)
        loss = float(nll(y, s).mean() + .5 * rho * (w @ w) + eta * val)
        return loss, np.r_[x.T @ err / len(y) + rho * w + eta * grad, err.mean()]

    found = minimize(objective, start, method='L-BFGS-B', jac=True,
                     options={'gtol': 1e-8, 'ftol': 1e-12, 'maxiter': 250})
    return Head(found.x[:-1], float(found.x[-1]), bool(found.success and np.isfinite(found.x).all()))


def _max_same_v_corr(w, gram, d_vecs, u_norms, prev_w):
    pw = gram @ w
    norm = float(np.sqrt(max(0., float(w @ pw))))
    valid = u_norms > 1e-12
    if np.any(valid):
        if norm <= 1e-12:
            return 1.0
        cos = np.abs((d_vecs[valid] @ w) / (norm * u_norms[valid]))
        return float(np.max(cos))
    wn = float(np.linalg.norm(w))
    pn = np.linalg.norm(prev_w, axis=1)
    if wn <= 1e-12 or not np.any(pn > 1e-12):
        return 1.0
    keep = pn > 1e-12
    return float(np.max(np.abs((prev_w[keep] @ w) / (wn * pn[keep]))))


def fit_div_v2(x, y, xcal, ycal, gram, rho, base, rng, cfg):
    """Annealed same-size DivDis with w_0 in initial orthogonal repulsion set."""
    eps = cfg['epsilon']
    eta_grid = [float(e) for e in cfg['eta_grid']]
    max_corr_limit = float(cfg['max_same_v_corr'])
    old_ce = float(nll(ycal, base(xcal)).mean())
    old_auc = float(roc_auc_score(ycal, base(xcal)))
    repulsion = [base]
    heads, notes = [], []

    def score(head):
        if not head.converged:
            return float('inf'), float('-inf')
        p = head(xcal)
        return float(nll(ycal, p).mean()), float(roc_auc_score(ycal, p))

    for count in range(cfg['heads']):
        prev_w = np.stack([h.coef for h in repulsion])
        d_vecs = prev_w @ gram
        u_norms = np.sqrt(np.maximum(np.sum(prev_w * d_vecs, axis=1), 0.))
        start = np.r_[base.coef + rng.normal(0., .01 / np.sqrt(len(base.coef)), len(base.coef)), base.bias]
        accepted = None
        tried = []
        for eta in eta_grid:
            cand = _solve_div_objective(x, y, gram, rho, start, d_vecs, u_norms, eta, eps)
            ce, auc = score(cand)
            max_corr = _max_same_v_corr(cand.coef, gram, d_vecs, u_norms, prev_w) if cand.converged else 1.0
            tried.append(dict(eta=eta, ce=ce if np.isfinite(ce) else None,
                              auc=auc if np.isfinite(auc) else None, max_same_v_corr=max_corr))
            if (cand.converged and ce <= old_ce + cfg['ce_tol']
                    and auc >= old_auc - cfg['auc_tol'] and max_corr < max_corr_limit):
                accepted = (cand, eta, ce, auc, max_corr)
                break
        if accepted is None:
            chosen, chosen_eta, chosen_ce, chosen_auc, chosen_corr, fallback = (
                base, 0., old_ce, old_auc, 1.0, True
            )
        else:
            chosen, chosen_eta, chosen_ce, chosen_auc, chosen_corr = accepted
            fallback = False
        heads.append(chosen)
        if not fallback:
            repulsion.append(chosen)
        notes.append(dict(
            index=count + 1,
            eta=chosen_eta,
            ce=chosen_ce,
            auc=chosen_auc,
            max_same_v_corr=chosen_corr,
            retried=len(tried) > 1,
            fallback=fallback,
            steps=len(tried),
        ))
    return heads, dict(
        heads=notes,
        base_ce=old_ce,
        base_auc=old_auc,
        fallback_count=int(sum(r['fallback'] for r in notes)),
    )


def fit_div_v1(x, y, xcal, ycal, gram, rho, base, rng, cfg):
    """Historical S11B v1 DivDis head fitter for exact v1_disambig baseline."""
    eps = cfg['epsilon']
    old_ce = float(nll(ycal, base(xcal)).mean())
    old_auc = float(roc_auc_score(ycal, base(xcal)))
    previous = []

    def score(head):
        if not head.converged:
            return float('inf'), float('-inf')
        p = head(xcal)
        return float(nll(ycal, p).mean()), float(roc_auc_score(ycal, p))

    for _ in range(cfg['heads']):
        eta = float(cfg['v1_eta'])
        prev_w = np.stack([h.coef for h in previous]) if previous else np.empty((0, len(base.coef)))
        d_vecs = prev_w @ gram
        u_norms = np.sqrt(np.maximum(np.sum(prev_w * d_vecs, axis=1), 0.))
        start = np.r_[base.coef + rng.normal(0., .01 / np.sqrt(len(base.coef)), len(base.coef)), base.bias]
        head = _solve_div_objective(x, y, gram, rho, start, d_vecs, u_norms, eta, eps)
        ce, auc = score(head)
        ok = head.converged and ce <= old_ce + cfg['ce_tol'] and auc >= old_auc - cfg['auc_tol']
        if not ok:
            eta *= .5
            head = _solve_div_objective(x, y, gram, rho, start, d_vecs, u_norms, eta, eps)
            ce, auc = score(head)
            ok = head.converged and ce <= old_ce + cfg['ce_tol'] and auc >= old_auc - cfg['auc_tol']
        if not ok:
            head = base
        previous.append(head)
    return previous


def dedup_weights(logit_a, threshold=0.995):
    """Uniform equivalence-class weights for heads with Pearson logit correlation > threshold on A."""
    L = np.asarray(logit_a, dtype=float)
    m = L.shape[1]
    centered = L - L.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    adj = np.eye(m, dtype=bool)
    for i in range(m):
        for j in range(i + 1, m):
            if norms[i] <= 1e-12 and norms[j] <= 1e-12:
                same = abs(float(L[0, i] - L[0, j])) < 1e-6
            elif norms[i] <= 1e-12 or norms[j] <= 1e-12:
                same = False
            else:
                corr = float((centered[:, i] @ centered[:, j]) / (norms[i] * norms[j]))
                same = corr > threshold
            if same:
                adj[i, j] = adj[j, i] = True
    seen = np.zeros(m, dtype=bool)
    classes = []
    for start in range(m):
        if seen[start]:
            continue
        comp = []
        stack = [start]
        seen[start] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in np.flatnonzero(adj[cur]):
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(int(nxt))
        classes.append(sorted(comp))
    pi = np.zeros(m, dtype=float)
    n_cls = len(classes)
    for comp in classes:
        pi[comp] = 1.0 / (n_cls * len(comp))
    pi /= pi.sum()
    return pi, [len(c) for c in classes]


class Ranks:
    def __init__(self, a):
        self.ref = np.sort(a, axis=0)

    def __call__(self, x):
        return np.column_stack([
            (np.searchsorted(r, x[:, i], side='left') + np.searchsorted(r, x[:, i], side='right')) / (2 * len(r))
            for i, r in enumerate(self.ref.T)
        ])


@dataclass
class SourceCache:
    train_ids: np.ndarray
    cal_ids: np.ndarray
    sizes: np.ndarray
    scaler: Scaler
    x_s: np.ndarray
    x_cal: np.ndarray
    y: np.ndarray
    y_cal: np.ndarray
    rho: float
    base: Head
    sw_wl: Head
    sw_penalty: np.ndarray
    pca_proj: np.ndarray | None
    x_s_pca: np.ndarray
    x_cal_pca: np.ndarray
    base_pca: Head
    precond: object = None


@dataclass
class Prepared:
    u: object
    anchor: object
    s: object
    a: object
    h: object
    y: np.ndarray
    x_s: np.ndarray
    x_a: np.ndarray
    x_h: np.ndarray
    y_cal: np.ndarray
    x_cal: np.ndarray
    x_s_pca: np.ndarray
    x_cal_pca: np.ndarray
    x_a_pca: np.ndarray
    x_h_pca: np.ndarray
    base_pca: Head
    rho: float
    base: Head
    sw_wl: Head
    sw_penalty: np.ndarray
    dir_head: Head
    dir_penalty: np.ndarray | None
    delta_size: float
    up_scale: bool
    geom: object
    scores_a: np.ndarray
    scores_h: np.ndarray
    logits_a: np.ndarray
    logits_h: np.ndarray
    v1_iso_a: np.ndarray
    v1_iso_h: np.ndarray
    audit: dict
    precond: object = None


def close(a, b, limit):
    error = float(np.max(np.abs(a - b)))
    if not np.isfinite(error) or error >= limit:
        raise ValueError(f'Frozen baseline parity failed with error {error}')
    return error


def prepare_source(assets, u, plan):
    data = assets.data(u)
    s, c, _, _ = data.roles
    scale = Scaler.fit(s.mean_max)
    xs = scale(s.mean_max)
    xc = scale(c.mean_max)
    reg = assets.upstream_plan['laplacian']
    rho, base = select_ridge(xs, data.y, xc, data.y_cal, reg['rho'])
    wl_cfg = assets.s11a_plan['wl']
    s_graphs = dict(assets.graphs(u, sorted(int(g) for g in s.ids.tolist())))
    geom = one_geometry(s_graphs, s.ids, s.sizes, (plan['wl_depth'],), wl_cfg)
    _, (size_aff, _, _, _) = geom[plan['wl_depth']]
    ds = supported_operator(xs, size_aff)
    sw_penalty = scale_operator(ds, 1., wl_cfg['trace_floor'])
    sw_wl = fit_penalized_head(xs, data.y, rho, sw_penalty, 1., base)
    if not sw_wl.converged:
        raise ValueError('S11A size_weighted_wl/1 source head did not converge')
    xs64 = np.asarray(xs, dtype=float)
    xc64 = np.asarray(xc, dtype=float)
    pca_dim = plan['div']['pca']
    if xs64.shape[1] > pca_dim:
        _, vectors = np.linalg.eigh(xs64.T @ xs64 / len(xs64))
        pca_proj = vectors[:, -pca_dim:]
        xs_pca, xc_pca = xs64 @ pca_proj, xc64 @ pca_proj
    else:
        pca_proj = None
        xs_pca, xc_pca = xs64, xc64
    base_pca = logistic_head(xs_pca, data.y, rho)
    if not base_pca.converged:
        raise ValueError('PCA-64 source ridge baseline did not converge')
    from s11b_v2_update import build_source_preconditioner
    precond = build_source_preconditioner(xs, data.y, rho, base, sw_wl, sw_penalty * plan['updates']['dir_lambda'])
    return SourceCache(
        train_ids=s.ids,
        cal_ids=c.ids,
        sizes=s.sizes,
        scaler=scale,
        x_s=xs,
        x_cal=xc,
        y=data.y,
        y_cal=data.y_cal,
        rho=rho,
        base=base,
        sw_wl=sw_wl,
        sw_penalty=sw_penalty,
        pca_proj=pca_proj,
        x_s_pca=xs_pca,
        x_cal_pca=xc_pca,
        base_pca=base_pca,
        precond=precond,
    )


def prepare(assets, u, plan, source_cache=None):
    src = prepare_source(assets, u, plan) if source_cache is None else source_cache
    data = assets.data(u)
    s, c, a, h = data.roles
    if not np.array_equal(s.ids, src.train_ids) or not np.array_equal(c.ids, src.cal_ids):
        raise PermissionError('Source cache roster disagrees with unit source split')
    s10_old = assets.frozen_scores(u)
    s11a_old = assets.s11a_scores(u)
    if (not np.array_equal(s10_old['a_ids'], a.ids) or not np.array_equal(s10_old['h_ids'], h.ids)
            or not np.array_equal(s11a_old['A_ids'], a.ids) or not np.array_equal(s11a_old['H_ids'], h.ids)):
        raise PermissionError('S10a/S11A A or H score rosters differ')
    xa = src.scaler(a.mean_max)
    xh = src.scaler(h.mean_max)
    xa64 = np.asarray(xa, dtype=float)
    xh64 = np.asarray(xh, dtype=float)
    xa_pca = xa64 @ src.pca_proj if src.pca_proj is not None else xa64
    xh_pca = xh64 @ src.pca_proj if src.pca_proj is not None else xh64

    delta_size = float(np.median(a.sizes) - np.median(s.sizes))
    up_scale = bool(delta_size > 0.)
    dir_head = src.sw_wl if up_scale else src.base
    dir_penalty = src.sw_penalty * plan['updates']['dir_lambda'] if up_scale else None

    a_colors = feature_counts(assets.graphs(u, sorted(int(g) for g in a.ids.tolist())), plan['wl_depth'])
    empty = np.empty(0, dtype=a.ids.dtype)
    aa, _ = wl_features(a_colors, a.ids, empty, plan['wl_depth'])

    scores, logits, audit = {}, {}, {}
    for role, x, z in (('A', xa, data.anchor.a), ('H', xh, data.anchor.h)):
        plain_s10 = s10_old['excess_covariance|S|single__' + role]
        plain_s11a = s11a_old['plain_source_ridge|single__' + role]
        sw_s11a = s11a_old['size_weighted_wl/1|single__' + role]
        exposure = s10_old['exposure_partial_id|S|single__' + role]
        exp_log = s10_old['exposure_partial_id|S|single__' + role + '_logit']
        if not np.isfinite(exposure).all() or np.any((exposure < 0) | (exposure > 1)):
            raise ValueError('Archived exposure probabilities are invalid')
        dir_frozen = sw_s11a if up_scale else plain_s11a
        audit[role] = {
            'plain_source_ridge_s10a': close(src.base(x), plain_s10, plan['parity']),
            'plain_source_ridge': close(src.base(x), plain_s11a, plan['parity']),
            'size_weighted_wl/1|S': close(src.sw_wl(x), sw_s11a, plan['parity']),
            'dir_source_anchor|S': close(dir_head(x), dir_frozen, plan['parity']),
            'exposure_hazard|S': close(logit(np.clip(exposure, 1e-9, 1 - 1e-9)), exp_log, plan['parity']),
        }
        scores[role] = np.column_stack((z.gine, z.wl, z.rank, plain_s11a, sw_s11a, dir_frozen, exposure))
        logits[role] = np.column_stack((z.gine, z.wl, z.fusion, plain_s11a, sw_s11a, dir_frozen, exp_log))
        if scores[role].shape[1] != len(ANCHORS):
            raise AssertionError('Anchor score width mismatch')

    return Prepared(
        u=u,
        anchor=data.anchor,
        s=s,
        a=a,
        h=h,
        y=src.y,
        x_s=src.x_s,
        x_a=xa,
        x_h=xh,
        y_cal=src.y_cal,
        x_cal=src.x_cal,
        x_s_pca=src.x_s_pca,
        x_cal_pca=src.x_cal_pca,
        x_a_pca=xa_pca,
        x_h_pca=xh_pca,
        base_pca=src.base_pca,
        rho=src.rho,
        base=src.base,
        sw_wl=src.sw_wl,
        sw_penalty=src.sw_penalty,
        dir_head=dir_head,
        dir_penalty=dir_penalty,
        delta_size=delta_size,
        up_scale=up_scale,
        geom=aa,
        scores_a=scores['A'],
        scores_h=scores['H'],
        logits_a=logits['A'],
        logits_h=logits['H'],
        v1_iso_a=s10_old['target_wl_laplacian/1|S|single__A'],
        v1_iso_h=s10_old['target_wl_laplacian/1|S|single__H'],
        audit=audit,
        precond=src.precond,
    )


def _pack_committee(la_raw, lh_raw, clip, dedup_corr, groups, exact_groups, receipt=None):
    la = np.clip(la_raw, -clip, clip)
    lh = np.clip(lh_raw, -clip, clip)
    pa = expit(la)
    rank = Ranks(la)
    r_a, r_h = rank(la), rank(lh)
    pi, cls_sizes = dedup_weights(la, dedup_corr)
    corr, avg = same_rank_corr(la, groups)
    _, exact = same_rank_corr(la, exact_groups)
    unique = int(np.unique(r_a, axis=1).shape[1])
    diag = dict(
        **(receipt or {}),
        corr=corr,
        mean_abs_rank_corr=avg,
        exact_abs_rank_corr=exact,
        unique_heads=unique,
        effective_classes=len(cls_sizes),
        dedup_weights=pi.tolist(),
    )
    return dict(rank_a=r_a, rank_h=r_h, logit_a=la, logit_h=lh, prob_a=pa, weights=pi, diagnostic=diag)


def hypothesis_set(data, plan):
    cfg = plan['div']
    clip = float(plan['logit_clip'])
    dedup_corr = float(cfg['dedup_corr'])
    xs, xc, xa, xh = data.x_s_pca, data.x_cal_pca, data.x_a_pca, data.x_h_pca
    groups = groups_by_size(data.a.sizes, data.a.ids, cfg['min_exact'], cfg['min_merged'])
    exact_groups = groups_by_size(data.a.sizes, data.a.ids, 1, 1)
    centered = same_center(xa, groups)
    gram = centered.T @ centered

    alpha, beta = data.anchor.alpha, data.anchor.intercept
    wl_rank = Ranks(data.anchor.a.wl[:, None])
    wl_la = (alpha * wl_rank(data.anchor.a.wl[:, None]) + beta)[:, 0]
    wl_lh = (alpha * wl_rank(data.anchor.h.wl[:, None]) + beta)[:, 0]

    # 5 structural prior heads in native calibrated log-odds space:
    # 0: gine_raw, 1: wl_raw (cal), 2: fixed_fusion, 3: dir_source_anchor|S, 4: exposure_hazard|S
    prior_la = np.column_stack((
        data.anchor.a.gine,
        wl_la,
        data.anchor.a.fusion,
        data.logits_a[:, 5],
        data.logits_a[:, 6],
    ))
    prior_lh = np.column_stack((
        data.anchor.h.gine,
        wl_lh,
        data.anchor.h.fusion,
        data.logits_h[:, 5],
        data.logits_h[:, 6],
    ))

    result = {}
    div0_la = div0_lh = None
    for j in (0, *plan['div_seeds']):
        heads, receipt = fit_div_v2(
            xs, data.y, xc, data.y_cal, gram, data.rho, data.base_pca,
            rng_for(plan, data.u.name, 'div_v2', j), cfg,
        )
        dla = np.column_stack([est(xa) for est in heads])
        dlh = np.column_stack([est(xh) for est in heads])
        if j == 0:
            div0_la, div0_lh = dla, dlh
        result[j] = _pack_committee(
            np.column_stack((prior_la, dla)),
            np.column_stack((prior_lh, dlh)),
            clip, dedup_corr, groups, exact_groups, receipt,
        )

    # Surgical ablation committees at seed 0
    no_divdis = _pack_committee(prior_la, prior_lh, clip, dedup_corr, groups, exact_groups)

    nodir_prior_la = prior_la.copy()
    nodir_prior_lh = prior_lh.copy()
    nodir_prior_la[:, 3] = data.logits_a[:, 4]  # size_weighted_wl/1|S unconditionally
    nodir_prior_lh[:, 3] = data.logits_h[:, 4]
    no_dir_anchor = _pack_committee(
        np.column_stack((nodir_prior_la, div0_la)),
        np.column_stack((nodir_prior_lh, div0_lh)),
        clip, dedup_corr, groups, exact_groups,
    )

    # Historical S11B v1 hypothesis set (seed 0) for exact v1_disambig baseline
    v1_heads = fit_div_v1(
        xs, data.y, xc, data.y_cal, gram, data.rho, data.base_pca,
        rng_for(plan, data.u.name, 'div_v1', 0), cfg,
    )
    v1_sa = np.column_stack((
        data.anchor.a.gine, data.anchor.a.wl, data.anchor.a.rank, data.v1_iso_a, data.scores_a[:, 6],
        *[est(xa) for est in v1_heads],
    ))
    v1_sh = np.column_stack((
        data.anchor.h.gine, data.anchor.h.wl, data.anchor.h.rank, data.v1_iso_h, data.scores_h[:, 6],
        *[est(xh) for est in v1_heads],
    ))
    v1_rank = Ranks(v1_sa)
    v1_ra, v1_rh = v1_rank(v1_sa), v1_rank(v1_sh)
    v1_la, v1_lh = alpha * v1_ra + beta, alpha * v1_rh + beta
    v1_la[:, 2], v1_lh[:, 2] = data.anchor.a.fusion, data.anchor.h.fusion
    v1_pack = dict(rank_a=v1_ra, rank_h=v1_rh, logit_a=v1_la, logit_h=v1_lh)

    aux = dict(no_divdis=no_divdis, no_dir_anchor=no_dir_anchor, v1=v1_pack)
    meta = dict(
        group_sizes=[len(g) for g in groups],
        components=int(xs.shape[1]),
        wl_zero_rows=int(np.sum(data.geom.getnnz(axis=1) == 0)),
        delta_size=data.delta_size,
        up_scale=data.up_scale,
    )
    return result, aux, meta
