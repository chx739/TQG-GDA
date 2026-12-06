"""Direction-aware source-anchored updates, KL-controlled reweighting, and OOF unified simplex."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from s10_linear import logistic_head, nll


@dataclass
class Margins:
    a: np.ndarray
    h: np.ndarray
    la: np.ndarray
    lh: np.ndarray

    @classmethod
    def logits(cls, a, h):
        return cls(a, h, a, h)


def balanced(y):
    by = np.bincount(y.astype(int), minlength=2)
    if by.min() == 0:
        return np.full(len(y), 1. / len(y))
    return 1. / (2. * by[y])


def minority_count(y):
    if len(y) == 0:
        return 0
    return int(np.bincount(y.astype(int), minlength=2).min())


def max_allowed_mu(y):
    """Strict minority-class sample guardrail for wide-range mu."""
    n_min = minority_count(y)
    if n_min == 0:
        return 0.
    if n_min == 1:
        return 0.25
    if n_min == 2:
        return 1.0
    return float('inf')


def simplex(x, y, tau, prior_vec):
    m = x.shape[1]
    prior = np.asarray(prior_vec, dtype=float)
    prior = prior / prior.sum()
    mixed = np.unique(y).size == 2
    w = balanced(y)

    def loss(p):
        a, b = p[:m], p[m]
        s = x @ a + b
        err = w * (expit(s) - y)
        d = a - prior
        return float(w @ nll(y, s) + tau * (d @ d)), np.r_[x.T @ err + 2. * tau * d, err.sum()]

    opt = minimize(
        loss,
        np.r_[prior, 0.],
        jac=True,
        method='SLSQP',
        bounds=[(0., 1.)] * m + [(None, None) if mixed else (0., 0.)],
        constraints=[dict(type='eq', fun=lambda z: z[:m].sum() - 1., jac=lambda z: np.r_[np.ones(m), 0.])],
        options={'ftol': 1e-12, 'maxiter': 200},
    )
    if (not opt.success or not np.isfinite(opt.x).all() or abs(opt.x[:m].sum() - 1.) > 1e-8
            or np.min(opt.x[:m]) < -1e-10):
        return prior.copy(), 0., False
    a = np.maximum(opt.x[:m], 0.)
    return a / a.sum(), float(opt.x[m]), True


def disambig(hyp, ix, y, cfg):
    m = hyp['logit_a'].shape[1]
    prior = np.eye(m)[2]
    weight, b, ok = simplex(hyp['logit_a'][ix], y, float(cfg['tau']), prior)
    frozen = bool(np.array_equal(weight, prior) and b == 0.)
    return (
        Margins.logits(hyp['logit_a'] @ weight + b, hyp['logit_h'] @ weight + b),
        dict(weights=weight, bias=b, single_class=np.unique(y).size < 2, fallback=not ok or frozen),
    )


def dfr(data, ix, y, rho, baseline):
    if np.unique(y).size < 2:
        return baseline, dict(fallback=True, single_class=True)
    h = logistic_head(np.asarray(data.x_a[ix], dtype=float), y, rho, weights=balanced(y))
    if not h.converged:
        return baseline, dict(fallback=True, single_class=False)
    return Margins.logits(h(data.x_a), h(data.x_h)), dict(fallback=False, single_class=False)


def naive(hyp, ix, y):
    costs = balanced(y) @ nll(y[:, None], hyp['logit_a'][ix])
    j = int(np.argmin(costs))
    return (
        Margins.logits(hyp['logit_a'][:, j], hyp['logit_h'][:, j]),
        dict(selected_head=j, fallback=False, single_class=np.unique(y).size < 2),
    )


def smooth(impact, beta):
    z = beta * np.asarray(impact, dtype=float)
    logw = z - logsumexp(z)
    w = np.exp(logw)
    kl = max(0., float(w @ (logw + np.log(len(w)))))
    return w, kl


def fold_out(y, rng):
    """Deterministic 3-fold class-stratified split of Q_K."""
    bins = [[] for _ in range(3)]
    start = 0
    for label in (0, 1):
        a = rng.permutation(np.flatnonzero(y == label))
        for j, i in enumerate(a):
            bins[(start + j) % 3].append(i)
        start = (start + len(a)) % 3
    full = np.arange(len(y))
    return [(np.setdiff1d(full, held), np.sort(held)) for held in bins if held]


def select_cv(y, baseline, candidates, multiplier, allowed_keys=None):
    w = balanced(y)
    source = nll(y, baseline)
    diag = {}
    for key, p in candidates.items():
        d = source - nll(y, p)
        gain = float(w @ d)
        se = float(np.sqrt(np.sum(w ** 2 * (d - gain) ** 2)))
        diag[f'{key:g}'] = dict(gain=gain, se=se)
    pool = candidates.keys() if allowed_keys is None else [k for k in candidates if k in allowed_keys]
    viable = [k for k in pool if diag[f'{k:g}']['gain'] > multiplier * diag[f'{k:g}']['se']]
    pick = min(viable, key=lambda k: (-diag[f'{k:g}']['gain'], k)) if viable else 0.
    return float(pick), diag


def design(x):
    return np.column_stack((x, np.ones(len(x))))


@dataclass
class SourceBlock:
    start: np.ndarray
    base_s: np.ndarray
    transform: np.ndarray
    x: np.ndarray
    reg: np.ndarray
    linear: np.ndarray
    factor: tuple
    grad: np.ndarray | None
    centered_zero: np.ndarray | None


def _make_source_block(xs, y, head, rho, penalty=None, center=None, need_grad=False, solve_zero=False):
    p = xs.shape[1]
    start = np.r_[head.coef, head.bias]
    base_s = xs @ start
    cur = expit(base_s)
    q = np.diag(np.r_[np.full(p - 1, rho), 0.])
    if penalty is not None:
        q[:-1, :-1] += penalty
    h = xs.T @ ((cur * (1. - cur))[:, None] * xs) / len(xs) + q
    chol = np.linalg.cholesky(h)
    transform = solve_triangular(chol.T, np.eye(p), lower=False)
    x_trans = np.ascontiguousarray(xs @ transform)
    reg = transform.T @ q @ transform
    move = q @ start
    if center is not None:
        move[:-1] -= rho * center
    linear = transform.T @ move
    factor = cho_factor(h, lower=True)
    grad = xs * (cur - y)[:, None] if need_grad else None
    block = SourceBlock(start, base_s, transform, x_trans, reg, linear, factor, grad, None)
    if solve_zero:
        uniform = np.full(len(xs), 1. / len(xs))
        zero = _solve_block(block, y, uniform)
        if zero is None:
            raise ValueError('Centered source-only objective did not converge')
        block.centered_zero = zero
    return block


def _solve_block(block, y_s, weight, za=None, da=None, yq=None, mu=0., init=None):
    qw = balanced(yq) * mu if za is not None else None
    x0 = np.zeros(len(block.start)) if init is None else init

    def objective(t):
        z = block.base_s + block.x @ t
        reg = block.reg @ t
        value = weight @ nll(y_s, z) + .5 * (t @ reg) + block.linear @ t
        g = block.x.T @ (weight * (expit(z) - y_s)) + reg + block.linear
        if za is not None:
            a = da + za @ t
            value += qw @ nll(yq, a)
            g += za.T @ (qw * (expit(a) - yq))
        return float(value), g

    fit = minimize(
        objective,
        x0,
        jac=True,
        method='L-BFGS-B',
        options={'gtol': 1e-7, 'ftol': 1e-12, 'maxiter': 150},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        if init is not None:
            return _solve_block(block, y_s, weight, za, da, yq, mu, init=None)
        return None
    return fit.x


@dataclass
class SourcePreconditioner:
    rw: SourceBlock
    an_down: SourceBlock
    an_up: SourceBlock


def build_source_preconditioner(x_s, y, rho, base, sw_wl, up_penalty):
    xs = design(np.asarray(x_s, dtype=float))
    rw = _make_source_block(xs, y, base, rho, penalty=None, center=None, need_grad=True, solve_zero=False)
    # an_down shares rw's exact Hessian, transform, and transformed xs; only linear=0 and centered_zero differ!
    an_down = SourceBlock(
        start=rw.start,
        base_s=rw.base_s,
        transform=rw.transform,
        x=rw.x,
        reg=rw.reg,
        linear=np.zeros_like(rw.linear),
        factor=rw.factor,
        grad=None,
        centered_zero=None,
    )
    uniform = np.full(len(xs), 1. / len(xs))
    zero_down = _solve_block(an_down, y, uniform)
    if zero_down is None:
        raise ValueError('Centered down-scale source objective did not converge')
    an_down.centered_zero = zero_down
    an_up = _make_source_block(
        xs, y, sw_wl, rho, penalty=up_penalty, center=sw_wl.coef, need_grad=False, solve_zero=True,
    )
    return SourcePreconditioner(rw=rw, an_down=an_down, an_up=an_up)


class ConditionalFit:
    """Target-bound view over a preconditioned source block."""

    def __init__(self, block, y_s, xa_design, xh_design):
        self.block = block
        self.y = y_s
        self.xa = xa_design
        self.base_s = block.base_s
        self.x = block.x
        self.reg = block.reg
        self.linear = block.linear
        self.factor = block.factor
        self.centered_zero = block.centered_zero
        self.base_a = xa_design @ block.start
        self.base_h = xh_design @ block.start
        self.a = np.ascontiguousarray(xa_design @ block.transform)
        self.h = np.ascontiguousarray(xh_design @ block.transform)

    def solve(self, weight, ix=None, yq=None, mu=0., init=None):
        za = self.a[ix] if ix is not None else None
        da = self.base_a[ix] if ix is not None else None
        return _solve_block(self.block, self.y, weight, za, da, yq, mu, init=init)

    def held(self, w, ix):
        return self.base_a[ix] + self.a[ix] @ w

    def margins(self, w):
        return Margins.logits(self.base_a + self.a @ w, self.base_h + self.h @ w)


class ActiveFits:
    def __init__(self, prepared, cfg, clip=12.0):
        self.data = prepared
        self.cfg = cfg
        self.clip = float(clip)
        precond = prepared.precond
        if precond is None:
            up_pen = prepared.sw_penalty * float(cfg.get('dir_lambda', 1.0))
            precond = build_source_preconditioner(
                prepared.x_s, prepared.y, prepared.rho, prepared.base, prepared.sw_wl, up_pen,
            )
        xa_d = design(np.asarray(prepared.x_a, dtype=float))
        xh_d = design(np.asarray(prepared.x_h, dtype=float))
        self.rw = ConditionalFit(precond.rw, prepared.y, xa_d, xh_d)
        self.an_down = ConditionalFit(precond.an_down, prepared.y, xa_d, xh_d)
        self.an_up = ConditionalFit(precond.an_up, prepared.y, xa_d, xh_d)
        self.an = self.an_up if prepared.up_scale else self.an_down
        self.centered_source = self.an.centered_zero
        self.uniform = np.full(len(prepared.y), 1. / len(prepared.y))
        self.grad = precond.rw.grad

    def impact(self, ix, y):
        ps = expit(self.rw.base_a[ix])
        g = self.rw.xa[ix].T @ (balanced(y) * (ps - y))
        raw = self.grad @ cho_solve(self.rw.factor, g)
        return (raw - raw.mean()) / (raw.std() + 1e-8)

    def reweight(self, ix, y, folds):
        fallback = Margins.logits(self.rw.base_a, self.rw.base_h)
        zero_oof = np.clip(self.rw.base_a[ix], -self.clip, self.clip)
        n_min = minority_count(y)
        full = self.impact(ix, y)
        influence_sd = float(full.std())
        if n_min < 2 or folds is None or len(folds) < 2:
            return fallback, dict(
                beta=0., beta_cv=0., kl=0., fallback=True,
                single_class=np.unique(y).size < 2, n_min=n_min, cv={}, influence_sd=influence_sd,
            ), zero_oof

        source = [self.impact(ix[tr], y[tr]) for tr, _ in folds]
        values = {}
        feasible_betas = set()
        for b in sorted(float(v) for v in self.cfg['beta'] if v > 0):
            _, kl_full = smooth(full, b)
            if kl_full <= self.cfg['kl']:
                feasible_betas.add(b)
            ws = [smooth(v, b) for v in source]
            held = np.empty(len(y), dtype=float)
            for (_, va), (weight, kl_f) in zip(folds, ws, strict=True):
                fit = self.rw.solve(weight) if kl_f <= self.cfg['kl'] else None
                held[va] = self.rw.held(fit, ix[va]) if fit is not None else self.rw.base_a[ix[va]]
            values[b] = held

        proposed, cv = select_cv(y, self.rw.base_a[ix], values, self.cfg['min_gain_se'], allowed_keys=feasible_betas)
        weights, kl = smooth(full, proposed) if proposed > 0 else (self.uniform, 0.)
        best = self.rw.solve(weights) if proposed > 0 and kl <= self.cfg['kl'] else None
        beta = proposed if best is not None else 0.
        oof = np.clip(values[beta], -self.clip, self.clip) if beta > 0 else zero_oof
        return (
            self.rw.margins(best) if beta > 0 else fallback,
            dict(
                beta=beta, beta_cv=proposed, kl=kl if beta > 0 else 0., cv=cv,
                fallback=beta == 0., single_class=False, n_min=n_min, influence_sd=influence_sd,
            ),
            oof,
        )

    def dir_anchored(self, ix, y, folds, *, force_up=False):
        an = self.an_up if force_up else self.an
        fallback = Margins.logits(an.base_a, an.base_h)
        zero_oof = np.clip(an.base_a[ix], -self.clip, self.clip)
        n_min = minority_count(y)
        cap = max_allowed_mu(y)
        max_grid_mu = float(max(self.cfg['mu']))
        cap_json = cap if np.isfinite(cap) else max_grid_mu
        if n_min == 0 or cap <= 0. or folds is None or len(folds) < 2:
            return fallback, dict(
                mu=0., mu_cv=0., fallback=True, single_class=np.unique(y).size < 2,
                n_min=n_min, max_mu=0., cv={},
            ), zero_oof

        allowed_mus = [float(m) for m in sorted(self.cfg['mu']) if 0. < m <= cap]
        values = {}
        for mu in allowed_mus:
            held = np.empty(len(y), dtype=float)
            for tr, va in folds:
                fold_mu = min(mu, 0.25) if minority_count(y[tr]) == 0 else mu
                fit = an.solve(self.uniform, ix[tr], y[tr], fold_mu)
                if fit is None:
                    break
                held[va] = an.held(fit, ix[va])
            else:
                values[mu] = held

        zero = an.held(an.centered_zero, ix)
        proposed, cv = select_cv(y, zero, values, self.cfg['min_gain_se'])
        best = an.solve(self.uniform, ix, y, proposed) if proposed > 0 and proposed <= cap else None
        mu = proposed if best is not None else 0.
        # For unified OOF integration, n_min < 2 falls back to the zero-point anchor head.
        oof = np.clip(values[mu], -self.clip, self.clip) if (mu > 0 and n_min >= 2) else zero_oof
        return (
            an.margins(best) if mu > 0 else fallback,
            dict(
                mu=mu, mu_cv=proposed, cv=cv, fallback=mu == 0.,
                single_class=False, n_min=n_min, max_mu=cap_json,
            ),
            oof,
        )

    def unified_matrices(self, hyp, ix, y, dir_res, rw_res, *, up_prior=None):
        dir_margins, _, dir_oof = dir_res
        rw_margins, _, rw_oof = rw_res
        n_min = minority_count(y)
        use_up = self.data.up_scale if up_prior is None else bool(up_prior)

        static_a = hyp['logit_a']
        static_h = hyp['logit_h']
        m_static = static_a.shape[1]

        # When n_min < 2, dynamic heads revert to their zero-point source anchors on both OOF and full A/H.
        if n_min < 2:
            an_ref = self.an_up if (up_prior is True and not self.data.up_scale) else self.an
            oof_11 = np.clip(an_ref.base_a[ix], -self.clip, self.clip)
            oof_12 = np.clip(self.rw.base_a[ix], -self.clip, self.clip)
            full_a_11 = np.clip(an_ref.base_a, -self.clip, self.clip)
            full_h_11 = np.clip(an_ref.base_h, -self.clip, self.clip)
            full_a_12 = np.clip(self.rw.base_a, -self.clip, self.clip)
            full_h_12 = np.clip(self.rw.base_h, -self.clip, self.clip)
        else:
            oof_11 = dir_oof
            oof_12 = rw_oof
            full_a_11 = np.clip(dir_margins.la, -self.clip, self.clip)
            full_h_11 = np.clip(dir_margins.lh, -self.clip, self.clip)
            full_a_12 = np.clip(rw_margins.la, -self.clip, self.clip)
            full_h_12 = np.clip(rw_margins.lh, -self.clip, self.clip)

        L_q = np.column_stack((static_a[ix], oof_11, oof_12))
        L_a = np.column_stack((static_a, full_a_11, full_a_12))
        L_h = np.column_stack((static_h, full_h_11, full_h_12))

        m_total = m_static + 2
        prior = np.zeros(m_total, dtype=float)
        if use_up:
            prior[2] = 0.5  # fixed_fusion
            prior[3] = 0.5  # dir_source_anchor|S (size_weighted_wl/1|S)
        else:
            prior[2] = 1.0  # fixed_fusion
        return L_q, L_a, L_h, prior

    def unified(self, hyp, ix, y, dir_res, rw_res, *, up_prior=None):
        """12D (or 7D in no_divdis) log-odds simplex over static heads + 3-fold OOF dynamic heads."""
        _, dir_stat, _ = dir_res
        _, rw_stat, _ = rw_res
        n_min = minority_count(y)
        L_q, L_a, L_h, prior = self.unified_matrices(hyp, ix, y, dir_res, rw_res, up_prior=up_prior)
        weight, b, ok = simplex(L_q, y, float(self.cfg['tau_uni']), prior)
        frozen = bool(np.allclose(weight, prior, atol=1e-12, rtol=0.) and b == 0.)
        return (
            Margins.logits(L_a @ weight + b, L_h @ weight + b),
            dict(
                weights=weight,
                bias=b,
                single_class=np.unique(y).size < 2,
                n_min=n_min,
                oof_reverted=n_min < 2,
                mu_star=dir_stat['mu'],
                beta_star=rw_stat['beta'],
                fallback=not ok or frozen,
            ),
        )
