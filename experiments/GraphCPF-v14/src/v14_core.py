import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import rankdata


def pca(x):
    center = x.mean(0)
    _, s, v = np.linalg.svd(x - center, full_matrices=False)
    return center, v[:2].T, np.maximum(s[:2] / np.sqrt(len(x)), 0.05)


def project(models, c, d, m):
    pcs = [
        np.clip((x - u) @ v / scale, -2.5, 2.5)
        for x, (u, v, scale) in zip((c, d), models)
    ]
    return np.column_stack(
        [np.ones(len(m)), 2 * (rankdata(m) - 0.5) / len(m) - 1, *pcs]
    )


def features(cs, ct, ds, dt, ms, mt):
    models = pca(cs), pca(ds)
    return project(models, cs, ds, ms), project(models, ct, dt, mt)


def finite(*values):
    if not all(np.isfinite(x).all() for x in values):
        raise ArithmeticError("nonfinite V14 calibration or evidence")


def pinv(x):
    return np.linalg.pinv(x, rcond=1e-9)


def fit_measure(ps, a_s, y):
    """Rows in ps and a_s share one fixed order. Fold IDs have no task meaning."""
    finite(ps, *a_s, y)
    ws, maps = np.zeros((len(ps), 2)), []
    fold = np.random.default_rng(1401).permutation(np.arange(len(y)) % 4)
    for part in range(4):
        fit, hold = fold != part, fold == part
        f = ps[fit]
        u = y[fit] - f @ (pinv(f) @ y[fit])
        for j in range(2):
            a = a_s[j][fit]
            h = a - f @ (pinv(f) @ a)
            lam = np.sum(h * h) / len(h)
            finite(lam)
            if lam < 1e-12:
                continue
            if h.shape[1] < len(h):
                w = np.linalg.solve(h.T @ h + lam * np.eye(h.shape[1]), h.T @ u)
            else:
                w = h.T @ np.linalg.solve(h @ h.T + lam * np.eye(len(h)), u)
            norm = np.sqrt(np.mean((h @ w) ** 2))
            finite(norm)
            if norm <= 1e-8:
                continue
            w, mu = w / norm, a.mean(0)
            finite(mu, w)
            ws[hold, j] = (a_s[j][hold] - mu) @ w
            maps.append((j, mu, w))
    finite(ws)
    return ws, maps


def transform(maps, channels):
    wt = np.zeros((len(channels[0]), 2))
    for j, mu, w in maps:
        finite(mu, w)
        wt[:, j] += (channels[j] - mu) @ w / 4
    finite(wt)
    return wt


def measure(ps, pt, a_s, a_t, y):
    ws, maps = fit_measure(ps, a_s, y)
    return ws, transform(maps, a_t)


def calibrate(ps, ws, y):
    y = np.asarray(y, float)
    finite(ps, ws, y)
    if len(np.unique(y)) < 2:
        return dict(degenerate_calibration=True)
    ny_vec = y - ps @ (pinv(ps) @ y)
    ny = ny_vec @ ny_vec
    finite(ny)
    if ny < 1e-8:
        return dict(degenerate_calibration=True)
    d = ny_vec @ ws / ny
    B = pinv(ps) @ (ws - y[:, None] * d)
    e = ws - ps @ B - y[:, None] * d
    finite(d, B, e)
    cov = e.T @ e / len(e)
    finite(cov)
    L = np.linalg.cholesky(0.8 * cov + (0.1 * np.trace(cov) + 1e-6) * np.eye(2))
    finite(L, d)
    a = np.linalg.solve(L, d)
    k = np.linalg.norm(a)
    finite(k)
    if k < 1e-6:
        return dict(degenerate_calibration=True)

    J = np.column_stack([ps, y])
    G = pinv(J.T @ J)
    finite(B, d, L, ny, G)
    return dict(degenerate_calibration=False, B=B, d=d, L=L, nu=ny, G=G)


def adapt(
    pt,
    wt,
    cal,
    p0,
    level_only=False,
    shape_only=False,
    shuffle=None,
    diag=None,
    source_s0=4.0,
    target_tau=2.0,
    ridge_w=0.03,
    w_max=1.5,
):
    p0 = np.asarray(p0, float)
    n = len(pt)
    if diag is None:
        diag = {}
    diag.update(level=False, shape=False, b_raw=0.0, gamma=np.zeros(pt.shape[1] - 1))
    if not all(np.isfinite(x).all() for x in (pt, wt, p0)):
        raise ArithmeticError("nonfinite adaptation input")
    if not cal["degenerate_calibration"]:
        B, d, L, ny, G = (cal[key] for key in ("B", "d", "L", "nu", "G"))
        finite(B, d, L, ny, G)
    if n < 2:
        diag.update(singular=[], axes=0, svd_reason="n_t < 2")
        return p0.copy()
    F = pt[:, 1:] - pt[:, 1:].mean(0)
    U, s, vt = np.linalg.svd(F, full_matrices=False)
    X = U[:, s >= 0.2 * np.sqrt(n)] * np.sqrt(n)
    diag.update(singular=s, axes=X.shape[1])
    finite(s, X)
    if cal["degenerate_calibration"]:
        return p0.copy()
    a = np.linalg.solve(L, d)
    k = np.linalg.norm(a)
    finite(k)
    if not k >= 1e-6:
        raise ArithmeticError("kappa")
    strength = ny * np.linalg.norm(np.linalg.solve(L, np.maximum(d, 0))) ** 2
    finite(strength)
    alpha = (strength / (strength + source_s0)) ** 2
    finite(alpha)
    diag.update(F_s=strength, alpha=alpha, kappa=k, sign=np.sign(d))
    if alpha == 0:
        return p0.copy()
    zt = np.linalg.solve(L, (wt - pt @ B).T).T
    z = zt @ (a / k)
    o = zt @ np.array([-a[1], a[0]]) / k

    finite(z, o)
    ell = logit(np.clip(p0, 1e-6, 1 - 1e-6))
    p = expit(ell)

    def evidence(x, q):
        u = x * (z - k * q)[:, None]
        g = u.mean(0)
        finite(g)
        u = u - g
        K = x.T @ np.column_stack((pt, q)) / n
        h = x.T @ o / n
        V = (
            u.T @ u / (n * (n - 1))
            + K @ G @ K.T
            + np.outer(h, h)
            + 1e-9 * np.eye(len(g))
        )
        finite(V)
        strength_t = g @ np.linalg.solve(V, g)
        finite(strength_t, np.linalg.norm(h), np.linalg.norm(g))
        diag.setdefault("evidence", []).append(
            [strength_t, np.linalg.norm(h) / max(np.linalg.norm(g), 1e-12)]
        )
        return max(0.0, 1 - target_tau * len(g) / max(strength_t, 1e-12)) * g / k

    def intercept(base, desired):
        try:
            return brentq(lambda b: expit(base + b).mean() - desired, -80.0, 80.0)
        except (RuntimeError, ValueError) as exc:
            raise ArithmeticError("intercept") from exc

    inc = 0 if shape_only else evidence(np.ones((n, 1)), p)[0]
    finite(inc)
    target = np.clip(p.mean() + inc, expit(ell - 2).mean(), expit(ell + 2).mean())
    b = alpha * intercept(ell, target) if inc != 0 else 0.0
    pb = expit(ell + b)
    base = pb if b != 0 else p0.copy()
    diag.update(b_raw=b, level=b != 0, level_cap=abs(b) >= 2 * alpha - 1e-12)
    if shuffle is not None:
        ix = np.random.default_rng(shuffle).permutation(n)
        z, o = z[ix], o[ix]
    if level_only:
        return base
    if X.shape[1] == 0:
        return base
    inc_x = evidence(X, pb)
    finite(inc_x)
    if not np.any(inc_x):
        return base
    X1 = np.column_stack([np.ones(n), X])
    M = X1.T @ pb / n + np.r_[0.0, inc_x]
    ridge = np.r_[0.0, np.full(len(inc_x), ridge_w)]

    def objective(t):
        v = ell + X1 @ t
        loss = np.logaddexp(0.0, v).mean() - t @ M + 0.5 * t @ (ridge * t)
        grad = X1.T @ expit(v) / n - M + ridge * t
        return loss, grad

    def hessian(t):
        q = expit(ell + X1 @ t)
        return (X1.T * (q * (1 - q))) @ X1 / n + np.diag(ridge)

    try:
        res = minimize(
            objective,
            np.r_[b, np.zeros(X.shape[1])],
            jac=True,
            hess=hessian,
            method="trust-exact",
            options={"gtol": 1e-10, "maxiter": 100},
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise ArithmeticError("trust-exact") from exc
    if (
        not np.isfinite(res.x).all()
        or not np.isfinite(res.jac).all()
        or np.max(np.abs(res.jac)) > 1e-6
    ):
        raise ArithmeticError("target moment solve did not converge")
    w = res.x[1:]
    w = alpha * w / max(1.0, np.linalg.norm(w) / w_max)
    new = ell + X @ w
    final = intercept(new, pb.mean())
    keep = s >= 0.2 * np.sqrt(n)
    gamma = vt[keep].T @ (np.sqrt(n) / s[keep] * w)
    diag.update(
        shape=True,
        shape_cap=np.linalg.norm(res.x[1:]) >= w_max,
        gamma=gamma,
        b_raw=final - pt[:, 1:].mean(0) @ gamma,
    )
    return expit(new + final)


def wrong(pt, p0, donor):
    if not donor["level"] and not donor["shape"]:
        return p0.copy()
    return expit(
        logit(np.clip(p0, 1e-6, 1 - 1e-6)) + donor["b_raw"] + pt[:, 1:] @ donor["gamma"]
    )
