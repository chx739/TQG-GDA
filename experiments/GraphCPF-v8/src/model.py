"""Conditional SS supervision, bounded TS evidence and blind audit."""

from common import np, require, stats, ratio, error, ARMS, KEYS, monotonic
from transfer import features, replay_votes
from scipy.special import expit, logit
from scipy.optimize import minimize


def groups(i, a, b):
    w = np.zeros(len(i))
    audit = {}
    for x in range(2):
        for y in range(2):
            mask = (a == x) & (b == y)
            _, inverse, count = np.unique(i[mask], return_inverse=True, return_counts=True)
            if len(count):
                w[mask] = 0.25 / len(count) / count[inverse]
            audit[str(x) + str(y)] = dict(
                queries=len(count), pairs=int(mask.sum()), weight=w[mask].sum(), references=stats(count)
            )
    return w, audit


def objective(theta, X, r, w):
    z = X @ theta
    loss = w @ (np.logaddexp(0, z) - r * z) + 0.005 * (theta @ theta)
    grad = X.T @ (w * (expit(z) - r)) + 0.01 * theta
    require(np.isfinite(loss) and np.isfinite(grad).all())
    return loss, grad


def fit(row, ctx, arm, y):
    start = monotonic()
    ok = row.geom[:, 0] > 0
    X = features(row, ctx, arm)[ok]
    require(np.isfinite(X).all())
    i = row.i[ok]
    a, b = y[i], y[row.j[ok]]
    w, report = groups(i, a, b)
    r = (a == b).astype(float)
    theta = np.zeros((2, 70))
    channels = []
    for j in range(2):
        keep = b == j
        args = (X[keep], r[keep], w[keep])
        frozen = len(np.unique(a[keep])) < 2
        nit = 0
        reason = "missing"
        if not frozen:
            out = minimize(
                objective,
                theta[j],
                args=args,
                method="L-BFGS-B",
                jac=True,
                options=dict(maxiter=500, gtol=1e-8, ftol=0, maxls=50),
            )
            nit = int(out.nit)
            require(
                out.success or (out.status == 1 and nit == 500 and "ITERATIONS" in out.message),
                str(out.message),
            )
            require(np.isfinite(out.fun) and np.isfinite(out.jac).all())
            theta[j] = out.x
            reason = "limit" if nit == 500 else "gradient" if np.max(abs(out.jac)) <= 1e-8 else "objective"
        loss, grad = objective(theta[j], *args)
        z = X[keep] @ theta[j]
        channels.append(
            dict(
                frozen=frozen,
                status=reason,
                iterations=nit,
                norm=np.linalg.norm(theta[j]),
                loss=loss,
                gradient_inf=np.max(abs(grad)),
                training_accuracy=ratio(((z > 0) == r[keep]).sum(), len(z)),
            )
        )
    require(not theta[:, ~X.any(0)].any())
    return theta, dict(groups=report, channels=channels, seconds=monotonic() - start)


def evidence(eta, b):
    f0, f1 = -eta[:, 0], eta[:, 1]
    shared = (f0 + f1) / 2
    inter = (2 * b - 1) * (f1 - f0) / 2
    full = np.where(b, f1, f0)
    swap = np.where(b, f0, f1)
    error(shared + inter, full, absolute=True)
    error(shared - inter, swap, absolute=True)
    return {
        "Full": full,
        "Shared-only": shared,
        "Interaction-only": inter,
        "Label-swap": swap,
        "RawBound": 2 * b - 1,
    }


def shifted(p, d):
    return expit(logit(p) + d)


def summary(row, ctx, X, eta, mask):
    def dist(a):
        return [stats(x) for x in a[mask].T]

    def fraction(a):
        return ratio(a[mask].sum(), a[mask].size)

    def sides(a):
        return dist(np.linalg.norm(a.reshape(-1, 2, 16), axis=2))

    return dict(
        n=int(mask.sum()),
        features=dist(X[:, :69]),
        eta=dist(eta),
        common=stats(ctx[1][mask]),
        zero_context=fraction(ctx[0] == 0),
        hub=ctx[2],
        D=stats([row.bank[a][b] for k, (a, b) in enumerate(row.pairs) if mask[k]]),
        u=sides(row.u),
        delta=sides(row.delta),
        xi=sides(row.xi),
        zero={k: dist((getattr(row, k) == 0).astype(float)) for k in ("u", "delta", "xi")},
        saturated=dist((abs(row.xi) >= 0.99).astype(float)),
        large_eta=[fraction(abs(x) >= 1) for x in eta.T],
    )


def extrapolation(ss, ts, cs, ct, theta):
    audit = {}
    arrays = []
    for key, row, ctx in [("SS", ss, cs), ("TS", ts, ct)]:
        X = features(row, ctx, "Full")
        eta = X @ theta.T
        ok = X[:, 0] > 0
        audit[key] = {
            name: summary(row, ctx, X, eta, mask)
            for name, mask in [("all", np.ones_like(ok)), ("positive", ok)]
        }
        arrays.append(np.column_stack([X[:, :69], eta, ctx[1]]))
    ref = arrays[0][ss.geom[:, 0] > 0]
    if not len(ref):
        return audit, None
    lo, hi = np.quantile(ref, [0.01, 0.99], axis=0)
    outside = (arrays[1] < lo) | (arrays[1] > hi)
    for name, mask in [("all", np.ones(len(ts.i), bool)), ("positive", ts.geom[:, 0] > 0)]:
        audit["TS"][name]["outside_fraction"] = outside[mask].mean(0).tolist() if mask.any() else None
        audit["TS"][name]["shift_size_omega"] = (
            (arrays[1][mask, 3:5].mean(0) - ref[:, 3:5].mean(0)).tolist() if mask.any() else None
        )
    return audit, outside[:, 3]


def bounded(c, m, h, add, raw):
    e = np.clip(raw, -1, 1)
    delta = add(e)
    p = np.where(delta == 0, c, expit(m + delta))
    require((abs(delta) <= h + 1e-12).all() and (h < 0.9).all() and (h >= 0).all())
    require(not (((p > 0.5) != (c > 0.5)) & (abs(m) > h)).any())
    return p, delta, add(abs(e))


def predict(ss, ts, cs, ct, source_context, weights, y, g):
    r = ts.history
    c, m, d = r.p["C"], r.m, r.d
    a = replay_votes(r, y)
    n = len(m)
    i, j = ts.i, ts.j
    b = y[j]
    alpha = 0.9 * ts.mass / (1 + a.source_mass + a.target_mass)[i]

    def add(v):
        return np.bincount(i, weights=alpha * v, minlength=n).astype(float)

    h = add(np.ones(len(i)))
    r.audit["first_h"] = error(h, a.one_h, absolute=True)
    r.audit["first_z"] = error(add(b), a.one_z, absolute=True)
    X = features(ts, ct, "Full")
    theta = weights["Full"]
    eta = X @ theta.T
    raw = evidence(eta, b)
    for arm in ARMS[1:]:
        x = features(ts, source_context if arm == "SourceContext" else ct, arm)
        raw[arm] = evidence(x @ weights[arm].T, b)["Full"]
    prob = r.p.copy()
    delta = {}
    movements = {}
    graph = {}
    for arm, v in raw.items():
        p, u, den = bounded(c, m, h, add, v)
        prob[arm] = p
        delta[arm] = u
        flip = (p > 0.5).astype(int) - (c > 0.5)
        utilization = [ratio(x, z) for x, z in zip(abs(u), h)]
        cancellation = [1 - x / z if z else None for x, z in zip(abs(u), den)]
        graph[arm] = dict(
            delta=u.tolist(), flip=flip.tolist(), utilization=utilization, cancellation=cancellation
        )
        movements[arm] = dict(
            delta=stats(u),
            flip=int((flip != 0).sum()),
            up=int((flip > 0).sum()),
            down=int((flip < 0).sum()),
            utilization=stats([x for x in utilization if x is not None]),
            no_h=utilization.count(None),
            cancellation=stats([x for x in cancellation if x is not None]),
            no_evidence=cancellation.count(None),
            sign_agreement=float((np.sign(u) == np.sign(delta["Full"])).mean()),
            overlap=int(((flip != 0) & ((prob["Full"] > 0.5) != (c > 0.5))).sum()),
            clipping=stats(add(abs(v - np.clip(v, -1, 1)))),
        )
    r.audit["RawBound"] = error(delta["RawBound"], 2 * a.one_z - h, absolute=True)
    prob.update(
        {
            "C-shift": expit(m + d),
            "Full+Prior-Last": expit(m + delta["Full"] + d),
            "Damp+Prior-Last": shifted(prob["Damp"], d),
        }
    )
    require(set(prob) == set(KEYS))
    parts = (2 * b[:, None] - 1) * theta[b] * X
    blocks = {}
    total = np.zeros(len(b))
    for name, sl in zip(
        ("intercept", "Q", "mean", "maximum", "size", "omega", "query", "ref", "omega_query", "omega_ref"),
        [
            slice(69, 70),
            *[slice(k, k + 1) for k in range(5)],
            slice(5, 21),
            slice(21, 37),
            slice(37, 53),
            slice(53, 69),
        ],
        strict=True,
    ):
        v = parts[:, sl].sum(1)
        total += v
        blocks[name] = dict(absolute=stats(add(abs(v))), net=stats(abs(add(v))))
    r.audit["decomposition"] = error(total, raw["Full"], absolute=True)
    distributions, out = extrapolation(ss, ts, cs, ct, theta)
    diag = dict(
        replay=r.audit,
        blocks=blocks,
        distributions=distributions,
        movements=movements,
        S=stats(a.source_mass),
        T=stats(a.target_mass),
        h=stats(h),
        multi_h=stats(r.h),
        possible=int((abs(m) <= h).sum()),
        empty=int((h == 0).sum()),
        geometry=g.audit,
        lp=ts.meta,
        d=d,
    )
    pred = dict(
        ids=g.ids,
        m=m.tolist(),
        h=h.tolist(),
        S=a.source_mass.tolist(),
        T=a.target_mass.tolist(),
        multi_h=r.h.tolist(),
        d=d,
        possible=(abs(m) <= h).tolist(),
        graph=graph,
        sizes=[g.raw[k] for k in g.ids],
        context=(add(ct[0] > 0) > 0).tolist(),
        extrapolated=(add(out) > h / 2).tolist() if out is not None else [None] * n,
        prob={k: v.tolist() for k, v in prob.items()},
    )
    pairs = dict(
        i=i,
        j=j,
        eta=eta,
        alpha=alpha,
        X=X,
        raw=np.column_stack(list(raw.values())),
        u=ts.u,
        delta=ts.delta,
        common=ct[1],
    )
    return pred, diag, pairs
