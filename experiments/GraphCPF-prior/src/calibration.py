"""Binary prior estimators. Only source labels enter probe."""

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize


def prior(p):
    return np.clip(p, 0.0001, 0.9999)


def em(x, p):
    v = p
    for _ in range(200):
        u = prior(expit(x + logit(v) - logit(p)).mean())
        if abs(u - v) < 1e-10:
            return u
        v = u
    return v


def probe(src, x, y, near, ratio):
    p = y.mean()
    q = y[near].mean()
    m = src[near]
    l = y[near]
    b = brentq(lambda b: (expit(m + b) - l).mean() + 0.01 * b, -101, 101)

    def fun(v):
        z = v[0] * m + v[1]
        r = expit(z) - l
        return np.logaddexp(0, (1 - 2 * l) * z).mean(), np.array(
            [np.mean(r * m), r.mean()]
        )

    opt = minimize(
        fun,
        [1.0, 0.0],
        jac=True,
        bounds=[(1e-8, None), (None, None)],
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    assert opt.success
    a, c = opt.x
    base = {
        "EM": (em(x, p), p, 1, 0),
        "Shift": (em(x + b, q), q, 1, b),
        "Platt": (em(a * x + c, q), q, a, c),
    }
    for pref, sel in [("", slice(None)), ("N", near)]:
        for key, f in [("H", lambda z: z > 0), ("S", expit)]:
            z = f(src[sel])
            lab = y[sel]
            lo = z[lab == 0].mean()
            gap = z[lab == 1].mean() - lo
            base[pref + key] = (
                prior((f(x).mean() - lo) / gap) if gap > 0.05 else p,
                p,
                1,
                0,
            )
    out = {"raw": (p, 0.0, 1.0)}
    for k, (u, v, s, d) in base.items():
        for bound in (3, 5):
            delta = d + np.clip(logit(u) - logit(v), -np.log(bound), np.log(bound))
            factors = {"": 1}
            if k in ("EM", "S", "NS", "Shift"):
                factors["D"] = 0.5
                if ratio is not None:
                    factors.update(
                        O=np.exp(-max(0, ratio - 1)), Y=np.exp(-abs(np.log(ratio)))
                    )
            for suf, f in factors.items():
                out[k + suf + ("5" if bound == 5 else "")] = (u, delta * f, s)
    return out


def invariance(data, decoy):
    # Test pipeline with an inaccessible label field, never pass it to the estimators.
    def run(record):
        r = probe(*record["observed"])
        return np.array(
            [[u, d, a, *(a * record["observed"][1] + d)] for u, d, a in r.values()]
        )

    v = run(dict(observed=data, heldout=decoy))
    for altered in (1 - decoy, np.random.default_rng(814).permutation(decoy)):
        assert np.max(np.abs(v - run(dict(observed=data, heldout=altered)))) == 0.0
