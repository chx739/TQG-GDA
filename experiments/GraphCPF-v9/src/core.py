"""Graph-weighted conditional functions. One entire domain per forward pass."""

import math
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn.functional import binary_cross_entropy_with_logits as bce

BLOCKS = dict(
    R1=["mean"], R2=["max"], R3=["mean", "max"], R5=["H"], R10=["mean", "c0"], R16=["H", "std_ddof0"]
)


def need(ok, reason="contract violation"):
    if not ok:
        raise ValueError(reason)


def summary(x):
    a = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    need(np.isfinite(a).all(), "nonfinite diagnostic")
    return dict(
        mean=float(a.mean()),
        median=float(np.median(a)),
        p90=float(np.quantile(a, 0.9)),
        max=float(a.max()),
        zero=float((a == 0).mean()),
    )


def mean(x, m):
    return torch.segment_reduce(x, "sum", lengths=m, unsafe=True) / m.clamp_min(1).reshape(
        (-1,) + (1,) * (x.ndim - 1)
    )


def cov(x, y, m, g):
    return mean((x - mean(x, m)[g]) * (y - mean(y, m)[g]), m)


def moments(k, a, m, perm=None):
    v = a if perm is None else a[perm]
    products = mean(k[:, :, None] * torch.cat((k, v), 1)[:, None, :], m)
    return mean(k, m), mean(a, m), *products.chunk(2, 2)


def solve(q, diagnostics=None):
    u, v, kk, ka = q
    A = kk - u.unsqueeze(-1) * u.unsqueeze(-2)
    A = (A + A.mT) * 0.5
    B = ka - u.unsqueeze(-1) * v.unsqueeze(-2)
    ridge = A.diagonal(dim1=-2, dim2=-1).mean(-1) * 0.1 + 1e-6
    M = A + ridge[..., None, None] * torch.eye(16, dtype=A.dtype, device=A.device)
    F = torch.cholesky_solve(B, torch.linalg.cholesky(M))
    with torch.no_grad():
        norm = torch.linalg.matrix_norm
        err = norm(M @ F - B) / (norm(M) * norm(F) + norm(B) + 1e-30)
        need(((err < 1e-10) & (ridge > 0)).all(), "solve residual")
        if diagnostics is not None:
            eig = torch.linalg.eigvalsh(A)
            diagnostics.append(
                dict(
                    ridge=summary(ridge),
                    minimum=summary(eig[..., 0]),
                    condition=summary((eig[..., -1] + ridge) / (eig[..., 0] + ridge)),
                    residual=summary(err),
                )
            )
    return (u, v, F), err.max()


def bank(q, m, loo=False, fallback=None, diag=None, stop=False):
    valid = (m > 0).long()
    count = valid.sum() - (valid if loo else 0)

    def combine(x):
        total = x.sum(0) - (x if loo else 0)
        return total / count.clamp_min(1).view((-1,) + (1,) * (x.ndim - 1))

    state, err = solve(tuple(map(combine, q)), diag)
    if fallback is not None:
        state = tuple(
            torch.where((count == 0).view((-1,) + (1,) * (x.ndim - 1)), y, x)
            for x, y in zip(state, fallback)
        )
    return tuple(x.detach() if stop else x for x in state), err


def init(code, i, s, device):
    rng = np.random.default_rng(np.random.SeedSequence([81011, 9, code, i, s]))
    Q, R = np.linalg.qr(rng.standard_normal((64, 16)), mode="reduced")
    W = torch.tensor((Q * np.where(np.diag(R) < 0, -1, 1)).T, dtype=torch.float32, device=device)
    return [
        torch.nn.Parameter(x)
        for x in (W, W.clone(), W.new_zeros(160, dtype=torch.double), W.new_zeros((), dtype=torch.double))
    ]


def project(d, p):
    k = (d["z"] @ p[0].T).tanh().double() * 0.25
    a = (d["x"] @ p[1].T).tanh().double()
    return k, a


def features(d, k, a, state, first="mean"):
    m, g = d["m"], d["g"]
    u, v, F = state
    if len(u) == 1:
        response = v + (k - u) @ F[0]
    else:
        response = v[g] + torch.bmm((k - u[g])[:, None, :], F[g]).squeeze(1)
    return torch.cat([d[first], d["c0"], mean(a, m), cov(a, response.tanh(), m, g)], 1)


def normalize(f):
    mu = f.mean(0)
    std = ((f - mu).square().mean(0) + 1e-6).sqrt()
    return (f - mu) / std, mu, std


def forward(S, T, p, diag=None, stop=False, perm=None, first="mean"):
    k, a = project(S, p)
    q = moments(k, a, S["m"])
    src, e = bank(q, S["m"], True, diag=diag, stop=stop)
    f = features(S, k, a, src, first)
    if T is not None:
        kt, at = project(T, p)
        tgt, r = bank(moments(kt, at, T["m"], perm), T["m"], diag=diag, stop=stop)
        e = torch.maximum(e, r)
        f = torch.cat((f, features(S, k, a, tgt, first)))
        if diag is not None:
            fs, er = bank(q, S["m"], diag=diag)
            e = torch.maximum(e, er)
            diag.append(dict(F_relative=float((tgt[2] - fs[2]).norm() / (fs[2].norm() + 1e-30))))
    h, mu, std = normalize(f)
    logits = h @ p[2] + p[3]
    if diag is not None:
        diag.append(
            dict(
                context_gap=summary((logits[: len(S["m"])] - logits[-len(S["m"]) :]).abs()),
                blocks=[
                    dict(contribution=summary(z.sum(1).abs()), features=summary(x.abs()))
                    for z, x in zip((h * p[2]).split([64, 64, 16, 16], 1), h.split([64, 64, 16, 16], 1))
                ],
            )
        )
    return logits, mu, std, e


def loss(logits, y, p):
    return bce(logits, y.repeat(len(logits) // len(y))) + 5e-5 * sum(
        x.double().square().sum() for x in p[:3]
    )


def lr(j):
    return 0.0001 + 0.0009 * (1 + math.cos(math.pi * j / 799)) / 2


def fit(S, T, y, identity, steps=800, *, stop=False, perm=None, first="mean"):
    p = init(*identity, y.device)
    opt = torch.optim.Adam(p, lr=lr(0), foreach=False)
    trace = {}
    peak = 0
    for j in range(steps):
        opt.param_groups[0]["lr"] = lr(j)
        opt.zero_grad(set_to_none=True)
        logits, _, _, e = forward(S, T, p, stop=stop, perm=perm, first=first)
        L = loss(logits, y, p)
        L.backward()
        need(
            torch.isfinite(torch.stack([L] + [a.grad.norm() for a in p] + [a.norm() for a in p])).all(),
            "nonfinite Adam",
        )
        peak = max(peak, float(e))
        if j + 1 in (1, 2, 100, 400, steps):
            trace[str(j + 1)] = dict(
                loss=L.item(),
                lr=lr(j),
                norms=[x.norm().item() for x in p],
                grad=[x.grad.norm().item() for x in p],
            )
        opt.step()
    diag = []
    with torch.no_grad():
        logits, mu, std, e = forward(S, T, p, diag, stop, perm, first)
        need(torch.isfinite(logits).all())
        return dict(
            p=[a.detach().cpu() for a in p],
            mu=mu.cpu(),
            std=std.cpu(),
            trace=trace,
            peak=max(peak, float(e)),
            diag=diag,
            counts=[[int((d["m"] > 0).sum()), len(d["g"])] for d in (S, T) if d is not None],
        )


@torch.no_grad()
def predict(S, T, state, full, perm=None, first="mean"):
    device = S["m"].device
    p = [x.to(device) for x in state["p"]]
    k, a = project(T, p)
    fs, e = bank(moments(*project(S, p), S["m"]), S["m"])
    diag = []
    if full:
        f, r = bank(moments(k, a, T["m"], perm), T["m"], True, fs, diag)
        e = torch.maximum(e, r)
    else:
        f = fs

    def evaluate(b):
        h = features(T, k, a, b, first)
        return ((h - state["mu"].to(device)) / state["std"].to(device)) @ p[2] + p[3], h[:, -16:]

    l, h = evaluate(f)
    if full:
        alt, b = evaluate(fs)
        diag.append(dict(margin_gap=summary((l - alt).abs()), conditional_gap=summary((h - b).abs())))
    return l.cpu().numpy(), dict(peak=float(e), states=diag)


def objective(w, X, y):
    l = X @ w[:-1] + w[-1]
    r = expit(l) - y
    return np.logaddexp(0, (1 - 2 * y) * l).sum() + 0.5 * w[:-1] @ w[:-1], np.r_[X.T @ r + w[:-1], r.sum()]


def design(d, keys, scales):
    return np.concatenate([d[k].cpu().numpy() * scales[k] for k in keys], 1)


def linear(d, y):
    rms = lambda k: max(float(d[k].square().mean().sqrt()), 1e-6)
    scales = {k: rms("mean") / rms(k) for keys in BLOCKS.values() for k in keys}
    weights = {}
    for name, keys in BLOCKS.items():
        X = design(d, keys, scales)
        res = minimize(
            objective,
            np.zeros(X.shape[1] + 1),
            args=(X, y),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=1000, ftol=1e-12, gtol=1e-6),
        )
        need(
            res.success and res.nit < 1000 and np.isfinite(np.r_[res.fun, res.x, res.jac]).all(),
            str(res.message),
        )
        weights[name] = torch.from_numpy(res.x)
    return scales, weights


def readouts(d, lr_state):
    scales, weights = lr_state
    return {
        name: design(d, BLOCKS[name], scales) @ w.numpy()[:-1] + w[-1].item() for name, w in weights.items()
    }
