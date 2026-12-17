"""Three separate payloads for training, sealed prediction and evaluation (§5.5)."""
import numpy as np
import torch

from adjust12 import Trainer
from adjust12_diagnostics import corr
from ridge12 import Ridge, rebuild, task_fit


def array(x, shape):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"expected finite array of shape {shape}")
    return x


def responses(A, P0, shape):
    A, P0 = array(A, shape), array(P0, shape)
    if not np.isin(A, [0, 1]).all() or ((P0 < 0) | (P0 > 1)).any():
        raise ValueError("invalid auxiliary inputs")
    return A - P0


def holdout_train(cfg, graphs, s, seed, data, device, steps=100):
    if data.keys() - {"A", "P0", "B", "families", "vS", "cont"}:
        raise ValueError("unexpected holdout training input")
    f = np.asarray(data["families"])
    if f.ndim != 1 or not np.isin(f, np.arange(1, 11)).all():
        raise ValueError("training families must be in 1..10")
    n = len(graphs)
    B = array(data["B"], (len(data["B"]), len(f)))
    E = responses(data["A"], data["P0"], (n, len(f)))
    if n < 2 or len(np.unique(f)) < 2:
        return dict(reason="n<2" if n < 2 else "fewer than two training families", diag={})
    W, residual = rebuild(B, f)
    state = Trainer(cfg, graphs, s, seed, E, W, array(data["vS"], (n,))[:, None],
                    data.get("cont"), device).fit(steps)
    state["diag"]["W_residual"] = residual
    state.update(reason=None, W=W, E=E, B=B.copy(), families=f.copy())
    return state


def holdout_predict(state, B_H, families_H):
    f = np.asarray(families_H)
    if f.ndim != 1 or not np.isin(f, [11, 12]).all():
        raise ValueError("held families must be 11 or 12")
    if not len(f):
        return dict(reason="no held columns", diag={} if state is None else state["diag"])
    if state["reason"]:
        return dict(reason=state["reason"], diag=state["diag"])
    B = state["B"]
    weights, residual = task_fit(B, array(B_H, (len(B), len(f))))
    u = state["E"] @ weights
    ridge = Ridge(torch.from_numpy(state["Z"]))
    a, b = state["ab"]
    c = a * u.mean(0)
    r = b * (ridge.U @ ridge.coefficients(torch.from_numpy(u))).numpy()
    return dict(reason=None, families=f.copy(), direct=u, bias=c, full=c+r,
                diag=dict(**state["diag"], task_residual=residual, fit_residual=ridge.residual))


def metrics(x, y):
    valid = (np.abs(x) > 1e-12) & (np.abs(y) > 1e-12)
    count = int(valid.sum())
    hits = int((np.sign(x[valid]) == np.sign(y[valid])).sum())
    pearson, spearman = corr(x, y), corr(x, y, True)
    return dict(mse=float(np.mean((x-y)**2)), pearson=pearson, spearman=spearman,
                corr_reason="constant or too few values" if None in (pearson, spearman) else None,
                sign_rate=hits/count if count else None, sign_valid=count,
                sign_hits=hits, sign_zero=len(y)-count,
                sign_reason=None if count else "no nonzero pairs")


def summary(rows):
    out = dict(count=len(rows))
    for method in ("zero", "direct", "bias", "full"):
        values = {}
        for key in ("mse", "pearson", "spearman", "sign_rate"):
            valid = [r[method][key] for r in rows if r[method][key] is not None]
            values[key] = float(np.mean(valid)) if valid else None
            values[key+"_count"] = len(valid)
            if not valid:
                values[key+"_reason"] = "no defined values"
        out[method] = values
    for key in ("gain_zero", "gain_direct"):
        out[key] = float(np.mean([r[key] for r in rows]))
    return out


def holdout_evaluate(prediction, A_H, P0_H):
    out = dict(reason=prediction["reason"], diag=prediction["diag"], columns=[],
               by_family={}, n_families=0, summary=None)
    if prediction["reason"]:
        return out
    f = prediction["families"]
    E = responses(A_H, P0_H, prediction["direct"].shape)
    for k, family in enumerate(f):
        y = E[:, k]
        row = dict(index=k, family=int(family), zero=metrics(np.zeros_like(y), y),
                   direct=metrics(prediction["direct"][:, k], y),
                   bias=metrics(np.full_like(y, prediction["bias"][k]), y),
                   full=metrics(prediction["full"][:, k], y))
        for name in ("zero", "direct"):
            row["gain_"+name] = row[name]["mse"] - row["full"]["mse"]
        out["columns"].append(row)
    for family in np.unique(f):
        out["by_family"][str(int(family))] = summary(
            [r for r in out["columns"] if r["family"] == family])
    out["n_families"] = len(out["by_family"])
    out["summary"] = summary(list(out["by_family"].values()))
    if out["n_families"] == 1:
        out["reason"] = "only one held family available"
    return out
