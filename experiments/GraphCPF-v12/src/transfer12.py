"""V12 target adaptation and frozen inference. No label or filesystem dependencies."""
import numpy as np
import torch

from adjust12 import Trainer, batches, collect, encoder
from adjust12_diagnostics import (coordinate, distribution, regression, scales,
                                  score_diag, source_effects)
from adjust12_holdout import (array, holdout_evaluate, holdout_predict, holdout_train,
                              responses)
from ridge12 import Ridge, normalize

ARMS = ("Full", "DualScale", "AnswerOnly", "FrozenFeature")
KEYS = ARMS + ("BiasOnly", "GraphOnly", "Direct", "AnswerDirect", "SelfExcluded")


def benchmark(cfg, graphs, s, seed, E, W, vS, cont, device):
    return Trainer(cfg, graphs, s, seed, E, W, np.asarray(vS)[:, None], cont, device)


def deploy(state, u, p):
    ridge = Ridge(torch.from_numpy(state["Z"]))
    a, b = state["ab"]
    q = float(u.mean())
    v = ridge.coefficients(torch.from_numpy(u[:, None]))
    c = float(a * q)
    r = b * (ridge.U @ v).numpy().ravel()
    score = p + c + r
    diag = state["diag"]
    diag["regression"] = regression(ridge, state["ab"], u, c, r, p, score)
    return score, dict(c=c, r=r), ridge, v.numpy(), q


@torch.no_grad()
def wrong(cfg, graphs, p, vS, donor, device):
    """Also used to replay Full. Neither scale nor means are estimated here."""
    n = len(graphs)
    p = array(p, (n,))
    if donor is None or n < 2:
        return p.copy()
    net = encoder(cfg, 0, 0, device)
    net.load_state_dict(donor["phi"])
    net.eval()
    out = collect(net, batches(graphs, donor["cont"], device)).cpu().double()
    z = normalize(torch.cat([out, torch.from_numpy(array(vS, (n,))[:, None])], dim=1))
    u = z - torch.from_numpy(donor["z_bar"])
    r = donor["beta"] * (u @ torch.from_numpy(donor["v"])).numpy().ravel()
    return array(p + donor["alpha"] * donor["q"] + r, (n,))


def adapt(cfg, graphs, s, seed, data, device, steps=100):
    n = len(graphs)
    f = np.asarray(data["families"])
    if f.ndim != 1 or not np.isin(f, np.arange(1, 13)).all():
        raise ValueError("invalid family IDs")
    m = len(f)
    p, vS, ell = [array(data[k], (n,)) for k in ("p", "vS", "ell")]
    A, P0 = [array(data[k], (n, m)) for k in ("A", "P0")]
    E = responses(A, P0, (n, m))
    vT, scale = scales(vS, ell)
    reason = None
    if data.get("single_class", False):
        reason = "single-class source"
    elif len(np.unique(f)) < 2:
        reason = "fewer than two source families"
    elif n < 2:
        reason = "n<2"
    diag = dict(fallback=reason, scale=scale, arms={}, checks={},
                target_single_class=int((np.ptp(A, axis=0) == 0).sum()) if n else None)
    if reason:
        detail = dict(u=np.zeros(n), self_contribution=np.zeros(n), self_difference=np.zeros(n),
                      components={key: dict(c=0., r=np.zeros(n)) for key in ARMS})
        return dict(scores={k: p.copy() for k in KEYS}, detail=detail, diag=diag, donor=None)

    W, w = array(data["W"], (m, m)), array(data["w_star"], (m,))
    if np.any(W[np.equal.outer(f, f)]):
        raise ValueError("same-family weights must be exactly zero")
    B = array(data["B"], (len(data["B"]), m))
    EA = A - array(data["a_bar"], (m,))
    u, ua = E @ w, EA @ w
    scores = dict(Direct=p+u, AnswerDirect=p+ua)
    diag.update(source_effects(E, W, w, B, f, u, p, A, P0, scores["Direct"], diag["checks"]))
    detail = dict(u=u, components={})
    cont = data.get("cont")
    for key in ARMS:
        axes = np.column_stack((vS, vT)) if key == "DualScale" else vS[:, None]
        pca = array(data["pca"], (n, 7)) if key == "FrozenFeature" else None
        response, direct = (EA, ua) if key == "AnswerOnly" else (E, u)
        state = Trainer(cfg, graphs, s, seed, response, W, axes, cont, device, pca).fit(steps)
        scores[key], comp, ridge, v, q = deploy(state, direct, p)
        detail["components"][key] = comp
        diag["arms"][key] = state["diag"]
        for name, error in state["diag"]["regression"]["checks"].items():
            diag["checks"][name] = max(diag["checks"].get(name, 0.), error)
        if key == "DualScale":
            scale.update(DualScale_vS=coordinate(state["Z"][:, 7], ell),
                         DualScale_vT=coordinate(state["Z"][:, 8], ell))
        if key != "Full":
            continue
        scale["Full_vS"] = coordinate(state["Z"][:, 7], ell)
        a, b = map(float, state["ab"])
        donor = dict(phi=state["phi"], cont=cont, z_bar=ridge.mean.numpy(),
                     q=q, v=v, alpha=a, beta=b)
        scores.update(BiasOnly=p+comp["c"], GraphOnly=p+comp["r"])
        excluded = ridge.predict(torch.from_numpy(u[:, None]), torch.from_numpy(state["ab"]))
        scores["SelfExcluded"] = p + excluded.numpy().ravel()
        diff = scores[key] - scores["SelfExcluded"]
        own = (a/n + b*(ridge.d.numpy().ravel()-1/n))*u
        detail.update(self_difference=diff, self_contribution=own)
        diag["self"] = dict(difference=distribution(diff), contribution=distribution(own),
                            mean_abs=float(np.abs(diff).mean()),
                            p90_abs=float(np.quantile(np.abs(diff), .9)))
    diag["scores"] = score_diag(dict(Strong=p, **scores))
    return dict(scores=scores, detail=detail, donor=donor, diag=diag)
