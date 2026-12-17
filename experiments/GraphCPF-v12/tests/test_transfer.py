"""Synthetic CPU checks of target adjustment, independent of source implementation."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adjust12 import Trainer, collect, encoder, pack
from ridge12 import Ridge, checked_solve, normalize, rebuild
from transfer12 import (adapt, benchmark, holdout_evaluate, holdout_predict,
                        holdout_train, wrong)


@pytest.fixture(scope="module", autouse=True)
def deterministic():
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(old)


def fixture(n=17, dataset="NCI1", families=(1, 1, 2, 3, 11, 11, 12)):
    cfg = json.loads((Path(__file__).resolve().parents[1]/"datasets"/dataset/"plan.json").read_text())
    rng = np.random.default_rng(71)
    graphs = []
    for i in range(n):
        k = i % 6 + 1
        src = np.arange(k-1)
        edge = np.array([src, src+1])
        attr = rng.integers(3, size=(k-1, 1))
        graphs.append(dict(id=i, x=rng.integers(len(cfg["node_categories"]), size=(k, 1)),
                           edge_index=np.column_stack((edge, edge[::-1])),
                           edge_attr=np.vstack([attr, attr]) if cfg["edge_categories"] else None,
                           continuous=rng.normal(size=(k, 1)) if dataset == "PROTEINS" else None))
    f = np.asarray(families)
    m = len(f)
    B = rng.integers(2, size=(41, m)).astype(float)
    B -= B.mean(0)
    B /= np.linalg.norm(B, axis=0)
    y = rng.normal(size=len(B))
    w = np.linalg.solve(B.T @ B + np.eye(m), B.T @ (y/np.linalg.norm(y)))
    W = np.zeros((m, m))
    for j in range(m):
        idx = f != f[j]
        X = B[:, idx]
        W[idx, j] = np.linalg.solve(X.T @ X + np.eye(idx.sum()), X.T @ B[:, j])
    ell = np.log1p(np.arange(n) % 6)
    data = dict(B=B, W=W, w_star=w, A=rng.integers(2, size=(n, m)), P0=rng.random((n, m)),
                families=f, a_bar=rng.random(m), p=rng.random(n), pca=rng.normal(size=(n, 7)),
                vS=np.tanh(ell-1.), ell=ell, cont=(.4, 2.) if dataset == "PROTEINS" else None)
    return cfg, graphs, data


def close(x, y, tol=1e-10):
    assert np.max(np.abs(np.asarray(x)-np.asarray(y))) < tol


def explicit(z):
    n, d = z.shape
    U = z - z.mean(0)
    H = 1/n + U @ np.linalg.solve(U.T @ U + .05*n*np.eye(d), U.T)
    D = np.diag(np.diag(H))
    return H, (H-D)/(1-np.diag(H)[:, None]), (np.ones((n, n))-np.eye(n))/(n-1)


@pytest.mark.parametrize("n,d", [(2, 8), (9, 8), (23, 9), (33, 8)])
def test_fast_and_explicit_leverage_and_row_deletion(n, d):
    rng = np.random.default_rng(7)
    z = rng.normal(size=(n, d))
    z[:, -1] = z[:, 0]
    R = rng.normal(size=(n, 5))
    H, P, J = explicit(z)
    ridge = Ridge(torch.from_numpy(z))
    close(ridge.d.numpy().ravel(), H.diagonal())
    for actual, expected in zip(ridge.apply(torch.eye(n, dtype=torch.float64)), (P, J)):
        close(actual, expected)
        close(actual.diag(), 0)
        close(actual.sum(1), 1)
    for actual, expected in zip(ridge.apply(torch.from_numpy(R)), (P, J)):
        close(actual, expected @ R)
    X = np.column_stack((np.ones(n), z))
    for i in range(n):
        mask = np.arange(n) != i
        x = X[mask]
        # Unpenalized intercept and original n even when one row is removed.
        C = x.T @ x + .05*n*np.diag([0]+[1]*d)
        close(X[i] @ np.linalg.solve(C, x.T @ R[mask]), P[i] @ R)


def test_exclusion_with_fixed_features_and_sign_change():
    _, _, data = fixture()
    f, W, w = (data[k] for k in ("families", "W", "w_star"))
    E = data["A"] - data["P0"]
    ridge = Ridge(torch.from_numpy(data["pca"]))
    ab = torch.tensor([.44, .61], dtype=torch.float64)

    def predict(x, relation):
        return ridge.predict(torch.from_numpy(x @ relation), ab).numpy()

    expected = predict(E, W)
    modified = E.copy()
    modified[2] += 5
    modified[:, f == f[0]] -= 4
    close(predict(modified, W)[2, 0], expected[2, 0])
    sign = np.ones(len(f))
    sign[1] = -1
    reverse = E.copy()
    reverse[:, 1] = (1-data["A"][:, 1]) - (1-data["P0"][:, 1])
    W2, _ = rebuild(data["B"]*sign, f)
    close(W2, W*sign[:, None]*sign)
    close(predict(reverse, W2), expected*sign)
    close(reverse @ (w*sign), E @ w)


def test_full_gradient_including_leverage_denominator():
    rng = np.random.default_rng(314)
    h = rng.normal(size=(9, 4))
    h[0] *= .05
    E = rng.normal(size=(9, 5))
    R = rng.normal(size=E.shape)
    x = torch.tensor(np.r_[h.ravel(), .56, .72], requires_grad=True)
    ridge = Ridge(normalize(x[:-2].reshape(h.shape)))
    loss = (ridge.predict(torch.from_numpy(R), x[-2:])-torch.from_numpy(E)).square().mean()
    loss.backward()

    def objective(t):
        a = t[:-2].reshape(h.shape)
        _, P, J = explicit(a / np.maximum(1., np.linalg.norm(a, axis=1, keepdims=True)))
        return np.mean(((t[-2]*J + t[-1]*(P-J)) @ R-E)**2)

    delta = 1e-5
    t = x.detach().numpy()
    diff = [(objective(t+v)-objective(t-v))/(2*delta) for v in delta*np.eye(len(t))]
    close(x.grad, diff, 1e-7)


@pytest.mark.parametrize("dataset", ["Mutagenicity", "PROTEINS", "NCI1"])
def test_two_pass_matches_single_full_graph_batch(dataset):
    cfg, graphs, data = fixture(73, dataset)
    E = data["A"]-data["P0"]
    initial = torch.random.get_rng_state()
    trainer = benchmark(cfg, graphs, 1, 2, E, data["W"], data["vS"], data["cont"], "cpu")
    net = encoder(cfg, 1, 2, "cpu")
    assert torch.equal(torch.random.get_rng_state(), initial)
    assert len(trainer.inputs) == 2
    trainer.evaluate(True)
    g = net(pack(graphs, data["cont"], "cpu"))
    Z = normalize(torch.cat([g.double(), trainer.scales], dim=1))
    ab = torch.tensor([.5, .5], dtype=torch.float64, requires_grad=True)
    loss = (Ridge(Z).predict(trainer.R, ab)-trainer.E).square().mean()
    loss.backward()
    for a, b in zip([trainer.ab, *trainer.net.parameters()], [ab, *net.parameters()], strict=True):
        close(a.grad, b.grad, 1e-5*max(1., float(b.grad.abs().max())))


@pytest.mark.parametrize("dataset", ["Mutagenicity", "PROTEINS", "NCI1"])
def test_components_wrong_frozen_donor_and_blind_checks(dataset):
    cfg, graphs, data = fixture(dataset=dataset)
    result = adapt(cfg, graphs, 2, 1, data, "cpu", steps=2)
    scores, donor, diag = (result[k] for k in ("scores", "donor", "diag"))
    json.dumps(diag, allow_nan=False)
    assert len(scores) == 9 and all(x.dtype == np.float64 for x in scores.values())
    assert max(diag["checks"].values()) < 1e-10
    p, vS = data["p"], data["vS"]
    assert np.array_equal(wrong(cfg, graphs, p, vS, donor, "cpu"), scores["Full"])
    # Change the rest of a query set without changing the first graph or donor.
    shifted = wrong(cfg, graphs[:3], p[:3], vS[:3], donor, "cpu")
    close(shifted, scores["Full"][:3], 1e-6)
    u = (data["A"]-data["P0"]) @ data["w_star"]
    close(scores["Direct"], p+u)
    close(scores["AnswerDirect"], p+(data["A"]-data["a_bar"]) @ data["w_star"])
    for key, comp in result["detail"]["components"].items():
        close(scores[key], p+comp["c"]+comp["r"])
        close(comp["r"].mean(), 0.)
    comp = result["detail"]["components"]["Full"]
    close(scores["BiasOnly"], p+comp["c"])
    close(scores["GraphOnly"], p+comp["r"])
    net = encoder(cfg, 2, 1, "cpu")
    net.load_state_dict(donor["phi"])
    g = collect(net, [pack(graphs, data["cont"], "cpu")]).numpy()
    h = np.column_stack((g, vS))
    H, P, J = explicit(h/np.maximum(1., np.linalg.norm(h, axis=1, keepdims=True)))
    a, b = donor["alpha"], donor["beta"]
    close(scores["SelfExcluded"], p+(a*J+b*(P-J)) @ u)
    close(scores["Full"], p+a*u.mean()+b*(H @ u-u.mean()))
    close(result["detail"]["self_contribution"], (a/len(p)+b*(H.diagonal()-1/len(p)))*u)
    changed = dict(data, P0=1-data["P0"])
    other = adapt(cfg, graphs, 2, 1, changed, "cpu", steps=2)
    for key in ("AnswerDirect", "AnswerOnly"):
        assert np.array_equal(scores[key], other["scores"][key])


def test_zero_scale_rank_deficiency_and_full_schedule():
    cfg, graphs, data = fixture()
    data["ell"][:] = 3
    data["vS"][:] = 1
    data["pca"][:] = 0
    data["w_star"][:] = 0
    result = adapt(cfg, graphs, 0, 0, data, "cpu", steps=2)
    assert all(np.array_equal(x, data["p"]) for x in result["scores"].values())
    assert result["diag"]["scale"]["DualScale_vT"]["std"] == 0.
    assert result["diag"]["arms"]["FrozenFeature"]["regression"]["trace"] == 1.
    E = data["A"]-data["P0"]
    trainer = benchmark(cfg, graphs, 0, 0, E, data["W"], data["vS"], None, "cpu")
    dual = Trainer(cfg, graphs, 0, 0, E, data["W"], np.column_stack(
        (data["vS"], np.zeros(len(E)))), None, "cpu")
    close(trainer.evaluate(False), dual.evaluate(False)[:, :8])
    close(trainer.ab.grad, dual.ab.grad)
    for a, b in zip(trainer.net.parameters(), dual.net.parameters(), strict=True):
        close(a.grad, b.grad, 1e-7)
    for _ in range(100):
        trainer()
    state = trainer.finish()
    assert state["diag"]["updates"] == 100
    assert int(trainer.opt.state[trainer.ab]["step"]) == 100
    curve = state["diag"]["checkpoints"]
    assert list(curve) == ["0", "1", "20", "50", "100"]
    g = collect(trainer.net, trainer.inputs)
    z = normalize(torch.cat([g.double(), trainer.scales], dim=1))
    close(z, state["Z"])
    _, P, J = explicit(state["Z"])
    a, b = state["ab"]
    assert 0 <= a <= 1 and 0 <= b <= 1
    close(curve["100"]["loss"], np.mean(((a*J+b*(P-J)) @ (E @ data["W"])-E)**2))


def frozen_bytes(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def split(data):
    h = data["families"] >= 11
    train = {k: data[k][:, ~h].copy() for k in ("B", "A", "P0")}
    train.update(vS=data["vS"], families=data["families"][~h].copy())
    return train, h


def test_holdout_isolation_rebuild_and_family_equal_weight():
    cfg, graphs, data = fixture()
    train, h = split(data)
    state = holdout_train(cfg, graphs, 1, 0, train, "cpu", 2)
    with pytest.raises(ValueError):
        holdout_train(cfg, graphs, 1, 0, dict(train, W=data["W"]), "cpu", 2)
    with pytest.raises(ValueError):
        holdout_train(cfg, graphs, 1, 0, dict(train, families=data["families"]), "cpu", 2)
    assert not np.allclose(state["W"], data["W"][~h][:, ~h])
    B = train["B"]
    for k, family in enumerate(train["families"]):
        idx = train["families"] != family
        X = B[:, idx]
        close(state["W"][idx, k], np.linalg.solve(X.T @ X+np.eye(idx.sum()), X.T @ B[:, k]))
        close(state["W"][~idx, k], 0)
    pred = holdout_predict(state, data["B"][:, h], data["families"][h])
    direct = state["E"] @ np.linalg.solve(B.T @ B+np.eye(B.shape[1]), B.T @ data["B"][:, h])
    H, _, _ = explicit(state["Z"])
    close(pred["direct"], direct)
    a, b = state["ab"]
    close(pred["full"], a*direct.mean(0)+b*(H @ direct-direct.mean(0)))
    report = holdout_evaluate(pred, data["A"][:, h], data["P0"][:, h])
    json.dumps(report, allow_nan=False)
    errs = data["A"][:, h]-data["P0"][:, h]
    for method in ("zero", "direct", "bias", "full"):
        mse = np.mean((errs-pred.get(method, 0))**2, axis=0)
        close(report["summary"][method]["mse"], (mse[:2].mean()+mse[2])/2)
    for key in ("A", "P0"):
        data[key][:, h] = 1-data[key][:, h]
    altered = holdout_train(cfg, graphs, 1, 0, split(data)[0], "cpu", 2)
    altered_pred = holdout_predict(altered, data["B"][:, h], data["families"][h])
    assert frozen_bytes(state) == frozen_bytes(altered)
    assert frozen_bytes(pred) == frozen_bytes(altered_pred)
    assert report != holdout_evaluate(pred, data["A"][:, h], data["P0"][:, h])


@pytest.mark.parametrize("f,n,valid", [((), 4, 0), ((1,), 5, 0), ((1, 11, 12), 5, 0),
                                       ((1, 2, 11), 4, 1), ((1, 2), 4, 0), ((1, 2, 11), 1, 0)])
def test_fallback(f, n, valid):
    cfg, graphs, data = fixture(n, families=f)
    train, h = split(data)
    state = holdout_train(cfg, graphs, 0, 0, train, "cpu", 1)
    pred = holdout_predict(state, data["B"][:, h], data["families"][h])
    report = holdout_evaluate(pred, data["A"][:, h], data["P0"][:, h])
    assert report["n_families"] == valid and report["reason"]
    assert (report["summary"] is None) == (valid == 0)
    if n == 1 or len(f) < 2:
        data["single_class"] = not f
        result = adapt(cfg, graphs, 0, 0, data, "cpu", 1)
        assert result["donor"] is None and result["diag"]["fallback"]
        assert all(np.array_equal(x, data["p"]) for x in result["scores"].values())
        close(wrong(cfg, graphs, data["p"], data["vS"], None, "cpu"), data["p"])


def test_fail_closed_and_empty_target():
    cfg, graphs, data = fixture(0)
    result = adapt(cfg, graphs, 0, 0, data, "cpu", 1)
    assert result["diag"]["fallback"] == "n<2" and not len(result["scores"]["Full"])
    cfg, graphs, data = fixture()
    data["W"][0, 1] = 1e-16
    with pytest.raises(ValueError, match="same-family"):
        adapt(cfg, graphs, 0, 0, data, "cpu", 1)
    data["P0"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        adapt(cfg, graphs, 0, 0, data, "cpu", 1)
    eye = torch.eye(2, dtype=torch.float64)
    with pytest.raises(ArithmeticError, match="residual"):
        checked_solve(eye, 2*eye, eye)
    with pytest.raises(ArithmeticError, match="leverage"):
        Ridge(eye*1e6)


def test_full_size_synthetic_solver_and_saturated_scale():
    cfg, graphs, data = fixture(1085, families=np.repeat(np.arange(1, 13), 3))
    data["vS"] = np.tanh(data["ell"]-6.)
    result = adapt(cfg, graphs, 3, 0, data, "cpu", steps=2)
    diag = result["diag"]
    assert diag["scale"]["saturation"] == 1.
    assert diag["scale"]["DualScale_vT"]["std"] > 0
    assert max(diag["checks"].values()) < 1e-10
    for arm in diag["arms"].values():
        assert arm["max_residual"] <= 1e-10 < arm["min_margin"]
    json.dumps(diag, allow_nan=False)
