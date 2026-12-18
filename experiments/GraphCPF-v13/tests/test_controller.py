"""FP64 calculus, native cache replay and blind output coverage on artificial graphs."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

import host13
import probe13
from inputs13 import fixture
from ops13 import Replay
import policy13 as policy
from policy13_train import Packed, all_pairs, coefficients, compare, pool, rank_loss

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())


def synthetic(name="NCI1", track="U", n=16):
    cfg = json.loads((ROOT / "datasets" / name / "plan.json").read_bytes())
    gs = fixture(cfg, track, 0, n)
    test = fixture(cfg, track, 1, n)
    spec = cfg["tracks"][track]["host"]
    models = []
    for i in range(4):
        net = host13.Backbone(cfg, track, i)
        width = spec["width"] * (2 if spec["head"] == "R16" else 1)
        theta = np.random.default_rng(i).normal(0, 0.05, width + 1)
        models.append(
            dict(
                dataset=name,
                seed=i,
                track=track,
                final=net.state_dict(),
                continuous=host13.continuous(gs),
                head={"theta": theta},
                scales=dict(m=1.0, h=0.42, x=0.71, d=1.3),
            )
        )
    return cfg, gs, test, models


@pytest.mark.parametrize(
    "name,track", [("NCI1", "U"), ("NCI1", "S"), ("PROTEINS", "S"), ("Mutagenicity", "S")]
)
def test_native_replay_permutation_and_packed(name, track):
    cfg, graphs, _, models = synthetic(name, track, 65)
    x = Replay(cfg, track, models, graphs)
    p = x.predict([0.0, 0.0])
    for j, model in enumerate(models):
        np.testing.assert_array_equal(p[:, j], host13.predict(cfg, track, model, graphs))
    rev = Replay(cfg, track, models[::-1], graphs[::-1])
    np.testing.assert_allclose(
        x.predict([0.27, -0.19]), rev.predict([0.27, -0.19])[::-1, ::-1], rtol=0, atol=1e-4
    )
    packed = Packed([x, rev], "cpu")
    assert compare([x, rev], packed)["probability_max"] < 1e-4
    for op in ("", "Simple", "Matched"):
        coef = (
            torch.tensor([0.35, -0.18], dtype=torch.double)
            .expand(2, 65, 2)
            .clone()
            .requires_grad_()
        )
        q = packed(coef, op)
        np.testing.assert_allclose(
            q[0].detach().numpy(), x.predict([0.35, -0.18], op).mean(1), rtol=0, atol=1e-4
        )
        q.sum().backward()
        assert torch.isfinite(coef.grad).all()


def test_blind_counterfactuals_and_complete_keys():
    cfg, gs, test, models = synthetic()
    y = np.arange(len(gs)) % 2
    state = policy.fit(
        cfg, PLAN, "U", 0, 0, gs, y, dict.fromkeys(range(8), models), models, steps=2
    )
    assert len(state["training"]["policies"]) == 33 and len(state["query"]) == 8
    assert len(state["training"]["policies"]["Full"]["theta"]) == 17
    delta = np.linspace(-0.9, 0.9, len(gs))
    models36 = models * 9
    out = policy.blind(state, PLAN, 1, test, models36, delta, "H09")
    d, p = out["diag"], out["scores"]
    for donor in (2, 3):
        w = policy.wrong(state, 1, test, models, donor, d["g"])
        np.testing.assert_array_equal(w["score"], p["Full"])
        assert w["key"] == f"Wrong{donor-1}"
        p[w["key"]] = w["score"]
    for bad in (0, 1, 4):
        with pytest.raises(ValueError):
            policy.wrong(state, 1, test, models, bad, d["g"])
    assert set(p) == set(PLAN["keys_per_track"])
    assert len(d["members"]) == 14
    np.testing.assert_array_equal(p["Tuned"], p["Full"])
    np.testing.assert_array_equal(p["AnswerDirect"], p["E1"] + delta)
    np.testing.assert_array_equal(p["E4Answer"], p["E4"] + delta)
    cache = Replay(cfg, "U", models, test)
    for k, point in PLAN["fixed_actions"].items():
        np.testing.assert_array_equal(p[k if k != "G22" else "E4"], cache.predict(point).mean(1))
    inference = policy.inference_state(state)
    for arm in ("Full", "Tuned", "E4", "E28", "E36"):
        resident = policy.preload(inference, models36, arm)
        np.testing.assert_array_equal(
            policy.deploy(inference, 1, test, resident, "H14", arm),
            p[arm if arm != "Tuned" else "H14"],
        )
    assert (d["coefs"]["OnlyD"][:, 0] == 0).all()
    assert (d["coefs"]["OnlyR"][:, 1] == 0).all()
    assert d["training"]["policies"]["Single"]["theta"][7:] == [0.0] * 10
    resident = policy.preload(inference, models, "Full")
    reassigned = [dict(g, id=g["id"] + 500) for g in test]
    np.testing.assert_array_equal(
        policy.deploy(inference, 1, reassigned, resident, "H09", "Full"), p["Full"]
    )
    with pytest.raises(ValueError):
        policy.deploy(inference, 1, gs, resident, "H09", "Full")


def test_readout_gradients_tied_max_flat_std():
    x = torch.tensor(
        [[[1.0, 2.0], [1.0, 4.0], [1.0, 4.0], [2.0, 5.0]]], dtype=torch.double, requires_grad=True
    )
    lengths = torch.tensor([[3, 1]])
    lookup = torch.tensor([[[0], [0], [0], [1]]])
    scales = {"x": 2.0, "h": 0.8, "d": 1.2}
    maximum = pool(x, lengths, lookup, "R2", scales)
    (-maximum.sum()).backward()
    torch.testing.assert_close(
        x.grad,
        torch.tensor(
            [[[-2 / 3, 0.0], [-2 / 3, -1.0], [-2 / 3, -1.0], [-2.0, -2.0]]], dtype=torch.double
        ),
    )
    x.grad = None
    result = pool(x, lengths, lookup, "R16", scales)
    mean = pool(x, lengths, lookup, "R1", scales)
    torch.testing.assert_close(result[:, :, :2], mean * lengths.double().sqrt().unsqueeze(-1) * 0.8)
    torch.testing.assert_close(result[:, 0, 2:], x[:, :3].std(1, correction=0) * 1.2)
    result[:, :, 2:].sum().backward()
    assert not x.grad[0, :, 0].any() and not x.grad[0, -1].any()
    assert torch.isfinite(x.grad).all()


def test_response_clipping_passive_and_masks():
    base = np.array([[0.4, 0.6, 0.4, 0.6]])
    plus = np.array([[[0.6, 0.8, 0.6, 0.8], [0.2, 0.2, 0.2, 0.2]]])
    minus = np.array([[[0.1, 0.1, 0.1, 0.1], [0.45, 0.55, 0.45, 0.55]]])
    c = np.array([[0.1, 0.8]])
    x = policy.response(c, base, plus)
    np.testing.assert_allclose(x[0, :, :2], [[-0.8, 0], [0.6, 0]])
    np.testing.assert_allclose(x[0, :, 2], np.tanh([4, -6]))
    np.testing.assert_allclose(x[0, :, 4], np.tanh([0, -2]), atol=1e-14)
    bi = policy.response(c, base, plus, minus=minus)
    np.testing.assert_allclose(bi[0, :, 2], np.tanh([6, -3]))
    np.testing.assert_allclose(bi[0, :, 4], np.tanh([1, -0.5]))
    passive = policy.response(c, base, None)
    np.testing.assert_allclose(passive[0, :, 2:], [[0.2, 0.6, -0.8]] * 2)
    slope = (plus.mean(2) - minus.mean(2)) / 0.5
    curvature = (plus.mean(2) + minus.mean(2) - 2 * base.mean(1)) / 0.0625
    np.testing.assert_allclose(slope, [[1.2, -0.6]])
    np.testing.assert_allclose(curvature, [[-3.2, -4.8]])
    bounds = policy.support(np.array([[0.01, -0.5, 0, -0.3], [0.05, -0.1, 0, 0.1]]))
    shift = np.array([-0.8, 0.4, 0.1, 0.2])
    np.testing.assert_allclose(policy.domain(shift, *bounds, "Full"), [0, 0, 0, 1 / 3])
    np.testing.assert_allclose(policy.domain(shift, *bounds, "Soft"), [-8 / 9, 4 / 9, 0.5, 0.4])
    rng = np.random.default_rng(54)
    x = rng.normal(size=(9, 2, 5))
    g = rng.normal(size=(2, 5))
    for key, inactive in [
        ("Constant", range(2, 17)),
        ("Single", range(7, 17)),
        ("DomainTopo", [8, 9, 10, 11, 13, 14, 15, 16]),
        ("OnlyR", [1]),
        ("OnlyD", [0]),
    ]:
        design = torch.tensor(policy.design(x, g, key))
        theta = torch.tensor(rng.normal(size=17), requires_grad=True)
        a = coefficients(design, theta, 0.4)
        a.sum().backward()
        assert not theta.grad[list(inactive)].any()
        if key in ("Single", "Constant"):
            other = torch.tensor(policy.design(x, -g, key))
            assert torch.equal(a, coefficients(other, theta, 0.4))


def test_blocked_pair_loss_value_gradient_and_single_class():
    rng = np.random.default_rng(12)
    p = torch.tensor(rng.uniform(size=521), requires_grad=True)
    y = torch.tensor(rng.integers(2, size=len(p)))
    full = torch.logaddexp(
        torch.zeros((), dtype=p.dtype), -4 * (p[y == 1, None] - p[y == 0])
    ).mean()
    mask = (y[:, None] > y[None, :])[None]
    production = all_pairs(p[None], mask, mask.sum((1, 2)))[0]
    assert abs(float(full - production)) < 1e-10
    blocked = rank_loss(p, y, block=11)
    assert abs(float(full - blocked)) < 1e-10
    (g,) = torch.autograd.grad(full, p)
    (direct,) = torch.autograd.grad(production, p)
    assert (g - direct).abs().max() < 1e-10
    (other,) = torch.autograd.grad(blocked, p)
    assert (g - other).abs().max() < 1e-10
    assert rank_loss(p, torch.ones_like(y)) == 0.0
    assert abs(float(rank_loss(p + 0.2, y) - full)) < 1e-10


def central(f, x):
    result = torch.zeros_like(x)
    for idx in np.ndindex(tuple(x.shape)):
        h = torch.zeros_like(x)
        h[idx] = 1e-6
        result[idx] = (f(x + h) - f(x - h)) / (2e-6)
    return result


def test_independent_fp64_tail_and_controller_differences():
    from types import SimpleNamespace

    rng = np.random.default_rng(448)
    members = []
    for m in range(4):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(363 + m)
            layer = host13.update(6).double().requires_grad_(False)
        members.append(
            dict(
                name="R16",
                layer=layer,
                z0=torch.tensor(rng.normal(size=(7, 6))),
                ops={k: torch.tensor(rng.normal(size=(7, 6))) for k in "RD"},
                sizes=[3, 4],
                scales={"h": 0.47, "d": 1.3},
                w=torch.tensor(rng.normal(size=12)),
                c=0.04,
            )
        )
    cache = SimpleNamespace(members=members, index=torch.tensor([0] * 3 + [1] * 4), ids=[0, 1])
    packed = Packed([cache], "cpu")
    x, g = rng.normal(size=(2, 2, 5)), rng.normal(size=(2, 5))
    design = torch.tensor(policy.design(x, g, "Full"))[None]
    theta = torch.tensor(rng.normal(size=17) * 0.12, requires_grad=True)

    def act(t):
        return coefficients(design, t, 0.4)

    def objective(a):
        return packed(a).sum()

    a = act(theta)
    v = objective(a)
    grad_a, grad_t = torch.autograd.grad(v, (a, theta))
    assert (central(objective, a.detach()) - grad_a).abs().max() < 1e-5
    assert (central(lambda t: objective(act(t)), theta.detach()) - grad_t).abs().max() < 1e-5
    ref = []
    for m in members:
        ab = a.detach().numpy()[0, cache.index]
        z = m["z0"].numpy() + ab[:, 0:1] * m["ops"]["R"].numpy() + ab[:, 1:] * m["ops"]["D"].numpy()
        for i in (0, 2):
            layer = m["layer"][i]
            z = z @ layer.weight.numpy().T + layer.bias.numpy()
            if i == 0:
                z = np.maximum(0, z)
        norm = m["layer"][3]
        z = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + norm.eps)
        z = np.maximum(0, z * norm.weight.numpy() + norm.bias.numpy())
        f = np.stack(
            [np.r_[r.mean(0) * np.sqrt(len(r)) * 0.47, r.std(0) * 1.3] for r in (z[:3], z[3:])]
        )
        ref.append(1 / (1 + np.exp(-f @ m["w"].numpy() - m["c"])))
    np.testing.assert_allclose(
        packed(a).detach().numpy()[0], np.mean(ref, axis=0), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("name", ["NCI1", "PROTEINS"])
def test_per_member_diagnostics(name):
    cfg, graphs, _, models = synthetic(name, "S")
    cache = Replay(cfg, "S", models, graphs, diagnostics=True)
    before = cache.predict([0, 0], record="identity")
    after = cache.predict([0.25, 0], record="R+")
    if name == "NCI1":
        assert not cache.margin_delta["identity"].any()

        def logit(p):
            return np.log(p) - np.log1p(-p)

        np.testing.assert_allclose(
            cache.margin_delta["R+"].sum(2), logit(after) - logit(before), rtol=0, atol=1e-10
        )
    else:
        assert not cache.max_changed["identity"].any()
        rate = cache.max_changed["R+"]
        assert rate.shape == (len(graphs), 4) and ((rate >= 0) & (rate <= 1)).all()


def test_inference_allowlist_and_diagnostic_join():
    cfg, gs, test, models = synthetic()
    state = policy.fit(
        cfg,
        PLAN,
        "U",
        0,
        0,
        gs,
        np.arange(len(gs)) % 2,
        dict.fromkeys(range(8), models),
        models,
        steps=2,
    )
    full = policy.blind(state, PLAN, 1, test, models * 9, np.zeros(len(test)), "H17")
    state["extra_audit"] = "private-canary"
    state["training"]["policies"]["Full"]["first"]["canary"] = "private-canary"
    minimal = policy.inference_state(state)
    assert "private-canary" not in json.dumps(minimal, allow_nan=False)
    assert set(minimal) == {
        "cfg",
        "source",
        "track",
        "nested",
        "ids",
        "available",
        "rho",
        "rho_range",
        "training",
    }
    assert set(minimal["cfg"]["tracks"]) == {"U"}
    assert set(minimal["training"]) == {"policies"}
    for p in minimal["training"]["policies"].values():
        assert set(p) == {"theta", "spec", "source", "lo", "hi", "scale"}
        assert set(p["spec"]) == {"epsilon", "cap", "tau"}
    out = policy.blind(minimal, PLAN, 1, test, models * 9, np.zeros(len(test)), "H17")
    assert not {"training", "query", "private"}.intersection(out["diag"])
    out["diag"].update(query=state["query"], training=state["training"])

    def match(a, b):
        if isinstance(a, dict):
            assert set(a) == set(b)
            for k in a:
                match(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b)
            for i, j in zip(a, b):
                match(i, j)
        elif isinstance(a, np.ndarray):
            assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        else:
            assert a == b

    match(full, out)
    wrong = policy.inference_state(state, wrong_only=True)
    assert set(wrong["training"]["policies"]) == {"Full"}
    g = np.full((2, 5), -0.53)
    match(policy.wrong(state, 1, test, models, 2, g), policy.wrong(wrong, 1, test, models, 2, g))


@pytest.mark.parametrize("name", ["NCI1", "PROTEINS", "Mutagenicity"])
@pytest.mark.parametrize("track", ["U", "S"])
def test_resident_cold_and_hot_no_loading(monkeypatch, name, track):
    import ops13

    cfg, gs, test, models = synthetic(name, track, 8)
    y = np.arange(8) % 2
    state = policy.inference_state(
        policy.fit(cfg, PLAN, track, 0, 0, gs, y, dict.fromkeys(range(8), models), models, steps=1)
    )
    models = models * 9
    scores = policy.blind(state, PLAN, 1, test, models, np.zeros(8), "H04")["scores"]
    with pytest.raises(ValueError, match="preloaded"):
        policy.deploy(state, 1, test, models, "H04", "Full")

    counters = {}

    def count(cls, method):
        orig = getattr(cls, method)
        key = cls.__name__ + "." + method
        counters[key] = 0

        def wrapped(*args, **kwargs):
            counters[key] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(cls, method, wrapped)

    for method in ("__init__", "load_state_dict", "inputs"):
        count(host13.Backbone, method)
    count(ops13.Geometry, "__init__")
    native = probe13._times
    visits = []
    prefix = dict(E4=4, Full=4, Tuned=4, E28=28, E36=36)

    def timed(run, repeats, reference, arm):
        hot = len(visits) >= 5
        visits.append(arm)

        def checked():
            before = counters.copy()
            result = run()
            diff = {k: counters[k] - before[k] for k in counters}
            assert diff == {
                "Backbone.__init__": 0,
                "Backbone.load_state_dict": 0,
                "Backbone.inputs": 0 if hot else prefix[arm],
                "Geometry.__init__": int(not hot and arm in ("Full", "Tuned")),
            }
            return result

        return native(checked, repeats, reference, arm)

    monkeypatch.setattr(probe13, "_times", timed)
    timing = {}
    cold = probe13.benchmark(state, 1, test, models, "H04", scores=scores, timing=timing)
    assert visits == list(prefix) * 2
    assert (
        counters["Backbone.__init__"]
        == counters["Backbone.load_state_dict"]
        == sum(prefix.values())
    )
    for arm in prefix:
        assert len(cold[arm]) == len(timing["hot"][arm]) == 5
        assert timing["deployment_load"][arm] > 0 and timing["deployment_warmup"][arm] > 0
    assert timing["hot"]["build"] > 0
    bad = dict(scores, E4=np.nextafter(scores["E4"], np.inf))
    visits.clear()
    with pytest.raises(ArithmeticError, match="blind scores"):
        probe13.benchmark(state, 1, test, models, "H04", scores=bad, timing={})
