"""V11 CPU checks, using synthetic labels exclusively."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from inputs11 import fixture
import model11 as m
import nn11 as nn
from nn11diag import compare_deltas, gradient_stats

PLAN = json.loads((ROOT / "configs/plan.json").read_text())
TU = ["Mutagenicity", "NCI1", "PROTEINS"]


@pytest.fixture(autouse=True, scope="module")
def deterministic():
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(old)


def config(name):
    return json.loads((ROOT / "datasets" / name / "plan.json").read_text())


def data(name, n=8):
    cfg = config(name)
    g = fixture(cfg, 0, n)
    return cfg, g, np.arange(n, dtype=np.int64) % 2, m.spectra(g), m.spectra(fixture(cfg, 1, n), False)


def fit_args(name):
    cfg, g, y, src, dst = data(name)
    state, d = m.pretrain(cfg, PLAN, g, y, 0, 0, "cpu", True)
    return cfg, g, y, src, dst, state, d


@pytest.mark.parametrize("name", TU + ["molhiv"])
def test_main_random_seed_shapes_pretraining_and_isolation(name):
    cfg, g, y, src, dst, state, d = fit_args(name)
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([81011, 11, cfg["dataset_code"], 0, 0, 0]))
    )
    init = int(rng.integers(2**32, dtype=np.uint32))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init)
        w = torch.nn.Embedding(cfg.get("node_cardinalities", [len(cfg.get("node_categories", []))])[0], 64)
    net = nn.new_host(cfg, 0, 0, graphs=g)
    assert torch.equal(w.weight, net.nodes.embeddings[0].weight)
    assert net.readout == "mean" and len(net.layers) == 3
    assert net.head.weight.dtype == torch.float32 and net.head.weight.shape == (1, 64)
    assert all(layer[3].eps == 1e-5 and layer[0].weight.shape == (64, 64) for layer in net.layers)
    assert all(p.requires_grad for p in net.parameters())
    assert m.state_sha256(nn.snapshot(cfg, net, 0, 0, "Init")) == d["initial_sha256"] != d["final_sha256"]
    assert d["steps"] == 2 and all(e["lr_first"] == e["lr_last"] == 0.001 for e in d["epochs"])
    assert all(e["bce_replay"] is None for e in d["epochs"])
    assert d["final_sha256"] == m.state_sha256(state)
    if name == "PROTEINS":
        x = np.concatenate([r["continuous"] for r in g])
        assert np.allclose(state["model"]["moments"], [x.mean(), x.std()])
    if name == "molhiv":
        assert len(net.nodes.embeddings) == 9 and len(net.edges.embeddings) == 3
    old = torch.random.get_rng_state()
    result, _ = m.train_arm(cfg, PLAN, g, y, 0, 0, "Target", state, src, dst, "cpu", True)
    assert torch.equal(old, torch.random.get_rng_state())
    assert m.state_sha256(result) != m.state_sha256(state) == d["final_sha256"]
    again, diag = m.pretrain(cfg, PLAN, g, y, 0, 0, "cpu", True)
    assert m.state_sha256(again) == m.state_sha256(state) and diag == d
    with pytest.raises(ValueError):
        m.train_arm(cfg, PLAN, g, y, 0, 0, "Target", result, src, dst, "cpu", True)
    with pytest.raises(ValueError):
        m.train_arm(cfg, PLAN, g, y, 0, 0, "Target", state, src, src, "cpu", True)


@pytest.mark.parametrize("name", TU)
def test_strong_native_historical_reference_and_trainable_head(name):
    cfg, g, y, src, dst = data(name)
    raw = m.synthetic_strong(cfg, g, 0, 0)
    state, d = m.assemble_strong(cfg, g, 0, 0, raw)
    assert "C0.weight" not in state["model"] and d["head_gradient_verified"]
    net = nn.restore(cfg, state)
    assert net.head.weight.dtype == torch.double and net.head.weight.requires_grad
    batch = nn.batch(g)
    h = net.nodes(batch.x)
    if name == "PROTEINS":
        h = h + net.projection(((batch.continuous - net.moments[0]) / net.moments[1]).float())
    i, j = batch.ij
    edge = net.edges(batch.edge)
    for block in net.layers:
        z = h[i] + (edge if edge is not None else 0)
        h = block(h + torch.zeros_like(h).index_add(0, j, z.relu()))
    features = []
    for v in np.split(h.detach().double().numpy(), np.cumsum(batch.sizes)[:-1]):
        scales = raw["scales"]
        if name == "Mutagenicity":
            features.append(v.mean(0))
        elif name == "NCI1":
            features.append(np.r_[v.mean(0) * np.sqrt(len(v)) * scales["h"], v.std(0) * scales["d"]])
        else:
            features.append(v.max(0) * scales["x"])
    expected = np.array(features) @ np.array(raw["head"][:-1]) + raw["head"][-1]
    assert np.max(abs(m.predict(cfg, g, raw) - expected)) < 1e-10
    assert np.array_equal(m.predict(cfg, g, raw), m.predict(cfg, g, state))
    result, diag = m.train_arm(cfg, PLAN, g, y, 0, 0, "Strong_Target", state, src, dst, "cpu", True)
    assert torch.equal(state["model"]["scales"], result["model"]["scales"])
    assert not torch.equal(state["model"]["head.weight"], result["model"]["head.weight"])
    assert diag["initial_sha256"] == d["final_sha256"]
    with pytest.raises(ValueError):
        m.train_arm(cfg, PLAN, g, y, 0, 0, "Target", raw, src, dst, "cpu", True)
    with pytest.raises(ValueError):
        m.train_arm(cfg, PLAN, g, y, 0, 1, "Strong_Native", state, src, None, "cpu", True)
    if name == "PROTEINS":
        with pytest.raises(ValueError, match="moments"):
            m.assemble_strong(cfg, fixture(cfg, 1), 0, 0, raw)


def test_pool_gradients_std_constant_and_amax_ties():
    g = nn.batch(fixture(config("PROTEINS"), 0)[:1])
    h = torch.tensor([[1, 2], [1, 2], [1, 1]], dtype=torch.double, requires_grad=True)
    for func in (nn.pool, nn.padded_readout):
        std = func(h, g, "R16", torch.ones(4))[0, 2:]
        assert std[0] == 0 and math.isclose(std[1].item(), math.sqrt(2) / 3)
        grad = torch.autograd.grad(std.sum(), h)[0]
        assert torch.isfinite(grad).all() and torch.equal(grad[:, 0], torch.zeros(3))
        mx = func(h, g, "R2", torch.ones(4))
        grad = torch.autograd.grad(-mx.sum(), h)[0]
        assert np.allclose(grad, [[-1 / 3, -0.5], [-1 / 3, -0.5], [-1 / 3, 0]])


def test_signed_neighbor_response_and_smooth_finite_difference():
    # 3-path with a triangle donor. Explicit dense reference for the original tau.
    graph = fixture(config("NCI1"), 0)[0]
    src = m.Bank(m.spectra([graph]), True)
    dst = m.Bank([dict(id=9, positive=np.array([1.5, 1.5]))])
    idx = np.array([0])
    flat, active, _ = m.gains(src, idx, dst, idx, np.array([0.8]), 1)
    response = m.Response(src, idx, flat, active, "cpu")
    u = src.u[0]
    r = u @ np.diag([1, 2 ** (-0.2), 2**0.2]) @ u.T
    assert (response.apply(torch.eye(3, dtype=torch.double))[0] < 0).any()
    ij = nn.batch([graph]).ij
    h = torch.linspace(0.2, 1.7, 6, dtype=torch.double).view(3, 2).requires_grad_()
    edge = torch.arange(8, dtype=torch.double).view(4, 2).div(10).requires_grad_()
    z = nn.neighbors(h, ij, edge)
    actual = (h + response.apply(z)[0]).tanh().sum()
    gh, ge = torch.autograd.grad(actual, (h, edge))

    def reference(a, b):
        values = np.zeros_like(a)
        for k, (i, j) in enumerate(ij.T.tolist()):
            values[j] += np.maximum(0, a[i] + b[k])
        return np.tanh(a + r @ values).sum()

    a, b = h.detach().numpy().copy(), edge.detach().numpy().copy()
    assert abs(actual.item() - reference(a, b)) < 1e-10
    for arg, grad in ((a, gh), (b, ge)):
        for ix in np.ndindex(arg.shape):
            old = arg[ix]
            arg[ix] = old + 1e-5
            plus = reference(a, b)
            arg[ix] = old - 1e-5
            minus = reference(a, b)
            arg[ix] = old
            assert abs((plus - minus) / 2e-5 - grad[ix].item()) < 1e-6


def test_gine_recomputes_every_layer_root_and_all_parameter_gradients():
    cfg, graphs, y, src, dst = data("Mutagenicity")
    net = nn.new_host(cfg, 0, 1)
    g = nn.batch(graphs)
    traces = []

    class Flip:
        def apply(self, m, energy):
            return -m, None

    logits, _ = net(g, Flip(), traces)
    edge = net.edges(g.edge)
    h = net.nodes(g.x)
    for block, (before, msg, rm, _, out) in zip(net.layers, traces, strict=True):
        assert torch.equal(h, before)
        native = nn.neighbors(h, g.ij, edge)
        assert torch.equal(msg, native) and torch.equal(rm, -native)
        h = block(h - native)
        assert torch.equal(out, h)
    logits.square().sum().backward()
    for p in net.parameters():
        assert torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)


def test_schedule_coverage_ramp_signs_and_repeated_permutation_queue():
    cfg, g, y, src, _ = data("NCI1", 65)
    g = g[::-1]
    src = m.Bank(src[::-1], True)
    donors = m.Bank(m.spectra(fixture(cfg, 1, 70)[::-1], False))
    sched = m.Schedule(cfg, g, 0, 0, 100, src, donors)
    rng = m.stream(cfg, 0, 0, 5)
    draws = []
    for e in range(1, 5):
        row = sched.epoch(e, "Probe")
        assert sorted(row.source) == list(range(65)) and np.all(row.source != row.order)
        assert np.all(row.alpha[:64] <= (2 * e - 2) / 39) and row.alpha[-1] <= (2 * e - 1) / 39
        assert set(row.signs) == {-1, 1} and len(row.signs) == sum(src.groups)
        draws.extend(donors.ids[row.target])
    assert np.array_equal(
        draws, np.concatenate([rng.permutation(sorted(donors.ids)) for _ in range(4)])[:260]
    )
    one = m.Schedule(cfg, g[:1], 0, 0, 2, m.Bank(m.spectra(g[:1]), True))
    assert one.epoch(1, "Source").source.tolist() == [0]


def test_single_update_reset_tail_gradient_probe_and_native_identity(monkeypatch):
    cfg, g, y, src, _ = data("NCI1", 65)
    updates = []
    original = torch.optim.AdamW.step

    def count(self, *a, **kw):
        updates.append((self, len(self.state), self.param_groups[0]["lr"]))
        return original(self, *a, **kw)

    monkeypatch.setattr(torch.optim.AdamW, "step", count)
    state, d = m.pretrain(cfg, PLAN, g, y, 0, 0, "cpu", True)
    native, diag = m.train_arm(cfg, PLAN, g, y, 0, 0, "Native", state, src, None, "cpu", True)
    repeat, off = m.train_arm(
        cfg, PLAN, g, y, 0, 0, "Native", state, src, None, "cpu", True, diagnostics=False
    )
    assert len(updates) == 12 and d["steps"] == diag["steps"] == 4
    assert (
        len({a for a, b, c in updates}) == 3
        and [b == 0 for a, b, c in updates] == [True, False, False, False] * 3
    )
    assert updates[4][2] == 0.0003 and updates[7][2] == pytest.approx(0.00003)
    assert len(updates[0][0].param_groups) == 1 and len(updates[4][0].param_groups) == 2
    for group in updates[4][0].param_groups:
        assert all((p.ndim > 1) == (group["weight_decay"] == 0.0001) for p in group["params"])
    assert diag["final_sha256"] == off["final_sha256"] and off["samples"] == []
    assert np.array_equal(m.predict(cfg, g, native), m.predict(cfg, g, repeat))
    for sample in diag["samples"]:
        grad = sample["gradient"]
        assert grad["batch"] == 2 and grad["identity"]
        assert all(grad[part]["difference"] == 0 for part in ("all", "encoder", "head"))
        assert sample["margin_abs"]["mean"] == 0 and sample["flip"]["mean"] == 0
        assert all(
            l["eta"]["mean"] == l["eta_B"]["mean"] == l["hidden"]["mean"] == 0 for l in sample["layers"]
        )


def test_default_grid_paired_schedule_probe_no_rng_or_parameter_contamination():
    cfg, g, y, src, dst, main, _ = fit_args("NCI1")
    strong, _ = m.assemble_strong(cfg, g, 0, 0, m.synthetic_strong(cfg, g, 0, 0))
    epochs = {}
    grid = PLAN["search"]["grid"]
    assert len({r["target"] for r in grid}) == len({r["source"] for r in grid}) == 9
    assert len({r["native"] for r in grid}) == 3
    for key in cfg["keys"]:
        if "Wrong" in key or "Init" in key:
            continue
        _, arm, lr, kappa = m.recipe(cfg, PLAN, key)
        start = strong if key.startswith("Strong") else main
        bank = None if arm in ("Native", "Source") else dst
        args = (cfg, PLAN, g, y, 0, 0, key, start, src, bank, "cpu", True)
        result, d = m.train_arm(*args)
        json.dumps(d, allow_nan=False)
        epochs[key] = d["epochs"]
        assert d["epochs"][0]["lr_first"] == lr and d["epochs"][-1]["lr_last"] == pytest.approx(lr * 0.1)
        assert d["samples"][0]["gradient"]["identity"] and d["samples"][0]["gradient"]["batch"] == 1
        if key in ("Target_L1_K4", "Strong_Random"):
            other, off = m.train_arm(*args, diagnostics=False)
            assert m.state_sha256(result) == m.state_sha256(other)
            assert np.array_equal(m.predict(cfg, g, other), m.predict(cfg, g, result))
            assert d["epochs"] == off["epochs"]
    for key, rows in epochs.items():
        for e, r in enumerate(rows):
            for field in ("order_sha256", "alpha_sha256"):
                assert r[field] == epochs["Target"][e][field]
            if "Native" not in key:
                assert (
                    r["donor_sha256"]
                    == epochs["Source" if "Source" in key else "Target"][e]["donor_sha256"]
                )
            if "Random" in key:
                assert r["sign_sha256"] == epochs["Random"][e]["sign_sha256"]
    for start, ks in ((main, [1, 2, 4]), (strong, [1])):
        p = m.probe(cfg, PLAN, g, 0, 0, start, src, dst, True)
        assert [r["kappa"] for r in p["samples"]] == ks * 2
        for row in p["samples"]:
            e = row["epoch"] - 1
            assert row["source_sha256"] == epochs["Source"][e]["donor_sha256"]
            assert row["target_sha256"] == epochs["Target"][e]["donor_sha256"]
            assert row["sign_sha256"] == epochs["Random"][e]["sign_sha256"]
            assert row["alpha_sha256"] == epochs["Target"][e]["alpha_sha256"]
            if e == 0:
                assert row["layers"][0]["cosine"]["null"] == 8
        json.dumps(p, allow_nan=False)


def test_counterfactual_opposite_equal_norm_zero_norm_and_zero_gradient():
    g = nn.batch(fixture(config("NCI1"), 0)[:1])
    a = torch.ones(3, 2, dtype=torch.double)
    row = compare_deltas(g, a, a, -a)
    assert row["cosine"] == pytest.approx(-1) and row["difference"] == 2
    empty = compare_deltas(g, a * 0, a * 0, a * 0)
    assert np.isnan(empty["cosine"]) and np.isnan(empty["eta_target"])
    stat = gradient_stats([a * 0], [a])
    assert stat["cosine"] is None and stat["reason"] == "zero gradient norm"
    assert stat["combined"] == pytest.approx(math.sqrt(6) / 2)


@pytest.mark.parametrize("key", ["Init", "Source_L10_K4", "Strong_Random", "Strong_Native", "Target"])
def test_benchmark_complete_steps(key):
    cfg, g, y, src, dst = data("PROTEINS", 65)
    donor = dst if key in ("Strong_Random", "Target") else None
    run = m.benchmark(cfg, PLAN, g, 0, 1, key, src, donor, "cpu")
    assert run(1, "largest") == run(1, "tail") == 1
    assert run(3) == 3


def test_full_schedule_on_synthetic_graphs_and_exact_zero_messages():
    cfg, g, y, _, dst = data("NCI1")
    for graph in g:
        graph["edge_index"] = np.empty((2, 0), np.int64)
    src = m.spectra(g)
    init, pre = m.pretrain(cfg, PLAN, g, y, 0, 0, "cpu")
    final, diag = m.train_arm(cfg, PLAN, g, y, 0, 0, "Target", init, src, dst, "cpu")
    native, _ = m.train_arm(cfg, PLAN, g, y, 0, 0, "Native", init, src, None, "cpu")
    assert pre["steps"] == len(pre["epochs"]) == 200
    assert diag["steps"] == len(diag["epochs"]) == 100
    assert [r["epoch"] for r in diag["samples"]] == [1, 20, 50, 100]
    assert diag["overall"]["identity"] == 1 and diag["overall"]["no_positive"] == 800
    assert diag["overall"]["clip_denominator"] == 0
    assert diag["overall"]["log_mean"]["null"] == 800
    for r in diag["samples"]:
        assert r["gradient"]["identity"] and r["gradient"]["all"]["difference"] == 0
        for layer in r["layers"]:
            assert layer["zero_message"] == 8 and layer["E0"]["mean"] is None
            assert layer["eta"]["valid"] == 0 and layer["eta"]["reason"]
    assert m.state_sha256(final) == m.state_sha256(native)
    assert np.array_equal(m.predict(cfg, g, final), m.predict(cfg, g, native))
    json.dumps(diag, allow_nan=False)


def test_grads_without_cache_and_default_temperature_dense_chain():
    cfg, g, y, src, dst = data("Mutagenicity")
    host = nn.new_host(cfg, 0, 1)
    a = m.Bank(src, True)
    b = m.Bank(dst)
    idx = np.arange(len(g))
    alpha = np.linspace(0, 0.95, len(g))
    flat, active, _ = m.gains(a, idx, b, idx, alpha, 1)
    resp = m.Response(a, idx, flat, active, "cpu")
    graph = nn.batch(g)
    labels = torch.from_numpy(y).float()
    n = m.bce(host(graph)[0], labels)
    r = m.bce(host(graph, resp)[0], labels)
    d = m.gradients(host, (n, r), 1, False)
    assert all(p.grad is None for p in host.parameters())
    assert d["encoder"]["difference"] > 0 and d["head"]["difference"] > 0
    # Independent unpadded graph matrices, interpolating lambda before exponentiation.
    matrices = []
    for row, j, t in zip(src, dst, alpha):
        u, x, q = row["u"], row["positive"], j["positive"]
        mid = (x.searchsorted(x) + x.searchsorted(x, "right")) / (2 * len(x))
        mapped = q[np.ceil(mid * len(q)).astype(int) - 1]
        values = np.exp(-math.log(2) / 2 * ((1 - t) * x + t * mapped - x))
        matrices.append(torch.from_numpy((u * np.r_[1.0, values]) @ u.T))

    class Dense:
        def apply(self, m, energy):
            return (
                torch.cat([(r @ h.double()).float() for r, h in zip(matrices, m.split(graph.sizes))]),
                None,
            )

    expected = m.bce(host(graph, Dense())[0], labels)
    assert abs(r.item() - expected.item()) < 1e-7
    params = tuple(host.parameters())
    first = torch.autograd.grad(r, params)
    second = torch.autograd.grad(expected, params)
    for x, y in zip(first, second):
        assert torch.max(abs(x - y)) < 1e-6
