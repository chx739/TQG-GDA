"""Small deterministic CPU fixtures. No input from the registered raw datasets."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import model10 as m
from nn10 import Block, Domain, Encoder, Recovery, Streams, Task, digest, masks
from nn10align import align, fit_probe, objective, solve
from nn10train import Updates, classification, fit, size, train_ssl

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/plan.json").read_text())
DS = json.loads((ROOT / "datasets/PROTEINS/plan.json").read_text())
RNG = Streams(DS, 1, 0)
Y = np.arange(8) % 2


def graphs(start=0):
    result = []
    for i in range(start, start + 8):
        n = i % 8 + 3
        x = torch.arange(n, dtype=torch.double) + i
        arcs = torch.tensor([[0, 1], [1, 0]])
        result.append((i, torch.stack([x % 3, x], 1), arcs))
    return result


def domain():
    m.configure()
    return Domain(DS, graphs(), "cpu")


def test_mask_count_and_no_bypass():
    data = domain()
    b = next(data.batches())
    net = Recovery(data, RNG)
    for rate in [.15, .30, .50]:
        ix, w = masks(data.n, rate, RNG.rng(2))
        g = b.group.numpy()[ix]
        np.testing.assert_array_equal(np.bincount(g), np.maximum(1, np.floor(data.n*rate+.5)))
        np.testing.assert_allclose(np.bincount(g, weights=w), 1/8)
        assert len(set(ix)) == len(ix)
    ix, w = b.evaluation(RNG, 4, 1)
    assert torch.equal(ix, b.evaluation(RNG, 4, 1)[0])
    before = net.logits(b, ix)
    ce = F.cross_entropy(before[:, :-1], b.cat[ix], reduction="none")
    mse = (before[:, -1]-b.scalar[ix, 0]).square()
    torch.testing.assert_close(net(b, (ix, w)), (ce+mse) @ w / 2)
    b.cat[ix] = (b.cat[ix]+1) % 3
    b.scalar[ix] += 100
    assert torch.equal(net.logits(b, ix), before)


def test_population_stats_and_source_only():
    src = domain()
    dst = Domain(DS, graphs(8), "cpu", src.stats)
    col = torch.cat([x[:, 1] for _, x, _ in graphs()])
    assert dst.stats == (float(col.mean()), float(col.std(correction=0)))
    assert dst.scalar.mean() > 1
    constant = graphs()
    for _, x, _ in constant:
        x[:, 1] = 7
    assert Domain(DS, constant, "cpu").stats == (7., 1e-6)
    constant[0][1][0, 1] = float("inf")
    with pytest.raises(ValueError):
        Domain(DS, constant, "cpu")


def test_neighbors_isolate_self_and_mean():
    b = next(domain().batches(np.array([0, 1])))
    x = torch.arange(1., 8.)[:, None]
    neighbors = torch.tensor([2., 1., 0., 5., 4., 0., 0.])[:, None]
    assert torch.equal(b.neighbors(x), neighbors)
    layer = Block()
    layer.net = torch.nn.Identity()
    layer.eps.data.fill_(.25)
    assert torch.equal(layer(x, b), 1.25*x+neighbors)
    assert b.mean(x).tolist() == [[2.], [5.5]]


def test_permutation_and_exact_change_of_basis():
    data = domain()
    row = graphs()[2]
    order = torch.tensor([3, 2, 1, 4, 0])
    permuted = (2, row[1][order], order.argsort()[row[2]])
    encoder = Encoder(data, RNG).double()
    task = Task(RNG, 16).double()
    batches = [next(Domain(DS, [r], "cpu", data.stats).batches()) for r in (row, permuted)]
    for batch in batches:
        batch.scalar = batch.scalar.double()
    b, other = batches
    native, aligned = [], []
    q = torch.linalg.qr(torch.tensor(RNG.rng(4).normal(size=(4, 128, 128)))).Q
    z = encoder(b, collect=native)
    torch.testing.assert_close(z, encoder(other), atol=1e-10, rtol=0)
    result = encoder(b, task.layers, q, aligned)
    for i, h in enumerate(native):
        assert (aligned[i]-h @ q[i].T).abs().max() < 1e-9
    assert (b.mean(native[-1] @ q[-1].T)-z @ q[-1].T).abs().max() < 1e-10
    assert (result-z @ q[-1].T).abs().max() < 1e-9


@pytest.mark.parametrize("rank", [0, 1, 4, 8])
def test_procrustes(rank):
    rng = RNG.rng(1)
    a, b = [np.linalg.qr(rng.normal(size=(8, 8)))[0] for _ in range(2)]
    c = a[:, :rank] @ b[:, :rank].T
    q, row = solve(c)
    assert row["rank"] == rank
    np.testing.assert_allclose(q.T @ q, np.eye(8), atol=1e-10)
    np.testing.assert_allclose(a[:, :rank].T @ q, b[:, :rank].T, atol=1e-10)
    assert abs((q*c).sum() - rank) < 1e-10
    assert np.array_equal(q, solve(c)[0])
    np.testing.assert_allclose(solve(np.eye(8))[0], np.eye(8))
    if rank == 0:
        assert np.array_equal(q, np.eye(8))


def test_equal_domain_and_graph_weights():
    src = domain()
    dst = Domain(DS, graphs(8)[:1], "cpu", src.stats)
    left, right = Encoder(src, RNG), Encoder(src, Streams(DS, 2, 0))
    q, info = align(left, right, src, dst)
    c = torch.zeros(128, 128, dtype=torch.double)
    for name, data in [("source", src), ("target", dst)]:
        errors = []
        for i in range(len(data.ids)):
            b = next(data.batches(np.array([i])))
            x, y = (enc.project(b).detach().double() for enc in (left, right))
            c += (x.T @ y) / (2*len(x)*len(data.ids))
            errors.append(float((x @ q[0]-y).square().mean()))
        assert info[0][name]["after"] == pytest.approx(np.mean(errors))
    assert (q[0]*c).sum() == pytest.approx(torch.linalg.svdvals(c).sum())


def test_shared_adapter_gradients_and_freeze():
    data = domain()
    b, y = next(data.batches()), torch.from_numpy(Y)
    first, second = [Encoder(data, Streams(DS, seed, 0)).requires_grad_(False) for seed in (0, 1)]
    before = digest(first, second)
    task = Task(RNG, 16)
    assert size(task) == 18690
    assert all(torch.count_nonzero(a.u.weight) == 0 for a in task.layers)
    opt = Updates(task.parameters(), .001, "cpu")
    q = torch.eye(128).repeat(4, 1, 1)
    opt.update(classification(task, b, y, second, q, first, .5))
    opt.check()
    assert digest(first, second) == before
    ids = []
    hook = task.layers[0].register_forward_hook(lambda layer, *_: ids.append(layer.u.weight.data_ptr()))
    def grad(loss):
        return torch.autograd.grad(loss, tuple(task.parameters()))
    dual = grad(classification(task, b, y, second, q, first, .5))
    assert ids == [task.layers[0].u.weight.data_ptr()]*2
    hook.remove()
    a = grad(F.cross_entropy(task(b, first), y))
    c = grad(F.cross_entropy(task(b, second, q), y))
    for x, u, v in zip(dual, a, c):
        torch.testing.assert_close(x, (u+v)/2)
    assert all(g.norm() > 0 for g in dual[:3])
    assert torch.equal(classification(task, b, y, second, None, None, 1.),
                       F.cross_entropy(task(b, second), y))


def test_probe_objective_gradient_and_prefix():
    data = domain()
    x = RNG.rng(9).normal(size=(8, 5))
    theta = np.arange(6) * .2
    loss, grad = objective(theta, x, Y)
    z = x @ theta[:-1] + theta[-1]
    assert loss == pytest.approx(np.log1p(np.exp(z)).sum() - z @ Y + theta[:-1] @ theta[:-1]/2)
    for i, h in enumerate(np.eye(6)*1e-5):
        fd = (objective(theta+h, x, Y)[0]-objective(theta-h, x, Y)[0])/2e-5
        assert grad[i] == pytest.approx(fd, abs=1e-8)
    assert fit_probe(x, Y)[1]["loss"] < loss
    a, b = [train_ssl(Recovery(data, RNG), data, RNG, ticks, slot=1, continuation=True)
            for ticks in ([2], [1, 2, 4])]
    assert a[1]["checkpoints"]["2"] == b[1]["checkpoints"]["2"]
    assert all(torch.equal(v, b[0][2][k]) for k, v in a[0][2].items())


def test_search_design():
    variants = PLAN["search"]["variants"]
    expected = {}
    for key, grid in [
        ("target_weight", {"w025": .25, "w075": .75}),
        ("rank", {"r8": 8, "r32": 32}),
        ("target_epochs", {"t25": 25, "t50": 50, "t200": 200}),
        ("classifier_lr", {"lr3e4": .0003, "lr3e3": .003}),
        ("mask_fraction", {"m15": .15, "m50": .50}),
    ]:
        for suffix, value in grid.items():
            for base in ["Full"] if key == "target_weight" else ["Full", "TargetOnly"]:
                name = base + "_" + suffix
                expected[name] = dict(base=base, parameter=key, value=value)
                default = dict(rank=16, target_epochs=100, classifier_lr=.001,
                               mask_fraction=.3, target_weight=.5 if base == "Full" else 1.)
                assert m.setting(variants[name]) == {**default, key: value}
    assert variants == expected and len(variants) == 20
    pairs = {(k, v["base"]) for k, v in variants.items()}
    pairs.update((k.replace("TargetOnly", "Full"), k) for k in variants if k.startswith("TargetOnly"))
    assert set(map(tuple, PLAN["contrasts"]["H"])) == pairs and len(pairs) == 29
    assert sum(map(len, PLAN["contrasts"].values())) == 45


def test_full_unit_and_source_cache(monkeypatch):
    src, dst = graphs(), graphs(8)
    state, sd = m.source(PLAN, DS, src, Y, 0, 1, "cpu", True)
    assert set(sd["fits"]) == {"Supervised", "SourceOnly", "DualSource"}
    assert all("target" not in row for row in sd["alignment"]["DualSource"])
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    cached = torch.load(buffer, weights_only=True, map_location="cpu")
    calls = {}
    real = m.Run.classify
    def capture(run, name, encoder, q=None, first=None, **kwargs):
        calls[name] = (q, first)
        return real(run, name, encoder, q, first, **kwargs)
    monkeypatch.setattr(m.Run, "classify", capture)
    out, diag = m.target(PLAN, DS, cached, src, dst, Y, 0, 1, 1, "cpu", True)
    assert set(out) == set(PLAN["core"]+PLAN["diagnostic_outputs"]+list(PLAN["search"]["variants"]))
    assert np.isfinite(list(out.values())).all() and len(out) == 38
    assert calls["Full"][0] is calls["TargetOnly"][0] and calls["TargetOnly"][1] is None
    assert calls["TargetNative"] == (None, None) and calls["NoAlign"][0] is None
    assert "PostTransfer" not in calls and len(calls) == 25
    fits = {**sd["fits"], **diag["fits"]}
    assert len({(v["order"], v["steps"], v["head"]) for v in fits.values()}) == 1
    assert all(v["steps"] == 2 and v["frozen_before"] == v["frozen_after"] for v in fits.values())
    assert fits["Finetune"]["base"] == fits["Full"]["base"] == diag["probes"]["LinearT"]["encoder"]
    assert fits["Supervised"]["base"] == sd["probes"]["LinearInit"]["encoder"]
    assert fits["SourceOnly"]["initial"] == fits["Full"]["initial"]
    for key, v in PLAN["search"]["variants"].items():
        settings = m.setting(v)
        for field in ("rank", "target_weight", "classifier_lr"):
            assert fits[key][field] == settings[field]
        if v["parameter"] not in ("target_epochs", "mask_fraction"):
            assert fits[key]["base"] == fits["Full"]["base"]
    assert out["Full_t25"] == out["Full_t50"]
    assert len(sd["probes"]) == 6 and len(diag["probes"]) == 3
    assert len(diag["recovery"]) == 9
    for name, values in diag["recovery"].items():
        assert set(values["target"]) == {"accuracy", "mse", "loss"}
        assert "source" in sd["recovery"].get(name, values)
    fresh, fresh_diag = m.source(PLAN, DS, src, Y, 0, 1, "cpu", True)
    assert fresh_diag == sd
    assert m.target(PLAN, DS, fresh, src, dst, Y, 0, 1, 1, "cpu", True) == (out, diag)


def test_tail_batch_and_nonfinite():
    data = Domain(DS, graphs()*9, "cpu")
    assert [len(b.ids) for b in data.batches()] == [64, 8]
    _, _, info, _ = fit(data, np.tile(Y, 9), RNG, 2, Encoder(data, RNG))
    assert info["steps"] == 4
    p = torch.nn.Parameter(torch.ones(1))
    steps = Updates([p], .001, "cpu")
    steps.update((p * float("nan")).sum())
    with pytest.raises(ArithmeticError, match="loss step 1"):
        steps.check()
