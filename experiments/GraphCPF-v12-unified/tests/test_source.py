"""Source checks use synthetic graphs and answers only."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal
from torch import nn

import host12 as host
import host12_linear as linear
import source12 as src
from inputs12 import fixture


@pytest.fixture(params=["Mutagenicity", "NCI1", "PROTEINS"])
def cfg(request):
    return json.loads(
        (Path(__file__).resolve().parents[1] / "datasets" / request.param / "plan.json").read_text()
    )


@pytest.fixture(autouse=True)
def deterministic():
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(old)


def reference_layers(cfg, seed):
    w = 64
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        node = nn.Embedding(len(cfg["node_categories"]), w)

        def layer():
            return nn.Sequential(
                nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.LayerNorm(w), nn.ReLU()
            )

        layers = [layer(), layer(), layer()]
        head = nn.Linear(w, 2)
        projection = nn.Linear(1, w, bias=False) if cfg["dataset"] == "PROTEINS" else None
    return node, layers, head, projection


@torch.no_grad()
def test_gin_formula_and_initial_order(cfg):
    graphs = fixture(cfg, 2, 3)
    net = host.GIN(cfg, 5)
    stats = host.continuous(graphs)
    data = host.batch(graphs, stats, "cpu")
    node, layers, head, projection = reference_layers(cfg, 5)
    if projection is not None:
        z = np.concatenate([g["continuous"] for g in graphs])
        assert_allclose(stats, (z.mean(), z.std()))
        assert_array_equal(data[2].numpy(), ((z - z.mean()) / z.std()).astype("f"))
        assert host.continuous([dict(continuous=np.ones((3, 1)))]) == (1.0, 1e-6)
    h = node(data[0])
    if projection is not None:
        h += projection(data[2])
    for layer in layers:
        neighbors = torch.zeros_like(h)
        for u, v in data[1].T:
            neighbors[v] += h[u]
        h = layer(h + neighbors)
    torch.testing.assert_close(net.encode(data), h, atol=1e-6, rtol=1e-6)
    pooled = torch.stack([g.mean(0) for g in h.split(data[-1])])
    torch.testing.assert_close(net(data), head(pooled), atol=1e-6, rtol=1e-6)
    targets = torch.tensor([0, 1, 1])
    logits = net(data).double()
    assert_allclose(
        nn.functional.cross_entropy(logits, targets),
        nn.functional.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], targets.double()),
    )


def test_mean_gradient():
    x = torch.tensor(
        [[1.0, 2.0], [1.0, 0.0], [0.0, 2.0], [4.0, 4.0]], requires_grad=True, dtype=torch.double
    )
    host.mean_pool(x, [3, 1]).sum().backward()
    assert_allclose(
        x.grad, [[1 / 3, 1 / 3]] * 3 + [[1, 1]], atol=1e-15, rtol=0
    )


def test_numpy_unscaled_r1():
    rng = np.random.default_rng(42)
    vectors = [rng.normal(size=(n, 64)).astype(np.float32).astype(float) for n in [1, 4, 13, 27]]
    for v in vectors:
        v[:, 0] = 0
    m = np.stack([np.mean(v, axis=0) for v in vectors])
    actual, scales = host.readout(vectors, "R1")
    assert_array_equal(actual, m)
    assert_array_equal(host.readout(vectors[:1], "R1", scales)[0], m[:1])
    with pytest.raises(ArithmeticError):
        host.readout([np.full((1, 64), np.nan)], "R1")
    with pytest.raises(ValueError):
        host.readout(vectors, "R2")


@pytest.mark.parametrize("target", [False, True])
def test_negative_neighbors_and_mean(cfg, target):
    import adjust12

    graphs = fixture(cfg, 0, 2)
    assert all("edge_attr" not in g for g in graphs)
    moments = host.continuous(graphs)
    if target:
        net = adjust12.encoder(cfg, 0, 0, "cpu")
        inputs = adjust12.pack(graphs, moments, "cpu")
        layers, node = net.blocks, net.node
    else:
        net = host.GIN(cfg, 0)
        inputs = host.batch(graphs, moments, "cpu")
        layers, node = net.layers, net.nodes
    assert len(layers) == (2 if target else 3)
    assert (net.head.in_features, net.head.out_features) == (64, 7 if target else 2)
    with torch.no_grad():
        node.weight.fill_(-2)
        if moments is not None:
            (net.cont if target else net.projection).weight.zero_()
    first, last, pooled = [], [], []
    layers[0].register_forward_pre_hook(lambda _, args: first.append(args[0]))
    layers[-1].register_forward_hook(lambda _, args, h: last.append(h))
    net.head.register_forward_pre_hook(lambda _, args: pooled.append(args[0]))
    net(inputs)
    sizes = [len(g["x"]) for g in graphs]
    degree = np.concatenate([np.bincount(g["edge_index"][1], minlength=n)
                             for g, n in zip(graphs, sizes)])
    assert_array_equal(first[0].detach(), np.repeat((-2*(degree+1))[:, None], 64, axis=1))
    torch.testing.assert_close(pooled[0], torch.stack([v.mean(0) for v in last[0].split(sizes)]))
    grad = torch.autograd.grad(pooled[0].sum(), last[0])[0]
    for v in grad.split(sizes):
        torch.testing.assert_close(v, torch.full_like(v, 1/len(v)))


def test_summed_bce_central_difference_and_unpenalized_intercept():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.normal(size=(9, 4)), np.ones(9)])
    y = np.arange(9) % 2
    theta = rng.normal(size=5)
    loss, grad = linear.objective(theta, X, y)

    def manual(w):
        return sum(np.log1p(np.exp((1 - 2 * yi) * xi.dot(w))) for xi, yi in zip(X, y)) + 0.5 * sum(
            w[:-1] ** 2
        )

    assert_allclose(loss, manual(theta))
    fd = np.array([(manual(theta + t) - manual(theta - t)) / 2e-5 for t in np.eye(5) * 1e-5])
    assert np.max(abs(fd - grad)) < 1e-7
    fitted = linear.logistic(X[:, :-1], y)
    assert fitted["diag"]["status"] == 0 and fitted["diag"]["steps"] < 1000
    assert abs(linear.probability(fitted, X[:, :-1]).mean() - y.mean()) < 1e-6
    with pytest.raises(ArithmeticError):
        linear.objective(theta, np.full_like(X, np.nan), y)


def test_independent_updates_tail_order_and_replay(cfg):
    graphs = fixture(cfg, 1, 65)
    y = np.arange(65) % 2
    timing = {}
    before = torch.random.get_rng_state()
    a = src.fit(cfg, graphs, y, 1, 2, "cpu", epochs=2, timings=timing)
    b = src.fit(cfg, graphs, 1 - y, 1, 2, "cpu", epochs=2)
    assert set(timing) == {"gnn", "readout", "head"}
    assert torch.equal(before, torch.random.get_rng_state())
    assert a["diag"]["updates"] == b["diag"]["updates"] == 4
    assert a["diag"]["initial_sha256"] == b["diag"]["initial_sha256"]
    assert a["diag"]["final_sha256"] != b["diag"]["final_sha256"]
    for name, weight in a["initial"].items():
        assert torch.equal(weight, b["initial"][name])
        assert weight.data_ptr() != b["initial"][name].data_ptr()
    rng = np.random.default_rng([2, 1] if cfg["dataset"] == "PROTEINS" else 2)
    order = np.stack([rng.permutation(65) for _ in range(2)])
    assert (
        a["diag"]["order_sha256"]
        == b["diag"]["order_sha256"]
        == hashlib.sha256(order.tobytes()).hexdigest()
    )
    assert src.ensemble_seeds(2, 3) == [1201, 1202, 1203]
    extra = src.fit(cfg, graphs, y, 1, 1201, "cpu", epochs=1)
    for model in (a, b, extra):
        assert model["initial"]["head.weight"].shape == (2, 64)
        assert model["initial"]["layers.2.0.weight"].shape == (64, 64)
        assert model["head"]["theta"].shape == (65,)
    for key in ("initial_sha256", "order_sha256"):
        assert extra["diag"][key] != a["diag"][key]
    trainer = src.benchmark(cfg, graphs, y, 1, 2, "cpu")
    for _ in range(4):
        trainer.step()
    assert trainer.finish()["diag"] == a["diag"]
    p, x = src.predict(cfg, a, graphs)
    assert hashlib.sha256(p.tobytes()).hexdigest() == a["diag"]["source_prediction_sha256"]
    assert_allclose(src.pca(a, x).mean(0), 0, atol=1e-12)
    target = fixture(cfg, 2)
    initial = src.predict(cfg, a, target)
    buffer = io.BytesIO()
    torch.save(a, buffer)
    a = torch.load(io.BytesIO(buffer.getvalue()), map_location="cpu", weights_only=False)
    src.predict(cfg, a, fixture(cfg, 3))
    replay = src.predict(cfg, a, target)
    for i in range(2):
        assert_array_equal(initial[i], replay[i])
        assert replay[i].dtype == np.float64
    assert_array_equal(src.predict(cfg, a, graphs)[0], p)


def test_full_schedule_last_update_synthetic():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "datasets/NCI1/plan.json").read_text())
    graphs = fixture(cfg, 0, 4)
    y = np.array([1, 1, 0, 0])
    model = src.fit(cfg, graphs, y, 0, 0, "cpu")
    assert model["diag"]["updates"] == 200
    loop = src.benchmark(cfg, graphs, y, 0, 0, "cpu")
    for _ in range(199):
        loop.step()
    assert host.snapshot(loop.net)[1] != model["diag"]["final_sha256"]
    loop.step()
    assert host.snapshot(loop.net)[1] == model["diag"]["final_sha256"]


def test_wl_rounds_multiplicity_unknown_and_continuous():
    edge = np.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    graph = dict(x=np.array([[1], [1]]), edge_index=edge)
    counts, tables = linear.wl([graph])
    assert tables[1] == {(0, (0, 0)): 0}
    assert_array_equal(counts.toarray(), [[0.5] * 4])
    unknown = dict(graph, x=np.array([[0], [0]]))
    assert_array_equal(linear.wl([unknown], tables)[0].toarray(), np.zeros((1, 4)))
    graph.update(continuous=np.array([[1.0], [3.0]]))
    other = dict(graph, continuous=np.zeros((2, 1)))
    X, _ = linear.wl([graph, other])
    assert_array_equal(X.toarray()[0], X.toarray()[1])


def test_source_single_class_static_and_descriptor(cfg):
    graphs = fixture(cfg, 1)
    target = fixture(cfg, 0)
    y = np.ones(32, dtype=int)
    state = src.fit(cfg, graphs, y, 1, 0, "cpu")
    bank = src.prepare(cfg, graphs, y, 1)
    assert bank["single_class"] and bank["diag"]["reason"] == "single_class"
    assert bank["diag"]["R_S"] is None and bank["diag"]["permutation"] is None
    assert bank["diag"]["static_lr"] == state["diag"]["updates"] == 0
    p, X = src.predict(cfg, state, target)
    assert_array_equal(p, 1)
    assert_array_equal(src.pca(state, X), 0)
    for p in src.static(bank, target).values():
        assert_array_equal(p, 1)
    bank = src.prepare(cfg, graphs, np.arange(32) % 2, 1)
    assert bank["diag"]["static_lr"] == 2
    for key, p in src.static(bank, target).items():
        assert (0 < p).all() and (p < 1).all()
        assert_allclose(src.static(bank, target[:1])[key], p[:1], atol=1e-14)


def test_pca_repeated_roots_sign_padding_no_whitening():
    x = np.array([[1.0, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]]) * 3 + 7
    state = dict(single_class=False, pca=linear.fit_pca(x))
    assert_array_equal(src.pca(state, x), np.column_stack([x[:, :2] - 7, np.zeros((4, 5))]))
    assert_array_equal(linear.fit_pca(np.ones((5, 9)))["axes"], 0)
    rng = np.random.default_rng(321)
    axes = linear.fit_pca(rng.normal(size=(32, 12)))["axes"]
    assert_allclose(axes.T @ axes, np.eye(7), atol=1e-13)
    assert all(v[np.argmax(abs(v))] > 0 for v in axes.T)
