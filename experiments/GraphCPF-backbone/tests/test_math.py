import pytest
from flow import *
from ledger import metrics, contrasts, wtl, summarize, verdict, DRAW, replay_scores


def test_init_schedule_depth():
    setup()
    rows = fixture(synthetic_ids(1))
    for a in C["arms"]:
        w = A["variants"][a]["width"]
        base = Model("D2W" + str(w), 2, rows)
        net = Model(a, 2, rows)
        assert len(net.layers) == A["variants"][a]["layers"]
        assert net.C0.in_features == 2 * w
        assert all(torch.equal(v, net.state_dict()[k]) for k, v in base.state_dict().items())
        assert net.direct == (a == "GIN2W64")
    rng = np.random.default_rng([2, 1] if P_DATA else 2)
    assert np.array_equal(schedule(2, 1, 67, 200), [rng.permutation(67) for _ in range(200)])


def test_messages_gradient_parallel_isolate_and_ties():
    x = torch.tensor([[-2.0, 1.0], [1.0, -1.0], [2.0, 3.0]], requires_grad=True)
    e = torch.tensor([[0, 0, 1], [1, 1, 0]])
    y = messages(x, e, None, False)
    z = messages(x, e, None, True)
    assert y.tolist() == [[-1, 1], [1, 1], [2, 3]]
    assert z.tolist() == [[-1, 0], [-3, 1], [2, 3]]
    assert torch.autograd.grad(y.sum(), x)[0].tolist() == [[1, 3], [2, 1], [1, 1]]
    assert torch.autograd.grad(z.sum(), x)[0].tolist() == [[3, 3], [2, 2], [1, 1]]
    assert torch.equal(messages(y.relu(), e, None, False), messages(y.relu(), e, None, True))
    assert messages(x, e, torch.ones(3, 2), False).tolist() == [[0, 1], [1, 3], [2, 3]]
    h = torch.tensor([[2.0], [2.0], [0.0]], requires_grad=True)
    original.mean_max(h, [3])[0, 1].backward()
    assert h.grad.flatten().tolist() == [0.5, 0.5, 0.0]
    assert edge_count((None, torch.tensor([[0, 0, 1, 1, 2, 2], [1, 1, 0, 0, 2, 2]]), None)) == 4


def test_inputs_and_source_fit():
    rows = fixture(synthetic_ids(0))
    net = Model("D3W64", 0, rows)
    if P_DATA:
        vals = torch.cat([x[:, 1] for x, _, _ in rows])
        assert torch.equal(net.moments, torch.stack([vals.mean(), vals.std(correction=0)]))
        assert net.projection.bias is None
        assert Model("D2W64", 0, [(torch.zeros((1, 2), dtype=torch.double), None, None)]).moments[1] == 1e-6
    before = sha(blob(net.state_dict()))
    forward(net.freeze(), fixture(synthetic_ids(2)))
    assert sha(blob(net.state_dict())) == before
    assert (batch(rows).edge_attr.discrete is None) == (not M)
    ids = [roster(s) for s in D]
    coverage(ids, sum(C["domain_counts"]))
    with pytest.raises(ValueError):
        coverage([ids[0], ids[0], *ids[2:]], sum(C["domain_counts"]))
    assert len(C["keys"]) * 36 == COUNT
    assert sum(k.split(".")[1] != "R0" for k in C["keys"]) * 12 == C["lr_fits"]


def test_scaling_gradient_failure():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 6))
    y = np.arange(12) % 2
    theta = rng.normal(size=6)
    g = objective(theta, X, y)[1]
    fd = [(objective(theta + v, X, y)[0] - objective(theta - v, X, y)[0]) / 2e-6 for v in np.eye(6) * 1e-6]
    assert np.max(np.abs(g - fd)) < 1e-7
    b = {k: rng.normal(size=(12, 128)) * j for j, k in enumerate("mxhd", 1)}
    xs, scales = features(b)
    assert np.allclose(np.mean(xs["R16"] ** 2), np.mean(b["m"] ** 2))
    assert np.array_equal(xs["R5_energy"], xs["R5"] * np.sqrt(0.5))
    assert np.allclose(features({k: v * 3 for k, v in b.items()}, scales)[0]["R3"], xs["R3"] * 3)
    b["h"][0, 0] = np.inf
    with pytest.raises(ValueError):
        fit(b, y)
    with pytest.raises(ValueError):
        metrics([np.nan], np.array([0]))


def test_scoring_interaction_and_shared_seed():
    a, b, c, d = C["arms"][:4]
    delta = contrasts({k: dict(zip(C["arms"], [1, 3, 5, 10, 2]))[k.split(".")[0]] for k in C["keys"]})
    assert delta["interaction.R5"] == 3
    assert metrics([0, 0], np.array([0, 1])) == dict(acc=50.0, auc=50.0, nll=np.log(2.0))
    assert metrics([1, 0], np.ones(2))["auc"] is None
    assert wtl(np.array([-1, 1e-12, 2, -1]), "nll") == [2, 1, 1]
    x = np.arange(36.0).reshape(12, 3) ** 2
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    dist = np.mean([x[j, draw[j // 3]].mean(1) for j in range(12)], 0)
    assert np.array_equal(draw, DRAW)
    assert np.allclose(summarize(x, "acc", True)["ci"], np.quantile(dist, [0.025, 0.975]))
    assert verdict(summarize(np.full((12, 3), 0.5), "acc", True)) == "通过"


def test_pread_identity(tmp_path):
    p = tmp_path / "fixture"
    publish(p, b"".join(f"{j}\n".encode() for j in C["graph_classes"]))
    assert records(p, [1, 0], 2) == bytes([1, 0])
    for ids in ([0, 0], [2], [-1]):
        with pytest.raises(ValueError):
            records(p, ids, 2)


def test_synthetic_stage0_stage05_cpu_reference():
    rows = fixture(synthetic_ids(0))
    net = Model("D2W64", 1, rows).freeze()
    b, r0, _ = forward(net, rows)
    row = dict(
        ids=synthetic_ids(0),
        n=[len(x) for x, _, _ in rows],
        mean=b["m"],
        maximum=b["x"],
        std=b["d"],
        c0=b["m"],
        r0=r0,
    )
    y = np.arange(len(rows)) % 2
    state, _ = fit(b, y)
    ours = predict(b, r0, state)
    for stage, heads in [("stage0", [0, 1, 2, 3, 5]), ("stage05", [16])]:
        path = ROOT.parent / "GraphCPF-v9" / "frozen-readout" / stage / "linear.py"
        ref = {}
        exec(compile(get(path, PUBLIC[path]), str(path), "exec"), ref)
        z = ref["predict"](row, ref["fit"](row, y))
        for h in heads:
            assert np.array_equal(ours[f"R{h}"], z[h if stage == "stage0" else h - 13])


def test_stage_edge_order_and_attributes():
    e = np.array([[3, 0], [2, 1], [0, 3], [1, 2], [1, 1], [0, 3], [3, 0]])
    bond = np.array([2, 0, 2, 0, 1, 1, 1])
    expected = [[0, 0, 1, 1, 3, 3, 2], [3, 3, 1, 2, 0, 0, 1]]
    for ix in (np.arange(len(e)), np.arange(len(e))[::-1]):
        edges, attr = stage_edges(e[ix], bond[ix])
        assert edges.tolist() == expected
        assert attr.flatten().tolist() == [1, 2, 1, 0, 1, 2, 0]
        edges, attr = stage_edges(e[ix], None)
        assert edges.tolist() == expected and attr is None
    assert stage_edges(e[:0], None)[0].shape == (2, 0)


def test_snapshot_dispatcher_pin(monkeypatch):
    code = snapshot()
    assert "datasets/" + ID + "/plan.json" in code
    assert all((ROOT / k).resolve() == ROOT / k and (ROOT / k).is_relative_to(ROOT) for k in code)
    assert PUBLIC[ENTRY] == C["pins"]["scripts/experiment.py"] == digest(ENTRY)
    monkeypatch.setitem(PUBLIC, ENTRY, "0" * 64)
    with pytest.raises(ValueError, match="digest .*scripts/experiment.py"):
        snapshot()
