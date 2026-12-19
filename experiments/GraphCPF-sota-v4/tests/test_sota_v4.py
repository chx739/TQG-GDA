import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pipeline_v4 as p
from src import methods_v4 as m
from src import backbone_v4 as b
import numpy as np
import pytest


def test_probe_and_structure():
    g = dict(x=[1, 1, 0, 0], edges=[[0, 1, 2, 2, 3, 3], [1, 2, 0, 3, 2, 3]])
    values = m.summary(g)
    assert len(values) == 49 and values[0] == 4 / 6
    assert (
        values[1 + 4 * 7] == 0.75
        and values[1 + 4 * 8] == 0.25
        and values[1 + 4 * 9] == 0.5
    )
    a = dict(means=np.zeros((10, 3)), W=np.zeros((10, 3, 3)))
    c = dict(means=a["means"], W=np.tile(np.diag([0.0, 0.0, 1.0]), (10, 1, 1)))
    rng = np.random.default_rng(0)
    assert b.pairs(a, a, 10, rng) == (0.0, None)
    omega, (u, v) = b.pairs(a, c, 10, rng)
    assert np.isclose(omega, 1) and np.allclose((u * v).sum(1), 0)
    assert np.allclose((u * u).sum(1), 1)


def test_landlock(tmp_path):
    own, other, raw = [
        tmp_path / x for x in ("s0.npy", "s1.npy", "NCI1_graph_labels.txt")
    ]
    for path in (own, other, raw):
        path.write_bytes(b"private")
        path.chmod(0o600)

    def check():
        p.restrict_self([own], [], [other, raw], "test")
        assert own.read_bytes() == b"private"
        for path in (other, raw):
            with pytest.raises(PermissionError):
                path.read_bytes()

    p.join([p.child(check)])


def synthetic(raw, monkeypatch):
    ds = "PROTEINS"
    rng = np.random.default_rng(44)
    n = 80
    for d in range(4):
        np.save(raw / f"idx_{ds}_{d}.npy", np.arange(20 * d, 20 * d + 20))

    def save(key, vals):
        np.savetxt(raw / f"{ds}_{key}.txt", vals, fmt="%d", delimiter=",")

    save("graph_indicator", np.repeat(np.arange(1, n + 1), 4))
    save("node_labels", rng.integers(0, 3, n * 4))
    save("node_attributes", rng.integers(0, 10, n * 4))
    save("A", [(4 * i + j, 4 * i + j + 1) for i in range(n) for j in (1, 2, 3)])
    save("graph_labels", np.tile([1, 2], n // 2))
    monkeypatch.setattr(p, "INDEX", raw)
    monkeypatch.setitem(
        p.PINS,
        ds,
        {f.name: p.sha(f.read_bytes()) for f in raw.iterdir() if f != p.label(raw, ds)},
    )
    return ds


def test_end_to_end(tmp_path, monkeypatch, capfd):
    ds = synthetic(tmp_path, monkeypatch)
    monkeypatch.setattr(p, "schedule", lambda n: 1)
    w = tmp_path / "work"
    common = ["--dataset", ds, "--raw-dir", str(tmp_path), "--work-dir", str(w)]

    def cli(cmd, *extra):
        sys.argv = ["pipeline_v4.py", cmd, *common, *extra]
        p.main()

    def run(fn, *a):
        p.join([p.child(fn, *a)])

    run(cli, "preflight")
    run(cli, "prepare-sources")
    for s in p.DOM:
        assert p.shard(w, s).stat().st_mode & 0o777 == 0o600
    # Start the coordinator without pytest's existing autograd threads.
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from src import pipeline_v4 as p
import sys, json
w, raw = map(p.Path, sys.argv[1:3])
p.INDEX = raw
p.PINS["PROTEINS"] = json.loads(sys.argv[3])
p.DEADLINE=json.loads((raw/"work.preflight.json").read_bytes())["start"]+3300
p.schedule = lambda n: 1
p.run(w, "PROTEINS", raw, list(p.DOM), 4, None)
""",
            str(w),
            str(tmp_path),
            p.dump(p.PINS[ds]).decode(),
        ],
        check=True,
        cwd=p.SRC.parent,
    )

    def freeze():
        sys.argv = ["pipeline_v4.py", "freeze", "--work-dir", str(w)]
        p.main()

    run(freeze)
    # Synthetic peer receipts model the authenticated external exchange.
    freezes = ["--freezes"]
    for name in p.DATA:
        proof = p.receipt(w) / "blind" / f"{name}.json"
        if name != ds:
            obj = p.json.loads((w / "blind_manifest.json").read_bytes())
            obj["assets"]["snapshot"].update(dataset=name, pins=p.PINS[name])
            p.publish(proof, p.dump(obj))
        freezes.append(p.sha(proof.read_bytes()))
    with pytest.raises(ValueError):
        run(cli, "score", "--freezes", "a" * 64, "b" * 64, freezes[-1])
    peer = p.receipt(w) / "blind" / "NCI1.json"
    saved = peer.read_bytes()
    altered = p.json.loads(saved)
    altered["assets"]["snapshot"]["dependencies"]["numpy"] = "0"*64
    peer.write_bytes(p.dump(altered))
    with pytest.raises(ValueError):
        run(cli,"score",*freezes[:2],p.sha(peer.read_bytes()),freezes[-1])
    captured = capfd.readouterr()
    assert "campaign receipt" in captured.err
    peer.write_bytes(saved)
    run(cli, "score", *freezes)
    run(cli, "verify", *freezes)
    result = p.json.loads((w / "reports/results_aggregate.json").read_bytes())
    assert result["outputs"] == 120 and set(result["methods"]) == set(p.METHODS)
    for row in result["methods"].values():
        assert len(row["directions"]) == 12
        np.testing.assert_allclose(
            row["macro"], np.mean(list(row["seeds"].values()), axis=(0, 1))
        )
    bank = p.json.loads((p.source_dir(w, 0) / "bank.json").read_bytes())
    assert sorted(i for v in bank["plan"].values() for i in v["held"]) == list(
        range(20)
    )
    assert len(bank["plan"]) == 10

    # Serial replay of all five seeds must match the four-worker wave exactly.
    def serial():
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        assets = p.json.loads((p.receipt(w) / "prepare.json").read_bytes())
        graphs = p.read_cache(w, 0, assets)
        target = p.read_cache(w, 1, assets)
        y = np.load(p.shard(w, 0))

        def load(name):
            return p.checked(p.source_dir(w, 0) / name, bank["files"][name])

        for seed, pred, diag in b.deploy(
            (ds, 0), graphs, y, p.CONFIG[ds], "cpu", bank, target, 1, load
        ):
            unit = p.json.loads((p.pred_dir(w, 0, 1) / f"{seed}.json").read_bytes())
            assert p.dump(pred) == p.dump(unit["probabilities"])
            assert p.dump(diag) == p.dump(unit["diagnostics"])

    run(serial)
    for path in w.glob("predictions/*/*.json"):
        unit = p.json.loads(path.read_bytes())
        assert len(unit["probabilities"]) == 2
        assert all(np.isfinite(a).all() for a in unit["probabilities"].values())
        if unit["diagnostics"]["prior"]["reason"]:
            assert all(c["delta"] == 0 for c in unit["diagnostics"]["changes"].values())
    output = captured.out + capfd.readouterr().out
    assert "BLIND FREEZE " in output and "rescored=True units=60 outputs=120" in output
    assert len(list(w.glob("sources/*/*.npz"))) == 240
    assert len(list(w.glob("predictions/*/*.json"))) == 60
    for path in (
        w / "reports/REPORT.md",
        p.receipt(w) / "blind" / "NCI1.json",
        p.receipt(w) / "0" / "permit.json",
        w.with_name("work.preflight.json"),
        p.pred_dir(w, 0, 1) / "1.json",
        p.label(tmp_path, ds),
        p.source_dir(w, 2) / "oof-1-1.npz",
        w / "blind_manifest.json",
    ):
        saved = path.read_bytes()
        path.write_bytes(saved + b"x")
        with pytest.raises(ValueError):
            run(cli, "verify", *freezes)
        path.write_bytes(saved)
    # Even a forged matching score receipt cannot substitute for re-scoring.
    report = w / "reports/REPORT.md"
    report.write_bytes(b"forged")
    anchor = p.receipt(w) / "scoring/score.sha256"
    hashes = p.json.loads(anchor.read_bytes())
    hashes["hashes"][report.name] = p.sha(report.read_bytes())
    anchor.write_bytes(p.dump(hashes))
    with pytest.raises(ValueError):
        run(cli, "verify", *freezes)
    assert "rescore mismatch" in capfd.readouterr().err


def test_edge_embeddings_and_batched_probe():
    import torch
    import hashlib

    key = ("Mutagenicity", 2, "final", 4, 3, "probe-1")
    assert b.seed(*key) == int(
        hashlib.sha256(b"Mutagenicity/2/final/4/3/probe-1").hexdigest()[:8], 16
    )
    torch.set_num_threads(1)
    torch.manual_seed(43)
    net = b.Backbone(14, 3, False).eval().requires_grad_(False)
    graphs = [
        dict(
            x=np.arange(n), edges=np.array([[0, 1], [1, 0]]), edge_type=np.array([1, 1])
        )
        for n in (3, 4, 6)
    ]
    X, h, U = b.encode(net, graphs, [], "cpu")
    sizes = np.array([3, 4, 6])
    mu, P, L = b.whiten(h, sizes)
    z = (h - mu) @ P
    r = len(L.T)
    u, v = [np.tile(np.eye(r)[j], (3, 1)) for j in (0, 1)]
    perturbed = b.probe(net, graphs, [], "cpu", h, z, L, 0, (u, v))
    batch = b.batch(graphs, [], "cpu")
    assert np.array_equal(X, net.features(batch)[0].numpy())
    assert X.shape == (3, 384) and U.shape == (3, 5, 128)
    rms = np.maximum(1e-6, np.sqrt(np.mean(U**2, axis=(0, 2))))
    assert b.scaled(U, rms).shape == (3, 640)
    edge = net.edge(batch.edge_type)
    state = net.nodes(batch.x)
    means = []
    for layer in net.layers:
        state = b.block(layer, state, batch.edges, edge)
        pieces = np.split(state.numpy().astype(float), [3, 7])
        means.append([x.mean(0) for x in pieces])
    np.testing.assert_allclose(
        U,
        np.stack([*means, [x.std(0) for x in pieces], [x.max(0) for x in pieces]], 1),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        b.scaled(U, rms).reshape(U.shape), np.sqrt(0.6) * U / rms[None, :, None]
    )

    for j, cols in enumerate(([], [0], [1], [0, 1])):
        branch = torch.tensor(h - 0.5 * z[:, cols] @ L[:, cols].T, dtype=torch.float32)
        last = b.block(net.layers[2], branch, batch.edges, edge)
        reference = b.pool(last, batch.graph, batch.sizes).numpy()
        np.testing.assert_allclose(
            X[:, -128:] if j == 0 else perturbed[j - 1], reference, atol=2e-6
        )


def test_temperature_and_fusion():
    rng = np.random.default_rng(7)
    y = np.arange(40) % 2
    z = rng.normal(size=len(y)) + 0.4 * y
    z[:3] = [-1e-20, 0, 1e-20]
    a = m.temperature(z, y)
    assert np.array_equal(m.probability(a * z) >= 0.5, z >= 0)
    assert m.temperature(2 * y - 1, y) == 3
    assert m.temperature(1 - 2 * y, y) == 0.1
    assert abs(((m.expit(a * z) - y) * z).mean() + 0.01 * (a - 1)) < 1e-10
    raw = rng.normal(size=(40, 6))
    base, bu, M = m.design(raw, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(M[:, 0], 2 * raw[:, 1] - raw[:, 0])
    np.testing.assert_allclose(M[:, 1:].mean(0), 0, atol=1e-15)
    assert not m.design(raw, [1.0, 2.0, 3.0], True)[2][:, 1].any()
    folds = np.split(np.arange(len(y)), 5)
    sizes = np.tile([1, 1, 1, 1, 2, 2, 4, 4], 5)
    mass = m.size_weights(sizes, [10], folds, y)
    np.testing.assert_allclose(mass[:8:2], [0.625, 0.625, 1.1875, 1.5625])
    for f in folds:
        for c in (0, 1):
            assert mass[f[y[f] == c]].sum() == 4
    for cols in m.ACTIVE.values():
        x = M[:, cols]
        lam = np.full(len(cols), 0.3)
        fn = lambda a: m.fold_loss(a, base, bu, x, y, mass)
        grad = [
            (fn(lam + d)[0] - fn(lam - d)[0]) / 2e-6 for d in np.eye(len(lam)) * 1e-6
        ]
        np.testing.assert_allclose(fn(lam)[1], grad, atol=1e-9)
        w, errors = m.fusion(base, bu, M, y, folds, cols, mass, [])
        grads = [
            m.fold_loss(np.zeros(len(cols)), base[f], bu[f], x[f], y[f], mass[f])[1]
            for f in folds
        ]
        np.testing.assert_allclose(errors, np.std(grads, axis=0, ddof=1) / np.sqrt(5))
        assert all(0 <= v <= 1 for v in w)
    zero = np.zeros_like(base)
    for sign in (-1, 1):
        u = sign * (2 * y - 1)
        X = np.column_stack((u, np.zeros((len(y), 4))))
        w, _ = m.fusion(zero, u, X, y, folds, [0, 1, 2], mass, [])
        assert w == [float(sign == 1), 0.0, 0.0]
    np.testing.assert_array_equal(m.pool_logits(base, bu, M, [1, 0, 0, 0, 0]), bu)


def test_signed_ridge_and_operator():
    rng = np.random.default_rng(12)
    n, t = 30, 9
    x = rng.normal(size=(44, 384))
    w = rng.normal(size=385)
    F = rng.normal(size=(t, 128))
    y = np.arange(n) % 2
    offset = rng.normal(size=n)
    psi = x[:, -128:] - x[:n, -128:].mean(0)
    R = psi[:n]
    for probe in (None, F):
        I = F @ w[-129:-1]
        k = 0.7 / (0.01 + (I**2).mean()) if probe is not None else 0
        u = np.linalg.solve(
            R.T @ R / n + 0.1 * np.eye(128) + k * F.T @ F / t,
            R.T @ (y - m.expit(offset)) / n - 0.15 * k * F.T @ I / t,
        )
        np.testing.assert_allclose(
            m.ridge(x, w, probe, 0.7, offset, y),
            np.clip(psi @ u, -0.6, 0.6),
            atol=1e-12,
        )
    A = rng.normal(size=(44, 4, 4))
    W = A @ A.transpose(0, 2, 1)
    C = rng.normal(size=W.shape)
    assert m.operator_features(W[:, :1, :1], C[:, :1, :1], n, t).shape == (44, 0)
    WR, CR = W[:n].mean(0), C[:n].mean(0)
    WM, CM = [(a[:n].mean(0) + a[-t:].mean(0)) / 2 for a in (W, C)]
    tau = max(
        1e-5,
        0.1 * WR.trace() / 4,
        np.linalg.eigvalsh(WR)[-1] / 99,
        np.linalg.eigvalsh(WM)[-1] / 99,
    )
    B = W @ (
        np.linalg.solve(WM + tau * np.eye(4), CM)
        - np.linalg.solve(WR + tau * np.eye(4), CR)
    )

    def ref(mask):
        f, b = C[:, mask], B[:, mask]
        s = np.maximum(0.05, f[:n].std(0))
        return np.c_[
            (f - f[:n].mean(0)) / s, (b - b[:n].mean(0)) / np.maximum(s, b[:n].std(0))
        ] / np.sqrt(2 * mask.sum())

    diag = np.eye(4, dtype=bool)
    d = m.operator_features(W, C, n, t)
    np.testing.assert_allclose(d, np.c_[ref(diag), 0.5 * ref(~diag)], atol=1e-12)
    v = m.lr(d[:n], y, offset, [])
    assert np.linalg.norm(d[:n].T @ (m.expit(offset + d[:n] @ v) - y) + v) < 1e-5


def test_typed_motifs_and_answer():
    def graph(e):
        g = dict(x=[0, 1, 1], edges=[[0, 0, 1], [1, 1, 1]], edge_type=[e, e, 2])
        return dict(g, motifs=m.motifs(g))

    gs = [graph(e) for e in [0] * 6 + [1] * 6 + [2]]
    assert gs[0]["motifs"][1][(1, ((0, 0), (0, 0)))] == 1
    assert gs[0]["motifs"][2] != gs[6]["motifs"][2]
    for g in gs:
        g["summary"] = m.summary(g)
    model = m.fit_dictionary(gs[:12], 12)
    x = m.transform(gs, model)[:, len(model["keep"]) :]
    assert x.shape == (13, 4)
    np.testing.assert_allclose(x[:6], -x[6:12])
    assert m.dictionary(np.ones((10, 48)), 8).shape == (10, 0)
    y = np.arange(12) // 6
    p = np.linspace(0.1, 0.9, 12)
    R = x[:12]
    theta = np.linalg.solve(
        R.T @ np.diag(p * (1 - p)) @ R + 0.004 * 512 * np.eye(4), R.T @ (y - p)
    )
    np.testing.assert_allclose(x @ m.answer_weights(x, p, y), x @ theta, atol=1e-12)
    assert not m.answer_weights(x[:, :0], p, y).any()


def test_matched_prior_and_guards():
    folds = np.split(np.arange(100), 5)
    y = np.tile([0] * 16 + [1] * 4, 5)
    bias = np.repeat(np.arange(5) * 0.01, 20)
    src = 0.1 + 0.7 * y + bias
    target = np.linspace(0.62, 0.70, 80)[None, :] + np.arange(5)[:, None] * 0.01
    prior = m.bbse(src, target, y, folds)
    assert prior["reason"] is None and prior["agree"] == 5
    v = np.var(target.mean(0), ddof=1) / 80 + 0.003**2
    np.testing.assert_allclose(prior["q"], 0.2 + 0.42 / (0.7 + v / (0.4**2 * 0.7)))
    assert np.isclose(prior["v"], v)
    back = m.bbse(1 - src, 1 - target, 1 - y, folds)
    assert np.isclose(back["q"], 1 - prior["q"])
    assert m.shift(np.zeros(20), prior) > 0 and m.shift(np.ones(20), back) < 0
    assert m.shift(np.full(20, 5.0), prior) == 0
    assert m.bbse(src, src.reshape(5, 20), y, folds)["reason"] == "weak moment"
    assert m.bbse(src, target[:, :1], y, folds)["q"] is None
    assert m.bbse(1 - src, target, y, folds)["q"] is None
    conflict = target.copy()
    conflict[:2] = 0.20
    conflict[2:] = 0.80
    assert m.bbse(src, conflict, y, folds)["reason"] == "fold disagreement"
    veto = m.bbse(src, target - 0.28, y, folds)
    assert veto["reason"] == "no pooled reversal" and veto["q"] is None and veto["Q"] is not None
    z = np.array([-0.1] * 3 + [-0.2] * 3 + [0.1] * 4)
    delta = m.shift(z, prior)
    assert 0.1 <= delta < 0.2 and ((z + delta >= 0) != (z >= 0)).sum() == 3
    assert m.shift(z, veto) == 0
    with pytest.raises(ValueError):
        m.bbse(src, target, y, folds[:4] + [folds[0]])
    with pytest.raises(ValueError):
        m.bbse(src, target[:4], y, folds)
    with pytest.raises(ValueError, match="outer folds"):
        b.source_bank(("NCI1", 0), [], np.array([1, 0]), [0, 1], None, None, None, None)


def test_e6_head_replay_and_bias():
    rng = np.random.default_rng(23)
    X = rng.normal(size=(30, 384))
    y = np.arange(24) % 2
    scale, w = b.head(X[:24], y)
    assert scale == np.sqrt((X[:24] ** 2).mean())
    np.testing.assert_array_equal(w, m.lr(X[:24] / scale, y))
    members = [dict(x=X / scale, w=w, u=X, wu=w) for _ in range(6)]
    l, views = m.primitive(members, 24)
    np.testing.assert_array_equal(l[0], X[24:] / scale @ w[:-1] + w[-1])
    np.testing.assert_array_equal(views[:, 0], m.odds(m.expit(l).mean(0)))
    raw = np.column_stack((views, np.zeros((6, 3)), m.expit(l).mean(0)))
    weights = {k: [0.0] * len(cols) for k, cols in m.ACTIVE.items()}
    pred, diag = m.predict(
        raw, [0.3, 2.0, 1.0], weights, dict(q=None, pi=0.5, reason="veto")
    )

    for name in m.ACTIVE:
        np.testing.assert_array_equal(
            pred[name + "/fixed"], m.probability(0.3 * views[:, 0])
        )
        assert diag[name]["delta"] == 0
    small = rng.normal(size=(24, 5))
    status = []
    beta = m.lr(small, y, statuses=status)
    residual = m.expit(small @ beta[:-1] + beta[-1]) - y
    assert status[0]["status"] == 0
    assert abs(residual.sum()) < 1e-5
    assert np.linalg.norm(small.T @ residual + beta[:-1]) < 1e-5


def test_local_counts_and_training_only_scaling():
    g = dict(x=[0, 1, 2, 3], edges=[[0, 0, 1, 1, 1, 2], [1, 1, 2, 2, 0, 2]])
    nodes, one, two = m.local_counts(g)
    assert nodes == {(0, 1, 1): 1, (1, 2, 0): 1, (2, 1, 1): 1, (3, 0, 0): 1}
    assert one[(0, -1, 1)] == 2 and sum(one.values()) == 5
    assert two == {(0, -1, 1, -1, 2): 4}
    g["edge_type"] = [0, 1, 2, 2, 0, 0]
    assert m.local_counts(g)[2][(0, 1, 1, 2, 2)] == 2
    zero, one = (0, 0, 0), (1, 0, 0)
    graphs = [dict(local=[{key: 1}, {}, {}]) for key in [one] * 5 + [zero] * 5]
    statuses = []
    model = m.fit_local(graphs, np.arange(10) // 5, statuses)
    assert model["blocks"] == [[(zero, 5), (one, 5)], [], []]
    assert np.isclose(model["scales"][0], np.sqrt(0.5))
    assert model["scales"][1:] == [0.1, 0.1]
    target = [dict(local=[{zero: 1, (99, 0, 0): 3}, {}, {}])]
    np.testing.assert_array_equal(
        m.local_matrix(target, model["blocks"])[0], [[0.5, 0]]
    )
    assert m.local_logits(graphs, model)[0] < 0 < m.local_logits(graphs, model)[5]
    constant = m.fit_local(graphs[:1] * 10, np.arange(10) % 2, [])
    assert constant["beta"] is None and not m.local_logits(target, constant).any()


def test_presence_and_radius():
    from math import comb

    assert [m.radii(n) for n in (511, 512, 639, 640, 641)] == [2, 2, 2, 3, 3]
    for n in (1, 5, 50, 1000):
        c = np.arange(n + 1)
        for h in (1, 3, 21, n, n + 1):
            hit = m.presence(n, c, h)
            ref = [1 - comb(n - int(k), min(n, h)) / comb(n, min(n, h)) for k in c]
            np.testing.assert_allclose(hit, ref, atol=3e-12)
            assert hit[0] == 0 and hit[-1] == 1
    assert m.presence(100, 1, 10) < m.presence(10, 1, 10)


def test_prior_variance_damping_and_caps():
    y = np.tile([0] * 6 + [1] * 4, 5)
    folds = np.split(np.arange(50), 5)
    src = 0.3 + 0.2 * y + np.tile([-0.02, 0.02], 25)
    target = np.tile(np.linspace(0.44, 0.46, 40), (5, 1))
    prior = m.bbse(src, target, y, folds)
    assert prior["reason"] is None and prior["d_eff"] == 1 / 3
    Q = 0.4
    for row in prior["passes"]:
        v = (
            target[0].var(ddof=1) / 40
            + (1 - Q) ** 2 * 0.0004 / 25
            + Q**2 * 0.0004 / 15
            + 0.003**2
        )
        assert np.isclose(v, row["v"])
        Q = 0.4 + 0.07 * 3
    assert np.isclose(prior["q"], 0.4 + 0.21**3 / 0.16) and prior["q"] < 0.5
    assert m.shift(np.full(20, -2.0), prior) > 0
    strong = m.bbse(src, np.full_like(target, 0.95), y, folds)
    assert np.isclose(m.shift(np.full(10, -10.0), strong), np.log(3))
    balanced = np.arange(50) % 2
    assert (
        m.bbse(0.2 + 0.5 * balanced, target, balanced, folds)["reason"]
        == "weak moment"
    )
    insufficient = np.tile([0] * 9 + [1], 5)
    assert m.bbse(src, target, insufficient, folds)["reason"] == "insufficient counts"
    extreme = np.tile([0] * 198 + [1] * 2, 5)
    assert (
        m.bbse(0.2 + 0.5 * extreme, target, extreme, np.split(np.arange(1000), 5))["q"]
        is None
    )
    same = m.bbse(src, np.full_like(target, 0.25), y, folds)
    assert same["reason"] == "reinforces majority" and same["q"] is None
    for a in (np.zeros(50), np.full(50, 1e15)):
        raw = np.column_stack((a, m.odds(src), np.zeros((50, 4))))
        _, u, _ = m.design(raw, [1.0, 1.0, 1.0])
        assert np.isclose(m.bbse(m.expit(u), target, y, folds)["q"], prior["q"])


def test_solver_contract(monkeypatch):
    from types import SimpleNamespace

    def failed(fn, x, **kwargs):
        assert not x.any() and kwargs["jac"] and kwargs["method"] == "L-BFGS-B"
        assert kwargs["options"] == dict(
            maxiter=5000, maxfun=50000, maxls=50, ftol=1e-12, gtol=1e-6
        )
        return SimpleNamespace(success=False, status=1, nit=5000, message="limit")

    monkeypatch.setattr(m, "minimize", failed)
    with pytest.raises(ArithmeticError):
        m.optimum(None, np.ones(3))
    with pytest.raises(ArithmeticError):
        m.lr(np.ones((4, 640)), np.arange(4) % 2, statuses=[])


def test_shared_gradients_schedule_and_average(monkeypatch):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    gs = [dict(x=np.arange(n), edges=np.empty((2,0), int)) for n in (2,5)]
    data = b.batch(gs, [], "cpu")
    net = b.Backbone(5,0,False)
    y = torch.tensor([0,1])
    calls = []
    hook = net.head.register_forward_hook(lambda *args: calls.append(1))
    logits = net(data, 3.5)
    assert calls == [1]
    hook.remove()
    loss = sum(F.cross_entropy(z,y) for z in logits)/2
    grads = torch.autograd.grad(loss, tuple(net.parameters()))
    J = net.features(data)[0]
    reference = (F.cross_entropy(net.head(J),y) +
                 F.cross_entropy(net.head(J*torch.sqrt(3.5/data.sizes.float())[:,None]),y))/2
    for g,h in zip(grads,torch.autograd.grad(reference, tuple(net.parameters()))):
        torch.testing.assert_close(g,h,atol=2e-6,rtol=1e-4)
    original = torch.optim.AdamW.step
    rates, states = [], []
    def record(opt):
        original(opt)
        rates.append(opt.param_groups[0]["lr"])
        states.append(opt.param_groups[0]["params"][0].detach().clone())
    monkeypatch.setattr(torch.optim.AdamW,"step",record)
    for n,E,count in ((499,60,12),(500,180,36)):
        rates.clear()
        states.clear()
        assert p.schedule(n) == E
        avg,_ = b.train(gs,y.numpy(),(5,0,False),"cpu",E,42)
        assert avg.average_count == count
        expected = torch.zeros_like(states[0])
        for state in states[-count:]:
            expected.add_(state)
        assert torch.equal(avg.nodes.weight,expected/count)
        np.testing.assert_allclose(rates,5e-5+.00095*(1+np.cos(np.pi*np.maximum(0,2*np.arange(1,E+1)/E-1)))/2)


def test_cap_replay_and_raw_difference(monkeypatch):
    gs = [dict(x=np.zeros(n,int)) for n in (2,4,16)]
    J = np.arange(3*384,dtype=float).reshape(3,-1)
    h = np.zeros((22,128))
    U = np.ones((3,5,128))
    net = b.Backbone(1,0,False)
    data = {"net."+k:v.numpy() for k,v in net.state_dict().items()}
    data.update(stats=[], cap=4, mu=np.zeros(128), P=np.zeros((128,2)), scale=2.,
                offset=np.zeros(2), rms=np.ones(5), L=None, w=None, wu=None,
                W=np.zeros((2,2,2)), C=np.zeros((2,2,2)), x=np.zeros((2,384)),
                u=np.zeros((2,640)))
    monkeypatch.setattr(b,"encode",lambda *args:(J,h,U))
    monkeypatch.setattr(b,"pairs",lambda *args:(1., True))
    monkeypatch.setattr(b,"probe",lambda *args:(2.,4.,1.))
    for g in gs:
        g["edges"] = np.empty((2,0),int)
    out=b.replay((1,0,False),"cpu",("NCI1",0,"final",1,2),data,gs,1)
    factor=np.array([1.,1.,.5])[:,None]
    np.testing.assert_array_equal(out["x"][2:],factor*J/2)
    np.testing.assert_array_equal(out["D"],factor*(J[:,-128:]-5)/.5)
    np.testing.assert_array_equal(out["u"][2:],b.scaled(U,np.ones(5)))


def test_tail_priority_and_scaling():
    rng = np.random.default_rng(821)
    gs = [dict(x=range(300+i),summary=np.zeros(49),motifs=[{},{},{}]) for i in range(30)]
    for key in range(260):
        rows = rng.choice(30,6,replace=False) if key != 128 else first
        if key == 0:
            first = rows
        for i in rows:
            gs[i]["motifs"][2][key] = 1
    model = m.fit_dictionary(gs,640)
    assert model["cap"] == 329
    assert [k for k,_ in model["blocks"][2]] == list(range(256))
    assert model["core"] == 256 and model["extension"] == 254
    assert 256 not in model["idx"] and 257 not in model["idx"]
    raw = m.motif_raw(gs,model["blocks"],329)[:,model["idx"]]
    ref = np.clip((raw-raw.mean(0))/np.maximum(.1,raw.std(0)),-4,4)/16
    ref[:,256:] /= 2
    np.testing.assert_allclose(m.transform(gs,model),ref)
    assert m.fit_dictionary(gs,639)["idx"] == []


def test_policy_branches_and_corroboration():
    folds=np.split(np.arange(100),5)
    def estimate(rate, means, c0=.3,d=.2):
        y=np.tile([1]*rate+[0]*(20-rate),5)
        return m.bbse(c0+d*y,np.repeat(np.asarray(means)[:,None],20,axis=1),y,folds)
    balanced=estimate(10,[.45]*5)
    assert balanced["q"] == balanced["Q"] and balanced["F"] == .1
    assert m.action(np.full(10,-.1),balanced)["reason"] == "uncorroborated"
    assert m.shift(np.full(10,.1),balanced)>0
    assert estimate(10,[.48]*4+[.39])["reason"] == "balanced disagreement"
    assert estimate(4,[.39]*5)["reason"] == "no pooled reversal"
    assert estimate(4,[.46]*3+[.43]*2)["reason"] == "insufficient reversals"
    assert estimate(4,[.43]*3+[.61]*2)["q"] == .98
    endpoint=estimate(4,[.43]*3+[.60]*2)
    assert endpoint["endpoint"] and endpoint["agree"] == 2 and endpoint["F"] == .5
    expected = .2+(endpoint["m"]-np.sqrt(endpoint["v"]))/endpoint["d_r"]
    assert np.isclose(endpoint["q"],expected)
    assert m.shift(np.full(20,-.05),endpoint)==0
    assert m.shift(np.full(20,.05),endpoint)>0
    ordinary=estimate(4,[.65]*5,.1,.7)
    for z in (-.05,.05):
        change=m.action(np.full(20,z),ordinary)
        eps=1.5*np.sqrt(ordinary["v"])/ordinary["d_eff"] if z>0 else 0
        assert change["q_stop"] == ordinary["q"]+eps
    for invalid in (np.nan,np.inf):
        with pytest.raises(ValueError):
            estimate(4,[invalid]*5)


def test_clock_propagation(monkeypatch):
    import time,signal
    monkeypatch.setattr(p,"DEADLINE",time.time()+3300)
    def check():
        assert 3290 < signal.getitimer(signal.ITIMER_REAL)[0] <= 3300
    p.join([p.child(check)])
    monkeypatch.setattr(p,"DEADLINE",time.time()-1)
    with pytest.raises(TimeoutError):
        p.arm()
