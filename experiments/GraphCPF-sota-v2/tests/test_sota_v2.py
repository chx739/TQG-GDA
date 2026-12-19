import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pipeline_v2 as p
from src import methods_v2 as m
from src import backbone_v2 as b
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
    w = tmp_path / "work"
    common = ["--dataset", ds, "--raw-dir", str(tmp_path), "--work-dir", str(w)]

    def cli(cmd, *extra):
        sys.argv = ["pipeline_v2.py", cmd, *common, *extra]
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
from src import pipeline_v2 as p
import sys, json
w, raw = map(p.Path, sys.argv[1:3])
p.INDEX = raw
p.PINS["PROTEINS"] = json.loads(sys.argv[3])
p.DEADLINE=json.loads((raw/"work.preflight.json").read_bytes())["start"]+5400
p.run(w, "PROTEINS", raw, list(p.DOM), 4, None, 1)
""",
            str(w),
            str(tmp_path),
            p.dump(p.PINS[ds]).decode(),
        ],
        check=True,
        cwd=p.SRC.parent,
    )

    def freeze():
        sys.argv = ["pipeline_v2.py", "freeze", "--work-dir", str(w)]
        p.main()

    run(freeze)
    freezes = [
        "--freezes",
        "a" * 64,
        "b" * 64,
        p.sha((w / "blind_manifest.json").read_bytes()),
    ]
    run(cli, "score", *freezes)
    run(cli, "verify", *freezes)
    result = p.json.loads((w / "reports/results_aggregate.json").read_bytes())
    assert result["outputs"] == 360 and set(result["methods"]) == set(p.METHODS)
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
    for path in w.glob("predictions/*/*.json"):
        unit = p.json.loads(path.read_bytes())
        assert len(unit["probabilities"]) == 6
        assert all(np.isfinite(a).all() for a in unit["probabilities"].values())
        assert unit["diagnostics"]["prior"]["alpha"] == 0
        assert np.array_equal(
            np.array(unit["probabilities"][m.BASE + "/fixed"]) >= 0.5,
            np.array(unit["probabilities"][m.TWO + "/fixed"]) >= 0.5,
        )
    output = capfd.readouterr().out
    assert "BLIND FREEZE " in output and "rescored=True units=60 outputs=360" in output
    assert len(list(w.glob("sources/*/*.npz"))) == 160
    assert len(list(w.glob("predictions/*/*.json"))) == 60
    for path in (
        w / "reports/REPORT.md",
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
    raw = np.tile([1.0, 2.0, 3.0, 4.0, -5.0, 0.9], (10, 1))
    assert np.allclose(m.design(raw, [1.0, 1.0])[1], 0)
    M = rng.normal(size=(len(y), 4))
    folds = np.split(np.arange(len(y)), 5)
    cols = m.ACTIVE[m.STACK]
    w = np.array(m.fusion(z, M, y, folds, cols, []))

    def loss(w):
        l = z + M[:, cols] @ w
        pairs = [
            np.mean(
                [np.logaddexp(0, l[k] - l[i]) for i in f if y[i] for k in f if not y[k]]
            )
            for f in folds
        ]
        return (
            np.logaddexp(0, (1 - 2 * y) * l).mean()
            + 0.25 * np.mean(pairs)
            + 0.01 * np.sum((w - [0.30, 0.65, 0.65]) ** 2)
        )

    for step in np.vstack((np.eye(3), -np.eye(3))):
        assert loss(np.clip(w + 0.0001 * step, 0, [0.5, 1, 1])) >= loss(w) - 1e-9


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
    x = m.motif_matrix(gs, 12)
    assert x.shape == (13, 4)
    np.testing.assert_allclose(x[:6], -x[6:12])
    assert m.dictionary(np.ones((10, 48)), 8).shape == (10, 0)
    y = np.arange(12) // 6
    p = np.linspace(0.1, 0.9, 12)
    R = x[:12]
    theta = np.linalg.solve(
        R.T @ np.diag(p * (1 - p)) @ R + 0.004 * 12 * np.eye(4), R.T @ (y - p)
    )
    np.testing.assert_allclose(m.answer(x, p, y), x @ theta, atol=1e-12)
    assert not m.answer(x[:, :0], p, y).any()


def test_matched_prior_and_guards():
    folds = np.split(np.arange(100), 5)
    y = np.tile([0] * 16 + [1] * 4, 5)
    bias = np.repeat(np.arange(5) * 0.01, 20)
    src = np.tile((0.1 + 0.7 * y + bias)[:, None], (1, 2))
    target = np.repeat(
        (np.linspace(0.62, 0.70, 80)[None, :] + np.arange(5)[:, None] * 0.01)[
            :, :, None
        ],
        2,
        axis=2,
    )
    prior = m.bbse(src, target, y, folds)
    assert prior["alpha"] == 1 and prior["agree"] == 5
    v = np.var(target.mean(0)[:, 0], ddof=1) / 80 + 0.003**2
    np.testing.assert_allclose(
        prior["q"], 0.2 + 0.7 * (0.66 - 0.24) / v / (0.7**2 / v + 1 / 0.4**2)
    )
    assert np.isclose(prior["views"]["A"]["v"], v)
    back = m.bbse(1 - src, 1 - target, 1 - y, folds)
    assert np.isclose(back["q"], 1 - prior["q"])
    assert m.shift(np.zeros(20), prior) > 0 and m.shift(np.ones(20), back) < 0
    assert m.shift(np.full(20, 5.0), prior) == 0
    assert m.bbse(src, src.reshape(5, 20, 2), y, folds)["alpha"] == 0
    assert m.bbse(src, target[:, :1], y, folds)["q"] is None
    assert m.bbse(1 - src, target, y, folds)["q"] is None
    balanced = np.arange(100) % 2
    assert (
        m.bbse(
            np.tile((0.1 + 0.7 * balanced)[:, None], (1, 2)), target, balanced, folds
        )["reason"]
        == "balanced"
    )
    one = src.copy()
    one[:, 1] = 0.3
    assert m.bbse(one, target, y, folds)["alpha"] == 0.65
    conflict = target.copy()
    conflict[:, :, 1] = 0.15
    assert m.bbse(src, conflict, y, folds)["reason"] == "contradictory views"
    conflict = target.copy()
    conflict[:2] = 0.20
    conflict[2:] = 0.80
    assert m.bbse(src, conflict, y, folds)["reason"] == "fold disagreement"
    z = np.array([-0.1] * 3 + [-0.2] * 3 + [0.1] * 4)
    delta = m.shift(z, prior)
    assert 0.1 <= delta < 0.2 and ((z + delta >= 0) != (z >= 0)).sum() == 3
    assert m.shift(z, dict(prior, alpha=0)) == 0
    with pytest.raises(ValueError, match="outer folds"):
        b.source_bank(("NCI1", 0), [], np.array([1, 0]), [0, 1], None, None, None, None)


def test_e4_head_replay_and_bias():
    rng = np.random.default_rng(23)
    X = rng.normal(size=(30, 384))
    y = np.arange(24) % 2
    scale, w = b.head(X[:24], y)
    assert scale == np.sqrt((X[:24] ** 2).mean())
    np.testing.assert_array_equal(w, m.lr(X[:24] / scale, y))
    members = [dict(x=X / scale, w=w, u=X, wu=w) for _ in range(4)]
    l, views = m.primitive(members, 24)
    np.testing.assert_array_equal(l[0], X[24:] / scale @ w[:-1] + w[-1])
    np.testing.assert_array_equal(views[:, 0], m.odds(m.expit(l).mean(0)))
    raw = np.column_stack((views, np.zeros((6, 3)), m.expit(l).mean(0)))
    weights = {k: [0.0] * len(cols) for k, cols in m.ACTIVE.items()}
    pred, diag = m.predict(raw, [0.3, 2.0], weights, dict(q=None, pi=0.5, alpha=0))
    np.testing.assert_array_equal(pred[m.BASE + "/fixed"], raw[:, -1])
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
