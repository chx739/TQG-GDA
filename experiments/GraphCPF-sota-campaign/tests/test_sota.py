import os
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pipeline_sota as p
from src import methods_sota as m
from src import backbone_bank as b
import numpy as np
import pytest


def test_systems():
    rng = np.random.default_rng(74)
    N, n, t, r = 60, 36, 16, 5
    y = np.arange(n) % 2
    graphs = [dict(x=np.zeros(i % 8 + 2), summary=rng.normal(size=49)) for i in range(N)]
    members = []
    for _ in range(4):
        a = rng.normal(size=(N, r, r))
        a[:, :, 0] *= 500
        W = a @ a.transpose(0, 2, 1)
        C = rng.normal(size=W.shape)
        _, R, M = m.operators(W, C, n, t, 0.03)
        assert max(np.linalg.cond(R), np.linalg.cond(M)) <= 100 + 1e-9
        members.append(
            dict(
                x=rng.normal(size=(N, 384)),
                w=rng.normal(size=385) / 20,
                offset=rng.normal(size=n),
                W=W,
                C=C,
                D=rng.normal(size=(t, 128)),
                omega=0.7,
            )
        )
    logits = m.branches(members, graphs, y, t, m.ROWS)
    assert {key[0] for key in logits} == set(m.ROWS) and len(m.ROWS) == 6
    for key, z in logits.items():
        pred = m.calibration(key, z[:-t], np.arange(N - n - t) % 2)(z[-t:])
        assert pred.shape == (t,) and np.isfinite(pred).all()
    B = np.column_stack((np.ones(N), rng.normal(size=(N, 2))))
    H = rng.uniform(0.01, 0.25, n)
    A = m.orthogonal(rng.normal(size=(N, 40)), B, H, n)
    assert np.max(abs(B[:n].T @ (H[:, None] * A[:n]))) < 1e-10


def test_guards():
    p0 = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    q = np.array([0.6, 0.7])
    assert m.shift(p0, y, q, 0.55) > 0
    assert m.shift(p0, 1 - y, q, 0.55) == m.shift(p0, y, q[:1], 0.55) == 0
    assert m.shift(p0[1:], y[1:], q, 0.55) == m.shift(p0, y, q, 0) == 0
    assert m.platt(p0, y * 0) == (1.0, 0.0)
    assert (
        m.choose(
            {0: (0.5, 0.5, 0.5), 1: (0.6, 0.52, 0.5), 2: (0.6, 0.49, 0.49), 3: (0.501, 0.4, 0.5)}
        )
        == 0
    )
    assert m.choose({0: (0.5, 0.5, 0.5), 1: (0.502, 0.51, 0.495), 2: (0.502, 0.51, 0.495)}) == 1
    assert m.dictionary(np.ones((6, 48)), 4).shape == (6, 0)


def test_probe_and_structure():
    g = dict(x=[1, 1, 0, 0], edges=[[0, 1, 2, 2, 3, 3], [1, 2, 0, 3, 2, 3]])
    values = m.summary(g)
    assert len(values) == 49 and values[0] == 4 / 6
    assert values[1 + 4 * 7] == 0.75 and values[1 + 4 * 8] == 0.25 and values[1 + 4 * 9] == 0.5
    a = dict(means=np.zeros((10, 3)), W=np.zeros((10, 3, 3)))
    c = dict(means=a["means"], W=np.tile(np.diag([0.0, 0.0, 1.0]), (10, 1, 1)))
    rng = np.random.default_rng(0)
    assert b.pairs(a, a, 10, rng) == (0.0, None)
    omega, (u, v) = b.pairs(a, c, 10, rng)
    assert np.isclose(omega, 1) and np.allclose((u * v).sum(1), 0)
    assert np.allclose((u * u).sum(1), 1)


def test_landlock(tmp_path):
    own, other, raw = [tmp_path / x for x in ("s0.npy", "s1.npy", "NCI1_graph_labels.txt")]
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
        p.PINS, ds, {f.name: p.sha(f.read_bytes()) for f in raw.iterdir() if f != p.label(raw, ds)}
    )
    return ds


def test_end_to_end(tmp_path, monkeypatch, capfd):
    ds = synthetic(tmp_path, monkeypatch)
    w = tmp_path / "work"
    args = (w, ds, tmp_path)

    def run(fn, *a):
        p.join([p.child(fn, *a)])

    run(p.prepare, *args)
    for s in p.DOM:
        assert p.shard(w, s).stat().st_mode & 0o777 == 0o600
    # Start the coordinator without pytest's existing autograd threads.
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from src import pipeline_sota as p
import sys, json
w, raw = map(p.Path, sys.argv[1:3])
p.INDEX = raw
p.PINS["PROTEINS"] = json.loads(sys.argv[3])
p.run(w, "PROTEINS", raw, list(p.DOM), 4, None, 1)
""",
            str(w),
            str(tmp_path),
            p.dump(p.PINS[ds]).decode(),
        ],
        check=True,
        cwd=p.SRC.parent,
    )
    run(p.freeze, w)
    run(p.score, *args, False)
    run(p.score, *args, True)
    output = capfd.readouterr().out
    assert "BLIND FREEZE " in output and "rescored=True units=60 outputs=720" in output
    assert len(list(w.glob("sources/*/*.npz"))) == 192
    assert len(list(w.glob("predictions/*/*.json"))) == 60
    for path in (
        w / "reports/REPORT.md",
        p.pred_dir(w, 0, 1) / "1.json",
        p.label(tmp_path, ds),
        w / "blind_manifest.json",
    ):
        saved = path.read_bytes()
        path.write_bytes(saved + b"x")
        with pytest.raises(ValueError):
            p.score(*args, True)
        path.write_bytes(saved)
    # Even a forged matching score receipt cannot substitute for re-scoring.
    report = w / "reports/REPORT.md"
    report.write_bytes(b"forged")
    anchor = p.receipt(w) / "score.sha256"
    hashes = p.json.loads(anchor.read_bytes())
    hashes[report.name] = p.sha(report.read_bytes())
    anchor.write_bytes(p.dump(hashes))
    with pytest.raises(ValueError, match="rescore mismatch"):
        p.score(*args, True)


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
        dict(x=np.arange(n), edges=np.array([[0, 1], [1, 0]]), edge_type=np.array([1, 1]))
        for n in (3, 4, 6)
    ]
    X, h = b.encode(net, graphs, [], "cpu")
    sizes = np.array([3, 4, 6])
    mu, P, L = b.whiten(h, sizes)
    z = (h - mu) @ P
    r = len(L.T)
    u, v = [np.tile(np.eye(r)[j], (3, 1)) for j in (0, 1)]
    perturbed = b.probe(net, graphs, [], "cpu", h, z, L, 0, (u, v))
    batch = b.batch(graphs, [], "cpu")
    edge = net.edge(batch.edge_type)
    for j, cols in enumerate(([], [0], [1], [0, 1])):
        branch = torch.tensor(h - 0.5 * z[:, cols] @ L[:, cols].T, dtype=torch.float32)
        last = b.block(net.layers[2], branch, batch.edges, edge)
        reference = b.pool(last, batch.graph, batch.sizes).numpy()
        np.testing.assert_allclose(
            X[:, -128:] if j == 0 else perturbed[j - 1], reference, atol=2e-6
        )
