import os
import sys
import subprocess
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pipeline_v15 as p
import numpy as np
import pytest
import torch
from src import model_v15 as m

torch.set_num_threads(1)


def geometry():
    torch.manual_seed(36)
    source = [torch.randn(5 + i % 3, 128) for i in range(80)]
    c = m.coordinates(source)
    target = [h + (i % 2 * 2 - 1) * 8 * c.L[:, 0].float() for i, h in enumerate(source)]
    s = m.shift(c, source, target)
    assert 0 < s.omega <= 1 and 0 < s.beta <= .75
    return c, s


def test_zero_on_four_branches():
    c, s = geometry()
    ref = m.Upper().eval().requires_grad_(False)
    student = deepcopy(ref).requires_grad_(True)
    student.q = m.Quadratic(c)
    assert student.q.packed.numel() == 17408
    graphs = [dict(x=np.zeros(3, dtype=int), edges=np.array([[0, 1], [1, 0]]))] * 5
    b = m.batch(graphs, range(5), "cpu")
    edge = torch.randn(10, 128)
    branches = m.stencil(torch.randn(15, 128), b, c, s)
    assert len(branches) == 4
    for h in branches:
        assert torch.equal(student(h, b, edge), ref(h, b, edge))
    torch.testing.assert_close(branches[0] - branches[1], branches[2] - branches[3])
    with torch.no_grad():
        student.q.packed.normal_(std=.01)
    val = m.response(student, branches, b, edge)
    val.sum().backward()
    assert student.q.packed.grad.abs().sum() > 0


def test_packed_commutator():
    c, s = geometry()
    q = m.Quadratic(c, torch.double)
    with torch.no_grad():
        q.packed.normal_()
    Q = q.matrices()
    comm = sum(w * (D @ Q - Q @ D).square().sum() for D, w in zip(s.D, s.weights))
    expected = ((1 - s.beta) * Q.square().sum() +
                s.beta * q.packed.shape[1] * comm / (len(c.P) * s.energy))
    torch.testing.assert_close(q.penalty(s), expected, atol=1e-9, rtol=1e-12)
    h = torch.randn(7, 128, dtype=torch.double)
    z = c.project(h)
    direct = torch.einsum("ni,kij,nj->nk", z, Q, z) - (Q * c.C0).sum((1, 2))
    torch.testing.assert_close(q(h), h + .5 * torch.tanh(direct / 2**.5))


def test_degenerate_and_balanced():
    h = [torch.zeros(1, 128), torch.ones(5, 128)]
    c = m.coordinates(h)
    assert len(c.P) == 1 and torch.all(c.mu == .5)
    assert m.shift(c, h, h).pi is None
    h = [torch.randn(4, 128) for _ in range(6)]
    c = m.coordinates(h)
    assert m.shift(c, h, h).omega == 0
    assert m.shift(c, h, h[:1]).beta == 0
    assert [len(x) for x in m.target_schedule(2, 7, np.random.default_rng(0))] == [1]*7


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
    n = 24
    for d in range(4):
        np.save(raw / f"idx_{ds}_{d}.npy", np.arange(6*d, 6*d+6))
    def save(key, vals):
        np.savetxt(raw / f"{ds}_{key}.txt", vals, fmt="%d", delimiter=",")
    save("graph_indicator", np.repeat(np.arange(1, n+1), 4))
    save("node_labels", rng.integers(0, 3, n*4))
    save("node_attributes", rng.integers(0, 10, n*4))
    save("A", [(4*i+j, 4*i+j+1) for i in range(n) for j in (1, 2, 3)])
    save("graph_labels", np.tile([1, 2], n//2))
    monkeypatch.setattr(p, "INDEX", raw)
    monkeypatch.setitem(p.PINS, ds, {f.name: p.sha(f.read_bytes()) for f in raw.iterdir()
                                     if f != p.label(raw, ds)})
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
    subprocess.run([sys.executable, "-B", "-c", """
from src import pipeline_v15 as p
import sys, json
w, raw = map(p.Path, sys.argv[1:3])
p.INDEX = raw
p.PINS["PROTEINS"] = json.loads(sys.argv[3])
p.adapt(w, "PROTEINS", raw, list(p.DOM), list(p.SEEDS), 2, None, (1, 1))
""", str(w), str(tmp_path), p.dump(p.PINS[ds]).decode()], check=True, cwd=p.SRC.parent)
    run(p.freeze, w)
    run(p.score, *args, False)
    run(p.score, *args, True)
    output = capfd.readouterr().out
    assert "BLIND FREEZE " in output and "units=60 rescored=True" in output
    assert len(list(w.glob("sources/*/stage_a.pt"))) == 20
    assert len(list(w.glob("predictions/*/*.json"))) == 60
    for path in (w / "reports/REPORT.md", p.pred_dir(w, 0, 0) / "1.json",
                 p.label(tmp_path, ds), w / "blind_manifest.json"):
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
