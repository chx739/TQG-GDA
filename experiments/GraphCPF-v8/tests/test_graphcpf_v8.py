"""Never open real classes. CUDA tests require explicit resource scheduling."""

import os, json, subprocess, sys
from types import SimpleNamespace as NS
from pathlib import Path
import pytest
from common import ROOT, P, KEYS, ARMS, DIRS, np, torch, digest, read, publish, sha, encode, snapshot
from geometry import canonical_edges, EdgeAttributes, allocate, svec
from transport import EdgeRows, match
from transfer import packed, centered, signature_scale, neighbors, select, omega, context, coverage, features
from model import objective, fit, groups, evidence, bounded, shifted, expit
from ledger import summarize, wtl, metrics, score_unit, relations, buckets
from workflow import validate_dir, check_pins, validate
from isolation import gpu_gate, inventory, ResidualUtilization


def command(*args, workers=1, fail=False):
    proc = subprocess.run(
        ["bash", "scripts/run.sh", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "V8_LP": str(workers)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if (proc.returncode != 0) != fail:
        pytest.fail(proc.stdout[-5000:])
    if fail:
        assert "LABEL GATE PASSED" not in proc.stdout
    return proc.stdout


def test_assets_preflight():
    log = command("preflight")
    result = json.loads(next(x[10:] for x in log.splitlines() if x.startswith("PREFLIGHT ")))
    assert result["inputs"] == 8 and result["sources"] == 12 and result["networks"] == 36
    assert result["snapshot"] == sha(encode(snapshot())) and result["probes"]["denied"] >= 1
    assert sum(r["n"] for r in result["audit"]) == 39033
    print(result["opportunity"])
    assert all(r["errors"]["C"]["absolute"] < 1e-12 for r in result["audit"])
    print(result["snapshot"], result["probes"])


def test_wrong_key_missing_drift_and_atomic(tmp_path):
    p = tmp_path / "obj"
    d = publish(p, b"payload")
    with pytest.raises(ValueError):
        publish(p, b"bad")
    with pytest.raises(FileNotFoundError):
        check_pins({tmp_path / "missing": d})
    with pytest.raises(ValueError):
        check_pins({p: "0" * 64})
    with pytest.raises(ValueError):
        validate_dir(ROOT)
    with pytest.raises(ValueError):
        validate(dict(unit="wrong"), "0-M0-M1", [], [])
    assert digest(p) == d and p.stat().st_mode & 0o777 == 0o600
    for idx in [[1, 1], [3, 0], [0, -1]]:
        with pytest.raises(ValueError):
            packed(dict(shape=[1, 2], indptr=[0, 2], indices=idx, data=[1, 1]), (1, 2), False)
    with pytest.raises(ValueError):
        packed(dict(shape=[1, 1], indptr=[0, 1], indices=[0], data=[1]), (1, 1), True)


def test_all_sources_reject_substituted_graphs_before_label_read(tmp_path):
    subprocess.run([sys.executable, "-B", "tests/roster_case.py", str(tmp_path)], cwd=ROOT, check=True)


def test_gpu_selection(monkeypatch):
    rows = [r + ["10", "24576", "0"] for r in P["devices"]]
    monkeypatch.setenv("V8_GPUS", "3")
    assert gpu_gate(rows, rows[1][2]) == [rows[3][2]]
    with pytest.raises(ValueError):
        gpu_gate(rows, rows[3][2])
    monkeypatch.setenv("V8_GPUS", "2")
    with pytest.raises(ValueError):
        gpu_gate(rows, "")


@pytest.mark.parametrize(
    "case,waits",
    [
        ("idle", 0),
        ("preflight", 0),
        ("settles", 2),
        ("last", 10),
        ("timeout", 10),
        ("new_process", 1),
        ("memory", 1),
        ("identity", 1),
        ("query_failure", 1),
        ("malformed", 1),
        ("busy_other_selected", 0),
    ],
)
def test_inventory_resamples_both_queries(monkeypatch, case, waits):
    monkeypatch.setenv("V8_GPUS", "0,3")
    calls = []
    delays = []

    def sample(cmd, text):
        n, process = divmod(len(calls), 2)
        assert text and cmd[1].startswith("--query-compute-apps=" if process else "--query-gpu=")
        calls.append(cmd)
        if process:
            if case == "query_failure" and n == 1:
                raise subprocess.CalledProcessError(1, cmd)
            if case == "malformed" and n == 1:
                return "invalid"
            busy = case == "busy_other_selected" or (case == "new_process" and n == 1)
            return P["devices"][3 if busy else 1][2] + ", 123, python"
        rows = [r + ["10", "24576", "0"] for r in P["devices"]]
        if case != "idle" and not (case in ("settles", "last") and n == waits):
            rows[0][6] = "6"
        if case == "memory" and n == 1:
            rows[3][4] = "512"
        if case == "identity" and n == 1:
            rows[3][1] = "changed"
        return "\n".join(", ".join(r) for r in rows)

    monkeypatch.setattr("isolation.subprocess.check_output", sample)
    monkeypatch.setattr("isolation.sleep", delays.append)
    if case in ("idle", "settles", "last", "preflight"):
        assert inventory(case != "preflight") == [P["devices"][j][2] for j in (0, 3)]
    else:
        exc = {"timeout": ResidualUtilization, "query_failure": subprocess.CalledProcessError}.get(
            case, ValueError
        )
        with pytest.raises(exc):
            inventory()
    assert delays == [1] * waits and len(calls) == 2 * (waits + 1)


def test_svec_and_edges():
    x = torch.randn(2, 16, 16, dtype=torch.float64)
    x = x + x.transpose(1, 2)
    z = svec(x)
    assert z.shape == (2, 136) and abs(z[0] @ z[1] - (x[0] * x[1]).sum()) < 1e-10
    edge = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    a = torch.zeros(4, 1, dtype=torch.long)
    assert len(canonical_edges(edge, EdgeAttributes(a))) == 2
    a[0] = 1
    with pytest.raises(ValueError):
        canonical_edges(edge, EdgeAttributes(a))
    phi = -np.ones((2, 136))
    rho, p, e = allocate(phi, np.ones_like(phi))
    assert (p == -1).all() and e <= 1e-10 and np.array_equal(*rho) and rho.sum() == -272
    assert not allocate(phi[:0], phi)[1].any()


def test_block_capacity_reverse_zero():
    x = np.arange(96, dtype=float).reshape(3, 2, 16)
    a = EdgeRows(x, (((0,), (1,)),) * 3, ((0,), (1,), (2,)))
    b = EdgeRows(x[:2, ::-1], (((1,), (0,)),) * 2, ((0,), (1,)))
    c = EdgeRows(x, a.endpoint, ((3,),) * 3)
    empty = EdgeRows(x[:0], (), ())
    for scale in (1e-8, 1.0, 1e12):
        q = match(a, b, scale)
        assert abs(q.quality - 2 / 3) < 1e-10 and max(q.violation, q.gap) <= 1e-8
        assert abs(match(a, b, scale, blocked=False).quality - q.quality) < 1e-10
        assert abs(match(b, a, scale).quality - q.quality) < 1e-10
        assert np.array_equal(coverage(a, b, scale)[0], [1, 1, 0])
    for other in (empty, c):
        assert match(a, other, 1).quality == 0 and not coverage(a, other, 1)[0].any()
    assert match(a, b, None).quality == 0


def test_centering_and_shared_scale():
    bank = {0: {1: 0, 2: 1, 3: 2}}
    rho = np.ones((2, 16))

    def item(x):
        return np.full(2, x), np.full(16, 2 * (1 - x)), 0.0

    cache = {(0, 1): item(0.1), (0, 2): item(0.2), (0, 3): item(0.4)}
    d, e, k = centered(0, 1, bank, cache, rho)
    assert np.allclose(d, 0.4) and e <= 1e-10 and k == "uniform"
    cache = dict.fromkeys(cache, item(0.3))
    assert not centered(0, 1, bank, cache, rho)[0].any()
    assert centered(0, 1, {0: {1: 0}}, cache, rho)[2] == "empty"
    x = np.zeros((2, 32))
    x[:, 0] = [1, 3]
    x[0, 16] = -2
    x[1, 1] = 1e-14
    assert np.array_equal(signature_scale(x), [2, 1e-8] + [1] * 14)
    assert (signature_scale(x[:0]) == 1).all()


def test_endpoints_ties_indegree_hub_empty():
    g = NS(ids=list(range(20, -1, -1)))
    bank = neighbors(g, g, [np.zeros((21, 21))] * 2)
    assert select(bank, 0, 1) == list(range(2, 18))
    assert select(bank, 1, 0) == list(range(2, 18))
    degree = {k: sum(k in select(bank, a, a) for a in bank) for k in bank}
    z, n, hub = context(bank, g.ids, [(0, 1), (1, 0)])
    assert z[0] == z[1] and z[0] < 1 and (n == 16).all() and hub["max"] == max(degree.values())
    assert omega({0: {2: 10000}, 1: {2: 20000}}, {2: 48}, 0, 1) == (0.5, 1)
    assert omega({0: {2: 0}, 1: {3: 0}}, {}, 0, 1) == (0, 0)
    assert omega({0: {1: 0}, 1: {0: 0}}, {}, 0, 1) == (0, 0)


def test_balancing_gradient_and_regularization():
    i = np.array([0, 0, 0, 1, 2, 2])
    a = np.array([0, 0, 0, 0, 1, 1])
    b = np.array([0, 0, 1, 0, 0, 1])
    w, report = groups(i, a, b)
    assert all(v["weight"] == 0.25 for v in report.values())
    assert np.array_equal(w, [0.0625, 0.0625, 0.25, 0.125, 0.25, 0.25])
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=(6, 4)), np.ones(6)])
    z = rng.normal(size=5)
    r = (a == b).astype(float)
    loss, grad = objective(z, X, r, w)

    def direct(u):
        return sum(
            weight * (np.logaddexp(0, x @ u) - target * (x @ u)) for x, weight, target in zip(X, w, r)
        ) + 0.005 * sum(u * u)

    assert abs(loss - direct(z)) < 1e-12
    fd = [(direct(z + d) - direct(z - d)) / 2e-6 for d in np.eye(5) * 1e-6]
    assert np.max(abs(grad - fd)) < 1e-7


def test_ablations_missing_and_failure(monkeypatch):
    rng = np.random.default_rng(1)
    row = NS(
        i=np.repeat(np.arange(4), 4),
        j=np.tile(np.arange(4), 4),
        geom=rng.random((16, 4)),
        xi=rng.random((16, 32)),
    )
    ctx = (rng.random(16),)
    y = np.array([0, 1, 0, 1])
    for arm in ARMS:
        X = features(row, ctx, arm)
        t, rep = fit(row, ctx, arm, y)
        other, again = fit(row, ctx if arm != "NoContext" else (rng.random(16),), arm, y)
        assert np.array_equal(t, other) and rep["channels"] == again["channels"]
        assert not t[:, ~X.any(0)].any()
    row.geom[1::2, 0] = 0
    t, rep = fit(row, ctx, "Full", y)
    assert not t[1].any() and rep["channels"][1]["frozen"] and rep["groups"]["00"]["weight"] == 0.25
    monkeypatch.setattr(
        "model.minimize", lambda *a, **kw: NS(success=False, status=2, nit=1, message="ABNORMAL")
    )
    with pytest.raises(ValueError):
        fit(row, ctx, "Full", y)
    row.geom[0, 1] = np.nan
    with pytest.raises(ValueError):
        fit(row, ctx, "Full", y)


def test_evidence_bound_prior():
    eta = np.array([[-20.0, 3.0], [1.0, -9.0]])
    b = np.array([0, 1])
    r = evidence(eta, b)
    assert np.array_equal(r["Full"], [20, -9]) and np.array_equal(r["Label-swap"], [3, -1])
    assert np.array_equal(r["Full"], r["Shared-only"] + r["Interaction-only"])
    for y in [0, 1]:
        for k in [0, 1]:
            v = eta[:, k]
            z = (2 * k - 1) * v
            assert np.allclose(np.logaddexp(0, v) - v * (y == k), np.logaddexp(0, z) - z * y)
    a = np.array([[0.1, 0.2], [0, 0], [0.3, 0.1]])
    m = np.array([2.0, 0.0, -2.0])
    c = expit(m)
    h = a.sum(1)
    p, u, _ = bounded(c, m, h, lambda x: a @ x, r["Full"])
    assert p[1] == c[1] and np.allclose(u, [-0.1, 0, 0.2]) and np.array_equal(p > 0.5, c > 0.5)
    assert np.allclose(a @ r["RawBound"], 2 * a @ b - h)
    d = 0.5 * 0.7
    assert np.array_equal(shifted(np.array([0.0, 1.0]), d), [0.0, 1.0])
    assert np.allclose(shifted(p, d), expit(m + d + u))
    assert np.allclose(
        (expit(m + u + d) - p) - (expit(m + d) - c), (expit(m + d + u) - expit(m + d)) - (p - c)
    )


def test_cluster_bootstrap_and_ties():
    x = np.arange(36).reshape(12, 3) - 18
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    r = summarize(x, draw, "acc", True)
    assert len(r) == 19 and r["macro"]["mean"] == -0.5
    boot = [np.mean([x[j, draw[s, k]].mean() for j, (s, t) in enumerate(DIRS)]) for k in range(2000)]
    assert np.allclose(r["macro"]["ci"], np.quantile(boot, [0.025, 0.975]))
    assert r["macro"]["unit_wtl"] == [17, 1, 18] and r["macro"]["direction_wtl"] == [6, 0, 6]
    assert wtl([-2, 1e-12, 0], "nll") == [1, 2, 0]
    y = np.ones(3, int)
    assert metrics(np.full(3, 0.5), y)["auc"] is None and metrics(np.full(3, 0.5), y)["acc"] == 0
    assert metrics(np.array([]), y[:0])["acc"] is None
    row = dict(
        h=[0.5, 0.5, 0],
        m=[-0.5, 0.5, 0],
        ids=[2, 0, 1],
        sizes=[1, 1, 1],
        context=[False] * 3,
        extrapolated=[None] * 3,
        prob={k: [0.4, 0.6, 0.5] for k in KEYS},
        graph={"Full": dict(delta=[0] * 3)},
        d=0,
    )
    assert buckets(row)["size0"].tolist() == [1]
    assert score_unit(row, np.array([1, 0, 1]))[0]["ceiling"]["errors"] == 1


def loop(root, mode, workers, permute=False):
    root.mkdir(mode=0o700)
    log = command(
        "automatic",
        "--mode",
        mode,
        "--digest-dir",
        root / "receipt",
        *(["--permute"] if permute else []),
        workers=workers
    )
    print(
        "\n".join(
            line
            for line in log.splitlines()
            if line.startswith(("SOURCE READY", "BLIND FREEZE", "SCORED", "INDEPENDENT VERIFY"))
        )
    )
    assert "units=36 predictions=540 rescored=True" in log
    manifest = read(root / "reports/blind_manifest.json")
    assert len(manifest["weights"]) == 96 and all(
        p["denied"] > 0 for v in manifest["probes"].values() for p in v
    )
    agg = read(root / "reports/results_aggregate.json")
    assert len(agg["models"]) == 15 and len(agg["paired"]) == 29 and len(agg["gates"]) == 4
    assert all(len(r["acc"]) == 19 for r in agg["paired"].values())
    assert sum(len(v) for v in agg["external"].values()) == 18
    return {k: v for k, v in manifest["files"].items() if not k.endswith(".diag")}


def tamper(root, mode):
    receipt = root / "receipt"
    d = digest(root / "reports/blind_manifest.json")
    args = ["verify", "--mode", mode, "--digest-dir", receipt, "--blind-sha256"]
    command(*args, "0" * 64, fail=True)
    command(*args, d, "--previous-sha256", "0" * 64, fail=True)
    for path in [
        "work/shard0/labels",
        "receipt/prepare-source.json",
        "work/blind0-1.0/0-M0-M1.pred",
        "reports/results_units.json",
        "receipt/score.json",
    ]:
        p = root / path
        original = p.read_bytes()
        p.write_bytes(original + b" ")
        try:
            command(*args, d, fail=True)
        finally:
            p.write_bytes(original)
    classes = root / "work/fixtures/classes"
    initial = classes.read_bytes()
    try:
        classes.write_bytes((b"1" if initial[:1] == b"0" else b"0") + initial[1:])
        proc = subprocess.run(
            ["bash", "scripts/run.sh", *map(str, args), d],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.returncode != 0 and "label input drift" in proc.stdout
    finally:
        classes.write_bytes(initial)
    assert "rescored=True" in command(*args, d)


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_full_cycle_serial_parallel_and_isolation(tmp_path, mode):
    a = loop(tmp_path / "a", mode, 1)
    b = loop(tmp_path / "b", mode, 2)
    assert a == b
    for k in ("results_units.json", "results_aggregate.json", "REPORT.md", "scored_diagnostics.json"):
        assert digest(tmp_path / "a/reports" / k) == digest(tmp_path / "b/reports" / k)
    c = loop(tmp_path / "c", mode, 1, True)
    assert c["shard0/labels"] != a["shard0/labels"]
    for k in a:
        if not k.startswith(("shard0/", "source0.", "blind0-")):
            assert a[k] == c[k], k
    tamper(tmp_path / "a", mode)


def test_cuda_unlabeled_geometry():
    log = command("geometry")
    results = [json.loads(x[9:]) for x in log.splitlines() if x.startswith("GEOMETRY ")]
    rows = [v["replay"] for d in results for v in d.values()]
    assert len(rows) == 36
    print(
        "Relation",
        max(r["Relation"]["absolute"] for r in rows),
        "Q",
        max(r[k]["Q_error"] for r in rows for k in ("TS", "TT")),
    )
    assert all(
        r["Relation"]["absolute"] < 1e-6 and max(r[k]["Q_error"] for k in ("TS", "TT")) <= 1e-8 for r in rows
    )
