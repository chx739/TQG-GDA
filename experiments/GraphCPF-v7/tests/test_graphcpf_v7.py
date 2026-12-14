"""Synthetic-only closures. Real inputs are confined to frozen geometry and pins."""

import os, sys, subprocess, tempfile, copy, re
from pathlib import Path
import numpy as np
import pytest, torch
from torch.nn import functional as F
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import (
    P,
    ARMS,
    PURE,
    OLD,
    setup,
    read,
    load,
    digest,
    encode,
    sha,
    unit,
    tensor_sha,
    error,
    require,
    publish,
    regular,
    stats,
    corr,
    V6,
)
import geometry as geo
import comparator as net
import moments as mm
import ledger
import workflow
from isolation import gpu_gate
from graph import Graph, canonical_edges, general_center
from graphcpf_model import SourceGINE
from graphcpf_data import EdgeAttributes
from fusion import combine, check_r

setup()


def command(*args, fail=False):
    p = subprocess.run(
        ["bash", *map(str, args)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if not fail and p.returncode:
        print(p.stdout)
    assert bool(p.returncode) == fail
    return p.stdout


def check(x, y, tol=1e-10, absolute=False):
    def cpu(x):
        return x.detach().numpy() if torch.is_tensor(x) else x

    record = error(cpu(x), cpu(y), tol, absolute)
    print("error", record, "limit", tol)
    return record


def fixture():
    a, b = geo.fixture(0), geo.fixture(1)
    nets = geo.modules(0, 0, a["ids"], "cpu", True)
    return nets, geo.extract(nets, a, "cpu"), geo.extract(nets, b, "cpu")


def banks(g, h, scale=(1.0, 1.0, 1.0), kernel="Full"):
    d = dict(S=g, T=h)
    return {r: mm.build(d[r[0]], d[r[1]], scale, r, kernel, "cpu") for r in ("SS", "ST", "TS", "TT")}


def test_01_pins_identity_frozen(monkeypatch):
    print(command("scripts/run.sh", "preflight"))
    ids = geo.index(0)
    for wrong in (geo.index(1), ids[::-1]):
        with pytest.raises(ValueError):
            geo.modules(0, 0, wrong, "cpu")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        path = tmp / geo.source_key(0, 0)
        path.parent.mkdir(parents=True)
        original = load(V6 / geo.source_key(0, 0))
        monkeypatch.setattr(geo, "V6", tmp)
        for tag in ("B_pair", "C"):
            altered = copy.deepcopy(original)
            altered["b"]["psi.w1.weight"] = altered["psi"]["w1.weight"]
            altered["substitution"] = tag
            torch.save(altered, path)
            with pytest.raises(ValueError):
                geo.modules(0, 0, ids, "cpu")
    nets, g, h = fixture()
    before = [tensor_sha(obj.state_dict()) for obj in nets[:3]]
    b = banks(g, h)
    net.fit(net.Inputs(g, b["SS"], b["ST"]), [1, 0, 0, 1], "Full", 0, 0, 2)
    assert before == [tensor_sha(obj.state_dict()) for obj in nets[:3]]
    assert all(not p.requires_grad and p.grad is None for obj in nets[:3] for p in obj.parameters())
    print("frozen", before)


def brute(model, graph, r, replacement):
    ctx = general_center(model, r, graph.edge_index, graph.edge_attr, replacement)
    ref = []
    for i in ctx.centers:
        masked = r.clone()
        masked[i] = replacement
        ref.append(
            model.forward_from_node_emb(
                masked, graph.edge_index, graph.edge_attr, torch.zeros(len(r), dtype=torch.long)
            )[i]
        )
    if ref:
        check(ctx.masked, torch.stack(ref), 1e-5, True)
    else:
        assert not len(ctx.masked)


def make_graph(pairs, n=5):
    pairs = pairs + [(v, u) for u, v in pairs if u != v]
    e = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T
    d = torch.stack([e.sum(0) % 3, (e[0] * e[1]) % 2], 1)
    return Graph.from_records(torch.arange(n)[:, None] % 3, e, EdgeAttributes(d, d[:, :1].float() / 7))


def test_02_cavity_relation_retrieval():
    print(command("scripts/run.sh", "geometry"))
    torch.manual_seed(77)
    model = SourceGINE([3], [3, 2], 64, [1.0]).freeze()
    for pairs in ([], [(0, 1)], [(0, 1), (1, 2), (2, 0)], [(0, 1), (0, 1), (1, 1)], [(1, 1)]):
        g = make_graph(pairs)
        brute(model, g, model.nodes(g.x, None), torch.randn(64))
    ids = geo.index(0)
    nets = geo.modules(0, 0, ids, "cpu")
    model, psi, rel, coords, _ = nets
    graphs = geo.Inputs(P).graphs(ids[:4])
    g, data, cache, frozen = geo.extract(nets, geo.pack(graphs, ids[:4]), "cpu", True)
    for graph, f in zip(graphs, frozen):
        brute(model, graph, f.inputs, coords.replacement)
    q, features, *_ = rel(data)
    x = torch.cat([c.x[c.centers] for c in cache])
    z = torch.cat([c.x_minus for c in cache])
    c = z + F.gelu(z @ psi.w1.weight.T) @ psi.w2.weight.T
    q2 = torch.tanh(x @ rel.a.weight.T + rel.a.bias) * torch.tanh(c @ rel.b.weight.T + rel.b.bias) / 4
    check(q, q2, 1e-6, True)
    out = []
    i, j = torch.triu_indices(16, 16)
    for a, graph in zip(q2.split([len(x.x) for x in data]), data):
        u, v = a[graph.edges].unbind(1)
        r = (u[:, :, None] * v[:, None, :] + v[:, :, None] * u[:, None, :]) / 2
        out.append(
            torch.cat(
                [
                    a.mean(0),
                    a.amax(0),
                    *(r0[i, j] * torch.where(i == j, 1.0, 2**0.5) for r0 in (r.mean(0), r.amax(0))),
                ]
            )
        )
    check(features, torch.stack(out), 1e-6, True)
    prod = torch.stack(out).double() * rel.head.weight.double()
    check(
        np.column_stack(g.evidence),
        torch.cat([prod[:, :16], prod[:, 32:168], prod[:, 16:32], prod[:, 168:]], 1),
        1e-6,
        True,
    )
    nets, g, h = fixture()
    for d in (g, h):
        d.evidence = (np.zeros((4, 1)), np.zeros((4, 1)))
    for a, b in ((g, g), (g, h), (h, g), (h, h)):
        rows, _ = geo.retrieve(a, b, [1, 1], 32)
        for k, row in enumerate(rows):
            assert [b.ids[j] for j in row] == sorted(set(b.ids) - {a.ids[k]})
    boundary = geo.Domain(list(range(17)), None, [], [], [], (np.zeros((17, 1)), np.zeros((17, 1))))
    assert geo.retrieve(boundary, boundary, [1, 1], 16)[1].shape == (17, 16)
    h.evidence = (np.array([[0], [1], [2], [10]]), np.zeros((4, 1)))
    rows, _ = geo.retrieve(h, h, [1, 1], 1)
    assert rows[3, 0] == 2 and rows[2, 0] != 3
    archive = geo.fixture(0)
    x, e, d, c = archive["rows"][0]
    archive["rows"][0] = (torch.cat([x, torch.tensor([[1]])]), e, d, c)
    isolated, graphs, caches, _ = geo.extract(nets, archive, "cpu", True)
    assert len(graphs[0].x) == len(x)
    check(isolated.raw[0, :128], geo.pool(caches[0].x))
    assert geo.fallback(g, geo.Domain([], None, [], [], [], ()), [0.1])["R"] is None


def example():
    gen = torch.Generator().manual_seed(90)
    x, y = [torch.randn(1, n, 128, dtype=torch.double, generator=gen) for n in (3, 4)]
    q = torch.randn(1, 3, 2, 16, dtype=torch.double, generator=gen)
    r = torch.cat([q[:, :1].flip(2), q[:, 1:2], q[:, 1:2] + 0.1, q[:, 2:] + 20], 1)
    a = torch.tensor([[[0, 1, 2], [2, 2, 0], [4, 5, 1]]])
    b = torch.tensor([[[1, 0, 2], [2, 2, 0], [2, 2, 0], [4, 5, 1]]])
    return x, y, q, r, a, b, torch.ones((1, 4), dtype=torch.bool)


def test_03_invariance():
    graph = make_graph([(0, 1), (0, 1), (1, 2)])
    e, attrs = graph.edge_index, graph.edge_attr
    assert len(canonical_edges(e, attrs)) == 3
    idx = torch.arange(e.shape[1]).flip(0)
    assert canonical_edges(e, attrs) == canonical_edges(e[:, idx], attrs.take(idx))
    for field in ("discrete", "continuous"):
        bad = copy.deepcopy(attrs)
        getattr(bad, field)[0, 0] += 1
        with pytest.raises(ValueError):
            canonical_edges(e, bad)
    x, y, q, r, a, b, valid = example()

    def result(*args):
        return mm.moments(*args, 1.0, "Full")[0]

    base = result(x, y, q, r, a, b, valid)
    assert base[0, 0, -1] == 1 and base[0, 2].eq(0).all()
    u, v = [2, 0, 1], [3, 2, 1, 0]
    changed = result(x[:, u], y[:, v], q[:, u].flip(2), r[:, v], a[:, u][:, :, [1, 0, 2]], b[:, v], valid)
    check(changed, base[:, u])
    check(geo.pool(changed[0]), geo.pool(base[0]))
    for fields in ([0, 1], [2], [0, 1, 2]):
        aa = a.clone()
        bb = b.clone()
        aa[:, :, fields] = -1
        bb[:, :, fields] = -1
        check(result(x, y, q, r, aa, bb, valid), base)
    assert not result(x, y, q, r, a, b + 100, valid).any()
    assert not result(x, y[:, :0], q, r[:, :0], a, b[:, :0], valid[:, :0]).any()
    nets, _, _ = fixture()
    archive = geo.fixture(0)
    g = geo.extract(nets, archive, "cpu")
    for j, (nodes, e, d, c) in enumerate(archive["rows"]):
        perm = torch.arange(len(nodes)).flip(0)
        rec = Graph.from_records(nodes[perm], perm[e.flip(1)], EdgeAttributes(d.flip(0)))
        archive["rows"][j] = (rec.x, rec.edge_index, rec.edge_attr.discrete, None)
    h = geo.extract(nets, archive, "cpu")
    check(g.raw, h.raw, 1e-5, True)
    check(np.stack(g.evidence), np.stack(h.evidence), 1e-6, True)


def test_04_moments_gradients():
    x, y, q, r, a, b, valid = example()
    result, _, audit, w = mm.moments(x, y, q, r, a, b, valid, 1.0, "Full")
    print("moment audit", audit)
    diff = x[:, :, None] - y[:, None]
    d = (w[..., None] * diff).sum(2)
    v = (w[..., None] * diff.square()).sum(2)
    check(result[:, :, :128], d)
    check(result[:, :, 128:256], v)
    check(v - d.square(), w @ y.square() - (w @ y).square())
    check(w.sum(-1), [[1.0, 1.0, 0.0]])
    assert (w > 0).sum(-1).tolist() == [[1, 2, 0]]
    invalid = v.clone()
    invalid[0, 0, 0] = -10.0
    invalid[0, 1, 0] = -1e-14
    fixed, record = mm.recover(invalid, x, y, w, w @ y, w @ y.square())
    print("recovery", record)
    assert record["recomputed"] == record["clipped"] == 1
    check(fixed[0, 0], v[0, 0])
    tie = torch.tensor([[[-2.0], [-2.0], [8.0]]], requires_grad=True)
    out = net.pool(tie, torch.tensor([[True, True, False]]))
    check(out, [[-2.0, -2.0]])
    out[0, 1].backward()
    check(tie.grad, [[[0.5], [0.5], [0.0]]])
    torch.manual_seed(312)
    model = net.Head(4)
    batch = (
        torch.randn(3, 384),
        torch.randn(3, 4, 128),
        torch.ones(3, 4, dtype=torch.bool),
        torch.rand(3, 4, 3, 257),
        torch.rand(3, 4, 2, 257),
    )

    def forward(direct):
        model.zero_grad()
        m, _ = model(batch, "Full", direct=direct)
        m.sum().backward()
        return m.detach(), torch.cat([p.grad.flatten() for p in model.parameters()])

    for u, v in zip(forward(False), forward(True)):
        check(u, v, 1e-5)
    model.double()
    batch = tuple(x.double() if x.dtype != torch.bool else x for x in batch)
    forward(False)
    for par, idx in [
        (model.first.weight, (0, 0)),
        (model.first.weight, (5, 180)),
        (model.second.weight, (3, 12)),
        (model.head.weight, (0, 510)),
    ]:
        with torch.no_grad():
            orig = par[idx].clone()
            par[idx] = orig + 1e-6
            hi = model(batch, "Full")[0].sum()
            par[idx] = orig - 1e-6
            lo = model(batch, "Full")[0].sum()
            par[idx] = orig
            check((hi - lo) / 2e-6, par.grad[idx], 1e-6, True)


def test_05_pairing_and_witness():
    _, g, h = fixture()
    b = banks(g, h)
    changed = copy.deepcopy(h)
    changed.a[1] += 2
    c = banks(g, changed)
    y = [0, 1, 0, 1]
    records = []
    for arm in ARMS:
        outputs = []
        for bank in (b, c):
            data = net.Inputs(g, bank["SS"], None if arm in PURE else bank["ST"])
            trained, rec = net.fit(data, y, arm, 0, 0, 2)
            assert sum(p.numel() for p in trained.parameters()) == 27297
            records.append(rec["report"])
            outputs.append(net.infer(trained, net.Inputs(h, bank["TS"], bank["TT"]), arm)[0])
        if arm in PURE:
            assert records[-1]["final"] == records[-2]["final"] and outputs[0] == outputs[1]
    for key in ("init", "order", "lr", "epoch_indices"):
        assert len({str(r[key]) for r in records}) == 1
    seed, order, lr = net.paired(1, 2, 1085, 100)
    assert order.shape == (100, 1085) and all(np.array_equal(np.sort(r), np.arange(1085)) for r in order)
    assert len(lr) == 1700 and lr[0] == 0.001 and lr[-1] == 1e-5
    witness = []
    for bank in (b, c):
        model = net.Head(seed)
        data = net.Inputs(g, bank["SS"], bank["ST"])
        m, parts = model(data.batch([0], "Full"), "Full")
        F.binary_cross_entropy_with_logits(m, torch.zeros_like(m)).backward()
        witness.append(
            (
                parts[-1],
                model.first.weight.grad,
                net.infer(model, net.Inputs(h, bank["TS"], bank["TT"]), "Full")[0],
            )
        )
    assert all(
        np.any((u != v).detach().numpy()) if torch.is_tensor(u) else u != v for u, v in zip(*witness)
    )
    print("paired fits", len(records), "witness", witness[0][-1], witness[1][-1])


def test_06_controls_and_sign():
    _, g, h = fixture()
    b = banks(g, h)
    model = net.Head(42).double()
    with torch.no_grad():
        model.second.bias.fill_(2.0)

    def manual(a, block, probe):
        def fn(z):
            return model.second(F.gelu(model.first(z), approximate="none"))

        u = fn(F.pad(a, (0, 256)))
        rows = []
        for part in block.unbind(1):
            d, v, rho = part.split((128, 128, 1), -1)
            if probe == "DropD":
                d = torch.zeros_like(d)
            delta = rho * (fn(torch.cat([a, d, v], -1)) - u)
            nu = (1 - rho) * (u - model.second.bias if probe == "DropNuBias" else u)
            if probe == "DropNu":
                nu = nu * 0
            rows.append(torch.cat([geo.pool(delta), geo.pool(nu)]))
        return torch.stack(rows).mean(0)

    for arm in ARMS:
        bank = b if arm != "TypeRef" else banks(g, h, kernel=arm)
        data = net.Inputs(g, bank["SS"], bank["ST"])
        batch = tuple(
            x.double() if x is not None and x.dtype != torch.bool else x for x in data.batch([0], arm)
        )
        raw, a, valid, s, t = batch
        for probe in [None, *net.PROBES] if arm == "Full" else [None]:
            logit, (x, z, rs, rt) = model(batch, arm, probe)
            zero = x.new_zeros(128)
            left = zero if s is None else manual(a[0], s[0], probe)
            right = zero if t is None else manual(a[0], t[0], probe)
            check(rs[0], left)
            check(rt[0], right)
            ref = left if arm == "Source32" else (left + right) / 2
            check(logit, model.head(torch.cat([raw[0], z[0], ref])))
            if arm == "Full":
                check(model((raw, a, valid, t, s), arm, probe)[0], logit)
                blank = torch.zeros_like(s)
                _, (_, _, u, v) = model((raw, a, valid, blank, blank), arm)
                check(u[0, 64:], z[0])
                assert not u[0, :64].any()
                blank[..., 256] = 1.0
                assert not model((raw, a, valid, blank, blank), arm)[1][2].any()
                assert not model((raw, a, ~valid, s, t), arm)[1][2].any()
    # A concrete Max switch after removing the output bias.
    u = torch.tensor([1.0, 3.0])
    rho = torch.tensor([0.0, 0.8])
    assert ((1 - rho) * u).argmax() != ((1 - rho) * (u - 2)).argmax()
    for key, bank in b.items():
        q = g if key[0] == "S" else h
        d = bank.cache[:, :16, :128].double()
        ref = torch.stack([v.mean(0).mean(0) for v in d.split(q.sizes.tolist())]).mean(0)
        check(ref, bank.vectors[:, 0].mean(0), 1e-6)
    for key, bank in b.items():
        bank.vectors[:] = 1
        if key == "TS":
            bank.vectors[:, 0] = -1
        if key == "TT":
            bank.vectors[:, 0] = -3
        bank.vectors[:, 1] = 0
    values = mm.sign(b)
    check([values[k]["cosine"] for k in ("d", "v", "mixed")], [-1.0, 1.0, -1.0])
    assert values["rho_d"]["cosine"] is None and mm.cosine(np.zeros(128), np.ones(128))["cosine"] is None
    print("cosines", values)


def test_07_metrics_and_inference():
    a = np.array([-1.0, 2.0, 0.1, -0.1])
    b = np.array([0.8, -1.0, 0.1, 0.1])
    check(((expit(a) + expit(b)) / 2 > 0.5).astype(int), (a + b > 0).astype(int))
    assert (expit(1001) + expit(-1000)) / 2 == 0.5
    p = np.array([0.0, 0.5, 0.5, 1.0])
    y = np.array([0, 0, 1, 1])
    m = ledger.metrics(p, y)
    assert m["auc"] == 87.5 and m["acc"] == 75.0 and m["ece"] == 0.0
    assert ledger.metrics(p, np.ones(4))["auc"] is None and ledger.metrics(p[:0], y[:0])["acc"] is None
    assert corr([1, 1], [2, 3])["pearson"] is None
    assert ledger.wtl([-1.0, 1e-13, 2.0, 1.0], "acc") == [2, 1, 1]
    assert ledger.wtl([-1.0, 1e-13, 2.0, 1.0], "nll") == [1, 1, 2]
    e = ledger.effects(p, 1 - p, y)
    assert (e["fixed"], e["broken"], e["net"]) == (0, 2, -2)
    draw = np.random.default_rng(81011).integers(3, size=(4, 2000, 3))
    x = np.array([100 * s + 10 * t + i for i, s, t in ledger.KEYS])
    tab = ledger.summarize(x, draw, "acc", True)
    assert (
        len(tab) == 19 and tab["macro"]["mean"] == 166.0 and tab["macro"]["seeds"] == [165.0, 166.0, 167.0]
    )
    check(tab["macro"]["ci"], np.quantile(165 + draw.mean((0, 2)), [0.025, 0.975]))
    assert tab["source_M0"]["mean"] == 21.0 and tab["M3->M0"]["mean"] == 301.0
    assert ledger.summarize(x - x, draw, "acc", True)["macro"]["ci"] == [0.0, 0.0]
    gaps = ledger.external({a: {"acc": tab} for a in P["keys"]})
    assert sum(len(group) for model in gaps.values() for group in model.values()) == 627
    check(gaps["C"]["DisRFM-H"]["macro"]["baseline"], 74.31666666666666)
    values = dict(zip(P["keys"], np.arange(27.0) ** 2))
    assert (
        ledger.check_algebra({k: sum(values[a] * c for a, c in v.items()) for k, v in ledger.TERMS.items()})
        < 1e-10
    )
    print("strata", len(tab), "external", 627, "macro", tab["macro"])


@pytest.fixture(scope="module")
def workspace():
    with tempfile.TemporaryDirectory(prefix="v7-accept-") as root:
        yield Path(root)


def closure(root, mode):
    d = root / mode
    d.mkdir(mode=0o700)
    print("starting", mode, flush=True)
    text = command("scripts/formal.sh", "--digest-dir", d / "receipt", "--mode", mode)
    print(
        "\n".join(
            line
            for line in text.splitlines()
            if line.startswith(
                (
                    "START",
                    "END",
                    "SOURCE READY",
                    "R READY",
                    "BLIND FREEZE",
                    "SCORED",
                    "INDEPENDENT",
                    "EXIT",
                    "GPU PCI",
                    "1, 0000",
                    "2, 0000",
                    "3, 0000",
                    " compute",
                )
            )
        )
    )
    assert text.count("BLIND FREEZE ") == text.count("SCORED ") == text.count("rescored=True") == 1
    assert text.count("LABEL GATE PASSED") == 2
    blind = d / "reports" / workflow.BLIND
    m = read(blind)
    assert (
        digest(blind) == read(d / "receipt/freeze.json")["data"]["blind"] and text.count(digest(blind)) == 3
    )
    assert m["predictions"] == 972 and len(m["weights"]) == 108
    assert len(read(d / "receipt/source.json")["data"]["weights"]) == 36
    assert len(read(d / "receipt/blind.json")["data"]["weights"]) == 72
    assert len(m["unit_weights"]) == 36
    for k in m["weights"]:
        assert sum(k in keys for keys in m["unit_weights"].values()) == (
            3 if k.split("-")[-1] in PURE else 1
        )
    for stage in ("source", "blind", "combine", "prepare-graphs", "target"):
        records = read(d / "receipt" / (stage + ".json"))["data"]["probes"]
        assert all(r["allowed"] and r["denied"] >= 48 and r["writes_denied"] for r in records)
        print(stage, "probes", len(records), records[0])
    diag = read(d / "reports" / workflow.DIAG)
    audits = [
        u[kernel][role]["numerics"]
        for u in diag["units"].values()
        for kernel in ("Full", "TypeRef")
        for role in ("SS", "ST", "TS", "TT")
    ]
    print(
        "moment bank checks",
        len(audits),
        {k: (sum if k in ("clipped", "recomputed") else max)(a[k] for a in audits) for k in audits[0]},
    )
    print("rescore files", read(d / "receipt/score.json")["data"]["reports"])
    print(
        "reconstruction checks",
        len(diag["units"]),
        "absolute",
        max(u["contributions"]["reconstruction"]["absolute"] for u in diag["units"].values()),
    )
    units = read(d / "reports/results_units.json")
    residual = [v for u in units.values() for v in u["algebra_error"].values()]
    print("metric identities", len(residual), "max_abs", max(residual))
    print(
        "reconstruction",
        max(r["contributions"]["reconstruction"]["normalized"] for r in diag["units"].values()),
        "fallback",
        sum(r["fallback"] for r in diag["units"].values()),
    )
    for k in m["unit_weights"]:
        pred = read(d / "work" / ("combine" + k) / "pred")
        assert set(pred["prob"]) == set(P["keys"]) and len(pred["prob"]) == 27
        assert pred["weights"] == {a: m["weights"][a] for a in m["unit_weights"][k]}
        for a in ("Full", "Source32"):
            assert np.array_equal(expit(pred["margin"]["R/" + a]), pred["prob"]["R/" + a])
    return m


def test_08_isolated_closures(workspace):
    rows = [r + ["14", "24576", "1"] for r in P["devices"]]
    assert gpu_gate(rows, "") == [r[2] for r in rows]
    with pytest.raises(ValueError):
        gpu_gate([r[:-1] + ["0"] for r in rows], "GPU-, 1, python")
    with pytest.raises(ValueError):
        gpu_gate([], "")
    closure(workspace, "cpu")
    a = closure(workspace, "serial")
    b = closure(workspace, "parallel")
    assert a["weights"] == b["weights"]
    for k in a["files"]:
        if k.endswith((".R", "/pred")):
            assert a["files"][k] == b["files"][k]
        if k.endswith(".pt") and "graphs" not in k:
            left, right = [load(workspace / mode / "work" / k)["state"] for mode in ("serial", "parallel")]
            assert left.keys() == right.keys() and all(
                x.numpy().tobytes() == right[k].numpy().tobytes() for k, x in left.items()
            )
    print("CUDA bitwise 108 states and 972 predictions")


def test_09_tamper_and_short_circuit(workspace):
    if not (workspace / "cpu").exists():
        closure(workspace, "cpu")
    d = workspace / "cpu"
    receipts = d / "receipt"
    work = d / "work"
    reports = d / "reports"
    other = workspace / "permuted"
    other.mkdir(mode=0o700)
    text = command(
        "scripts/run.sh", "pipeline", "--digest-dir", other / "receipt", "--mode", "cpu", "--permute"
    )
    assert "BLIND FREEZE" in text and "LABEL GATE" not in text
    left = read(reports / workflow.BLIND)
    right = read(other / "reports" / workflow.BLIND)
    assert left["files"]["shard0/labels"] != right["files"]["shard0/labels"]
    checked = 0
    for i, s, t in ledger.KEYS:
        if s:
            key = "combine" + unit(i, s, t) + "/pred"
            assert left["files"][key] == right["files"][key]
            checked += 1
    assert checked == 27
    print("permuted domain 0 unaffected units", checked)
    expected = digest(reports / workflow.BLIND)
    (receipts / "verify.json").rename(d / "held")

    def reject(sha=expected):
        out = command(
            "scripts/run.sh",
            "verify",
            "--mode",
            "cpu",
            "--digest-dir",
            receipts,
            "--blind-sha256",
            sha,
            fail=True,
        )
        assert "LABEL GATE" not in out and "rescored=True" not in out and "START verify" in out
        print(
            "rejected before scoring",
            next(
                (
                    line[:160]
                    for line in out.splitlines()
                    if line.startswith(("ValueError:", "PermissionError:"))
                ),
                "failure",
            ),
        )

    reject("0" * 64)
    key = unit(0, 0, 1)
    for p in (
        work / "shard0/labels",
        receipts / "source-ready.json",
        receipts / "r-ready.json",
        work / "fixtures" / key,
        work / "blind0-1" / (key + ".R"),
        work / "source1/0-M1-Query.pt",
        work / ("combine" + key) / "pred",
        reports / workflow.BLIND,
        reports / workflow.DIAG,
        *(reports / k for k in workflow.REPORTS),
        receipts / "score.json",
    ):
        original = p.read_bytes()
        try:
            if p.name.endswith(".R"):
                row = read(p)
                row["weights"]["0-M0-Query"] = "0" * 64
                p.write_bytes(encode(row))
            else:
                p.write_bytes(original + b" ")
            reject()
        finally:
            p.write_bytes(original)
    target = receipts / "init.json"
    link = d / "hard"
    os.link(target, link)
    with pytest.raises(ValueError):
        regular(target)
    link.unlink()
    symlink = d / "link"
    symlink.symlink_to(receipts)
    with pytest.raises(ValueError):
        workflow.Workflow(symlink, "cpu")
    with pytest.raises(FileExistsError):
        workflow.Workflow(receipts, "cpu").init()
    target.chmod(0o644)
    with pytest.raises(ValueError):
        workflow.private(target)
    target.chmod(0o600)
    new = d / "atomic"
    publish(new, b"original")
    with pytest.raises(ValueError):
        publish(new, b"modified")
    assert new.read_bytes() == b"original" and not list(d.glob(".tmp-*"))
    for cause in ("freeze", "digest", "score"):
        called = []

        def runner(cmd):
            stage = cmd[4]
            called.append(stage)
            if stage == "pipeline":
                if cause == "freeze":
                    raise RuntimeError("failed freeze")
                return "BLIND FREEZE " + ("0" * 64 if cause == "digest" else expected) + "\n"
            raise RuntimeError("failed score")

        if cause == "digest":
            (receipts / "score.json").rename(d / "score")
            for f in workflow.REPORTS:
                (reports / f).rename(d / f)
        with pytest.raises(
            ValueError if cause == "digest" else RuntimeError,
            match={"digest": "blind digest", "score": "failed score", "freeze": "failed freeze"}[cause],
        ):
            workflow.automatic(workflow.Workflow(receipts, "cpu"), runner)
        assert called == (["pipeline", "score"] if cause == "score" else ["pipeline"])
        print("short circuit", cause, called)
