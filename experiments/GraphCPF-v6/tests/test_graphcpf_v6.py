"""Mandatory prerelease coverage using unlabeled replay and synthetic supervision."""
from concurrent.futures import ProcessPoolExecutor
import errno
from hashlib import sha256
from importlib.util import find_spec
import json
import multiprocessing
import os
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assets import ROOT, REPO, plan, rosters, verify_assets
import assets
from diagnostics import homophily, metrics, ratio, stats
from graph import Graph, canonical_edges, general_center, Inputs
from graphcpf_context import make_source
from graphcpf_data import EdgeAttributes
from graphcpf_model import SourceGINE
from graphcpf_protection import allow_reads
from graphcpf_train import explicit_penalty, regularized_model, schedule
from launch import launcher, run_chain
from network import absorption, affinity, candidates, compare, fuse, matched
from preflight import gpu_gate, inventory
from relation import Relation, RelationGraph, reduce_graph_rows, svec
from replay import settings, target_archive
from scoring import summarize
from transport import BlindLP, EdgeRows, match, pair_key, receive
from workflow import (bytes_tensor, cross_width, graph_bytes, key_path, load_json,
                      verified_blind, verify_prepared)
from worker_env import spawn_environment, worker_environment
import workflow
import preflight


def test_historical_width_and_all_pinned_replay():
    config = plan()
    verify_assets(config)
    ids = rosters(config)
    assert [len(x) for x in ids.values()] == [1084, 1084, 1084, 1085]
    assert len(config["checkpoint"]) == 12
    assert all(set(x) == {"64", "128"} for x in config["checkpoint"].values())
    replay = load_json(ROOT / "logs/preflight.json")
    assert replay["environment"]["landlock_abi"] >= 3
    assert len(replay["replay"]) == 72
    for key, model_errors in replay["replay"].items():
        expected = {"A0", "A_mu"} if key.startswith("D128") else {"A0", "A_mu", "M_ref", "B_pair", "C", "C_T"}
        assert set(model_errors) == expected
        assert max(model_errors.values()) < 1e-6
    assert replay["inventory"] == inventory()


def test_gpu_idle_gate_checks_actual_work_and_process_identity(monkeypatch):
    config = plan()
    buses = config["hardware"]["gpu_pci"]
    state = {"name": "/usr/lib/xorg/Xorg", "type": "G", "util": "0 %", "compute": ""}

    def query(args, *, text):
        if args[1] == "-q":
            return "<nvidia_smi_log>" + "".join(
                f'<gpu id="{bus}"><utilization><gpu_util>{state["util"]}</gpu_util></utilization>'
                f'<processes><process_info><pid>9677</pid><type>{state["type"]}</type>'
                f'<process_name>{state["name"]}</process_name><used_memory>4 MiB</used_memory>'
                "</process_info></processes></gpu>" for bus in buses
            ) + "</nvidia_smi_log>"
        if "pci.bus_id" in args[1]:
            return "".join(f"{i}, {bus}\n" for i, bus in enumerate(buses))
        if "compute-apps" in args[1]:
            return state["compute"]
        return "index, name, utilization.gpu, memory.used\n" + "".join(
            f"{i}, NVIDIA GeForce RTX 3090, {state['util']}, 12 MiB\n" for i in range(4)
        )

    monkeypatch.setattr(preflight.subprocess, "check_output", query)
    retries = []
    monkeypatch.setattr(preflight, "sleep", retries.append)
    assert gpu_gate(config) == [(str(i), bus) for i, bus in enumerate(buses)]
    for key, value in (("name", "/tmp/unexpected-graphics-app"), ("type", "C+G"),
                       ("util", "1 %"), ("compute", "1234\n")):
        initial = state[key]
        state[key] = value
        with pytest.raises(RuntimeError, match="requires four idle"):
            gpu_gate(config)
        state[key] = initial
    assert retries == [5, 5, 5]
    state["util"] = "1 %"
    monkeypatch.setattr(preflight, "sleep", lambda _: state.update(util="0 %"))
    assert gpu_gate(config) == [(str(i), bus) for i, bus in enumerate(buses)]


def toy_graph(kind, tag=0):
    edges = ([], [(0, 1)], [(0, 1), (1, 2), (0, 2)],
             [(0, 1), (0, 1), (1, 2)])[kind]
    directed = edges + [(b, a) for a, b in edges]
    edge = torch.tensor(directed, dtype=torch.long).reshape(-1, 2).T
    attr = torch.tensor([(i + tag) % 3 for i in range(len(edges))] * 2, dtype=torch.long).reshape(-1, 1)
    return Graph.from_records(torch.tensor([tag % 14, (tag + 1) % 14, (tag + 2) % 14]).reshape(-1, 1),
                              edge, EdgeAttributes(attr))


@pytest.mark.parametrize("width", [64, 128])
def test_cavity_and_matched_schedule(width):
    config = plan()
    model = make_source(config, width).freeze()
    graphs = [toy_graph(i) for i in range(4)]
    graphs += Inputs(config).graphs(sorted(rosters(config)[2])[:3])
    for graph in graphs:
        r = model.nodes(graph.x, None)
        replacement = torch.linspace(-1., 1., width)
        found = general_center(model, r, graph.edge_index, graph.edge_attr, replacement)
        membership = torch.zeros(len(r), dtype=torch.long)
        for i, index in enumerate(found.centers):
            altered = r.clone()
            altered[index] = replacement
            brute = model.forward_from_node_emb(altered, graph.edge_index, graph.edge_attr, membership)[index]
            assert (brute - found.masked[i]).abs().max() < 1e-5
            altered[index] = r[index] * 3
            other = general_center(model, altered, graph.edge_index, graph.edge_attr, replacement)
            assert (other.masked[i] - found.masked[i]).abs().max() < 1e-6
    cfg = settings(config, width)
    internal = tuple(schedule(67, cfg, [2, 1]))
    paired = tuple(schedule(67, cfg, [2, 1, 0], 95))
    alt = tuple(schedule(67, settings(config, 192-width), [2, 1, 0], 95))
    for items in zip(paired, alt, strict=True):
        for a, b in zip(*items, strict=True):
            assert np.array_equal(a, b)
    assert internal[0][-1] == paired[0][-1] == 1e-3
    assert internal[-1][-1] == paired[-1][-1] == 1e-5
    assert len(internal) == len(paired) == 200
    assert {len(s[0]) for s in internal} == {3, 64}
    from graphcpf_train import Conditioner
    psi = Conditioner(cfg)
    w = torch.ones(width)
    b = regularized_model(psi, w, .01, target=False)
    c = regularized_model(psi, w, .01, target=True)
    assert b.state_dict().keys() == c.state_dict().keys()
    for a, other in zip(b.state_dict().values(), c.state_dict().values(), strict=True):
        assert torch.equal(a, other)
    with torch.no_grad():
        b.u.fill_(2.)
    explicit_penalty(b, .01).backward()
    assert torch.equal(b.u.grad, torch.full_like(b.u, .02))


@pytest.mark.parametrize("width,number", [(64, 2385), (128, 4433)])
def test_relation_features_invariance_and_empty(width, number):
    model = Relation(width, 19)
    assert sum(p.numel() for p in model.parameters()) == number
    a = torch.arange(256, dtype=torch.float64).reshape(16, 16)
    a = (a + a.T) / 2
    assert torch.linalg.norm(svec(a)) == pytest.approx(torch.linalg.norm(a), abs=1e-11)
    x = torch.arange(3 * width, dtype=torch.float32).reshape(3, width) / width
    c = x.flip((0,))
    edge = torch.tensor([[0, 1], [1, 2]])
    graph = RelationGraph(x, c, edge, (), ())
    empty = RelationGraph(x[:0], c[:0], edge[:0], (), ())
    _, g, _, _ = model([graph, empty])
    assert g.shape == (2, 304) and torch.all(g[1] == 0)
    perm = torch.tensor([2, 1, 0])
    _, switched, _, _ = model([RelationGraph(x[perm], c[perm], perm[edge.flip((1,))], (), ()), empty])
    torch.testing.assert_close(g, switched, atol=1e-7, rtol=0)
    q = torch.tensor([[-1.], [-1.], [-2.]], requires_grad=True)
    _, maximum = reduce_graph_rows(q, [3, 0])
    maximum.sum().backward()
    assert maximum.tolist() == [[-1.], [0.]]
    assert q.grad.flatten().tolist() == [.5, .5, 0.]
    graph_multi = toy_graph(3)
    assert len(canonical_edges(graph_multi.edge_index, graph_multi.edge_attr)) == 3


def edges(pair_values, end=None, bond=None):
    q = np.asarray(pair_values, dtype=np.float64).reshape(-1, 2, 1)
    return EdgeRows(q, tuple(end if end is not None else [((), ())] * len(q)),
                    tuple(bond if bond is not None else [()] * len(q)))


def independent_lp(a, b, scale):
    n, m = len(a), len(b)
    z = np.empty((n,m))
    A = np.zeros((n+m,n*m))
    for i in range(n):
        for j in range(m):
            d = [np.square(a.q[i]-b.q[j][p]).sum()/2 for p in (slice(None), slice(None,None,-1))]
            z[i,j] = max(0., 1-min(d)/scale)
            A[i,i*m+j] = A[n+j,i*m+j] = 1.
    solved = linprog(-z.ravel(), A_ub=A, b_ub=np.r_[np.full(n,1/n),np.full(m,1/m)], method="highs-ipm")
    assert solved.success
    return -solved.fun


def test_transport_exact_compatibility_and_ties():
    a, b = edges([[0,.1],[1,.9],[2,.2]]), edges([[.5,.1],[.12,0]])
    q = match(a,b,.1)
    assert abs(q.quality-independent_lp(a,b,.1)) < 1e-9
    assert q.quality == pytest.approx(match(b,a,.1).quality, abs=1e-10)
    assert q.quality == pytest.approx(match(a,b,.1,blocked=False).quality, abs=1e-9)
    assert 0 < q.mass < 1. and q.gap <= 1e-8 and q.violation <= 1e-8
    assert match(a,a,.1).quality == pytest.approx(1., abs=1e-10)
    assert match(a,edges([]),.1).quality == 0
    typed = edges([[0.,1.]], [((0,),(1,))], [(0,)])
    reverse_wrong = edges([[1.,0.]], [((0,),(1,))], [(0,)])
    assert match(typed,reverse_wrong,.1).quality == 0
    assert match(typed,edges([[0,1]], [((2,),(1,))], [(0,)]),.1).mass == 0
    assert match(typed,edges([[0,1]], [((0,),(1,))], [(1,)]),.1).mass == 0
    source = np.arange(18)[::-1]
    t = np.arange(50, 68)[::-1]
    views = (np.zeros((18,3)), np.zeros((18,2)))
    geometries, scale = candidates(source, t, views, views)
    assert scale == (1e-8, 1e-8)
    assert [source[j] for i,j,_ in geometries[0].ts if i==0] == list(range(16))


def test_absorption_three_routes_and_fallback():
    ts = csr_matrix([[1.,0.],[0.,0.],[0.,0.],[0.,0.]])
    tt = csr_matrix([[0.,1.,0.,0.],[1.,0.,1.,0.],[0.,1.,0.,0.],[0.,0.,0.,0.]])
    y = np.array([1.,0.])
    full = absorption(ts,tt,y,cross_check=True,effective=True)
    s = np.asarray(ts.sum(axis=1)).ravel()
    denom = 1+s+np.asarray(tt.sum(axis=1)).ravel()
    W = np.linalg.solve(np.eye(4)-.9*tt.toarray()/denom[:,None], .9*ts.toarray()/denom[:,None])
    np.testing.assert_allclose(full.h,W.sum(axis=1),atol=1e-9,rtol=0)
    np.testing.assert_allclose(full.z,W@y,atol=1e-9,rtol=0)
    assert full.h[2]>0 and full.h[3]==full.z[3]==0
    plain = absorption(ts,csr_matrix(tt.shape),y,cross_check=True)
    base = np.array([0.,1.,.2,.5])
    out = fuse(base,full.h,full.z)
    assert fuse(base,full.h,full.z,0).tobytes()==base.tobytes()
    assert out[3]==.5 and out[2]>.2
    assert not np.array_equal(fuse(base,plain.h,plain.z), out)
    assert metrics(np.array([.5,0.,1.]),np.array([0,0,1]))["acc"] == 100.
    half = fuse(base,full.h,full.z,.5)
    np.testing.assert_allclose(half - base, (out - base) / 2, rtol=0, atol=1e-16)
    same_h, _ = matched(base,full,full)
    np.testing.assert_allclose(same_h,out,atol=1e-16,rtol=0)
    tiny = absorption(ts*1e-14,tt,y,cross_check=True)
    ans, debug = matched(base,tiny,tiny)
    assert debug["tiny_count"] > 0 and np.array_equal(ans,base)
    zero_vote = absorption(ts,tt,np.zeros(2),cross_check=True)
    assert np.count_nonzero(zero_vote.z)==0
    with pytest.raises(ArithmeticError,match="did not converge"):
        absorption(ts,tt,y,limit=1)


def test_support_diagnostics_use_fp64_and_undefined_nulls():
    empty = np.array([], dtype=np.int64)
    assert ratio(empty, empty).dtype == np.float64
    assert ratio(empty, empty).size == 0
    assert np.isnan(ratio(np.array([0, 2]), np.array([0, 0]))).all()
    result = ratio(np.array([2, 1, 0, 3]), np.array([3, 0, 2, 2]))
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [2 / 3, np.nan, 0., 1.5])
    assert stats(ratio(np.zeros(1), np.zeros(1))) == {
        "n": 0, "mean": None, "median": None, "p90": None, "maximum": None
    }
    labels = np.array([0, 1, 1])
    null = {"weighted": None, "row_equal": None, "coverage": 0., "random": None, "arcs": 0}
    assert homophily(csr_matrix((3, 3)), labels, labels) == null
    assert homophily(csr_matrix(([0.], ([1], [0])), shape=(3, 3)), labels, labels) == null
    matrix = csr_matrix(([3., 1., 2., 0.], ([0, 0, 1, 2], [0, 1, 0, 2])), shape=(3, 3))
    result = homophily(matrix, labels, labels)
    assert result == pytest.approx({"weighted": .5, "row_equal": .375, "coverage": 2 / 3,
                                    "random": 11 / 18, "arcs": 3})
    assert metrics(empty, empty) == {"n": 0, "n_positive": 0, "acc": None, "auc": None,
                                     "nll": None, "brier": None, "ece": None}


def test_worker_interpreters_exclude_pytest_dependency_paths(tmp_path, monkeypatch):
    runner = tmp_path / "runner"
    runner.mkdir()
    (runner / "packaging.py").write_text("raise AssertionError('runner packaging leaked')\n")
    (runner / "runner_only_marker.py").write_text("")
    inherited = os.environ.get("PYTHONPATH")
    components = [str(runner)] + ([inherited] if inherited else [])
    runner_path = os.pathsep.join(components)
    monkeypatch.setenv("PYTHONPATH", runner_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-x")
    monkeypatch.syspath_prepend(str(runner))
    assert find_spec("runner_only_marker") is not None
    script = (
        "import os, sys, packaging; from pathlib import Path; "
        "assert 'PYTHONPATH' not in os.environ and 'PYTEST_ADDOPTS' not in os.environ; "
        "assert Path(packaging.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())"
    )
    subprocess.run([sys.executable, "-sB", "-c", script], env=worker_environment(), check=True)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        with spawn_environment():
            marker = pool.submit(find_spec, "runner_only_marker")
        assert marker.result() is None
        assert pool.submit(os.getenv, "PYTHONPATH").result() is None
        assert pool.submit(os.getenv, "PYTEST_ADDOPTS").result() is None
    assert os.environ["PYTHONPATH"] == runner_path
    assert find_spec("runner_only_marker") is not None


def test_spawn_lp_is_bitwise_serial_and_rejects_label(tmp_path):
    label = tmp_path/"synthetic-labels"
    label.write_text("0\n1\n")
    probe = tmp_path/"no-write"
    probe.write_text("marker")
    s,t=np.array([0,1,2]),np.array([3,4,5])
    values = tuple(np.arange(6, dtype=float)[:,None] for _ in range(2))
    geo, _ = candidates(s,t,tuple(x[:3] for x in values),tuple(x[3:] for x in values))
    keys = [key for candidates_ in geo for key in candidates_.keys()]
    rows = {j:edges([[.1*j,.3*j],[.07*j,.15*j]]) for j in range(6)}
    with BlindLP(1,denied=[label],writable_probe=probe,phase="blind") as serial, \
         BlindLP(2,denied=[label],writable_probe=probe,phase="blind") as parallel:
        a,_=serial.solve("synthetic",keys,rows,.04)
        b,_=parallel.solve("synthetic",keys,rows,.04,reverse_submission=True)
    assert list(a)==list(b)
    assert json.dumps({str(k): vars(v) for k,v in a.items()})==json.dumps({str(k): vars(v) for k,v in b.items()})
    base = np.array([.1,.5,.95])
    y = np.array([0.,1.,0.])
    outputs = [compare(geo,q,y,base) for q in (a,b)]
    for name in outputs[0][0]:
        np.testing.assert_array_equal(outputs[0][0][name],outputs[1][0][name])
    for name in outputs[0][1]:
        for va,vb in zip(outputs[0][1][name],outputs[1][1][name],strict=True):
            assert va.data.tobytes()==vb.data.tobytes()
            assert va.indices.tobytes()==vb.indices.tobytes()
    for key in outputs[0][2]:
        for attr in ("h","z"):
            assert getattr(outputs[0][2][key],attr).tobytes()==getattr(outputs[1][2][key],attr).tobytes()
    with pytest.raises(ValueError,match="only allowed"):
        BlindLP(2,denied=[label],writable_probe=probe,phase="source")


def test_spawn_lp_can_start_inside_inherited_landlock(tmp_path):
    label, output = tmp_path / "synthetic-label", tmp_path / "probe"
    label.write_text("0\n")
    output.write_text("unchanged")
    script = """
import sys
from pathlib import Path
import numpy as np
src, label, probe = map(Path, sys.argv[1:])
sys.path.insert(0, str(src))
from assets import POOL
from graphcpf_protection import allow_reads, check_denied, runtime_paths
from transport import BlindLP, EdgeRows

allow_reads([*runtime_paths(), *src.glob('*.py'), POOL / 'src/graphcpf_protection.py'], [])
check_denied([label])
edge = EdgeRows(np.array([[[0.], [1.]]]), (((), ()),), ((),))
with BlindLP(2, denied=[label], writable_probe=probe, phase='blind') as pool:
    matches, _ = pool.solve('synthetic-blind', [(1, 2), (2, 3)], dict.fromkeys((1, 2, 3), edge), .1)
    assert list(matches) == [(1, 2), (2, 3)]
    assert all(r.quality == 1. for r in matches.values())
"""
    subprocess.run([sys.executable, "-sB", "-c", script, str(ROOT / "src"), str(label), str(output)],
                   env=worker_environment(), check=True)
    assert output.read_text() == "unchanged"


def fixture(work, receipts, *, reverse_domains=()):
    work.mkdir(mode=0o700)
    receipts.mkdir(mode=0o700)
    synthetic = plan()
    labels = [i % 2 for i in range(16)]
    for domain in reverse_domains:
        labels[4*domain:4*domain+4] = labels[4*domain:4*domain+4][::-1]
    for domain in synthetic["domains"]:
        ids = np.arange(4*domain,4*domain+4)
        graph = [toy_graph(1+(i%3), int(i)) for i in ids]
        (work/f"fixture-M{domain}.pt").write_bytes(graph_bytes(graph,ids,"fixture",domain))
    raw = work / "Mutagenicity_graph_labels.txt"
    raw.write_text("".join(f"{v}\n" for v in labels))
    raw.chmod(0o600)
    synthetic.update(synthetic=True, raw=str(work), graph_count=16, settings={**synthetic["settings"], "epochs":2},
                     rosters={str(d): list(range(4*d,4*d+4)) for d in range(4)})
    return synthetic


@pytest.mark.parametrize("width", [64, 128])
def test_multicolumn_discrete_and_continuous_cavity(width):
    model = SourceGINE([14, 3], [3, 2], width, continuous_scale=(2., 3.)).freeze()
    edges = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 2, 0, 0, 1]])
    discrete = torch.tensor([[0, 1], [1, 0], [2, 1]] * 2)
    continuous = torch.tensor([[.2, .3], [.6, .5], [.8, .1]] * 2)
    graph = Graph.from_records(torch.tensor([[0, 1], [2, 0], [3, 2]]), edges,
                               EdgeAttributes(discrete, continuous))
    r = model.nodes(graph.x, None)
    replacement = torch.linspace(-1., 1., width)
    actual = general_center(model, r, graph.edge_index, graph.edge_attr, replacement)
    for i, center in enumerate(actual.centers):
        masked = r.clone()
        masked[center] = replacement
        expected = model.forward_from_node_emb(masked, graph.edge_index, graph.edge_attr,
                                                torch.zeros(len(r), dtype=torch.long))[center]
        torch.testing.assert_close(actual.masked[i], expected, atol=1e-5, rtol=0.)


def test_label_boundary_rejects_forbidden_source_and_score_paths(tmp_path, monkeypatch):
    work, receipts = tmp_path / "work", tmp_path / "receipts"
    cfg = fixture(work, receipts)
    forbidden = tmp_path / "forbidden"
    forbidden.mkdir()
    external = forbidden / "Mutagenicity_graph_labels.txt"
    external.write_text("0\n")
    external.chmod(0o600)

    def unexpected(*_):
        raise AssertionError("a reader was reached")

    monkeypatch.setattr(workflow, "read_labels", unexpected)
    changed = {**cfg, "raw": str(forbidden)}
    for operation in (lambda c: workflow.label_prepare(c, work, receipts, {}),
                      lambda c: workflow.score(c, work, work / "reports", receipts, "0" * 64, verify=False)):
        with pytest.raises(PermissionError, match="synthetic labels"):
            operation(changed)
    owned = work / external.name
    owned.unlink()
    owned.symlink_to(external)
    with pytest.raises(PermissionError, match="regular file"):
        workflow.authorized_labels(cfg, work)
    owned.unlink()
    os.link(external, owned)
    with pytest.raises(PermissionError, match="hardlinks"):
        workflow.authorized_labels(cfg, work)
    owned.unlink()
    monkeypatch.setattr(workflow, "REGISTERED_RAW_ROOT", work)
    with pytest.raises(PermissionError, match="synthetic labels"):
        workflow.authorized_labels(cfg, work)


def test_pre_release_admission_fails_closed_for_incomplete_evidence(tmp_path):
    from gates import admit_review

    cfg = plan()
    logs, receipts = tmp_path / "logs", tmp_path / "receipts"
    logs.mkdir()
    receipts.mkdir(mode=0o700)
    body = {"result": "passed", "code": {}, "history": {}, "logs": {}}
    workflow.write_json(logs / "pre_release.json", body)
    sha = workflow.digest(logs / "pre_release.json")
    workflow.exclusive(receipts / "review.sha256", (sha + "\n").encode())
    with pytest.raises(PermissionError, match="required gate inventory"):
        admit_review(cfg, logs, receipts, sha, {}, {})
    receipts.chmod(0o755)
    with pytest.raises(ValueError, match="private mode"):
        preflight.external_directory(receipts, empty=False)


def test_legacy_margin_nll_and_ipc_deadline():
    margin = np.array([32., -32.])
    probability = np.array([1., 0.])
    labels = np.array([0, 1])
    assert metrics(probability, labels, margin=margin)["nll"] == pytest.approx(32.)
    assert metrics(probability, labels)["nll"] < 28.

    class Unresponsive:
        def poll(self, timeout):
            assert timeout > 0
            return False

    with pytest.raises(TimeoutError, match="response deadline"):
        receive(Unresponsive())


def test_runtime_projection_and_deadline_margins():
    from gates import lp_deadline_evidence, runtime_projection

    config = plan()
    probe = {"throughput": 100., "full_target_max_edges": 112, "probe_target_max_edges": 106,
             "timings": {"TT/128": {"p90": .36, "maximum": 2.42}}}
    blind = [{"wall_seconds": 9., "complete_non_lp_seconds": 8.,
              "lp": {f"D{w}/M{t}": probe.copy() for w in (64, 128) for t in config["domains"] if t != s}}
             for s in config["domains"]]
    blind[1]["lp"]["D64/M0"]["timings"] = {"TT/128": {"p90": 1.18, "maximum": 2.42}}
    deadlines = lp_deadline_evidence(config, blind)
    assert deadlines["pass"] and len(deadlines["projections"]) == 24
    assert deadlines["worst_unit"] == "D64/M1->M0"
    expected = config["counts"][0] * 48 * (1.18 / 8) * (112 / 106) ** 2
    row = deadlines["projections"][deadlines["worst_unit"]]
    assert row["upper_seconds"] == pytest.approx(expected)
    assert row["upper_with_margin_seconds"] == pytest.approx(1.25 * expected)
    assert 1800 < row["upper_with_margin_seconds"] < deadlines["unit_timeout_seconds"]
    assert row["batch_with_margin_seconds"] == pytest.approx(1.25 * 12 * 2.42 * (112 / 106) ** 2)
    sources = [{"wall_seconds": 10.}] * 4
    breakdown, phases = runtime_projection(config, sources, blind, [10., 9.], {"freeze": 15.},
                                            deadlines["projections"])
    assert phases["upper_seconds"] == pytest.approx(
        1.25 * (30. + 24. + max(item["LP_3_seeds"] for item in breakdown) + 15. + 120.))
    assert phases["upper_seconds"] > config["benchmark"]["runtime_planning_warning_seconds"]
    blind[1]["lp"]["D64/M0"]["timings"] = {"TT/128": {"p90": 2., "maximum": 3.}}
    assert not lp_deadline_evidence(config, blind)["pass"]
    blind[1]["lp"]["D64/M0"]["timings"] = {"TT/128": {"p90": 1.18, "maximum": 12.}}
    assert not lp_deadline_evidence(config, blind)["pass"]


def test_prepare_source_creates_private_atomic_shards(tmp_path):
    work, receipts = tmp_path / "work", tmp_path / "receipts"
    config = fixture(work, receipts)
    workflow.write_json(work / "plan.json", config)
    graph_hashes = {}
    for domain in config["domains"]:
        ids = np.asarray(config["rosters"][str(domain)])
        path = workflow.phase_paths(work, domain, "source_graphs")
        path.parent.mkdir(parents=True)
        path.write_bytes(graph_bytes([toy_graph(1) for _ in ids], ids, "source_graphs", domain))
        graph_hashes[str(domain)] = workflow.digest(path)
    workflow.write_json(receipts / "source-graphs.json", graph_hashes)
    assert not (work / "labels").exists()
    launcher(work, receipts, "cpu", released=False, serial=True, workers=1)("prepare-source")
    shard_dir = work / "labels"
    assert stat.S_IMODE(shard_dir.stat().st_mode) == 0o700
    assert {p.name for p in shard_dir.iterdir()} == {f"M{s}.json" for s in config["domains"]}
    for domain in config["domains"]:
        shard = workflow.labels_path(work, domain)
        assert stat.S_IMODE(shard.stat().st_mode) == 0o600
        assert load_json(shard) == {"source": domain, "ids": config["rosters"][str(domain)],
                                   "labels": [0, 1, 0, 1]}
    verify_prepared(work, receipts, config)
    shard_dir.chmod(0o755)
    with pytest.raises(PermissionError, match="invalid label shard directory"):
        verify_prepared(work, receipts, config)


@pytest.fixture(scope="module")
def synthetic_chains(tmp_path_factory):
    directory = tmp_path_factory.mktemp("chains")
    result = {}
    for mode, device, serial, altered in (
        ("cpu","cpu",True,()),("cuda_parallel","cuda",False,()),("cuda_serial","cuda",True,()),
        ("permuted","cpu",True,(1,)),
    ):
        root, receipt = directory / mode, directory / (mode+"-receipts")
        config = fixture(root,receipt,reverse_domains=altered)
        sha = run_chain(root,receipt,config,device=device,serial=serial,workers=2 if not serial else 1)
        result[mode] = (root,receipt,config,sha)
    return result


def test_isolated_end_to_end_cpu_cuda_and_tampering(synthetic_chains, monkeypatch):
    cpu, receipts, cfg, seal = synthetic_chains["cpu"]
    parallel, parallel_r, parallel_cfg, parallel_sha = synthetic_chains["cuda_parallel"]
    serial, serial_r, serial_cfg, serial_sha = synthetic_chains["cuda_serial"]
    altered, altered_r, altered_cfg, altered_sha = synthetic_chains["permuted"]
    for root, note, plan_, sha in synthetic_chains.values():
        sealed = load_json(root/"reports/blind_manifest.json")
        assert sealed["predictions"] == 1692 and sealed["units"] == 36 and sealed["widths"] == [64,128]
        assert len(load_json(root/"reports/results_aggregate.json")["models"]["D64/V6"]["acc"]) == 19
        assert len(load_json(root/"reports/results_aggregate.json")["comparisons"]) == 6
        assert len(load_json(note/"scored.json")) == 4
        training_file = root / workflow.SOURCE_TRAINING
        ready = load_json(note / "source-ready.json")
        assert set(ready) == {"assets", "source_training_sha256", "temperature_cards", "prepared_sha256"}
        assert ready["source_training_sha256"] == workflow.digest(training_file)
        assert stat.S_IMODE(training_file.stat().st_mode) == 0o600
        training = load_json(training_file)
        assert len(training) == 24
        assert training == load_json(root / "reports/diagnostic_summary.json")["source_training"]
        for source in plan_["domains"]:
            for key, row in load_json(root / "source" / f"M{source}" / "index.json")["diagnostics"].items():
                assert training[key] == row
    for f in sorted((parallel/"source").glob("M*/D*.pt")):
        other = serial / f.relative_to(parallel)
        assert f.read_bytes()==other.read_bytes()
    for f in sorted((parallel/"blind").glob("M*/D*.net")):
        assert f.read_bytes()==(serial/f.relative_to(parallel)).read_bytes()
    for f in sorted((parallel/"blind").glob("M*/D*.json")):
        assert load_json(f)["prob"]==load_json(serial/f.relative_to(parallel))["prob"]
    unaffected = [f for source in (0, 2, 3) for f in (cpu / "blind" / f"M{source}").glob("D*.json")]
    assert len(unaffected) == 54
    for f in unaffected:
        assert load_json(f)["prob"]==load_json(altered/f.relative_to(cpu))["prob"]
    original = load_json(cpu / workflow.SOURCE_TRAINING)
    permuted = load_json(altered / workflow.SOURCE_TRAINING)
    changed = {key for key in original if original[key] != permuted[key]}
    assert changed == {key_path(seed, 1, width) for seed in cfg["seeds"] for width in (64, 128)}

    def label_probe(*args):
        raise AssertionError("a failure reached the label reader")
    monkeypatch.setattr(workflow,"read_labels",label_probe)
    sha_path = receipts/"blind.sha256"
    shard = cpu/"labels/M0.json"
    model = cpu/key_path(0,0,64)
    predicted = cpu/"blind/M0/D64-0-M0-M1.json"
    report = cpu/"reports/REPORT.md"
    cross = cpu / "cross/0-M0-M1.json"
    operator = receipts / "operator-blind.sha256"
    for path in (sha_path, operator, shard, model, predicted, report, cross,
                 receipts / "source-ready.json", cpu / "reports/diagnostic_summary.json"):
        prior = path.read_bytes()
        try:
            path.write_bytes(prior + b"X")
            with pytest.raises((ValueError, PermissionError)):
                workflow.score(cfg,cpu,cpu/"reports",receipts,seal,verify=True)
        finally:
            path.write_bytes(prior)
    mode = shard.stat().st_mode
    try:
        shard.chmod(0o644)
        with pytest.raises(PermissionError):
            verified_blind(cfg,cpu,cpu/"reports",receipts,seal)
    finally:
        shard.chmod(mode & 0o777)
    removed = predicted.with_suffix(".hidden")
    predicted.rename(removed)
    try:
        with pytest.raises(ValueError, match="expected a regular"):
            verified_blind(cfg,cpu,cpu/"reports",receipts,seal)
    finally:
        removed.rename(predicted)
    own, other = load_json(predicted), load_json(cpu/"blind/M0/D128-0-M0-M1.json")
    with pytest.raises(ValueError,match="cross-width"):
        cross_width(own,{**other,"ids":other["ids"][::-1]})
    rows={(i,0,1):0. for i in range(3)}
    draws=np.random.default_rng(81011).integers(3,size=(4,2000,3))
    assert summarize(rows,[(0,1)],draws,"acc",paired=True)["ci"]==[0.,0.]


def test_source_training_denials_and_freeze_tampering(synthetic_chains):
    work, receipts, cfg, _ = synthetic_chains["cpu"]
    training = work / workflow.SOURCE_TRAINING
    script = """
import sys
from pathlib import Path
src, work, receipts, leaked = map(Path, sys.argv[1:])
sys.path.insert(0, str(src))
import workflow

real_guard = workflow.guard
def allow_leak(readable, output, denied, **kwargs):
    real_guard([*readable, leaked], output, denied, **kwargs)
workflow.guard = allow_leak
try:
    workflow.role_worker(workflow.load_json(work / "plan.json"), work, receipts, 0, "blind", "cpu", 1)
except PermissionError as error:
    assert str(error) == f"Landlock permitted protected access at {leaked}"
else:
    raise AssertionError("blind worker omitted a training diagnostics denial probe")
"""
    output = work / "blind/M0"
    saved = work / "blind/M0-saved"
    output.rename(saved)
    try:
        for leaked in (training, work / "source/M1/index.json"):
            subprocess.run([sys.executable, "-sB", "-c", script, str(ROOT / "src"), str(work),
                            str(receipts), str(leaked)], env=worker_environment(), check=True)
            output.rmdir()
    finally:
        if output.exists() and not any(output.iterdir()):
            output.rmdir()
        saved.rename(output)

    cross = work / "cross"
    saved = work / "cross-saved"
    cross.rename(saved)
    original = training.read_bytes()
    try:
        training.write_bytes(original + b" ")
        failed = subprocess.run([sys.executable, "-sB", str(ROOT / "src/worker_entry.py"), "freeze",
                                 "--work", str(work), "--receipts", str(receipts), "--device", "cpu"],
                                env=worker_environment(), capture_output=True, text=True)
        assert failed.returncode == 1 and "SHA-256 mismatch" in failed.stderr
        assert workflow.SOURCE_TRAINING in failed.stderr
        assert not any(cross.iterdir())
    finally:
        training.write_bytes(original)
        if cross.exists() and not any(cross.iterdir()):
            cross.rmdir()
        saved.rename(cross)


def test_tampered_pinned_historical_pair_fails_before_forward(tmp_path, monkeypatch):
    cfg = plan()
    archive = cfg["pooled_adapt"]["0-M0-M1"][0]
    path = tmp_path / archive
    path.parent.mkdir(parents=True)
    path.write_bytes(b"synthetic archived weight")
    cfg["pooled_adapt"]["0-M0-M1"] = [archive, workflow.digest(path)]
    monkeypatch.setattr(assets, "EXPERIMENTS", tmp_path)
    path.write_bytes(b"tampered synthetic archived weight")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        target_archive(cfg, 0, 0, 1, np.array([4, 5]))


def test_landlock_cross_directory_rename_is_denied(tmp_path):
    start, stop = tmp_path / "a", tmp_path / "b"
    start.mkdir()
    stop.mkdir()
    script = """
import errno, os, sys
from pathlib import Path
sys.path.append(sys.argv[3])
from graphcpf_protection import allow_reads
a,b = map(Path,sys.argv[1:3])
f=a/'source'
f.write_bytes(b'a')
allow_reads([a,b],[a,b])
try:
    f.rename(b/'dest')
except OSError as e:
    assert e.errno == errno.EXDEV
else:
    raise AssertionError('cross-directory move was allowed')
"""
    subprocess.run([sys.executable, "-sB", "-c", script, str(start), str(stop),
                    str(REPO / "experiments/GraphCPF-pool-readout/src")], env=worker_environment(), check=True)
    assert (start/"source").read_bytes()==b"a" and not (stop/"dest").exists()
