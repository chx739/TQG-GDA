"""Run once per registered dataset, from a private /tmp workspace."""

import os
import subprocess
import sys
import pytest
from registry import (
    P,
    ID,
    NCI,
    PREFIX,
    HERE,
    ROOT,
    REPO,
    unit,
    np,
    torch,
    read,
    digest,
    encode,
    sha,
    snapshot,
)
from inputs import Backbone, fixture, labels
from base import unpack, source, build_source
from graphcpf_data import batch_graphs
from graphcpf_context import single_center
from graphcpf_train import schedule
from support import matrix
from accounts import overlap
from common import load, blob
from stages import Workflow, one
from ledger import BANDS, MEASURES
from transfer import packed

sys.path.insert(0, str(ROOT / "tests"))
from test_graphcpf_v8 import (
    test_wrong_key_missing_drift_and_atomic,
    test_gpu_selection,
    test_inventory_resamples_both_queries,
    test_svec_and_edges,
    test_block_capacity_reverse_zero,
    test_centering_and_shared_scale,
    test_endpoints_ties_indegree_hub_empty,
    test_balancing_gradient_and_regularization,
    test_ablations_missing_and_failure,
    test_evidence_bound_prior,
    test_cluster_bootstrap_and_ties,
)


def call(*args, workers=1, fail=False):
    cmd = [sys.executable, "-B", "-u", str(HERE / "entry.py"), *map(str, args)]
    result = subprocess.run(cmd, env={**os.environ, "V8_LP": str(workers)}, capture_output=True, text=True)
    log = result.stdout + result.stderr
    if (result.returncode != 0) != fail:
        pytest.fail(log[-5000:])
    if fail:
        assert "LABEL GATE PASSED" not in log
    return log


def test_public_preflight():
    import json

    log = subprocess.check_output(
        ["python3", "-B", "scripts/experiment.py", "GraphCPF-v8", "preflight", "--dataset", ID],
        cwd=REPO,
        text=True,
    )
    row = json.loads(next(line[10:] for line in log.splitlines() if line.startswith("PREFLIGHT ")))
    assert row["inputs"] == (7 if NCI else 8) and row["sources"] == (12 if NCI else 0)
    assert row["networks"] == (36 if NCI else 0)
    assert [d["graphs"] for d in row["domains"]] == P["counts"]
    assert row["snapshot"] == sha(encode(snapshot())) and row["probes"]["denied"] > 0
    print(row["snapshot"], row["domains"])


def test_external_table_and_overlap():
    from common import SPEC

    table = SPEC["disrfm_table22"]["directions"]
    assert len(table) == 12 and len(BANDS) == 19 and f"{PREFIX}0->{PREFIX}1" in BANDS
    assert table["M0->M1"]["DisRFM-H"]["mean_pct"] == (70.2 if NCI else 77.0)
    row = dict(prob=dict(C=[0] * 6, Full=[1, 1, 0] * 2, Damp=[1, 0, 1] * 2))
    assert overlap(row, np.array([0, 0, 0, 1, 1, 1])) == {
        k: dict(both=1, Full_only=1, Damp_only=1) for k in ("corrected", "broken")
    }


def test_source_only_encoding_and_cavity():
    src = unpack(fixture(0))
    model = Backbone(src).freeze()
    batch = batch_graphs(src, "cpu")
    x = model.encode_inputs(batch)
    expected = model.nodes(batch.x[:, :1].long(), None)
    assert not model.edges.embeddings and P["transport"] == dict(node_types=[0], bond_types=[])
    if not NCI:
        v = batch.x[:, 1]
        assert torch.equal(model.moments, torch.stack((v.mean(), v.std(correction=0))))
        assert model.projection.bias is None
        expected += model.projection(((v - v.mean()) / v.std(correction=0))[:, None].float())
        moments = model.moments.clone()
        model.encode_inputs(batch_graphs(unpack(fixture(3)), "cpu"))
        assert torch.equal(moments, model.moments)
        for g in src:
            g.x[:, 1] = 3.0
        assert Backbone(src).moments[1].item() == 1e-6
    assert torch.equal(expected, x)
    replacement = x.mean(0)
    context = single_center(model, x, batch.edge_index, batch.edge_attr, replacement)
    for j, masked in zip(context.centers, context.masked):
        copied = x.clone()
        copied[j] = replacement
        full = model.forward_from_node_emb(copied, batch.edge_index, batch.edge_attr, batch.batch)
        torch.testing.assert_close(full[j], masked, atol=2e-6, rtol=2e-6)


def test_source_identity_and_schedule():
    src = fixture(0)
    y = np.arange(12) % 2
    row = build_source(src, y, 0, 0, "cpu", True)
    base = source(row, src, 0, 0, "cpu")
    assert 0.1 <= base.temperature <= 10
    assert sorted(j for fold in row["diagnostics"]["fold_fits"] for j in fold["validation"]) == list(
        range(12)
    )
    for args in ((src, 1, 0), (fixture(1), 0, 0), (src, 0, 1)):
        with pytest.raises(ValueError):
            source(row, *args, "cpu")
    assert P["settings"]["epochs"] == 100 and len(list(schedule(278, P["settings"], [0, 1, 2], 279))) == 500
    assert len(list(schedule(128, P["settings"], [0, 1, 2], 129))) == 300
    with pytest.raises(ValueError):
        matrix([[0, 1, 0.1], [0, 1, 0.2]], (2, 2), False)


def test_label_roster_before_read(tmp_path, monkeypatch):
    import stages

    flow = Workflow(tmp_path / "r", "cpu")
    flow.execute("init")
    flow.execute("prepare-graphs")
    flow.restore("prepare-source")

    def reject(*args):
        raise AssertionError("reader reached")

    monkeypatch.setattr(stages, "labels", reject)
    for s in range(4):
        (flow.work / f"shard{s}").mkdir(mode=0o700)
        k = f"graphs{s}/graphs.pt"
        p = flow.work / k
        data = load(p)
        for ids in (fixture((s + 1) % 4)["ids"], data["ids"][::-1]):
            p.write_bytes(blob(dict(data, ids=ids)))
            flow.files[k] = digest(p)
            flow.ids[s] = ids

            def check():
                try:
                    flow.shard_job(s)
                except ValueError as err:
                    return str(err)
                raise AssertionError("roster accepted")

            assert one("substitution", check) == "unregistered source graph order"
            assert not (flow.work / f"shard{s}/labels").exists()


def test_graph_label_mapping(tmp_path):
    p = tmp_path / "classes"
    p.write_text("".join(f"{i}\n" for i in P["graph_classes"]))
    assert labels(p, [1, 0], [1, 0], 2).tolist() == [1, 0]
    with pytest.raises(ValueError):
        labels(p, [0, 1], [1, 0], 2)


@pytest.fixture(scope="module")
def cpu_runs(tmp_path_factory):
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path_factory.mktemp("independent")
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(cycle, root / k, "cpu", n, permute)
            for k, n, permute in [("a", 1, False), ("b", 2, False), ("c", 1, True)]
        ]
        yield root, jobs


def test_cuda_geometry():
    import json

    log = call("geometry", workers=2)
    print(log)
    rows = [
        v
        for line in log.splitlines()
        if line.startswith("GEOMETRY ")
        for v in json.loads(line[9:])["units"].values()
    ]
    assert len(rows) == (36 if NCI else 12)
    for row in rows:
        assert row["source"]["conservation"] <= 1e-10 and row["target"]["conservation"] <= 1e-10
        audit = row["audit"]
        if NCI:
            assert audit["Relation"]["absolute"] < 1e-6 and audit["C_forward"]["absolute"] < 1e-6
            for k in ("TS", "TT"):
                assert audit[k]["new"] == 32 and audit[k]["Q_error"] <= 1e-8
        else:
            assert audit["new"] >= 64 and max(audit["violation"], audit["gap"]) <= 1e-8


def cycle(root, mode, n, permute):
    root.mkdir(mode=0o700)
    log = call(
        "automatic",
        "--mode",
        mode,
        "--digest-dir",
        root / "r",
        *(["--permute"] if permute else []),
        workers=n,
    )
    print(log)
    assert log.count("rescored=True") == 1
    report = root / "reports"
    manifest = read(report / "blind_manifest.json")
    assert len(manifest["weights"]) == 96 and len(manifest["unit_weights"]) == 36
    assert all(p["denied"] > 0 for rows in manifest["probes"].values() for p in rows)
    agg = read(report / "results_aggregate.json")
    assert len(agg["models"]) == 15 and len(agg["paired"]) == 29 and len(agg["gates"]) == 4
    assert len(agg["accounts"]) == 6 and sum(map(len, agg["external"].values())) == 18
    assert all(
        set(row) == set(MEASURES) and all(len(x) == 19 for x in row.values())
        for row in agg["paired"].values()
    )
    assert len(read(report / "scored_diagnostics.json")) == 36
    assert all("joint" in row for row in read(report / "scored_diagnostics.json").values())
    files = manifest["files"]
    for k in files:
        if k.endswith(".base") and k.startswith("blind"):
            row = load(root / "work" / k)
            assert set(row["states"]) == {"B_pair", "C"}
            for ts, tt in row["networks"]:
                packed(ts, (12, 12), False)
                packed(tt, (12, 12), True)
    return {k: v for k, v in files.items() if not k.endswith(".diag")}


def tamper(root, mode):
    d = digest(root / "reports/blind_manifest.json")
    args = ["verify", "--mode", mode, "--digest-dir", root / "r", "--blind-sha256"]
    call(*args, "0" * 64, fail=True)
    for path in [
        "work/shard0/labels",
        "r/prepare-source.json",
        "work/blind0-1.0/" + unit(0, 0, 1) + ".pred",
        "reports/results_units.json",
        "r/score.json",
        "work/source0.0/0-" + PREFIX + "0.base",
    ]:
        p = root / path
        original = p.read_bytes()
        p.write_bytes(original + b" ")
        try:
            call(*args, d, fail=True)
        finally:
            p.write_bytes(original)
    assert "rescored=True" in call(*args, d)


@pytest.mark.parametrize("mode", ["cuda", "cpu"])
def test_complete_cycle(tmp_path, mode, request):
    if mode == "cpu":
        tmp_path, jobs = request.getfixturevalue("cpu_runs")
        first, second, third = [j.result() for j in jobs]
    else:
        first = cycle(tmp_path / "a", mode, 1, False)
        second = cycle(tmp_path / "b", mode, 2, False)
    assert first == second
    for k in ("results_units.json", "results_aggregate.json", "REPORT.md", "scored_diagnostics.json"):
        assert digest(tmp_path / "a/reports" / k) == digest(tmp_path / "b/reports" / k)
    if mode == "cuda":
        third = cycle(tmp_path / "c", mode, 1, True)
    assert third["shard0/labels"] != first["shard0/labels"]
    for k, v in first.items():
        if not k.startswith(("shard0/", "source0.", "blind0-")):
            assert third[k] == v, k
    tamper(tmp_path / "a", mode)


def test_dense_transport_dual_and_spawn():
    from exact import certified, primal, Pool
    from registry import PLAN, RAW
    from transport import EdgeRows

    rng = np.random.default_rng(81011)
    for reward in [rng.uniform(-0.1, 1, (17, 19)), np.ones((18, 21)), rng.uniform(size=(24, 15))]:
        a, b = 1 / 32, 1 / 25
        x = certified(reward, a, b)
        assert abs(x.quality - primal(reward, a, b).quality) <= 1e-10
        assert abs(x.quality - certified(reward.T, b, a).quality) <= 1e-10
        assert max(x.violation, x.gap) <= 1e-8
    rows = {
        i: EdgeRows(0.01 * rng.normal(size=(17, 2, 16)), (((1,), (1,)),) * 17, ((),) * 17) for i in range(4)
    }
    comparisons = []
    for count in (1, 2):
        with Pool(count, denied=[RAW], writable_probe=PLAN, phase="blind") as pool:
            answers, _ = pool.solve(
                "test", [(0, 1), (3, 2), (1, 0), (1, 3)], rows, 1.0, reverse_submission=count == 2
            )
            assert list(answers) == [(0, 1), (1, 3), (2, 3)]
            comparisons.append(answers)
    assert comparisons[0] == comparisons[1]
