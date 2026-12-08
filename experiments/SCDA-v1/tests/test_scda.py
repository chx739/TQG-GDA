"""Synthetic SCDA regression tests. Real Mutagenicity graph label records are never opened."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import scda_blind as blind
import scda_core as core
import scda_data as data
import scda_entry as entry
import scda_label_io as label_io
from scda_model import SourceGINE, extract_frozen, fit_source
import scda_pipeline as pipeline
import scda_score as score


@pytest.fixture(scope="session", autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@pytest.fixture
def plan():
    result = pipeline.load_plan(ROOT)
    result["algorithm"].update(outer_steps=4, snapshots=[0, 2, 4], pair_count=64)
    result["diagnostic"].update(fit_steps=12, bootstrap_replicates=100)
    return result


def synthetic_unit(plan, identity=(0, 0, 1), constant_target=False, same_weight=False):
    rng = np.random.default_rng(4186)
    h = [rng.normal(size=(n, 6)) for n in (28, 12, 32)]
    sizes = [rng.integers(3, 14, size=(n, 2)) for n in (28, 12, 32)]
    sizes[0][0, 1] = 0
    sizes[2] += 16
    y = tuple((x[:, 0] + 0.3 * x[:, 1] > 0).astype(int) for x in h)
    weights = np.array([[0.1, 0.3, 0.9, 0.2, 0.7, 0.5], [0.9, 1.3, 0.1, -0.6, -0.7, 0.5]])
    if constant_target:
        h[2][...] = h[2][0]
    if same_weight:
        weights[1] = weights[0]
    return core.make_unit(h, sizes, y[:2], weights, [-0.8, 0.1], plan, identity), y[2]


def test_real_feature_pins_and_rosters():
    plan = pipeline.load_plan(ROOT)
    repo = ROOT.parents[1]
    assert len(pipeline.check_pins(repo, plan)) == 8
    assert len(pipeline.units(plan)) == 36
    assert len(plan["seeds"]) * len(plan["domains"]) == 12
    domains = data.read_domains(repo, plan)
    assert [len(roster) for roster in domains] == [1084, 1084, 1084, 1085]
    _, sizes = data.read_graphs(plan, np.concatenate(domains))
    ranges = [(min(sizes[i][1] for i in r), max(sizes[i][1] for i in r)) for r in domains]
    assert ranges == [(38, 112), (28, 38), (19, 28), (3, 19)]


def example_graphs():
    from torch_geometric.data import Data

    graphs = {}
    for i in range(24):
        n = 2 + i % 4
        nodes = torch.arange(n - 1)
        forward = torch.stack((nodes, nodes + 1))
        edge_index = torch.cat((forward, forward.flip(0)), dim=1)
        graphs[i] = Data(x=F.one_hot((torch.arange(n) + i) % 14, 14).float(),
                         edge_index=edge_index, edge_attr=F.one_hot(torch.arange(2 * (n - 1)) % 3, 3).float())
    return graphs


def test_source_gine_uses_three_layers_and_sum_pool(plan):
    from torch_geometric.data import Batch
    from torch_geometric.nn import GINEConv

    model = SourceGINE(plan["source_train"]).double().eval()
    assert len(model.layers) == 3 and all(isinstance(layer, GINEConv) for layer in model.layers)
    assert [layer.nn[0].in_features for layer in model.layers] == [14, 128, 128]
    assert all(layer.nn[-1].out_features == 128 and layer.lin.in_channels == 3 for layer in model.layers)
    assert (model.readout.in_features, model.readout.out_features) == (128, 2)
    batch = Batch.from_data_list(list(example_graphs().values()))
    batch.x, batch.edge_attr = batch.x.double(), batch.edge_attr.double()
    with torch.inference_mode():
        x = batch.x
        for layer in model.layers:
            x = layer(x, batch.edge_index, batch.edge_attr).relu()
        expected = torch.stack([x[batch.batch == i].sum(dim=0) for i in range(batch.num_graphs)])
        assert torch.allclose(model.embed(batch), expected, rtol=0, atol=1e-12)
        assert torch.equal(model(batch), model.readout(model.embed(batch)))


@pytest.mark.skipif(os.environ.get("SCDA_TEST_CUDA") != "1", reason="requires a prechecked idle CUDA device")
def test_cuda_fused_fp32_source_training_and_fp64_frozen_inference(plan, monkeypatch):
    assert torch.cuda.is_available()
    config = {**plan["source_train"], "max_epochs": 2, "patience": 1, "batch_size": 8}
    graphs = example_graphs()
    roster = np.arange(len(graphs))
    labels = {i: i % 2 for i in graphs}
    original = torch.optim.Adam
    called = []

    def inspect_optimizer(params, **kwargs):
        called.append(kwargs)
        assert torch.get_float32_matmul_precision() == "high"
        params = list(params)
        assert all(p.dtype == torch.float32 and p.is_cuda for p in params)
        return original(params, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", inspect_optimizer)
    torch.use_deterministic_algorithms(False)
    try:
        state = fit_source(graphs, roster, labels, config, 0, "cuda")
    finally:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
    assert called and called[0]["fused"] is True
    assert set(state["fit"]).isdisjoint(state["val"])
    assert sorted(state["fit"] + state["val"]) == list(roster)
    assert all(v.dtype == torch.float32 for v in state["state"].values())
    a = extract_frozen(list(graphs.values()), state["state"], config, "cuda")
    b = extract_frozen(list(graphs.values()), state["state"], config, "cuda")
    assert all(x.dtype == torch.float64 and torch.isfinite(x).all() and torch.equal(x, y) for x, y in zip(a, b))
    h, native, weight, bias = a
    assert torch.allclose(native, h @ (weight[1] - weight[0]) + bias[1] - bias[0], rtol=0, atol=1e-12)


def test_head_equivalence_coordinates_and_pair_sampling(plan):
    unit, _ = synthetic_unit(plan)
    assert unit.fallback is None
    assert max(unit.equivalence["max_margin_error_by_role"]) < 1e-12
    assert unit.equivalence["max_ce_error"] < 1e-12
    assert unit.source.z.mean(dim=0).norm() < 1e-12
    assert core.rms(unit.source.z) == pytest.approx(1)
    assert unit.target.q.norm(dim=1).max() < 1
    assert unit.s > 0 and unit.u.norm() == pytest.approx(1)
    pairs = core.sample_pairs(1084, 4096, 31)
    assert torch.equal(pairs, core.sample_pairs(1084, 4096, 31))
    assert torch.unique(pairs, dim=0).shape == (4096, 2)
    assert (pairs[:, 0] < pairs[:, 1]).all()
    assert sorted(core.sample_pairs(4, 4096, 1).tolist()) == [
        [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
    ]


@pytest.mark.parametrize("global_direction", [False, True])
def test_source_constraints_and_norm_only(plan, global_direction):
    unit, _ = synthetic_unit(plan)
    cfg = plan["algorithm"]
    shape = (len(unit.u),) if global_direction else (len(unit.u), 2)
    initial = blind.rademacher(shape, 15, 50)
    args = unit.source, unit.y, unit.s, unit.u, unit.b, cfg
    feasible, harm, gamma = core.feasible(initial, *args)
    assert 0 < gamma < 1
    assert feasible.norm() < cfg["rho"]
    assert harm.shape == (2, 2)
    assert harm.max() <= cfg["source_budget"] + 1e-10
    free, damage, ratio = core.feasible(initial, *args, constrained=False)
    assert free.norm() == pytest.approx(cfg["rho"])
    assert ratio == 1 and damage.max() > cfg["source_budget"]
    for alpha in (0.25, 0.5, 0.75):
        shrunk = core.group_harm(unit.source, unit.y, unit.s, unit.u, unit.b, alpha * free)
        assert torch.all(shrunk <= alpha * damage + 1e-12)
    m = core.central(unit.source, unit.s, unit.u, unit.b)
    for row, sign in enumerate((1, -1)):
        shifted = m + sign * core.offset(unit.source, unit.s, feasible)
        positive = (core.ce(shifted, unit.y) - core.ce(m, unit.y)).clamp_min(0)
        for label in (0, 1):
            assert harm[row, label] == pytest.approx(positive[unit.y == label].mean())


def test_e0_e1_checks_standardization_and_zero_init(plan):
    unit, y = synthetic_unit(plan)
    candidates = blind.e1(unit, plan, (0, 0, 1))
    assert len({candidates[f"scale_{i}"]["seed"] for i in (0, 1)}) == 2
    assert len({candidates[f"random_{i}"]["seed"] for i in (0, 1)}) == 2
    checks = blind.check_e0(unit, candidates, plan, (0, 0, 1))
    assert checks["status"] == "passed"
    assert checks["nonzero_init_norm"] > 0
    assert checks["zero_init_norm"] == checks["zero_init_dt"] == 0
    assert checks["affine_error"] < 1e-9
    out = score.e1_diagnostics(unit, candidates, core.tensor(y), plan)
    for candidate in out.values():
        assert sum(g["pairs"] for g in candidate["groups"].values()) == len(unit.target_pairs)
        assert sum(g["weighted_dt"] for g in candidate["groups"].values()) == pytest.approx(candidate["dt"])
        assert len(candidate["gap_strata"]) == plan["diagnostic"]["margin_gap_bins"]


def test_standardization_gradient_retains_mean_and_variance(plan):
    m = core.tensor([[-0.9, 0.4, 1.2, 3.0], [-1.2, -0.4, 0.3, 1.2], [0.5, -1.1, 1.0, 2.1]])
    m.requires_grad_()
    pairs = core.sample_pairs(4, 6, 2)
    value = core.discrepancy_terms(m, pairs, plan["algorithm"]).mean()
    grad, = torch.autograd.grad(value, m)
    assert grad.abs().min() > 0
    assert grad.sum(dim=1).abs().max() < 1e-13
    centered = m - m.mean(dim=1, keepdim=True)
    assert (grad * centered).sum(dim=1).abs().max() < 1e-11
    assert torch.autograd.gradcheck(lambda x: core.discrepancy_terms(x, pairs, plan["algorithm"]), (m,))


@pytest.mark.parametrize("constant_target,same_weight,expected", [
    (True, False, "target_reference_variance"), (False, True, "head_norm_parameterization"),
])
def test_explicit_degenerate_unit_falls_back(plan, constant_target, same_weight, expected):
    unit, _ = synthetic_unit(plan, constant_target=constant_target, same_weight=same_weight)
    frozen = blind.run_blind_unit(unit, plan, (0, 0, 1))
    assert unit.fallback == expected and frozen["e0a"]["reason"] == expected
    assert frozen["e0a"]["reference_variance_extended"] == (0.0 if constant_target else None)
    assert set(frozen["e3"]) == set(blind.E3_METHODS)
    for name, result in frozen["e3"].items():
        if constant_target and name in ("B1", "B5"):
            assert result["status"] == "trained"
        else:
            assert torch.equal(result["prediction"]["target"], unit.target.old)


def test_e2_budget_retracts_and_matches_first_crossing(plan):
    unit, _ = synthetic_unit(plan)
    pure_b = torch.zeros(len(unit.u) + 1, dtype=torch.float64)
    pure_b[-1] = 0.8
    pure_u = pure_b.clone() * 0
    pure_u[:-1] = blind.rademacher(tuple(unit.u.shape), 222, 1.0)
    pure_u[:-1] -= (pure_u[:-1] @ unit.u) * unit.u
    for gradient in (pure_b, pure_u, pure_b + pure_u):
        updates = blind.budgets_for_gradient(unit, gradient, plan["algorithm"])
        assert all(abs(x["margin_rms"] - x["budget"]) < 1e-10 for x in updates)
        for x in updates:
            before = np.linspace(0, x["eta"], 100, endpoint=False)
            for t in before:
                u = unit.u - t * gradient[:-1]
                m = core.central(unit.target, unit.s, u / u.norm(), unit.b - t * gradient[-1])
                assert core.rms(m - unit.target.old).item() < x["budget"]
    assert updates[0]["nonaffine_fraction"] > 0
    zero = blind.budgets_for_gradient(unit, pure_b * 0, plan["algorithm"])
    assert all(trial["status"] == "zero_gradient" for trial in zero)
    strict_cfg = {**plan["algorithm"], "e2_max_effective_step": 0.001}
    assert all(trial["status"] == "unreachable" for trial in blind.budgets_for_gradient(unit, pure_u, strict_cfg))


def test_e2_finite_precision_unreachable_without_aborting(plan):
    unit, _ = synthetic_unit(plan)
    huge_b = core.tensor(1e13)
    old = core.central(unit.target, unit.s, unit.u, huge_b)
    shifted = replace(unit, b=huge_b, target=replace(unit.target, old=old))
    g = torch.zeros(len(unit.u) + 1, dtype=torch.float64)
    g[-1] = 1
    updates = blind.budgets_for_gradient(shifted, g, plan["algorithm"])
    assert all(u["status"] == "numerically_unreachable" for u in updates)


def test_all_e2_directions_and_strict_diagnostic_fit(plan):
    unit, y = synthetic_unit(plan)
    identity = (0, 0, 1)
    frozen = blind.run_blind_unit(unit, plan, identity)
    fit, evaluation = score.diagnostic_split(y, 1)
    assert set(fit).isdisjoint(evaluation)
    assert sorted(np.r_[fit, evaluation]) == list(range(len(y)))
    for label in (0, 1):
        assert abs(int((y[fit] == label).sum()) - int((y[evaluation] == label).sum())) <= 1
    before = score.e2_diagnostics(unit, frozen["e2"], core.tensor(y), fit, evaluation,
                                  plan["algorithm"])["directions"]
    changed = y.copy()
    changed[evaluation] = 1 - changed[evaluation]
    after = score.e2_diagnostics(unit, frozen["e2"], core.tensor(changed), fit, evaluation,
                                 plan["algorithm"])["directions"]
    assert tuple(before) == blind.E2_METHODS
    for name, result in before.items():
        for item, changed_item in zip(result["updates"], after[name]["updates"]):
            if item["status"] != "matched":
                continue
            if name.endswith("oracle"):
                assert "target" not in item
                assert item["diag_eval_prediction"] == changed_item["diag_eval_prediction"]
            else:
                assert "target" in item
            assert "diag_eval_affine" in item
    e0 = [score.e0b(unit, core.tensor(labels), fit, evaluation, plan["diagnostic"]) for labels in (y, changed)]
    for name in ("affine_ce", "linear_ce", "linear_rank", "free_norm_ce"):
        assert e0[0][name]["diag_eval_prediction"] == e0[1][name]["diag_eval_prediction"]


def test_e3_controls_are_complete_and_b5_uses_only_source(plan, monkeypatch):
    unit, _ = synthetic_unit(plan)
    identity = (0, 0, 1)
    lookups = []
    original = blind.feasible

    def trace(a, src, y, *args, **kwargs):
        lookups.append((src, kwargs.get("constrained", args[5] if len(args) > 5 else True)))
        return original(a, src, y, *args, **kwargs)

    monkeypatch.setattr(blind, "feasible", trace)
    result = blind.run_blind_unit(unit, plan, identity)["e3"]
    assert set(blind.E3_METHODS) <= set(result)
    assert result["B0"]["status"] == "original" and not result["B0"]["trajectory"]
    for name, entry in result.items():
        if name == "B0":
            continue
        assert entry["status"] == "trained"
        assert len(entry["trajectory"]) == 4
        assert list(entry["snapshots"]) == ["0", "2", "4"]
        assert entry["snapshots"]["4"]["u"].norm() == pytest.approx(1)
    assert result["B1"]["inner_seconds"] == 0.0
    assert result["B2"]["trajectory"][0]["opponent"]["norm"] != result["B2"]["trajectory"][1]["opponent"]["norm"]
    assert result["B6"]["trajectory"][0]["opponent"]["gamma"] == 1
    assert result["B6"]["trajectory"][0]["opponent"]["source_harm"] > plan["algorithm"]["source_budget"]
    assert any(src is not unit.source and not torch.equal(src.q, unit.source.q) for src, _ in lookups)
    same_source, _ = synthetic_unit(plan, (0, 0, 2))
    altered_target = core.Graphs(same_source.target.z * 17, same_source.target.q * 0,
                                 same_source.target.old * 17)
    other = blind.train(replace(same_source, target=altered_target), "B5", plan, (0, 0, 2))
    assert torch.equal(other["snapshots"]["4"]["u"], result["B5"]["snapshots"]["4"]["u"])
    assert torch.equal(other["snapshots"]["4"]["b"], result["B5"]["snapshots"]["4"]["b"])


def test_b1_var_runs_only_after_b7_activation(plan, monkeypatch):
    unit, _ = synthetic_unit(plan)
    observed = []
    original = blind.train

    def trace(unit, method, plan, identity):
        observed.append(method)
        outcome = original(unit, method, plan, identity)
        if method == "B7":
            outcome["var_activated"] = True
        return outcome

    monkeypatch.setattr(blind, "train", trace)
    result = blind.run_blind_unit(unit, plan, (0, 0, 1))
    assert observed[-2:] == ["B7", "B1_var"]
    assert result["e3"]["B1_var"]["inner_seconds"] == 0.0
    assert result["e3"]["B1_var"]["trajectory"][0]["pool_variance"] is not None


def test_fixed_200_step_training_has_registered_snapshots():
    plan = pipeline.load_plan(ROOT)
    unit, _ = synthetic_unit(plan)
    result = blind.train(unit, "B7", plan, (0, 0, 1))
    assert result["status"] == "trained"
    assert len(result["trajectory"]) == 200
    assert list(result["snapshots"]) == ["0", "50", "100", "200"]
    assert all(abs(s["source_dt_effective_cosine"]) <= 1 for s in result["snapshots"].values())


def test_second_precision_check_keeps_stable_margin_near_floor(plan):
    a = np.nextafter(1e-5, np.inf)
    features = (np.array([[-1, 0], [1, 0]], dtype=float),) * 2 + (np.array([[-a, 0], [a, 0]]),)
    sizes = tuple(np.full((len(h), 2), 2) for h in features)
    unit = core.make_unit(features, sizes, ([0, 1], [0, 1]), [[0, 0], [1, 0]], [0, 0.5],
                          plan, (0, 0, 1))
    floor = 100 * plan["algorithm"]["eps"]
    assert unit.equivalence["reference_variance_fp64"] < floor
    assert unit.equivalence["verified_target_reference_variance"] > floor
    assert unit.fallback is None
    assert blind.train(unit, "B7", plan, (0, 0, 1))["status"] == "trained"


def test_native_source_zero_margin_is_preserved_for_b0_and_delta(plan):
    source = core.tensor([[0, -1], [0, 1]])
    target = core.tensor([[0, 1e-11], [0, 1]])
    weight = core.tensor([[1, 0], [1, 1]])
    bias = core.tensor([1e6, 1e6])
    features = [source, source, target]
    sizes = tuple(np.full((len(h), 2), 2) for h in features)
    native = [F.linear(h, weight, bias).diff(dim=1).flatten() for h in features]
    unit = core.make_unit(features, sizes, ([0, 1], [0, 1]), weight, bias, plan, (0, 0, 1), native)
    assert unit.target.old[0].item() == 1e-11
    assert unit.target.source_margin[0].item() == 0
    result = score.e3_scores(unit, {"B0": blind.baseline(unit)}, core.tensor([0, 1]))
    assert result["B0"]["target"]["acc"] == 1
    assert result["B0"]["target"]["delta_acc"] == 0


def test_scoring_handles_ties_empty_roles_and_clustered_pairing(plan):
    y = core.tensor([0, 1, 0, 1])
    old = core.tensor([0, 0, 0, 0])
    new = core.tensor([-1, 1, -1, 1])
    result = score.compared(old, new, y)
    assert result["delta_auc"] == 0.5 and result["pair_net_corrected"] == 2
    assert result["classification_corrected"] == 2
    assert score.metrics(old[:0], y[:0])["acc"] is None
    assert score.metrics(old[:1], y[:1])["auc"] is None
    rows = [
        {"seed": k, "source": 0, "target": t, "checkpoint": f"ckpt-{k}",
         "e3": {"B0": {"target": {"acc": 0.4}}, "B7": {"target": {"acc": 0.6 + 0.1 * k}}}}
        for k in (0, 1, 2) for t in (1, 2, 3)
    ]
    summary = score.paired_summary(rows, "B0", "acc", plan)
    assert summary["wins"] == summary["n_directions"] == summary["n_source_checkpoints"] == 3
    assert summary["n_units"] == 9 and summary["macro_mean_delta"] == pytest.approx(0.3)
    assert summary["cluster_bootstrap_95"][0] < 0.3 < summary["cluster_bootstrap_95"][1]
    stable = [
        {"seed": seed, "source": source, "target": 2, "checkpoint": f"s{source}-{seed}",
         "e3": {"B0": {"target": {"acc": 0.4}},
                "B7": {"target": {"acc": 0.5 + source * 0.1}}}}
        for source in (0, 1) for seed in (0, 1, 2)
    ]
    interval = score.paired_summary(stable, "B0", "acc", plan)["cluster_bootstrap_95"]
    assert interval == pytest.approx([0.15, 0.15])


def test_positional_label_reads_check_authorization_before_open(tmp_path, monkeypatch):
    path = tmp_path / "graph_labels.txt"
    path.write_bytes(b"0\nX\n1\nZ\n")
    touched = []
    pread = label_io.os.pread

    def spy(fd, n, offset):
        touched.append((n, offset))
        return pread(fd, n, offset)

    monkeypatch.setattr(label_io.os, "pread", spy)
    assert label_io.read_labels(path, np.array([2, 0]), [0, 2], [1, 3], 4).tolist() == [1, 0]
    assert touched == [(2, 4), (2, 0)]
    for ids in ([1], [5], [-1], [0, 0], [2.0]):
        with pytest.raises(PermissionError):
            label_io.read_labels(tmp_path / "nonexistent", ids, [0, 2], [1, 3], 4)
    assert len(touched) == 2


@pytest.fixture
def synthetic_pipeline(tmp_path, monkeypatch, plan):
    root, repo = tmp_path / "experiment", tmp_path / "repo"
    root.mkdir()
    repo.mkdir()
    (root / "configs").mkdir()
    (root / "results").mkdir()
    plan = deepcopy(plan)
    plan.update(seeds=[0], domains=[0, 1], raw=str(tmp_path), graph_count=80)
    plan["source_train"]["val_fraction"] = 0.30
    (root / "configs/plan.json").write_bytes(pipeline.json_bytes(plan))
    rosters = [np.arange(40), np.arange(40, 80)]
    for domain, roster in enumerate(rosters):
        path = data.source_shard_path(root, domain)
        path.parent.mkdir(parents=True, exist_ok=True)
        pipeline.atomic_write(path, pipeline.json_bytes({
            "source": domain, "ids": roster.tolist(), "labels": (roster % 2).tolist(),
        }))
    pin = tmp_path / "feature.txt"
    pin.write_bytes(b"synthetic")
    pin_hash = pipeline.sha_file(pin)
    code = root / "program.py"
    code.write_bytes(b"# synthetic program")

    def check_test_pin(repo, plan):
        pipeline.read_verified(pin, pin_hash)
        return {pin: pin_hash}

    monkeypatch.setattr(pipeline, "code_hashes", lambda root: {code.name: pipeline.sha_file(code)})
    monkeypatch.setattr(pipeline, "check_pins", check_test_pin)
    monkeypatch.setattr(pipeline, "read_domains", lambda repo, plan: rosters)
    monkeypatch.setattr(pipeline, "read_graphs", lambda plan, ids: ({i: i for i in ids}, {i: (2 + i % 5, i % 8) for i in ids}))

    def fake_fit(graphs, roster, labels, config, seed, device):
        assert list(graphs) == list(roster) and set(labels) == set(roster)
        return {"state": {}, "fit": roster[:28].tolist(), "val": roster[28:].tolist(),
                "best_epoch": 1, "epochs": 2, "val_nll": 0.5, "val_accuracy": 0.75}

    def fake_extract(ordered, *args):
        assert ordered == list(range(80))
        rng = np.random.default_rng(4186)
        h = core.tensor(rng.normal(size=(80, 6)))
        weight, bias = core.tensor([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]]), core.tensor([0.2, 0.1])
        return h, h @ (weight[1] - weight[0]) + bias[1] - bias[0], weight, bias

    monkeypatch.setattr(pipeline, "fit_source", fake_fit)
    monkeypatch.setattr(pipeline, "extract_frozen", fake_extract)
    accessed = []

    def target_label_spy(path, ids, allowed, denied, universe):
        assert path == tmp_path / "Mutagenicity_graph_labels.txt"
        assert np.array_equal(ids, allowed)
        assert not np.intersect1d(ids, denied).size and len(ids) + len(denied) == universe
        accessed.append(ids.tolist())
        return np.arange(len(ids)) % 2

    monkeypatch.setattr(label_io, "read_labels", target_label_spy)
    return root, repo, code, accessed


def local_blind(root, repo):
    import tempfile

    with tempfile.TemporaryDirectory(prefix=".blind-", dir=root / "results") as path:
        stage = Path(path)
        code = pipeline.code_hashes(root)
        for source in pipeline.load_plan(root)["domains"]:
            (stage / f"M{source}").mkdir()

        def advance(source, mode):
            if mode == "train":
                pipeline.train_source(root, repo, source, stage, "cpu", code)
            else:
                pipeline.source_pass(root, repo, source, stage, "cpu", mode == "variance", code)

        return pipeline.blind(root, repo, "cpu", code, stage, advance)


def test_end_to_end_seal_score_rescore(synthetic_pipeline, capsys):
    root, repo, code, accessed = synthetic_pipeline
    digest = local_blind(root, repo)
    assert accessed == []
    assert hashlib.sha256((root / "reports/blind_manifest.json").read_bytes()).hexdigest() == digest
    assert f"BLIND FREEZE {digest}" in capsys.readouterr().out
    pipeline.score_or_verify(root, repo, digest)
    assert len(accessed) == 2
    pipeline.score_or_verify(root, repo, digest, verify=True)
    assert len(accessed) == 4
    assert "rescored=True" in capsys.readouterr().out
    result = json.loads((root / "reports/results_aggregate.json").read_bytes())
    assert result["unit_count"] == 2 and set(result["directions"]) == {"M0->M1", "M1->M0"}
    diag = result["units"][0]
    assert len(diag["diag_fit_ids"]) == len(diag["diag_eval_ids"]) == 20
    assert set(diag["diag_fit_ids"]).isdisjoint(diag["diag_eval_ids"])
    assert "| M1->M0 |" in (root / "reports/REPORT.md").read_text()
    with pytest.raises(FileExistsError):
        local_blind(root, repo)


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("corrupt", [
    "manifest", "inner_manifest", "code", "last_prediction", "extra_prediction",
    "last_checkpoint", "extra_checkpoint", "data_pin", "digest",
])
def test_tampering_fails_before_opening_label_records(synthetic_pipeline, corrupt, verify):
    root, repo, code, accessed = synthetic_pipeline
    digest = local_blind(root, repo)
    if verify:
        pipeline.score_or_verify(root, repo, digest)
        accessed.clear()
    files = {
        "manifest": root / "reports/blind_manifest.json", "code": code,
        "inner_manifest": root / "results/blind/blind_manifest.json",
        "last_prediction": root / "results/blind/seed0_M1_M0.pt",
        "extra_prediction": root / "results/blind/unregistered.pt",
        "last_checkpoint": root / "results/blind/checkpoints/seed0_M1.pt",
        "extra_checkpoint": root / "results/blind/checkpoints/unregistered.pt",
        "data_pin": repo.parent / "feature.txt",
    }
    if corrupt == "digest":
        digest = "0" * 64
    else:
        path = files[corrupt]
        path.write_bytes((path.read_bytes() if path.exists() else b"") + b"altered")
    with pytest.raises(ValueError):
        pipeline.score_or_verify(root, repo, digest, verify=verify)
    assert accessed == []


def test_verify_rejects_tampered_score_before_opening_labels(synthetic_pipeline):
    root, repo, _, accessed = synthetic_pipeline
    digest = local_blind(root, repo)
    pipeline.score_or_verify(root, repo, digest)
    accessed.clear()
    report = root / "reports/results_aggregate.json"
    report.write_bytes(report.read_bytes() + b"altered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pipeline.score_or_verify(root, repo, digest, verify=True)
    assert accessed == []


def test_interrupted_manifest_publication_recovers(synthetic_pipeline, monkeypatch):
    root, repo, _, accessed = synthetic_pipeline
    atomic = pipeline.atomic_write

    def fail_at_publication(path, contents):
        if path == root / "reports/blind_manifest.json":
            raise OSError("interrupted root manifest publication")
        atomic(path, contents)

    monkeypatch.setattr(pipeline, "atomic_write", fail_at_publication)
    with pytest.raises(OSError):
        local_blind(root, repo)
    assert (root / "results/blind/blind_manifest.json").exists()
    assert not (root / "reports/blind_manifest.json").exists()
    monkeypatch.setattr(pipeline, "atomic_write", atomic)
    digest = local_blind(root, repo)
    assert pipeline.sha_file(root / "reports/blind_manifest.json") == digest
    assert accessed == []


def test_interrupted_freeze_print_reemits_committed_digest(synthetic_pipeline, monkeypatch):
    root, repo, _, accessed = synthetic_pipeline

    def fail_at_print(message, **kwargs):
        if message.startswith("BLIND FREEZE"):
            raise OSError("interrupted freeze output")

    monkeypatch.setattr(pipeline, "print", fail_at_print, raising=False)
    with pytest.raises(OSError):
        local_blind(root, repo)
    original = pipeline.sha_file(root / "reports/blind_manifest.json")
    monkeypatch.delattr(pipeline, "print")
    assert local_blind(root, repo) == original
    assert accessed == []


def test_trigger_in_one_unit_completes_variance_control_grid(synthetic_pipeline, monkeypatch):
    root, repo, _, accessed = synthetic_pipeline
    original = pipeline.run_blind_unit

    def injected(unit, plan, identity):
        result = original(unit, plan, identity)
        if identity == (0, 0, 1):
            result["e3"]["B7"]["var_activated"] = True
        return result

    monkeypatch.setattr(pipeline, "run_blind_unit", injected)
    digest = local_blind(root, repo)
    assert accessed == []
    plan, manifest, rosters = pipeline.load_sealed(root, repo, digest)
    assert manifest["variance_control_required"]
    for identity in pipeline.units(plan):
        result = pipeline.read_unit(root, plan, manifest, rosters, identity)
        assert result["blind"]["e3"]["B1_var"]["status"] == "trained"


@pytest.mark.parametrize("stage", ["score", "verify"])
def test_entry_rejects_code_tamper_before_import_in_separate_process(tmp_path, stage):
    for path in entry.code_paths(ROOT):
        name = path.relative_to(ROOT)
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, tmp_path / name)
    digest = {}
    for name, content in entry.code_bytes(tmp_path).items():
        digest[name] = entry.hash_bytes(content)
    manifest = pipeline.json_bytes({"code": digest})
    (tmp_path / "reports").mkdir(exist_ok=True)
    (tmp_path / "reports/blind_manifest.json").write_bytes(manifest)
    marker = tmp_path / "imported"
    path = tmp_path / "src/scda_pipeline.py"
    path.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    result = subprocess.run(
        [sys.executable, "-IB", str(tmp_path / "src/scda_entry.py"), stage,
         "--blind-sha256", pipeline.sha(manifest)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1 and "code SHA-256 mismatch" in result.stderr
    assert not marker.exists()


def copy_experiment(root):
    for path in entry.code_paths(ROOT):
        name = path.relative_to(ROOT)
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, root / name)


def synthetic_repository(tmp_path):
    repo = tmp_path / "repository"
    root = repo / "experiments/SCDA-v1"
    copy_experiment(root)
    raw = tmp_path / "raw"
    raw.mkdir()
    plan = pipeline.load_plan(root)
    plan.update(raw=str(raw), graph_count=96)
    plan["source_train"].update(max_epochs=2, patience=1, val_fraction=0.25)
    plan["algorithm"].update(outer_steps=2, snapshots=[0, 1, 2], pair_count=28)
    plan["diagnostic"].update(fit_steps=6, bootstrap_replicates=24)
    (repo / "data").mkdir()
    for source, path in enumerate(entry.index_assets(repo, plan)):
        np.save(path, np.arange(24 * source, 24 * (source + 1)))
    edges, edge_labels, node_labels, groups = [], [], [], []
    for i in range(plan["graph_count"]):
        count = 6 - i // 24 + i % 2
        first = len(groups) + 1
        groups.extend([i + 1] * count)
        node_labels.extend((i + 2 * j) % 14 for j in range(count))
        for j in range(first, first + count - 1):
            edges.extend([(j, j + 1), (j + 1, j)])
            edge_labels.extend([i % 3] * 2)
    for field, array in zip(entry.RAW_FIELDS, (edges, edge_labels, groups, node_labels)):
        np.savetxt(entry.raw_asset(plan, field), array, fmt="%d", delimiter=",")
    raw_labels = raw / "Mutagenicity_graph_labels.txt"
    raw_labels.write_bytes(b"0\n1\n" * (plan["graph_count"] // 2))
    plan["pins"] = {str(path if path.is_relative_to(raw) else path.relative_to(repo)): pipeline.sha_file(path)
                    for path in sorted(entry.data_assets(repo, plan))}
    (root / "configs/plan.json").write_bytes(pipeline.json_bytes(plan))
    return root, plan, raw_labels


def cli(root, *args):
    env = {**os.environ, "SCDA_PYTHON": sys.executable}
    proc = subprocess.run(["bash", "scripts/run.sh", *args], cwd=root, env=env, check=False,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_landlock_launchers_and_assembly(tmp_path):
    root, plan, raw = synthetic_repository(tmp_path)
    shards = [data.source_shard_path(root, i) for i in plan["domains"]]
    for i in plan["domains"]:
        cli(root, "prepare-source", "--source", str(i))
    # Run inside the actual launcher policy with synthetic sentinel files.
    sentinel = root / "outside-stage.txt"
    sentinel.write_bytes(b"unlisted")
    (root / "src/scda_pipeline.py").write_text(
        "from pathlib import Path\n"
        "from scda_protection import check_denied\n"
        "def run(root, args, runtime_code, work=None):\n"
        f"    raw, sentinel = Path({str(raw)!r}), Path({str(sentinel)!r})\n"
        f"    shards = list(map(Path, {list(map(str, shards))!r}))\n"
        "    if args.stage == 'blind':\n"
        "        stage, advance = work\n"
        "        check_denied([raw, sentinel, *shards])\n"
        "        advance(0, 'train')\n"
        "        advance(0, 'blind')\n"
        "        source = stage / 'M0/unit.pt'\n"
        "        target = stage / source.name\n"
        "        temp = stage / '.unit.tmp'\n"
        "        temp.write_bytes(source.read_bytes())\n"
        "        temp.replace(target)\n"
        "        source.unlink()\n"
        "        assert target.read_bytes() == b'isolated'\n"
        "        print('LANDLOCK ASSEMBLY OK')\n"
        "    else:\n"
        "        check_denied([raw, sentinel, *shards[1:]])\n"
        "        assert shards[0].read_bytes()\n"
        "        own = args.stage_dir / 'M0/unit.pt'\n"
        "        if args.stage == 'train-source':\n"
        "            own.write_bytes(b'isolated')\n"
        "        else:\n"
        "            assert own.read_bytes() == b'isolated'\n"
    )
    assert "LANDLOCK ASSEMBLY OK" in cli(root, "blind", "--device", "cpu")


def test_full_synthetic_cli_blind_score_verify(tmp_path):
    root, plan, _ = synthetic_repository(tmp_path)
    for source in plan["domains"]:
        assert f"SOURCE READY M{source}" in cli(root, "prepare-source", "--source", str(source))
    device = "cuda" if os.environ.get("SCDA_TEST_CUDA") == "1" else "cpu"
    out = cli(root, "blind", "--device", device)
    digest = out.split("BLIND FREEZE ")[1].strip()
    assert out.count("SOURCE TRAIN ") == 12 and out.count("BLIND UNIT ") == 36
    assert out.rfind("SOURCE TRAIN ") < out.find("BLIND UNIT ")
    manifest = json.loads((root / "reports/blind_manifest.json").read_bytes())
    assert set(manifest["checkpoints"]) == {data.checkpoint_filename(s, d) for s in range(3) for d in range(4)}
    assert len(manifest["predictions"]) == 36 and len(manifest["data_pins"]) == 8
    assert manifest["device"] == device
    assert pipeline.sha_file(root / "reports/blind_manifest.json") == digest
    assert f"SCORED {digest} units=36" in cli(root, "score", "--blind-sha256", digest)
    assert f"INDEPENDENT VERIFY {digest} units=36 rescored=True" in cli(root, "verify", "--blind-sha256", digest)
    result = json.loads((root / "reports/results_aggregate.json").read_bytes())
    benchmark = result["disrfm_table22"]
    assert benchmark["macro_mean_pct"] == {"DisRFM-E": 72.92, "DisRFM-S": 74.68, "DisRFM-H": 74.32}
    assert benchmark["macro_gap_pp"]["B7"]["DisRFM-S"] == result["macro_metrics"]["all"]["B7"]["acc"] * 100 - 74.68
    for direction, row in result["directions"].items():
        reference = plan["disrfm_table22"]["directions"][direction]["DisRFM-E"]["mean_pct"]
        assert benchmark["directions"][direction]["gap_pp"]["B7"]["DisRFM-E"] == row["B7"]["acc"]["mean"] * 100 - reference
    report = (root / "reports/REPORT.md").read_text()
    assert all(f"Δ DisRFM-{name}" in report for name in "ESH")
