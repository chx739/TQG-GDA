"""Mandatory numerical, isolation, and deterministic replay gates."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pool_heads as heads
from graphcpf_entry import hash_bytes, json_bytes, raw_asset
from graphcpf_model import SourceGINE
from graphcpf_moments import match_solution, reference_rows, source_solution
from graphcpf_train import Conditioner, Pool
from pool_adapt import fit_source_reference
from pool_moments import new_match_solution, new_source_solution, precise_residual
from pool_adapt import ADAPTERS
from pool_score import bins, compute, metrics, near
from pool_stages import adapt_combos, combo_key

PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())
CLI = ROOT / "scripts/run.sh"


@pytest.mark.parametrize("arm", heads.UPSTREAM)
def test_pool_forward_and_backward(arm):
    h = torch.tensor([[1., 1.], [1., 2.], [0., 2.], [4., 1.], [4., 1.]], requires_grad=True)
    parts = h.split((3, 2))
    total = [p.sum(dim=0) for p in parts]
    if arm == "U0":
        expected = torch.stack([torch.cat((p.mean(dim=0), p.amax(dim=0))) for p in parts])
    elif arm == "U1":
        expected = torch.stack([torch.cat((t / len(p)**.5, p.amax(dim=0))) for p, t in zip(parts, total)])
    elif arm == "U2":
        expected = torch.stack([t / len(p)**.5 for p, t in zip(parts, total)])
    else:
        expected = torch.stack(total)
    observed = heads.upstream_pool(h, (3, 2), arm)
    assert (expected - observed).abs().max() < 1e-6
    a = torch.autograd.grad(observed.sum(), h)[0]
    b = torch.autograd.grad(expected.sum(), h)[0]
    assert (a - b).abs().max() < 1e-6


def test_u1_amax_ties():
    h = torch.ones((5, 2), requires_grad=True)
    heads.upstream_pool(h, (3, 2), "U1")[:, 2:].sum().backward()
    torch.testing.assert_close(h.grad, torch.tensor([[1/3, 1/3]] * 3 + [[1/2, 1/2]] * 2), rtol=0, atol=0)


@pytest.mark.parametrize("seed", PLAN["seeds"])
def test_initialization_and_batch_order(seed):
    torch.manual_seed(seed)
    v1 = SourceGINE([14], [3], 64)
    for arm in heads.UPSTREAM:
        torch.manual_seed(seed)
        trial = heads.GINE(PLAN, arm)
        for name, p in v1.state_dict().items():
            if not name.startswith("C0") or arm in ("U0", "U1"):
                assert torch.equal(p, trial.state_dict()[name])
    rng = np.random.default_rng(seed)
    for batch in heads.batch_order(67, seed, 200, 64):
        assert np.array_equal(np.concatenate(batch), rng.permutation(67))


def test_source_coordinates_and_readout_scales():
    rng = np.random.default_rng(11)
    graph = lambda size: SimpleNamespace(full=torch.as_tensor(rng.normal(size=(size, 64)).astype(np.float32)))
    source = [graph(n) for n in (2, 4, 7, 61)]
    f = heads.Readout.from_source(source)
    src = f.features(source)
    assert np.array_equal(f.mu, np.stack([g.full.numpy().astype(np.float64).mean(axis=0) for g in source]).mean(axis=0))
    for key in ("R2", "R3", "R4"):
        assert heads.rms(src[key]) == pytest.approx(heads.rms(src["R1"]), abs=2e-16)
    assert f.scales["R3_shared_scale"] == f.scales["R2"]
    target = [graph(1000)]
    _ = f.features(target)
    assert all(np.array_equal(values, f.features(source)[key]) for key, values in src.items())
    raw = heads.raw_features(target, f.mu)
    np.testing.assert_array_equal(f.features(target)["R3_shared_scale"], raw["R3"] * f.scales["R2"])


def test_logistic_gradient_and_configuration():
    heads.validate_numerics(PLAN)
    rng = np.random.default_rng(8)
    x = np.column_stack([rng.normal(size=(23, 4)), np.ones(23)])
    offset, y, w = rng.normal(size=23), rng.integers(0, 2, 23), rng.normal(size=5)
    penalty = np.array([1., 1., 1., 1., 0.])
    evaluate = lambda w: heads.logistic_objective(w, x, y, offset, penalty)
    basis = np.eye(len(w)) * 1e-5
    finite = np.array([(evaluate(w + e)[0] - evaluate(w - e)[0]) / (2e-5) for e in basis])
    assert np.max(np.abs(finite - evaluate(w)[1])) < 1e-7
    assert np.linalg.norm(evaluate(heads.fit_logistic(x[:, :-1], y, offset=offset))[1], ord=np.inf) < 2e-5


@pytest.mark.parametrize("override", [{"success": False}, {"nit": 1000}, {"x": np.array([np.nan, 0.])},
                                       {"fun": np.inf}, {"jac": np.array([0., np.nan])}])
def test_logistic_hard_abort(monkeypatch, override):
    result = {"success": True, "nit": 1, "x": np.zeros(2), "fun": 0., "jac": np.zeros(2), "message": "fixture"}
    monkeypatch.setattr(heads, "minimize", lambda *args, **kwargs: SimpleNamespace(**(result | override)))
    with pytest.raises(ArithmeticError):
        heads.fit_logistic(np.ones((2, 1)), np.array([0, 1]))


def test_one_step_tie_and_boundary():
    grid = {key: (60.0, 100.) for key in heads.GRID}
    grid[("U3", "R4")] = 62., .9
    grid[("U0", "R4")] = 61.8499, .01
    grid[("U2", "R1")] = 61.85, .4
    grid[("U1", "R2")] = 61.85, .4 + .9e-12
    grid[("U1", "R1")] = 61.85, .4 + .2e-12
    assert heads.select_local(grid) == ("U1", "R2")
    grid[("U1", "R1")] = 61.8499, .01
    grid[("U1", "R2")] = 61.85, .4 + 1.1e-12
    assert heads.select_local(grid) == ("U2", "R1")
    train, valid = heads.split_by_edges(np.array([3, 0, 2, 1]), np.array([2, 2, 1, 2]))
    assert train.tolist() == [2, 1]
    assert valid.tolist() == [3, 0]


def test_temperature_optimum_endpoints_and_ranking():
    assert heads.temperature(np.ones(10), np.ones(10)) == .1
    assert heads.temperature(np.ones(10), np.zeros(10)) == 10.
    assert heads.temperature(np.zeros(10), np.ones(10)) == 1.
    m = np.ones(10)
    y = np.array([1] * 8 + [0] * 2)
    t = heads.temperature(m, y)
    assert t == pytest.approx(1 / np.log(4), abs=1e-8)
    m = np.array([-4., -1., -1., -0., 0., .2, 7.])
    y = np.array([0, 1, 0, 0, 1, 1, 1])
    for t in (.1, .2, 1., 4.123, 10.):
        scaled = m / t
        np.testing.assert_array_equal(scaled > 0, m > 0)
        assert metrics(m, y)["AUC"] == metrics(scaled, y)["AUC"]


def test_v4_erf_cholesky_fp64_and_reference_identity():
    rng = np.random.default_rng(4)
    torch.manual_seed(4)
    tensor = torch.from_numpy(rng.normal(size=(5, 64)).astype(np.float32))
    row = SimpleNamespace(centers=torch.arange(5), x=tensor, x_minus=tensor - .016)
    # A baseline perturbation below FP32 resolution must survive the source reference.
    offset = np.array([1 + 1e-10, 1 + 2e-10])
    short = {**PLAN, "settings": {**PLAN["settings"], "epochs": 0}}
    references = {}
    for key in (("U0", "R1", 0, 2), ("U0", "R2", 0, 2), ("U1", "R1", 0, 2), ("U0", "R1", 1, 2),
                ("U0", "R1", 0, 0)):
        ref = fit_source_reference(short, key, [row, row], offset, np.array([0, 1]), "cpu")
        references[ref.key] = ref
        np.testing.assert_array_equal(ref.pool.frozen_margin.numpy(), offset)
    assert len(references) == 5
    ref = next(iter(references.values()))
    psi = Conditioner(PLAN["settings"]).requires_grad_(False)
    with torch.no_grad():
        psi.w2.weight.normal_()
    _, hidden, _ = reference_rows(ref.pool, psi)
    linear = ref.pool.z.double() @ psi.w1.weight.double().T
    exact = (linear * .5 * (1 + torch.erf(linear / 2**.5))).numpy()
    np.testing.assert_allclose(hidden, exact, rtol=0, atol=1e-15)
    design, target = [rng.normal(size=(250, 31)) for _ in range(2)]
    obs = rng.normal(size=(250, 13))
    source = source_solution((design.T @ design / 250, design.T @ obs / 250), .001)
    fits = match_solution(source, (target.T @ target / 250, target.T @ obs / 250), .001, PLAN["numerics"])
    assert fits[3]["e_id"] < 1e-12
    assert max(fits[3][key] for key in ("e_res_S", "e_res_ST", "e_res_id")) <= PLAN["numerics"]["e_res_max"]


def test_v4_hard_condition_refinement():
    rng = np.random.default_rng(48)
    q, _ = np.linalg.qr(rng.normal(size=(113, 113)))
    a = (q * np.geomspace(1e-6, 65., 113)) @ q.T
    b = (q * np.geomspace(2e-6, 72., 113)) @ q.T
    source = new_source_solution((a, a @ rng.normal(size=(113, 64))), .001)
    _, _, _, diag = new_match_solution(source, (b, b @ rng.normal(size=(113, 64))), .001, PLAN["numerics"])
    assert diag["A_ST_ridge"]["cond"] > 6e4
    assert diag["e_id"] < 1e-12
    matrix = np.ones((1, 3))
    rhs = np.array([[0.]])
    weights = np.array([[1e16], [1.], [-1e16]])
    assert precise_residual(matrix, weights, rhs).item() == -1.


def test_score_bucket_ties_single_class_and_shared_near_set():
    ids = np.array([99, 90, 13, 2, 5, 20, 15, 33])
    e = np.array([2, 2, 2, 1, 1, 2, 1, 3])
    assert [ids[a].tolist() for a in bins(ids, e)] == [[2, 5, 15], [13, 20, 90], [99, 33]]
    assert json.loads(json_bytes(metrics(np.array([-1., 2.]), np.ones(2))))["AUC"] is None
    flipped = near(np.array([-.50001, -.5, 0., .5, .50001]), np.array([1., 1., 1., -1., -1.]),
                   np.array([1, 1, 0, 0, 0]))
    assert flipped == {"n": 3, "flip_rate": 1., "wrong_to_correct": 2, "correct_to_wrong": 1, "net_correct": 1}
    assert len(adapt_combos(("U1", "R2"))) == 6
    assert len(adapt_combos(("U3", "R4"))) == 7


def cli(*args, good=True, stdin=None, await_cuda=False):
    env = {**os.environ, "GRAPHCPF_PYTHON": sys.executable}
    if "--device" in args and args[args.index("--device") + 1] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    deadline = monotonic() + float(os.environ.get("GRAPHCPF_TEST_GPU_WAIT_SECONDS", "0"))
    while True:
        result = subprocess.run([str(CLI), *map(str, args)], text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env, input=stdin)
        refused = result.returncode and "four idle RTX 3090 GPUs required" in result.stdout
        if not (await_cuda and refused and monotonic() < deadline):
            break
        sleep(12)
    if good:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode != 0, result.stdout
    print(result.stdout, end="")
    return result.stdout


def prepare_experiment(tmp, name, device, serial=False):
    run, receipts = tmp / f"run-{name}", tmp / f"receipts-{name}"
    args = ["--synthetic", "--device", device, "--work", run, "--receipt-dir", receipts,
            *(["--serial"] if serial else [])]
    assert "PREPARED SOURCES" in cli("prepare", *args)
    assert not list((run / "target_graphs").iterdir())
    return run, receipts, args


def experiment(tmp, name, device, serial=False):
    run, receipts, args = prepare_experiment(tmp, name, device, serial)
    result = cli("blind", *args, await_cuda=device == "cuda")
    assert "COORDINATOR ISOLATED" in result
    for phase in ("half", "temperature", "checkpoints", "blind", "moments"):
        for d in range(4):
            physical = "cpu" if device == "cpu" else str(0 if serial else d)
            assert f"ISOLATED {phase} M{d} device={physical}" in result
    assert "STAGE1A LOCK" in result and "BLIND FREEZE" in result
    assert result.index("STAGE checkpoints") < result.index("TARGET GRAPHS READY") < result.index("ISOLATED blind")
    blind = (receipts / "blind.sha256").read_text().strip()
    lock = (receipts / "stage1a.sha256").read_text().strip()
    for stage, digest in (("stage1a/cv_lock.json", lock), ("stage1b/blind_manifest.json", blind)):
        assert hash_bytes((run / "reports" / stage).read_bytes()) == digest
    return run, args + ["--blind-sha256", blind, "--stage1a-sha256", lock]


def flip_source_shard(path):
    original = path.read_bytes()
    row = json.loads(original)
    row["labels"] = [1 - y for y in row["labels"]]
    path.write_bytes(json_bytes(row))
    return original


def half_spec(receipts, source):
    prepared = json.loads((receipts / "prepared_sources.json").read_bytes())
    key = str(source)
    return {"source": source, "phase": "half", "synthetic": True, "u0": {},
            "graphs": {key: prepared["assets"]["hashes"][key]},
            "label_sha256": prepared["source_labels"][key]}


def test_first_half_rejects_prepared_shard_substitution(tmp_path):
    cli("make-synthetic", "--destination", tmp_path / "fixture")
    run, receipts, args = prepare_experiment(tmp_path, "first-fit", "cpu")
    shard = run / "source_labels/M1.json"
    spec = half_spec(receipts, 1)
    assert spec["label_sha256"] == hash_bytes(shard.read_bytes())
    flip_source_shard(shard)
    def run_half(job):
        return cli("_source_worker", *args, "--source", "1", "--phase", "half",
                   stdin=json_bytes(job).decode(), good=False)
    assert f"SHA-256 mismatch for {shard}" in run_half(spec)
    assert "source label binding differs from preparation receipt" in run_half(
        {**spec, "label_sha256": hash_bytes(shard.read_bytes())})
    assert not (run / "summary/M1/half.json").exists()
    assert not list((run / "target_graphs").iterdir())


def test_account6_matches_partial_direction_coverage():
    settings = {**PLAN["settings"], "bootstrap_replicates": 5}
    plan = {**PLAN, "seeds": [0], "settings": settings}
    local = {s: ("U3", "R4") if s == 0 else ("U1", "R2") for s in plan["domains"]}
    lock = {"sources": {str(s): {"local": key} for s, key in local.items()},
            "global_development_only": ["U1", "R2"]}
    margins = [-1., 1., -1., 1., -1., 1.]
    labels = {s: np.array([0, 1] * 3) for s in plan["domains"]}
    units = {}
    for s in plan["domains"]:
        for t in plan["domains"]:
            if t == s:
                continue
            adaptation = {combo_key(key): dict.fromkeys(ADAPTERS, margins) for key in adapt_combos(local[s])}
            for key in heads.TEMPERATURE_COMBOS:
                adaptation[combo_key(key)][heads.TEMPERATURE_KEY] = margins
            units[f"M{s}->M{t}"] = {"source": s, "target": t, "seed": 0, "ids": list(range(6)),
                                   "edge_counts": list(range(6)), "adaptation": adaptation,
                                   "historical": {"A_mu": margins},
                                   "grid": {combo_key((u, r)): margins for u in heads.UPSTREAM for r in heads.FULL_HEADS}}
    macro = json.loads(compute(plan, units, labels, lock, "blind", "lock")["results_aggregate.json"])["strata"]["macro"]
    account = macro["accounts"]["6"]
    tag = "U3+R4/M_ref"
    directions = ["M0->M1", "M0->M2", "M0->M3"]
    assert macro["scores"][tag]["ACC"]["directions"] == 3
    assert account["community_ACC_directions"][tag] == directions
    for method, official_macro in plan["disrfm_table22"]["macro_mean_pct"].items():
        covered_mean = np.mean([plan["disrfm_table22"]["directions"][d][method]["mean_pct"] for d in directions])
        assert account["community_ACC_gaps_pp"][tag][method] == pytest.approx(100 - covered_mean)
        assert account["community_ACC_gaps_pp"]["LOCAL+LOCKED/M_ref"][method] == pytest.approx(100 - official_macro)


def assert_verified(run, args):
    cli("score", *args)
    assert "units=36 rescored=True" in cli("verify", *args)
    folder = run / "reports/stage1b"
    score = json.loads((folder / "results_aggregate.json").read_bytes())
    assert len(score["strata"]) == 19
    assert set(score["strata"]["macro"]["accounts"]) == set("123456")
    assert len(score["units"]) == 36
    diag = json.loads((folder / "diagnostic_manifest.json").read_bytes())
    assert all(hash_bytes((folder / file).read_bytes()) == digest for file, digest in diag["outputs"].items())


def test_cpu_landlock_closed_loop_and_tamper(tmp_path):
    cli("make-synthetic", "--destination", tmp_path / "fixture")
    run, args = experiment(tmp_path, "cpu", "cpu")
    stage_args = args[:args.index("--blind-sha256")]
    receipts = Path(stage_args[stage_args.index("--receipt-dir") + 1])
    # A forged but well-formed source shard and an unreadable target label
    # fixture make the first rejecting boundary observable in both commands.
    plan = json.loads((tmp_path / "fixture/plan.json").read_bytes())
    raw = raw_asset(plan, "graph_labels")
    raw_bytes = raw.read_bytes()
    shard = run / "source_labels/M1.json"
    shard_original = flip_source_shard(shard)
    raw.write_bytes(b"invalid label layout")
    assert f"SHA-256 mismatch for {shard}" in cli("score", *args, good=False)
    shard.write_bytes(shard_original)
    raw.write_bytes(raw_bytes)
    assert_verified(run, args)
    flip_source_shard(shard)
    raw.write_bytes(b"invalid label layout")
    assert f"SHA-256 mismatch for {shard}" in cli("verify", *args, good=False)
    shard.write_bytes(shard_original)
    assert "score output already published" in cli("score", *args, good=False)
    folder = run / "reports/stage1b"
    manifest_path = folder / "diagnostic_manifest.json"
    diagnostic_bytes = manifest_path.read_bytes()
    diagnostic = json.loads(diagnostic_bytes)
    manifest_path.write_bytes(json_bytes({**diagnostic, "stage1a_sha256": "0" * 64}))
    assert "scored diagnostic manifest binding mismatch" in cli("verify", *args, good=False)
    manifest_path.write_bytes(diagnostic_bytes)
    report = folder / "REPORT.md"
    report_original = report.read_bytes()
    report.write_bytes(report_original + b" ")
    assert f"SHA-256 mismatch for {report}" in cli("verify", *args, good=False)
    # A coherent substitution still fails the independent byte replay.
    raw.write_bytes(raw_bytes)
    diagnostic["outputs"]["REPORT.md"] = hash_bytes(report.read_bytes())
    manifest_path.write_bytes(json_bytes(diagnostic))
    assert "published score does not match independent rescore" in cli("verify", *args, good=False)
    manifest_path.write_bytes(diagnostic_bytes)
    report.write_bytes(report_original)
    unit = next((run / "payload/M0").glob("*.json"))
    saved = unit.read_bytes()
    unit.write_bytes(saved + b" ")
    assert "SHA-256 mismatch" in cli("verify", *args, good=False)
    unit.write_bytes(saved)
    lock = run / "reports/stage1a/cv_lock.json"
    saved = lock.read_bytes()
    lock.write_bytes(saved + b" ")
    assert "SHA-256 mismatch" in cli("verify", *args, good=False)
    lock.write_bytes(saved)
    # Rewrite another source shard and a public target graph with valid file
    # names. Re-run the real M0 half-fold process with its original local inputs.
    foreign_labels = run / "source_labels/M1.json"
    foreign_original = flip_source_shard(foreign_labels)
    other_target = run / "target_graphs/M2.pt"
    target_original = other_target.read_bytes()
    other_target.write_bytes(b"altered foreign graph")
    own_summary = run / "summary/M0/half.json"
    old_summary = own_summary.read_bytes()
    spec = half_spec(receipts, 0)
    cli("_source_worker", *stage_args, "--source", "0", "--phase", "half", stdin=json_bytes(spec).decode())
    assert own_summary.read_bytes() == old_summary
    other_target.write_bytes(target_original)
    foreign_labels.write_bytes(foreign_original)
    # Exercise the actual label-denied target builder against an otherwise
    # complete run whose target directory is empty and one checkpoint missing.
    target_folder = run / "target_graphs"
    saved_targets = tmp_path / "saved_targets"
    target_folder.rename(saved_targets)
    target_folder.mkdir(mode=0o700)
    checkpoint = run / "private/M2/full-U2-seed0.pt"
    saved_checkpoint = tmp_path / checkpoint.name
    checkpoint.rename(saved_checkpoint)
    states = {str(s): json.loads((run / f"summary/M{s}/checkpoints.json").read_bytes())["artifacts"]
              for s in PLAN["domains"]}
    assert str(checkpoint) in cli("_prepare_targets", *stage_args, stdin=json_bytes(states).decode(), good=False)
    assert not list(target_folder.iterdir())
    saved_checkpoint.rename(checkpoint)
    target_folder.rmdir()
    saved_targets.rename(target_folder)


def test_cuda_four_gpu_serial_bitwise_and_landlock(tmp_path):
    cli("make-synthetic", "--destination", tmp_path / "fixture")
    parallel, args = experiment(tmp_path, "parallel", "cuda")
    serial, serial_args = experiment(tmp_path, "serial", "cuda", serial=True)
    assert_verified(parallel, args)
    assert_verified(serial, serial_args)
    for s in range(4):
        for stage in ("half", "temperature", "checkpoints", "blind", "moments"):
            file = f"summary/M{s}/{stage}.json"
            assert (parallel / file).read_bytes() == (serial / file).read_bytes()
        for category in ("payload", "private"):
            files = {p.name for p in (parallel / category / f"M{s}").iterdir() if p.is_file()}
            assert files == {p.name for p in (serial / category / f"M{s}").iterdir() if p.is_file()}
            for name in files:
                path = Path(category) / f"M{s}" / name
                assert (parallel / path).read_bytes() == (serial / path).read_bytes()
    unit = next((parallel / "payload/M2").glob("*.json"))
    unit.write_bytes(unit.read_bytes() + b" ")
    assert "SHA-256 mismatch" in cli("verify", *args, good=False)
