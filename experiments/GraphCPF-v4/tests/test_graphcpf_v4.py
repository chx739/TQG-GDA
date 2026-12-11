"""Numerical, provenance, and process-isolation acceptance tests for GraphCPF-v4."""
from copy import deepcopy
from math import ceil
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
from scipy.optimize import approx_fprime
from scipy.special import erf
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_context import make_source
from graphcpf_entry import data_assets, hash_bytes, json_bytes, raw_asset
from graphcpf_history import CV_REPORTS, DIAGNOSTICS, REPORTS, STATIC, V1, V2, V3, NOEDGE, REG, SCALE, archive_path
from graphcpf_moments import (Rows, finite_gate, hidden_coordinates, match_solution, moments, reference_rows,
                             residual, solve, source_solution)
from graphcpf_readout import ARMS, adapt, covariance, fit, objective, support
from graphcpf_replay import Conditioner
from graphcpf_score import acc_status, fixed, scopes
from graphcpf_storage import adapter_name, checkpoint_name, sha256_file, unit_name

PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())


def test_cholesky_normal_equations_and_independent_identity():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((26, 8))
    y = rng.standard_normal((29, 8))
    source = x.T @ x / len(x), rng.standard_normal((8, 4))
    target = y.T @ y / len(y), rng.standard_normal((8, 4))
    tau = .001
    ridge = source[0] + tau * np.eye(8)
    theta = solve(ridge, source[1])
    assert np.max(abs(theta - np.linalg.solve(ridge, source[1]))) < 1e-12
    assert residual(ridge, theta, source[1]) < 1e-12
    wrong = scipy.linalg.cho_solve((ridge, True), source[1])
    assert np.max(abs(wrong - theta)) > 1e-2
    with pytest.raises(np.linalg.LinAlgError):
        solve(-np.eye(8), source[1])
    _, _, _, diag = match_solution(source_solution(source, tau), target, tau)
    assert max(diag[key] for key in ("e_id", "e_res_S", "e_res_ST", "e_res_id")) < 1e-12
    with pytest.raises(ArithmeticError):
        finite_gate({**diag, "e_id": 1.}, PLAN["numerics"])


def test_exact_erf_gelu_and_float32_reference_path():
    psi = Conditioner({"d": 2, "hidden": 3})
    with torch.no_grad():
        psi.w1.weight.copy_(torch.tensor([[.7, -.9], [.3, 2.1], [-.12, 1.]]))
        psi.w2.weight.fill_(.2)
    z = torch.tensor([[.7, 1.2], [-.8, .3]], dtype=torch.float32)
    pool = SimpleNamespace(x=z + 1, z=z)
    x, hidden, e = reference_rows(pool, psi)
    linear = z.numpy().astype(float) @ psi.w1.weight.detach().numpy().astype(float).T
    exact = .5 * linear * (1 + erf(linear / np.sqrt(2)))
    np.testing.assert_allclose(exact, hidden, atol=1e-15, rtol=0)
    assert np.max(abs(hidden - F.gelu(torch.from_numpy(linear), approximate="tanh").numpy())) > 1e-5
    assert x.dtype == e.dtype == np.float64 and psi(z).dtype == torch.float32
    assert torch.equal(psi(z), psi.w2(F.gelu(psi.w1(z))))
    np.testing.assert_allclose(e, x - (z.numpy() + exact @ psi.w2.weight.detach().numpy().T), atol=1e-15)


class PoolFixture:
    def __init__(self, counts, margin):
        self.counts = np.array(counts)
        self.frozen_margin = torch.tensor(margin, dtype=torch.float32)

    def __len__(self):
        return len(self.counts)


def test_exact_degeneracies_and_frozen_readout():
    counts = np.array([0, 1, 2, 2])
    x = np.array([[2., 4.], [1., 3.], [4., 8.], [2., 0.], [8., 4.]])
    phi = np.column_stack((x / 10, np.ones(len(x))))
    source = Rows(x, phi, x / 4, counts)
    target = Rows(x, phi, 2 * x, counts)
    s, t = PoolFixture(counts, [.5, -.25, .75, 1.25]), PoolFixture(counts, [-.5, .25, -.75, -1.25])
    tau = .001
    source_moment = moments(source)
    expected = (np.outer(phi[0], phi[0]) + phi[1:3].T @ phi[1:3] / 2 + phi[3:].T @ phi[3:] / 2) / 3
    np.testing.assert_allclose(source_moment[0], expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(hidden_coordinates(x, counts)[0], (x[0] + x[1:3].mean(0) + x[3:].mean(0))/3)
    frozen = source_solution(source_moment, tau)
    same = match_solution(frozen, source_moment, tau)
    assert np.count_nonzero(same[2]) == 0
    assert not covariance(source, same[2]).any()
    y, w = np.array([1, 0, 1, 0]), np.array([1.3, -.4])
    _, pred, diag = adapt({"1e-3": same}, source, source, s, s, w, y, {})
    assert np.array_equal(pred["V4"], s.frozen_margin.numpy())
    zero = diag["features"]["1e-3"]["support"]
    assert set(zero.values()) == {0., None}
    assert support(np.eye(2), np.zeros((2, 2)))["target_low_singular_energy"] is None
    fit_st = match_solution(frozen, moments(target), tau)
    assert not covariance(target, fit_st[2])[:2].any()
    weights, pred, full = adapt({"1e-3": fit_st}, source, target, s, t, w, y, {})
    assert np.array_equal(pred["V4_u0"][:2], t.frozen_margin.numpy()[:2])
    assert not np.array_equal(pred["V4_u0"][2:], t.frozen_margin.numpy()[2:])
    assert not weights["V4_u0"].any() and full["readout"]["V4_u0"]["solver"] is None
    cache = {}
    first, _, _ = adapt({"1e-3": fit_st}, source, target, s, t, w, y, cache)
    alternative = match_solution(frozen, moments(Rows(x, phi, -x, counts)), tau)
    second, _, _ = adapt({"1e-3": alternative}, source, target, s, t, w, y, cache)
    assert first["V4_S_corr"] is second["V4_S_corr"]
    assert not np.array_equal(first["V4"], second["V4"])
    expected_no_wref = fit(covariance(source, fit_st[2]), s.frozen_margin.numpy(), y, 1.)[0]
    assert np.array_equal(weights["V4_no_wref"], expected_no_wref)
    empty = Rows(np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 2)), np.array([0]))
    assert moments(empty) is None and match_solution(frozen, None, tau) is None
    for rows, empty_pool, other_rows, other_pool in (
            (source, s, empty, PoolFixture([0], [1.25])), (empty, PoolFixture([0], [1.25]), target, t)):
        _, pred, diag = adapt({"1e-3": None}, rows, other_rows, empty_pool, other_pool, w, y, {})
        assert diag["degenerate"]
        assert all(np.array_equal(value, other_pool.frozen_margin.numpy()) for value in pred.values())


def test_summed_bce_gradient_and_unique_optimum():
    rng = np.random.default_rng(9)
    design = rng.normal(size=(16, 6)) * .2
    offset = rng.normal(size=16)
    y = np.arange(16) % 2
    u = rng.normal(size=6) * .3
    c = .7
    value, gradient = objective(u, design, offset, y, c)
    finite_diff = approx_fprime(u, lambda v: objective(v, design, offset, y, c)[0], 2e-8)
    centered_diff = (finite_diff + approx_fprime(u, lambda v: objective(v, design, offset, y, c)[0], -2e-8))/2
    assert np.max(np.abs(centered_diff - gradient)) < 1e-7
    margin = offset + design @ u
    losses = np.logaddexp(0., margin) - y * margin
    assert value == pytest.approx(losses.sum() + (u @ u)/(2*c))
    assert abs(value - (losses.mean() + (u @ u)/(2*c))) > 1
    a, info = fit(design, offset, y, c)
    b, _ = fit(design, offset, y, c, initial=u)
    np.testing.assert_allclose(a, b, atol=8e-6, rtol=0)
    assert info["success"] and info["nit"] < 1000 and np.isfinite(info["fun"])
    assert objective(np.zeros(6), design, np.full(len(y), 10_000.), y, c)[0] == 80_000


@pytest.mark.parametrize("failure", [{"success": False}, {"nit": 1000}, {"x": np.array([np.nan])},
                                      {"fun": np.inf}, {"jac": np.array([np.nan])}])
def test_solver_aborts_on_bad_outcomes(monkeypatch, failure):
    import graphcpf_readout

    state = {"success": True, "nit": 1, "x": np.zeros(1), "fun": 1., "jac": np.zeros(1), "message": "test"}
    monkeypatch.setattr(graphcpf_readout, "minimize", lambda *args, **kwargs: SimpleNamespace(**(state | failure)))
    with pytest.raises(ArithmeticError, match="L-BFGS failure"):
        fit(np.ones((2, 1)), np.zeros(2), np.array([0, 1]), 1.)


def test_registered_models_strata_and_unsigned_zero():
    assert len(ARMS) == 14 and len(STATIC) == 8 and len(scopes(PLAN)) == 19
    assert STATIC["hist_v3_reg_gamma_0p01_C"] == [REG, "gamma_0.01_C"]
    assert fixed(-1e-15) == fixed(1e-15) == "0.000000"
    assert acc_status({"ci95": [-.1, .2]}) == "未观察到统计确定增益（区间跨零）"


def cli(exp, *args, check=True):
    result = subprocess.run([exp / "scripts/run.sh", *args], capture_output=True, text=True, timeout=240,
                            env={**os.environ, "GRAPHCPF_PYTHON": sys.executable})
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_four_registered_idle_rtx_3090():
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True)
    assert query.splitlines() == [f"{index}, NVIDIA GeForce RTX 3090" for index in range(4)]
    compute = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    assert not compute.strip()


def test_real_36_replays_and_108_landlock_moments():
    result = cli(ROOT, "calibrate", "--check")
    assert "units=36 cases=108" in result.stdout
    assert result.stdout.count("labels=denied") == 5
    data = (ROOT / "reports/moment_calibration.json").read_bytes()
    assert hash_bytes(data) == PLAN["numerics"]["calibration_sha256"]
    evidence = json.loads(data)
    print(next(line for line in result.stdout.splitlines() if line.startswith("MOMENT CALIBRATION")))
    replay = {key: max(row["replay"][key] for row in evidence["units"].values()) for key in ("A_mu", "M_ref")}
    print(f"HISTORICAL REPLAY units=36 maxima={replay}")
    assert all(value < 1e-6 for value in replay.values())
    assert evidence["extrema"]["e_id"]["max"]["value"] < PLAN["numerics"]["e_id_max"]
    assert evidence["extrema"]["e_res"]["max"]["value"] < PLAN["numerics"]["e_res_max"]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hash_bytes(data)


@pytest.fixture
def synthetic(tmp_path):
    exp = tmp_path / "repository/experiments/GraphCPF-v4"
    for name in ("src", "tests", "scripts", "docs", "configs"):
        shutil.copytree(ROOT / name, exp / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / ".gitignore", exp / ".gitignore")
    raw = tmp_path / "synthetic_raw"
    plan = deepcopy(PLAN)
    plan.update(raw=str(raw), graph_count=24, numerics=None, synthetic=True)
    plan["settings"].update(epochs=2, batch_size=5, bootstrap_replicates=24)
    repo = exp.parents[1]
    (repo / "data").mkdir()
    rosters = {s: np.arange(6*s, 6*(s+1)) for s in plan["domains"]}
    for source, ids in rosters.items():
        np.save(repo / "data" / f"idx_Mutagenicity_{source}.npy", ids)
    fields = {key: [] for key in ("A", "edge_labels", "graph_indicator", "node_labels", "graph_labels")}
    first = 1
    for gid in range(plan["graph_count"]):
        count = 4 + gid % 4
        for index in range(count):
            fields["node_labels"].append(str((3 * index + gid) % 14))
            fields["graph_indicator"].append(str(gid + 1))
            if gid % 7:
                fields["A"].append(f"{first + index},{first + (index + 1) % count}")
                fields["edge_labels"].append(str((gid + index) % 3))
        fields["graph_labels"].append(str(gid % 2))
        first += count
    for key, lines in fields.items():
        write(raw_asset(plan, key), ("\n".join(lines) + "\n").encode())
    plan["pins"] = {key: sha256_file(path) for key, path in data_assets(repo, plan).items()}
    create_archives(exp, plan, rosters)
    write(exp / "configs/plan.json", json_bytes(plan))
    return exp, plan


def create_archives(exp, plan, rosters):
    history = {}
    coordinates = {}
    seals = {a: {"pins": plan["pins"], "artifacts": {}} for a in REPORTS}

    def artifact(archive, name, data):
        rel = archive_path(archive, name)
        digest = write(exp.parent / rel, data)
        seals[archive]["artifacts"][name] = history[rel] = digest
        return digest

    torch.manual_seed(23)
    for archive in (*REPORTS, "GraphCPF-v1-diag"):
        for source in rosters:
            write(exp.parent / archive / f"results/source_labels/M{source}.json", b"fixture denial sentinel")
    for seed in plan["seeds"]:
        for s, ids in rosters.items():
            name = checkpoint_name(seed, s)
            ident = {"seed": seed, "source": s}
            board = make_source(plan).state_dict()
            ckpt = artifact(V1, name, torch_bytes({"schema": 1, **ident, "model": board}))
            saved = {**ident, "mean_head": torch.zeros(65, dtype=torch.float64),
                     "coordinates": {"replacement": torch.zeros(64), "mu2": torch.zeros(64).double(), "sigma2": 1.}}
            coordinate = coordinates[name] = hash_bytes(torch_bytes(saved))
            psi = Conditioner(plan["settings"])
            with torch.no_grad():
                psi.w2.weight.normal_(std=.04)
            ref = torch_bytes({"schema": 1, **ident, "ids": torch.from_numpy(ids), "backbone_sha256": ckpt,
                               "coordinates_sha256": coordinate, "psi": psi.state_dict(), "w": torch.zeros(64),
                               "optimizer_steps": 2 * ceil(len(ids)/5)})
            ref_digest = artifact(V3, name, ref)
            artifact(REG, name, ref)
            for t, target_ids in rosters.items():
                if s == t:
                    continue
                ident_unit = {**ident, "target": t}
                unit, adapter = unit_name(seed, s, t), adapter_name(seed, s, t)
                mu = [[0., 0.] for _ in target_ids]
                scores = {"A": mu, "A_0": mu, "A_mu": mu, "M_ref": mu}
                scores.update({key: [[0., float(k+1) / 16*(-1)**int(i)] for i in target_ids]
                               for k, key in enumerate(("B3_rho0", "C3_rho0", "locked_B", "locked_C",
                                                        "gamma_0.01_C", "gamma_0.001_C"))})
                for archive, schema in ((V1, 1), (V2, 2), (NOEDGE, 3), (SCALE, 1), (V3, 1), (REG, 1)):
                    weights = (torch_bytes({"schema": 2, **saved, "target": t}) if archive == V2 else b"fixture")
                    digest = artifact(archive, adapter, weights)
                    body = {**ident_unit, "schema": schema, "ids": target_ids.tolist(), "logits": scores,
                            "checkpoint_sha256": ckpt, "adapter_sha256": digest, "reference_sha256": ref_digest}
                    if archive in (SCALE, REG):
                        body["stage"] = "stage1b"
                    artifact(archive, unit, json_bytes(body))
    pins = {}

    def report(path, body):
        pins[path] = write(exp.parent / path, json_bytes(body))
        return pins[path]

    for archive in (SCALE, REG):
        recipe = {"gamma_u": .5, "lr_A": .001} if archive == REG else {"epochs": 100}
        digest = report(CV_REPORTS[archive], {"pins": plan["pins"], "A2_winner": recipe})
        seals[archive].update(recipe=recipe, dependencies={"cv_lock": digest})
    report(REPORTS[V1], seals[V1])
    seals[V2]["v1"] = {"manifest": pins[REPORTS[V1]], "artifacts": seals[V1]["artifacts"]}
    seals[V3].update(coordinates=coordinates, history=history)
    seals[REG]["history"] = {"files": history, "coordinates": coordinates, "missing_references": []}
    for archive in (V2, NOEDGE, SCALE, V3, REG):
        digest = report(REPORTS[archive], seals[archive])
        if archive in DIAGNOSTICS:
            report(DIAGNOSTICS[archive], {"blind_sha256": digest, "unit_count": 36,
                                         **{k: seals[archive][k] for k in ("dependencies", "recipe")
                                            if k in seals[archive]}})
    plan["historical_pins"] = pins


def digest_from(result):
    matches = re.findall(r"^BLIND FREEZE ([a-f0-9]{64})$", result.stdout, flags=re.M)
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_landlock_end_to_end_byte_replay_and_tamper_before_label(synthetic, device, tmp_path):
    exp, plan = synthetic
    preflight = cli(exp, "preflight")
    assert "data=8 reports=10" in preflight.stdout
    for archive, name in ((V3, checkpoint_name(0, 0)), (REG, unit_name(2, 3, 0))):
        path = exp.parent / archive_path(archive, name)
        moved = path.rename(path.with_suffix(".hidden"))
        try:
            assert cli(exp, "preflight", check=False).returncode != 0
        finally:
            moved.rename(path)
    cli(exp, "calibrate", "--device", device)
    evidence = (exp / "reports/moment_calibration.json").read_bytes()
    plan["numerics"] = {"calibration_sha256": hash_bytes(evidence), "e_id_max": 5e-11, "e_res_max": 2e-15}
    write(exp / "configs/plan.json", json_bytes(plan))
    for s in plan["domains"]:
        assert "GRAPH READY" in cli(exp, "prepare-graphs", "--source", str(s)).stdout
        assert "SOURCE READY" in cli(exp, "prepare-source", "--source", str(s), "--approved").stdout
        assert stat.S_IMODE((exp / f"results/source_labels/M{s}.json").stat().st_mode) == 0o600
    approved = ("--approved", "--device", device)
    parallel = cli(exp, "blind", *approved)
    assert parallel.stdout.count("labels=private") == 4 and "labels=denied source_graphs=denied archives=denied" in parallel.stdout
    digest = digest_from(parallel)
    manifest = exp / "reports/blind_manifest.json"
    assert sha256_file(manifest) == digest
    external = tmp_path / "fixture-external.sha256"
    external.write_text(digest + "\n")
    sealed = exp / "results/blind"
    if device == "cuda":
        original = sealed.rename(exp / "results/four-card")
        saved_manifest = manifest.read_bytes()
        manifest.unlink()
        serial = cli(exp, "blind", *approved, "--serial")
        assert all(f"M{s} pid=" in serial.stdout for s in plan["domains"])
        assert len(re.findall(r"^SOURCE DEVICE blind M\d pid=\d+ visible=0$", serial.stdout, flags=re.M)) == 4
        assert len(re.findall(r"^SOURCE DEVICE blind M(\d) pid=\d+ visible=\1$", parallel.stdout, flags=re.M)) == 4
        assert digest_from(serial) == digest and manifest.read_bytes() == saved_manifest
        assert {p.name for p in sealed.iterdir()} == {p.name for p in original.iterdir()}
        for path in sealed.iterdir():
            assert path.read_bytes() == (original / path.name).read_bytes(), path.name
        assert set(torch_read((sealed / adapter_name(0, 0, 1)).read_bytes())["u"]) == set(ARMS)

    def score(action, anchor=digest, check=True):
        return cli(exp, action, "--approved", "--blind-sha256", anchor, check=check)

    label_path = raw_asset(plan, "graph_labels")
    missing = label_path.rename(label_path.with_suffix(".hidden"))
    try:
        wrong_digest = score("score", "0" * 64, check=False)
        assert wrong_digest.returncode != 0 and "SHA-256 mismatch for" in wrong_digest.stderr
        unit = sealed / unit_name(1, 0, 3)
        contents = unit.read_bytes()
        unit.write_bytes(contents + b" ")
        bad_unit = score("score", check=False)
        assert bad_unit.returncode != 0 and "SHA-256 mismatch for" in bad_unit.stderr and unit.name in bad_unit.stderr
        unit.write_bytes(contents)
        missing_labels = score("score", check=False)
        assert missing_labels.returncode != 0 and "graph_labels" in missing_labels.stderr
    finally:
        missing.rename(label_path)
    assert "units=36" in score("score").stdout
    files = {name: (exp / "reports" / name).read_bytes() for name in (
        "results_aggregate.json", "diagnostic_summary.json", "REPORT.md", "diagnostic_manifest.json")}
    aggregate = json.loads(files["results_aggregate.json"])
    assert len(aggregate["strata"]) == 19 and len(aggregate["contrast_accounts"]) == 6
    assert "units=36 rescored=True" in score("verify", external.read_text().strip()).stdout
    assert all((exp / "reports" / name).read_bytes() == contents for name, contents in files.items())
    tampered = exp / "reports/REPORT.md"
    tampered.write_bytes(files["REPORT.md"] + b" ")
    assert score("verify", check=False).returncode != 0
