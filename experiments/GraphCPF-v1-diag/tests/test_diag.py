"""Synthetic GraphCPF diagnostic contracts, including subprocess Landlock."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from diag_verify_seal import load_plan, verify_v1
from diag_common import decision_basis, group_units, paired_summary, project
from diag_phase1_readonly import energy, fixed_masks, masked_predictions, readout_decomposition
from diag_phase1_score import bucket_split, score as score_phase1, temperature_fit
from diag_phase2_score import score as score_phase2
from diag_phase2_train import authorize_full, select_variants, variant_registry
from diag_training import make_modules, output_delta, recovery_loss, train_variant, weights
from graphcpf_blind import save_model_artifact
from graphcpf_core import extract_coordinates, sample_masks
from graphcpf_data import GraphInputs, batch_graphs
from graphcpf_entry import data_assets, json_bytes
from graphcpf_pipeline import expected_artifacts
from graphcpf_storage import adapter_name, checkpoint_name, unit_name
from graphcpf_train import adapt_pair, configure_torch, evaluate, make_source, pair_modules


DEVICES = ["cpu"] + (["cuda"] if os.environ.get("GRAPHCPF_TEST_CUDA") == "1" else [])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_bytes(json_bytes(value))


def read_json(path):
    return json.loads(path.read_bytes())


def make_graphs(raw, repo, domains):
    """Four disjoint rosters with varied size, topology, and both label classes."""
    buckets = {}
    columns = {name: [] for name in ("A", "edge_labels", "graph_indicator", "node_labels")}
    labels = []
    start = 1
    for domain in domains:
        ids = []
        for index in range(8):
            graph_id = len(labels)
            ids.append(graph_id)
            label = index % 2
            labels.append(label)
            size = 2 + (index + domain) % 5
            columns["graph_indicator"].extend([str(graph_id + 1)] * size)
            columns["node_labels"].extend(str((node + label + index // 2) % 3) for node in range(size))
            edges = [(node, node + 1) for node in range(size - 1)]
            if size > 3 and index % 3:
                edges.append((0, size - 1))
            for left, right in edges:
                columns["A"].extend([f"{start + left},{start + right}", f"{start + right},{start + left}"])
                columns["edge_labels"].extend([str(index % 2)] * 2)
            start += size
        buckets[domain] = np.array(ids)
        np.save(repo / "data" / f"idx_Mutagenicity_{domain}.npy", ids)
    for name, rows in columns.items():
        (raw / f"Mutagenicity_{name}.txt").write_text("\n".join(rows) + "\n")
    # A distinct test-only filename keeps the real label asset outside the fixture.
    target = raw / "synthetic_target_records.txt"
    target.write_text("".join(f"{label}\n" for label in labels))
    target.chmod(0o600)
    return np.array(labels), buckets, target


@pytest.fixture
def synthetic(tmp_path):
    repo = tmp_path / "repo"
    root = repo / "experiments/GraphCPF-v1-diag"
    v1 = root.parent / "GraphCPF-v1"
    raw = repo / "raw"
    for path in (repo / "data", root / "configs", root / "reports", raw,
                 v1 / "configs", v1 / "reports", v1 / "results/source_labels", v1 / "results/blind"):
        path.mkdir(parents=True, exist_ok=True)
    for origin, destination in ((ROOT / "src", root / "src"), (ROOT.parent / "GraphCPF-v1/src", v1 / "src")):
        shutil.copytree(origin, destination, ignore=shutil.ignore_patterns("__pycache__"))
    config = read_json(ROOT / "configs/diag_plan.json")
    config["phase1"]["bootstrap_replicates"] = 100
    config["phase2_pilot"]["e2_probe_epochs"] = [1, 2, 3]
    config["phase2_pilot"]["training"].update(epochs=3, batch_size=8)
    domains, seeds = list(range(4)), list(range(3))
    y, rosters, label_path = make_graphs(raw, repo, domains)
    plan = {"schema": 1, "domains": domains, "seeds": seeds, "raw": str(raw), "graph_count": len(y),
            "graph_labels_path": str(label_path), "node_categories": [[0, 1, 2]], "edge_categories": [[0, 1]],
            "source_train": {"architecture": "GINE", "layers": 2, "normalization": "LayerNorm",
                             "readout": "mean_max", "training_set": "full_source", "loss": "CE",
                             "optimizer": "AdamW", "hidden_dim": 64, "epochs": 1, "batch_size": 8, "lr": 0.001},
            "graphcpf": {**config["phase2_pilot"]["training"], "K": 4, "R": 32, "mask_ratio": 0.15,
                         "tau_min": 0.001, "sigma_min": 1e-6, "kmeans_max_iter": 10,
                         "lambda_rec": 0.1, "bootstrap_replicates": 100}}
    plan["pins"] = {name: digest(path) for name, path in data_assets(repo, plan).items()}
    save_json(v1 / "configs/plan.json", plan)
    configure_torch("cpu")
    inputs = GraphInputs(plan)
    graphs = {domain: inputs.graphs(ids) for domain, ids in rosters.items()}
    blind = v1 / "results/blind"
    for source in domains:
        shard = v1 / "results/source_labels" / f"M{source}.json"
        save_json(shard, {"schema": 1, "source": source, "ids": rosters[source].tolist(),
                          "labels": y[rosters[source]].tolist()})
        shard.chmod(0o600)
        for seed in seeds:
            torch.manual_seed(source * 97 + seed)
            model = make_source(plan).freeze()
            coordinates = extract_coordinates(model, graphs[source], plan["graphcpf"], seed, "cpu")
            checkpoint = blind / checkpoint_name(seed, source)
            save_model_artifact(checkpoint, {"schema": 1, "seed": seed, "source": source,
                                             "model": model.state_dict(), "coordinates": coordinates.state_dict()})
            for target in domains:
                if target == source:
                    continue
                modules = pair_modules(coordinates, plan, np.random.SeedSequence([seed, source, target]), "cpu")
                with torch.no_grad():
                    for index, module in enumerate(modules.values(), 1):
                        module.W2.weight.normal_(std=index * 0.02)
                identity = {"schema": 1, "seed": seed, "source": source, "target": target,
                            "checkpoint_sha256": digest(checkpoint)}
                adapter = blind / adapter_name(seed, source, target)
                save_model_artifact(adapter, {**identity, "coordinates": coordinates.state_dict(),
                                              "adapters": {name: module.state_dict() for name, module in modules.items()}})
                logits, _ = evaluate(model, modules, coordinates, graphs[target], 8, "cpu")
                save_json(blind / unit_name(seed, source, target), {**identity, "adapter_sha256": digest(adapter),
                                                                    "ids": rosters[target].tolist(), "logits": logits})
    manifest = {"schema": 1, "pins": plan["pins"],
                "code": {str(path.relative_to(v1)): digest(path)
                         for path in [v1 / "configs/plan.json", *(v1 / "src").glob("*.py")]},
                "artifacts": {name: digest(blind / name) for name in expected_artifacts(plan)}}
    save_json(blind / "manifest.json", manifest)
    save_json(v1 / "reports/blind_manifest.json", manifest)
    config["blind_sha256"] = digest(v1 / "reports/blind_manifest.json")
    save_json(root / "configs/diag_plan.json", config)
    return load_plan(root), graphs, y


def model_fixture(context, graphs, device):
    configure_torch(device)
    torch.manual_seed(51)
    model = make_source(context.plan).to(device).freeze()
    coordinates = extract_coordinates(model, graphs, context.plan["graphcpf"], 51, device).to(device)
    return model, coordinates


@pytest.mark.parametrize("device", DEVICES)
def test_d1_orthogonality_and_exact_margin(synthetic, device):
    context, graphs, _ = synthetic
    model, coordinates = model_fixture(context, graphs[0], device)
    batch = batch_graphs(graphs[0], device)
    h0 = model.node_representations(batch)
    u_mean, u_max, q = decision_basis(model)
    assert q.shape == (64, 2)
    delta = torch.randn_like(h0) * coordinates.sigma
    projected = project(delta, q)
    orthogonal = delta - projected
    assert (projected.square().sum(1) + orthogonal.square().sum(1) - delta.square().sum(1)).abs().max() < 1e-5
    assert (orthogonal @ u_mean).abs().max() < 1e-5
    assert (orthogonal @ u_max).abs().max() < 1e-5
    assert torch.all((energy(delta, q) >= 0) & (energy(delta, q) <= 1))
    result = readout_decomposition(model, h0, delta, batch.sizes, u_mean, u_max)
    inferred = model.classify(h0 + delta, batch.sizes).diff(dim=1).squeeze(1)
    assert (result["base_margin"] + result["delta_mean"] + result["delta_max"] - inferred).abs().max() < 1e-5
    with torch.no_grad():
        model.C0.weight.zero_()
        model.C0.weight[1, 64] = 1.
    assert decision_basis(model)[2].shape == (64, 1)
    with torch.no_grad():
        model.C0.weight[1, 0] = 1.
    assert decision_basis(model)[2].shape == (64, 1)


@pytest.mark.parametrize("device", DEVICES)
def test_d2_fixed_masks_and_no_neighbor_shortcut(synthetic, device):
    context, graphs, _ = synthetic
    model, coordinates = model_fixture(context, graphs[1], device)
    masks = fixed_masks(graphs, 202601, 5, 0.15)
    assert masks == fixed_masks(graphs, 202601, 5, 0.15)
    assert len(set(masks[1])) > 1
    rng = np.random.default_rng(np.random.SeedSequence(202601).spawn(4)[1])
    assert masks[1] == [sample_masks(graphs[1], 0.15, rng) for _ in range(5)]
    pair = pair_modules(coordinates, context.plan, np.random.SeedSequence(1), device)
    received = []
    for module in pair.values():
        module.register_forward_pre_hook(lambda _, args: received.append(args[0]))
    graph = batch_graphs(graphs[1], device)
    h, positions, codes, delta = masked_predictions(model, pair, coordinates, graph, masks[1][0])
    assert received[0] is received[1] is codes
    assert torch.equal(delta["B"], delta["C"])
    assert positions.tolist() == [int(offset) + mask[0] for offset, mask in
                                  zip(np.r_[0, np.cumsum(graph.sizes)], masks[1][0])]
    assert all(torch.equal(left, right) for left, right in zip(codes, coordinates.code(h)))

    one = batch_graphs([graphs[1][0]], device)
    neighbor = int(one.edge_index[1][one.edge_index[0] == 0][0])
    full = model.node_representations(one)
    changed, positions, _, _ = masked_predictions(model, pair, coordinates, one, ((0,),))
    assert positions.tolist() == [0] and neighbor != 0
    assert (changed[neighbor] - full[neighbor]).abs().max() > 1e-5
    r = model.encode_inputs(one).clone()
    r[0] = coordinates.r_bar
    torch.testing.assert_close(changed, model.forward_from_node_emb(r, one.edge_index, one.edge_attr, one.batch))


@pytest.mark.parametrize("device", DEVICES)
def test_all_variants_zero_init_and_recovery_weights(synthetic, device):
    context, graphs, _ = synthetic
    model, coordinates = model_fixture(context, graphs[0], device)
    batch = batch_graphs(graphs[0], device)
    h = model.node_representations(batch)
    logits = model.classify(h, batch.sizes)
    for name, (group, spec) in variant_registry(context).items():
        modules = make_modules(context.plan, coordinates, spec, group != "e1", np.random.SeedSequence(12), device)
        for module in modules.values():
            assert all(submodule.bias is None for submodule in (module.W1, module.W2))
            assert torch.count_nonzero(module.W2.weight) == 0
            delta = output_delta(module, coordinates, h, batch)
            assert (model.classify(h + delta * coordinates.sigma, batch.sizes) - logits).abs().max() < 1e-6, name
            if spec.get("architecture") == "edge":
                assert module.W1.in_features == spec["R"]
    assert weights({"lambda_rec": 0.5}, True, True) == (0.25, 0.25)
    assert weights({"lambda_rec": 0.1, "second_branch_only": True}, True, True) == (0., 0.1)
    assert weights({"lambda_rec": 0.1, "second_branch_only": True}, True, False) == (0., 0.)
    registry = variant_registry(context)
    q, _ = torch.linalg.qr(torch.randn(64, 2, device=device))
    residual = torch.randn(3, 64, device=device)
    target = torch.zeros_like(residual)
    projected, full = (residual @ q).square().mean(), residual.square().mean()
    assert torch.isclose(recovery_loss(residual, target, [3], registry["E3_dec_only"][1], q), projected)
    assert torch.isclose(recovery_loss(residual, target, [3], registry["E3_dec_weighted"][1], q), 10 * projected + full)


def assert_bit_identical(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left.detach().cpu().reshape(-1).view(torch.uint8),
                           right.detach().cpu().reshape(-1).view(torch.uint8))
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_bit_identical(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_bit_identical(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", ["scan_lam05", "target_only_rec_10"])
def test_three_updates_gradient_probe_is_bit_identical(synthetic, device, variant):
    context, graphs, y = synthetic
    model, coordinates = model_fixture(context, graphs[0], device)
    spec = variant_registry(context)[variant][1]
    args = model, coordinates, graphs[0], y[:8], graphs[1], context.plan, spec, True
    off = train_variant(*args, [], 0, 0, 1, device)
    on = train_variant(*args, [1, 2, 3], 0, 0, 1, device)
    assert not off.probes and [probe["epoch"] for probe in on.probes] == [1, 2, 3]
    assert_bit_identical(off.trace, on.trace)
    for arm in ("B", "C"):
        assert_bit_identical(off.modules[arm].state_dict(), on.modules[arm].state_dict())
        assert_bit_identical(off.optimizers[arm].state_dict(), on.optimizers[arm].state_dict())
        for unprobed, probed in zip(off.modules[arm].parameters(), on.modules[arm].parameters()):
            assert_bit_identical(unprobed.grad, probed.grad)
        stats = on.probes[0]["arms"][arm]
        assert set(stats["modules"]) == {"U", "V", "chi", "W1", "W2"}
        assert stats["overall"]["norms"]["rec1"] > 0.
        assert stats["lambda_eff_rec2"] == (0.25 if variant == "scan_lam05" else 1.)
        assert 0 <= stats["output_delta_decision_gradient_norm_fraction"]["rec2"] <= 1.000001


@pytest.mark.parametrize("device", DEVICES)
def test_composition_training_matches_v1_step_alignment(synthetic, device):
    context, graphs, y = synthetic
    model, coordinates = model_fixture(context, graphs[0], device)
    plan = deepcopy(context.plan)
    plan["graphcpf"]["batch_size"] = 3  # Includes a short final source and target batch.
    expected, _, fitted = adapt_pair(model, coordinates, graphs[0], y[:8], graphs[1], plan, 1, 0, 1, device)
    actual = train_variant(model, coordinates, graphs[0], y[:8], graphs[1], plan, {"lambda_rec": 0.1},
                           True, [1, 2, 3], 1, 0, 1, device)
    for arm in ("B", "C"):
        assert_bit_identical(fitted["adapters"][arm], actual.modules[arm].state_dict())
        assert_bit_identical(expected[arm], actual.logits[arm])


def run_script(root, script, *args, ok=True):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    result = subprocess.run([sys.executable, "-B", str(root / "src" / script), *args],
                            cwd=root, env=env, capture_output=True, text=True, timeout=180)
    assert (result.returncode == 0) == ok, result.stdout + result.stderr
    return result


def snapshot(path):
    return {str(file.relative_to(path)): (file.stat().st_mode, digest(file))
            for file in path.rglob("*") if file.is_file()}


def assert_replay_rejects_tampered_summary(context, summary, script, *args):
    published = summary.read_bytes()
    withheld = context.target_labels.with_suffix(".withheld")
    context.target_labels.rename(withheld)
    try:
        summary.write_bytes(published + b"\n")
        mismatch = run_script(context.root, script, *args, "--verify", ok=False)
        assert f"SHA-256 mismatch for {summary.name}" in mismatch.stderr
    finally:
        withheld.rename(context.target_labels)
        summary.write_bytes(published)


@pytest.mark.parametrize("device", DEVICES)
def test_landlock_and_independent_phase1_phase2_scores(synthetic, monkeypatch, device):
    context, _, _ = synthetic
    root = context.root
    before = snapshot(context.v1)
    target_digest = digest(context.target_labels)
    assert verify_v1(context)[0] == context.manifest
    blind1 = run_script(root, "diag_phase1_readonly.py", "--device", device)
    assert "LANDLOCK unlabeled denied 5 protected files" in blind1.stdout
    first_seal = re.search(r"PHASE1 READONLY SEAL ([0-9a-f]{64})", blind1.stdout)[1]
    assert first_seal == digest(root / "results/phase1_readonly.json")
    readonly = read_json(root / "results/phase1_readonly.json")
    assert len(readonly["units"]) == 36 and len(readonly["pooled"]) == 12
    assert len(readonly["D3c"]) == 36
    for domain in context.plan["domains"]:
        assert f"LANDLOCK M{domain} denied 4 protected files" in blind1.stdout
        assert f"D3c BLIND M{domain} units=9" in blind1.stdout
    assert len(readonly["D2"]["directions"]) == 12
    assert readonly["D2"]["strata"]["macro"]["C_minus_B"]["ci95"] is not None
    assert 0 <= readonly["D1"]["eta_dec"] <= 1
    with monkeypatch.context() as blocked:
        blocked.setattr("diag_phase1_score.load_scoring_labels", lambda *_: pytest.fail("labels opened before seal"))
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            score_phase1(context, "0" * 64)
        first_feature = next(iter(readonly["pooled"].values()))
        file = root / "results" / first_feature["name"]
        original = file.read_bytes()
        file.write_bytes(original + b"tampered")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            score_phase1(context, first_seal)
        file.write_bytes(original)
        malformed = deepcopy(readonly)
        malformed["D3c"][0]["margins"]["mean"] = []
        readonly_path = root / "results/phase1_readonly.json"
        sealed_bytes = readonly_path.read_bytes()
        save_json(readonly_path, malformed)
        with pytest.raises(ValueError, match="invalid D3c margins"):
            score_phase1(context, digest(readonly_path))
        readonly_path.write_bytes(sealed_bytes)

    first_args = ("--phase1-sha256", first_seal)
    summary1 = root / "reports/phase1_summary.json"
    assert not summary1.exists()
    assert not (root / "reports/phase1_d1_gate.json").exists()
    gate = readonly["D1"]["eta_dec"] < context.config["phase2_pilot"]["e3_trigger_eta_dec_threshold"]
    assert ("E3_dec_weighted" in select_variants(context, None, first_seal)) == gate

    variants = ["B0_ce_only", "B_node_mlp_rec", "scan_lam05"]
    if gate:
        variants.append("E3_dec_weighted")
    blind2 = run_script(root, "diag_phase2_train.py", "--device", device, *first_args, "--variants", *variants)
    assert "LANDLOCK unlabeled denied 5 protected files" in blind2.stdout
    for domain in (0, 1, 3):
        assert f"LANDLOCK M{domain} denied 4 protected files" in blind2.stdout

    shard_dir = context.shards[0].parent
    hidden_shards = shard_dir.with_name("source_labels_withheld")
    shard_dir.rename(hidden_shards)
    try:
        run_script(root, "diag_phase1_score.py", *first_args)
        duplicate = run_script(root, "diag_phase1_score.py", *first_args, ok=False)
        assert "published summary already exists" in duplicate.stderr
        assert_replay_rejects_tampered_summary(context, summary1, "diag_phase1_score.py", *first_args)
        assert not (root / "reports/phase1_d1_gate.json").exists()
        replay1 = run_script(root, "diag_phase1_score.py", *first_args, "--verify")
        assert f"PHASE1 INDEPENDENT VERIFY {first_seal} rescored=True" in replay1.stdout
    finally:
        hidden_shards.rename(shard_dir)
    report1 = read_json(summary1)
    assert set(report1["D3b"]["strata"]) >= {"macro", "source_M3"}
    assert len(report1["D3c"]["directions"]) == 12
    row = report1["units"][0]
    assert len(row["D3b"]["A"]["buckets"]) == 4
    assert all(bucket["graphs"] == 2 for bucket in row["D3b"]["A"]["buckets"].values())
    assert set(row["D3c"]) == {"mean", "max", "mean+max", "add", "add / sqrt(|V|)"}
    for model_row in row["D3b"].values():
        summary = model_row["calibration"]["temperature_scaled"]
        assert summary["optimal_NLL"] <= model_row["overall"]["NLL"] + 1e-10
    second_seal = re.search(r"PHASE2 BLIND FREEZE ([0-9a-f]{64})", blind2.stdout)[1]
    second_path = root / "results/phase2_pilot"
    assert second_seal == digest(second_path / "manifest.json")
    manifest = read_json(second_path / "manifest.json")
    assert len(manifest["artifacts"]) == 12 * len(variants)
    assert manifest["phase1_sha256"] == first_seal
    with monkeypatch.context() as blocked:
        blocked.setattr("diag_phase2_score.load_scoring_labels", lambda *_: pytest.fail("labels opened before pilot seal"))
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            score_phase2(context, "0" * 64)
        file = second_path / next(iter(manifest["artifacts"]))
        original = file.read_bytes()
        file.write_bytes(original + b"tampered")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            score_phase2(context, second_seal)
        file.write_bytes(original)

    second_args = ("--phase2-sha256", second_seal)
    run_script(root, "diag_phase2_score.py", *second_args)
    duplicate = run_script(root, "diag_phase2_score.py", *second_args, ok=False)
    assert "published summary already exists" in duplicate.stderr
    summary2 = root / "reports/phase2_pilot_summary.json"
    assert_replay_rejects_tampered_summary(context, summary2, "diag_phase2_score.py", *second_args)
    replay2 = run_script(root, "diag_phase2_score.py", *second_args, "--verify")
    assert f"PHASE2 INDEPENDENT VERIFY {second_seal} rescored=True" in replay2.stdout
    report2 = read_json(summary2)
    file.write_bytes(original + b"tampered")
    mismatch = run_script(root, "diag_phase2_score.py", *second_args, "--verify", ok=False)
    assert "SHA-256 mismatch" in mismatch.stderr
    file.write_bytes(original)
    assert len(report2["units"]["scan_lam05"]) == 12
    stats = report2["variants"]["scan_lam05"]["paired"]["C_minus_B"]["ACC"]["strata"]["macro"]
    assert stats["ci95"][0] <= stats["mean"] <= stats["ci95"][1]
    assert sum(stats[key] for key in ("wins", "ties", "losses")) == 4
    assert "C_minus_B" not in report2["variants"]["B_node_mlp_rec"]["paired"]
    if gate:
        assert report2["units"]["E3_dec_weighted"][0]["probes"] == []
    else:
        assert "E3_dec_weighted" not in report2["units"]
    assert (root / "reports/DIAGNOSTIC_REPORT.md").is_file()
    with pytest.raises(ValueError, match="explicit B0 gate"):
        authorize_full(context, ["B0_ce_only"], second_seal, False)
    authorize_full(context, ["B0_ce_only"], second_seal, True)
    if device == "cpu":
        full = run_script(root, "diag_phase2_train.py", "--device", device, *first_args, "--full",
                          "--pilot-sha256", second_seal, "--confirm-b0", "--variants", "B0_ce_only")
        assert "LANDLOCK M2 denied 4 protected files" in full.stdout
        full_seal = re.search(r"PHASE2 BLIND FREEZE ([0-9a-f]{64})", full.stdout)[1]
        run_script(root, "diag_phase2_score.py", "--full", "--phase2-sha256", full_seal)
        full_report = read_json(root / "reports/phase2_full_summary.json")
        assert len(full_report["units"]["B0_ce_only"]) == 36
        assert len(full_report["directions"]) == 12
    assert snapshot(context.v1) == before
    assert digest(context.target_labels) == target_digest


@pytest.mark.parametrize("eta,trigger", [(0.0999, True), (0.10, False), (0.11, False)])
def test_e3_requires_verified_phase1_seal(synthetic, monkeypatch, eta, trigger):
    context, _, _ = synthetic
    results = context.root / "results"
    reports = context.root / "reports"
    results.mkdir()
    readonly = results / "phase1_readonly.json"
    with pytest.raises(ValueError, match="phase1_readonly.json"):
        select_variants(context, ["B0_ce_only"], "0" * 64)

    sealed = {"schema": 1, "blind_sha256": context.digest, "config_sha256": context.config_sha256,
              "D1": {"eta_dec": eta}}
    save_json(readonly, sealed)
    seal = digest(readonly)
    assert not (reports / "phase1_summary.json").exists()
    assert not (reports / "phase1_d1_gate.json").exists()
    opened = []
    path_open = Path.open

    def record_open(path, *args, **kwargs):
        opened.append(path)
        return path_open(path, *args, **kwargs)

    with monkeypatch.context() as tracked:
        tracked.setattr(Path, "open", record_open)
        selected = select_variants(context, None, seal)
    assert opened == [readonly]
    assert ("E3_dec_only" in selected) == trigger
    if trigger:
        assert select_variants(context, ["E3_dec_only"], seal) == ["E3_dec_only"]
    else:
        with pytest.raises(ValueError, match="eta_dec < 0.10"):
            select_variants(context, ["E3_dec_only"], seal)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        select_variants(context, ["B0_ce_only"], "0" * 64)
    sealed["D1"]["eta_dec"] = 0.20 if trigger else 0.01
    save_json(readonly, sealed)
    with pytest.raises(ValueError, match="SHA-256 mismatch for phase1_readonly.json"):
        select_variants(context, ["B0_ce_only"], seal)


@pytest.mark.parametrize("asset", ["pin", "checkpoint", "adapter", "prediction"])
def test_v1_verifier_rejects_tampered_inventory(synthetic, asset):
    context, _, _ = synthetic
    paths = {"pin": next(iter(data_assets(context.v1.parents[1], context.plan).values())),
             "checkpoint": context.blind / checkpoint_name(0, 0),
             "adapter": context.blind / adapter_name(0, 0, 1),
             "prediction": context.blind / unit_name(0, 0, 1)}
    path = paths[asset]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="pin mismatch|SHA-256 mismatch"):
        verify_v1(context)
    assert digest(ROOT.parent / "GraphCPF-v1/reports/blind_manifest.json") == read_json(
        ROOT / "configs/diag_plan.json")["blind_sha256"]


def test_cluster_bootstrap_preserves_seed_pairing_and_bucket_ties():
    units = [{"source": 3, "target": target, "seed": seed,
              "delta": (seed - 1) * (1 if target == 1 else -1)}
             for target in (1, 2) for seed in (0, 1, 2)]
    value = paired_summary(group_units(units), [0, 1, 2], 100, lambda row: row["delta"])
    assert value["strata"]["macro"]["ci95"] == [0., 0.]
    assert value["directions"]["M3->M1"]["ci95"][0] < 0.
    buckets = bucket_split(np.array([4, 2, 2, 3, 4]), np.array([8, 2, 1, 4, 5]))
    assert [part.tolist() for part in buckets] == [[2, 1], [3], [4], [0]]
    assert temperature_fit(np.array([1., -1.]), np.array([1, 0]))["limit"] == "zero_temperature"
    assert temperature_fit(np.array([-1., 1.]), np.array([1, 0]))["limit"] == "infinite_temperature"
