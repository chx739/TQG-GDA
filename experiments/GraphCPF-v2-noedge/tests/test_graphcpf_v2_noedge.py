"""Synthetic regression and real Landlock tests for the Stage 3 pipeline."""
import ast
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import graphcpf_adapt as adapt
from graphcpf_adapt import (Adapter, conditional_batch, configure_torch, inference, initial_pair,
                           mean_margins, paired_steps, relationship, training_batches)
from graphcpf_blind import batch_views
from graphcpf_context import Coordinates, cache_no_edge, freeze_graphs, make_source, single_center
from graphcpf_data import EdgeAttributes, Graph, GraphInputs
from graphcpf_diagnostics import component_values, project, swap_margins
from graphcpf_entry import json_bytes
from graphcpf_protocol import COMPONENTS, MODELS, PAIR
from graphcpf_replay import FROZEN_BATCH, load_backbone_snapshot, logits
from graphcpf_seal import verify_reference
from graphcpf_score import paired_summary
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name


PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())
SETTINGS = PLAN["graphcpf"]


def legacy_functions(*names):
    path = ROOT.parent / "GraphCPF-v2/src/graphcpf_adapt.py"
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    namespace = vars(adapt).copy()
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return (namespace[name] for name in names)


def test_zero_initialization_and_center_leakage(monkeypatch):
    configure_torch("cpu")
    torch.manual_seed(88)
    g = Graph(torch.arange(5).reshape(-1, 1),
              torch.tensor([[0, 1, 2, 1], [1, 2, 0, 3]]),
              EdgeAttributes(torch.tensor([[0], [1], [0], [2]])))
    empty = Graph(g.x[:1], torch.empty((2, 0), dtype=torch.long),
                  EdgeAttributes(torch.empty((0, 1), dtype=torch.long)))
    model = make_source(PLAN).freeze()
    frozen = freeze_graphs(model, [g, empty], FROZEN_BATCH, "cpu")
    coords = toy_coordinates(frozen)
    with torch.no_grad():
        original = single_center(model, frozen[0].inputs, g.edge_index, g.edge_attr, coords.replacement)
        no_context = single_center(model, frozen[1].inputs, empty.edge_index, empty.edge_attr, coords.replacement)
        cached = cache_no_edge(frozen, [original, no_context], coords)
        batch = conditional_batch(cached, "cpu")
        models = initial_pair(SETTINGS, [3], 0, "cpu")

        def reject_route(*args):
            pytest.fail("The no-edge path attempted to compute edge routing")

        monkeypatch.setattr(Adapter, "edge_field", reject_route)
        for adapter in models.values():
            assert torch.equal(adapter.predict(batch), batch.x_minus)
        means = np.array([-0.3, 0.2], dtype=np.float64)
        for name, rows in inference(models, cached, means, 64, "cpu").items():
            assert np.max(np.abs(rows["margins"] - means)) < 1e-6, name
        assert torch.equal(relationship(batch, batch.x)[1], torch.zeros(64))

        adapter = models["B_no_edge"]
        adapter.w2.weight.normal_(std=0.05)
        for i, v in enumerate(original.centers):
            changed = frozen[0].inputs.clone()
            changed[v] = torch.randn_like(changed[v]) * 10000
            tested = single_center(model, changed, g.edge_index, g.edge_attr, coords.replacement)
            altered = conditional_batch(cache_no_edge([frozen[0]], [tested], coords), "cpu")
            torch.testing.assert_close(batch.x_minus[i], altered.x_minus[i], atol=1e-6, rtol=0)
            torch.testing.assert_close(adapter.predict(batch)[i], adapter.predict(altered)[i], atol=1e-6, rtol=0)


def test_pair_parameters_and_batch_schedule_match_v2_bitwise():
    old_plan = json.loads((ROOT.parent / "GraphCPF-v2/configs/plan.json").read_bytes())
    assert SETTINGS == old_plan["graphcpf"]
    old_initial, old_steps, old_batches = legacy_functions("initial_adapters", "paired_steps", "training_batches")
    for seed in PLAN["seeds"]:
        models = initial_pair(SETTINGS, [3], seed, "cpu")
        archived = old_initial(SETTINGS, [3], seed, True, "cpu")["B_no_edge"].state_dict()
        for model in models.values():
            assert set(model.state_dict()) == {"w1.weight", "w2.weight", "w_R"}
            assert list(model.w1.weight.shape) == [112, 64] and list(model.w2.weight.shape) == [64, 112]
            assert model.w1.weight.numel() + model.w2.weight.numel() == 14336
            assert torch.count_nonzero(model.w2.weight) == torch.count_nonzero(model.w_R) == 0
            for key, value in model.state_dict().items():
                assert torch.equal(value, archived[key])
                assert value.data_ptr() != models["C_no_edge" if model is models["B_no_edge"] else "B_no_edge"].state_dict()[key].data_ptr()

    settings = {**SETTINGS, "batch_size": 4, "epochs": 3}
    ours = tuple(paired_steps(5, 14, settings, [1, 2, 0]))
    theirs = tuple(old_steps(5, 14, settings, [1, 2, 0]))
    assert len(ours) == 12 and ours[0].lr == settings["lr"] and ours[-1].lr == settings["lr_min"]
    pairs = zip(training_batches("B_no_edge", ours), training_batches("C_no_edge", ours),
                old_batches("B_no_edge", theirs, True), old_batches("C_2", theirs, True), strict=True)
    saw_independent = False
    for b, c, old_b, old_c in pairs:
        assert b[0] is c[0]  # Classification and first condition consume these shared indices.
        assert len(b[1]) == len(c[1])
        saw_independent |= not np.array_equal(b[0], b[1])
        for new, old in ((b, old_b), (c, old_c)):
            assert new[0].tobytes() == old[0].tobytes() and new[1].tobytes() == old[1].tobytes()
            assert new[2:] == old[2:]
    assert saw_independent


def test_projection_zero_and_near_zero_variance_and_addition():
    r = np.array([[3, 4], [3, 4], [3, 4], [3, 4], [0, 0]], dtype=np.float64)
    v = np.array([[2, 0], [0, 0], [1e-8, 0], [2, 0], [1, 1]], dtype=np.float64)
    valid = np.array([True, True, True, False, True])
    alpha, parallel, perp = project(r, v, valid)
    expected = np.array([6 / (4 + 1e-12), 0, 3e-8 / (1e-16 + 1e-12), 0, 0])
    np.testing.assert_allclose(alpha, expected)
    np.testing.assert_allclose(parallel + perp, r * valid[:, None])
    np.testing.assert_allclose((perp * v).sum(axis=1), alpha * 1e-12, atol=1e-12)
    np.testing.assert_array_equal(parallel[[1, 3, 4]], 0)
    np.testing.assert_array_equal(perp[3], 0)
    weights = {"m": np.array([2., 3.])}
    values, parts = component_values({"m": {"relations": r}, "variance": v}, weights, valid, {"m": 1.7})
    np.testing.assert_allclose(parts["m"]["parallel"] + parts["m"]["perpendicular"], (r @ weights["m"]) * valid)
    np.testing.assert_array_equal(parts["m"]["constant"], [1.7] * len(r))
    assert values["m"]["parallel_energy_fraction"][4] == values["m"]["perpendicular_energy_fraction"][4] == 0


def test_energy_fractions_regularize_tiny_relationship_energy():
    r = np.array([[1e-7, 1e-7], [1e-7, 1e-7], [0, 0]], dtype=np.float64)
    v = np.array([[1., 0.], [1., 0.], [0., 0.]])
    valid = np.array([True, False, True])
    rows = {"m": {"relations": r}, "variance": v}
    values, _ = component_values(rows, {"m": np.array([1., 2.])}, valid, {"m": 1.5})
    alpha, parallel, perp = project(r, v, valid)
    denominator = (r * r).sum(axis=1) + 1e-12
    np.testing.assert_array_equal(alpha[1:], 0)
    for name, part in (("parallel", parallel), ("perpendicular", perp)):
        fraction = values["m"][f"{name}_energy_fraction"]
        np.testing.assert_allclose(fraction, (part * part).sum(axis=1) / denominator, atol=0, rtol=1e-12)
        assert 0 < fraction[0] < .011


@pytest.mark.parametrize("equal_owner", ["weight", "representation", "neither"])
def test_swap_effects_and_degenerate_identities(equal_owner):
    b = Adapter("B_var", SETTINGS, []).eval()
    c = deepcopy(b)
    with torch.no_grad():
        b.w_R[0] = 1
        c.w_R[0] = 1 if equal_owner == "weight" else 4
    base = np.array([0.3, -0.3])
    rb = np.zeros((2, 64), dtype=np.float32)
    rb[:, 0] = [1, 2]
    rc = rb.copy()
    if equal_owner != "representation":
        rc[:, 0] = [2, 5]
    bb = base + rb[:, 0]
    cc = base + rc[:, 0] * c.w_R[0].item()
    rows = {"B_2": {"relations": rb, "margins": bb}, "C_2": {"relations": rc, "margins": cc}, "batch_size": 1}
    swap = swap_margins(rows, {"B_2": b, "C_2": c}, base, "cpu")
    bc, cb = swap["w_B_r_C"], swap["w_C_r_B"]
    np.testing.assert_array_equal(bc, base + rc[:, 0])
    np.testing.assert_array_equal(cb, base + rb[:, 0] * c.w_R[0].item())
    expected = (rc[:, 0] - rb[:, 0]) * (c.w_R[0] - b.w_R[0]).detach().item()
    np.testing.assert_allclose(cc - bc - cb + bb, expected, atol=1e-12)
    if equal_owner == "weight":
        np.testing.assert_array_equal(bc, cc)
        np.testing.assert_array_equal(cb, bb)
    if equal_owner == "representation":
        np.testing.assert_array_equal(bc, bb)
        np.testing.assert_array_equal(cb, cc)


def test_bootstrap_keeps_all_targets_of_one_source_checkpoint():
    a, b = (0, 1), (0, 2)
    data = {a: [1., -1.], b: [-1., 1.]}
    chosen = {0: np.array([[0, 0], [1, 1], [0, 1]])}
    result = paired_summary(data, [a, b], chosen)
    assert result["ci95"] == [0., 0.] and result["ties"] == 2
    assert result["unit_counts"] == {"wins": 2, "ties": 0, "losses": 2}


def toy_coordinates(frozen):
    width = SETTINGS["d"]
    return Coordinates(torch.stack([g.inputs.mean(dim=0) for g in frozen]).mean(0),
                       np.zeros(width), 1., np.zeros(width), 1.,
                       np.stack((np.zeros(width), np.ones(width))), 1.)


def make_tu_fixture(root, raw, device):
    for name in ("src", "scripts", "docs", "tests"):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / ".gitignore", root / ".gitignore")
    (root / "configs").mkdir()
    (root / "reports").mkdir()
    raw.mkdir()
    data = root.parents[1] / "data"
    data.mkdir()
    bounds = np.cumsum([0, 3, 4, 5, 6])
    rosters = {d: np.arange(bounds[d], bounds[d + 1]) for d in range(4)}
    graph_count = int(bounds[-1])
    labels = np.arange(graph_count, dtype=np.int64) % 2
    settings = {**SETTINGS, "batch_size": 2, "epochs": 2, "bootstrap_replicates": 32}
    plan = {**PLAN, "raw": str(raw), "graph_count": graph_count, "seeds": [0], "graphcpf": settings}
    for d, ids in rosters.items():
        np.save(data / f"idx_Mutagenicity_{d}.npy", ids)
    node, indicator, edges, edge_labels = [], [], [], []
    for i in range(graph_count):
        for j in range(4):
            node.append(str((i * 2 + j) % 14))
            indicator.append(str(i + 1))
        if i != 2:  # An edgeless graph exercises the zero contribution and mask.
            for u, v, attr in ((1, 2, "0"), (2, 3, "2"), (3, 1, "1")):
                edges.extend((f"{4 * i + u},{4 * i + v}", f"{4 * i + v},{4 * i + u}"))
                edge_labels.extend((attr, attr))
    for field, records in (("A", edges), ("edge_labels", edge_labels), ("graph_indicator", indicator),
                           ("node_labels", node), ("graph_labels", map(str, labels))):
        (raw / f"Mutagenicity_{field}.txt").write_text("\n".join(records) + "\n")
    plan["pins"] = {
        key: sha256((root.parents[1] / key if key.startswith("data/") else raw / key).read_bytes()).hexdigest()
        for key in PLAN["pins"]
    }
    write_toy_archives(root, plan, rosters, labels, device)
    write_toy_scored_reference(root, plan)
    (root / "configs/plan.json").write_bytes(json_bytes(plan))
    return plan, rosters


def write_toy_archives(root, plan, rosters, labels, device):
    archives = {v: root.parent / f"GraphCPF-{v}" for v in ("v1", "v2")}
    for old in archives.values():
        (old / "reports").mkdir(parents=True)
        (old / "results/blind").mkdir(parents=True)
        # Canary files let the real isolation probes reject historical shards too.
        (old / "results/source_labels").mkdir()
        for source in plan["domains"]:
            (old / f"results/source_labels/M{source}.json").write_bytes(b"synthetic canary")
    artifacts = {v: {} for v in archives}

    def output(v, name, data):
        path = archives[v] / "results/blind" / name
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            torch.save(data, path)
        artifacts[v][name] = sha256(path.read_bytes()).hexdigest()
        return artifacts[v][name]

    graph_input = GraphInputs(plan)
    settings = plan["graphcpf"]
    for source, source_ids in rosters.items():
        torch.manual_seed(source + 123)
        model = make_source(plan).to(device).freeze()
        ckpt = output("v1", checkpoint_name(0, source),
                      {"schema": 1, "seed": 0, "source": source, "model": model.cpu().state_dict()})
        model.to(device)
        frozen_s = freeze_graphs(model, graph_input.graphs(source_ids), 64, device)
        coords = toy_coordinates(frozen_s)
        _, train_routed = batch_views(model, frozen_s, coords, device)
        head = np.random.default_rng(source).normal(0, 0.1, SETTINGS["d"] + 1)
        mean_s = mean_margins(frozen_s, head)
        for target, ids in rosters.items():
            if target == source:
                continue
            old_scores = [[0., 0.2 * (-1)**int(i)] for i in ids]
            unit = unit_name(0, source, target)
            common = {"seed": 0, "source": source, "target": target, "ids": ids.tolist(), "checkpoint_sha256": ckpt}
            output("v1", unit, json_bytes({**common, "logits": {"A": old_scores}}))
            frozen_t = freeze_graphs(model, graph_input.graphs(ids), 64, device)
            _, routed = batch_views(model, frozen_t, coords, device)
            mean_t = mean_margins(frozen_t, head)
            mods = {name: Adapter(name, settings, [3]).to(device) for name in ("B_2", "C_2", "B_var")}
            with torch.no_grad():
                for adapter in mods.values():
                    adapter.w_R.normal_(0, 0.5)
                    if adapter.kind != "B_var":
                        adapter.w2.weight.normal_(0, .05)
            predictions = {name: logits(row["margins"]).tolist()
                           for name, row in inference(mods, routed, mean_t, 2, device).items()}
            if [source, target] in plan["pilot_directions"]:
                old_initial, _, old_fit = legacy_functions("initial_adapters", "training_batches", "fit_adapter")
                adapter = old_initial(settings, [3], 0, True, device)["B_no_edge"]
                schedule = tuple(paired_steps(len(train_routed), len(routed), settings, [0, source, target]))
                old_fit("B_no_edge", adapter, train_routed, routed, mean_s, labels[source_ids], schedule,
                        settings, device, True)
                mods["B_no_edge"] = adapter
                margin = inference({"B_no_edge": adapter}, routed, mean_t, 2, device)["B_no_edge"]["margins"]
                predictions["B_no_edge"] = logits(margin).tolist()
            saved = {"schema": 2, "seed": 0, "source": source, "target": target, "coordinates": coords.state_dict(),
                     "mean_head": torch.from_numpy(head),
                     "adapters": {name: adapter.cpu().state_dict() for name, adapter in mods.items()}}
            digest = output("v2", adapter_name(0, source, target), saved)
            output("v2", unit, json_bytes({**common, "schema": 2, "adapter_sha256": digest,
                                           "logits": {**predictions, "A_0": old_scores}}))
    record = {}
    for version, schema in (("v1", 1), ("v2", 2)):
        manifest = {"schema": schema, "pins": plan["pins"], "artifacts": artifacts[version], **record}
        content = json_bytes(manifest)
        (archives[version] / "reports/blind_manifest.json").write_bytes(content)
        anchor = sha256(content).hexdigest()
        plan[f"{version}_blind_sha256"] = anchor
        record[version] = {"manifest": anchor, "artifacts": artifacts[version]}


def write_toy_scored_reference(root, plan):
    reports = root.parent / "GraphCPF-v2/reports"
    stamp = {"schema": 2, "blind_sha256": plan["v2_blind_sha256"]}
    value = {"ci95": [0.125, 0.375], "mean": 0.25, "wins": 7, "ties": 0, "losses": 5}
    aggregate = {**stamp, "strata": {"macro": {"delta": {"Delta_target": {"ACC": value}}}},
                 "directions": {f"{s}->{t}": {} for s, t in directions(plan)},
                 "units": [{} for _ in directions(plan)]}
    files = {"results_aggregate.json": json_bytes(aggregate),
             "diagnostic_summary.json": json_bytes(stamp), "REPORT.md": b"Synthetic report\n"}
    for name, data in files.items():
        (reports / name).write_bytes(data)
    outputs = {name: sha256(data).hexdigest() for name, data in files.items()}
    manifest = json_bytes({**stamp, "outputs": outputs})
    (reports / "diagnostic_manifest.json").write_bytes(manifest)
    plan["v2_diagnostic_sha256"] = sha256(manifest).hexdigest()
    gate = json.loads((ROOT / "reports/gate_record.json").read_bytes())
    gate.update({"blind_sha256": stamp["blind_sha256"], "source_sha256": outputs["results_aggregate.json"],
                 "ci95_lower_pp": value["ci95"][0], "ci95_pp_exact": value["ci95"], "mean_pp": value["mean"],
                 "direction_wins_ties_losses": [7, 0, 5]})
    gate["scope"]["seeds"] = plan["seeds"]
    gate["scope"]["units"] = len(aggregate["units"])
    (root / "reports/gate_record.json").write_bytes(json_bytes(gate))


@contextmanager
def altered(path, contents):
    original = path.read_bytes()
    try:
        path.write_bytes(contents)
        yield
    finally:
        path.write_bytes(original)


def test_formal_digest_path_rejects_repository_paths_through_symlink(tmp_path):
    repo = tmp_path / "repo"
    experiment = repo / "experiments/GraphCPF-v2-noedge"
    shutil.copytree(ROOT / "scripts", experiment / "scripts")
    (experiment / "logs").mkdir()
    archive = repo / "experiments/GraphCPF-v2/reports"
    archive.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    run = alias / "experiments/GraphCPF-v2-noedge/scripts/run.sh"
    for directory in (experiment / "logs", alias / "experiments/GraphCPF-v2/reports"):
        digest = directory / "external.sha256"
        result = subprocess.run(["bash", str(run), "formal", "--approved", "--blind-sha256-file", str(digest)],
                                text=True, capture_output=True, timeout=15)
        assert result.returncode == 2 and "Usage:" in result.stderr
        assert not digest.exists() and not (experiment / "logs/run.log").exists()


def test_checkpoint_identity_is_validated_even_for_pinned_bytes(tmp_path):
    configure_torch("cpu")
    root = tmp_path / "repo/experiments/GraphCPF-v2-noedge"
    plan, _ = make_tu_fixture(root, tmp_path / "raw", "cpu")
    refs = verify_reference(root, plan)
    path = root.parent / "GraphCPF-v1/results/blind/checkpoint-seed0-M0.pt"
    saved = torch.load(path, weights_only=True)
    saved["source"] = 1
    torch.save(saved, path)
    refs["v1"]["artifacts"][path.name] = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="historical backbone checkpoint identity mismatch"):
        load_backbone_snapshot(root, plan, refs, 0, 0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_landlock_closed_loop_and_tamper_before_labels(tmp_path, device):
    if device == "cuda" and os.getenv("GRAPHCPF_TEST_CUDA") != "1":
        pytest.skip("Set GRAPHCPF_TEST_CUDA=1 to exercise CUDA")
    configure_torch(device)
    root = tmp_path / "repo/experiments/GraphCPF-v2-noedge"
    raw = tmp_path / "raw"
    plan, rosters = make_tu_fixture(root, raw, device)
    historical = [path for version in ("v1", "v2")
                  for path in (root.parent / f"GraphCPF-{version}").rglob("*") if path.is_file()]
    untouched = {path: sha256(path.read_bytes()).hexdigest() for path in historical}
    env = {**os.environ, "GRAPHCPF_PYTHON": sys.executable}

    def cli(*args, fail=None):
        result = subprocess.run(["bash", str(root / "scripts/run.sh"), *args], cwd=root,
                                env=env, text=True, capture_output=True, timeout=180)
        if fail is not None:
            assert result.returncode != 0 and fail in result.stderr, result.stdout + result.stderr
        else:
            assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    assert f"HISTORICAL PREFLIGHT v2_diagnostic_sha256={plan['v2_diagnostic_sha256']}" in cli("preflight")
    archived_reports = root.parent / "GraphCPF-v2/reports"
    failures = (
        (root.parent / "GraphCPF-v1/reports/blind_manifest.json", "v1 blind manifest SHA-256 mismatch"),
        (archived_reports / "blind_manifest.json", "v2 blind manifest SHA-256 mismatch"),
        (archived_reports / "diagnostic_manifest.json", "v2 diagnostic manifest SHA-256 mismatch"),
        (archived_reports / "results_aggregate.json", "v2 scored artifact SHA-256 mismatch for results_aggregate.json"),
        (archived_reports / "diagnostic_summary.json", "v2 scored artifact SHA-256 mismatch for diagnostic_summary.json"),
    )
    for path, reason in failures:
        with altered(path, path.read_bytes() + b"tampered"):
            assert "SOURCE READY" not in cli("prepare-source", "--source", "0", fail=reason)
            assert not (root / "results/source_labels").exists()
    scored_manifest = archived_reports / "diagnostic_manifest.json"
    bad_linkage = json.loads(scored_manifest.read_bytes())
    bad_linkage["blind_sha256"] = "0" * 64
    bad_bytes = json_bytes(bad_linkage)
    forged_plan = {**plan, "v2_diagnostic_sha256": sha256(bad_bytes).hexdigest()}
    with (altered(scored_manifest, bad_bytes), altered(root / "configs/plan.json", json_bytes(forged_plan))):
        cli("preflight", fail="v2 diagnostic manifest blind linkage")
        cli("prepare-source", "--source", "0", fail="v2 diagnostic manifest blind linkage")
        assert not (root / "results/source_labels").exists()
    gate_path = root / "reports/gate_record.json"
    gate = json.loads(gate_path.read_bytes())
    gate["ci95_pp_exact"][0] += 1e-8
    with altered(gate_path, json_bytes(gate)):
        cli("preflight", fail="v2 scored gate differs")
        cli("prepare-source", "--source", "0", fail="v2 scored gate differs")
        assert not (root / "results/source_labels").exists()

    for source in plan["domains"]:
        assert f"SOURCE READY M{source}" in cli("prepare-source", "--source", str(source))
        path = root / f"results/source_labels/M{source}.json"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert json.loads(path.read_bytes())["ids"] == rosters[source].tolist()
    if device == "cpu":
        # A worker can emit a coherently hashed but semantically invalid payload.
        worker = root / "src/graphcpf_blind.py"
        body = worker.read_text()
        bad = body.replace('"source_ids": torch.from_numpy(source_ids)',
                           '"source_ids": torch.from_numpy(source_ids[::-1].copy())')
        assert bad != body
        with altered(worker, bad.encode()):
            failed = cli("blind", "--device", device, fail="sealed adapter source_ids differs")
        assert "BLIND FREEZE" not in failed
        assert not (root / "reports/blind_manifest.json").exists()
        assert not (root / "results/blind").exists()
    output = cli("blind", "--device", device)
    print(f"Synthetic {device} Landlock:\n{output}", end="")
    assert sum(line.startswith("BLIND SOURCE ") for line in output.splitlines()) == 4
    digest = output.strip().splitlines()[-1].removeprefix("BLIND FREEZE ")
    assert len(digest) == 64
    external = tmp_path / "external-sha256"
    external.write_text(digest)
    assert cli("blind", "--device", device).strip() == f"BLIND FREEZE {digest}"
    assert f"SCORED {digest} units=12" in cli("score", "--blind-sha256", external.read_text())
    assert f"INDEPENDENT VERIFY {digest} units=12 rescored=True" in cli("verify", "--blind-sha256", external.read_text())

    aggregate = json.loads((root / "reports/results_aggregate.json").read_bytes())
    assert len(aggregate["units"]) == 12 and len(aggregate["directions"]) == 12
    assert sum("B_no_edge_historical" in row["metrics"] for row in aggregate["units"]) == 4
    for row in aggregate["units"]:
        assert all(model in row["metrics"] for model in PAIR)
        assert all(f"{model}_{part}" in row["metrics"] for model in MODELS for part in COMPONENTS)
        if [row["source"], row["target"]] in plan["pilot_directions"]:
            assert set(row["deltas"]["B_no_edge − historical B_no_edge"].values()) == {0.}
    for source, target in directions(plan):
        case = torch.load(root / "results/blind" / adapter_name(0, source, target), weights_only=True)
        assert case["distributions"]["target_incident_count"].numel() == len(rosters[target])
        assert set(case["distributions"]["source_projection"]) == set(MODELS)
        if target == 0:
            unit = json.loads((root / "results/blind" / unit_name(0, source, target)).read_bytes())
            invalid = case["distributions"]["target_incident_count"].numpy() < 2
            assert invalid.any() and (~invalid).any()
            base = np.asarray(unit["logits"]["A_mu"])
            for model in MODELS:
                projection = np.asarray(unit["logits"][f"{model}_constant"])
                offset = unit["diagnostics"]["margin_transfer"]["source_constant_bias"][model]
                assert abs(offset) > 0
                np.testing.assert_array_equal(projection[:, 0], base[:, 0])
                np.testing.assert_allclose((projection - base)[invalid, 1], offset, atol=1e-15, rtol=0)
                np.testing.assert_allclose((projection - base)[~invalid, 1], offset, atol=1e-15, rtol=0)
    report = (root / "reports/REPORT.md").read_text()
    assert all(section in report for section in ("Swap margin diagnostics", "Projection diagnostics",
                                                  "pilot_M3->M0", "DisRFM-E", "source_M3"))

    # Missing target labels cannot mask a pre-label seal rejection.
    (raw / "Mutagenicity_graph_labels.txt").unlink()
    cli("score", "--blind-sha256", "0" * 64, fail="blind manifest SHA-256 mismatch")
    for name, message, stage in (
        ("src/graphcpf_adapt.py", "code SHA-256 mismatch", "score"),
        ("configs/plan.json", "code SHA-256 mismatch", "score"),
        ("results/blind/unit-seed0-M0-M1.json", "blind artifact SHA-256 mismatch", "score"),
        ("results/blind/diagnostic_summary.json", "blind artifact SHA-256 mismatch", "score"),
        ("results/blind/adapter-seed0-M0-M1.pt", "blind artifact SHA-256 mismatch", "verify"),
        ("../GraphCPF-v1/results/blind/checkpoint-seed0-M0.pt", "v1 artifact SHA-256 mismatch", "score"),
        ("../GraphCPF-v2/reports/blind_manifest.json", "v2 blind manifest SHA-256 mismatch", "score"),
        ("../GraphCPF-v2/reports/diagnostic_summary.json", "v2 scored artifact SHA-256 mismatch", "score"),
        ("../GraphCPF-v2/results/blind/adapter-seed0-M0-M1.pt", "v2 artifact SHA-256 mismatch", "verify"),
        ("reports/REPORT.md", "published artifact SHA-256 mismatch", "verify"),
    ):
        victim = root / name
        with altered(victim, victim.read_bytes() + b"tampered"):
            cli(stage, "--blind-sha256", digest, fail=message)
    if device == "cpu":
        assert_semantically_invalid_seals_rejected(root, cli)
    assert untouched == {path: sha256(path.read_bytes()).hexdigest() for path in historical}
    shutil.rmtree(root.parents[1])
    shutil.rmtree(raw)
    external.unlink()


def assert_semantically_invalid_seals_rejected(root, cli):
    from io import BytesIO

    sealed = root / "results/blind"
    unit = sealed / unit_name(0, 0, 1)
    checkpoint = sealed / adapter_name(0, 0, 1)
    for key, reason in (
        ("target", "sealed adapter checkpoint identity mismatch"),
        ("target_ids", "sealed adapter target_ids differs"),
        ("mean_head", "sealed adapter source mean_head differs"),
        ("coordinates", "sealed adapter source sigma2 differs"),
        ("distributions", "invalid sealed adapter tensor distributions.target_projection.B_2.alpha"),
    ):
        saved = torch.load(checkpoint, weights_only=True)
        if key == "target":
            saved[key] = 2
        elif key == "target_ids":
            saved[key] = saved[key].flip(0)
        elif key == "mean_head":
            saved[key] = saved[key] + 0.25
        elif key == "coordinates":
            saved[key]["sigma2"] += 0.25
        else:
            saved[key]["target_projection"]["B_2"]["alpha"] = torch.zeros(1, dtype=torch.float64)
        stream = BytesIO()
        torch.save(saved, stream)
        data = stream.getvalue()
        row = json.loads(unit.read_bytes())
        row["adapter_sha256"] = sha256(data).hexdigest()
        row_bytes = json_bytes(row)
        manifest = json.loads((sealed / "manifest.json").read_bytes())
        manifest["artifacts"].update({checkpoint.name: row["adapter_sha256"], unit.name: sha256(row_bytes).hexdigest()})
        manifest_bytes = json_bytes(manifest)
        digest = sha256(manifest_bytes).hexdigest()
        with (altered(checkpoint, data), altered(unit, row_bytes), altered(sealed / "manifest.json", manifest_bytes),
              altered(root / "reports/blind_manifest.json", manifest_bytes)):
            for stage in ("score", "verify"):
                cli(stage, "--blind-sha256", digest, fail=reason)

