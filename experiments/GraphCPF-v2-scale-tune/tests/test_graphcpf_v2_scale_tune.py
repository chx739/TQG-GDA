"""Numerical, endpoint, and real Linux Landlock coverage for scale-tune."""
from copy import deepcopy
import json
import multiprocessing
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
sys.path.insert(0, str(ROOT / "src"))

from graphcpf_adapt import Adapter, adapter_optimizer, configure_torch, inference, mean_margins, relation_penalty
from graphcpf_assets import load_graph_shard, read_labels_shard, torch_bytes, torch_read
from graphcpf_blind import historical_backbone, historical_unit, run_stage
from graphcpf_context import cache_no_edge, contexts, freeze_graphs, make_source, single_center
from graphcpf_cv import fold_inputs, fold_margin, stratified_folds
from graphcpf_data import EdgeAttributes, Graph, GraphInputs, batch_graphs, load_rosters
from graphcpf_entry import data_assets, hash_bytes, json_bytes
from graphcpf_fit import source_statistics
from graphcpf_history import DIAG, NOEDGE, V1, V2, archive_inventory, load_historical
from graphcpf_model import SourceGINE
from graphcpf_score import checkpoint_draws, contrasts, paired_summary
from graphcpf_seal import expected_graphs
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name

PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())


@pytest.fixture(autouse=True)
def deterministic():
    configure_torch("cpu")
    torch.manual_seed(318)


def test_exact_explicit_l2_derivative():
    weight = torch.tensor([1., -2., 4.], dtype=torch.float64, requires_grad=True)
    penalty = relation_penalty(weight, gamma=2., source_count=8)
    penalty.backward()
    assert penalty.item() == 21. / 8
    assert torch.equal(weight.grad, weight.detach() / 4)


def test_parameter_groups_and_zero_gamma_matches_legacy_only_with_matched_decay():
    settings = {**PLAN["graphcpf"], "wd_psi": 0.01}
    model = Adapter("B_no_edge", settings)
    with torch.no_grad():
        model.w_R.fill_(1)
    grouped = deepcopy(model)
    current = deepcopy(model)
    legacy = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    matched = adapter_optimizer(grouped, {**settings, "lr": .003}, relation_wd=.01)
    registered = adapter_optimizer(current, {**settings, "lr": .003})
    r, psi = registered.param_groups
    assert r["name"] == "relation" and r["weight_decay"] == 0 and r["params"][0] is current.w_R
    assert psi["name"] == "psi" and psi["weight_decay"] == .01
    assert [id(p) for p in psi["params"]] == [id(current.w1.weight), id(current.w2.weight)]
    for _ in range(4):
        for m, opt in ((model, legacy), (grouped, matched), (current, registered)):
            opt.zero_grad()
            loss = sum((w - .4).square().sum() for w in m.parameters())
            if m is not model:
                loss = loss + relation_penalty(m.w_R, 0, 9)
            loss.backward()
            opt.step()
    assert all(torch.equal(actual, expected) for actual, expected in zip(grouped.parameters(), model.parameters()))
    assert not torch.equal(current.w_R, model.w_R)
    assert torch.equal(current.w1.weight, model.w1.weight)


def ring_graph(n=5, multi=True):
    x = torch.arange(n).reshape(-1, 1) % 4
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    if multi:
        attrs = EdgeAttributes(torch.tensor([[0, 1], [1, 0], [0, 2], [1, 2]]),
                               torch.tensor([[.2, -.1], [.4, .3], [.6, .5], [.9, -.6]]))
    else:
        attrs = EdgeAttributes(torch.tensor([[0], [1], [0], [1]]))
    return Graph(x, edges, attrs)


def check_mask(model, graphs):
    data = batch_graphs(graphs, "cpu")
    r = model.encode_inputs(data)
    replacement = r.mean(dim=0).detach()
    fast = single_center(model, r, data.edge_index, data.edge_attr, replacement)
    assert len(fast.centers) < len(r)
    worst, leak = 0., 0.
    for i, center in enumerate(fast.centers):
        masked = r.detach().clone()
        masked[center] = replacement
        brute = model.forward_from_node_emb(masked, data.edge_index, data.edge_attr, data.batch)[center]
        worst = max(worst, float((brute - fast.masked[i]).abs().max().detach()))
        changed = r.detach().clone()
        changed[center] += torch.linspace(-1., 1., 128)
        alternative = single_center(model, changed, data.edge_index, data.edge_attr, replacement)
        leak = max(leak, float((alternative.masked[i] - fast.masked[i]).abs().max().detach()))
    assert worst < 1e-5
    assert leak < 1e-6
    print(f"MASK ERROR fast_vs_brute={worst:.9g} center_leakage={leak:.9g}")


@pytest.mark.parametrize("kind", ["synthetic", "real-label-free"])
def test_d128_exact_masking(kind):
    if kind == "synthetic":
        graph = ring_graph()
        isolated = Graph(torch.tensor([[1], [2]]), torch.empty((2, 0), dtype=torch.long),
                         EdgeAttributes(torch.empty((0, 2), dtype=torch.long), torch.empty((0, 2))))
        model = SourceGINE([4], [2, 3], 128, continuous_scale=[1., 2.]).freeze()
        check_mask(model, [graph, isolated])
    else:
        assets = GraphInputs(PLAN)
        rosters = load_rosters(ROOT.parents[1], PLAN)
        real = assets.graphs([ids[0] for ids in rosters.values()])
        isolated = Graph(torch.tensor([[1]]), torch.empty((2, 0), dtype=torch.long),
                         EdgeAttributes(torch.empty((0, 1), dtype=torch.long)))
        check_mask(make_source(PLAN, 128).freeze(), [*real, isolated])


@pytest.mark.parametrize("width, parameters", [(64, 14336), (128, 57344)])
def test_parameter_budget_and_zero_init(width, parameters):
    graph = ring_graph(multi=False)
    backbone = make_source(PLAN, width).freeze()
    frozen = freeze_graphs(backbone, [graph], 64, "cpu")
    stats = source_statistics(frozen, PLAN["graphcpf"])
    data = cache_no_edge(frozen, contexts(backbone, frozen, stats.replacement, "cpu", 64), stats)
    model = Adapter("B_no_edge", {"d": width, "no_edge_hidden_dim": 7 * width // 4})
    assert sum(p.numel() for name, p in model.named_parameters() if name != "w_R") == parameters
    assert model.w_R.numel() == width
    assert not torch.count_nonzero(model.w_R) and not torch.count_nonzero(model.w2.weight)
    means = np.array([.129])
    result = inference({"B": model}, data, means, 64, "cpu")
    assert np.max(np.abs(result["B"]["margins"] - means)) < 1e-6


def test_cv_validation_label_isolation():
    graphs = [ring_graph(5 + i % 3, multi=False) for i in range(12)]
    labels = np.repeat([0, 1], 6)
    train, valid = stratified_folds(labels, 5, 81011)[0]
    permuted = labels.copy()
    permuted[valid] = 1 - permuted[valid]
    backbone = make_source(PLAN).freeze()
    frozen = freeze_graphs(backbone, graphs, 64, "cpu")
    recipe = {**PLAN["scale_tune"]["default"], "epochs": 2}

    def run(y):
        parts = fold_inputs(backbone, frozen, train, valid, y[train], PLAN["graphcpf"], "cpu")
        return fold_margin(PLAN, recipe, 0, 0, 0, parts, y[train], "cpu")

    before, after = run(labels), run(permuted)
    np.testing.assert_array_equal(before, after)
    assert np.any(labels[valid] != permuted[valid])
    assert not set(train).intersection(valid)
    assert np.all(np.bincount(np.concatenate([v for _, v in stratified_folds(labels, 5, 81011)])) == 1)


def test_checkpoint_cluster_bootstrap_reuses_seed_draw_across_targets():
    draws = checkpoint_draws(PLAN)
    result = paired_summary({(0, 1): [1., 2., 3.], (0, 2): [3., 2., 1.]}, [(0, 1), (0, 2)], draws)
    assert result["ci95"] == [2., 2.]
    assert result["wins"] == 2 and result["unit_counts"]["wins"] == 6


def test_variance_width_contrasts_use_matched_and_historical_inputs():
    pairs = contrasts("stage3", [])
    assert pairs["width_B_var"] == (("stage2/B_var", "stage1b/bridge_B_var"),)
    assert pairs["width_B_var_plus_optimizer_change_vs_historical"] == (
        ("stage2/B_var", "stage1b/historical_B_var"),)
    assert pairs["width_A_0"] == (("stage2/A_0", "stage1b/A_0"),)
    assert pairs["width_A_mu"] == (("stage2/A_mu", "stage1b/A_mu"),)
    assert pairs["width_same_default_protocol_C"] == (("stage2/default_C", "stage1b/bridge_C"),)


def test_pinned_real_historical_preflight_without_graph_labels():
    history = archive_inventory(ROOT, PLAN)
    assert len(history) == 179
    assert all("source_labels" not in path and "graph_labels" not in path for path in history)


def test_historical_mean_replay_all_units_label_free():
    subprocess.run(["nvidia-smi", "-i", "0"], check=True)
    if not torch.cuda.is_available():
        pytest.skip("archived Mean inference uses CUDA")
    assert not subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
    process = multiprocessing.get_context("spawn").Process(target=replay_historical_mean)
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
    assert process.exitcode == 0


def replay_historical_mean():
    configure_torch("cuda")
    rosters = load_rosters(ROOT.parents[1], PLAN)
    history = archive_inventory(ROOT, PLAN)
    inputs = GraphInputs(PLAN)
    graphs = {source: inputs.graphs(ids) for source, ids in rosters.items()}
    worst = 0.
    for seed in PLAN["seeds"]:
        for source in PLAN["domains"]:
            backbone = historical_backbone(ROOT, history, PLAN, seed, source, "cuda")
            targets = [t for t in rosters if t != source]
            snapshot = load_historical(ROOT, history, V2, adapter_name(seed, source, targets[0]), tensor=True)
            for target in targets:
                frozen = freeze_graphs(backbone, graphs[target], 64, "cuda")
                means = mean_margins(frozen, snapshot["mean_head"].numpy())
                _, error = historical_unit(ROOT, {"history": history}, seed, source, target,
                                           rosters[target], means, snapshot)
                worst = max(worst, error)
    print(f"HISTORICAL MEAN REPLAY units=36 max_abs_error={worst:.9g}")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json_bytes(value)
    path.write_bytes(contents)
    return hash_bytes(contents)


@pytest.fixture
def synthetic(tmp_path):
    repo = tmp_path / "repo"
    exp = repo / "experiments/GraphCPF-v2-scale-tune"
    shutil.copytree(ROOT, exp, ignore=shutil.ignore_patterns("results", "reports", "logs", "__pycache__"))
    (exp / "reports").mkdir()
    (exp / "logs").mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    plan = deepcopy(PLAN)
    plan["raw"] = str(raw)
    plan["seeds"] = [0]
    plan["graph_count"] = 40
    plan["source_train"]["epochs"] = 2
    plan["scale_tune"]["A1"]["epochs"] = [1, 2, 3]
    plan["scale_tune"]["default"]["epochs"] = 2
    rosters = {d: np.arange(10 * d, 10 * (d + 1)) for d in plan["domains"]}
    for d, ids in rosters.items():
        (repo / "data").mkdir(exist_ok=True)
        np.save(repo / f"data/idx_Mutagenicity_{d}.npy", ids)
    edges, nodes, indicators, bonds, labels = [], [], [], [], []
    for id_ in range(plan["graph_count"]):
        n = 4 + id_ % 3
        offset = len(nodes)
        nodes.extend(str((i + id_) % 8) for i in range(n))
        indicators.extend([str(id_ + 1)] * n)
        labels.append(str(id_ % 2))
        if id_ % 10:
            for i in range(n):
                edges.append(f"{offset + i + 1},{offset + (i + 1) % n + 1}")
                bonds.append(str((id_ + i) % 3))
    for name, values in (("A", edges), ("node_labels", nodes), ("graph_indicator", indicators),
                         ("edge_labels", bonds), ("graph_labels", labels)):
        (raw / f"Mutagenicity_{name}.txt").write_text("\n".join(values) + "\n")
    plan["pins"] = {key: hash_bytes(path.read_bytes()) for key, path in data_assets(repo, plan).items()}
    for archive in (V1, V2, NOEDGE):
        historical = exp.parent / archive
        models = historical / "results/blind"
        models.mkdir(parents=True)
        # Archived labels are a negative Landlock probe in the workers.
        historical_shards = historical / "results/source_labels"
        historical_shards.mkdir()
        for source in plan["domains"]:
            (historical_shards / f"M{source}.json").write_text("synthetic placeholder")
        artifacts = {}
        for source in plan["domains"]:
            name = checkpoint_name(0, source)
            if archive == V1:
                contents = torch_bytes({"schema": 1, "seed": 0, "source": source,
                                        "model": make_source(plan, 64).state_dict()})
                (models / name).write_bytes(contents)
                artifacts[name] = hash_bytes(contents)
        for s, t in directions(plan):
            row = {"seed": 0, "source": s, "target": t, "ids": rosters[t].tolist(),
                   "logits": {key: [[0., .125]] * 10 for key in ("A_0", "A_mu", "B_var", "B_no_edge", "C_no_edge")}}
            artifacts[unit_name(0, s, t)] = dump(models / unit_name(0, s, t), row)
            if archive == V2:
                contents = torch_bytes({"schema": 2, "seed": 0, "source": s, "target": t,
                                        "mean_head": torch.tensor([0.] * 64 + [.125], dtype=torch.float64),
                                        "coordinates": {"replacement": torch.zeros(64), "mu2": torch.zeros(64),
                                                        "sigma2": 1.}})
                name = adapter_name(0, s, t)
                (models / name).write_bytes(contents)
                artifacts[name] = hash_bytes(contents)
        reports = historical / "reports"
        blind = dump(reports / "blind_manifest.json", {"pins": plan["pins"], "artifacts": artifacts})
        aggregate = dump(reports / "results_aggregate.json", {"blind_sha256": blind})
        score = dump(reports / "diagnostic_manifest.json", {"blind_sha256": blind,
                     "outputs": {"results_aggregate.json": aggregate}})
        plan["historical_pins"][archive] = {"blind_manifest.json": blind, "diagnostic_manifest.json": score}
    diag = exp.parent / DIAG
    first = dump(diag / "results/phase1_readonly.json", {})
    second = dump(diag / "results/phase2_pilot/manifest.json", {})
    summary = dump(diag / "reports/phase1_summary.json", {})
    blind = plan["historical_pins"][V1]["blind_manifest.json"]
    plan["historical_pins"][DIAG] = {
        "reports/phase1_d1_gate.json": dump(diag / "reports/phase1_d1_gate.json",
                                           {"blind_sha256": blind, "phase1_sha256": first, "summary_sha256": summary}),
        "reports/phase2_full_gate.json": dump(diag / "reports/phase2_full_gate.json",
                                             {"blind_sha256": blind, "pilot_sha256": second}),
        "reports/phase1_summary.json": summary, "results/phase1_readonly.json": first,
        "results/phase2_pilot/manifest.json": second,
    }
    dump(exp / "configs/plan.json", plan)
    return exp, raw, plan


def invoke(exp, *args, error=None):
    env = {**os.environ, "GRAPHCPF_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", **{key: "1" for key in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    command = [str(exp / "scripts/run.sh"), *args]
    result = subprocess.run(command, cwd=exp, env=env, capture_output=True, text=True, timeout=300)
    print(result.stdout, end="")
    if error is not None:
        assert result.returncode != 0 and error in result.stderr, result.stderr + result.stdout
        print(result.stderr, end="")
    else:
        assert result.returncode == 0, result.stderr + result.stdout
    assert "EXDEV" not in result.stdout + result.stderr and "Invalid cross-device link" not in result.stdout + result.stderr
    return result.stdout


def marker(output, prefix):
    return re.search(rf"^{prefix} ([a-f0-9]{{64}})$", output, re.MULTILINE).group(1)


def external_anchor(exp, name, digest):
    external = exp.parents[2] / "anchors"
    external.mkdir(exist_ok=True)
    path = external / name
    path.write_text(digest + "\n")
    return path.read_text().strip()


def replay_stage2_serial(exp, plan, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    configure_torch("cuda")
    assert torch.cuda.device_count() == 1
    output.mkdir()
    rosters = load_rosters(exp.parents[1], plan)
    job = {"stage": "stage2", "recipe": None, "graphs": expected_graphs(exp, plan)}
    for s, ids in rosters.items():
        graphs = load_graph_shard(exp, s, ids, job["graphs"][str(s)][1])
        labels = read_labels_shard(exp, plan, s, ids)
        run_stage(exp, output, plan, job, s, rosters, graphs, labels, "cuda")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_isolated_pipeline_all_stages(synthetic, device):
    exp, raw, plan = synthetic
    if device == "cuda":
        subprocess.run(["nvidia-smi"], check=True)
        if torch.cuda.device_count() < 4:
            pytest.skip("requires four visible CUDA devices")
    historical = archive_inventory(exp, plan)
    invoke(exp, "preflight")
    for s in plan["domains"]:
        invoke(exp, "prepare-graphs", "--source", str(s))
        invoke(exp, "prepare-source", "--source", str(s))
    cv_log = invoke(exp, "stage1a-cv", "--device", device)
    assert cv_log.count("target_graphs=denied") == 8
    assert cv_log.count("labels=private shared_raw=denied") == 8
    assert "LANDLOCK COORDINATOR labels=denied" in cv_log
    cv = external_anchor(exp, "stage1a", marker(cv_log, "CV LOCK stage1a"))
    lock = json.loads((exp / "reports/stage1a/cv_lock.json").read_bytes())
    assert len(lock["A1"]) == 18 and len(lock["A2"]) == 8
    assert all(len(row["folds"]) == 20 for phase in ("A1", "A2") for row in lock[phase])
    common = set(json_bytes(row["recipe"]) for row in lock["A1"]) & set(json_bytes(row["recipe"]) for row in lock["A2"])
    assert len(common) == 1
    assert all(set(fold) == {"source", "seed", "fold", "ACC", "NLL", "n_train", "n_valid"}
               for phase in ("A1", "A2") for row in lock[phase] for fold in row["folds"])
    one = external_anchor(exp, "stage1b", marker(
        invoke(exp, "stage1b", "--device", device, "--cv-sha256", cv), "BLIND FREEZE stage1b"))
    two_output = invoke(exp, "stage2", "--device", device)
    two = external_anchor(exp, "stage2", marker(two_output, "BLIND FREEZE stage2"))
    bridge_dir, wide_dir = (exp / "results" / stage for stage in ("stage1b", "stage2"))
    for s, t in directions(plan):
        name = unit_name(0, s, t)
        unit64, unit128 = (json.loads((path / name).read_bytes()) for path in (bridge_dir, wide_dir))
        assert unit64["logits"]["historical_B_var"] == [[0., .125]] * len(unit64["ids"])
        var64 = unit64["diagnostics"]["bridge_B_var"]
        var128 = unit128["diagnostics"]["B_var"]
        assert var64["recipe"] == var128["recipe"] == plan["scale_tune"]["default"]
        assert var64["optimizer_steps"] == var128["optimizer_steps"]
        name = adapter_name(0, s, t)
        snap64, snap128 = (torch_read((path / name).read_bytes()) for path in (bridge_dir, wide_dir))
        assert torch.equal(snap64["source_ids"], snap128["source_ids"])
        assert torch.equal(snap64["target_ids"], snap128["target_ids"])
        assert snap64["adapters"]["bridge_B_var"]["w_R"].shape == (64,)
        assert snap128["adapters"]["B_var"]["w_R"].shape == (128,)
    invoke(exp, "stage3", "--device", device, "--cv-sha256", "0" * 64, "--stage2-sha256", two,
           error="SHA-256 mismatch")
    invoke(exp, "stage3", "--device", device, "--cv-sha256", cv, "--stage2-sha256", "0" * 64,
           error="SHA-256 mismatch")
    three = external_anchor(exp, "stage3", marker(
        invoke(exp, "stage3", "--device", device, "--cv-sha256", cv, "--stage2-sha256", two), "BLIND FREEZE stage3"))
    three_manifest = json.loads((exp / "reports/stage3/blind_manifest.json").read_bytes())
    assert three_manifest["recipe"] == lock["A2_winner"]
    assert three_manifest["recipes"] == {"tuned": lock["A2_winner"]}
    assert three_manifest["dependencies"] == {"cv_lock": cv, "stage2_blind": two}

    truth = raw / "Mutagenicity_graph_labels.txt"
    saved_truth = truth.with_suffix(".held")
    truth.rename(saved_truth)
    args_by_stage = [
        ("stage1b", one, ("--cv-sha256", cv)),
        ("stage2", two, ()),
        ("stage3", three, ("--cv-sha256", cv, "--stage1b-sha256", one, "--stage2-sha256", two)),
    ]
    for stage, digest, deps in args_by_stage:
        prefix = ("--stage", stage, *deps)
        invoke(exp, "score", *prefix, "--blind-sha256", "1" * 64, error="SHA-256 mismatch")
        artifact = exp / "results" / stage / unit_name(0, 0, 1)
        data = artifact.read_bytes()
        artifact.write_bytes(data + b" ")
        invoke(exp, "verify", *prefix, "--blind-sha256", digest, error="SHA-256 mismatch")
        artifact.write_bytes(data)
    saved_truth.rename(truth)
    for stage, digest, deps in args_by_stage:
        args = ("--stage", stage, "--blind-sha256", digest, *deps)
        invoke(exp, "score", *args)
        assert "rescored=True" in invoke(exp, "verify", *args)
    stats = json.loads((exp / "reports/stage3/results_aggregate.json").read_bytes())
    macro_contrasts = stats["strata"]["macro"]["contrasts"]
    assert {"width_same_default_protocol_C", "width_vs_historical_default_C", "combined_vs_bridge64_C",
            "combined_vs_historical64_C", "stage3/weight_at_r_B", "stage3/weight_at_r_C",
            "width_B_var", "width_B_var_plus_optimizer_change_vs_historical"} <= set(macro_contrasts)
    assert len(stats["units"]) == 12 and len(stats["strata"]) == 19
    assert stats["bootstrap_replicates"] == 2000
    assert archive_inventory(exp, plan) == historical
    assert not any((exp / "results/work").iterdir())
    if device == "cuda":
        found = re.findall(r"SOURCE DEVICE stage2 M(\d) pid=(\d+) visible=(\d)", two_output)
        assert {int(source): int(gpu) for source, _, gpu in found} == {0: 0, 1: 1, 2: 2, 3: 3}
        assert len({pid for _, pid, _ in found}) == 4
        old = exp / "results/stage2"
        serial = exp.parents[2] / "serial-stage2"
        assert not subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                            "--format=csv,noheader,nounits"], text=True).strip()
        process = multiprocessing.get_context("spawn").Process(target=replay_stage2_serial,
                                                               args=(exp, plan, serial))
        process.start()
        process.join(timeout=120)
        if process.is_alive():
            process.terminate()
            process.join()
        assert process.exitcode == 0
        for s, t in directions(plan):
            unit = unit_name(0, s, t)
            previous = json.loads((old / unit).read_bytes())
            actual = json.loads((serial / unit).read_bytes())
            assert previous["logits"] == actual["logits"]
            adapter = adapter_name(0, s, t)
            previous = torch_read((old / adapter).read_bytes())["adapters"]
            actual = torch_read((serial / adapter).read_bytes())["adapters"]
            for tag in ("B", "C"):
                for key in previous["default"][tag]:
                    assert torch.equal(previous["default"][tag][key], actual["default"][tag][key])
            assert torch.equal(previous["B_var"]["w_R"], actual["B_var"]["w_R"])
        for s in plan["domains"]:
            checkpoint = checkpoint_name(0, s)
            previous = torch_read((old / checkpoint).read_bytes())
            actual = torch_read((serial / checkpoint).read_bytes())
            assert torch.equal(previous["mean_head"], actual["mean_head"])
            for key in previous["model"]:
                assert torch.equal(previous["model"][key], actual["model"][key])
        print("CUDA PARITY GPU0 serial vs GPUs 0–3 parallel units=12 logits=exact weights=exact")
