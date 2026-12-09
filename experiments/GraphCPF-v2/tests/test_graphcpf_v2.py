"""Pre-registered algorithm and isolation gates. All label reads use tmp_path."""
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

from graphcpf_adapt import (Adapter, conditional_batch, configure_torch, fit_mean_head, inference,
                           initial_adapters, paired_steps, relationship, training_batches)
from graphcpf_context import (cache_graphs, freeze_graphs, make_source, message,
                             single_center, source_coordinates)
from graphcpf_data import EdgeAttributes, Graph, GraphInputs, batch_graphs
from graphcpf_entry import json_bytes
from graphcpf_seal import reference_bytes, verify_reference
from graphcpf_storage import checkpoint_name, unit_name

PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())
SETTINGS = PLAN["graphcpf"]
HISTORICAL = [ROOT.parent / name for name in ("GraphCPF-v1", "GraphCPF-v1-diag")]
SYNTHETIC_PLAN = {**PLAN, "edge_categories": [[0, 1, 2], [0, 1]]}
torch.set_num_threads(1)


def graph():
    return Graph(torch.tensor([[0], [1], [2], [3], [4]]),
                 torch.tensor([[0, 1, 2, 1, 0], [1, 2, 0, 3, 0]]),
                 EdgeAttributes(torch.tensor([[0, 0], [1, 1], [0, 1], [2, 1], [2, 0]])))


def brute_force(model, r, graph, replacement):
    src, dst = graph.edge_index
    edge = model.edges(graph.edge_attr.discrete, graph.edge_attr.continuous)
    centers, neighbors, final = [], r.new_empty((len(src), r.shape[1])), []
    for v in graph.eligible:
        modified = r.clone()
        modified[v] = replacement
        hidden = model.layers[0](modified + torch.zeros_like(r).index_add(0, dst, message(modified[src], edge)))
        centers.append(hidden[v])
        selected = dst == v
        neighbors[selected] = hidden[src[selected]]
        final.append(model.forward_from_node_emb(modified, graph.edge_index, graph.edge_attr,
                                                 torch.zeros(len(r), dtype=torch.long))[v])
    return torch.stack(centers), neighbors, torch.stack(final)


def verify_fast(model, graphs):
    with torch.no_grad():
        states = [model.encode_inputs(batch_graphs([g], "cpu")) for g in graphs]
        replacement = torch.stack([r.mean(0) for r in states]).mean(0)
        for g, r in zip(graphs, states, strict=True):
            fast = single_center(model, r, g.edge_index, g.edge_attr, replacement)
            for a, b in zip((fast.center_state, fast.neighbor_state, fast.masked),
                            brute_force(model, r, g, replacement), strict=True):
                assert (a - b).abs().max().item() < 1e-5


@pytest.mark.parametrize("real", [False, True], ids=["synthetic", "unlabeled-Mutagenicity"])
def test_fast_single_center_matches_brute_force(real):
    torch.manual_seed(21)
    if not real:
        verify_fast(make_source(SYNTHETIC_PLAN).freeze(), [graph()])
        return
    reference = verify_reference(ROOT, PLAN)
    from io import BytesIO

    model = make_source(PLAN).freeze()
    checkpoint = reference_bytes(ROOT, PLAN, reference, checkpoint_name(0, 0))
    model.load_state_dict(torch.load(BytesIO(checkpoint), weights_only=True, map_location="cpu")["model"])
    ids = np.load(ROOT.parents[1] / "data/idx_Mutagenicity_0.npy", allow_pickle=False)[:8]
    verify_fast(model, [g for g in GraphInputs(PLAN).graphs(ids) if len(g.eligible)])


def test_zero_center_information_leakage():
    torch.manual_seed(88)
    g = graph()
    model = make_source(SYNTHETIC_PLAN).freeze()
    with torch.no_grad():
        frozen = freeze_graphs(model, [g], 64, "cpu")[0]
        coords, (original,) = source_coordinates(model, [frozen], SETTINGS, 0, "cpu", 64)
        adapter = Adapter("B_2", SETTINGS, [3, 2])
        adapter.w2.weight.normal_(std=0.05)  # Exercise the routed path after zero initialization.
        batch = conditional_batch(cache_graphs([frozen], [original], coords), "cpu")
        for i, v in enumerate(original.centers):
            perturbed = frozen.inputs.clone()
            perturbed[v] = torch.randn_like(perturbed[v]) * 10000
            candidate = single_center(model, perturbed, g.edge_index, g.edge_attr, coords.replacement)
            changed = conditional_batch(cache_graphs([frozen], [candidate], coords), "cpu")
            edges = original.receiver == i
            for a, b in (
                (original.center_state[i], candidate.center_state[i]),
                (original.neighbor_state[edges], candidate.neighbor_state[edges]),
                (batch.x_minus[i], changed.x_minus[i]),
                (adapter.edge_field(batch)[i], adapter.edge_field(changed)[i]),
                (adapter.predict(batch)[i], adapter.predict(changed)[i]),
            ):
                assert (a - b).abs().max().item() < 1e-6


def test_zero_init_and_relationship_identities():
    g = graph()
    empty = torch.empty((2, 0), dtype=torch.long)
    no_attrs = EdgeAttributes(torch.empty((0, 2), dtype=torch.long))
    graphs = [Graph(g.x[:1], empty, no_attrs), Graph(g.x, empty, no_attrs), g]
    model = make_source(SYNTHETIC_PLAN).freeze()
    frozen = freeze_graphs(model, graphs, 64, "cpu")
    coords, ctx = source_coordinates(model, frozen, SETTINGS, 3, "cpu", 64)
    cached = cache_graphs(frozen, ctx, coords)
    from dataclasses import replace

    # Deliberately inject one eligible node to test the readout guard in isolation.
    singleton = replace(cached[0], centers=torch.tensor([0]), x_minus=cached[0].x)
    tiny_batch = conditional_batch([singleton], "cpu")
    assert torch.equal(relationship(tiny_batch, tiny_batch.x), torch.zeros((1, 64)))
    batch = conditional_batch(cached, "cpu")
    assert torch.equal(relationship(batch, torch.full_like(batch.x, 0.2)), torch.zeros((3, 64)))
    var = relationship(batch, batch.x)
    assert torch.isfinite(var).all() and torch.equal(var[:2], torch.zeros((2, 64)))
    torch.testing.assert_close(var[2], cached[2].x[cached[2].centers].var(dim=0, unbiased=False), atol=1e-6, rtol=0)
    base = np.array([-0.3, 0.2, 0.5])
    models = initial_adapters(SETTINGS, [3, 2], 0, True, "cpu")
    for model in models.values():
        if model.kind != "B_var":
            assert torch.equal(model.predict(batch), batch.x_minus)
    for row in inference(models, cached, base, 64, "cpu").values():
        assert np.max(np.abs(row["margins"] - base)) < 1e-6


def test_parameter_counts_and_bitwise_pairing():
    models = initial_adapters(SETTINGS, [3, 2], 14, True, "cpu")
    no_edge = models["B_no_edge"]
    full = models["B_2"]
    assert sum(p.numel() for k, p in no_edge.named_parameters() if k != "w_R") == 14336
    assert sum(p.numel() for k, p in full.named_parameters() if k != "w_R" and not k.startswith("chi.")) == 14336
    for a, b in zip(full.state_dict().values(), models["C_2"].state_dict().values(), strict=True):
        assert torch.equal(a, b)
    settings = {**SETTINGS, "batch_size": 4, "epochs": 3}
    schedule = tuple(paired_steps(5, 14, settings, [1, 2, 0]))
    assert len(schedule) == 12
    assert schedule[0].lr == settings["lr"] and schedule[-1].lr == settings["lr_min"]
    b = list(training_batches("B_2", schedule, True))
    c = list(training_batches("C_2", schedule, True))
    assert any(not np.array_equal(bs, cs) for (_, bs, _, _), (_, cs, _, _) in zip(b, c, strict=True))
    for (bs, b2, bt, bl), (cs, c2, ct, cl) in zip(b, c, strict=True):
        assert bs.tobytes() == cs.tobytes()  # Source CE and first condition use the same object.
        assert len(b2) == len(c2) and not bt and ct and bl == cl
    for name in ("B_var", "B_no_edge"):
        for left, right in zip(b, training_batches(name, schedule, True), strict=True):
            assert left[0].tobytes() == right[0].tobytes() and left[3] == right[3]


def test_raw_mean_head_matches_d3c_on_synthetic_units(tmp_path):
    # Execute the historical fit_probe function directly from its read-only
    # source while avoiding imports that initialize the separate diagnostics CLI.
    import ast
    from scipy.optimize import minimize
    from scipy.special import expit

    path = HISTORICAL[1] / "src/diag_d3c.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    function, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "fit_probe"]
    namespace = dict(np=np, minimize=minimize, expit=expit)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    d3c = namespace["fit_probe"]
    rng = np.random.default_rng(7)
    fixture = tmp_path / "raw-mean.npz"
    np.savez(fixture, **{f"M{i}": rng.normal(i + 0.3, 1.5, size=(20 + i, 64)).astype(np.float32)
                        for i in PLAN["domains"]})
    with np.load(fixture, allow_pickle=False) as means:
        for seed in PLAN["seeds"]:
            for source in PLAN["domains"]:
                raw = means[f"M{source}"]
                labels = (np.arange(len(raw)) + seed) % 2
                weights = fit_mean_head(raw, labels, SETTINGS)
                expected = d3c(raw, labels, {"d3c_logreg_C": 1.0, "d3c_logreg_max_iter": 1000})
                for target in PLAN["domains"]:
                    if source != target:
                        features = means[f"M{target}"]
                        actual = features @ weights[:-1] + weights[-1]
                        reference = features @ expected[:-1] + expected[-1]
                        assert np.max(np.abs(actual - reference)) < 1e-6


def hash_tree(roots):
    return {path: sha256(path.read_bytes()).hexdigest() for root in roots for path in root.rglob("*")
            if path.is_file() and not path.is_symlink() and "source_labels" not in path.parts}


@pytest.fixture
def toy_experiment(tmp_path):
    root = tmp_path / "repo/experiments/GraphCPF-v2"
    for name in ("src", "scripts", "docs", "tests"):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / ".gitignore", root / ".gitignore")
    (root / "configs").mkdir()
    (root / "reports").mkdir()
    old = root.parent / "GraphCPF-v1"
    (old / "reports").mkdir(parents=True)
    sealed = old / "results/blind"
    sealed.mkdir(parents=True)
    raw = tmp_path / "raw"
    raw.mkdir()
    data = root.parents[1] / "data"
    data.mkdir()
    counts = [3, 4, 5, 6]
    bounds = np.cumsum([0, *counts])
    rosters = {domain: np.arange(bounds[domain], bounds[domain + 1]) for domain in range(4)}
    n_graphs = int(bounds[-1])
    plan = {**SYNTHETIC_PLAN, "raw": str(raw), "graph_count": n_graphs,
            "graphcpf": {**SETTINGS, "batch_size": 2, "epochs": 2, "bootstrap_replicates": 32}}
    for d, ids in rosters.items():
        np.save(data / f"idx_Mutagenicity_{d}.npy", ids)
    node, indicator, edges, edge_labels = [], [], [], []
    for i in range(n_graphs):
        for j in range(4):
            node.append(str((i * 2 + j) % 14))
            indicator.append(str(i + 1))
        # M0's final graph has no edges, others include mixed edge columns.
        if i != 2:
            for u, v, attr in ((1, 2, "0,1"), (2, 3, "2,0"), (3, 1, "1,1")):
                edges.extend((f"{4 * i + u},{4 * i + v}", f"{4 * i + v},{4 * i + u}"))
                edge_labels.extend((attr, attr))
    for field, records in (("A", edges), ("edge_labels", edge_labels), ("graph_indicator", indicator),
                           ("node_labels", node), ("graph_labels", [str(i % 2) for i in range(n_graphs)])):
        (raw / f"Mutagenicity_{field}.txt").write_text("\n".join(records) + "\n")
    plan["pins"] = {key: sha256((root.parents[1] / key if key.startswith("data/") else raw / key).read_bytes()).hexdigest()
                    for key in PLAN["pins"]}
    artifacts = {}
    for seed in plan["seeds"]:
        for source in plan["domains"]:
            name = checkpoint_name(seed, source)
            torch.manual_seed(seed * 4 + source)
            torch.save({"model": make_source(plan).state_dict()}, sealed / name)
            artifacts[name] = sha256((sealed / name).read_bytes()).hexdigest()
            for target, ids in rosters.items():
                if target == source:
                    continue
                unit = unit_name(seed, source, target)
                payload = {"seed": seed, "source": source, "target": target, "ids": ids.tolist(),
                           "checkpoint_sha256": artifacts[name],
                           "logits": {"A": [[0.0, 0.15 * (-1)**int(i)] for i in ids]}}
                (sealed / unit).write_bytes(json_bytes(payload))
                artifacts[unit] = sha256((sealed / unit).read_bytes()).hexdigest()
    contents = json_bytes({"schema": 1, "pins": plan["pins"], "artifacts": artifacts})
    (old / "reports/blind_manifest.json").write_bytes(contents)
    plan["v1_blind_sha256"] = sha256(contents).hexdigest()
    (root / "configs/plan.json").write_bytes(json_bytes(plan))
    try:
        yield root, raw, old
    finally:
        shutil.rmtree(root.parents[1])
        shutil.rmtree(raw)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_landlock_and_dual_stage_cli(toy_experiment, device):
    if device == "cuda" and os.getenv("GRAPHCPF_TEST_CUDA") != "1":
        pytest.skip("set GRAPHCPF_TEST_CUDA=1 to exercise CUDA")
    configure_torch(device)
    root, raw, old = toy_experiment
    before = hash_tree([*HISTORICAL, old])
    env = {**os.environ, "GRAPHCPF_PYTHON": sys.executable}

    def cli(*args, fail=None):
        result = subprocess.run(["bash", str(root / "scripts/run.sh"), *args], cwd=root,
                                env=env, text=True, capture_output=True, timeout=300)
        if fail is not None:
            assert result.returncode != 0 and fail in result.stderr, result.stdout + result.stderr
        else:
            assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    for source in PLAN["domains"]:
        assert f"SOURCE READY M{source}" in cli("prepare-source", "--source", str(source))
        mode = (root / f"results/source_labels/M{source}.json").stat().st_mode
        assert stat.S_IMODE(mode) == 0o600
    output = cli("blind", "--device", device)
    assert sum(line.startswith("BLIND SOURCE ") for line in output.splitlines()) == 12
    digest = output.strip().splitlines()[-1].removeprefix("BLIND FREEZE ")
    assert len(digest) == 64
    assert cli("blind", "--device", device).strip() == f"BLIND FREEZE {digest}"
    assert f"SCORED {digest} units=36" in cli("score", "--blind-sha256", digest)
    assert f"INDEPENDENT VERIFY {digest} units=36 rescored=True" in cli("verify", "--blind-sha256", digest)
    aggregate = json.loads((root / "reports/results_aggregate.json").read_bytes())
    assert len(aggregate["units"]) == 36 and len(aggregate["directions"]) == 12
    assert sum("B_no_edge" in row["metrics"] for row in aggregate["units"]) == 12
    # With labels removed, pre-label tamper checks must still reject the bad seal.
    (raw / "Mutagenicity_graph_labels.txt").unlink()
    for name, message, stage in (
        ("src/graphcpf_adapt.py", "code SHA-256 mismatch", "score"),
        ("configs/plan.json", "code SHA-256 mismatch", "score"),
        ("docs/GraphCPF_v2_Design_CN.md", "code SHA-256 mismatch", "score"),
        ("results/blind/unit-seed0-M0-M1.json", "blind artifact SHA-256 mismatch", "score"),
        ("results/blind/diagnostic_summary.json", "blind artifact SHA-256 mismatch", "score"),
        ("results/blind/adapter-seed0-M0-M1.pt", "blind artifact SHA-256 mismatch", "verify"),
        ("../GraphCPF-v1/results/blind/checkpoint-seed0-M0.pt", "v1 artifact SHA-256 mismatch", "score"),
        ("reports/diagnostic_summary.json", "published artifact SHA-256 mismatch", "verify"),
    ):
        victim = root / name
        original = victim.read_bytes()
        try:
            victim.write_bytes(original + b"tampered")
            cli(stage, "--blind-sha256", digest, fail=message)
        finally:
            victim.write_bytes(original)
    assert before == hash_tree([*HISTORICAL, old])
