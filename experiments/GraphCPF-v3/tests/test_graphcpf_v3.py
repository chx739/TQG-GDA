"""GraphCPF-v3 numerical invariants, historical replay, and isolated pipelines."""
from copy import deepcopy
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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_blind import PREDICTIONS, describe, endpoints
from graphcpf_context import NoEdgeGraph, chunks, freeze_graphs, make_source, single_center
from graphcpf_data import GraphInputs, batch_graphs, load_rosters
from graphcpf_entry import data_assets, hash_bytes, json_bytes
from graphcpf_history import (NOEDGE, RECIPE, SCALE, TUNED, V1, V2, archive_path, backbone,
                              check_history, historical_logits, load as load_historical, replay_error, source_assets)
from graphcpf_pipeline import job_for
from graphcpf_score import ACCOUNTS, evaluate_logits, fixed
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name
from graphcpf_train import (Adaptation, Conditioner, Pool, VARIANTS, adaptation_losses, configure_torch, covariance,
                            freeze_pool, mse_per_graph, new_conditioner, optimizer_for, schedule, source_margin,
                            step_loss, update)

PLAN = json.loads((ROOT / "configs/plan.json").read_bytes())
ENV = {**os.environ, "GRAPHCPF_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1",
       "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
       **{key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


@pytest.fixture(autouse=True)
def deterministic():
    configure_torch("cpu")
    torch.manual_seed(70)


@pytest.fixture
def pool():
    graphs = [NoEdgeGraph(torch.randn(k, 64), torch.randn(k, 64), torch.arange(k))
              for k in (5, 1, 0, 8)]
    return Pool(graphs, np.array([-.1, -.7, .1, .4]), "cpu")


def test_difference_covariance_and_zero_initialization(pool):
    ref = new_conditioner(PLAN, 0, "cpu")
    assert sum(p.numel() for p in ref.parameters()) == 14336
    assert torch.count_nonzero(ref.w2.weight) == 0
    with torch.no_grad():
        ref.w2.weight.normal_(std=.08)
    ref.requires_grad_(False)
    weight = torch.randn(64)
    pool.cache_reference(ref, 4, weight)
    batch = pool.batch(np.arange(4))
    model = Adaptation(ref, weight, VARIANTS["C3"])
    p, d = model.branch(batch)
    torch.testing.assert_close(model.margin(batch, p, d), source_margin(batch, weight), rtol=0, atol=0)
    with torch.no_grad():
        model.u.normal_()
    torch.testing.assert_close(model.margin(batch, p, d), source_margin(batch, weight), rtol=0, atol=0)
    with torch.no_grad():
        model.psi.w2.weight.add_(torch.randn_like(model.psi.w2.weight) * .1)
    p, d = model.branch(batch)
    diff = d - (covariance(batch, p) - covariance(batch, batch.z + batch.frozen))
    assert diff.abs().max() < 1e-5
    assert torch.count_nonzero(d[[1, 2]]) == 0
    permitted = batch.sizes > 0
    assert permitted.tolist() == [True, True, False, True]
    for graph in (0, 3):
        which = batch.groups == graph
        x, y = batch.x[which], (model.psi(batch.z) - batch.frozen)[which]
        expected = ((x - x.mean(0)) * (y - y.mean(0))).mean(0)
        torch.testing.assert_close(d[graph], expected, rtol=0, atol=1e-6)


@torch.no_grad()
def test_high_scale_endpoint_difference_diagnostic(monkeypatch):
    rng = torch.Generator().manual_seed(961)
    graphs = [NoEdgeGraph(torch.randn(k, 64, generator=rng) * 64,
                          torch.randn(k, 64, generator=rng) * 128, torch.arange(k))
              for k in (131, 512, 1, 0, 73)]
    pool = Pool(graphs, np.linspace(-.5, .5, len(graphs)), "cpu")
    ref = new_conditioner(PLAN, 0, "cpu")
    ref.w1.weight.div_(128)
    ref.w2.weight.normal_(std=.02, generator=rng)
    weight = torch.randn(64, generator=rng)
    pool.cache_reference(ref, len(graphs), weight)
    batch = pool.batch(np.arange(len(graphs)))
    model = Adaptation(ref, weight, VARIANTS["C3"])
    model.psi.w2.weight.add_(torch.randn(model.psi.w2.weight.shape, generator=rng) * .003)
    residual = model.psi(batch.z)
    predicted, delta = model.branch(batch)
    relation = covariance(batch, predicted)
    reference = covariance(batch, batch.z + batch.frozen)
    legacy = float((delta - (relation - reference)).abs().max())
    assert legacy > 1e-5

    models = {"C3": model}
    rows = endpoints(pool, models, weight, len(graphs))
    expected = {"margin": model.margin(batch, predicted, delta), "delta": delta,
                "relation": relation, "mse": mse_per_graph(batch, predicted)}
    for name, tensor in expected.items():
        np.testing.assert_array_equal(rows["C3"][name], tensor.double().numpy())
    np.testing.assert_array_equal(rows["reference"]["relation"], reference.double().numpy())
    diag = describe(pool, rows, models, weight.numpy())[0]["C3"]
    error = diag["difference_max_error"]
    assert 0 < error < 1e-5
    assert np.count_nonzero(rows["C3"]["difference_error"][[2, 3]]) == 0
    # Independently center each float64 graph without sharing the implementation's reduction.
    for i in (0, 1, 4):
        selected = batch.groups == i
        x = batch.x[selected].double()
        x = x - x.mean(0)
        p = batch.z[selected].double() + residual[selected].double()
        p_ref = batch.z[selected].double() + batch.frozen[selected].double()
        rhs = (x * (p - p.mean(0))).mean(0) - (x * (p_ref - p_ref.mean(0))).mean(0)
        expected_error = (delta[i].double() - rhs).abs().max()
        assert abs(float(expected_error) - rows["C3"]["difference_error"][i]) < 1e-9
    print(f"HIGH-SCALE DIFFERENCE legacy_fp32={legacy:.9g} actual_delta_vs_fp64={error:.9g}")

    original = model.branch

    def wrong_delta(batch, *, residual=None):
        predicted, delta = original(batch, residual=residual)
        return predicted, -delta

    monkeypatch.setattr(model, "branch", wrong_delta)
    corrupted = endpoints(pool, models, weight, len(graphs))
    with pytest.raises(ArithmeticError, match="difference identity exceeds tolerance for C3"):
        describe(pool, corrupted, models, weight.numpy())


def test_stop_gradient_and_frozen_source_roles(pool):
    ref = new_conditioner(PLAN, 0, "cpu").requires_grad_(False)
    w = torch.randn(64)
    model = Adaptation(ref, w, VARIANTS["B3"])
    frozen = [p.clone() for p in ref.parameters()]
    assert all(not a.requires_grad and b.requires_grad and a.data_ptr() != b.data_ptr()
               for a, b in zip(ref.parameters(), model.psi.parameters(), strict=True))
    assert not model.w_source.requires_grad and model.w_source.data_ptr() != w.data_ptr()
    pool.cache_reference(ref, 4, w)
    batch = pool.batch(np.arange(4))
    labels = torch.tensor([1., 1., 0., 0.], dtype=torch.float64)
    opt = optimizer_for(model.psi, model.u, PLAN["settings"])
    assert [group["weight_decay"] for group in opt.param_groups] == [.0001, 0.]
    assert not opt.state
    cls, cond, step = adaptation_losses(model, batch, batch, labels)
    assert torch.count_nonzero(torch.autograd.grad(cls, model.u, retain_graph=True)[0]) == 0
    update(opt, cls + .1 * cond + .1 * step, .001)
    cls, cond, step = adaptation_losses(model, batch, batch, labels)
    params = tuple(model.psi.parameters())
    cls_grad = torch.autograd.grad(cls, (*params, model.u), retain_graph=True)
    assert all(torch.count_nonzero(g) > 0 for g in cls_grad)
    cond_grad = torch.autograd.grad(cond, model.u, retain_graph=True, allow_unused=True, materialize_grads=True)[0]
    assert torch.count_nonzero(cond_grad) == 0
    step_grad = torch.autograd.grad(step, (*params, model.u), retain_graph=True,
                                    allow_unused=True, materialize_grads=True)
    assert torch.count_nonzero(step_grad[-1]) == 0
    assert all(torch.count_nonzero(g) > 0 for g in step_grad[:-1])
    _, delta = model.branch(batch)
    got = torch.autograd.grad(step_loss(delta, delta, model.weight), delta)[0]
    expected = (delta.detach() @ model.weight.detach())[:, None] * model.weight.detach() / len(labels)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    update(opt, cls + .1 * cond + .1 * step, .001)
    assert torch.count_nonzero(model.u) > 0
    assert torch.equal(w, model.w_source) and model.w_source.grad is None
    assert all(torch.equal(a, b) and a.grad is None for a, b in zip(ref.parameters(), frozen, strict=True))


def test_three_ablations_and_paired_source_schedule(pool):
    ref = new_conditioner(PLAN, 2, "cpu")
    with torch.no_grad():
        ref.w2.weight.normal_(std=.06)
    ref.requires_grad_(False)
    w = torch.randn(64)
    pool.cache_reference(ref, 4, w)
    batch = pool.batch(np.arange(4))
    labels = torch.tensor([0., 0., 1., 1.], dtype=torch.float64)
    u0, rho0, direct = [Adaptation(ref, w, VARIANTS[tag]) for tag in ("C3_u0", "C3_rho0", "V2_cont_C")]
    for model in (u0, rho0, direct):
        p, d = model.branch(batch)
        torch.testing.assert_close(model.margin(batch, p, d), source_margin(batch, w), rtol=0, atol=0)
    opt = optimizer_for(u0.psi, u0.u, PLAN["settings"])
    assert len(opt.param_groups) == 1 and "u" in dict(u0.named_buffers())
    for _ in range(3):
        cls, cond, step = adaptation_losses(u0, batch, batch, labels)
        update(opt, cls + .1 * cond + .1 * step, .001)
        assert not u0.u.requires_grad and u0.u.grad is None and torch.count_nonzero(u0.u) == 0
    cls, cond, step = adaptation_losses(rho0, batch, batch, labels)
    assert step.item() == 0 and not step.requires_grad
    p, _ = rho0.branch(batch)
    assert cls == F.binary_cross_entropy_with_logits(source_margin(batch, w), labels)
    with torch.no_grad():
        direct.u.normal_()
        rho0.u.copy_(direct.u)
        direct.psi.w2.weight.add_(.03)
        rho0.psi.w2.weight.copy_(direct.psi.w2.weight)
    d_pred, d_delta = direct.branch(batch)
    r_pred, r_delta = rho0.branch(batch)
    difference = direct.margin(batch, d_pred, d_delta) - rho0.margin(batch, r_pred, r_delta)
    expected = covariance(batch, batch.z + batch.frozen) @ direct.u
    torch.testing.assert_close(difference, expected.double(), atol=1e-5, rtol=0)
    settings = {**PLAN["settings"], "batch_size": 3, "epochs": 2}
    source = list(schedule(7, settings, [0, 1]))
    assert len(source) == 6 and source[0][-1] == .001 and source[-1][-1] == .00001
    assert all(t is None and len(s) == len(b) for s, b, t, _ in source)
    assert any(not np.array_equal(s, b) for s, b, _, _ in source)
    assert np.concatenate([s for s, _, _, _ in source[:3]]).size == 7
    adapt = list(schedule(4, settings, [0, 1, 2], 7))
    assert len(adapt) == 6 and all(len(b) == len(t) for _, b, t, _ in adapt)
    assert set(np.concatenate([t for _, _, t, _ in adapt[:3]])) == set(range(7))


def test_frozen_cavity_matches_exact_center_mask():
    rosters = load_rosters(ROOT.parents[1], PLAN)
    graph = GraphInputs(PLAN).graphs([rosters[1][0]])[0]
    model = make_source(PLAN).freeze()
    batch = batch_graphs([graph], "cpu")
    q = model.encode_inputs(batch)
    mask = q.mean(0)
    fast = single_center(model, q, batch.edge_index, batch.edge_attr, mask)
    for center, actual in zip(fast.centers, fast.masked, strict=True):
        modified = q.clone()
        modified[center] = mask
        expected = model.forward_from_node_emb(modified, batch.edge_index, batch.edge_attr, batch.batch)[center]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)


def check_idle_cuda():
    queried = subprocess.check_output(["nvidia-smi", "-i", "0,1,2,3", "--query-gpu=index,name",
                                       "--format=csv,noheader"], text=True)
    running = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    assert len(queried.splitlines()) == 4 and queried.count("RTX 3090") == 4
    assert not running.strip(), running
    print(f"CUDA idle precheck\n{queried.strip()}")


def run(cmd, *, cuda=None, check=True):
    env = ENV.copy()
    if cuda is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def run_test_subprocess(*args, cuda):
    launcher = "import runpy, sys; sys.path.append(sys.argv.pop(1)); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    return run([sys.executable, "-B", "-c", launcher, str(Path(pytest.__file__).parents[1]), __file__, *args], cuda=cuda)


def test_all_36_historical_mean_replays_label_free():
    check_idle_cuda()
    result = run_test_subprocess("history", cuda="0")
    assert "HISTORICAL REPLAY units=36 error=0.0" in result.stdout
    assert "HISTORICAL DIFFERENCE units=36 pools=72" in result.stdout
    print(result.stdout.strip())


@torch.no_grad()
def historical_difference_errors(pool, ref, model, weight, size):
    pool.cache_reference(ref, size, weight)
    legacy = 0.
    for ids in chunks(np.arange(len(pool)), size):
        batch = pool.batch(ids)
        predicted, delta = model.branch(batch)
        difference = covariance(batch, predicted) - covariance(batch, batch.z + batch.frozen)
        legacy = max(legacy, float((delta - difference).abs().max()))
    models = {"C3": model}
    rows = endpoints(pool, models, weight, size)
    result = describe(pool, rows, models, weight.cpu().numpy())[0]["C3"]["difference_max_error"]
    return legacy, result


def historical_replay():
    configure_torch("cuda")
    rosters = load_rosters(ROOT.parents[1], PLAN)
    history = check_history(ROOT, PLAN, rosters)
    assert len(history) == 309
    assert all("source_labels" not in path and "graph_labels" not in path for path in history)
    old_plan = json.loads((ROOT.parent / SCALE / "configs/plan.json").read_bytes())
    assert PLAN["pins"] == old_plan["pins"]
    inputs = GraphInputs(PLAN)
    graphs = {s: inputs.graphs(ids) for s, ids in rosters.items()}
    errors = []
    differences = []
    settings = PLAN["settings"]
    for seed in PLAN["seeds"]:
        for source in PLAN["domains"]:
            model = backbone(ROOT, history, PLAN, seed, source, "cuda")
            saved = source_assets(ROOT, history, PLAN, seed, source)
            train = freeze_pool(model, graphs[source], saved, "cuda")
            for target in PLAN["domains"]:
                if source == target:
                    continue
                archived = historical_logits(ROOT, history, unit_name(seed, source, target))
                test = freeze_pool(model, graphs[target], saved, "cuda")
                errors.append(replay_error(test.mean.cpu().numpy(), archived["A_mu"]))
                path = archive_path(SCALE, adapter_name(seed, source, target))
                tuned = load_historical(ROOT, history, path, tensor=True)["adapters"]["tuned"]
                ref = Conditioner(settings).to("cuda").eval().requires_grad_(False)
                ref.load_state_dict({k: tuned["B"][k] for k in ref.state_dict()})
                weight = tuned["B"]["w_R"].to("cuda")
                adapted = Adaptation(ref, weight, VARIANTS["C3"]).eval().requires_grad_(False)
                adapted.psi.load_state_dict({k: tuned["C"][k] for k in ref.state_dict()})
                differences.extend(historical_difference_errors(pool, ref, adapted, weight, settings["batch_size"])
                                   for pool in (train, test))
    print(f"HISTORICAL REPLAY units={len(errors)} error={max(errors)} archive_objects={len(history)}")
    legacy, corrected = np.max(differences, axis=0)
    print(f"HISTORICAL DIFFERENCE units={len(errors)} pools={len(differences)} "
          f"legacy_fp32={legacy:.9g} actual_delta_vs_fp64={corrected:.9g}")


def save(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return hash_bytes(contents)


@pytest.fixture
def synthetic(tmp_path):
    exp = tmp_path / "repo/experiments/GraphCPF-v3"
    for directory in ("src", "tests", "scripts", "docs", "configs"):
        shutil.copytree(ROOT / directory, exp / directory)
    shutil.copyfile(ROOT / ".gitignore", exp / ".gitignore")
    (exp / "reports").mkdir()
    raw = tmp_path / "synthetic_raw"
    raw.mkdir()
    plan = deepcopy(PLAN)
    plan["raw"] = str(raw)
    plan["settings"].update(epochs=2, batch_size=3)
    ranges = np.r_[0, np.cumsum([4, 5, 6, 7])]
    plan["graph_count"] = count = int(ranges[-1])
    repo = exp.parents[1]
    (repo / "data").mkdir()
    rosters = {s: np.arange(ranges[s], ranges[s + 1]) for s in plan["domains"]}
    for source, ids in rosters.items():
        np.save(repo / "data" / f"idx_Mutagenicity_{source}.npy", ids)
    fields = {key: [] for key in ("A", "edge_labels", "graph_indicator", "node_labels", "graph_labels")}
    first = 1
    for gid in range(count):
        n = 4 + gid % 4
        for i in range(n):
            fields["node_labels"].append(str((i * 3 + gid) % 14))
            fields["graph_indicator"].append(str(gid + 1))
            if gid % 7:
                fields["A"].append(f"{i + first},{(i + 1) % n + first}")
                fields["edge_labels"].append(str((gid + i) % 3))
        fields["graph_labels"].append(str(gid % 2))
        first += n
    for key, lines in fields.items():
        save(raw / f"Mutagenicity_{key}.txt", ("\n".join(lines) + "\n").encode())
    plan["pins"] = {key: sha256_file(path) for key, path in data_assets(repo, plan).items()}
    create_archives(exp, plan, rosters)
    save(exp / "configs/plan.json", json_bytes(plan))
    return exp, plan, rosters


def create_archives(exp, plan, rosters):
    seals = {a: {"schema": 1, "pins": plan["pins"], "artifacts": {}} for a in (V1, V2, NOEDGE, SCALE)}
    for archive in (V1, "GraphCPF-v1-diag", V2, NOEDGE, SCALE):
        for source in rosters:
            save(exp.parent / archive / f"results/source_labels/M{source}.json", b"synthetic denial sentinel")
    graphs = {s: GraphInputs(plan).graphs(ids) for s, ids in rosters.items()}
    ledger = {}
    for seed in plan["seeds"]:
        for source in rosters:
            model = make_source(plan).freeze()
            name = checkpoint_name(seed, source)
            saved = {"schema": 1, "seed": seed, "source": source, "model": model.state_dict()}
            path = exp.parent / archive_path(V1, name)
            ckpt = seals[V1]["artifacts"][name] = save(path, torch_bytes(saved))
            frozen_s = freeze_graphs(model, graphs[source], 64, "cpu")
            coords = {"replacement": torch.stack([g.inputs.mean(0) for g in frozen_s]).mean(0),
                      "mu2": torch.zeros(64, dtype=torch.float64), "sigma2": 1.}
            # The intercept alone keeps fixture archive margins identical on CPU and CUDA.
            head = torch.zeros(65, dtype=torch.float64)
            head[-1] = .125
            for target, ids in rosters.items():
                if source == target:
                    continue
                unit, adapter = unit_name(seed, source, target), adapter_name(seed, source, target)
                record = {"seed": seed, "source": source, "target": target}
                fixed_logits = [[0., .125]] * len(ids)
                tuned = {tag: [[0., (int(i) % 2) - .5] for i in ids] for tag in TUNED}
                ledger[unit] = {f"stage1b/{tag}": {"ACC": 100.} for tag in TUNED}
                digests = {}
                for archive, schema in ((V1, 1), (V2, 2), (NOEDGE, 3), (SCALE, 1)):
                    data = torch_bytes({"schema": 2, **record, "coordinates": coords, "mean_head": head})
                    digests[archive] = seals[archive]["artifacts"][adapter] = save(exp.parent / archive_path(archive, adapter), data)
                    predictions = {"A": fixed_logits} if archive == V1 else {"A_0": fixed_logits, "A_mu": fixed_logits}
                    if archive == SCALE:
                        predictions.update(tuned)
                    row = {**record, "schema": schema, "ids": ids.tolist(), "logits": predictions,
                           "checkpoint_sha256": ckpt, "adapter_sha256": digests[archive]}
                    if archive == NOEDGE:
                        row["historical_adapter_sha256"] = digests[V2]
                    seals[archive]["artifacts"][unit] = save(exp.parent / archive_path(archive, unit), json_bytes(row))
    history = {}
    for archive in (V1, V2, NOEDGE):
        if archive == V2:
            seals[V2]["v1"] = {"manifest": history[f"{V1}/reports/blind_manifest.json"],
                              "artifacts": seals[V1]["artifacts"]}
        path = f"{archive}/reports/blind_manifest.json"
        history[path] = save(exp.parent / path, json_bytes(seals[archive]))
    path = f"{SCALE}/reports/stage1a/cv_lock.json"
    history[path] = save(exp.parent / path, json_bytes({"pins": plan["pins"], "A2_winner": RECIPE}))
    depends = {"cv_lock": history[path]}
    path = f"{SCALE}/reports/stage1b/blind_manifest.json"
    blind = history[path] = save(exp.parent / path, json_bytes({**seals[SCALE], "recipe": RECIPE,
                                                               "dependencies": depends}))
    directory = exp.parent / SCALE / "reports/stage1b"
    macro = {f"stage1b/{tag}": {"ACC": {"mean": 100.}} for tag in TUNED}
    aggregate = {"blind_sha256": blind, "dependencies": depends, "strata": {"macro": {"models": macro}},
                 "units": ledger}
    sha = save(directory / "results_aggregate.json", json_bytes(aggregate))
    path = f"{SCALE}/reports/stage1b/diagnostic_manifest.json"
    history[path] = save(exp.parent / path, json_bytes({"blind_sha256": blind, "dependencies": depends,
                                                       "outputs": {"results_aggregate.json": sha}}))
    plan["historical_pins"] = history
    plan["synthetic_historical_acc"] = dict.fromkeys(macro, "100.000")


def serial_gpu(exp, plan, rosters, seal, tmp_path):
    launcher = """
from argparse import Namespace
import json
from pathlib import Path
import sys

exp, workspace, source, job = sys.argv[1:]
exp = Path(exp)
sys.path.insert(0, str(exp / "src"))
from graphcpf_pipeline import run_worker

plan = json.loads((exp / "configs/plan.json").read_bytes())
plan["gpu_by_source"] = dict.fromkeys(plan["gpu_by_source"], 0)
run_worker(exp, plan, json.loads(Path(job).read_bytes()),
           Namespace(workspace=Path(workspace), source=int(source), device="cuda"))
"""
    workspace = exp / "results/work/run-serial"
    coordinates, references = {}, {}
    for stage in ("S", "A"):
        for s in rosters:
            (workspace / stage / f"M{s}").mkdir(parents=True)
    for seed in plan["seeds"]:
        for s in rosters:
            name = checkpoint_name(seed, s)
            path = workspace / "coordinates" / name
            digest = save(path, torch_bytes(source_assets(exp, seal["history"], plan, seed, s)))
            coordinates[name] = [str(path.relative_to(exp)), digest]
    for stage in ("S", "A"):
        job = job_for(plan, stage, seal["history"], seal["graphs"], coordinates, references)
        serial_job = tmp_path / f"serial-{stage}.json"
        save(serial_job, json_bytes(job))
        for source in rosters:
            res = run([sys.executable, "-IB", "-c", launcher, str(exp), str(workspace), str(source),
                       str(serial_job)], cuda="0")
            assert re.search(rf"SOURCE DEVICE {stage} M{source} pid=\d+ visible=0", res.stdout)
            for seed in plan["seeds"]:
                name = checkpoint_name(seed, source)
                path = workspace / "S" / f"M{source}" / name
                if stage == "S":
                    references[name] = [str(path.relative_to(exp)), sha256_file(path)]
                    first = torch_read((exp / "results/blind" / name).read_bytes())
                    second = torch_read(path.read_bytes())
                    equal_bits(first["w"], second["w"])
                    for key in first["psi"]:
                        equal_bits(first["psi"][key], second["psi"][key])
                    continue
                for target in set(rosters) - {source}:
                    unit, adapter = unit_name(seed, source, target), adapter_name(seed, source, target)
                    first, second = [json.loads((p / unit).read_bytes())
                                     for p in (exp / "results/blind", workspace / "A" / f"M{source}")]
                    for key in first["logits"]:
                        bitwise = [np.asarray(row["logits"][key], dtype=np.float64).view(np.uint64)
                                   for row in (first, second)]
                        np.testing.assert_array_equal(*bitwise)
                    states = [torch_read((p / adapter).read_bytes())["models"]
                              for p in (exp / "results/blind", workspace / "A" / f"M{source}")]
                    for tag in VARIANTS:
                        for name in states[0][tag]:
                            equal_bits(states[0][tag][name], states[1][tag][name])


def equal_bits(first, second):
    assert first.dtype == second.dtype and first.shape == second.shape
    assert torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_landlock_close_tamper_and_four_gpu_parity(synthetic, tmp_path, device):
    exp, plan, rosters = synthetic
    if device == "cuda":
        check_idle_cuda()
    entry = str(exp / "scripts/run.sh")
    def call(*args, check=True):
        return run([entry, *args], check=check)

    assert "assets=8" in call("preflight").stdout
    for source in rosters:
        assert "GRAPH READY" in call("prepare-graphs", "--source", str(source)).stdout
        assert "SOURCE READY" in call("prepare-source", "--source", str(source)).stdout
    result = call("blind", "--device", device)
    print(result.stdout)
    match = re.search(r"^BLIND FREEZE ([0-9a-f]{64})$", result.stdout, re.M)
    assert match is not None
    digest = match.group(1)
    external = tmp_path / "external/blind.sha256"
    save(external, (digest + "\n").encode())
    for stage, boundary in (("S", "denied"), ("A", "read_only")):
        workers = re.findall(rf"SOURCE DEVICE {stage} M(\d) pid=(\d+) visible=(\d|cpu)", result.stdout)
        assert sorted((s, d) for s, _, d in workers) == [(str(s), str(s) if device == "cuda" else "cpu") for s in rosters]
        assert len({pid for _, pid, _ in workers}) == 4
        assert len(re.findall(rf"LANDLOCK WORKER {stage} M\d labels=private shared_raw=denied target_graphs={boundary} peer_writes=denied",
                              result.stdout)) == 4
    assert "LANDLOCK COORDINATOR labels=denied source_graphs=denied archives=denied" in result.stdout
    manifest = exp / "reports/blind_manifest.json"
    seal = json.loads(manifest.read_bytes())
    assert len(seal["coordinates"]) == 12 and len(seal["artifacts"]) == 84

    def scoring(action, anchor=digest, check=True):
        return call(action, "--blind-sha256", anchor, check=check)

    labels = Path(plan["raw"]) / "Mutagenicity_graph_labels.txt"
    withheld = labels.with_suffix(".withheld")
    labels.rename(withheld)
    bad_anchor = "0" * 64
    assert "SHA-256 mismatch" in scoring("score", bad_anchor, check=False).stderr
    for artifact in (exp / "results/blind" / unit_name(0, 0, 1),
                     exp / "results/blind" / checkpoint_name(0, 0),
                     exp / "results/blind" / adapter_name(0, 0, 1),
                     exp / "results/source_graphs/M0/graphs.pt",
                     exp.parent / archive_path(SCALE, unit_name(0, 0, 1))):
        data = artifact.read_bytes()
        artifact.write_bytes(data + b"tamper")
        failure = scoring("score", check=False)
        assert failure.returncode == 1 and "SHA-256 mismatch" in failure.stderr
        artifact.write_bytes(data)
    withheld.rename(labels)
    scored = scoring("score", external.read_text().strip()).stdout
    verified = scoring("verify").stdout
    assert "units=36" in scored and "units=36 rescored=True" in verified
    print(scored.strip())
    print(verified.strip())
    report = exp / "reports/REPORT.md"
    data = report.read_bytes()
    assert not re.search(rb"-0\.000000\b", data)
    report.write_bytes(data + b"tamper")
    assert "SHA-256 mismatch" in scoring("verify", check=False).stderr
    report.write_bytes(data)
    aggregate = json.loads((exp / "reports/results_aggregate.json").read_bytes())
    assert len(aggregate["strata"]) == 19 and len(aggregate["units"]) == 36
    assert len(aggregate["strata"]["macro"]["DisRFM_ACC_distance_pp"]) == 5
    assert aggregate["bootstrap_replicates"] == 2000
    assert set(aggregate["strata"]["macro"]["models"]) == PREDICTIONS
    assert set(aggregate["strata"]["macro"]["contrasts"]) == {name for account in ACCOUNTS.values() for name in account}
    assert not any(scope.startswith("pilot") for scope in aggregate["strata"])
    raw = json.loads((exp / "reports/diagnostic_summary.json").read_bytes())
    for row in raw["units"].values():
        assert row["historical_A_mu_max_error"] == 0
        assert set(row["parameters"]) == set(VARIANTS)
        assert row["parameters"]["C3_u0"]["u_l2"] == 0
        assert set(row["initial_max_error"]) == set(VARIANTS)
    assert fixed(-1e-12) == "0.000000"
    assert evaluate_logits(np.array([[0., 0.], [0., -1.]]), np.array([1, 0]))["ACC"] == 100
    if device == "cuda":
        serial_gpu(exp, plan, rosters, seal, tmp_path)
        print("CUDA PARITY references=12 units=36 Stage-A models=8 all logits and weights bitwise equal")


if __name__ == "__main__":
    if sys.argv[1] == "history":
        historical_replay()
