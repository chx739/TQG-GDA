"""Pre-approval numerical, historical replay, and synthetic isolation gates."""
from argparse import Namespace
from copy import deepcopy
import importlib.util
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
sys.path.insert(0, str(ROOT / "src"))

import graphcpf_cv as cv
from graphcpf_assets import torch_bytes, torch_read
from graphcpf_blind import describe, endpoints, initial_errors, state
from graphcpf_context import NoEdgeGraph, make_source
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_entry import data_assets, hash_bytes, json_bytes
from graphcpf_history import (CV_REPORT, DIAGNOSTIC, NOEDGE, RECIPE, REPORTS, SCALE, TUNED, V1, V2, V3,
                              archive_path, backbone, check_history, historical_logits, load, replay_error,
                              reference_identity, restore_reference, source_assets)
from graphcpf_pipeline import cuda_preflight, job_for
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name
import graphcpf_train as training
from graphcpf_train import (Pool, configure_torch, explicit_penalty, fit_reference, fit_regularized, freeze_pool,
                            logits, new_conditioner, optimizer_for, regularized_model, schedule)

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


@pytest.fixture
def v3_train():
    name = "_reviewed_v3_train"
    spec = importlib.util.spec_from_file_location(name, ROOT.parent / V3 / "src/graphcpf_train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[name]


def equal_bits(first, second):
    assert first.dtype == second.dtype and first.shape == second.shape
    assert torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8))


class TestExplicitRegularization:
    def test_gradient_optimizer_groups_and_frozen_buffer(self):
        ref = new_conditioner(PLAN, 0, "cpu").requires_grad_(False)
        weight = torch.randn(64)
        for gamma in PLAN["gamma_u"][:-1]:
            model = regularized_model(ref, weight, gamma, target=True)
            with torch.no_grad():
                model.u.uniform_(-2, 2)
            optimizer = optimizer_for(model.psi, model.u, PLAN["settings"])
            assert [g["weight_decay"] for g in optimizer.param_groups] == [1e-4, 0.]
            assert optimizer.param_groups[1]["params"][0] is model.u
            assert not optimizer.state
            grad, = torch.autograd.grad(explicit_penalty(model, gamma), model.u)
            assert (grad - gamma * model.u).abs().max() < 1e-6
        model = regularized_model(ref, weight, "inf", target=True)
        assert "u" not in dict(model.named_parameters())
        assert dict(model.named_buffers())["u"] is model.u
        assert not torch.count_nonzero(model.u) and not model.u.requires_grad
        assert len(optimizer_for(model.psi, model.u, PLAN["settings"]).param_groups) == 1

    def test_training_penalty_independent_of_source_count(self, pool, monkeypatch):
        ref = new_conditioner(PLAN, 0, "cpu")
        w = torch.randn(64)
        pool.cache_reference(ref, len(pool), w)
        gamma = .1
        observed = []

        def capture(optimizer, loss, lr):
            u, = optimizer.param_groups[1]["params"]
            grad, = torch.autograd.grad(loss, u)
            observed.append(grad)

        monkeypatch.setattr(training, "update", capture)
        for count in (13, 1084):
            class Source:
                def __len__(self):
                    return count

                def batch(self, ids):
                    return pool.batch(ids)

            model = regularized_model(ref, w, gamma, target=False)
            with torch.no_grad():
                model.u.fill_(.5)
            labels = torch.zeros(count, dtype=torch.float64)
            ids = np.array([0, 1])
            # At initialization d=0, so the only u gradient is the explicit penalty.
            fit_regularized(model, Source(), None, labels, [(ids, ids, None, .001)], PLAN["settings"], gamma)
        for grad in observed:
            torch.testing.assert_close(grad, torch.full((64,), gamma * .5), rtol=0, atol=1e-6)

    @pytest.mark.parametrize("target", [False, True])
    def test_gamma_zero_training_bitwise_against_v3(self, pool, v3_train, target):
        plan = deepcopy(PLAN)
        plan["settings"].update(batch_size=3, epochs=3)
        settings = plan["settings"]
        src_y = torch.tensor([0, 1, 0, 1], dtype=torch.float64)
        ref, weight = fit_reference(plan, pool, src_y, 2, 1, "cpu")
        pool.cache_reference(ref, 3, weight)
        other = Pool([NoEdgeGraph(torch.rand(k, 64), torch.rand(k, 64), torch.arange(k))
                      for k in (2, 4, 6, 0, 9)], np.arange(5, dtype=float) - 2, "cpu")
        other.cache_reference(ref, 3, weight)
        old = v3_train.Adaptation(ref, weight, v3_train.VARIANTS["C3_rho0" if target else "B3_rho0"])
        new = regularized_model(ref, weight, 0, target=target)
        steps = tuple(schedule(len(pool), settings, [2, 1, 3], len(other)))
        old_steps = tuple(v3_train.schedule(len(pool), settings, [2, 1, 3], len(other)))
        assert steps[-1][-1] == 1e-5
        for step, old_step in zip(steps, old_steps, strict=True):
            for fresh, baseline in zip(step, old_step, strict=True):
                np.testing.assert_array_equal(fresh, baseline)
        v3_train.fit_adaptation(old, pool, other, src_y, old_steps, settings)
        fit_regularized(new, pool, other, src_y, steps, settings, 0)
        for key, value in old.state_dict().items():
            equal_bits(new.state_dict()[key], value)


class TestSourceCV:
    def test_stratification_and_lock_ties(self):
        labels = np.array([1, 0] * 12 + [1])
        folds = cv.stratified_folds(labels, 5, 81011)
        assert sorted(np.concatenate([valid for _, valid in folds]).tolist()) == list(range(len(labels)))
        assert all(set(labels[valid]) == {0, 1} and not np.intersect1d(train, valid).size for train, valid in folds)
        assert any(not np.array_equal(a[1], b[1]) for a, b in
                   zip(folds, cv.stratified_folds(labels, 5, 81012), strict=True))
        assert len(cv.recipes(PLAN)) == 7
        grid = cv.recipes(PLAN, {"gamma_u": "inf", "lr_A": .001})
        assert len(grid) == 3 and grid[0] in cv.recipes(PLAN)
        choices = [{"recipe": {"gamma_u": g, "lr_A": lr}, "ACC": acc, "NLL": nll}
                   for g, lr, acc, nll in ((0, .001, 90, .3), (.5, .001, 89.85, .2),
                                            ("inf", .001, 89.85, .2), ("inf", .0003, 89.85, .2),
                                            ("inf", .0001, 89.849, .01))]
        assert cv.select(choices, PLAN) == {"gamma_u": "inf", "lr_A": .0003}

    def test_fold_fit_receives_only_train_partition(self, tmp_path, monkeypatch):
        labels = np.array([0, 1] * 5)
        graphs = tuple(object() for _ in labels)
        plan = {**PLAN, "seeds": [0]}
        expected = cv.stratified_folds(labels, 5, 81011)
        calls = []

        def fit(plan, backbone, inputs, truth, recipes, seed, source, fold, device, *, report_first_fit):
            train, _ = expected[fold]
            assert inputs == [graphs[i] for i in train]
            np.testing.assert_array_equal(truth, labels[train])
            calls.append(("fit", len(recipes)))
            if report_first_fit:
                report_first_fit()
            return fold, len(recipes)

        def evaluate(plan, backbone, inputs, fitted, device):
            fold, recipes = fitted
            train, valid = expected[fold]
            assert inputs == [graphs[i] for i in valid]
            assert calls[-1] == ("fit", recipes)
            calls.append(("evaluate", recipes))
            return [np.ones(len(valid)) for _ in range(recipes)]

        monkeypatch.setattr(cv, "fit_fold", fit)
        monkeypatch.setattr(cv, "evaluate_fold", evaluate)
        grid = cv.recipes(plan)
        outputs = {}
        for name, recipes in (("A1", grid), ("A2", cv.recipes(plan, grid[3]))):
            output = tmp_path / name / "M0"
            output.mkdir(parents=True)
            cv.worker_cv(output, plan, 0, name, recipes, lambda seed: None, graphs, labels, "cpu")
            outputs[name] = json.loads((output / "fold_metrics.json").read_bytes())
        assert calls == [("fit", 7), ("evaluate", 7)] * 5 + [("fit", 2), ("evaluate", 2)] * 5
        assert outputs["A1"][3] == outputs["A2"][0]


    def test_fit_fold_refits_all_source_assets_on_train_only(self, monkeypatch):
        frozen = [Namespace(mean=torch.tensor([float(i)])) for i in range(8)]
        labels = np.array([0, 1] * 4)
        fit_pool = Namespace(cache_reference=lambda *args: None)
        test_graphs = tuple(object() for _ in labels)
        stats, head, reference, weight = object(), object(), object(), object()
        calls = []

        def freeze(backbone, graphs, size, device):
            assert graphs is test_graphs
            calls.append("freeze_train")
            return frozen

        def coordinates(graphs, config):
            assert graphs is frozen
            calls.append("train_coordinates")
            return stats

        def mean(means, truth, config):
            np.testing.assert_array_equal(means[:, 0], np.arange(8))
            np.testing.assert_array_equal(truth, labels)
            assert config == {"a_mu_C": 1, "a_mu_max_iter": 1000}
            calls.append("train_mean")
            return head

        def build(backbone, graphs, coords, fitted_head, device):
            assert graphs is frozen and coords is stats and fitted_head is head
            calls.append("train_pool")
            return fit_pool

        def stage_s(plan, pool, truth, seed, source, device):
            assert pool is fit_pool
            np.testing.assert_array_equal(truth.numpy(), labels)
            calls.append("train_reference")
            return reference, weight

        for name, implementation in (("freeze_graphs", freeze), ("source_statistics", coordinates),
                                     ("fit_mean_head", mean), ("build_pool", build), ("fit_reference", stage_s)):
            monkeypatch.setattr(cv, name, implementation)
        assert cv.fit_fold(PLAN, None, test_graphs, labels, [], 0, 0, 0, "cpu") == (
            stats, head, reference, weight, [])
        assert calls == ["freeze_train", "train_coordinates", "train_mean", "train_pool", "train_reference"]


class TestHistoricalReplay:
    def test_36_real_units_label_free(self):
        cuda_preflight(PLAN)
        result = run_test_process("replay", cuda="0")
        print(result.stdout.strip())
        assert "HISTORICAL REPLAY units=36" in result.stdout


class TestDifferenceIdentity:
    def test_zero_initialization_and_float64_reference(self, pool):
        ref = new_conditioner(PLAN, 0, "cpu")
        with torch.no_grad():
            ref.w2.weight.normal_(std=.08)
        ref.requires_grad_(False)
        weight = torch.randn(64)
        pool.cache_reference(ref, len(pool), weight)
        model = regularized_model(ref, weight, .1, target=True)
        assert all(p.requires_grad for p in model.psi.parameters())
        assert model.psi.w2.weight.data_ptr() != ref.w2.weight.data_ptr()
        assert initial_errors(pool, {"reg": model}, len(pool)) == {"reg": 0.}
        with torch.no_grad():
            model.psi.w2.weight.add_(torch.randn_like(model.psi.w2.weight) * .1)
        models = {"reg": model.eval().requires_grad_(False)}
        values = endpoints(pool, models, weight, len(pool))
        assert np.count_nonzero(values["reg"]["delta"][[1, 2]]) == 0
        assert describe(pool, values, models, weight.numpy())[0]["reg"]["difference_max_error"] < 1e-5


def historical_replay():
    configure_torch("cuda")
    rosters = load_rosters(ROOT.parents[1], PLAN)
    history = check_history(ROOT, PLAN, rosters)
    assert not history["missing_references"]
    assert len(PLAN["historical_pins"]) == 7 and len(PLAN["pins"]) == 8
    assert all("graph_labels" not in path and "source_labels" not in path for path in history["files"])
    inputs = GraphInputs(PLAN)
    graphs = {s: inputs.graphs(ids) for s, ids in rosters.items()}
    size = PLAN["settings"]["batch_size"]
    errors = []
    identities = []
    for seed in PLAN["seeds"]:
        for source, target in directions(PLAN):
            unit = unit_name(seed, source, target)
            archive = historical_logits(ROOT, history, unit)
            saved = source_assets(ROOT, history, PLAN, seed, source)
            board = backbone(ROOT, history, PLAN, seed, source, "cuda")
            record = load(ROOT, history, archive_path(V3, checkpoint_name(seed, source)), tensor=True)
            ref, weight = restore_reference(record, PLAN, "cuda")
            target_pool = freeze_pool(board, graphs[target], saved, "cuda")
            target_pool.cache_reference(ref, size, weight)
            models = {}
            adapter = load(ROOT, history, archive_path(V3, adapter_name(seed, source, target)), tensor=True)
            assert (adapter["seed"], adapter["source"], adapter["target"]) == (seed, source, target)
            assert adapter["reference_sha256"] == history["files"][archive_path(V3, checkpoint_name(seed, source))]
            for tag in ("B3_rho0", "C3_rho0"):
                model = regularized_model(ref, weight, 0, target=tag.startswith("C"))
                model.load_state_dict(adapter["models"][tag], strict=True)
                models[tag] = model.eval().requires_grad_(False)
            assert all(torch.equal(model.w_source, weight) for model in models.values())
            values = endpoints(target_pool, models, weight, size)
            identities.extend(values[tag]["difference_error"].max() for tag in models)
            pairs = {"A_mu": target_pool.mean.cpu().numpy(), "M_ref": values["reference"]["margin"],
                     **{tag: values[tag]["margin"] for tag in models}}
            errors.append({tag: replay_error(logits(value), archive[tag], f"{unit}:{tag}")
                           for tag, value in pairs.items()})
    maximum = {tag: max(row[tag] for row in errors) for tag in errors[0]}
    assert len(errors) == 36 and max(identities) < 1e-5
    print(f"HISTORICAL REPLAY units={len(errors)} maxima={maximum} float64_identity={max(identities):.9g}")


def run(command, *, cuda=None, check=True):
    env = ENV.copy()
    if cuda is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=300)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def run_test_process(*args, cuda):
    launcher = "import runpy, sys; sys.path.append(sys.argv.pop(1)); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    return run([sys.executable, "-B", "-c", launcher, str(Path(pytest.__file__).parents[1]), __file__, *args], cuda=cuda)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hash_bytes(data)


@pytest.fixture
def synthetic(tmp_path):
    exp = tmp_path / "repository/experiments/GraphCPF-v3-reg"
    for name in ("src", "tests", "scripts", "docs", "configs"):
        shutil.copytree(ROOT / name, exp / name)
    shutil.copyfile(ROOT / ".gitignore", exp / ".gitignore")
    raw = tmp_path / "synthetic_raw"
    plan = deepcopy(PLAN)
    plan["raw"] = str(raw)
    plan["settings"].update(epochs=2, batch_size=5, bootstrap_replicates=24)
    offsets = np.r_[0, np.cumsum([10, 11, 11, 12])]
    plan["graph_count"] = count = int(offsets[-1])
    repo = exp.parents[1]
    (repo / "data").mkdir()
    rosters = {s: np.arange(offsets[s], offsets[s + 1]) for s in plan["domains"]}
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
    seals = {a: {"schema": 1, "pins": plan["pins"], "artifacts": {}} for a in REPORTS}
    hist = {"files": {}, "coordinates": {}, "missing_references": []}
    settings = plan["settings"]
    size = settings["batch_size"]
    graphs = {s: GraphInputs(plan).graphs(ids) for s, ids in rosters.items()}
    ledger = {}
    for archive in (*REPORTS, "GraphCPF-v1-diag"):
        for source in rosters:
            save(exp.parent / archive / f"results/source_labels/M{source}.json", b"synthetic denial sentinel")
    for seed in plan["seeds"]:
        for source, ids in rosters.items():
            board = make_source(plan).freeze()
            name = checkpoint_name(seed, source)
            backbone_path = archive_path(V1, name)
            hist["files"][backbone_path] = seals[V1]["artifacts"][name] = save(
                exp.parent / backbone_path,
                torch_bytes({"schema": 1, "seed": seed, "source": source, "model": board.state_dict()}))
            head = torch.zeros(65, dtype=torch.float64)
            head[-1] = .125
            coords = {"replacement": torch.zeros(64), "mu2": torch.zeros(64, dtype=torch.float64), "sigma2": 1.}
            saved = {"seed": seed, "source": source, "mean_head": head, "coordinates": coords}
            hist["coordinates"][name] = hash_bytes(torch_bytes(saved))
            train = freeze_pool(board, graphs[source], saved, "cpu")
            labels = torch.from_numpy(ids % 2).double()
            ref, w = fit_reference(plan, train, labels, seed, source, "cpu")
            data = {**reference_identity(hist, plan, seed, source, ids), "psi": state(ref), "w": w}
            ref_hash = seals[V3]["artifacts"][name] = save(exp.parent / archive_path(V3, name), torch_bytes(data))
            train.cache_reference(ref, size, w)
            for target, target_ids in rosters.items():
                if source == target:
                    continue
                unit, adapter = unit_name(seed, source, target), adapter_name(seed, source, target)
                identity = {"seed": seed, "source": source, "target": target}
                row = {"schema": 1, **identity, "ids": target_ids.tolist()}
                path = archive_path(V2, adapter)
                hist["files"][path] = seals[V2]["artifacts"][adapter] = save(
                    exp.parent / path, torch_bytes({"schema": 2, **saved, "target": target}))
                fixed = [[0., .125]] * len(target_ids)
                static = {"A_0": fixed, "A_mu": fixed,
                          **{tag: [[0., (int(i) % 2) - .5] for i in target_ids] for tag in TUNED}}
                path = archive_path(SCALE, unit)
                digest = seals[SCALE]["artifacts"][adapter] = hash_bytes(b"unused synthetic ScaleTune adapter")
                old = {**row, "stage": "stage1b", "checkpoint_sha256": hist["files"][backbone_path],
                       "adapter_sha256": digest, "logits": static}
                hist["files"][path] = seals[SCALE]["artifacts"][unit] = save(exp.parent / path, json_bytes(old))
                test = freeze_pool(board, graphs[target], saved, "cpu")
                test.cache_reference(ref, size, w)
                models = {}
                for tag in ("B3_rho0", "C3_rho0"):
                    model = regularized_model(ref, w, 0, target=tag.startswith("C"))
                    steps = schedule(len(train), settings, [seed, source, target], len(test))
                    models[tag] = fit_regularized(model, train, test, labels, steps, settings, 0)
                pred = endpoints(test, models, w, size)
                all_logits = {**static, **{tag: logits(pred[tag]["margin"]).tolist() for tag in models},
                              "M_ref": logits(pred["reference"]["margin"]).tolist(), "C3": fixed, "C3_u0": fixed}
                dig = seals[V3]["artifacts"][adapter] = save(exp.parent / archive_path(V3, adapter),
                    torch_bytes({**identity, "reference_sha256": ref_hash,
                                 "models": {tag: state(model) for tag, model in models.items()}}))
                seals[V3]["artifacts"][unit] = save(exp.parent / archive_path(V3, unit), json_bytes({
                    **row, "reference_sha256": ref_hash, "adapter_sha256": dig, "logits": all_logits,
                }))
                ledger[unit] = {tag: {"ACC": 50.} for tag in ("C3", "B3_rho0", "C3_rho0", *TUNED)}
    pins = {}
    for archive in (V1, V2, NOEDGE):
        if archive == V2:
            seals[V2]["v1"] = {"manifest": pins[REPORTS[V1]], "artifacts": seals[V1]["artifacts"]}
        pins[REPORTS[archive]] = save(exp.parent / REPORTS[archive], json_bytes(seals[archive]))
    pins[CV_REPORT] = save(exp.parent / CV_REPORT, json_bytes({"pins": plan["pins"], "A2_winner": RECIPE}))
    pins[REPORTS[SCALE]] = save(exp.parent / REPORTS[SCALE], json_bytes({
        **seals[SCALE], "recipe": RECIPE, "dependencies": {"cv_lock": pins[CV_REPORT]},
    }))
    blind = pins[REPORTS[V3]] = save(exp.parent / REPORTS[V3], json_bytes({
        **seals[V3], "coordinates": hist["coordinates"], "history": {**pins, **hist["files"]},
        "recipe": {**settings, "rho": .1},
    }))
    macro = {tag: {"ACC": {"mean": 50.}} for tag in next(iter(ledger.values()))}
    aggregate = {"blind_sha256": blind, "unit_count": len(ledger), "units": ledger,
                 "strata": {"macro": {"models": macro}}}
    agg = save(exp.parent / V3 / "reports/results_aggregate.json", json_bytes(aggregate))
    pins[DIAGNOSTIC] = save(exp.parent / DIAGNOSTIC, json_bytes({
        "blind_sha256": blind, "unit_count": len(ledger), "outputs": {"results_aggregate.json": agg},
    }))
    plan["historical_pins"] = pins
    plan["synthetic_historical_acc"] = dict.fromkeys(macro, "50.000")


def serial_gpu(exp, plan, lock, seal, temp):
    launcher = """
from argparse import Namespace
import json
from pathlib import Path
import sys

exp, workspace, source, job_path = sys.argv[1:]
exp = Path(exp)
sys.path.insert(0, str(exp / "src"))
from graphcpf_pipeline import run_worker

plan = json.loads((exp / "configs/plan.json").read_bytes())
plan["gpu_by_source"] = dict.fromkeys(plan["gpu_by_source"], 0)
job = json.loads(Path(job_path).read_bytes())
run_worker(exp, plan, job, Namespace(workspace=Path(workspace), source=int(source), device="cuda"))
"""
    workspace = exp / "results/work/run-serial"
    for stage in ("A1", "A2", "stage1b"):
        for source in plan["domains"]:
            (workspace / stage / f"M{source}").mkdir(parents=True)
    for stage in ("A1", "A2", "stage1b"):
        options = ({"grid": [row["recipe"] for row in lock[stage]]} if stage != "stage1b"
                   else {"recipe": seal["recipe"]})
        job = job_for(plan, stage, seal["history"], seal["graphs"], **options)
        job_path = temp / f"serial-{stage}.json"
        save(job_path, json_bytes(job))
        for source in plan["domains"]:
            serial = run([sys.executable, "-IB", "-c", launcher, str(exp), str(workspace), str(source),
                          str(job_path)], cuda="0")
            assert re.search(rf"SOURCE DEVICE {stage} M{source} pid=\d+ visible=0", serial.stdout)
            output = workspace / stage / f"M{source}"
            if stage != "stage1b":
                observed = json.loads((output / "fold_metrics.json").read_bytes())
                for actual, expected in zip(observed, lock[stage], strict=True):
                    expected_folds = [r for r in expected["folds"] if r["source"] == source]
                    assert json_bytes(actual) == json_bytes({"recipe": expected["recipe"], "folds": expected_folds})
                continue
            for path in output.iterdir():
                sealed = exp / "results/stage1b" / path.name
                if path.suffix == ".json":
                    assert path.read_bytes() == sealed.read_bytes()
                    continue
                first, second = [torch_read(p.read_bytes()) for p in (path, sealed)]
                if "models" in first:
                    assert first["aliases"] == second["aliases"]
                    for tag, model in first["models"].items():
                        for key, weight in model.items():
                            equal_bits(weight, second["models"][tag][key])
                else:
                    equal_bits(first["w"], second["w"])
                    for key, weight in first["psi"].items():
                        equal_bits(weight, second["psi"][key])
    print("CUDA PARITY 60 folds per candidate, 36 units, all adapter tensors and unit JSON bytes")


def external_digest(result, temp, marker):
    match, = re.findall(rf"^{marker} ([0-9a-f]{{64}})$", result.stdout, re.M)
    path = temp / "outside" / f"{marker.split()[-1]}.sha256"
    save(path, (match + "\n").encode())
    return path.read_text().strip()


class TestLandlockClosure:
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_end_to_end_tamper_before_labels_and_parallel_parity(self, synthetic, tmp_path, device):
        exp, plan, rosters = synthetic
        if device == "cuda":
            cuda_preflight(plan)
        else:
            # Exercise exact source-only fallback with one genuinely missing checkpoint.
            (exp.parent / archive_path(V3, checkpoint_name(0, 0))).unlink()

        def call(*args, check=True):
            return run([str(exp / "scripts/run.sh"), *args], check=check)

        assert "data_pins=8 report_pins=7" in call("preflight").stdout
        for source in rosters:
            assert "GRAPH READY" in call("prepare-graphs", "--source", str(source)).stdout
            assert "SOURCE READY" in call("prepare-source", "--source", str(source)).stdout
        a = call("stage1a-cv", "--device", device)
        cv_digest = external_digest(a, tmp_path, "CV LOCK stage1a")
        wrong_lock = call("stage1b", "--device", device, "--cv-sha256", "0" * 64, check=False)
        assert wrong_lock.returncode == 1 and "SHA-256 mismatch" in wrong_lock.stderr
        b = call("stage1b", "--device", device, "--cv-sha256", cv_digest)
        blind_digest = external_digest(b, tmp_path, "BLIND FREEZE stage1b")
        print(a.stdout + b.stdout)
        for output, stage, access in ((a, "A1", "denied"), (a, "A2", "denied"), (b, "stage1b", "read_only")):
            workers = re.findall(rf"SOURCE DEVICE {stage} M(\d) pid=(\d+) visible=(\d|cpu)", output.stdout)
            assert sorted((s, d) for s, _, d in workers) == [(str(s), str(s) if device == "cuda" else "cpu") for s in rosters]
            assert len({pid for _, pid, _ in workers}) == 4
            assert len(re.findall(
                rf"LANDLOCK WORKER {stage} M\d labels=private shared_raw=denied target_graphs={access} peer_writes=denied",
                output.stdout)) == 4
            assert "LANDLOCK COORDINATOR labels=denied source_graphs=denied archives=denied" in output.stdout
        lock = json.loads((exp / "reports/stage1a/cv_lock.json").read_bytes())
        seal = json.loads((exp / "reports/stage1b/blind_manifest.json").read_bytes())
        assert (len(lock["A1"]), len(lock["A2"])) == (7, 3)
        assert all(len(row["folds"]) == 60 for row in lock["A1"] + lock["A2"])
        assert next(row for row in lock["A1"] if row["recipe"] == lock["A1_winner"]) == lock["A2"][0]
        assert len(seal["artifacts"]) == 84
        if device == "cpu":
            assert "provenance=reconstructed_hash" in b.stdout

        def score(action, anchor=blind_digest, check=True):
            return call(action, "--blind-sha256", anchor, "--cv-sha256", cv_digest, check=check)

        labels = Path(plan["raw"]) / "Mutagenicity_graph_labels.txt"
        withheld = labels.with_suffix(".withheld")
        labels.rename(withheld)
        assert "SHA-256 mismatch" in score("score", "0" * 64, check=False).stderr
        for artifact in (exp / "reports/stage1a/cv_lock.json",
                         exp / "results/stage1b" / unit_name(0, 0, 1),
                         exp / "results/stage1b" / checkpoint_name(0, 0),
                         exp / "results/stage1b" / adapter_name(0, 0, 1),
                         exp / "results/source_graphs/M0/graphs.pt",
                         exp.parent / archive_path(V3, unit_name(0, 0, 1))):
            data = artifact.read_bytes()
            artifact.write_bytes(data + b"tamper")
            fail = score("score", check=False)
            assert fail.returncode == 1 and "SHA-256 mismatch" in fail.stderr, fail.stderr
            artifact.write_bytes(data)
        withheld.rename(labels)
        assert f"SCORED stage1b {blind_digest} units=36" in score("score").stdout
        verified = score("verify").stdout
        print(verified.strip())
        assert f"INDEPENDENT VERIFY stage1b {blind_digest} units=36 rescored=True" in verified
        report = exp / "reports/stage1b/REPORT.md"
        original = report.read_bytes()
        assert not re.search(rb"-0\.000000\b", original)
        report.write_bytes(original + b"tamper")
        assert "SHA-256 mismatch" in score("verify", check=False).stderr
        report.write_bytes(original)
        aggregate = json.loads((report.parent / "results_aggregate.json").read_bytes())
        assert len(aggregate["strata"]) == 19
        assert "gamma_inf_C − hist_C3_u0" in aggregate["strata"]["macro"]["contrasts"]
        assert "hist_C3_u0" in aggregate["strata"]["M3->M0"]["models"]
        if device == "cuda":
            serial_gpu(exp, plan, lock, seal, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] != ["replay"]:
        raise ValueError("expected the label-free historical replay command")
    historical_replay()
