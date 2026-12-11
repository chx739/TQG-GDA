"""Verify file-level archive pins and replay the archived predictors."""
import json
from pathlib import Path
import numpy as np
import torch

from graphcpf_context import freeze_graphs
from graphcpf_entry import anchored
from graphcpf_history import (V1, V2, V3, REG, archive_path, backbone, load,
                              replay_error, reference_identity, restore_reference,
                              source_assets, validate_reference)
from graphcpf_moments import prepare_match, prepare_source
from graphcpf_storage import adapter_name, checkpoint_name, unit_name
from graphcpf_train import freeze_pool, logits, regularized_model
from pool_heads import native_margins

V4 = "GraphCPF-v4"
V4_ARMS = {"V4": 2, "V4_u0": 2, "V4_S_corr": 0, "V4_ST_corr": 1}
REG_KEYS = ("gamma_0.01_B", "gamma_0.01_C", "locked_B", "locked_C")


def inventory(experiments, plan, *, verify=True):
    files = dict(plan["historical_pins"])
    if len(files) != 12 or len(plan["pins"]) != 8:
        raise ValueError("historical inventory must have 12 reports and eight assets")
    checked = set()

    def register(name, digest):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or "source_labels" in path.parts or path.name.endswith("_graph_labels.txt"):
            raise ValueError(f"invalid historical path: {name}")
        if files.setdefault(name, digest) != digest:
            raise ValueError(f"conflicting historical pin: {name}")

    def check(name):
        data = anchored(experiments / name, files[name])
        checked.add(name)
        return data

    notes = {}
    for name in plan["historical_pins"]:
        row = json.loads(check(name))
        experiment = Path(name).parts[0]
        parent = str(Path(name).parent)
        stage = Path(parent).name if Path(parent).name.startswith("stage") else "blind"
        archive_dir = f"{experiment}/results/{stage}"
        for key, digest in row.get("code", {}).items():
            register(f"{experiment}/{key}", digest)
        for key, digest in row.get("artifacts", {}).items():
            register(f"{archive_dir}/{key}", digest)
        for key, digest in row.get("outputs", {}).items():
            register(f"{parent}/{key}", digest)
        for d, (seal, graph) in row.get("graphs", {}).items():
            register(f"{experiment}/results/source_graphs/M{d}/graphs.json", seal)
            register(f"{experiment}/results/source_graphs/M{d}/graphs.pt", graph)
        if "calibration_sha256" in row:
            register(f"{experiment}/reports/moment_calibration.json", row["calibration_sha256"])
        if "blind_sha256" in row:
            register(f"{parent}/blind_manifest.json", row["blind_sha256"])
        if "cv_lock" in row.get("dependencies", {}):
            register(f"{experiment}/reports/stage1a/cv_lock.json", row["dependencies"]["cv_lock"])
        history = row.get("history", {})
        if history.get("missing_references"):
            raise ValueError(f"unresolved archived references: {name}")
        for key, digest in history.get("files", history).items():
            if "/" in key:
                register(key, digest)
        for version, dep in {**row.get("historical", {}), **({"v1": row["v1"]} if "v1" in row else {})}.items():
            dep_exp = f"GraphCPF-{version}"
            register(f"{dep_exp}/reports/blind_manifest.json", dep["manifest"])
            for key, digest in dep["artifacts"].items():
                register(f"{dep_exp}/results/blind/{key}", digest)
        if "pins" in row and row["pins"] != plan["pins"]:
            raise ValueError(f"historical data pins differ: {name}")
        notes[name] = row

    if verify:
        for name in sorted(files.keys() - checked):
            check(name)
    for archive in ("GraphCPF-v2-scale-tune", REG):
        lock = notes[f"{archive}/reports/stage1a/cv_lock.json"]
        seal = notes[f"{archive}/reports/stage1b/blind_manifest.json"]
        if lock["A2_winner"] != seal["recipe"]:
            raise ValueError(f"CV recipe linkage differs: {archive}")
    reg = notes[f"{REG}/reports/stage1b/blind_manifest.json"]
    if reg["recipe"] != {"gamma_u": .5, "lr_A": .001}:
        raise ValueError("historical locked gamma differs")
    bindings = notes[f"{V3}/reports/blind_manifest.json"]["coordinates"]
    return {"files": files, "coordinates": bindings}


def covariance_rows(rows, theta):
    out = np.zeros((len(rows.counts), rows.x.shape[1]))
    predicted = rows.phi @ theta
    for i, (x, p) in enumerate(rows.graphs(rows.x, predicted)):
        if len(x) >= 2:
            dx, dp = x - x[0], p - p[0]
            out[i] = ((dx - dx.mean(axis=0)) * (dp - dp.mean(axis=0))).mean(axis=0)
    return out


def v4_margins(pool, rows, fit, weight, corrections):
    ref = pool.frozen_margin.cpu().double().numpy()
    if fit is None:
        return {arm: ref.copy() for arm in V4_ARMS}
    theta = {i: covariance_rows(rows, fit[i]) for i in set(V4_ARMS.values())}
    return {arm: ref + theta[i] @ (weight + corrections[arm]) for arm, i in V4_ARMS.items()}


def check_bound_row(root, history, version, seed, source, target, ids, *, reference=False):
    location = archive_path(version, unit_name(seed, source, target))
    row = load(root, history, location)
    adapter = archive_path(version, adapter_name(seed, source, target))
    if ((row["seed"], row["source"], row["target"], row["ids"]) != (seed, source, target, ids.tolist())
            or row["adapter_sha256"] != history["files"][adapter]):
        raise ValueError(f"unit linkage mismatch: {location}")
    if reference:
        expected = history["files"][archive_path(V3, checkpoint_name(seed, source))]
        if row["reference_sha256"] != expected:
            raise ValueError(f"reference linkage mismatch: {location}")
    return row["logits"]


@torch.no_grad()
def replay_source(root, plan, history, graph_inputs, rosters, source, device):
    graphs = graph_inputs.graphs(rosters[source])
    size = plan["settings"]["batch_size"]
    result = {}
    for seed in plan["seeds"]:
        name = checkpoint_name(seed, source)
        model = backbone(root, history, plan, seed, source, device)
        saved = source_assets(root, history, plan, seed, source)
        record = load(root, history, archive_path(V3, name), tensor=True)
        validate_reference(record, plan, reference_identity(history, plan, seed, source, rosters[source]))
        psi, weight = restore_reference(record, plan, device)
        source_pool = freeze_pool(model, graphs, saved, device)
        coords, _, source_fits = prepare_source(source_pool, psi)
        for target, ids in rosters.items():
            if target == source:
                continue
            unit = unit_name(seed, source, target)
            adapter = adapter_name(seed, source, target)
            raw = graph_inputs.graphs(ids)
            pool = freeze_pool(model, raw, saved, device)
            pool.cache_reference(psi, size, weight)
            old_v1 = check_bound_row(root, history, V1, seed, source, target, ids)
            old_v2 = check_bound_row(root, history, V2, seed, source, target, ids)
            old_v3 = check_bound_row(root, history, V3, seed, source, target, ids, reference=True)
            old_reg = check_bound_row(root, history, REG, seed, source, target, ids, reference=True)
            old_v4 = check_bound_row(root, history, V4, seed, source, target, ids, reference=True)
            a0 = np.asarray(old_v1["A"])
            errors = {"A_0_margin": replay_error(logits(native_margins(model, raw, device)),
                                                  logits(a0[:, 1] - a0[:, 0]), f"{unit}:A_0_margin")}
            for tag, pred, stored in (("A_mu", pool.mean, old_v2), ("M_ref", pool.frozen_margin, old_v3)):
                errors[tag] = replay_error(logits(pred.cpu().numpy()), stored[tag], f"{unit}:{tag}")

            reg = load(root, history, archive_path(REG, adapter), tensor=True)
            for tag in REG_KEYS:
                gamma = .5 if tag.startswith("locked") else .01
                fitted = regularized_model(psi, weight, gamma, target=tag.endswith("_C")).eval()
                fitted.load_state_dict(reg["models"][reg["aliases"][tag]], strict=True)
                parts = []
                for start in range(0, len(pool), size):
                    batch = pool.batch(np.arange(start, min(start + size, len(pool))))
                    parts.append(fitted.margin(batch, *fitted.branch(batch)))
                errors[tag] = replay_error(logits(torch.cat(parts).cpu().numpy()), old_reg[tag], f"{unit}:{tag}")

            v4 = load(root, history, archive_path(V4, adapter), tensor=True)
            rows, fits = prepare_match(pool, psi, coords, source_fits, None)
            corrections = {a: v4["u"][a].numpy() for a in V4_ARMS}
            for tag, values in v4_margins(pool, rows, fits["1e-3"], weight.cpu().double().numpy(), corrections).items():
                errors[tag] = replay_error(logits(values), old_v4[tag], f"{unit}:{tag}")
            result[unit] = errors
    return result


@torch.no_grad()
def synthetic_refit_baseline(root, plan, history, graph_inputs, rosters, source, device):
    from pool_adapt import synthetic_labels
    from pool_heads import Readout, fit_logistic, margins

    graphs = graph_inputs.graphs(rosters[source])
    labels = synthetic_labels(rosters[source])
    result = {}
    for seed in plan["seeds"]:
        model = backbone(root, history, plan, seed, source, device)
        frozen = freeze_graphs(model, graphs, 64, device)
        coordinates = Readout.from_source(frozen)
        features = coordinates.features(frozen)["R1"]
        head = fit_logistic(features, labels, solver=plan["new_fit"])
        for target, ids in rosters.items():
            if target == source:
                continue
            values = check_bound_row(root, history, V2, seed, source, target, ids)
            old = np.asarray(values["A_mu"])[:, 1]
            test = freeze_graphs(model, graph_inputs.graphs(ids), 64, device)
            new = margins(coordinates.features(test)["R1"], head)
            result[unit_name(seed, source, target)] = {
                "historical_A_mu_margin": old.tolist(), "synthetic_refit_U0_R1_margin": new.tolist(),
                "max_abs_margin_difference": float(np.max(np.abs(new - old)))}
    return result
