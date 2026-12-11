"""Pinned archives and source-only identity checks. No label files are opened here."""
import json
from math import ceil
import stat

import numpy as np
import torch

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_context import make_source
from graphcpf_entry import anchored, hash_bytes
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name
from graphcpf_train import Conditioner, logits

V1, V2, NOEDGE, SCALE, V3 = (
    "GraphCPF-v1", "GraphCPF-v2", "GraphCPF-v2-noedge", "GraphCPF-v2-scale-tune", "GraphCPF-v3")
TUNED = ("tuned_C", "tuned_w_B_r_C")
HISTORICAL = {f"hist_{tag}": tag for tag in ("C3", "C3_rho0", "C3_u0", *TUNED)}
STATIC = ("A_0", "A_mu", *HISTORICAL)
RECIPE = {"epochs": 100, "gamma_R": 0, "lambda": .1, "wd_psi": .0001}
REPORTS = {a: f"{a}/reports/blind_manifest.json" for a in (V1, V2, NOEDGE, V3)}
REPORTS[SCALE] = f"{SCALE}/reports/stage1b/blind_manifest.json"
CV_REPORT = f"{SCALE}/reports/stage1a/cv_lock.json"
DIAGNOSTIC = f"{V3}/reports/diagnostic_manifest.json"
PIN_PATHS = {*REPORTS.values(), CV_REPORT, DIAGNOSTIC}


def archive_path(archive, name):
    stage = "stage1b" if archive == SCALE else "blind"
    return f"{archive}/results/{stage}/{name}"


def load(root, history, path, tensor=False):
    data = anchored(root.parent / path, history["files"][path])
    return torch_read(data) if tensor else json.loads(data)


def check_logits(values, count):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (count, 2) or not np.isfinite(values).all():
        raise ValueError("invalid archived or sealed logits")
    return values


def replay_error(values, archived, label):
    count = len(archived)
    err = float(np.max(np.abs(check_logits(values, count) - check_logits(archived, count))))
    if not err < 1e-6:
        raise ArithmeticError(f"{label} archived logit replay error {err:.9g} >= 1e-6")
    return err


def source_assets(root, history, plan, seed, source):
    name = checkpoint_name(seed, source)
    saved = None
    for target in plan["domains"]:
        if target == source:
            continue
        path = archive_path(V2, adapter_name(seed, source, target))
        row = load(root, history, path, tensor=True)
        if (row["schema"], row["seed"], row["source"], row["target"]) != (2, seed, source, target):
            raise ValueError(f"historical Mean identity mismatch at {path}")
        coords = {k: row["coordinates"][k] for k in ("replacement", "mu2", "sigma2")}
        head = row["mean_head"]
        if (head.shape != (65,) or not torch.isfinite(head).all()
                or any(coords[k].shape != (64,) or not torch.isfinite(coords[k]).all()
                       for k in ("replacement", "mu2"))
                or not 1e-6 <= coords["sigma2"] < float("inf")):
            raise ValueError(f"invalid Mean or coordinates at {path}")
        actual = {"seed": seed, "source": source, "mean_head": head, "coordinates": coords}
        if saved is not None:
            before = (saved["mean_head"], *saved["coordinates"].values())
            after = (head, *coords.values())
            if any(not (torch.equal(a, b) if torch.is_tensor(a) else a == b)
                   for a, b in zip(before, after, strict=True)):
                raise ValueError(f"historical Mean or coordinates vary by target at {path}")
        saved = actual
    if hash_bytes(torch_bytes(saved)) != history["coordinates"][name]:
        raise ValueError(f"historical coordinates SHA-256 mismatch for {name}")
    return saved


def validate_weights(values, expected):
    if set(values) != set(expected) or any(
            values[key].shape != shape or values[key].dtype != torch.float32
            or not torch.isfinite(values[key]).all() for key, shape in expected.items()):
        raise ValueError("invalid weight tensor inventory")


def psi_shapes(plan):
    width, hidden = (plan["settings"][key] for key in ("d", "hidden"))
    return {"w1.weight": (hidden, width), "w2.weight": (width, hidden)}


def reference_identity(history, plan, seed, source, ids):
    name = checkpoint_name(seed, source)
    settings = plan["settings"]
    return {"schema": 1, "seed": seed, "source": source, "ids": torch.from_numpy(ids),
            "backbone_sha256": history["files"][archive_path(V1, name)],
            "coordinates_sha256": history["coordinates"][name],
            "optimizer_steps": settings["epochs"] * ceil(len(ids) / settings["batch_size"])}


def validate_reference(record, plan, identity):
    for key, expected in identity.items():
        actual = record[key]
        if not (torch.equal(actual, expected) if torch.is_tensor(expected) else actual == expected):
            raise ValueError(f"shared source reference {key} mismatch")
    validate_weights(record["psi"], psi_shapes(plan))
    validate_weights({"w": record["w"]}, {"w": (plan["settings"]["d"],)})


def restore_reference(record, plan, device):
    model = Conditioner(plan["settings"]).to(device)
    model.load_state_dict(record["psi"], strict=True)
    return model.eval().requires_grad_(False), record["w"].to(device).detach()


def backbone(root, history, plan, seed, source, device):
    row = load(root, history, archive_path(V1, checkpoint_name(seed, source)), tensor=True)
    if (row["schema"], row["seed"], row["source"]) != (1, seed, source):
        raise ValueError("historical backbone identity mismatch")
    model = make_source(plan)
    model.load_state_dict(row["model"], strict=True)
    return model.to(device).freeze()


def historical_logits(root, history, name):
    return load(root, history, archive_path(V3, name))["logits"]


def static_logits(archived):
    return {**{tag: archived[tag] for tag in ("A_0", "A_mu")},
            **{tag: archived[key] for tag, key in HISTORICAL.items()}}


def register(history, archive, seal, name):
    path = archive_path(archive, name)
    digest = seal["artifacts"][name]
    history["files"][path] = digest
    return path, digest


def check_history(root, plan, rosters):
    if set(plan["historical_pins"]) != PIN_PATHS:
        raise ValueError("incorrect historical report pin inventory")
    history = {"files": dict(plan["historical_pins"]), "coordinates": {}, "missing_references": []}
    files = history["files"]
    seals = {archive: load(root, history, path) for archive, path in REPORTS.items()}
    lock = load(root, history, CV_REPORT)
    diag = load(root, history, DIAGNOSTIC)
    v3 = seals[V3]
    settings = {**plan["settings"], "rho": .1}
    if (any(body["pins"] != plan["pins"] for body in (*seals.values(), lock))
            or seals[V2]["v1"]["manifest"] != files[REPORTS[V1]]
            or lock["A2_winner"] != RECIPE or seals[SCALE]["recipe"] != RECIPE
            or seals[SCALE]["dependencies"] != {"cv_lock": files[CV_REPORT]}
            or any(v3["history"][p] != files[p] for p in (*REPORTS.values(), CV_REPORT) if p != REPORTS[V3])
            or diag["blind_sha256"] != files[REPORTS[V3]] or v3["recipe"] != settings
            or diag["unit_count"] != len(plan["seeds"]) * len(directions(plan))):
        raise ValueError("historical report linkage, data, or recipe mismatch")
    history["coordinates"] = v3["coordinates"]
    aggregate_path = f"{V3}/reports/results_aggregate.json"
    files[aggregate_path] = diag["outputs"]["results_aggregate.json"]
    aggregate = load(root, history, aggregate_path)
    if aggregate["blind_sha256"] != files[REPORTS[V3]] or aggregate["unit_count"] != diag["unit_count"]:
        raise ValueError("historical v3 scoring linkage mismatch")
    expected_acc = {"C3": "73.295", "B3_rho0": "73.564", "C3_rho0": "73.764",
                    "tuned_C": "73.516", "tuned_w_B_r_C": "73.603"}
    for tag, expected in expected_acc.items():
        observed = aggregate["strata"]["macro"]["models"][tag]["ACC"]["mean"]
        paired = np.mean([aggregate["units"][unit_name(seed, source, target)][tag]["ACC"]
                          for source, target in directions(plan) for seed in plan["seeds"]])
        expected = plan.get("synthetic_historical_acc", {}).get(tag, expected)
        if abs(observed - paired) > 1e-12 or f"{observed:.3f}" != expected:
            raise ValueError(f"historical macro ACC mismatch for {tag}")

    for seed in plan["seeds"]:
        for source, ids in rosters.items():
            name = checkpoint_name(seed, source)
            backbone_path, ckpt = register(history, V1, seals[V1], name)
            if seals[V2]["v1"]["artifacts"][name] != ckpt or v3["history"][backbone_path] != ckpt:
                raise ValueError(f"historical backbone linkage mismatch for {name}")
            backbone(root, history, plan, seed, source, "cpu")
            ref_path, ref_digest = register(history, V3, v3, name)
            try:
                mode = (root.parent / ref_path).lstat().st_mode
            except FileNotFoundError:
                history["missing_references"].append(ref_path)
            else:
                if not stat.S_ISREG(mode):
                    raise ValueError(f"historical reference is not a regular file at {ref_path}")
                validate_reference(load(root, history, ref_path, tensor=True), plan,
                                   reference_identity(history, plan, seed, source, ids))

            for target, target_ids in rosters.items():
                if target == source:
                    continue
                unit, adapter = unit_name(seed, source, target), adapter_name(seed, source, target)
                v2_path, v2_hash = register(history, V2, seals[V2], adapter)
                path, adapter_digest = register(history, V3, v3, adapter)
                if v3["history"][v2_path] != v2_hash or sha256_file(root.parent / path) != adapter_digest:
                    raise ValueError(f"historical adapter SHA-256 mismatch for {unit}")
                old_path, old_hash = register(history, SCALE, seals[SCALE], unit)
                if v3["history"][old_path] != old_hash:
                    raise ValueError(f"historical ScaleTune linkage mismatch for {unit}")
                old = load(root, history, old_path)
                register(history, V3, v3, unit)
                row = load(root, history, archive_path(V3, unit))
                expected = (seed, source, target, target_ids.tolist())
                for body in (row, old):
                    if (body["seed"], body["source"], body["target"], body["ids"]) != expected:
                        raise ValueError(f"historical row alignment mismatch for {unit}")
                if (row["schema"] != 1 or old["schema"] != 1 or old["stage"] != "stage1b"
                        or row["adapter_sha256"] != adapter_digest or row["reference_sha256"] != ref_digest
                        or old["checkpoint_sha256"] != ckpt
                        or old["adapter_sha256"] != seals[SCALE]["artifacts"][adapter]):
                    raise ValueError(f"historical unit dependency mismatch for {unit}")
                for key in ("A_0", "A_mu", *TUNED):
                    if row["logits"][key] != old["logits"][key]:
                        raise ValueError(f"historical ScaleTune prediction mismatch for {unit}:{key}")
                for key in ("A_0", "A_mu", "M_ref", "B3_rho0", *HISTORICAL.values()):
                    check_logits(row["logits"][key], len(target_ids))
            source_assets(root, history, plan, seed, source)
    if set(history["coordinates"]) != {checkpoint_name(seed, s) for seed in plan["seeds"] for s in rosters}:
        raise ValueError("historical coordinates inventory mismatch")
    return history
