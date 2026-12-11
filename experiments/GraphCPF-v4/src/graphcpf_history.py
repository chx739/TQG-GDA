"""Pinned archives and source-only identity checks. No label files are opened here."""
import json
from math import ceil

import numpy as np
import torch

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_context import make_source
from graphcpf_entry import anchored, hash_bytes
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name
from graphcpf_replay import Conditioner

V1, V2, NOEDGE, SCALE, V3, REG = (
    "GraphCPF-v1", "GraphCPF-v2", "GraphCPF-v2-noedge", "GraphCPF-v2-scale-tune", "GraphCPF-v3",
    "GraphCPF-v3-reg")
REPORTS = {a: f"{a}/reports/blind_manifest.json" for a in (V1, V2, NOEDGE, V3)}
REPORTS.update({a: f"{a}/reports/stage1b/blind_manifest.json" for a in (SCALE, REG)})
CV_REPORTS = {a: f"{a}/reports/stage1a/cv_lock.json" for a in (SCALE, REG)}
DIAGNOSTICS = {a: REPORTS[a].replace("blind_manifest", "diagnostic_manifest") for a in (V3, REG)}
PIN_PATHS = {*REPORTS.values(), *CV_REPORTS.values(), *DIAGNOSTICS.values()}
STATIC = {
    "A_0": [V3, "A_0"], "A_mu": [V3, "A_mu"], "M_ref": [V3, "M_ref"],
    "hist_v3_B3_rho0": [V3, "B3_rho0"], "hist_v3_C3_rho0": [V3, "C3_rho0"],
    "hist_v3_reg_locked_B": [REG, "locked_B"], "hist_v3_reg_locked_C": [REG, "locked_C"],
    "hist_v3_reg_gamma_0p01_C": [REG, "gamma_0.01_C"],
}


def archive_path(archive, name):
    stage = "stage1b" if archive in (SCALE, REG) else "blind"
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
    validate_weights(row["model"], {key: value.shape for key, value in model.state_dict().items()})
    model.load_state_dict(row["model"], strict=True)
    return model.to(device).freeze()


def historical_logits(root, history, name, *, replay_only=False):
    v3 = load(root, history, archive_path(V3, name))["logits"]
    if replay_only:
        return {key: v3[key] for key in ("A_mu", "M_ref")}
    reg = load(root, history, archive_path(REG, name))["logits"]
    return {tag: (v3 if archive == V3 else reg)[key] for tag, (archive, key) in STATIC.items()}


def check_history(root, plan, rosters):
    if set(plan["historical_pins"]) != PIN_PATHS or plan["historical_models"] != STATIC:
        raise ValueError("incorrect historical report inventory or static model mapping")
    files = dict(plan["historical_pins"])
    history = {"files": files, "coordinates": {}}
    seals = {archive: load(root, history, path) for archive, path in REPORTS.items()}
    locks = {archive: load(root, history, path) for archive, path in CV_REPORTS.items()}
    for archive, row in seals.items():
        if row["pins"] != plan["pins"]:
            raise ValueError(f"historical data pins mismatch in {archive}")
    for archive, lock in locks.items():
        if (seals[archive]["dependencies"] != {"cv_lock": files[CV_REPORTS[archive]]}
                or seals[archive]["recipe"] != lock["A2_winner"] or lock["pins"] != plan["pins"]):
            raise ValueError(f"historical CV linkage mismatch in {archive}")
    if seals[REG]["recipe"] != {"gamma_u": .5, "lr_A": .001}:
        raise ValueError("historical V3-reg locked recipe mismatch")
    n = len(plan["seeds"]) * len(directions(plan))
    for archive, path in DIAGNOSTICS.items():
        diag = load(root, history, path)
        if diag["blind_sha256"] != files[REPORTS[archive]] or diag["unit_count"] != n:
            raise ValueError(f"historical diagnostic linkage mismatch in {archive}")
        if archive == REG and any(diag[key] != seals[REG][key] for key in ("dependencies", "recipe")):
            raise ValueError("historical V3-reg diagnostic recipe mismatch")
    names = {checkpoint_name(seed, source) for seed in plan["seeds"] for source in rosters}
    history["coordinates"] = seals[V3]["coordinates"]
    if (set(history["coordinates"]) != names
            or seals[V2]["v1"]["manifest"] != files[REPORTS[V1]]
            or seals[REG]["history"]["missing_references"]):
        raise ValueError("historical source inventory or provenance mismatch")
    for archive, seal in seals.items():
        for name, digest in seal["artifacts"].items():
            if name.startswith(("adapter-", "checkpoint-", "unit-")):
                if "/" in name or "\\" in name:
                    raise ValueError("invalid historical artifact name")
                path = archive_path(archive, name)
                files[path] = digest
                if sha256_file(root.parent / path) != digest:
                    raise ValueError(f"historical SHA-256 mismatch at {path}")
    for seed in plan["seeds"]:
        for source, ids in rosters.items():
            name = checkpoint_name(seed, source)
            board = files[archive_path(V1, name)]
            ref_path = archive_path(V3, name)
            ref = files[ref_path]
            if (seals[V2]["v1"]["artifacts"][name] != board or seals[V3]["history"][archive_path(V1, name)] != board
                    or seals[REG]["artifacts"][name] != ref or seals[REG]["history"]["files"][ref_path] != ref
                    or seals[REG]["history"]["coordinates"][name] != history["coordinates"][name]):
                raise ValueError(f"historical source identity mismatch at {name}")
            backbone(root, history, plan, seed, source, "cpu")
            source_assets(root, history, plan, seed, source)
            validate_reference(load(root, history, ref_path, tensor=True), plan,
                               reference_identity(history, plan, seed, source, ids))
            for target, target_ids in rosters.items():
                if target == source:
                    continue
                unit, adapter = unit_name(seed, source, target), adapter_name(seed, source, target)
                rows = {}
                for archive, schema in ((V1, 1), (V2, 2), (NOEDGE, 3), (SCALE, 1), (V3, 1), (REG, 1)):
                    row = load(root, history, archive_path(archive, unit))
                    if ((row["schema"], row["seed"], row["source"], row["target"], row["ids"])
                            != (schema, seed, source, target, target_ids.tolist())
                            or row["adapter_sha256"] != files[archive_path(archive, adapter)]
                            or (archive != V3 and row["checkpoint_sha256"] != board)
                            or (archive in (V3, REG) and row["reference_sha256"] != ref)
                            or (archive in (SCALE, REG) and row["stage"] != "stage1b")):
                        raise ValueError(f"historical unit dependency mismatch at {archive}/{unit}")
                    rows[archive] = row["logits"]
                if (rows[V1]["A"] != rows[V3]["A_0"]
                        or any(rows[a][key] != rows[V3][key] for a in (V2, NOEDGE, SCALE, REG)
                               for key in ("A_0", "A_mu")) or rows[REG]["M_ref"] != rows[V3]["M_ref"]):
                    raise ValueError(f"historical static replay linkage mismatch at {unit}")
                for archive, key in STATIC.values():
                    check_logits(rows[archive][key], len(target_ids))
    return history


