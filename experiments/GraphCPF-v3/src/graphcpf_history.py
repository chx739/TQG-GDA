"""Read-only historical anchors, archive linkage, and exact Mean replay."""
import json

import numpy as np
import torch

from graphcpf_assets import torch_read
from graphcpf_context import freeze_graphs, make_source
from graphcpf_entry import anchored
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name
from graphcpf_train import logits, mean_margins

V1 = "GraphCPF-v1"
V2 = "GraphCPF-v2"
NOEDGE = "GraphCPF-v2-noedge"
SCALE = "GraphCPF-v2-scale-tune"
TUNED = ("tuned_B", "tuned_C", "tuned_w_B_r_C")
STATIC = ("A_0", "A_mu", *TUNED)
RECIPE = {"epochs": 100, "gamma_R": 0, "lambda": .1, "wd_psi": .0001}


def archive_path(archive, name):
    return f"{archive}/results/{'stage1b' if archive == SCALE else 'blind'}/{name}"


def load(root, inventory, path, tensor=False):
    data = anchored(root.parent / path, inventory[path])
    return torch_read(data) if tensor else json.loads(data)


def check_logits(values, count):
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (count, 2) or not np.isfinite(arr).all():
        raise ValueError("invalid archived or sealed logits")
    return arr


def source_assets(root, inventory, plan, seed, source):
    saved = None
    for target in plan["domains"]:
        if target == source:
            continue
        path = archive_path(V2, adapter_name(seed, source, target))
        row = load(root, inventory, path, tensor=True)
        if (row["schema"], row["seed"], row["source"], row["target"]) != (2, seed, source, target):
            raise ValueError(f"historical Mean identity mismatch at {path}")
        coords = {k: row["coordinates"][k] for k in ("replacement", "mu2", "sigma2")}
        head = row["mean_head"]
        if (head.shape != (65,) or not torch.isfinite(head).all()
                or any(coords[k].shape != (64,) or not torch.isfinite(coords[k]).all()
                       for k in ("replacement", "mu2"))
                or not 1e-6 <= coords["sigma2"] < float("inf")):
            raise ValueError(f"invalid Mean or coordinates at {path}")
        if saved is not None:
            for actual, expected in ((head, saved["mean_head"]),
                                      *((value, saved["coordinates"][key]) for key, value in coords.items())):
                if not (torch.equal(actual, expected) if torch.is_tensor(actual) else actual == expected):
                    raise ValueError(f"historical Mean or coordinates vary by target at {path}")
        saved = {"seed": seed, "source": source, "mean_head": head, "coordinates": coords}
    return saved


def check_history(root, plan, rosters):
    inventory = dict(plan["historical_pins"])
    report = {archive: f"{archive}/reports/blind_manifest.json" for archive in (V1, V2, NOEDGE)}
    report[SCALE] = f"{SCALE}/reports/stage1b/blind_manifest.json"
    cv = f"{SCALE}/reports/stage1a/cv_lock.json"
    score = f"{SCALE}/reports/stage1b/diagnostic_manifest.json"
    seals = {archive: load(root, inventory, path) for archive, path in report.items()}
    lock, scored = load(root, inventory, cv), load(root, inventory, score)
    dependencies = {"cv_lock": inventory[cv]}
    if (any(row["pins"] != plan["pins"] for row in (*seals.values(), lock))
            or lock["A2_winner"] != RECIPE or seals[SCALE]["recipe"] != RECIPE
            or seals[SCALE]["dependencies"] != dependencies or scored["dependencies"] != dependencies
            or scored["blind_sha256"] != inventory[report[SCALE]]
            or seals[V2]["v1"]["manifest"] != inventory[report[V1]]):
        raise ValueError("historical pin, recipe, or manifest linkage mismatch")
    for filename, digest in scored["outputs"].items():
        inventory[f"{SCALE}/reports/stage1b/{filename}"] = digest
    aggregate = load(root, inventory, f"{SCALE}/reports/stage1b/results_aggregate.json")
    if aggregate["blind_sha256"] != inventory[report[SCALE]] or aggregate["dependencies"] != dependencies:
        raise ValueError("historical aggregate linkage mismatch")

    for seed in plan["seeds"]:
        for source in plan["domains"]:
            name = checkpoint_name(seed, source)
            digest = seals[V1]["artifacts"][name]
            if seals[V2]["v1"]["artifacts"][name] != digest:
                raise ValueError(f"V1 checkpoint linkage mismatch at {name}")
            inventory[archive_path(V1, name)] = digest
        for source, target in directions(plan):
            name = unit_name(seed, source, target)
            adapter = adapter_name(seed, source, target)
            checkpoint = inventory[archive_path(V1, checkpoint_name(seed, source))]
            rows = {}
            for archive, schema in ((V1, 1), (V2, 2), (NOEDGE, 3), (SCALE, 1)):
                path = archive_path(archive, name)
                inventory[path] = seals[archive]["artifacts"][name]
                digest = seals[archive]["artifacts"][adapter]
                inventory[archive_path(archive, adapter)] = digest
                row = load(root, inventory, path)
                if (row["schema"], row["seed"], row["source"], row["target"], row["ids"],
                        row["checkpoint_sha256"], row["adapter_sha256"]) != (
                        schema, seed, source, target, rosters[target].tolist(), checkpoint, digest):
                    raise ValueError(f"historical unit identity or dependency mismatch at {path}")
                rows[archive] = row["logits"]
                if archive == NOEDGE and row["historical_adapter_sha256"] != inventory[archive_path(V2, adapter)]:
                    raise ValueError(f"historical V2 adapter linkage mismatch at {path}")
            n = len(rosters[target])
            check_logits(rows[SCALE]["A_0"], n)
            check_logits(rows[SCALE]["A_mu"], n)
            if (rows[V1]["A"] != rows[SCALE]["A_0"]
                    or any(rows[a][key] != rows[SCALE][key] for a in (V2, NOEDGE) for key in ("A_0", "A_mu"))):
                raise ValueError(f"archived A_0 or A_mu logits differ at {name}")
            for key in TUNED:
                check_logits(rows[SCALE][key], n)

    for key, published in zip(TUNED, ("73.290", "73.516", "73.603"), strict=True):
        key = f"stage1b/{key}"
        means = [np.mean([aggregate["units"][unit_name(seed, s, t)][key]["ACC"] for seed in plan["seeds"]])
                 for s, t in directions(plan)]
        macro = aggregate["strata"]["macro"]["models"][key]["ACC"]["mean"]
        # Synthetic archives use the same protocol with their own registered means.
        expected = plan.get("synthetic_historical_acc", {}).get(key, published)
        if abs(np.mean(means) - macro) > 1e-12 or f"{macro:.3f}" != expected:
            raise ValueError(f"historical macro ACC mismatch for {key}")
    for path, digest in inventory.items():
        if sha256_file(root.parent / path) != digest:
            raise ValueError(f"historical SHA-256 mismatch for {path}")
    return dict(sorted(inventory.items()))


def backbone(root, inventory, plan, seed, source, device):
    row = load(root, inventory, archive_path(V1, checkpoint_name(seed, source)), tensor=True)
    if (row["schema"], row["seed"], row["source"]) != (1, seed, source):
        raise ValueError("historical backbone identity mismatch")
    model = make_source(plan)
    model.load_state_dict(row["model"], strict=True)
    return model.to(device).freeze()


def historical_logits(root, inventory, name):
    row = load(root, inventory, archive_path(SCALE, name))
    return {tag: row["logits"][tag] for tag in STATIC}


def replay_error(mean, archived):
    error = float(np.max(np.abs(logits(mean) - check_logits(archived, len(mean)))))
    if not error < 1e-6:
        raise ArithmeticError(f"archived Mean replay error {error}")
    return error


def replay_mean(model, raw, head, archived, device):
    frozen = freeze_graphs(model, raw, 64, device)
    return replay_error(mean_margins(frozen, head.numpy()), archived)
