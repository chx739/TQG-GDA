"""External anchors bind each independent stage before labels can be opened."""
import json

import numpy as np

from graphcpf_assets import read_graph_seal
from graphcpf_blind import pair_recipes, variant_names
from graphcpf_cv import load_cv
from graphcpf_data import load_rosters
from graphcpf_entry import anchored, regular_file
from graphcpf_history import V1
from graphcpf_storage import adapter_name, checkpoint_name, directions, sha256_file, unit_name


def inventory(plan, stage):
    files = {name: s for seed in plan["seeds"] for s, t in directions(plan)
             for name in (adapter_name(seed, s, t), unit_name(seed, s, t))}
    if stage == "stage2":
        files.update({checkpoint_name(seed, s): s for seed in plan["seeds"] for s in plan["domains"]})
    return files


def require_inventory(path, names):
    if not path.is_dir() or path.resolve() != path or {p.name for p in path.iterdir()} != set(names):
        raise ValueError(f"incorrect sealed inventory at {path}")


def expected_graphs(root, plan):
    return {str(s): list(read_graph_seal(root, plan, s)) for s in plan["domains"]}


def check_blind(root, plan, hashes, history, graphs, stage, digest, cv_digest=None, stage2_digest=None,
                stage2=None, units=True):
    report = root / "reports" / stage / "blind_manifest.json"
    contents = anchored(report, digest)
    manifest = json.loads(contents)
    if (manifest["schema"], manifest["stage"], manifest["code"], manifest["pins"],
            manifest["history"], manifest["graphs"]) != (1, stage, hashes, plan["pins"], history, graphs):
        raise ValueError(f"{stage} seal protocol, code or asset inventory mismatch")
    dependencies = {}
    recipe = None
    if stage in ("stage1b", "stage3"):
        lock = load_cv(root, plan, hashes, cv_digest)
        if lock["history"] != history or lock["graphs"] != graphs:
            raise ValueError("CV lock dataset or history mismatch")
        recipe = lock["A2_winner"]
        dependencies["cv_lock"] = cv_digest
    if stage == "stage3":
        if stage2 is None:
            stage2, _ = check_blind(root, plan, hashes, history, graphs, "stage2", stage2_digest, units=False)
        dependencies["stage2_blind"] = stage2_digest
    if manifest["recipe"] != recipe or manifest["dependencies"] != dependencies:
        raise ValueError(f"{stage} registered recipe or dependency anchor mismatch")
    if manifest["recipes"] != pair_recipes(stage, plan, recipe):
        raise ValueError(f"{stage} sensitivity or bridge recipe mismatch")
    expected = inventory(plan, stage)
    sealed = root / "results" / stage
    require_inventory(sealed, [*expected, "manifest.json"])
    if set(manifest["artifacts"]) != set(expected) or regular_file(sealed / "manifest.json").read_bytes() != contents:
        raise ValueError(f"{stage} internal manifest or inventory mismatch")
    unit_data = {}
    for name in expected:
        path = sealed / name
        if units and name.endswith(".json"):
            unit_data[name] = json.loads(anchored(path, manifest["artifacts"][name]))
        elif sha256_file(path) != manifest["artifacts"][name]:
            raise ValueError(f"SHA-256 mismatch for {stage}/{name}")
    if units:
        validate_units(root, plan, stage, manifest, stage2, unit_data)
    return manifest, unit_data


def validate_units(root, plan, stage, manifest, stage2, units):
    rosters = load_rosters(root.parents[1], plan)
    expected = variant_names(stage, plan, manifest["recipe"])
    for seed in plan["seeds"]:
        for s, t in directions(plan):
            name = unit_name(seed, s, t)
            row = units[name]
            checkpoint = checkpoint_name(seed, s)
            if stage == "stage1b":
                checkpoint_hash = manifest["history"][f"{V1}/results/blind/{checkpoint}"]
            else:
                source = manifest if stage == "stage2" else stage2
                checkpoint_hash = source["artifacts"][checkpoint]
            if ((row["schema"], row["stage"], row["source"], row["target"], row["seed"], row["ids"]) !=
                    (1, stage, s, t, seed, rosters[t].tolist()) or set(row["logits"]) != expected
                    or row["checkpoint_sha256"] != checkpoint_hash
                    or row["adapter_sha256"] != manifest["artifacts"][adapter_name(seed, s, t)]):
                raise ValueError(f"invalid sealed blind identity or variants for {name}")
            for tag, values in row["logits"].items():
                array = np.asarray(values)
                if array.shape != (len(rosters[t]), 2) or not np.isfinite(array).all():
                    raise ValueError(f"invalid sealed logits at {name}:{tag}")
            if stage == "stage1b" and not 0 <= row["diagnostics"]["historical_A_mu_max_error"] < 1e-6:
                raise ValueError(f"historical replay failed for {name}")
            for key, recipe in manifest["recipes"].items():
                diag = row["diagnostics"][key]
                if (diag["recipe"] != recipe or set(diag["zero_init_max_error"]) != {"B_no_edge", "C_no_edge"}
                        or not all(0 <= value < 1e-6 for value in diag["zero_init_max_error"].values())):
                    raise ValueError(f"invalid recipe or zero-init evidence for {name}")
            if stage in ("stage1b", "stage2"):
                variant, pair = ("bridge_B_var", "bridge") if stage == "stage1b" else ("B_var", "default")
                variance = row["diagnostics"][variant]
                paired = row["diagnostics"][pair]
                if (variance["recipe"], variance["optimizer_steps"]) != (paired["recipe"], paired["optimizer_steps"]):
                    raise ValueError(f"invalid variance recipe or schedule for {name}")
