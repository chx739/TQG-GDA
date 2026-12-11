"""Verify external CV and blind digests, all sealed bytes, and model identity before scoring."""
import json
from math import ceil

import torch

from graphcpf_assets import read_graph_seal, torch_read
from graphcpf_cv import load_cv
from graphcpf_entry import anchored, regular_file
from graphcpf_history import (V1, V3, archive_path, check_logits, historical_logits, psi_shapes, reference_identity,
                              replay_error, static_logits, validate_reference, validate_weights)
from graphcpf_panel import canonical_pairs, panel, predictions, recipe_key
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name


def inventory(plan):
    files = {name: s for seed in plan["seeds"] for s, t in directions(plan)
             for name in (adapter_name(seed, s, t), unit_name(seed, s, t))}
    files.update({checkpoint_name(seed, s): s for seed in plan["seeds"] for s in plan["domains"]})
    return files


def require_inventory(path, names):
    if not path.is_dir() or path.resolve() != path or {p.name for p in path.iterdir()} != set(names):
        raise ValueError(f"incorrect sealed inventory at {path}")


def expected_graphs(root, plan):
    return {str(s): list(read_graph_seal(root, plan, s)) for s in plan["domains"]}


def check_blind(root, plan, hashes, history, graphs, rosters, digest, cv_digest):
    contents = anchored(root / "reports/stage1b/blind_manifest.json", digest)
    manifest = json.loads(contents)
    if (manifest["schema"], manifest["stage"], manifest["code"], manifest["pins"],
            manifest["history"], manifest["graphs"]) != (1, "stage1b", hashes, plan["pins"], history, graphs):
        raise ValueError("stage1b seal protocol, code, or asset inventory mismatch")
    lock = load_cv(root, plan, hashes, cv_digest)
    recipe = lock["A2_winner"]
    if (lock["history"] != history or lock["graphs"] != graphs or manifest["recipe"] != recipe
            or manifest["dependencies"] != {"cv_lock": cv_digest} or manifest["recipes"] != panel(plan, recipe)):
        raise ValueError("stage1b CV lock, recipe, or dependency anchor mismatch")
    expected, sealed = inventory(plan), root / "results/stage1b"
    require_inventory(sealed, [*expected, "manifest.json"])
    artifacts = manifest["artifacts"]
    if set(artifacts) != set(expected) or regular_file(sealed / "manifest.json").read_bytes() != contents:
        raise ValueError("stage1b internal manifest or inventory mismatch")
    return manifest, validate_units(root, plan, history, rosters, recipe, artifacts, sealed)


def validate_units(root, plan, history, rosters, locked, artifacts, sealed):
    recipes, owners = panel(plan, locked), canonical_pairs(plan, locked)
    aliases = {f"{tag}_{b}": f"{owners[recipe_key(recipe)]}_{b}"
               for tag, recipe in recipes.items() for b in ("B", "C")}
    width = plan["settings"]["d"]
    shapes = {"w_source": (width,), "u": (width,),
              **{f"psi.{name}": shape for name, shape in psi_shapes(plan).items()}}
    model_names = predictions(plan, locked)
    rows = {}
    for seed in plan["seeds"]:
        for source, ids in rosters.items():
            ckpt = checkpoint_name(seed, source)
            ref_path = archive_path(V3, ckpt)
            ref_digest = artifacts[ckpt]
            archived_digest = history["files"][ref_path]
            if ref_path not in history["missing_references"]:
                if ref_digest != archived_digest:
                    raise ValueError(f"archived reference changed for {ckpt}")
                provenance = "archived"
            else:
                provenance = "reconstructed_hash" if ref_digest == archived_digest else "reconstructed_replay"
            ref = torch_read(anchored(sealed / ckpt, ref_digest))
            validate_reference(ref, plan, reference_identity(history, plan, seed, source, ids))
            for target, target_ids in rosters.items():
                if source == target:
                    continue
                name, adapter_name_key = unit_name(seed, source, target), adapter_name(seed, source, target)
                adapter_digest = artifacts[adapter_name_key]
                weights = torch_read(anchored(sealed / adapter_name_key, adapter_digest))
                identity = (1, seed, source, target, ref_digest)
                keys = ("schema", "seed", "source", "target", "reference_sha256")
                if (tuple(weights[key] for key in keys) != identity or weights["aliases"] != aliases
                        or set(weights["models"]) != set(aliases.values())):
                    raise ValueError(f"invalid Stage A adapter identity for {name}")
                for tag, state in weights["models"].items():
                    validate_weights(state, shapes)
                    if not torch.equal(state["w_source"], ref["w"]) or (
                            recipes[tag[:-2]]["gamma_u"] == "inf" and torch.count_nonzero(state["u"])):
                        raise ValueError(f"invalid frozen weights for {name}:{tag}")
                row = json.loads(anchored(sealed / name, artifacts[name]))
                board = history["files"][archive_path(V1, ckpt)]
                if (tuple(row[key] for key in keys) != identity or row["stage"] != "stage1b"
                        or row["ids"] != target_ids.tolist() or row["adapter_sha256"] != adapter_digest
                        or row["checkpoint_sha256"] != board or row["reference_provenance"] != provenance
                        or set(row["logits"]) != model_names):
                    raise ValueError(f"invalid sealed unit identity or panel for {name}")
                archived = historical_logits(root, history, name)
                for tag, values in row["logits"].items():
                    check_logits(values, len(target_ids))
                    if tag in aliases and values != row["logits"][aliases[tag]]:
                        raise ValueError(f"duplicate prediction differs for {name}:{tag}")
                if any(row["logits"][key] != value for key, value in static_logits(archived).items()):
                    raise ValueError(f"historical logits changed for {name}")
                replay = {tag: replay_error(row["logits"][tag], archived[old], f"{name}:{tag}")
                          for tag, old in (("M_ref", "M_ref"), ("gamma_0_B", "B3_rho0"), ("gamma_0_C", "C3_rho0"))}
                diag = row["diagnostics"]
                recorded = diag["historical_max_errors"]
                size = plan["settings"]["batch_size"]
                steps = plan["settings"]["epochs"] * ceil(max(len(ids), len(target_ids)) / size)
                if (set(recorded) != {"A_mu", *replay} or not 0 <= recorded["A_mu"] < 1e-6
                        or any(recorded[k] != v for k, v in replay.items())
                        or diag["optimizer_steps"] != steps or diag["unique_paired_fits"] != len(owners)
                        or set(diag["initial_max_error"]) != set(aliases)
                        or not all(0 <= v < 1e-6 for v in diag["initial_max_error"].values())
                        or any(set(diag[split]) != set(aliases) or any(
                            not 0 <= d["difference_max_error"] < 1e-5 for d in diag[split].values())
                               for split in ("source", "target"))):
                    raise ValueError(f"invalid numerical evidence for {name}")
                rows[name] = row
    return rows
