"""Authenticate every blind object and its identities before accessing target labels."""
import json
import math

import numpy as np
import torch

from graphcpf_assets import torch_read
from graphcpf_entry import anchored, regular_file
from graphcpf_history import STATIC, V1, V3, archive_path, check_logits, historical_logits
from graphcpf_moments import TAUS, finite_gate
from graphcpf_pipeline import check_evidence, inventory, require_inventory
from graphcpf_readout import ARMS, MAXITER
from graphcpf_storage import adapter_name, checkpoint_name, directions, unit_name


def check_diagnostics(plan, row, weights):
    diag = row["diagnostics"]
    if (set(diag["moments"]) != set(TAUS) or set(diag["features"]) != set(TAUS)
            or set(diag["readout"]) != set(ARMS) or set(diag["replay"]) != {"A_mu", "M_ref"}
            or not all(0 <= error < 1e-6 for error in diag["replay"].values())
            or len(diag["target_counts"]) != len(row["ids"])
            or any(type(k) is not int or k < 0 for k in diag["target_counts"])):
        raise ValueError("invalid V4 diagnostics inventory or replay gate")
    empty = diag["degenerate"]
    for tau, moments in diag["moments"].items():
        if (moments is None) != empty or (diag["features"][tau] is None) != empty:
            raise ValueError("inconsistent ridge degeneracy")
        if moments is not None:
            finite_gate(moments, plan["numerics"])
    saved = row["logits"]["M_ref"]
    for tag, arm in ARMS.items():
        solver = diag["readout"][tag]["solver"]
        if not arm.learn or empty:
            if solver is not None or torch.count_nonzero(weights[tag]):
                raise ValueError(f"unexpected fit on frozen or degenerate arm {tag}")
        elif (solver is None or solver["success"] is not True or not 0 <= solver["nit"] < MAXITER
              or not solver["message"] or not math.isfinite(solver["fun"])
              or not math.isfinite(solver["grad_inf"]) or solver["grad_inf"] < 0):
            raise ValueError(f"invalid solver diagnostics for {tag}")
        if any(np.max(np.abs(np.asarray(current) - frozen)) > diag["replay"]["M_ref"]
               for current, frozen, k in zip(row["logits"][tag], saved, diag["target_counts"], strict=True)
               if k < 2 or empty):
            raise ValueError(f"degenerate score differs from historical replay for {tag}")


def check_blind(root, plan, hashes, inputs, rosters, digest):
    contents = anchored(root / "reports/blind_manifest.json", digest)
    manifest = json.loads(contents)
    history, graphs = inputs["history"], inputs["graphs"]
    evidence = check_evidence(root, plan, hashes, history)
    if (manifest["schema"], manifest["code"], manifest["pins"], manifest["history"], manifest["graphs"],
            manifest["calibration_sha256"]) != (1, hashes, plan["pins"], history, graphs, evidence):
        raise ValueError("blind seal code, inputs or numeric evidence mismatch")
    sealed = root / "results/blind"
    expected = inventory(plan, False)
    require_inventory(sealed, [*expected, "manifest.json"])
    artifacts = manifest["artifacts"]
    if set(artifacts) != set(expected) or regular_file(sealed / "manifest.json").read_bytes() != contents:
        raise ValueError("blind manifest inventory mismatch")
    records = {}
    source_readouts = {}
    for seed in plan["seeds"]:
        for source, target in directions(plan):
            ids = rosters[target]
            name = unit_name(seed, source, target)
            adapter = adapter_name(seed, source, target)
            checkpoint = checkpoint_name(seed, source)
            ref_digest = history["files"][archive_path(V3, checkpoint)]
            board = history["files"][archive_path(V1, checkpoint)]
            state = torch_read(anchored(sealed / adapter, artifacts[adapter]))
            row = json.loads(anchored(sealed / name, artifacts[name]))
            for obj in (state, row):
                actual = (obj["schema"], obj["seed"], obj["source"], obj["target"], obj["reference_sha256"])
                if actual != (1, seed, source, target, ref_digest):
                    raise ValueError(f"sealed unit or reference identity mismatch at {name}")
            if (row["ids"] != ids.tolist() or row["adapter_sha256"] != artifacts[adapter]
                    or row["backbone_sha256"] != board or set(row["logits"]) != {*STATIC, *ARMS}
                    or set(state["u"]) != set(ARMS)):
                raise ValueError(f"sealed unit or model inventory mismatch at {name}")
            for tag, u in state["u"].items():
                if u.shape != (plan["settings"]["d"],) or u.dtype != torch.float64 or not torch.isfinite(u).all():
                    raise ValueError(f"invalid readout {name}:{tag}")
                if ARMS[tag].feature == "S_corr" and not row["diagnostics"]["degenerate"]:
                    cache_key = (source, seed, tag)
                    if not torch.equal(source_readouts.setdefault(cache_key, u), u):
                        raise ValueError(f"source-only fits vary across targets at {name}:{tag}")
            historical = historical_logits(root, history, name)
            for values in row["logits"].values():
                check_logits(values, len(ids))
            if any(row["logits"][tag] != old for tag, old in historical.items()):
                raise ValueError(f"static historical scores changed at {name}")
            check_diagnostics(plan, row, state["u"])
            records[name] = row
    return manifest, records
