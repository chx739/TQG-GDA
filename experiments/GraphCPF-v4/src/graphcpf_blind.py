"""Compute source-shared moments and per-unit blinded predictions."""
import numpy as np
import torch

from graphcpf_assets import torch_bytes
from graphcpf_entry import hash_bytes, json_bytes
from graphcpf_history import (V1, V3, archive_path, backbone, historical_logits, load,
                              reference_identity, replay_error, restore_reference, source_assets,
                              validate_reference)
from graphcpf_moments import prepare_match, prepare_source
from graphcpf_replay import freeze_pool, logits
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, unit_name


@torch.no_grad()
def execute(root, plan, job, source, rosters, graphs, labels, device, output):
    calibration = job["stage"] == "calibrate"
    history = job["history"]
    size = plan["settings"]["batch_size"]
    for seed in plan["seeds"]:
        key = checkpoint_name(seed, source)
        reference_path = archive_path(V3, key)
        reference_digest = history["files"][reference_path]
        backbone_digest = history["files"][archive_path(V1, key)]
        model = backbone(root, history, plan, seed, source, device)
        saved = source_assets(root, history, plan, seed, source)
        record = load(root, history, reference_path, tensor=True)
        validate_reference(record, plan, reference_identity(history, plan, seed, source, rosters[source]))
        psi, w_ref = restore_reference(record, plan, device)

        source_pool = freeze_pool(model, graphs[source], saved, device)
        source_pool.cache_reference(psi, size, w_ref)
        coordinates, source_rows, source_fits = prepare_source(source_pool, psi)
        fitted_source = {}
        for target, ids in rosters.items():
            if source == target:
                continue
            name = unit_name(seed, source, target)
            target_pool = freeze_pool(model, graphs[target], saved, device)
            target_pool.cache_reference(psi, size, w_ref)
            static = historical_logits(root, history, name, replay_only=calibration)
            replay = {tag: replay_error(logits(values.cpu().numpy()), static[tag], f"{name}:{tag}")
                      for tag, values in (("A_mu", target_pool.mean), ("M_ref", target_pool.frozen_margin))}
            limits = None if calibration else plan["numerics"]
            target_rows, fits = prepare_match(target_pool, psi, coordinates, source_fits, limits)
            diagnostics = {"replay": replay, "moments": {tau: fit[3] if fit is not None else None
                                                        for tau, fit in fits.items()}}
            identity = {"schema": 1, "seed": seed, "source": source, "target": target}
            if calibration:
                atomic_write(output / name, json_bytes({**identity, **diagnostics}))
                continue
            from graphcpf_readout import adapt

            weights, prediction, readout = adapt(fits, source_rows, target_rows, source_pool,
                                                 target_pool, w_ref.cpu().double().numpy(), labels, fitted_source)
            adapter = torch_bytes({**identity, "reference_sha256": reference_digest,
                                   "u": {tag: torch.from_numpy(u) for tag, u in weights.items()}})
            atomic_write(output / adapter_name(seed, source, target), adapter)
            atomic_write(output / name, json_bytes({
                **identity, "ids": ids.tolist(), "reference_sha256": reference_digest,
                "backbone_sha256": backbone_digest, "adapter_sha256": hash_bytes(adapter),
                "logits": {**static, **{tag: logits(m).tolist() for tag, m in prediction.items()}},
                "diagnostics": {**diagnostics, **readout},
            }))
        print(f"V4 {job['stage'].upper()} M{source} seed={seed} units={len(rosters) - 1}", flush=True)
