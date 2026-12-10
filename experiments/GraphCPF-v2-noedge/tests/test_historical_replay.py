"""All historical target batches are replayed without any graph labels."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphcpf_adapt import Adapter, configure_torch, inference
from graphcpf_context import cache_graphs, cache_no_edge, contexts, freeze_graphs
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_diagnostics import project, swap_margins
from graphcpf_replay import (FROZEN_BATCH, REPLAY_TOLERANCE, coordinates, load_backbone, load_snapshot, logits,
                             max_error, reference_unit, replay_edges, require_same_source)
from graphcpf_seal import verify_reference


def test_all_archived_edge_logits_on_original_device():
    if os.getenv("GRAPHCPF_TEST_CUDA") != "1":
        pytest.skip("Set GRAPHCPF_TEST_CUDA=1 on an idle GPU for the historical CUDA replay")
    configure_torch("cuda")
    plan = json.loads((ROOT / "configs/plan.json").read_bytes())
    pinned = verify_reference(ROOT, plan)
    rosters = load_rosters(ROOT.parents[1], plan)
    inputs = GraphInputs(plan)
    maximum = {}
    count = pilots = 0
    size = plan["graphcpf"]["batch_size"]
    categories = [len(v) for v in plan["edge_categories"]]
    for seed in plan["seeds"]:
        for source in plan["domains"]:
            backbone = load_backbone(ROOT, plan, pinned, seed, source, "cuda")
            first = None
            for target, ids in rosters.items():
                if source == target:
                    continue
                historical = reference_unit(ROOT, plan, pinned, seed, source, target, ids)
                saved = load_snapshot(ROOT, plan, pinned, seed, source, target)
                if first is None:
                    first = saved
                require_same_source(first, saved)
                frozen = freeze_graphs(backbone, inputs.graphs(ids), FROZEN_BATCH, "cuda")
                coord = coordinates(saved)
                masked = contexts(backbone, frozen, coord.replacement, "cuda", FROZEN_BATCH)
                routed = cache_graphs(frozen, masked, coord)
                models, replay, errors = replay_edges(plan, saved, historical, frozen, routed, "cuda")
                means = replay["A_mu"]["margins"]
                swaps = swap_margins({**replay, "batch_size": size}, models, means, "cuda")
                assert all(np.isfinite(m).all() for m in swaps.values())
                noedge = cache_no_edge(frozen, masked, coord)
                extra = {"variance": Adapter("B_var", plan["graphcpf"], []).to("cuda").eval()}
                if "B_no_edge" in saved["adapters"]:
                    model = Adapter("B_no_edge", plan["graphcpf"], categories)
                    model.load_state_dict(saved["adapters"]["B_no_edge"], strict=True)
                    extra["B_no_edge"] = model.to("cuda").requires_grad_(False).eval()
                rows = inference(extra, noedge, means, size, "cuda")
                if "B_no_edge" in rows:
                    errors["archived_pilot_B_forward"] = max_error(logits(rows["B_no_edge"]["margins"]),
                                                                  historical["logits"]["B_no_edge"])
                    pilots += 1
                valid = np.array([len(g.centers) >= 2 for g in noedge])
                for model in models:
                    project(replay[model]["relations"], rows["variance"]["relations"], valid)
                for key, value in errors.items():
                    maximum[key] = max(maximum.get(key, 0), value)
                count += 1
    print(f"Historical CUDA archive replay units={count} pilot_units={pilots} max_abs_errors={maximum}")
    assert count == 36 and pilots == 12 and max(maximum.values()) < REPLAY_TOLERANCE

