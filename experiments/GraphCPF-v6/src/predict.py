"""Per-source and per-unit computation shared by formal and synthetic runs."""
import math
from time import monotonic

import numpy as np
from scipy.special import expit, logit
from scipy.spatial.distance import pdist
import torch

from assets import load_backbone, source_key, unit_key
from diagnostics import network_summary, support_summary
from graphcpf_context import freeze_graphs
from network import candidates, compare, fuse
from pool_heads import native_margins
from relation import Relation, features, relation_inputs, train
from replay import C_KEY, B_KEY, model_margins, reference, restore_pair, target_archive, temperature
from training import coordinates, fit_r1, make_pool, restore, state, train_adapt, train_reference
from graphcpf_train import Coordinates
from transport import edge_scale, positive_median


def measure(timings, name, device, operation):
    if device == "cuda":
        torch.cuda.synchronize()
    start = monotonic()
    result = operation()
    if device == "cuda":
        torch.cuda.synchronize()
    timings[name] = monotonic() - start
    return result


def make_source(config, width, seed, source, graphs, ids, labels, device, *, synthetic=False):
    timings = {}
    model, _ = load_backbone(config, width, seed, source, ids, device) if not synthetic else (
        synthetic_backbone(config, width, seed, source, device), None)
    frozen = measure(timings, "source_forward", device, lambda: freeze_graphs(model, graphs, 64, device))
    if width == 64 and not synthetic:
        coords, head, psi, w = reference(config, seed, source, device)
        fit = {"history": config["pooled_ref"][source_key(seed, source)][1]}
        r1 = {"history": fit["history"]}
    else:
        coords = measure(timings, "coordinates", device, lambda: coordinates(frozen))
        head, r1 = measure(timings, "R1", device, lambda: fit_r1(config, frozen, labels))
    pool, cache = measure(timings, "source_cavity", device,
                          lambda: make_pool(model, graphs, frozen, coords, head, device))
    if width == 128 or synthetic:
        psi, w, fit = measure(timings, "M_ref", device,
                              lambda: train_reference(config, width, source, seed, pool, labels, device))
    pool.cache_reference(psi, 64, w)
    b, b_trace = measure(timings, "B_can", device, lambda: train_adapt(config, width, source, seed, pool, labels, psi, w))
    if "indices_sha256" in fit and any(fit[k] != b_trace[k] for k in ("indices_sha256", "lr_sha256")):
        raise ValueError("B_can schedule does not exactly restart M_ref schedule")
    local = relation_inputs(graphs, cache, b.psi, config["transport"], device)
    rel, rel_trace = measure(timings, "relation", device, lambda: train(config, local, labels, width, seed, source, device))
    evidence, edges, _, relation_stats = measure(timings, "source_relation_features", device,
                                               lambda: features(rel, local, ids))
    edge = edge_scale(edges)
    task_scales = [positive_median(pdist(x, metric="chebyshev")) for x in evidence]
    row = {"width": width, "seed": seed, "source": source, "ids": ids.tolist(),
           "backbone": state(model), "coords": {"replacement": coords.replacement,
                                                 "mu": torch.from_numpy(coords.mu2), "sigma": coords.sigma2},
           "head": torch.from_numpy(head), "psi": state(psi), "w": w.cpu(), "b": state(b), "relation": state(rel),
           "diagnostics": {"R1": r1, "M_ref": fit, "B_can": b_trace, "relation": rel_trace,
                           "source_relation": relation_stats, "edge_scale": edge, "task_scales": task_scales,
                           "edge_fallback": "fewer than two source graphs have valid edges" if edge is None else None,
                           "historical_backbone": None if synthetic else config["checkpoint"][source_key(seed, source)][str(width)][1]}}
    return row, timings


def synthetic_backbone(config, width, seed, source, device):
    from graphcpf_context import make_source
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 100 * source)
        return make_source(config, width).to(device).freeze()


def source_state(config, row, width, source, seed, ids, graphs, device):
    from graphcpf_context import make_source

    if (row["width"], row["seed"], row["source"], row["ids"]) != (width, seed, source, ids.tolist()):
        raise ValueError("source archive identity mismatch")
    model = make_source(config, width).to(device)
    model.load_state_dict(row["backbone"], strict=True)
    model.freeze()
    psi, w, b = restore(config, width, device, row)
    rel = Relation(width, 0).to(device)
    rel.load_state_dict(row["relation"], strict=True)
    rel.eval().requires_grad_(False)
    coords = Coordinates(row["coords"]["replacement"], row["coords"]["mu"].numpy(), row["coords"]["sigma"])
    head = row["head"].numpy()
    frozen = freeze_graphs(model, graphs, 64, device)
    pool, cache = make_pool(model, graphs, frozen, coords, head, device)
    pool.cache_reference(psi, 64, w)
    evid, edges, _, _ = features(rel, relation_inputs(graphs, cache, b.psi, config["transport"], device), ids)
    if edge_scale(edges) != row["diagnostics"]["edge_scale"]:
        raise ValueError("source scales differ from the frozen source representation")
    return model, psi, w, b, rel, coords, head, pool, evid, edges


def prior_probabilities(source_margin, target_margin, labels, source_sizes, target_sizes, source_ids):
    t, s = expit(target_margin), expit(source_margin)
    p = np.clip(labels.mean(), .0001, .9999)

    def delta(selection):
        y, v = labels[selection], s[selection]
        if not np.any(y == 0) or not np.any(y == 1):
            return 0.
        fpr, tpr = v[y == 0].mean(), v[y == 1].mean()
        if tpr - fpr <= .05:
            return 0.
        estimate = np.clip((t.mean() - fpr) / (tpr - fpr), .0001, .9999)
        return float(np.clip(logit(estimate) - logit(p), -math.log(3), math.log(3)))

    order = np.lexsort((source_ids, source_sizes))
    n = len(order) // 2
    take = order[-n:] if np.median(target_sizes) > np.median(source_sizes) else order[:n]
    whole, near = delta(slice(None)), delta(take)
    return t, expit(target_margin + .5 * whole), expit(target_margin + near), {"whole": whole, "near": near}


def predict_unit(config, width, seed, source, target, state_row, trained, target_graphs, source_ids,
                 target_ids, labels, models_sha, lp, device, *, barrier, synthetic=False, frozen_temperature=None):
    if barrier is None:
        raise PermissionError("target computation requires SOURCE READY")
    model, psi, w, b, rel, coords, head, pool, evidence, edges = trained
    timings = {}
    target_frozen = measure(timings, "target_forward", device, lambda: freeze_graphs(model, target_graphs, 64, device))
    test, cache = measure(timings, "target_cavity", device,
                          lambda: make_pool(model, target_graphs, target_frozen, coords, head, device))
    test.cache_reference(psi, 64, w)
    traces, states = {}, {}
    historical = None
    if width == 64 and not synthetic:
        saved, historical = target_archive(config, seed, source, target, target_ids)
        b_pair, c = (restore_pair(psi, w, saved, key, config["optimizer"]["gamma"]) for key in (B_KEY, C_KEY))
    else:
        b_pair, c = [measure(timings, name, device, lambda use=use: train_adapt(config, width, source, seed,
                                                                              pool, labels, psi, w, target=test,
                                                                              target_id=target, use_target=use))
                     for name, use in (("B_pair_fit", False), ("C_fit", True))]
        for name, fitted in (("B_pair", b_pair), ("C", c)):
            states[name], traces[name] = state(fitted[0]), fitted[1]
        b_pair, c = b_pair[0], c[0]
        if any(traces["B_pair"][key] != traces["C"][key] for key in ("indices_sha256", "lr_sha256")):
            raise ValueError("paired schedules disagree")
    margins = {"A0": native_margins(model, target_graphs, device), "A_mu": test.mean.cpu().numpy(),
               "M_ref": test.frozen_margin.cpu().numpy(), "B_can": model_margins(b, test),
               "B_pair": model_margins(b_pair, test), "C": model_margins(c, test)}
    if historical is not None:
        from replay import error
        archived = historical["adaptation"]["U0+R1"]
        anchors = {"A0": historical["grid"]["U0+R0"], "A_mu": historical["grid"]["U0+R1"],
                   "M_ref": archived["M_ref"], "B_pair": archived[B_KEY], "C": archived[C_KEY]}
        traces["replay"] = {k: error(margins[k], v, k, config["numerics"]["replay_error"]) for k, v in anchors.items()}
    target_local = relation_inputs(target_graphs, cache, b.psi, config["transport"], device)
    target_evidence, target_edges, relation_margins, relation_stats = features(rel, target_local, target_ids)
    margins.update(relation_margins)
    prob = {name: expit(value) for name, value in margins.items()}
    source_sizes = np.asarray([len(edges[int(i)]) for i in source_ids])
    target_sizes = np.asarray([len(target_edges[int(i)]) for i in target_ids])
    combined = {**edges, **target_edges}
    scale = state_row["diagnostics"]["edge_scale"]
    geometries, scales = measure(timings, "retrieval", device,
                                  lambda: candidates(source_ids, target_ids, evidence, target_evidence,
                                                     scale=state_row["diagnostics"]["task_scales"]))
    keys = [key for geo in geometries for key in geo.keys()]
    namespace = (width, seed, source, models_sha, scale, tuple(config["transport"]["node_types"]),
                 tuple(config["transport"]["bond_types"]))
    quality, _ = measure(timings, "LP", device, lambda: lp.solve(namespace, keys, combined, scale))
    values, networks, solved, weak = measure(timings, "support", device,
                                              lambda: compare(geometries, quality, labels, prob["C"]))
    prob.update(values)
    full = solved["V6"]
    if width == 64:
        temp = 1. if synthetic else frozen_temperature
        if temp is None or not np.isfinite(temp) or temp <= 0:
            raise ValueError("D64 blind prediction requires a bound source-only temperature")
        raw_s = model_margins(c, pool) / temp
        raw_t = margins["C"] / temp
        ct, pd, pn, prior = prior_probabilities(raw_s, raw_t, labels, source_sizes, target_sizes, source_ids)
        prob.update(C_T=ct, **{"Prior-D": pd, "Prior-N": pn, "V6-T": fuse(ct, full.h, full.z),
                             "V6-Prior-D": fuse(pd, full.h, full.z)})
        margins["C_T"] = raw_t
        margins["Prior-D"] = raw_t + .5 * prior["whole"]
        margins["Prior-N"] = raw_t + prior["near"]
        traces["prior"] = prior
        if historical is not None:
            traces["replay"]["C_T"] = error(raw_t, historical["adaptation"]["U0+R1"]["V3_g0p01_C_T"],
                                            "C_T", config["numerics"]["replay_error"])
    wanted = set(config["main_models"]) | (set(config["calibrated_models"]) if width == 64 else set())
    if set(prob) != wanted or any(not np.isfinite(v).all() for v in prob.values()):
        raise ValueError("probability model matrix is incomplete or nonfinite")
    sizes = {int(i): len(g) for i, g in combined.items()}
    blind = {"width": width, "seed": seed, "source": source, "target": target,
             "source_model_sha256": models_sha, "source_ready_sha256": barrier,
             "ids": target_ids.tolist(), "source_ids": source_ids.tolist(), "sizes": target_sizes.tolist(),
             "h": full.h.tolist(), "z": full.z.tolist(),
             "prob": {k: v.tolist() for k, v in prob.items()}, "margin": {k: v.tolist() for k, v in margins.items()},
             "flip": ((prob["C"] > .5) != (prob["V6"] > .5)).tolist(), "delta_p": (prob["V6"]-prob["C"]).tolist(),
             "diagnostics": {"training": traces, "relation": relation_stats, "scales": [*scales, scale],
                             "geometry": [network_summary(geo, quality, sizes) for geo in geometries],
                             "support": support_summary(solved, prob["C"], prob["V6"]), "h_match": weak,
                             "lp_pairs": len(quality), "reuse": len(keys)-len(quality),
                             "lp_gap_max": max((item.gap for item in quality.values()), default=0.),
                             "lp_violation_max": max((item.violation for item in quality.values()), default=0.)}}
    return blind, networks, states, timings
