"""New-fit source states, regularized matched adaptations, and V4 moments."""
from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch

from graphcpf_context import cache_no_edge, chunks, contexts, freeze_graphs
from graphcpf_moments import fixed_rows, hidden_coordinates, moments, reference_rows
from graphcpf_train import Coordinates, Pool, fit_reference, fit_regularized, regularized_model, schedule
from pool_heads import Readout, fit_logistic, margins, split_by_edges, train_backbone
from pool_moments import new_match_solution, new_source_solution
from pool_history import V4_ARMS, covariance_rows, v4_margins

V3_RECIPES = (("V3_g0p5", .5), ("V3_g0p01", .01))
ADAPTERS = ("M_ref", *(f"{tag}_{branch}" for tag, _ in V3_RECIPES for branch in "BC"), *V4_ARMS)
TAU = .001


def coordinates(frozen):
    replacement = np.stack([g.inputs.numpy().astype(np.float64).mean(axis=0) for g in frozen]).mean(axis=0)
    mu = np.stack([g.full.numpy().astype(np.float64).mean(axis=0) for g in frozen]).mean(axis=0)
    sigma = max(1e-6, float(np.sqrt(np.mean([np.square(g.full.numpy().astype(np.float64) - mu).mean()
                                           for g in frozen]))))
    return Coordinates(torch.from_numpy(replacement).float(), mu, sigma)


def cavity(model, frozen, coords, device):
    return cache_no_edge(frozen, contexts(model, frozen, coords.replacement, device, 64), coords)


@torch.no_grad()
def model_margins(model, pool, size):
    parts = []
    for ids in chunks(np.arange(len(pool)), size):
        batch = pool.batch(ids)
        parts.append(model.margin(batch, *model.branch(batch)).cpu().numpy())
    return np.concatenate(parts)


@dataclass(frozen=True)
class SourceReference:
    key: tuple
    pool: Pool
    psi: torch.nn.Module
    weight: torch.Tensor


def fit_source_reference(plan, key, source_cache, source_margin, labels, device):
    pool = Pool(source_cache, source_margin, device)
    _, _, source, seed = key
    y = torch.as_tensor(labels, device=device, dtype=torch.float64)
    psi, w = fit_reference(plan, pool, y, seed, source, device)
    pool.cache_reference(psi, plan["settings"]["batch_size"], w)
    return SourceReference(key, pool, psi, w)


def fit_b(plan, ref, labels):
    _, _, source, seed = ref.key
    cfg = plan["settings"]
    b = regularized_model(ref.psi, ref.weight, .01, target=False)
    y = torch.as_tensor(labels, device=ref.weight.device, dtype=torch.float64)
    return fit_regularized(b, ref.pool, None, y, schedule(len(ref.pool), cfg, [seed, source]), cfg, .01)


def moments_source(pool, psi):
    raw = reference_rows(pool, psi)
    coord = hidden_coordinates(raw[1], pool.counts)
    rows = fixed_rows(pool, raw, coord)
    return coord, rows, new_source_solution(moments(rows), TAU)


def moments_match(pool, psi, v4_source, limits):
    coord, _, source_fit = v4_source
    rows = fixed_rows(pool, reference_rows(pool, psi), coord)
    return rows, new_match_solution(source_fit, moments(rows), TAU, limits)


def v4_fit(ref, target, labels, source_state, limits, solver, correction_cache=None):
    rows, fit = moments_match(target, ref.psi, source_state, limits)
    weight = ref.weight.cpu().double().numpy()
    corrections = {}
    if fit is None:
        corrections = {key: np.zeros_like(weight) for key in V4_ARMS}
    else:
        offset = ref.pool.frozen_margin.cpu().numpy()
        designs = {i: covariance_rows(source_state[1], fit[i]) for i in set(V4_ARMS.values())}
        for arm, i in V4_ARMS.items():
            if arm == "V4_u0":
                corrections[arm] = np.zeros_like(weight)
            elif arm == "V4_S_corr" and correction_cache is not None and arm in correction_cache:
                corrections[arm] = correction_cache[arm]
            else:
                corrections[arm] = fit_logistic(designs[i], labels, offset=offset + designs[i] @ weight,
                                                intercept=False, solver=solver)
                if arm == "V4_S_corr" and correction_cache is not None:
                    correction_cache[arm] = corrections[arm]
    return v4_margins(target, rows, fit, weight, corrections), None if fit is None else fit[3], corrections


def full_adaptation(plan, ref, target_cache, target_margin, labels, target_domain, v4_source, cached):
    _, _, source, seed = ref.key
    cfg = plan["settings"]
    test = Pool(target_cache, target_margin, ref.weight.device)
    test.cache_reference(ref.psi, cfg["batch_size"], ref.weight)
    y = torch.as_tensor(labels, device=ref.weight.device, dtype=torch.float64)
    steps = tuple(schedule(len(ref.pool), cfg, [seed, source, target_domain], len(test)))
    prediction = {"M_ref": test.frozen_margin.cpu().numpy()}
    state = {}
    for name, gamma in V3_RECIPES:
        for branch in "BC":
            model = regularized_model(ref.psi, ref.weight, gamma, target=branch == "C")
            model = fit_regularized(model, ref.pool, test, y, steps, cfg, gamma)
            tag = f"{name}_{branch}"
            prediction[tag] = model_margins(model, test, cfg["batch_size"])
            state[tag] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    readout, diagnostics, corrections = v4_fit(ref, test, labels, v4_source, plan["numerics"], plan["new_fit"], cached)
    prediction.update(readout)
    state["V4"] = {key: torch.from_numpy(value) for key, value in corrections.items()}
    if any(not np.isfinite(values).all() for values in prediction.values()):
        raise ArithmeticError(f"nonfinite adaptation: {ref.key}")
    return prediction, state, diagnostics


def synthetic_labels(ids):
    return np.random.default_rng(81011).permutation(len(ids)) % 2


def fit_temp_fold(plan, key, model, train_frozen, test_frozen, labels, device):
    readout = Readout.from_source(train_frozen)
    coords = coordinates(train_frozen)
    arm = key[1]
    x, xt = readout.features(train_frozen)[arm], readout.features(test_frozen)[arm]
    head = fit_logistic(x, labels, solver=plan["new_fit"])
    src, tgt = (cavity(model, f, coords, device) for f in (train_frozen, test_frozen))
    ref = fit_source_reference(plan, key, src, margins(x, head), labels, device)
    test = Pool(tgt, margins(xt, head), device)
    test.cache_reference(ref.psi, plan["settings"]["batch_size"], ref.weight)
    return model_margins(fit_b(plan, ref, labels), test, plan["settings"]["batch_size"])


def microbenchmark(plan, inputs, rosters, source, device):
    timing = {}

    def measure(name, callback):
        if device == "cuda":
            torch.cuda.synchronize()
        start = monotonic()
        value = callback()
        if device == "cuda":
            torch.cuda.synchronize()
        timing[name] = monotonic() - start
        print(f"BENCHMARK {name} seconds={timing[name]:.3f}", flush=True)
        return value

    ids = rosters[source]
    target_domain = (source + 1) % 4
    graphs, target = inputs.graphs(ids), inputs.graphs(rosters[target_domain])
    labels = synthetic_labels(ids)
    half, _ = split_by_edges(ids, [g.edge_index.shape[1] // 2 for g in graphs])
    half_model, half_trace = measure("half_200_epochs", lambda: train_backbone(
        plan, "U1", [graphs[i] for i in half], labels[half], 0, device))
    model, full_trace = measure("full_200_epochs", lambda: train_backbone(plan, "U1", graphs, labels, 0, device))
    spatial = freeze_graphs(model, graphs, 64, device)
    spatial_tgt = freeze_graphs(model, target, 64, device)
    split = np.random.default_rng(81011).permutation(len(graphs))
    fit, valid = np.array_split(split, [int(len(split) * .8)])
    key = ("U1", "R2", source, 0)
    measure("temperature_fold_100_epochs", lambda: fit_temp_fold(
        plan, key, model, [spatial[i] for i in fit], [spatial[i] for i in valid], labels[fit], device))

    def bench_adaptation():
        scale = Readout.from_source(spatial)
        x, xt = [scale.features(f)["R2"] for f in (spatial, spatial_tgt)]
        head = fit_logistic(x, labels, solver=plan["new_fit"])
        coord = coordinates(spatial)
        src, dst = (cavity(model, f, coord, device) for f in (spatial, spatial_tgt))
        ref = fit_source_reference(plan, key, src, margins(x, head), labels, device)
        v4_source = moments_source(ref.pool, ref.psi)
        _, _, stats = full_adaptation(plan, ref, dst, margins(xt, head), labels, target_domain, v4_source, {})
        return stats

    benchmark_moments = measure("one_complete_adaptation_100_epochs", bench_adaptation)

    def calibrate():
        # Different random initializations and the two complete synthetic fits,
        # with M0/M1 graph structures and graph-derived cavities only.
        samples = []
        for arm, candidate in (("U0", None), ("U1", model), ("U2", None), ("U3", None),
                               ("U1_half", half_model)):
            if candidate is None:
                from pool_heads import GINE
                torch.manual_seed(81011)
                candidate = GINE(plan, arm).to(device).freeze()
            frozen_s, frozen_t = (freeze_graphs(candidate, g, 64, device) for g in (graphs, target))
            coords = coordinates(frozen_s)
            src, dst = (cavity(candidate, f, coords, device) for f in (frozen_s, frozen_t))
            zero_s, zero_t = np.zeros(len(src)), np.zeros(len(dst))
            ref = fit_source_reference(plan, (arm, "R2", source, 0), src, zero_s, labels, device)
            target_pool = Pool(dst, zero_t, device)
            _, result = moments_match(target_pool, ref.psi, moments_source(ref.pool, ref.psi), plan["numerics"])
            if result is None:
                raise ArithmeticError(f"empty moments in real-size calibration for {arm}")
            samples.append({"fixture": arm, "moments": result[3]})
        return samples

    fixtures = measure("numeric_calibration", calibrate)
    h, f, t, a = (timing[key] for key in ("half_200_epochs", "full_200_epochs",
                                         "temperature_fold_100_epochs", "one_complete_adaptation_100_epochs"))
    estimates = {"stage1a_serial_seconds": 96*h + 12*f + 120*t,
                 "stage1a_four_card_seconds": 24*h + 3*f + 30*t,
                 "stage1b_serial_lower_seconds": 24*f + 216*a,
                 "stage1b_serial_upper_seconds": 24*f + 252*a,
                 "stage1b_four_card_lower_seconds": 6*f + 54*a,
                 "stage1b_four_card_upper_seconds": 6*f + 63*a}
    return {"synthetic_labels": True, "source_graphs": len(graphs), "half_graphs": len(half),
            "target_graphs": len(target), "source_epochs": [len(half_trace), len(full_trace)],
            "seconds": timing, "estimates": estimates, "benchmark_moments": benchmark_moments,
            "calibration": fixtures, "fixed_limits": plan["numerics"]}


def calibrate_new_fit(plan, inputs, rosters, source, device):
    """Exercise distinct trained synthetic backbones at pinned graph sizes."""
    ids = rosters[source]
    target = (source + 1) % 4
    graphs = {source: inputs.graphs(ids), target: inputs.graphs(rosters[target])}
    y = synthetic_labels(ids)
    short = {**plan, "source_train": {**plan["source_train"], "epochs": 2},
             "settings": {**plan["settings"], "epochs": 5}}
    values = {}
    for u, head in (("U0", "R1"), ("U1", "R2"), ("U2", "R3"), ("U3", "R4")):
        model, trace = train_backbone(short, u, graphs[source], y, 0, device)
        frozen_s, frozen_t = [freeze_graphs(model, graphs[d], 64, device) for d in (source, target)]
        shape = Readout.from_source(frozen_s)
        x, xt = [shape.features(f)[head] for f in (frozen_s, frozen_t)]
        fitted = fit_logistic(x, y, solver=plan["new_fit"])
        coord = coordinates(frozen_s)
        s, t = [cavity(model, f, coord, device) for f in (frozen_s, frozen_t)]
        ref = fit_source_reference(short, (u, head, source, 0), s, margins(x, fitted), y, device)
        test = Pool(t, margins(xt, fitted), device)
        _, mat = moments_match(test, ref.psi, moments_source(ref.pool, ref.psi), plan["numerics"])
        if mat is None:
            raise ArithmeticError(f"empty moment fixture {u}+{head}")
        values[u+"+"+head] = {"moments": mat[3], "synthetic_source_ce": trace}
    return {"synthetic_labels": True, "source_graphs": len(ids), "target_graphs": len(graphs[target]),
            "source_epochs": 2, "reference_epochs": 5, "fixed_limits": plan["numerics"], "fixtures": values}
