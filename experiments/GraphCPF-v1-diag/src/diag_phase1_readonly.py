"""Compute D1, D2, and D3a under a label-free read allowlist."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from diag_verify_seal import isolate, load_plan, verify_v1
from graphcpf_entry import json_bytes, regular_file
from graphcpf_protection import configure_runtime
from graphcpf_storage import atomic_write, checkpoint_name, experiment_lock

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
import torch

from diag_d3c import pooled_bytes, run_probe_worker, validate_probe_rows
from diag_common import (decision_basis, describe, group_units, load_adapters, load_checkpoint,
                         node_cosine, paired_summary, project, safe_ratio, stratify, v1_logits,
                         variant_parameters)
from graphcpf_core import masked_representations, sample_masks
from graphcpf_data import GraphInputs, batch_graphs, load_rosters
from graphcpf_score import direction_name
from graphcpf_model import mean_max
from graphcpf_train import batch_slices, configure_torch


def feature_arrays(hidden, sizes):
    mean, maximum = mean_max(hidden, sizes).chunk(2, dim=1)
    add = torch.stack([group.sum(dim=0) for group in hidden.split(sizes)])
    return {"mean": mean, "max": maximum, "add": add}


def energy(values, q):
    projected = project(values, q)
    return safe_ratio(projected.square().sum(dim=-1), values.square().sum(dim=-1))


def readout_decomposition(model, hidden, delta, sizes, u_mean, u_max):
    base_mean, base_max = mean_max(hidden, sizes).chunk(2, dim=1)
    adapted = hidden + delta
    mean, maximum = mean_max(adapted, sizes).chunk(2, dim=1)
    u_mean, u_max = u_mean.double(), u_max.double()
    base_mean_logit, base_max_logit = base_mean.double() @ u_mean, base_max.double() @ u_max
    mean_logit, max_logit = mean.double() @ u_mean, maximum.double() @ u_max
    mean_shift, max_shift = mean_logit - base_mean_logit, max_logit - base_max_logit
    bias = model.C0.bias.double()
    base_margin = base_mean_logit + base_max_logit + (bias[1] - bias[0])
    logits = model.classify(adapted, sizes)
    margin = logits[:, 1].double() - logits[:, 0].double()
    torch.testing.assert_close(base_margin + mean_shift + max_shift, margin, rtol=1e-6, atol=1e-5)
    flips = torch.stack([(before.argmax(dim=0) != after.argmax(dim=0)).double().mean()
                         for before, after in zip(hidden.split(sizes), adapted.split(sizes))])
    return {"mean_logit": mean_logit, "max_logit": max_logit, "margin": margin,
            "base_margin": base_margin, "delta_mean": mean_shift, "delta_max": max_shift,
            "argmax_flip_fraction": flips, "predicted_positive": logits.argmax(dim=1),
            "logits": logits}


def parameter_distance(modules):
    b, c = (variant_parameters(modules[name]) for name in ("B", "C"))
    output = {}
    for name in (*b, "all"):
        left, right = (torch.cat([param.flatten().double() for p in (group if name == "all" else [name])
                                  for param in group[p]]) for group in (b, c))
        cosine = node_cosine(left, right).item()
        output[name] = {"relative_l2": ((right - left).norm() / (left.norm() + 1e-12)).item(),
                        "cosine": cosine if np.isfinite(cosine) else None}
    return output


def graph_sizes(graphs):
    return {"nodes": [len(graph.x) for graph in graphs],
            "edges": [graph.edge_index.shape[1] // 2 for graph in graphs]}


def correlations(sizes, quantities):
    nodes, edges = np.asarray(sizes["nodes"]), np.asarray(sizes["edges"])
    return {
        feature: {name: {"pearson": correlation(x, y), "spearman": correlation(rankdata(x), rankdata(y))}
                  for name, y in quantities.items()}
        for feature, x in (("nodes", nodes), ("edges", edges), ("average_degree", 2 * edges / nodes))
    }


def correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def full_pass(model, modules, coordinates, basis, graphs, hidden, batch_size, device):
    node_results, graph_results = defaultdict(list), {name: defaultdict(list) for name in ("A", "B", "C")}
    u_mean, u_max, q = basis
    for part in batch_slices(len(graphs), batch_size):
        graph = batch_graphs(graphs[part], device)
        h0 = torch.cat(hidden[part]).to(device)
        codes = coordinates.code(h0)
        deltas = {name: coordinates.sigma * module(codes, graph) for name, module in modules.items()}
        node_results["H0"].append(energy(h0, q).cpu().numpy())
        for name, delta in {"A": torch.zeros_like(h0), **deltas}.items():
            if name != "A":
                node_results[name].append(energy(delta, q).cpu().numpy())
            values = readout_decomposition(model, h0, delta, graph.sizes, u_mean, u_max)
            for key, value in values.items():
                graph_results[name][key].append(value.cpu().numpy())
    return ({key: np.concatenate(value) for key, value in node_results.items()},
            {name: {key: np.concatenate(value) for key, value in columns.items()}
             for name, columns in graph_results.items()})


def fixed_masks(graphs, seed, repeats, ratio):
    """One fixed stream per domain and independent draws per repeat."""
    rngs = np.random.SeedSequence(seed).spawn(len(graphs))
    return {domain: [sample_masks(graphs[domain], ratio, rng) for _ in range(repeats)]
            for (domain, seed_sequence) in zip(sorted(graphs), rngs)
            for rng in [np.random.default_rng(seed_sequence)]}


def center_factor(module, codes):
    indices, weights = codes
    return (module.V.sigmoid()[indices] * weights[..., None]).sum(dim=1)


def masked_predictions(model, modules, coordinates, graph, masks):
    masked_hidden, positions = masked_representations(model, coordinates, graph, masks)
    codes = coordinates.code(masked_hidden)
    delta = {name: module(codes, graph)[positions] for name, module in modules.items()}
    return masked_hidden, positions, codes, delta


def recovery_diagnostics(model, modules, coordinates, graphs, hidden, repetitions, batch_size, device):
    mse, similarity = defaultdict(list), defaultdict(list)
    repeat_mse = []
    for masks in repetitions:
        current = defaultdict(list)
        for part in batch_slices(len(graphs), batch_size):
            counts = [len(mask) for mask in masks[part] if mask]
            if not counts:
                continue
            graph = batch_graphs(graphs[part], device)
            h0 = torch.cat(hidden[part]).to(device)
            masked, positions, masked_codes, delta = masked_predictions(model, modules, coordinates, graph, masks[part])
            target = (h0[positions] - masked[positions]) / coordinates.sigma
            for name, prediction in {"A": torch.zeros_like(target), **delta}.items():
                node_mse = (prediction - target).square().mean(dim=1)
                current[name].extend(float(group.mean()) for group in node_mse.split(counts))

            b, c = delta["B"], delta["C"]
            similarity["B_vs_C.cosine"].append(node_cosine(b, c).cpu().numpy())
            similarity["B_vs_C.relative_l2"].append(safe_ratio((c - b).norm(dim=1), b.norm(dim=1)).cpu().numpy())
            full_codes = coordinates.code(h0)
            for name, module in modules.items():
                full = module(full_codes, graph)[positions]
                masked_residual = delta[name]
                similarity[f"{name}.full_vs_masked.cosine"].append(node_cosine(full, masked_residual).cpu().numpy())
                similarity[f"{name}.full_vs_masked.norm_ratio"].append(
                    safe_ratio(full.norm(dim=1), masked_residual.norm(dim=1)).cpu().numpy())
                center_full, center_masked = (center_factor(module, codes)[positions]
                                              for codes in (full_codes, masked_codes))
                similarity[f"{name}.full_vs_masked.center_cosine"].append(
                    node_cosine(center_full, center_masked).cpu().numpy())
        for name in ("A", "B", "C"):
            mse[name].extend(current[name])
        repeat_mse.append({name: describe(current[name])["mean"] for name in ("A", "B", "C")})
    summary = {name: describe(mse[name]) for name in ("A", "B", "C")}
    return {"mse": summary, "per_repeat_mse": repeat_mse,
            "C_minus_B": (summary["C"]["mean"] - summary["B"]["mean"]) if summary["C"]["count"] else None,
            "similarity": {key: describe(np.concatenate(values)) for key, values in similarity.items()}}


def d3a(sizes, src_values, tgt_values):
    def stats(values):
        return {name: {"predicted_positive_rate": float(row["predicted_positive"].mean()),
                       **{key: describe(row[key]) for key in ("mean_logit", "max_logit")}}
                for name, row in values.items()}
    fields = ("mean_logit", "max_logit", "margin", "delta_mean", "delta_max", "argmax_flip_fraction")
    target = {name: {**{key: row[key].tolist() for key in fields},
                     "positive_probability": expit(row["margin"]).tolist()}
              for name, row in tgt_values.items()}
    target["A"]["base_margin"] = tgt_values["A"]["base_margin"].tolist()
    return {"correlations": {
                name: correlations(sizes, {key: row[key] for key in
                                          ("mean_logit", "max_logit", "margin", "positive_probability",
                                           "delta_mean", "delta_max")})
                for name, row in target.items()},
            "source": stats(src_values), "target": stats(tgt_values), "target_graph_values": target}


def aggregate_d2(units, seeds, replicates):
    grouped = group_units(units)
    paired = paired_summary(grouped, seeds, replicates, lambda row: row["D2"]["C_minus_B"], lower_is_better=True)

    def summarize(grid):
        selected = [row["D2"] for key in grid for row in grouped[key]]
        def combine(summaries):
            count = sum(row["count"] for row in summaries)
            mean = sum(row["count"] * row["mean"] for row in summaries if row["count"]) / count if count else None
            return {"count": count, "mean": mean}

        return {"units": len(selected),
                "mse": {name: describe([row["mse"][name]["mean"] for row in selected])["mean"]
                        for name in ("A", "B", "C")},
                "similarity": {key: combine([row["similarity"][key] for row in selected if key in row["similarity"]])
                               for key in sorted({key for row in selected for key in row["similarity"]})}}

    return {"directions": {key: {**summarize([direction]), "C_minus_B": paired["directions"][key]}
                           for direction in grouped for key in [direction_name(*direction)]},
            "strata": {key: {**summarize(grid), "C_minus_B": paired["strata"][key]}
                       for key, grid in stratify(grouped).items()},
            "bootstrap_replicates": replicates, "mse_weighting": "equal graph per repeat; equal seed and direction"}


def frozen_features(model, domains, batch_size, device):
    hidden, arrays = {}, {}
    for domain, graphs in domains.items():
        hidden[domain] = []
        features = defaultdict(list)
        for part in batch_slices(len(graphs), batch_size):
            graph = batch_graphs(graphs[part], device)
            states = model.node_representations(graph)
            hidden[domain].extend(states.cpu().split(graph.sizes))
            for name, values in feature_arrays(states, graph.sizes).items():
                features[name].append(values.cpu().numpy())
        arrays.update({f"M{domain}_{name}": np.concatenate(values) for name, values in features.items()})
    return hidden, arrays


@torch.no_grad()
def diagnose(context, sealed_units, stage, device):
    settings, plan = context.config["phase1"], context.plan
    batch_size = plan["graphcpf"]["batch_size"]
    rosters = load_rosters(context.v1.parents[1], plan)
    inputs = GraphInputs(plan)
    domains = {domain: inputs.graphs(ids) for domain, ids in rosters.items()}
    sizes = {domain: graph_sizes(graphs) for domain, graphs in domains.items()}
    masks = fixed_masks(domains, settings["d2_seed_eval"], settings["d2_mask_repeats"], settings["d2_mask_ratio"])
    features, units = {}, []
    energies, shifts = defaultdict(list), defaultdict(list)

    for source in plan["domains"]:
        for seed in plan["seeds"]:
            checkpoint = checkpoint_name(seed, source)
            model, coordinates = load_checkpoint(context, seed, source, device)
            basis = decision_basis(model)
            u_mean, u_max, q = basis
            branch_cosine = node_cosine(u_mean, u_max).item()
            hidden, arrays = frozen_features(model, domains, batch_size, device)
            stream = BytesIO()
            np.savez_compressed(stream, **arrays)
            contents = stream.getvalue()
            digest = sha256(contents).hexdigest()
            filename = f"pooled-seed{seed}-M{source}-{digest}.npz"
            atomic_write(stage / f"M{source}" / filename, contents)
            features[checkpoint] = {"name": filename, "sha256": digest}

            for target in plan["domains"]:
                if source == target:
                    continue
                modules = load_adapters(context, seed, source, target, coordinates, device)
                source_nodes, source_graphs = full_pass(model, modules, coordinates, basis, domains[source],
                                                        hidden[source], batch_size, device)
                target_nodes, target_graphs = full_pass(model, modules, coordinates, basis, domains[target],
                                                        hidden[target], batch_size, device)
                a, b, c = (target_graphs[name]["margin"] for name in ("A", "B", "C"))
                margin_changes = {"abs_B_minus_A": abs(b - a), "abs_C_minus_A": abs(c - a),
                                  "abs_C_minus_B": abs(c - b)}
                for name, values in margin_changes.items():
                    shifts[name].append(values)
                for split, nodes in (("source", source_nodes), ("target", target_nodes)):
                    for key, values in nodes.items():
                        energies[f"{split}.{key}"].append(values)
                d1 = {"rank": q.shape[1], "nullspace_dimension": q.shape[0] - q.shape[1],
                      "random_eta_dec": q.shape[1] / q.shape[0],
                      "branch_cosine": branch_cosine if np.isfinite(branch_cosine) else None,
                      "source_eta_dec": {key: describe(values) for key, values in source_nodes.items()},
                      "target_eta_dec": {key: describe(values) for key, values in target_nodes.items()},
                      "margin_shifts": {key: describe(values) for key, values in margin_changes.items()},
                      "argmax_flips": {key: describe(target_graphs[key]["argmax_flip_fraction"]) for key in ("B", "C")},
                      "parameter_distance": parameter_distance(modules)}
                sealed_logits = v1_logits(context, sealed_units, seed, source, target, rosters[target])
                drift = d3a(sizes[target], source_graphs, target_graphs)
                drift["recomputed_vs_sealed_logit_max_abs"] = {
                    key: float(abs(sealed_logits[key] - target_graphs[key]["logits"]).max())
                    for key in sealed_logits}
                units.append({"seed": seed, "source": source, "target": target, "D1": d1, "D3a": drift,
                              "D2": recovery_diagnostics(model, modules, coordinates, domains[target],
                                                         hidden[target], masks[target], batch_size, device)})
    target_eta = describe(np.concatenate(energies["target.B"] + energies["target.C"]))
    return {"schema": 1, "blind_sha256": context.digest, "config_sha256": context.config_sha256,
            "domains": {f"M{domain}": {"ids": ids.tolist(), **sizes[domain]} for domain, ids in rosters.items()},
            "pooled": features, "units": units,
            "D1": {"eta_dec": target_eta["mean"], "target_BC_eta_dec": target_eta,
                   "eta_by_split_and_method": {key: describe(np.concatenate(values))
                                               for key, values in energies.items()},
                   "margin_shifts": {key: describe(np.concatenate(values)) for key, values in shifts.items()}},
            "D2": aggregate_d2(units, plan["seeds"], settings["bootstrap_replicates"])}


def start_probe_workers(stack, context, stage):
    workers = {}
    for source in context.plan["domains"]:
        (stage / f"M{source}").mkdir(mode=0o700)
        process = stack.enter_context(subprocess.Popen(
            [sys.executable, "-EB", __file__, "--probe-source", str(source), "--stage", str(stage)],
            stdin=subprocess.PIPE))
        workers[source] = process

        def terminate(worker):
            if worker.poll() is None:
                worker.terminate()

        stack.callback(terminate, process)
    return workers


def finish_probes(context, stage, results, workers, report):
    rows = []
    for source, process in workers.items():
        own_stage = stage / f"M{source}"
        records = {checkpoint_name(seed, source): report["pooled"][checkpoint_name(seed, source)]
                   for seed in context.plan["seeds"]}
        process.stdin.write(json_bytes({"pooled": records, "domains": report["domains"]}))
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"D3c source worker M{source} exited with {process.returncode}")
        rows.extend(json.loads(regular_file(own_stage / "d3c.json").read_bytes()))
    rosters = load_rosters(context.v1.parents[1], context.plan)
    validate_probe_rows(context, report["pooled"], rows, rosters)
    for source in workers:
        for seed in context.plan["seeds"]:
            record = report["pooled"][checkpoint_name(seed, source)]
            contents = pooled_bytes(stage / f"M{source}", record, seed, source)
            atomic_write(results / record["name"], contents)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--probe-source", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--stage", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    context = load_plan()
    if args.probe_source is not None:
        payload = sys.stdin.buffer.read()
        if args.stage is None or not payload:
            parser.error("D3c source worker was not released by its coordinator")
        run_probe_worker(context, args.probe_source, args.stage, payload)
        return

    with experiment_lock(context.root) as results:
        path = results / "phase1_readonly.json"
        if path.exists() or path.is_symlink():
            parser.exit(1, "A Phase 1 seal already exists. Use its external SHA-256 to score it.\n")
        with TemporaryDirectory(prefix=".phase1-", dir=results) as directory, ExitStack() as stack:
            stage = Path(directory)
            workers = start_probe_workers(stack, context, stage)
            with TemporaryDirectory(prefix=".runtime-", dir=stage) as runtime:
                isolate(context, Path(runtime), extra_reads=(stage,))
                configure_runtime(runtime)
                _, sealed_units = verify_v1(context)
                configure_torch(args.device)
                report = diagnose(context, sealed_units, stage, args.device)
                report["D3c"] = finish_probes(context, stage, results, workers, report)
                contents = json_bytes(report)
                atomic_write(path, contents)
    print(f"PHASE1 READONLY SEAL {sha256(contents).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
