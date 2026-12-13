"""Concurrent unlabeled graph and synthetic-label runtime gate."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from assets import PLAN, ROOT, REPO, available_assets, data_paths, plan, protected_label_paths, rosters, unit_key, verify_assets
from diagnostics import stats
from gates import lp_deadline_evidence, runtime_projection
from graph import Inputs
from graphcpf_context import freeze_graphs
from graphcpf_train import configure_torch
from network import candidates
from predict import make_source, measure, predict_unit, source_state
from preflight import environment, gpu_gate, inventory, run_workers
from relation import Relation, features, relation_inputs
from training import make_pool
from transport import BlindLP, Transport, edge_scale, pair_key
from worker_env import worker_environment
from workflow import (WIDTHS, blind_path, bound_temperature, bytes_tensor, digest, exclusive,
                      graph_bytes, guard, json_bytes, key_path, label_prepare, load_json,
                      phase_paths, publish_source_barrier, publish_temperatures, serialize_packed, temperature_file,
                      tensor, write_json)
from graphcpf_storage import atomic_write

MAX_EDGES = (32, 64, 128, 256, 512, 1024, np.inf)


def synth_labels(ids):
    return np.random.default_rng(81011).permutation(len(ids)) % 2


def real_graphs(config, ids, keep):
    inputs = Inputs(config)
    return {s: inputs.graphs(ids[s]) for s in keep}


def source_benchmark(config, work, source):
    directory = work / f"M{source}"
    directory.mkdir(mode=0o700)
    allowed = [*data_paths(config).values(), *available_assets(config, source, blind=False), directory]
    guard(allowed, [directory], protected_label_paths(config), cuda=True)
    configure_torch("cuda")
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    ids = rosters(config)
    graphs = real_graphs(config, ids, [source])[source]
    timings = {}
    for width in WIDTHS:
        row, duration = make_source(config, width, 0, source, graphs, ids[source], synth_labels(ids[source]), "cuda")
        (directory / f"D{width}.pt").write_bytes(bytes_tensor(row))
        timings[str(width)] = duration
    measurements = {"widths": timings, "wall_seconds": monotonic() - start,
                    "cpu_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "gpu_peak_bytes": torch.cuda.max_memory_allocated()}
    write_json(directory / "source_benchmark.json", measurements)
    print(f"BENCHMARK SYNTHETIC SOURCE M{source} seconds={measurements['wall_seconds']:.3f}", flush=True)


def bench_geometry(config, ids_s, ids_t, graphs_s, graphs_t, cache_s, cache_t, b_can, width, lp):
    def fixed_head(pairs):
        head = Relation(width, 81011).to("cuda").eval().requires_grad_(False)
        return [features(head, relation_inputs(g, cache, b_can.psi, config["transport"], "cuda"), ids)
                for (g, cache, ids) in pairs]

    src, dst = fixed_head(((graphs_s, cache_s, ids_s), (graphs_t, cache_t, ids_t)))
    geometries, _ = candidates(ids_s, ids_t, src[0], dst[0])
    keys = [key for g in geometries for key in g.keys()]
    kind = {}
    for g in geometries:
        for name, rows, other in (("TS", g.ts, ids_s), ("TT", g.tt, ids_t)):
            for i, j, _ in rows:
                kind[pair_key(int(ids_t[i]), int(other[j]))] = name
    graph_edges = {**src[1], **dst[1]}
    scale = edge_scale(src[1])
    began = monotonic()
    solved, durations = lp.solve((width, "benchmark", int(ids_s[0]), scale), keys, graph_edges, scale)
    seconds = monotonic() - began
    detail = {}
    for key in sorted(solved):
        size = max(len(graph_edges[g]) for g in key)
        bucket = next(i for i in MAX_EDGES if size <= i)
        detail.setdefault(f"{kind[key]}/{bucket}", []).append(durations[key])
    return {"keys": len(keys), "deduplicated": len(solved), "hits": len(keys)-len(solved),
            "hit_rate": 1-len(solved)/len(keys), "wall_seconds": seconds, "throughput": len(solved) / seconds,
            "timings": {k: stats(v) for k, v in detail.items()}, "solver_failures": 0,
            "lp_gap_max": max(v.gap for v in solved.values()),
            "lp_violation_max": max(v.violation for v in solved.values())}


class DenseTimingSupport:
    """Exercise the full blind path with positive support on every candidate.

    This synthetic support times the diagnostics and six solves. The separate
    random-geometry probe measures the exact LP work used in the projection.
    """

    def solve(self, namespace, keys, graphs, scale):
        quality = Transport(1., 1., 1., 0., 0.)
        return {pair_key(*key): quality for key in keys}, {}


def save_unit(dest, prediction, networks, states):
    write_json(dest, prediction)
    write_json(dest.with_suffix(".net"), {key: [serialize_packed(m) for m in pair]
                                          for key, pair in networks.items()})
    atomic_write(dest.with_suffix(".pt"), bytes_tensor(states), 0o600)


def blind_benchmark(config, work, source):
    directory = work / f"M{source}"
    card_dir = work / "temperature_cards"
    card = temperature_file(card_dir, source)
    bound = work / f"temperature-pin-M{source}.json"
    allowed = [*data_paths(config).values(), *available_assets(config, source, blind=True), directory,
               card, bound]
    denials = [*protected_label_paths(config),
               *[path for s in config["domains"] for path in available_assets(config, s, blind=True, replay=True)
                 if path not in allowed],
               *[temperature_file(card_dir, s) for s in config["domains"] if s != source]]
    guard(allowed, [directory], denials, cuda=True)
    configure_torch("cuda")
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    ids = rosters(config)
    graphs = real_graphs(config, ids, config["domains"])
    labels = synth_labels(ids[source])
    temperatures = bound_temperature(config, card_dir, source, load_json(bound)["sha256"])
    timing, lp_rows = {}, {}
    removed_probe_time = 0.
    probe = directory / "source_benchmark.json"
    with BlindLP(config["hardware"]["lp_workers_per_source"], denied=[*denials, *data_paths(config).values(),
                     *available_assets(config, source, blind=True), card, *[directory / f"D{w}.pt" for w in WIDTHS]],
                 writable_probe=probe, phase="blind") as lp:
        for width in WIDTHS:
            cfg = timing[str(width)] = {}
            model_path = directory / f"D{width}.pt"
            row = tensor(model_path.read_bytes())
            loaded = measure(cfg, "restore_source", "cuda",
                             lambda: source_state(config, row, width, source, 0, ids[source], graphs[source], "cuda"))
            model, _, _, b_can, _, coords, head = loaded[:7]
            bench_start = monotonic()
            frozen_s = freeze_graphs(model, graphs[source], 64, "cuda")
            _, cache_s = make_pool(model, graphs[source], frozen_s, coords, head, "cuda")
            removed_probe_time += monotonic() - bench_start
            for target in config["domains"]:
                if target == source:
                    continue
                step = cfg[f"M{target}"] = {}
                real_unit = measure(step, "complete_non_lp_unit", "cuda", lambda: predict_unit(
                    config, width, 0, source, target, row, loaded, graphs[target], ids[source], ids[target],
                    labels, digest(model_path), DenseTimingSupport(), "cuda", barrier="benchmark-only",
                    frozen_temperature=temperatures["0"]))
                prediction, networks, states, durations = real_unit
                step.update({f"inner_{name}": seconds for name, seconds in durations.items()})
                dest = directory / f"D{width}-M{target}.json"
                measure(step, "atomic_serialization", "cuda", lambda: save_unit(dest, prediction, networks, states))
                bench_start = monotonic()
                take = np.argsort(ids[target])[:config["benchmark"]["max_target"]]
                subset = [graphs[target][i] for i in take]
                subset_frozen = freeze_graphs(model, subset, 64, "cuda")
                _, cache = make_pool(model, subset, subset_frozen, coords, head, "cuda")
                lp_rows[f"D{width}/M{target}"] = bench_geometry(
                    config, ids[source], ids[target][take], graphs[source], subset, cache_s, cache, b_can, width, lp)
                lp_rows[f"D{width}/M{target}"].update(
                    full_target_max_edges=max(g.edge_index.shape[1] // 2 for g in graphs[target]),
                    probe_target_max_edges=max(g.edge_index.shape[1] // 2 for g in subset))
                step["lp_probe_all"] = monotonic() - bench_start
                removed_probe_time += step["lp_probe_all"]
    wall = monotonic() - start
    result = {"timing": timing, "lp": lp_rows, "wall_seconds": wall,
              "complete_non_lp_seconds": wall - removed_probe_time,
              "cpu_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "lp_child_cpu_peak_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
              "gpu_peak_bytes": torch.cuda.max_memory_allocated()}
    write_json(directory / "blind_benchmark.json", result)
    print(f"BENCHMARK UNLABELED BLIND M{source} seconds={wall:.3f}", flush=True)


def prepare_serial_fixture(config, bench):
    """Create full-size label-free graph shards and benchmark-only labels."""
    directory = bench / "serial"
    receipts = bench / "serial-receipts"
    for path in (directory, receipts):
        path.mkdir(mode=0o700)
    permitted = [*data_paths(config).values(), directory, receipts]
    guard(permitted, [directory, receipts], protected_label_paths(config))
    ids = rosters(config)
    fixture = {**config, "synthetic": True, "raw": str(directory),
               "rosters": {str(k): v.tolist() for k, v in ids.items()}}
    write_json(directory / "plan.json", fixture)
    (directory / "reports").mkdir(mode=0o700)
    values = np.empty(config["graph_count"], dtype=np.int64)
    for graph_ids in ids.values():
        values[graph_ids] = synth_labels(graph_ids)
    exclusive(directory / "Mutagenicity_graph_labels.txt", "".join(f"{v}\n" for v in values).encode())
    measured = {}
    for role in ("source_graphs", "target_graphs"):
        start = monotonic()
        graphs = real_graphs(config, ids, ids)
        digests = {}
        for source in ids:
            dest = phase_paths(directory, source, role)
            dest.parent.mkdir(mode=0o700, parents=True)
            atomic_write(dest, graph_bytes(graphs[source], ids[source], role, source), 0o600)
            digests[str(source)] = digest(dest)
        measured[role] = monotonic() - start
        exclusive(receipts / ("source-graphs.json" if role == "source_graphs" else "target-graphs.json"),
                  json_bytes(digests))
    start = monotonic()
    label_prepare(fixture, directory, receipts, load_json(receipts / "source-graphs.json"))
    measured["synthetic_label_preparation"] = monotonic() - start
    write_json(directory / "preparation_times.json", measured)


def serial_benchmark(config, bench, engine):
    directory, receipts = bench / "serial", bench / "serial-receipts"
    args = [sys.executable, "-sB", str(engine)]
    env = worker_environment(CUDA_VISIBLE_DEVICES="")
    start = monotonic()
    subprocess.run([*args, "_serial_benchmark", "--output", str(bench)], env=env, check=True)
    measured = load_json(directory / "preparation_times.json")
    measured["preparation_process_overhead"] = max(0., monotonic() - start - sum(measured.values()))
    fixture = load_json(directory / "plan.json")
    assets, diagnostics = {}, {}
    start = monotonic()
    for source in config["domains"]:
        for width in WIDTHS:
            sample = bench / f"M{source}" / f"D{width}.pt"
            binary = sample.read_bytes()
            training = tensor(binary)["diagnostics"]
            for seed in config["seeds"]:
                rel = key_path(seed, source, width)
                model = directory / rel
                model.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                atomic_write(model, binary, 0o600)
                assets[rel] = digest(model)
                diagnostics[rel] = training
    publish_source_barrier(directory, receipts, assets, diagnostics, {})
    measured["source_barrier_serial"] = monotonic() - start
    barrier = digest(receipts / "source-ready.json")
    # Expand seed 0 fixtures at the actual data and artifact sizes. The source,
    # LP and GPU extrapolations are independently measured, not taken from these copies.
    for source in config["domains"]:
        for target in config["domains"]:
            if target == source:
                continue
            for width in WIDTHS:
                sample = bench / f"M{source}" / f"D{width}-M{target}.json"
                prediction = load_json(sample)
                network_blob, state_blob = sample.with_suffix(".net").read_bytes(), sample.with_suffix(".pt").read_bytes()
                for seed in config["seeds"]:
                    name = unit_key(seed, source, target)
                    dest = directory / blind_path(source, width, name)
                    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    prediction.update(seed=seed, source_ready_sha256=barrier,
                                      source_model_sha256=assets[key_path(seed, source, width)])
                    write_json(dest, prediction)
                    atomic_write(dest.with_suffix(".net"), network_blob, 0o600)
                    atomic_write(dest.with_suffix(".pt"), state_blob, 0o600)
    common = ["--work", str(directory), "--receipts", str(receipts), "--device", "cpu"]
    for command in ("freeze", "score", "verify"):
        more = [] if command == "freeze" else ["--blind-sha256", sha]
        start = monotonic()
        subprocess.run([*args, command, *common, *more], env=env, check=True)
        measured[command] = monotonic() - start
        if command == "freeze":
            sha = (receipts / "blind.sha256").read_text().strip()
            exclusive(receipts / "operator-blind.sha256", (sha + "\n").encode())
    start = monotonic()
    for _ in range(3):
        verify_assets(config)
    measured["formal_archive_validation"] = monotonic() - start
    return measured


def run():
    if Path.cwd() != REPO:
        raise ValueError("benchmark must start in the repository root")
    config = plan()
    before = inventory()
    env = environment(config)
    script = ROOT / "src/worker_entry.py"
    totals = []
    with TemporaryDirectory(prefix="graphcpf-v6-benchmark-", dir="/tmp") as folder:
        directory = Path(folder)
        cards = directory / "temperature_cards"
        cards.mkdir(mode=0o700)
        for source, sha in publish_temperatures(config, cards).items():
            write_json(directory / f"temperature-pin-M{source}.json", {"sha256": sha})
        for worker in ("_source_benchmark", "_blind_benchmark"):
            gpu_gate(config)
            start = monotonic()
            run_workers(script, worker, config, directory)
            totals.append(monotonic() - start)
        source, blind = ([load_json(directory / f"M{domain}" / f"{phase}_benchmark.json")
                          for domain in config["domains"]] for phase in ("source", "blind"))
        serial = serial_benchmark(config, directory, script)
    deadlines = lp_deadline_evidence(config, blind)
    estimates, phases = runtime_projection(config, source, blind, totals, serial, deadlines["projections"])
    bound = phases["upper_seconds"]
    warning = config["benchmark"]["runtime_planning_warning_seconds"]
    passed = deadlines["pass"]
    report = {"run_id": os.environ.get("GRAPHCPF_V6_GATE_RUN"), "plan_sha256": digest(PLAN),
              "runtime_planning_warning_seconds": warning, "exceeds_runtime_planning_warning": bound > warning,
              "lp_deadlines": deadlines, "candidate_cap": config["benchmark"]["maximum_pairs"],
              "seed": config["benchmark"]["seed"], "synthetic_training_labels": True,
              "phase_wall_seconds": totals, "serial_seconds": serial, "phase_projection": phases,
              "source": source, "blind": blind, "upper_bound_by_source": estimates,
              "worst_source": phases["blind_max_domain"], "conservative_seconds": bound, "pass": passed,
              "environment": env, "projection_limits": ["first 64 target IDs, fixed random relation projection",
               "sample-derived P90 and concurrent throughput with full candidate cap; empirical projection",
               "per-direction squared target edge-count inflation for shapes above the probe maximum",
               "full-size dense candidate support for non-LP timing; synthetic score and verify"] }
    exclusive(ROOT / "logs/benchmark.json", json_bytes(report), 0o644)
    if bound > warning:
        print(f"BENCHMARK PLANNING WARNING conservative_seconds={bound:.3f} warning_seconds={warning}", flush=True)
    unit = deadlines["projections"][deadlines["worst_unit"]]["upper_with_margin_seconds"]
    batch = deadlines["projections"][deadlines["worst_batch"]]["batch_with_margin_seconds"]
    print(f"BENCHMARK LP DEADLINES worst_unit={deadlines['worst_unit']} seconds={unit:.3f} "
          f"timeout={deadlines['unit_timeout_seconds']} worst_batch={deadlines['worst_batch']} "
          f"seconds={batch:.3f} timeout={deadlines['response_timeout_seconds']}", flush=True)
    if not passed:
        raise RuntimeError("measured LP projection does not fit the finite unit or IPC response deadline")
    if before != inventory() or any((ROOT / "results").iterdir()):
        raise RuntimeError("final inventory differs from the baseline")
    print(f"BENCHMARK PASS conservative_seconds={bound:.3f} worst_source=M{phases['blind_max_domain']}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "_source_benchmark", "_blind_benchmark", "_serial_benchmark"))
    parser.add_argument("--source", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "benchmark":
        run()
    elif args.mode == "_serial_benchmark":
        prepare_serial_fixture(plan(), args.output)
    else:
        {"_source_benchmark": source_benchmark, "_blind_benchmark": blind_benchmark}[args.mode](
            plan(), args.output, args.source)


if __name__ == "__main__":
    main()
