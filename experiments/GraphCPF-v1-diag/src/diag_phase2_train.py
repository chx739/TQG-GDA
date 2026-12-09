"""Train the preregistered pilot, with one Landlock-isolated worker per source."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

from diag_verify_seal import checked_bytes, isolate, load_plan, verify_v1
from graphcpf_entry import json_bytes, regular_file
from graphcpf_protection import configure_runtime
from graphcpf_storage import atomic_write, checkpoint_name, directions, experiment_lock, sync_directory

from diag_common import load_checkpoint, read_source_shard, validate_logits
from diag_training import train_variant
from diag_replay import E3_THRESHOLD
from graphcpf_data import GraphInputs, load_rosters
from graphcpf_train import configure_torch


def variant_registry(context):
    settings = context.config["phase2_pilot"]
    return {name: (group, spec) for group in ("e1", "e2", "e3")
            for name, spec in settings[f"{group}_variants"].items()}


def e3_trigger(context, phase1_sha256):
    seal = context.root / "results/phase1_readonly.json"
    sealed = json.loads(checked_bytes(seal, phase1_sha256))
    if ((sealed["schema"], sealed["blind_sha256"], sealed["config_sha256"])
            != (1, context.digest, context.config_sha256)):
        raise ValueError("Phase 1 seal context mismatch")
    d1_eta_dec = sealed["D1"]["eta_dec"]
    if type(d1_eta_dec) not in (int, float) or not 0 <= d1_eta_dec <= 1:
        raise ValueError("invalid D1 eta_dec in the Phase 1 readonly seal")
    if context.config["phase2_pilot"]["e3_trigger_eta_dec_threshold"] != E3_THRESHOLD:
        raise ValueError("the registered E3 threshold must equal 0.10")
    return d1_eta_dec < E3_THRESHOLD


def select_variants(context, requested, phase1_sha256):
    registry = variant_registry(context)
    run_e3 = e3_trigger(context, phase1_sha256)
    if requested:
        if len(set(requested)) != len(requested) or set(requested) - set(registry):
            raise ValueError("unknown or duplicate --variants entry")
        if any(registry[name][0] == "e3" for name in requested) and not run_e3:
            raise ValueError("E3 requires verified D1 eta_dec < 0.10")
        return requested
    return [name for name, (group, _) in registry.items() if group != "e3" or run_e3]


def pilot_grid(context):
    return [tuple(pair) for pair in context.config["phase2_pilot"]["pilot_directions"]]


def run_grid(context, full):
    return directions(context.plan) if full else pilot_grid(context)


def phase2_directory(full):
    return "phase2_full" if full else "phase2_pilot"


def authorize_full(context, variants, pilot_digest, confirm_b0):
    if not pilot_digest:
        raise ValueError("full confirmation requires the external pilot SHA-256")
    manifest_path = context.root / "results/phase2_pilot/manifest.json"
    pilot = json.loads(checked_bytes(manifest_path, pilot_digest))
    gate = json.loads(regular_file(context.root / "reports/phase2_full_gate.json").read_bytes())
    if ((gate["pilot_sha256"], gate["blind_sha256"], gate["config_sha256"])
            != (pilot_digest, context.digest, context.config_sha256)):
        raise ValueError("full confirmation gate does not match the scored pilot")
    candidates = set(gate["candidates"])
    if confirm_b0:
        candidates.add("B0_ce_only")
    if set(variants) - (candidates & set(pilot["variants"])):
        raise ValueError("full confirmation variants require a qualifying pilot effect or the explicit B0 gate")


def artifact_name(seed, source, target, variant):
    return f"seed{seed}-M{source}-M{target}-{variant}.json"


def expected_runs(context, variants, full=False):
    return {artifact_name(seed, source, target, name): (seed, source, target, name)
            for source, target in run_grid(context, full) for seed in context.plan["seeds"] for name in variants}


def train_source(context, source, variants, stage, device, full):
    configure_torch(device)
    plan = context.plan
    rosters = load_rosters(context.v1.parents[1], plan)
    labels = read_source_shard(context, source, rosters[source])
    targets = [target for src, target in run_grid(context, full) if src == source]
    inputs = GraphInputs(plan)
    graphs = {domain: inputs.graphs(rosters[domain]) for domain in (source, *targets)}
    registry = variant_registry(context)
    probe_epochs = context.config["phase2_pilot"]["e2_probe_epochs"]
    for seed in plan["seeds"]:
        model, coordinates = load_checkpoint(context, seed, source, device)
        for target in targets:
            for name in variants:
                experiment, spec = registry[name]
                run = train_variant(model, coordinates, graphs[source], labels, graphs[target], plan,
                                    spec, experiment != "e1", probe_epochs if experiment == "e2" else (),
                                    seed, source, target, device)
                record = {"schema": 1, "seed": seed, "source": source, "target": target, "variant": name,
                          "checkpoint_sha256": context.manifest["artifacts"][checkpoint_name(seed, source)],
                          "ids": rosters[target].tolist(), "logits": run.logits,
                          "probes": run.probes, "zero_init_max_abs_error": run.initial_errors, "trace": run.trace}
                filename = artifact_name(seed, source, target, name)
                atomic_write(stage / filename, json_bytes(record))
                scope = "FULL" if full else "PILOT"
                print(f"{scope} M{source}->M{target} seed={seed} {name}", flush=True)


def validate_record(context, record, expected, count, ids):
    seed, source, target, name = expected
    identity = (record["schema"], record["seed"], record["source"], record["target"], record["variant"])
    if (identity != (1, *expected) or record["ids"] != ids.tolist()
            or record["checkpoint_sha256"] != context.manifest["artifacts"][checkpoint_name(seed, source)]):
        raise ValueError(f"pilot prediction identity mismatch for {expected}")
    group, _ = variant_registry(context)[name]
    arms = ("B",) if group == "e1" else ("B", "C")
    expected_epochs = context.config["phase2_pilot"]["e2_probe_epochs"] if group == "e2" else []
    if ([probe["epoch"] for probe in record["probes"]] != expected_epochs
            or any(probe["step_in_epoch"] != 1 or set(probe["arms"]) != set(arms)
                   for probe in record["probes"])):
        raise ValueError(f"pilot gradient probe inventory mismatch for {expected}")
    return validate_logits(record["logits"], count, arms)


def run_worker(context, args):
    if sys.stdin.buffer.read(1) != b"1":
        raise PermissionError("pilot source worker was not released by its coordinator")
    select_variants(context, args.variants, args.phase1_sha256)
    source = args.source_worker
    stage = args.stage.resolve(strict=True)
    if (source not in {s for s, _ in run_grid(context, args.full)}
            or stage.parent != context.root / "results" or not stage.name.startswith(".phase2-")):
        raise ValueError("invalid pilot source worker assignment")
    with TemporaryDirectory(prefix=".worker-", dir=stage) as runtime:
        isolate(context, Path(runtime), source=source)
        configure_runtime(runtime)
        verify_v1(context)
        train_source(context, source, args.variants, stage, args.device, args.full)


def run_blind(context, requested, device, full, phase1_sha256, pilot_sha256, confirm_b0):
    with experiment_lock(context.root) as results:
        variants = select_variants(context, requested, phase1_sha256)
        if full:
            authorize_full(context, variants, pilot_sha256, confirm_b0)
        sealed = results / phase2_directory(full)
        if sealed.exists() or sealed.is_symlink():
            raise FileExistsError(f"A Phase 2 run is already sealed at {sealed}")
        # Keep both names under results so publishing the directory needs no cross-directory rename.
        stage = Path(mkdtemp(prefix=".phase2-", dir=results))
        try:
            with ExitStack() as stack:
                workers = {}
                for source in sorted({s for s, _ in run_grid(context, full)}):
                    command = [sys.executable, "-EB", __file__, "--device", device, "--source-worker", str(source),
                               "--stage", str(stage), "--phase1-sha256", phase1_sha256, "--variants", *variants]
                    if full:
                        command.append("--full")
                    worker = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))
                    workers[source] = worker

                    def terminate(proc):
                        if proc.poll() is None:
                            proc.terminate()

                    stack.callback(terminate, worker)
                with TemporaryDirectory(prefix=".coordinator-", dir=stage) as runtime:
                    isolate(context, Path(runtime), extra_reads=(stage,))
                    configure_runtime(runtime)
                    verify_v1(context)
                    for source, worker in workers.items():
                        worker.stdin.write(b"1")
                        worker.stdin.close()
                        if worker.wait():
                            raise RuntimeError(f"pilot source worker M{source} exited with {worker.returncode}")

                    rosters = load_rosters(context.v1.parents[1], context.plan)
                    inventory = expected_runs(context, variants, full)
                    artifacts = {}
                    for filename, identity in inventory.items():
                        data = regular_file(stage / filename).read_bytes()
                        ids = rosters[identity[2]]
                        validate_record(context, json.loads(data), identity, len(ids), ids)
                        artifacts[filename] = sha256(data).hexdigest()
                    contents = json_bytes({"schema": 1, "blind_sha256": context.digest,
                                           "config_sha256": context.config_sha256, "variants": variants,
                                           "phase1_sha256": phase1_sha256,
                                           "scope": phase2_directory(full), "directions": run_grid(context, full),
                                           "seeds": context.plan["seeds"],
                                           "artifacts": artifacts})
            atomic_write(stage / "manifest.json", contents)
            os.replace(stage, sealed)
            sync_directory(results)
        finally:
            if stage.exists():
                # Landlock allows unlink and directory traversal. The stage holds only our artifacts.
                for path in stage.iterdir():
                    path.unlink()
                stage.rmdir()
    print(f"PHASE2 BLIND FREEZE {sha256(contents).hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--variants", nargs="+", metavar="NAME")
    parser.add_argument("--phase1-sha256", required=True, help="External digest from PHASE1 READONLY SEAL")
    parser.add_argument("--full", action="store_true", help="Confirm selected variants across the full grid")
    parser.add_argument("--pilot-sha256", help="External digest of the scored pilot that qualifies a full run")
    parser.add_argument("--confirm-b0", action="store_true", help="Explicitly confirm B0 versus B_v1 in the full grid")
    parser.add_argument("--source-worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--stage", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    context = load_plan()
    if args.source_worker is not None:
        run_worker(context, args)
    else:
        if args.full and not args.variants:
            parser.error("--full requires explicit --variants")
        if not args.full and (args.confirm_b0 or args.pilot_sha256):
            parser.error("--confirm-b0 and --pilot-sha256 require --full")
        run_blind(context, args.variants, args.device, args.full, args.phase1_sha256,
                  args.pilot_sha256, args.confirm_b0)


if __name__ == "__main__":
    main()
