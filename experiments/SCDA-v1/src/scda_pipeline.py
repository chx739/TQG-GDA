"""Command line entry points for SCDA v1 blind freeze, score and verify."""
from contextlib import contextmanager
import fcntl
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import secrets

import numpy as np
import torch

from scda_blind import baseline, run_blind_unit, train
from scda_data import (
    build_unit, checkpoint_filename, pack_unit, read_domains, read_graphs, source_shard,
    source_shard_path, unpack_unit, validate_split,
)
from scda_entry import code_paths, data_assets, regular_file
from scda_model import extract_frozen, fit_source
from scda_score import aggregate, report, score_unit


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with regular_file(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_verified(path, expected):
    data = regular_file(path).read_bytes()
    if sha(data) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def atomic_write(path, data):
    temp = path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def plan_pins(repo, plan):
    paths = {repo / path: digest for path, digest in plan["pins"].items()}
    if set(paths) != data_assets(repo, plan):
        raise ValueError("plan must pin the complete label-free Mutagenicity asset roster")
    return paths


def check_pins(repo, plan):
    pins = plan_pins(repo, plan)
    for path, expected in pins.items():
        if sha_file(path) != expected:
            raise ValueError(f"data asset SHA-256 mismatch for {path}")
    return pins


def code_hashes(root):
    return {str(path.relative_to(root)): sha_file(path) for path in code_paths(root)}


def load_plan(root):
    plan = json.loads((root / "configs/plan.json").read_bytes())
    if plan["schema"] != 1:
        raise ValueError("unsupported SCDA plan")
    return plan


def units(plan):
    return [(seed, source, target)
            for seed in plan["seeds"] for source, target in itertools.permutations(plan["domains"], 2)]


def unit_filename(identity):
    seed, source, target = identity
    return f"seed{seed}_M{source}_M{target}.pt"


@contextmanager
def run_lock(root, create=False):
    results = root / "results"
    if create:
        results.mkdir(exist_ok=True)
    with (results / ".scda.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def check_absent(root, names):
    if any((root / name).exists() for name in names):
        raise FileExistsError("SCDA sealed artifacts already exist")


def authorized_raw_labels(plan, domains, domain, ids):
    from scda_label_io import read_labels

    path = Path(plan["raw"]) / "Mutagenicity_graph_labels.txt"
    denied = np.concatenate([roster for i, roster in enumerate(domains) if i != domain])
    return read_labels(path, ids, domains[domain], denied, sum(map(len, domains)))


def prepare_source(root, repo, source):
    with run_lock(root, create=True):
        plan = load_plan(root)
        if source not in plan["domains"]:
            raise ValueError("source outside the registered Mutagenicity domains")
        check_absent(root, ("reports/blind_manifest.json", "results/blind"))
        path = source_shard_path(root, source)
        if path.exists():
            raise FileExistsError(f"source shard already exists: M{source}")
        check_pins(repo, plan)
        domains = read_domains(repo, plan)
        ids = domains[source]
        y = authorized_raw_labels(plan, domains, source, ids)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        atomic_write(path, json_bytes({"source": source, "ids": ids.tolist(), "labels": y.tolist()}))
        print(f"SOURCE READY M{source} records={len(y)}", flush=True)


def publish_blind(root, repo):
    # The directory rename publishes the manifest and tensors together. This
    # independently usable root copy can be recovered after an interrupted write.
    content = (root / "results/blind/blind_manifest.json").read_bytes()
    digest = sha(content)
    validate_bundle(root, repo, json.loads(content))
    public = root / "reports/blind_manifest.json"
    if public.exists():
        read_verified(public, digest)
    else:
        public.parent.mkdir(exist_ok=True)
        atomic_write(public, content)
    print(f"BLIND FREEZE {digest}", flush=True)
    return digest


def complete_variance_controls(stage, identities, digests, plan):
    for identity in identities:
        name = unit_filename(identity)
        path = stage / name
        payload = torch.load(io.BytesIO(read_verified(path, digests[name])), weights_only=True)
        methods = payload["blind"]["e3"]
        if "B1_var" in methods:
            continue
        unit = unpack_unit(payload["unit"])
        methods["B1_var"] = (baseline(unit, "fallback", unit.fallback) if unit.fallback
                             else train(unit, "B1_var", plan, identity))
        torch.save(payload, path)
        digests[name] = sha_file(path)


def source_inputs(root, repo, source, code):
    if code_hashes(root) != code:
        raise ValueError("SCDA code changed before source worker startup")
    plan = load_plan(root)
    check_pins(repo, plan)
    domains = read_domains(repo, plan)
    raw, labels = source_shard(source_shard_path(root, source), source, domains[source])
    return plan, domains, sha(raw), labels


def train_source(root, repo, source, stage, device, code):
    plan, domains, shard_hash, labels = source_inputs(root, repo, source, code)
    roster = domains[source]
    graphs, _ = read_graphs(plan, roster)
    stage = stage / f"M{source}"
    checkpoints = {}
    for seed in plan["seeds"]:
        trained = fit_source(graphs, roster, labels, plan["source_train"], seed, device)
        validate_split(plan, source, roster, trained["fit"], trained["val"])
        name = checkpoint_filename(seed, source)
        trained.update(seed=seed, source=source, source_train=plan["source_train"])
        torch.save(trained, stage / name)
        checkpoints[name] = sha_file(stage / name)
        print(f"SOURCE TRAIN M{source} seed={seed} best_epoch={trained['best_epoch']} "
              f"epochs={trained['epochs']} val_nll={trained['val_nll']:.6f} val_acc={trained['val_accuracy']:.6f}",
              flush=True)
    atomic_write(stage / "training.json", json_bytes({"checkpoints": checkpoints, "shard": shard_hash}))


def source_pass(root, repo, source, stage, device, variance_only, code):
    plan, domains, shard_hash, labels = source_inputs(root, repo, source, code)
    stage = stage / f"M{source}"
    receipt_path = stage / "receipt.json"
    identities = [identity for identity in units(plan) if identity[1] == source]
    if variance_only:
        receipt = json.loads(receipt_path.read_bytes())
        if receipt["source_label_shard"] != shard_hash:
            raise ValueError("source label shard changed before variance control")
        complete_variance_controls(stage, identities, receipt["predictions"], plan)
    else:
        training = json.loads((stage / "training.json").read_bytes())
        checkpoints = training["checkpoints"]
        expected = {checkpoint_filename(seed, source) for seed in plan["seeds"]}
        if set(checkpoints) != expected or training["shard"] != shard_hash:
            raise ValueError("incomplete source training or changed source label shard")
        for name, digest in checkpoints.items():
            if sha_file(stage / name) != digest:
                raise ValueError(f"source checkpoint SHA-256 mismatch for {name}")
        # Only the isolated training child constructs source graphs. This
        # later pass can construct target graphs once all source models exist.
        ids = list(range(plan["graph_count"]))
        graphs, sizes = read_graphs(plan, ids)
        ordered_graphs = [graphs[i] for i in ids]
        ordered_sizes = np.array([sizes[i] for i in ids])
        receipt = {"predictions": {}, "source_label_shard": shard_hash, "variance_control_required": False}
        for (seed, _), group in itertools.groupby(identities, key=lambda it: it[:2]):
            ckpt = checkpoint_filename(seed, source)
            state = torch.load(io.BytesIO(read_verified(stage / ckpt, checkpoints[ckpt])),
                               map_location="cpu", weights_only=True)
            if (state["seed"], state["source"], state["source_train"]) != (seed, source, plan["source_train"]):
                raise ValueError(f"checkpoint training identity mismatch for {ckpt}")
            fit, val = (np.array(state[key], dtype=np.int64) for key in ("fit", "val"))
            validate_split(plan, source, domains[source], fit, val)
            h, native, weight, bias = extract_frozen(ordered_graphs, state["state"], plan["source_train"], device)
            extracted = {"fit": fit, "validation": val, "h": h, "sizes": ordered_sizes,
                         "native": native, "weight": weight, "bias": bias,
                         "labels": tuple(np.array([labels[int(i)] for i in role]) for role in (fit, val))}
            for identity in group:
                target = identity[2]
                unit = build_unit(extracted, domains, plan, identity)
                filename = unit_filename(identity)
                result = run_blind_unit(unit, plan, identity)
                receipt["variance_control_required"] |= result["e3"]["B7"]["var_activated"]
                payload = {
                    "identity": identity, "checkpoint": f"checkpoints/{ckpt}",
                    "target_ids": torch.as_tensor(domains[target], dtype=torch.int64),
                    "source_fit_ids": torch.as_tensor(fit, dtype=torch.int64),
                    "source_val_ids": torch.as_tensor(val, dtype=torch.int64),
                    "unit": pack_unit(unit), "blind": result,
                }
                torch.save(payload, stage / filename)
                receipt["predictions"][filename] = sha_file(stage / filename)
                print(f"BLIND UNIT {filename} E0-a={result['e0a']['status']} B7={result['e3']['B7']['status']}",
                      flush=True)
    atomic_write(receipt_path, json_bytes(receipt))


def blind(root, repo, device, runtime_code, stage, advance):
    destination = root / "results/blind"
    check_absent(root, ("reports/diagnostic_manifest.json",))
    if destination.exists():
        return publish_blind(root, repo)
    check_absent(root, ("reports/blind_manifest.json",))
    code = code_hashes(root)
    if code != runtime_code:
        raise ValueError("SCDA code changed before blind generation")
    plan = load_plan(root)
    check_pins(repo, plan)
    partitions = {source: stage / f"M{source}" for source in plan["domains"]}
    all_checkpoints = stage / "checkpoints"
    all_checkpoints.mkdir(mode=0o700)
    digests, checkpoint_digests, source_hashes, receipts = {}, {}, {}, {}
    for source in partitions:
        advance(source, "train")
    for source, partition in partitions.items():
        advance(source, "blind")
        receipts[source] = json.loads((partition / "receipt.json").read_bytes())
    var_control_required = any(r["variance_control_required"] for r in receipts.values())

    for source, partition in partitions.items():
        if var_control_required:
            advance(source, "variance")
        receipt_path = partition / "receipt.json"
        training_path = partition / "training.json"
        receipt = json.loads(receipt_path.read_bytes())
        training = json.loads(training_path.read_bytes())
        expected = {unit_filename(i) for i in units(plan) if i[1] == source}
        expected_checkpoints = {checkpoint_filename(seed, source) for seed in plan["seeds"]}
        if (set(receipt["predictions"]) != expected or set(training["checkpoints"]) != expected_checkpoints
                or receipt["source_label_shard"] != training["shard"]):
            raise ValueError("source worker produced an incomplete or inconsistent artifact roster")
        for asset_map, collected, output_dir in (
            (receipt["predictions"], digests, stage),
            (training["checkpoints"], checkpoint_digests, all_checkpoints),
        ):
            for name, digest in asset_map.items():
                output = partition / name
                atomic_write(output_dir / name, read_verified(output, digest))
                output.unlink()
                collected[name] = digest
        source_hashes[f"M{source}"] = receipt["source_label_shard"]
        receipt_path.unlink()
        training_path.unlink()
        partition.rmdir()
    if code != code_hashes(root):
        raise ValueError("SCDA code changed during blind generation")
    check_pins(repo, plan)
    atomic_write(stage / "blind_manifest.json", json_bytes({
        "schema": 1, "code": code, "data_pins": plan["pins"], "predictions": digests, "device": device,
        "checkpoints": checkpoint_digests, "source_label_shards": source_hashes, "unit_count": len(digests),
        "target_label_budget": 0, "protocol": plan["protocol"], "variance_control_required": var_control_required,
    }))
    stage.replace(destination)
    return publish_blind(root, repo)


def validate_bundle(root, repo, manifest):
    if manifest["schema"] != 1 or manifest["target_label_budget"] != 0:
        raise ValueError("unexpected SCDA blind manifest")
    if manifest["code"] != code_hashes(root):
        raise ValueError("SCDA code SHA-256 mismatch")
    plan = load_plan(root)
    if (manifest["protocol"] != plan["protocol"]
            or set(manifest["source_label_shards"]) != {f"M{s}" for s in plan["domains"]}):
        raise ValueError("incomplete SCDA label and split protocol")
    if manifest["data_pins"] != plan["pins"]:
        raise ValueError("SCDA data pin roster mismatch")
    check_pins(repo, plan)
    directory = root / "results/blind"
    roster = units(plan)
    names = {unit_filename(i) for i in roster}
    checkpoints = {checkpoint_filename(seed, source) for seed in plan["seeds"] for source in plan["domains"]}
    checkpoint_dir = directory / "checkpoints"
    if (set(manifest["predictions"]) != names
            or set(p.name for p in directory.iterdir()) != names | {"blind_manifest.json", "checkpoints"}
            or manifest["unit_count"] != len(roster)):
        raise ValueError("incomplete or extra sealed prediction files")
    if (set(manifest["checkpoints"]) != checkpoints
            or {p.name for p in checkpoint_dir.iterdir()} != checkpoints):
        raise ValueError("incomplete or extra sealed checkpoint files")
    # Verify every generation before opening even the first authorized target record.
    for name, expected in manifest["checkpoints"].items():
        if sha_file(checkpoint_dir / name) != expected:
            raise ValueError(f"blind checkpoint SHA-256 mismatch for {name}")
    for name, expected in manifest["predictions"].items():
        if sha_file(directory / name) != expected:
            raise ValueError(f"blind prediction SHA-256 mismatch for {name}")
    return plan, manifest, read_domains(repo, plan)


def load_sealed(root, repo, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected the external lowercase BLIND FREEZE SHA-256")
    content = read_verified(root / "reports/blind_manifest.json", digest)
    read_verified(root / "results/blind/blind_manifest.json", digest)
    return validate_bundle(root, repo, json.loads(content))


def read_unit(root, plan, manifest, domains, identity):
    name = unit_filename(identity)
    path = root / "results/blind" / name
    payload = torch.load(io.BytesIO(read_verified(path, manifest["predictions"][name])),
                         map_location="cpu", weights_only=True)
    _, source, target = identity
    fit, val, ids = (payload[k].numpy() for k in ("source_fit_ids", "source_val_ids", "target_ids"))
    expected = f"checkpoints/{checkpoint_filename(identity[0], source)}"
    validate_split(plan, source, domains[source], fit, val)
    if (tuple(payload["identity"]) != identity or payload["checkpoint"] != expected
            or not np.array_equal(ids, domains[target])
            or np.isin(ids, np.concatenate((fit, val))).any()):
        raise ValueError(f"unauthorized roster in sealed unit {name}")
    payload["unit"] = unpack_unit(payload["unit"])
    return payload


def score_artifacts(root, plan, manifest, domains, digest):
    rows = []
    label_hashes = {}
    for identity in units(plan):
        payload = read_unit(root, plan, manifest, domains, identity)
        _, _, target = identity
        ids = payload["target_ids"].numpy()
        labels = authorized_raw_labels(plan, domains, target, ids)
        label_hashes[unit_filename(identity)] = sha(json_bytes({"ids": ids.tolist(), "labels": labels.tolist()}))
        rows.append(score_unit(payload, labels, plan))
    result = aggregate(rows, plan, digest)
    artifacts = {"results_aggregate.json": json_bytes(result), "REPORT.md": report(result).encode()}
    artifacts["diagnostic_manifest.json"] = json_bytes({
        "schema": 1, "blind_sha256": digest,
        "authorized_target_label_hashes": label_hashes,
        "artifacts": {path: sha(content) for path, content in artifacts.items()},
        "diagnostic_roles": {
            unit_filename((r["seed"], r["source"], r["target"])): {
                role: {"n": len(r[role]), "ids_sha256": sha(json_bytes(r[role]))}
                for role in ("diag_fit_ids", "diag_eval_ids")
            } for r in rows
        },
    })
    return artifacts


def score_or_verify(root, repo, digest, verify=False):
    with run_lock(root):
        plan, manifest, domains = load_sealed(root, repo, digest)
        published = {}
        if verify:
            path = root / "reports/diagnostic_manifest.json"
            published[path.name] = path.read_bytes()
            diagnostic = json.loads(published[path.name])
            if (diagnostic["schema"] != 1 or diagnostic["blind_sha256"] != digest
                    or set(diagnostic["artifacts"]) != {"results_aggregate.json", "REPORT.md"}):
                raise ValueError("diagnostic manifest does not match this blind seal")
            for name, expected in diagnostic["artifacts"].items():
                published[name] = read_verified(root / "reports" / name, expected)
        else:
            check_absent(root, ("reports/diagnostic_manifest.json",))
        artifacts = score_artifacts(root, plan, manifest, domains, digest)
        if verify:
            if artifacts != published:
                raise ValueError("independent rescore disagrees with published artifacts")
            print(f"INDEPENDENT VERIFY {digest} units={manifest['unit_count']} rescored=True", flush=True)
        else:
            (root / "reports").mkdir(exist_ok=True)
            for name, content in artifacts.items():
                atomic_write(root / "reports" / name, content)
            print(f"SCORED {digest} units={manifest['unit_count']}", flush=True)


def run(root, args, runtime_code, work=None):
    repo = root.parents[1]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(args.stage != "train-source")
    if args.stage == "prepare-source":
        prepare_source(root, repo, args.source)
    elif args.stage == "blind":
        blind(root, repo, args.device, runtime_code, *work)
    elif args.stage == "train-source":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in the isolated source trainer")
        train_source(root, repo, args.source, args.stage_dir, args.device, runtime_code)
    elif args.stage == "blind-source":
        torch.set_float32_matmul_precision("highest")
        source_pass(root, repo, args.source, args.stage_dir, args.device, args.variance_only, runtime_code)
    else:
        score_or_verify(root, repo, args.blind_sha256, args.stage == "verify")
