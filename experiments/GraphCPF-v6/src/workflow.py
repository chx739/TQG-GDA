"""Process boundaries, external receipts and deterministic experiment publication."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import stat
import sys

import numpy as np
from scipy.sparse import csr_matrix
import torch

from assets import (CV_LOCK, EXPERIMENTS, KERNELS, PLAN, POOL, REPO, ROOT, available_assets, data_paths, digest,
                    label_path, plan, probe_read, protected_label_paths, rosters, unit_key, verify_assets)
from graph import Graph, Inputs
from graphcpf_data import EdgeAttributes
from graphcpf_entry import anchored, json_bytes, regular_file
from graphcpf_label_io import read_labels
from graphcpf_protection import allow_reads, check_denied, configure_runtime, runtime_paths
from graphcpf_storage import atomic_write, sync_directory
from graphcpf_train import configure_torch
from network import fuse
from predict import make_source, predict_unit, source_state
from replay import temperature
from gates import admit_review
from preflight import environment, external_directory, gpu_gate, inventory, run_workers
from scoring import render
from transport import BlindLP

WIDTHS = (64, 128)
REPORT_NAMES = ("results_units.json", "results_aggregate.json", "REPORT.md", "diagnostic_manifest.json")
BLIND_REPORTS = ("blind_manifest.json", "diagnostic_summary.json")
SOURCE_TRAINING = "source-training-diagnostics.json"
REGISTERED_RAW_ROOT = Path(plan()["raw"]).resolve()


def bytes_tensor(data):
    stream = BytesIO()
    torch.save(data, stream)
    return stream.getvalue()


def tensor(raw):
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def hashed(raw):
    return sha256(raw).hexdigest()


def load_json(path):
    return json.loads(regular_file(path).read_bytes())


def write_json(path, row, mode=0o600):
    atomic_write(path, json_bytes(row), mode)


def exclusive(path, raw, mode=0o600):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "wb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    sync_directory(path.parent)


def publish_source_barrier(work, receipts, assets, diagnostics, temperature_cards):
    if set(diagnostics) != set(assets):
        raise ValueError("source checkpoint diagnostics are incomplete")
    raw = json_bytes(diagnostics)
    exclusive(work / SOURCE_TRAINING, raw)
    ready = {"assets": assets, "source_training_sha256": hashed(raw),
             "temperature_cards": temperature_cards, "prepared_sha256": digest(receipts / "prepared.json")}
    exclusive(receipts / "source-ready.json", json_bytes(ready))


def source_barrier(raw):
    ready = json.loads(raw)
    sha = ready.get("source_training_sha256", "")
    if (set(ready) != {"assets", "source_training_sha256", "temperature_cards", "prepared_sha256"}
            or not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
        raise ValueError("invalid source barrier fields")
    return ready


def freeze_source_training(work, ready):
    rows = json.loads(anchored(work / SOURCE_TRAINING, ready["source_training_sha256"]))
    if set(rows) != set(ready["assets"]):
        raise ValueError("source checkpoint diagnostics are incomplete")
    return rows


def key_path(seed, source, width):
    return f"source/M{source}/D{width}-seed{seed}.pt"


def blind_path(source, width, name):
    return f"blind/M{source}/D{width}-{name}.json"


def phase_paths(work, source, role):
    return work / role / f"M{source}" / "graphs.pt"


def labels_path(work, source):
    return work / "labels" / f"M{source}.json"


def runtime_files():
    return [*runtime_paths(), *(ROOT / "src").glob("*.py"),
            *(POOL / "src" / (name + ".py") for name in (*KERNELS, "graphcpf_label_io", "graphcpf_storage"))]


def guard(readable, output, denied, *, cuda=False):
    gpu = [p for p in Path("/dev").glob("nvidia*") if p.is_char_device()] if cuda else []
    devices = [*gpu, Path("/dev/null"), Path("/dev/shm")]
    allow_reads([*runtime_files(), *readable], output, devices)
    check_denied(denied)
    probe_read(readable)
    if output:
        configure_runtime(output[0])


def all_labels(config, work):
    historical = [label_path(config)] if config.get("synthetic") else protected_label_paths(config)
    return [*historical, *[labels_path(work, s) for s in config["domains"] if labels_path(work, s).exists()]]


def authorized_labels(config, work):
    path = label_path(config)
    if not config.get("synthetic"):
        return path
    if (not work.is_absolute() or work.resolve(strict=True) != work or work.is_relative_to(REPO)
            or work.is_relative_to(REGISTERED_RAW_ROOT) or path != work / "Mutagenicity_graph_labels.txt"):
        raise PermissionError("synthetic labels must reside in the external work directory")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600):
        raise PermissionError("synthetic labels must be an owned private regular file without hardlinks")
    return path


def temperature_file(receipts, source):
    return receipts / f"temperature-M{source}.json"


def publish_temperatures(config, receipts):
    hashes = {}
    for source in config["domains"]:
        raw = json_bytes({"source": source, "cv_sha256": config["historical_pins"][CV_LOCK],
                          "temperatures": {str(seed): temperature(config, seed, source) for seed in config["seeds"]}})
        exclusive(temperature_file(receipts, source), raw)
        hashes[str(source)] = hashed(raw)
    return hashes


def bound_temperature(config, receipts, source, expected):
    card = json.loads(anchored(temperature_file(receipts, source), expected))
    values = card["temperatures"]
    if (card["source"] != source or card["cv_sha256"] != config["historical_pins"][CV_LOCK]
            or set(values) != {str(seed) for seed in config["seeds"]}
            or any(not np.isfinite(value) or value <= 0 for value in values.values())):
        raise ValueError("invalid source temperature authorization")
    return values


def graph_bytes(graphs, ids, role, domain):
    rows = [{"x": g.x, "edge": g.edge_index, "discrete": g.edge_attr.discrete, "continuous": g.edge_attr.continuous}
            for g in graphs]
    return bytes_tensor({"domain": domain, "role": role, "ids": ids.tolist(), "rows": rows})


def graph_read(blob, ids, role, domain):
    record = tensor(blob)
    if (record["domain"], record["role"], record["ids"]) != (domain, role, ids.tolist()):
        raise ValueError("graph shard identity mismatch")
    return [Graph(row["x"], row["edge"], EdgeAttributes(row["discrete"], row["continuous"]))
            for row in record["rows"]]


def roster(config):
    return {int(k): np.asarray(v, dtype=np.int64) for k, v in config["rosters"].items()} if config.get("synthetic") else rosters(config)


def graph_prepare(config, work, role, source):
    dest = phase_paths(work, source, role).parent
    dest.mkdir(mode=0o700)
    ids = roster(config)[source]
    if config.get("synthetic"):
        allowed = [work / f"fixture-M{source}.pt"]
    else:
        allowed = list(data_paths(config).values())
    guard(allowed, [dest], all_labels(config, work))
    graphs = (graph_read(regular_file(allowed[0]).read_bytes(), ids, "fixture", source) if config.get("synthetic")
              else Inputs(config).graphs(ids))
    atomic_write(dest / "graphs.pt", graph_bytes(graphs, ids, role, source), 0o600)


def graph_prepare_all(config, work, role, launch):
    (work / role).mkdir(mode=0o700)
    for source in config["domains"]:
        launch("_graphs", "--source", str(source), "--role", role)
    result = {}
    for source in config["domains"]:
        path = phase_paths(work, source, role)
        result[str(source)] = digest(path)
    return result


def label_prepare(config, work, receipts, graph_hashes):
    authorized_labels(config, work)
    dct = roster(config)
    files = {}
    for source in dct:
        if digest(phase_paths(work, source, "source_graphs")) != graph_hashes[str(source)]:
            raise ValueError("source graph shard changed before label preparation")
    receipt_path = receipts / "prepared.json"
    if os.path.lexists(receipt_path):
        raise FileExistsError(receipt_path)
    shard_dir = work / "labels"
    shard_dir.mkdir(mode=0o700)
    check_label_directory(shard_dir)
    for source, ids in dct.items():
        denied = np.concatenate([v for d, v in dct.items() if d != source])
        values = read_labels(authorized_labels(config, work), ids, ids, denied, config["graph_count"])
        name = labels_path(work, source)
        write_json(name, {"source": source, "ids": ids.tolist(), "labels": values.tolist()})
        files[str(source)] = {"labels_sha256": digest(name), "graph_sha256": graph_hashes[str(source)]}
    row = {"plan_sha256": digest(work / "plan.json"), "work": str(work), "shards": files}
    exclusive(receipt_path, json_bytes(row))


def check_label_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.geteuid():
        raise PermissionError(f"invalid label shard directory: {path}")


def verify_prepared(work, receipts, config, *, source=None):
    check_label_directory(work / "labels")
    actual = load_json(receipts / "prepared.json")
    if actual["plan_sha256"] != digest(work / "plan.json") or actual["work"] != str(work):
        raise ValueError("preparation receipt does not match this work directory or plan")
    if set(actual["shards"]) != {str(source) for source in config["domains"]}:
        raise ValueError("preparation receipt does not cover all sources")
    for domain in config["domains"] if source is None else (source,):
        record = actual["shards"][str(domain)]
        labels = labels_path(work, domain)
        info = labels.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or
                stat.S_IMODE(info.st_mode) != 0o600 or digest(labels) != record["labels_sha256"]
                or digest(phase_paths(work, domain, "source_graphs")) != record["graph_sha256"]):
            raise PermissionError(f"invalid source shard or mode for M{domain}")
    return actual


def source_inputs(work, receipts, config, source):
    record = verify_prepared(work, receipts, config, source=source)["shards"][str(source)]
    ids = roster(config)[source]
    blob = anchored(phase_paths(work, source, "source_graphs"), record["graph_sha256"])
    graphs = graph_read(blob, ids, "source_graphs", source)
    shard = json.loads(anchored(labels_path(work, source), record["labels_sha256"]))
    if (shard["source"], shard["ids"]) != (source, ids.tolist()):
        raise ValueError("source label shard identity mismatch")
    y = np.asarray(shard["labels"], dtype=np.int64)
    if y.shape != ids.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("invalid source graph labels")
    return ids, graphs, y


def role_worker(config, work, receipts, source, phase, device, workers):
    src_file = phase_paths(work, source, "source_graphs")
    own_label = labels_path(work, source)
    own = work / phase / f"M{source}"
    own.mkdir(mode=0o700)
    allowed = [work / "plan.json", receipts / "prepared.json", src_file, own_label, own]
    deny = [x for x in all_labels(config, work) if x != own_label]
    deny += [phase_paths(work, s, "source_graphs") for s in config["domains"] if s != source]
    if not config.get("synthetic"):
        allowed += available_assets(config, source, blind=phase == "blind")
        allowed += [path for key, path in data_paths(config).items() if key.startswith("data/")]
        deny += [path for key, path in data_paths(config).items() if not key.startswith("data/")]
        deny += [path for s in config["domains"] for path in available_assets(config, s, blind=True, replay=True)
                 if path not in allowed]
        deny += [EXPERIMENTS / name for name in config["historical_pins"] if name.endswith("results_aggregate.json")]
    if phase == "blind":
        allowed += [receipts / "source-ready.json", receipts / "target-graphs.json"]
        deny.append(work / SOURCE_TRAINING)
        if not config.get("synthetic"):
            allowed.append(temperature_file(receipts, source))
            deny.extend(temperature_file(receipts, s) for s in config["domains"] if s != source)
        for s in config["domains"]:
            if s != source:
                allowed.append(phase_paths(work, s, "target_graphs"))
            paths = [work / key_path(seed, s, width) for seed in config["seeds"] for width in WIDTHS]
            (allowed if s == source else deny).extend(paths)
            deny.append(work / "source" / f"M{s}" / "index.json")
    guard(allowed, [own], deny, cuda=device == "cuda")
    configure_torch(device)
    ids, graphs, labels = source_inputs(work, receipts, config, source)
    timings = {}
    source_files = {}
    source_diagnostics = {}
    synthetic = config.get("synthetic", False)
    if phase == "source":
        for width in WIDTHS:
            for seed in config["seeds"]:
                rel = key_path(seed, source, width)
                row, elapsed = make_source(config, width, seed, source, graphs, ids, labels, device, synthetic=synthetic)
                contents = bytes_tensor(row)
                atomic_write(work / rel, contents, 0o600)
                source_files[rel] = hashed(contents)
                source_diagnostics[rel] = row["diagnostics"]
                timings[rel] = elapsed
        write_json(own / "index.json", {"assets": source_files, "diagnostics": source_diagnostics})
    else:
        ready_file = receipts / "source-ready.json"
        raw_ready = regular_file(ready_file).read_bytes()
        barrier = hashed(raw_ready)
        ready = source_barrier(raw_ready)
        if set(ready["assets"]) != {key_path(seed, s, width) for width in WIDTHS for seed in config["seeds"]
                                    for s in config["domains"]} or ready["prepared_sha256"] != digest(receipts / "prepared.json"):
            raise ValueError("blind source barrier is incomplete")
        temperatures = {} if synthetic else bound_temperature(config, receipts, source, ready["temperature_cards"][str(source)])
        dct = roster(config)
        target_hashes = load_json(receipts / "target-graphs.json")
        targets = {target: graph_read(anchored(phase_paths(work, target, "target_graphs"), target_hashes[str(target)]),
                                      dct[target], "target_graphs", target)
                   for target in config["domains"] if target != source}
        probe = own / "write-probe.json"
        write_json(probe, {})
        all_denials = [*deny, own_label, *[path for path in allowed if path.is_file()]]
        with BlindLP(workers, denied=all_denials, writable_probe=probe, phase=phase) as lp:
            for width in WIDTHS:
                for seed in config["seeds"]:
                    rel = key_path(seed, source, width)
                    source_sha = ready["assets"][rel]
                    row = tensor(anchored(work / rel, source_sha))
                    trained = source_state(config, row, width, source, seed, ids, graphs, device)
                    for target, target_graph in targets.items():
                        name = unit_key(seed, source, target)
                        prediction, networks, states, elapsed = predict_unit(
                            config, width, seed, source, target, row, trained, target_graph, ids,
                            dct[target], labels, source_sha, lp, device, barrier=barrier, synthetic=synthetic,
                            frozen_temperature=temperatures.get(str(seed)))
                        dest = work / blind_path(source, width, name)
                        write_json(dest, prediction)
                        write_json(dest.with_suffix(".net"), {key: [serialize_packed(m) for m in pair]
                                                               for key, pair in networks.items()})
                        atomic_write(dest.with_suffix(".pt"), bytes_tensor(states), 0o600)
                        timings[str(dest.name)] = elapsed
        probe.unlink()
    write_json(own / "timings.json", timings)
    print(f"{phase.upper()} M{source} items={len(timings)}", flush=True)


def serialize_packed(matrix):
    return dict(data=matrix.data.tolist(), indices=matrix.indices.tolist(),
                indptr=matrix.indptr.tolist(), shape=list(matrix.shape))


def deserialize_packed(row):
    return csr_matrix((np.asarray(row["data"], dtype=np.float64), row["indices"], row["indptr"]), shape=tuple(row["shape"]))


def unit_paths(config, work):
    for seed in config["seeds"]:
        for source in config["domains"]:
            for target in config["domains"]:
                if source != target:
                    key = unit_key(seed, source, target)
                    yield key, seed, source, target, {w: work / blind_path(source, w, key) for w in WIDTHS}


def check_prediction(row, width, seed, source, target, config, ids, ready, barrier):
    if ((row["width"], row["seed"], row["source"], row["target"]) != (width, seed, source, target)
            or row["source_model_sha256"] != ready["assets"][key_path(seed, source, width)]
            or row["source_ready_sha256"] != barrier or row["ids"] != ids[target].tolist()
            or row["source_ids"] != ids[source].tolist()):
        raise ValueError("blind unit identity or source reference mismatch")
    wanted = set(config["main_models"]) | (set(config["calibrated_models"]) if width == 64 else set())
    if set(row["prob"]) != wanted:
        raise ValueError("blind probability keys mismatch")
    for value in [*row["prob"].values(), row["h"], row["z"]]:
        if (len(value) != len(ids[target]) or not np.isfinite(value).all() or
                np.min(value) < -1e-9 or np.max(value) > 1 + 1e-9):
            raise ValueError("invalid blind probability array")


def cross_width(a, b):
    if ((a["seed"], a["source"], a["target"], a["ids"]) != (b["seed"], b["source"], b["target"], b["ids"])
            or len(set(a["ids"])) != len(a["ids"]) or (a["width"], b["width"]) != (64, 128)):
        raise ValueError("cross-width graph IDs and roles differ")
    return {f"Cross-B{base['width']}-N{network['width']}":
            fuse(np.asarray(base["prob"]["C"]), np.asarray(network["h"]), np.asarray(network["z"])).tolist()
            for base, network in ((a, b), (b, a))}


def bindings(config):
    paths = [PLAN, *(ROOT / "docs").glob("*.md"), *(ROOT / "src").glob("*.py"),
             *(ROOT / "scripts").glob("*.sh"), *(ROOT / "tests").glob("*.py"),
             *(POOL / "src" / (name + ".py") for name in (*KERNELS, "graphcpf_label_io", "graphcpf_storage"))]
    return {str(path.relative_to(REPO)): digest(path) for path in paths}


def aggregate_blind(config, work, receipts, reports):
    ready_file = receipts / "source-ready.json"
    raw_ready = regular_file(ready_file).read_bytes()
    ready = source_barrier(raw_ready)
    paths = [path for _, _, _, _, mapping in unit_paths(config, work)
             for base in mapping.values() for path in (base, base.with_suffix(".net"), base.with_suffix(".pt"))]
    external = [ready_file, receipts / "prepared.json", receipts / "target-graphs.json", work / "plan.json",
                work / SOURCE_TRAINING]
    files = {str(path.relative_to(work)): digest(path) for path in paths}
    blind_hash = hashed(raw_ready)
    ids = roster(config)
    code = bindings(config)
    # This coordinator cannot open graph inputs, source weights, or any label file.
    deny = [*all_labels(config, work),
            *[work / rel for rel in ready["assets"]],
            *[phase_paths(work, s, role) for s in config["domains"] for role in ("source_graphs", "target_graphs")]]
    if not config.get("synthetic"):
        deny += list(data_paths(config).values())
        deny += [path for s in config["domains"] for path in available_assets(config, s, blind=True, replay=True)]
    cross_dir = work / "cross"
    cross_dir.mkdir(mode=0o700)
    guard([*paths, *external, reports, receipts, cross_dir], [reports, receipts, cross_dir], deny)
    source_training = freeze_source_training(work, ready)
    diagnostics = {}
    for name, seed, source, target, mapping in unit_paths(config, work):
        rows = {w: json.loads(anchored(path, files[str(path.relative_to(work))])) for w, path in mapping.items()}
        for w in WIDTHS:
            check_prediction(rows[w], w, seed, source, target, config, ids, ready, blind_hash)
        cross = cross_width(rows[64], rows[128])
        cross_path = cross_dir / f"{name}.json"
        write_json(cross_path, {"inputs": {str(w): files[str(path.relative_to(work))]
                                          for w, path in mapping.items()}, "prob": cross})
        files[str(cross_path.relative_to(work))] = digest(cross_path)
        diagnostics[name] = {str(w): rows[w]["diagnostics"] for w in WIDTHS}
    if len(diagnostics) != 36:
        raise ValueError("blind unit coverage mismatch")
    raw_diagnostic = json_bytes({"units": diagnostics, "source_training": source_training})
    exclusive(reports / "diagnostic_summary.json", raw_diagnostic, 0o644)
    manifest = {"schema": 6, "work": str(work), "plan_sha256": digest(work / "plan.json"),
                "source_barrier": blind_hash, "source_assets": ready["assets"], "files": files,
                "history": config["historical_pins"], "unlabeled": config["pins"], "code": code,
                "environment": environment(config), "target_graphs": load_json(receipts / "target-graphs.json"),
                "prepared_sha256": digest(receipts / "prepared.json"), "diagnostic_sha256": hashed(raw_diagnostic),
                "units": 36, "widths": [64, 128], "predictions": 1692}
    data = json_bytes(manifest)
    exclusive(reports / "blind_manifest.json", data, 0o644)
    blind_sha = hashed(data)
    print(f"BLIND FREEZE {blind_sha}", flush=True)
    exclusive(receipts / "blind.sha256", (blind_sha + "\n").encode())


def verified_blind(config, work, reports, receipts, sha):
    operator = receipts / "operator-blind.sha256"
    info = operator.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600 or
            regular_file(operator).read_text().strip() != sha):
        raise PermissionError("operator must independently record the published blind SHA")
    if regular_file(receipts / "blind.sha256").read_text().strip() != sha:
        raise ValueError("external blind receipt does not match the supplied hash")
    manifest = json.loads(anchored(reports / "blind_manifest.json", sha))
    if (manifest["work"] != str(work) or manifest["code"] != bindings(config)
            or manifest["plan_sha256"] != digest(work / "plan.json") or manifest["history"] != config["historical_pins"]
            or manifest["unlabeled"] != config["pins"] or manifest["predictions"] != 1692):
        raise ValueError("blind manifest identity, code or coverage changed")
    verify_prepared(work, receipts, config)
    anchored(receipts / "prepared.json", manifest["prepared_sha256"])
    diagnostic = json.loads(anchored(reports / "diagnostic_summary.json", manifest["diagnostic_sha256"]))
    ready = source_barrier(anchored(receipts / "source-ready.json", manifest["source_barrier"]))
    if ready["assets"] != manifest["source_assets"]:
        raise ValueError("sealed source barrier mismatch")
    if hashed(json_bytes(diagnostic["source_training"])) != ready["source_training_sha256"]:
        raise ValueError("sealed source training diagnostics mismatch")
    if not config.get("synthetic"):
        if set(ready["temperature_cards"]) != {str(source) for source in config["domains"]}:
            raise ValueError("missing temperature authorization")
        for source in config["domains"]:
            bound_temperature(config, receipts, source, ready["temperature_cards"][str(source)])
    if load_json(receipts / "target-graphs.json") != manifest["target_graphs"]:
        raise ValueError("sealed target graph receipt mismatch")
    for source in config["domains"]:
        anchored(phase_paths(work, source, "target_graphs"), manifest["target_graphs"][str(source)])
    for path, value in ready["assets"].items():
        anchored(work / path, value)
    expected = {str(path.relative_to(work)) for _, _, _, _, paths in unit_paths(config, work)
                for base in paths.values() for path in (base, base.with_suffix(".net"), base.with_suffix(".pt"))}
    expected.update(f"cross/{key}.json" for key, _, _, _, _ in unit_paths(config, work))
    if set(manifest["files"]) != expected:
        raise ValueError("sealed blind artifact coverage mismatch")
    inputs = {key: anchored(work / key, value) for key, value in manifest["files"].items()}
    ids = roster(config)
    payloads, matrices = {}, {}
    for name, seed, source, target, paths in unit_paths(config, work):
        rows = {}
        for width, path in paths.items():
            data = json.loads(inputs[str(path.relative_to(work))])
            check_prediction(data, width, seed, source, target, config, ids, ready, manifest["source_barrier"])
            packed = json.loads(inputs[str(path.with_suffix(".net").relative_to(work))])
            matrices[width, name] = {tag: tuple(map(deserialize_packed, pair)) for tag, pair in packed.items()}
            rows[width] = data
        cross = json.loads(inputs[f"cross/{name}.json"])
        references = {str(w): manifest["files"][str(path.relative_to(work))] for w, path in paths.items()}
        if cross["inputs"] != references:
            raise ValueError("sealed cross-width references mismatch")
        rows[64]["cross"] = cross["prob"]
        if rows[64]["cross"] != cross_width(rows[64], rows[128]):
            raise ValueError("sealed cross-width prediction mismatch")
        payloads[name] = rows
    return payloads, matrices


def score(config, work, reports, receipts, sha, *, verify):
    authorized_labels(config, work)
    payload, networks = verified_blind(config, work, reports, receipts, sha)
    if not config.get("synthetic"):
        verify_assets(config)
    known = None
    if verify:
        known = load_json(receipts / "scored.json")
        if set(known) != set(REPORT_NAMES):
            raise ValueError("invalid scoring receipt")
        for name in REPORT_NAMES:
            anchored(reports / name, known[name])
    elif any((reports / name).exists() for name in REPORT_NAMES) or (receipts / "scored.json").exists():
        raise FileExistsError("score output already exists")
    ids = roster(config)

    def label(domain, incoming):
        wanted = np.asarray(incoming)
        if not np.array_equal(wanted, ids[domain]):
            raise PermissionError("scoring roster differs from the blind seal")
        denied = np.concatenate([v for key, v in ids.items() if key != domain])
        return read_labels(authorized_labels(config, work), wanted, ids[domain], denied, config["graph_count"])

    result = render(config, payload, label, lambda w, n: networks[w, n], sha, synthetic=config.get("synthetic", False))
    if verify:
        for name, data in result.items():
            if known[name] != hashed(data) or anchored(reports / name, known[name]) != data:
                raise ArithmeticError(f"independent score mismatch at {name}")
        print(f"INDEPENDENT VERIFY {sha} units=36 widths=2 rescored=True", flush=True)
    else:
        for name, data in result.items():
            exclusive(reports / name, data, 0o644)
        exclusive(receipts / "scored.json", json_bytes({k: hashed(v) for k, v in result.items()}))
        print(f"SCORED {sha} units=36 widths=2", flush=True)


def release_gate(config, receipts, approved_sha):
    admit_review(config, ROOT / "logs", receipts, approved_sha, bindings(config), inventory())


def dispatch(args):
    work, receipts = args.work, external_directory(args.receipts, empty=False)
    if (not work.is_absolute() or work.resolve(strict=True) != work or work.is_relative_to(receipts)
            or receipts.is_relative_to(work)):
        raise ValueError("work and external receipt directory must be independent absolute paths")
    config = load_json(work / "plan.json")
    synthetic = config.get("synthetic", False)
    if synthetic and work.is_relative_to(REPO):
        raise ValueError("synthetic work must be external")
    reports = work / "reports" if synthetic else ROOT / "reports"
    if not synthetic and config != plan():
        raise ValueError("formal plan differs from the immutable plan")
    authorized_labels(config, work)
    if args.command == "_graphs":
        graph_prepare(config, work, args.role, args.source)
    elif args.command in ("_source", "_blind"):
        role_worker(config, work, receipts, args.source, args.command[1:], args.device, args.workers)
    elif args.command == "prepare-source":
        if not synthetic:
            if not args.released:
                raise PermissionError("formal label access requires explicit user release")
            release_gate(config, receipts, args.approved_sha256)
            admission = load_json(work / "formal-admission.json")
            if (admission != {"receipts": str(receipts), "approved_sha256": args.approved_sha256}
                    or load_json(reports / ".formal-admission") != {"work": str(work), "approved_sha256": args.approved_sha256}
                    or any(os.path.lexists(reports / name) for name in (*BLIND_REPORTS, *REPORT_NAMES))):
                raise PermissionError("formal work was not freshly admitted")
            verify_assets(config)
        label_prepare(config, work, receipts, load_json(receipts / "source-graphs.json"))
    elif args.command == "freeze":
        aggregate_blind(config, work, receipts, reports)
    else:
        if not synthetic:
            if not args.released:
                raise PermissionError("formal label access requires explicit user release")
            release_gate(config, receipts, args.approved_sha256)
        score(config, work, reports, receipts, args.blind_sha256, verify=args.command == "verify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("_graphs", "_source", "_blind", "prepare-source", "freeze", "score", "verify"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--source", type=int)
    parser.add_argument("--role", choices=("source_graphs", "target_graphs"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--blind-sha256")
    parser.add_argument("--released", action="store_true")
    parser.add_argument("--approved-sha256")
    dispatch(parser.parse_args())


if __name__ == "__main__":
    main()
