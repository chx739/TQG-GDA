"""Phase barriers, per-source Landlock access, and independent publication."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from graphcpf_assets import torch_bytes, torch_read
from graphcpf_context import freeze_graphs
from graphcpf_data import EdgeAttributes, Graph, GraphInputs, load_rosters
from graphcpf_entry import SHA256, anchored, code_bytes, data_assets, hash_bytes, json_bytes, raw_asset, regular_file
from graphcpf_protection import allow_reads, check_denied, configure_runtime, runtime_paths
from graphcpf_storage import atomic_write, directions, unit_name, verify_pins
from graphcpf_train import Conditioner, Coordinates, Pool, configure_torch
from pool_adapt import ADAPTERS, cavity, moments_match, moments_source
from pool_heads import FULL_HEADS, GRID, TEMPERATURE_COMBOS, TEMPERATURE_KEY, UPSTREAM, select_local
from pool_history import inventory
from pool_preflight import check_gpu, check_labels
from pool_stages import (adapt_combos, checkpoint_names, combo_key, cv_grid, cv_temperature, edge_sizes,
                         fit_checkpoints, infer_checkpoint, load_u0, stage1b, u0_path)

PHASES = ("half", "temperature", "checkpoints", "blind", "moments")
SCORE_OUTPUTS = {"REPORT.md", "diagnostic_summary.json", "results_aggregate.json"}
DIAGNOSTIC_MANIFEST = "diagnostic_manifest.json"


def public(work, source):
    return work / "summary" / f"M{source}"


def owned(work, source):
    return work / "private" / f"M{source}"


def payload(work, source):
    return work / "payload" / f"M{source}"


def graph_path(work, domain, target=False):
    return work / ("target_graphs" if target else "source_graphs") / f"M{domain}.pt"


def labels_path(work, source):
    return work / "source_labels" / f"M{source}.json"


def asset_repo(root, plan):
    return Path(plan["fixture"]) if plan.get("synthetic") else root.parents[1]


def source_roster(root, plan, source):
    path = data_assets(asset_repo(root, plan), plan)[f"data/idx_Mutagenicity_{source}.npy"]
    from io import BytesIO
    return np.load(BytesIO(anchored(path, plan["pins"][f"data/idx_Mutagenicity_{source}.npy"])), allow_pickle=False)


def code_hashes(root):
    return {key: hash_bytes(value) for key, value in code_bytes(root).items()}


def asset_digests(plan, work):
    rows = json.loads((work / "prepared.json").read_bytes())
    if rows["pins"] != plan["pins"] or rows["synthetic"] != bool(plan.get("synthetic")):
        raise ValueError("prepared graph metadata differs from plan")
    return rows


def graph_bytes(domain, ids, graphs):
    return torch_bytes({"source": domain, "ids": torch.from_numpy(ids), "rows":
                        [(g.x, g.edge_index, g.edge_attr.discrete, g.edge_attr.continuous) for g in graphs]})


def read_graphs(path, digest, domain, ids):
    row = torch_read(anchored(path, digest))
    if row["source"] != domain or not np.array_equal(row["ids"].numpy(), ids) or len(row["rows"]) != len(ids):
        raise ValueError(f"graph shard ownership mismatch: {path}")
    return [Graph(x, edges, EdgeAttributes(discrete, continuous)) for x, edges, discrete, continuous in row["rows"]]


def history_meta(root, plan):
    if plan.get("synthetic"):
        return {"files": {}, "coordinates": {}}
    declared = inventory(root.parent, plan, verify=False)
    denied = check_labels(root, plan)
    allow_reads([*runtime_paths(), *data_assets(asset_repo(root, plan), plan).values(),
                 *(root.parent / p for p in declared["files"])], [], [Path("/dev/null")])
    check_denied(denied)
    verify_pins(root, plan, repo=asset_repo(root, plan))
    return inventory(root.parent, plan)


def prepare_graphs(root, plan, args):
    work = args.work
    file = work / "prepared.json"
    if file.exists():
        raise FileExistsError(file)
    dirs = ["source_graphs", "target_graphs", "source_labels", "summary", "private", "payload"]
    for subdir in dirs:
        (work / subdir).mkdir(mode=0o700)
    for source in plan["domains"]:
        for folder in (public, owned, payload):
            folder(work, source).mkdir(mode=0o700)
    assets = data_assets(asset_repo(root, plan), plan)
    deny = check_labels(root, plan)
    allow_reads([*runtime_paths(), *assets.values(), work], [work], [Path("/dev/null")])
    # Only the freshly created run workspace is writable here.
    check_denied(deny)
    verify_pins(root, plan, repo=asset_repo(root, plan))
    rosters = load_rosters(asset_repo(root, plan), plan)
    inputs = GraphInputs(plan)
    hashes = {}
    for source, ids in rosters.items():
        data = graph_bytes(source, ids, inputs.graphs(ids))
        hashes[str(source)] = hash_bytes(data)
        atomic_write(graph_path(work, source), data, mode=0o600)
    atomic_write(file, json_bytes({"pins": plan["pins"], "hashes": hashes, "synthetic": bool(plan.get("synthetic"))}))


def prepare_source(root, plan, args):
    from graphcpf_label_io import read_labels

    roster = {d: source_roster(root, plan, d) for d in plan["domains"]}
    ids = roster[args.source]
    denied = np.concatenate([a for d, a in roster.items() if d != args.source])
    path = labels_path(args.work, args.source)
    index_paths = [p for k, p in data_assets(asset_repo(root, plan), plan).items() if k.endswith(".npy")]
    allow_reads([*runtime_paths(), *index_paths, raw_asset(plan, "graph_labels")],
                [path.parent], [Path("/dev/null")])
    check_denied([labels_path(args.work, d) for d in roster if d != args.source and labels_path(args.work, d).exists()])
    y = read_labels(raw_asset(plan, "graph_labels"), ids, ids, denied, plan["graph_count"])
    if path.exists():
        raise FileExistsError(path)
    data = json_bytes({"source": args.source, "ids": ids.tolist(), "labels": y.tolist()})
    atomic_write(path, data, mode=0o600)
    print(f"SOURCE READY M{args.source} graphs={len(ids)}", file=sys.stderr, flush=True)
    return {"source": args.source, "sha256": hash_bytes(data)}


def load_labels(path, src, ids, digest):
    data = anchored(path, digest)
    row = json.loads(data)
    y = np.asarray(row["labels"])
    if row["source"] != src or row["ids"] != ids.tolist() or y.shape != ids.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("source label shard ownership mismatch")
    return y


def prepared_bindings(plan, args):
    digest = read_receipt(args, "prepared.sha256")
    data = anchored(args.receipt_dir / "prepared_sources.json", digest)
    row = json.loads(data)
    shards = row["source_labels"]
    if (data != json_bytes(row) or row["schema"] != 1 or row["assets"] != asset_digests(plan, args.work)
            or row["effective_plan_sha256"] != hash_bytes(json_bytes(plan))
            or set(shards) != {str(s) for s in plan["domains"]}
            or any(not isinstance(value, str) or not SHA256.fullmatch(value) for value in shards.values())):
        raise ValueError("invalid prepared source bindings")
    return row, digest


def prepare_targets(root, plan, args, checkpoints):
    work = args.work
    prepared, prepare_digest = prepared_bindings(plan, args)
    locked = json.loads(anchored(lock_file(root, args), read_receipt(args, "stage1a.sha256")))
    if locked["prepared_sha256"] != prepare_digest or locked["graph_pins"] != prepared["assets"]:
        raise ValueError("target preparation requires the matching Stage 1A lock")
    if set(checkpoints) != {str(s) for s in plan["domains"]}:
        raise ValueError("target preparation requires all source checkpoints")
    graph_hashes = prepared["assets"]["hashes"]
    names = checkpoint_names(plan, args.synthetic)
    states = {}
    for source in plan["domains"]:
        files = checkpoints[str(source)]
        reuse = locked["sources"][str(source)]["u1_checkpoints"]
        if set(files) != names or any(files[name] != digest for name, digest in reuse.items()):
            raise ValueError(f"target preparation requires the locked checkpoint inventory: M{source}")
        states.update({owned(work, source) / name: digest for name, digest in files.items()})
    for path in states:
        regular_file(path)
    destination = work / "target_graphs"
    if any(graph_path(work, d, True).exists() for d in plan["domains"]):
        raise FileExistsError("target graphs already present")
    pins = data_assets(asset_repo(root, plan), plan)
    denied = [*check_labels(root, plan), *(labels_path(work, d) for d in plan["domains"]),
              *(graph_path(work, d) for d in plan["domains"])]
    allow_reads([*runtime_paths(), *pins.values(), *states], [destination], [Path("/dev/null")])
    check_denied([p for p in denied if p.exists()])
    for path, digest in states.items():
        anchored(path, digest)
    verify_pins(root, plan, repo=asset_repo(root, plan))
    inputs = GraphInputs(plan)
    for domain in plan["domains"]:
        ids = source_roster(root, plan, domain)
        data = graph_bytes(domain, ids, inputs.graphs(ids))
        if hash_bytes(data) != graph_hashes[str(domain)]:
            raise ValueError(f"target graph preparation differs from pinned source graph: M{domain}")
        atomic_write(graph_path(work, domain, True), data, mode=0o600)
    print(f"TARGET GRAPHS READY domains={len(plan['domains'])} source_checkpoints={len(states)}", flush=True)


def verify_moments(root, plan, spec, source, graphs, device, private):
    result = {}
    paths = spec["expected"]["artifacts"]
    local = tuple(spec["decision"]["local"])
    for seed in plan["seeds"]:
        for u in UPSTREAM:
            if u == "U0":
                if spec["synthetic"]:
                    # The fixture also stores U0 for the label-denied verifier.
                    name = f"full-{u}-seed{seed}.pt"
                    row = torch_read(anchored(private / name, paths[name]))
                    model = infer_checkpoint(plan, u, seed, source, row, device)
                else:
                    model = load_u0(root, plan, spec, source, seed, device, None, None)
            else:
                name = f"full-{u}-seed{seed}.pt"
                model = infer_checkpoint(plan, u, seed, source, torch_read(anchored(private / name, paths[name])), device)
            frozen = {d: freeze_graphs(model, g, 64, device) for d, g in graphs.items()}
            for upstream, r in adapt_combos(local):
                if upstream != u:
                    continue
                name = f"ref-{u}-{r}-seed{seed}.pt"
                row = torch_read(anchored(private / name, paths[name]))
                if row["key"] != (u, r, source, seed):
                    raise ValueError("reference identity mismatch")
                coords = Coordinates.restore({"replacement": row["coordinates"]["replacement"],
                                              "mu2": row["coordinates"]["mu"], "sigma2": row["coordinates"]["sigma"]})
                psi = Conditioner(plan["settings"]).to(device)
                psi.load_state_dict(row["psi"], strict=True)
                psi.eval().requires_grad_(False)
                pools = {d: Pool(cavity(model, f, coords, device), np.zeros(len(f)), device)
                         for d, f in frozen.items()}
                src = moments_source(pools[source], psi)
                for d, pool in pools.items():
                    if d == source:
                        continue
                    _, fits = moments_match(pool, psi, src, plan["numerics"])
                    result[f"{u}-{r}-seed{seed}-M{d}"] = fits[3] if fits is not None else None
    if result != spec["expected"]["moment_diagnostics"]:
        raise ValueError(f"independent V4 moment diagnostics differ for M{source}")
    return {"source": source, "moments": result}


def worker(root, plan, args, spec):
    work, source, phase = args.work, args.source, args.phase
    if spec["source"] != source or spec["phase"] != phase or spec["synthetic"] != args.synthetic:
        raise ValueError("source-specific worker specification mismatch")
    assigned = str(0 if args.serial else source) if args.device == "cuda" else ""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != assigned:
        raise ValueError("GPU assignment mismatch")
    label_sha256 = None
    if phase != "moments":
        prepared, _ = prepared_bindings(plan, args)
        label_sha256 = prepared["source_labels"][str(source)]
        holding = spec["decision"]["label_sha256"] if phase in ("checkpoints", "blind") else spec["label_sha256"]
        if holding != label_sha256:
            raise ValueError(f"source label binding differs from preparation receipt: M{source}")
    paths = data_assets(asset_repo(root, plan), plan)
    graph = graph_path(work, source)
    own_label = labels_path(work, source)
    own, out, summary = owned(work, source), payload(work, source), public(work, source)
    domains = plan["domains"] if phase in ("blind", "moments") else [source]
    targets = [graph_path(work, d, True) for d in domains if d != source]
    digest = spec["graphs"]
    read = [*runtime_paths(), *(root / "src").glob("*.py"), own, summary, graph, *targets,
            *(paths[f"data/idx_Mutagenicity_{d}.npy"] for d in domains)]
    if phase != "moments":
        read.append(own_label)
    if phase != "half" and not args.synthetic:
        read.extend(u0_path(root, source, seed) for seed in plan["seeds"])
    if phase == "blind" and not args.synthetic:
        read.extend(root.parent / location for per_seed in spec["historical_means"].values()
                    for location, _ in per_seed.values())
    devices = [p for p in Path("/dev").glob("nvidia*") if p.is_char_device()] if args.device == "cuda" else []
    writable = [summary] if phase == "moments" else [own, summary]
    if phase == "blind":
        writable.append(out)
    if Path("/dev/shm").exists():
        devices.append(Path("/dev/shm"))
    allow_reads(read, writable, [*devices, Path("/dev/null")])
    trials = [*check_labels(root, plan), *paths.values()]
    trials = [p for p in trials if p not in read and p.exists()]
    # Physical probes cover foreign private graph/label shards and all public
    # target graph shards before Stage 1B.
    trials.extend(graph_path(work, d) for d in plan["domains"] if d != source)
    trials.extend(p for d in plan["domains"] if (p := graph_path(work, d, True)) not in targets and p.exists())
    trials.extend(labels_path(work, d) for d in plan["domains"] if d != source or phase == "moments")
    trials.extend(public(work, d) / "half.json" for d in plan["domains"] if d != source and
                  (public(work, d) / "half.json").is_file())
    check_denied(trials)
    check_denied([graph, *targets, *(p for p in trials if p.suffix in (".json", ".pt"))], os.O_WRONLY)
    configure_runtime(own if phase != "moments" else summary)
    configure_torch(args.device)
    print(f"ISOLATED {phase} M{source} device={assigned or 'cpu'} denials={len(trials)}", flush=True)
    rosters = {d: source_roster(root, plan, d) for d in domains}
    graphs = {d: read_graphs(graph_path(work, d, d != source), digest[str(d)], d, ids)
              for d, ids in rosters.items()}
    if phase == "moments":
        result = verify_moments(root, plan, spec, source, graphs, args.device, own)
    else:
        labels = load_labels(own_label, source, rosters[source], label_sha256)
        if phase == "half":
            result = cv_grid(plan, source, rosters[source], graphs[source], labels, args.device)
            result["label_sha256"] = label_sha256
        elif phase == "temperature":
            result = cv_temperature(root, plan, spec, source, graphs[source], labels, args.device, own)
        elif phase == "checkpoints":
            result = fit_checkpoints(root, plan, spec, source, graphs[source], labels, args.device, own)
        else:
            result = stage1b(root, plan, spec, source, rosters, graphs, labels, args.device, own, out)
    atomic_write(summary / f"{phase}.json", json_bytes(result))


def entry_path(root):
    return root / "src/graphcpf_entry.py"


def argv(root, args, command):
    return [sys.executable, "-sB", str(entry_path(root)), command, "--work", str(args.work),
            "--receipt-dir", str(args.receipt_dir), "--device", args.device,
            *(["--synthetic"] if args.synthetic else ["--approved"]),
            *(["--serial"] if args.serial else [])]


def group(root, plan, args, phase, specs):
    before = monotonic()
    processes = []
    try:
        for source in plan["domains"]:
            gpu = str(0 if args.serial else source) if args.device == "cuda" else ""
            command = [*argv(root, args, "_source_worker"), "--source", str(source), "--phase", phase]
            child = subprocess.Popen(command, stdin=subprocess.PIPE, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
            processes.append(child)
            child.stdin.write(json_bytes(specs[source]))
            child.stdin.close()
            if args.serial and child.wait():
                raise RuntimeError(f"{phase} M{source} failed")
        for child in processes:
            if child.wait():
                raise RuntimeError(f"{phase} source worker exited {child.returncode}")
    finally:
        for child in processes:
            if child.poll() is None:
                child.terminate()
                child.wait()
    print(f"STAGE {phase} wall_seconds={monotonic() - before:.3f}", flush=True)
    result = {s: json.loads((public(args.work, s) / f"{phase}.json").read_bytes()) for s in plan["domains"]}
    if any(row["source"] != source for source, row in result.items()):
        raise ValueError(f"cross-source summary in {phase}")
    return result


def lock_file(root, args):
    return (args.work if args.synthetic else root) / "reports/stage1a/cv_lock.json"


def blind_file(root, args):
    return (args.work if args.synthetic else root) / "reports/stage1b/blind_manifest.json"


def receipt(args, name, blob):
    path = args.receipt_dir / name
    digest = hash_bytes(blob)
    if path.exists():
        raise FileExistsError(path)
    atomic_write(path, (digest + "\n").encode())
    return digest


def read_receipt(args, name):
    return regular_file(args.receipt_dir / name).read_text().strip()


def coordinator(root, plan, args):
    work = args.work
    history = json.loads((work / "history_files.json").read_bytes())
    prepared, prepare_digest = prepared_bindings(plan, args)
    assets = prepared["assets"]
    if any(path.exists() for path in (lock_file(root, args), blind_file(root, args),
                                      args.receipt_dir / "stage1a.sha256", args.receipt_dir / "blind.sha256")):
        raise FileExistsError("run already has a Stage 1A or blind seal")
    code = code_hashes(root)
    # Start each execution request through a pre-opened broker. Coordinator
    # cannot open a source/target graph, history, private checkpoint, label, or
    # even the unit payload independently of that broker.
    message_fd = sys.stdin.fileno()
    reply_fd = sys.stdout.fileno()
    request_io = os.fdopen(os.dup(reply_fd), "wb", buffering=0)
    response_io = os.fdopen(os.dup(message_fd), "rb")
    publication = [lock_file(root, args).parent, blind_file(root, args).parent, args.receipt_dir]
    allow_reads([*runtime_paths(), work / "summary", *publication], publication, [Path("/dev/null")])
    probes = [p for p in [*check_labels(root, plan), work / "history_files.json", work / "prepared.json",
                         *data_assets(asset_repo(root, plan), plan).values(),
                         *(root.parent / p for p in history["files"]),
                         *(graph_path(work, d, as_target) for d in plan["domains"] for as_target in (False, True)),
                         *(labels_path(work, d) for d in plan["domains"])] if p.exists()]
    check_denied(probes)
    print(f"COORDINATOR ISOLATED denials={len(probes)}", file=sys.stderr, flush=True)

    def request(phase, specs):
        request_io.write(json_bytes({"phase": phase, "specs": specs}))
        response = json.loads(response_io.readline())
        result = {}
        for d, digest in response.items():
            result[int(d)] = json.loads(anchored(public(work, int(d)) / f"{phase}.json", digest))
        return result

    base = {}
    for s in plan["domains"]:
        u0, old = {}, {}
        if not args.synthetic:
            for seed in plan["seeds"]:
                name = u0_path(root, s, seed).relative_to(root.parent)
                u0[str(seed)] = history["files"][str(name)]
                old[str(seed)] = {}
                for tgt in plan["domains"]:
                    if tgt != s:
                        location = f"GraphCPF-v2/results/blind/{unit_name(seed, s, tgt)}"
                        old[str(seed)][str(tgt)] = [location, history["files"][location]]
        base[s] = {"source": s, "synthetic": args.synthetic, "graphs": {str(s): assets["hashes"][str(s)]},
                   "u0": u0}
        # Historic mean predictions are only sent to the Stage 1B group.
        base[s]["_historic_means"] = old

    def phase_spec(phase, source, **updates):
        row = {k: v for k, v in base[source].items() if not k.startswith("_")}
        if phase in ("blind", "moments"):
            row["graphs"] = assets["hashes"]
        if phase == "blind":
            row["historical_means"] = base[source]["_historic_means"]
        return {"phase": phase, **row, **updates}

    labels = prepared["source_labels"]
    halves = request("half", {s: phase_spec("half", s, label_sha256=labels[str(s)]) for s in plan["domains"]})
    if sum(row["fits"] for row in halves.values()) != 32 * len(plan["seeds"]):
        raise ValueError("half-fit barrier incomplete")
    if any(halves[s]["label_sha256"] != labels[str(s)] for s in plan["domains"]):
        raise ValueError("half-fit label bindings differ from preparation receipt")
    temp = request("temperature", {s: phase_spec("temperature", s, label_sha256=labels[str(s)])
                                   for s in plan["domains"]})
    if sum(row["fold_fits"] for row in temp.values()) != 40 * len(plan["seeds"]):
        raise ValueError("temperature-fit barrier incomplete")
    decisions = {s: {**halves[s], **temp[s]} for s in plan["domains"]}
    grid = {key: np.mean([row["grid"][combo_key(key)] for row in halves.values()], axis=0).tolist()
            for key in GRID}
    lock = {"schema": 1, "sources": decisions, "global_development_only": select_local(grid),
            "plans": code, "effective_plan_sha256": hash_bytes(json_bytes(plan)),
            "graph_pins": assets, "prepared_sha256": prepare_digest,
            "history_files_sha256": hash_bytes(json_bytes(history))}
    b = json_bytes(lock)
    atomic_write(lock_file(root, args), b)
    lock_digest = receipt(args, "stage1a.sha256", b)
    print(f"STAGE1A LOCK {lock_digest}", file=sys.stderr, flush=True)
    verified = json.loads(anchored(lock_file(root, args), read_receipt(args, "stage1a.sha256")))
    def handoff(s):
        src = verified["sources"][str(s)]
        return {key: src[key] for key in ("source", "local", "temperatures", "u1_checkpoints", "label_sha256")}
    checkpoints = request("checkpoints", {s: phase_spec("checkpoints", s, decision=handoff(s)) for s in plan["domains"]})
    request_io.write(json_bytes({"phase": "targets",
                                 "checkpoints": {s: row["artifacts"] for s, row in checkpoints.items()}}))
    if json.loads(response_io.readline()) != {"targets_ready": True}:
        raise ValueError("target-graph preparation barrier incomplete")
    check_denied([graph_path(work, d, True) for d in plan["domains"]])
    blind = request("blind", {s: phase_spec("blind", s, decision=handoff(s),
                                            checkpoints=checkpoints[s]["artifacts"]) for s in plan["domains"]})
    moment = request("moments", {s: phase_spec("moments", s, decision=handoff(s), expected=blind[s])
                                 for s in plan["domains"]})
    units = {name: digest for row in blind.values() for name, digest in row["units"].items()}
    if set(units) != {unit_name(seed, s, t) for s, t in directions(plan) for seed in plan["seeds"]}:
        raise ValueError("blind units are incomplete")
    for s in plan["domains"]:
        if moment[s]["moments"] != blind[s]["moment_diagnostics"]:
            raise ValueError("moment verification barrier incomplete")
    artifact_hashes = {f"private/M{s}/{name}": digest for s, row in blind.items()
                       for name, digest in row["artifacts"].items()}
    manifest = {"schema": 1, "stage1a_sha256": lock_digest, "code": code, "assets": assets,
                "effective_plan_sha256": lock["effective_plan_sha256"], "prepared_sha256": prepare_digest,
                "history_files_sha256": hash_bytes(json_bytes(history)), "units": units,
                "source_artifacts": artifact_hashes, "moment_verification": moment}
    b = json_bytes(manifest)
    atomic_write(blind_file(root, args), b)
    digest = receipt(args, "blind.sha256", b)
    print(f"BLIND FREEZE {digest}", file=sys.stderr, flush=True)


def run_blind(root, plan, args):
    if args.device == "cuda":
        check_gpu()
    params = [*argv(root, args, "_coordinator")]
    with subprocess.Popen(params, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for line in proc.stdout:
                msg = json.loads(line)
                phase = msg["phase"]
                if phase == "targets":
                    subprocess.run(argv(root, args, "_prepare_targets"), input=json_bytes(msg["checkpoints"]), check=True)
                    proc.stdin.write(json_bytes({"targets_ready": True}))
                    proc.stdin.flush()
                    continue
                if phase not in PHASES:
                    raise ValueError(f"unknown run phase: {phase}")
                specs = {int(s): row for s, row in msg["specs"].items()}
                # The broker never receives graphs, labels, held-out predictions,
                # or global selection notes. It only starts registered jobs.
                group(root, plan, args, phase, specs)
                digests = {s: hash_bytes((public(args.work, s) / f"{phase}.json").read_bytes())
                           for s in plan["domains"]}
                proc.stdin.write(json_bytes(digests))
                proc.stdin.flush()
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise RuntimeError(f"coordinator exited {proc.returncode}")


def prepare(root, plan, args):
    args.work.mkdir(mode=0o700, parents=True, exist_ok=False)
    args.receipt_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    for path in (lock_file(root, args), blind_file(root, args)):
        path.parent.mkdir(parents=True, exist_ok=False)
    # Each source preparer returns the hash of the authorized bytes over a
    # private pipe. The supervisor never derives it from the on-disk shard.
    data = subprocess.check_output(argv(root, args, "_inventory"))
    atomic_write(args.work / "history_files.json", data)
    subprocess.run(argv(root, args, "_prepare_graphs"), check=True)
    bindings = {}
    for source in plan["domains"]:
        row = json.loads(subprocess.check_output([*argv(root, args, "_prepare_source"), "--source", str(source)]))
        if row["source"] != source or not SHA256.fullmatch(row["sha256"]):
            raise ValueError("source preparer returned an invalid binding")
        bindings[str(source)] = row["sha256"]
    data = json_bytes({"schema": 1, "assets": asset_digests(plan, args.work), "source_labels": bindings,
                       "effective_plan_sha256": hash_bytes(json_bytes(plan))})
    atomic_write(args.receipt_dir / "prepared_sources.json", data, mode=0o600)
    digest = receipt(args, "prepared.sha256", data)
    print(f"PREPARED SOURCES {digest}", flush=True)


def check_score_outputs(folder, command, blind_digest, lock_digest, n_units):
    manifest_path = folder / DIAGNOSTIC_MANIFEST
    if command == "score":
        for name in sorted(SCORE_OUTPUTS | {DIAGNOSTIC_MANIFEST}):
            path = folder / name
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"score output already published: {path}")
        return
    data = regular_file(manifest_path).read_bytes()
    row = json.loads(data)
    if (data != json_bytes(row) or set(row) != {"blind_sha256", "stage1a_sha256", "units", "outputs"}
            or row["blind_sha256"] != blind_digest or row["stage1a_sha256"] != lock_digest
            or type(row["units"]) is not int or row["units"] != n_units or set(row["outputs"]) != SCORE_OUTPUTS):
        raise ValueError("scored diagnostic manifest binding mismatch")
    for name, digest in sorted(row["outputs"].items()):
        anchored(folder / name, digest)


def score_or_verify(root, plan, args):
    from graphcpf_label_io import read_labels
    from pool_score import compute

    work = args.work
    blind_digest = read_receipt(args, "blind.sha256")
    lock_digest = read_receipt(args, "stage1a.sha256")
    if args.blind_sha256 != blind_digest or args.stage1a_sha256 != lock_digest:
        raise ValueError("external receipt digest mismatch")
    manifest = json.loads(anchored(blind_file(root, args), blind_digest))
    lock = json.loads(anchored(lock_file(root, args), lock_digest))
    prepared, prepare_digest = prepared_bindings(plan, args)
    if (manifest["stage1a_sha256"] != lock_digest or manifest["code"] != code_hashes(root)
            or lock["plans"] != manifest["code"] or lock["graph_pins"] != manifest["assets"]
            or lock["effective_plan_sha256"] != manifest["effective_plan_sha256"]
            or manifest["effective_plan_sha256"] != hash_bytes(json_bytes(plan))
            or lock["prepared_sha256"] != prepare_digest or manifest["prepared_sha256"] != prepare_digest
            or lock["history_files_sha256"] != manifest["history_files_sha256"]):
        raise ValueError("Stage 1A and blind artifact bindings mismatch")
    inventory_bytes = subprocess.check_output(argv(root, args, "_inventory"))
    if hash_bytes(inventory_bytes) != manifest["history_files_sha256"]:
        raise ValueError("historical inventory differs from blind seal")
    verify_pins(root, plan, repo=asset_repo(root, plan))
    rosters = load_rosters(asset_repo(root, plan), plan)
    assets = prepared["assets"]
    if manifest["assets"] != assets:
        raise ValueError("prepared asset hashes differ from blind seal")
    for source in plan["domains"]:
        key = str(source)
        expected_label = prepared["source_labels"][key]
        if lock["sources"][key]["label_sha256"] != expected_label:
            raise ValueError(f"source label digest differs from Stage 1A lock: M{source}")
        anchored(labels_path(work, source), expected_label)
    # Check payloads, trained states, both graph copies, and their inventories
    # before the scoring process opens any graph class labels.
    expected_artifacts = set()
    for s in plan["domains"]:
        choices = adapt_combos(lock["sources"][str(s)]["local"])
        prefix = f"private/M{s}/"
        expected_artifacts.update(prefix + name for name in checkpoint_names(plan, args.synthetic))
        for seed in plan["seeds"]:
            for u, r in choices:
                expected_artifacts.add(f"{prefix}ref-{u}-{r}-seed{seed}.pt")
                for t in plan["domains"]:
                    if t != s:
                        expected_artifacts.add(f"{prefix}adapt-{u}-{r}-seed{seed}-M{t}.pt")
    if set(manifest["source_artifacts"]) != expected_artifacts:
        raise ValueError("sealed source state inventory mismatch")
    for path, digest in manifest["source_artifacts"].items():
        anchored(work / path, digest)
    real_graphs = GraphInputs(plan)
    expected_edges = {}
    for d, ids in rosters.items():
        for target in (True, False):
            anchored(graph_path(work, d, target), assets["hashes"][str(d)])
        expected_edges[d] = edge_sizes(real_graphs.graphs(ids)).tolist()
    expected = {(unit_name(seed, s, t), s, t, seed) for s, t in directions(plan) for seed in plan["seeds"]}
    if set(manifest["units"]) != {r[0] for r in expected}:
        raise ValueError("sealed payload inventory mismatch")
    units = {}
    for name, s, t, seed in sorted(expected):
        row = json.loads(anchored(payload(work, s) / name, manifest["units"][name]))
        decision = lock["sources"][str(s)]
        if (row["source"], row["target"], row["seed"], row["ids"], row["edge_counts"]) != (
                s, t, seed, rosters[t].tolist(), expected_edges[t]):
            raise ValueError(f"blind payload identity mismatch: {name}")
        if set(row["grid"]) != {combo_key((u, r)) for u in UPSTREAM for r in FULL_HEADS}:
            raise ValueError(f"blind grid inventory mismatch: {name}")
        combos = adapt_combos(decision["local"])
        if set(row["adaptation"]) != {combo_key(pair) for pair in combos}:
            raise ValueError(f"adaptation inventory mismatch: {name}")
        for pair in combos:
            key = combo_key(pair)
            arms = {*ADAPTERS, *([TEMPERATURE_KEY] if pair in TEMPERATURE_COMBOS else [])}
            if set(row["adaptation"][key]) != arms:
                raise ValueError(f"adaptation arms mismatch: {name} {key}")
        for m in [*row["grid"].values(), *row["historical"].values(),
                  *(v for arms in row["adaptation"].values() for v in arms.values())]:
            if np.asarray(m).shape != rosters[t].shape or not np.isfinite(m).all():
                raise ValueError(f"invalid blind margins: {name}")
        for checkpoint, digest in decision["u1_checkpoints"].items():
            if manifest["source_artifacts"][f"private/M{s}/{checkpoint}"] != digest:
                raise ValueError("cross-stage U1 checkpoint changed")
        units[name] = row
    folder = blind_file(root, args).parent
    check_score_outputs(folder, args.command, blind_digest, lock_digest, len(units))
    labels = {}
    for target, ids in rosters.items():
        excluded = np.concatenate([other for d, other in rosters.items() if d != target])
        labels[target] = read_labels(raw_asset(plan, "graph_labels"), ids, ids, excluded, plan["graph_count"])
    files = compute(plan, units, labels, lock, blind_digest, lock_digest)
    if set(files) != SCORE_OUTPUTS:
        raise ValueError("unexpected scoring output inventory")
    files[DIAGNOSTIC_MANIFEST] = json_bytes({"blind_sha256": blind_digest, "stage1a_sha256": lock_digest,
                       "units": len(units), "outputs": {key: hash_bytes(value) for key, value in files.items()}})
    if args.command == "score":
        check_score_outputs(folder, args.command, blind_digest, lock_digest, len(units))
    for name, content in files.items():
        path = folder / name
        if args.command == "verify":
            if regular_file(path).read_bytes() != content:
                raise ValueError(f"published score does not match independent rescore: {name}")
        else:
            atomic_write(path, content)
    if args.command == "verify":
        print(f"INDEPENDENT VERIFY stage1b {blind_digest} units={len(units)} rescored=True", flush=True)
    else:
        print(f"SCORED stage1b {blind_digest} units={len(units)}", flush=True)
