"""NCI1 and PROTEINS V14. The parent schedules isolated jobs and retains commitments."""

import argparse
import io
import json
import multiprocessing as mp
import os
import pickle
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Direct script entry avoids collisions with third-party datasets packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data_ext as data
from data_ext import CFG, ID, IDX, PLAN, ROOT, checked, publish, require, sha
from src import score14 as score
from src import v14_core as core
from src.landlock14 import restrict_self
from src.score14 import dump

LABEL = None  # Bound only by formal actions or a private synthetic fixture.
# score14.gates uses literal M direction keys. Keep these internal until serialization.
score.PLAN = PLAN
for name in ("focus", "hard"):
    key = next(k for k in score.GROUP if k.startswith(name + "_"))
    score.GROUP[key] = [(int(d[1]), int(d[-1])) for d in PLAN[name + "_directions"]]


def dataset_reports(*args):
    files = score.reports(*args)
    files["REPORT.md"] = files["REPORT.md"].replace(b"Mutagenicity", ID.encode())
    names = {}
    for k in score.GROUP:
        if k.startswith(("focus_", "hard_")):
            names[k] = k.split("_")[0] + "_" + ID
        else:
            names[k] = k.replace("_M", "_" + ID[0])
    agg = json.loads(files["results_aggregate.json"])
    for section in ("arms", "comparisons"):
        for row in agg[section].values():
            for metric in score.MET:
                row[metric] = {names[k]: v for k, v in row[metric].items()}
    files["results_aggregate.json"] = dump(dict(agg, dataset=ID))
    return files


TRACKS = tuple(CFG["tracks"])
OUTPUTS = CFG["outputs_per_unit"]
GRID = {
    r["id"]: {k: r[k] for k in ("source_s0", "target_tau", "ridge_w", "w_max")}
    for r in CFG["hyperparam_search"]["grid"]
}
SENTINEL = ROOT / "README.md"
TAILS = ("_Vlow", "_Vhigh")
LOCK = data.REG / "snapshot.sha256"
PIN_PATHS = {k: data.REPO / k for k in PLAN["pins"]}


def snapshot():
    paths = {**PIN_PATHS, f"datasets/{ID}/plan.json": data.REG / "plan.json"}
    return {k: sha(p.read_bytes()) for k, p in paths.items()}


def gpu(gpu_index=None):
    idx = "0" if gpu_index is None else str(gpu_index)

    def query(q):
        return subprocess.check_output(
            ["nvidia-smi", "-i", idx, "--query-" + q, "--format=csv,noheader,nounits"],
            text=True,
        ).strip()

    info = query("gpu=name,pci.bus_id,uuid,memory.total,memory.used,utilization.gpu")
    tasks = query("compute-apps=pid")
    print(f"gpu[{idx}]", info, "compute", tasks or "idle", flush=True)
    name, pci, uuid, total, used, util = info.split(", ")
    h = CFG["hardware_budget"]
    if gpu_index is None:
        id_ok = (name, pci, uuid, int(total)) == tuple(
            h["gpu_" + k] for k in ("model", "pci_bus_id", "uuid", "memory_total_mib")
        )
    else:
        id_ok = (name, int(total)) == (h["gpu_model"], h["gpu_memory_total_mib"])
    require(
        id_ok and not tasks and int(used) < 512 and int(util) == 0,
        "GPU identity or load",
    )
    return uuid


def guard(role, read, write=(), deny=()):
    # deny contains the complete, already published inventory for this stage.
    # The role receives only the explicit read set, never the receipt root.
    restricted = sorted(set(deny).difference(read))
    restrict_self(list(read), write, [SENTINEL, *restricted], role)


def prepare_graphs(track, folder, previous=()):
    guard(
        "prepare-graphs",
        IDX + data.raw_paths(track),
        [folder] if folder else [],
        list(previous)
        + ([LABEL] if folder else []),
    )
    split = data.cache(track, folder)
    if folder:
        return split, {p: sha(p.read_bytes()) for p in folder.glob("*.npz")}


def labels(ids):
    with LABEL.open("rb", buffering=0) as f:
        width = os.fstat(f.fileno()).st_size // sum(PLAN["domain_counts"])
        require(
            width in (2, 3)
            and width * sum(PLAN["domain_counts"]) == os.fstat(f.fileno()).st_size,
            "label format",
        )
        vals = []
        for i in ids:
            raw = os.pread(f.fileno(), width, int(i) * width)
            require(
                len(raw) == width and raw[1:] in (b"\n", b"\r\n")
                and raw[:1].decode() in PLAN["class_mapping"],
                "label record",
            )
            vals.append(PLAN["class_mapping"][raw[:1].decode()])
    return np.array(vals, dtype=np.int64)


def prepare_source(s, parts, folder, receipt, deny):
    guard("prepare-source", [*IDX, LABEL], [folder, receipt], deny)
    require(np.array_equal(data.indices()[s], parts[""]), "source id")
    y = labels(parts[""])
    lookup = dict(zip(parts[""], y))
    hashes = {}
    records = {}
    for suffix, ids in parts.items():
        path = folder / f"labels_s{s}{suffix}.npy"
        b = io.BytesIO()
        np.save(b, np.array([lookup[i] for i in ids], dtype=np.int64))
        hashes[path] = publish(path, b.getvalue())
        records[path.name] = dict(ids=ids, sha256=hashes[path])
    path = receipt / "prepare.json"
    hashes[path] = publish(path, dump(records))
    return hashes


def load_cache(p, h):
    with np.load(io.BytesIO(checked(p, h)), allow_pickle=True) as z:
        return dict(z)


def freeze(x, y):
    from host_ext import logistic

    models = core.pca(x["C"]), core.pca(x["D"])
    ps = core.project(models, x["C"], x["D"], x["m"])
    state = dict(
        pca=models, single=len(np.unique(y)) < 2, rank=np.linalg.matrix_rank(ps)
    )
    for name, fields in [("layout", ("A1", "A2")), ("desc", ("C", "D"))]:
        ws, maps = core.fit_measure(ps, tuple(x[k] for k in fields), y)
        state[name] = (maps, core.calibrate(ps, ws, y))
        if name == "layout":
            state["lr"] = logistic(ws, y)
    return state


def view(st, x):
    pt = core.project(st["pca"], x["C"], x["D"], x["m"])

    def probe(name, a, b):
        maps, cal = st[name]
        return pt, core.transform(maps, (x[a], x[b])), cal

    return probe("layout", "A1", "A2"), probe("desc", "C", "D")


def seeds(track, s, i, j, inner):
    if inner:
        return np.random.SeedSequence(
            [14003, 1, s, i, j]
        ).generate_state(2, dtype=np.uint32)
    seed = i if not j else 1000 + 100 * i + j
    return seed, [seed, s] if ID == "PROTEINS" else seed


def train_init(track, inputs, folder, deny, inner, device, gpu_uuid=None):
    global TRAIN
    import tempfile

    tempfile.tempdir = str(folder)
    import torch._dynamo

    if device == "cuda":
        torch.cuda.init()
        hardware = CFG["hardware_budget"]
        expected = (gpu_uuid or hardware["gpu_uuid"]).removeprefix("GPU-").lower()
        require(
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
            == expected,
            "CUDA UUID",
        )
    import host_ext  # noqa: F401

    guard("inner-train" if inner else "source-train", inputs, [folder], deny)
    (p, h), (q, k) = inputs.items()
    x = load_cache(p, h)
    y = np.load(io.BytesIO(checked(q, k)))
    TRAIN = track, x, y, folder, device


def train_task(job):
    from host_ext import fit

    track, x, y, folder, device = TRAIN
    name, pair, epochs = job
    obj = (
        freeze(x, y)
        if pair is None
        else fit(track, x["graphs"], y, pair, epochs, device)
    )
    p = folder / name
    return p, publish(p, pickle.dumps(obj, protocol=5))


def pool_map(fn, jobs, workers, spawn=False, init=None, args=()):
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn" if spawn else "fork"),
        initializer=init,
        initargs=args,
    ) as pool:
        return list(pool.map(fn, jobs, chunksize=1))


def train(
    track,
    s,
    inputs,
    folder,
    deny,
    inner,
    n,
    workers,
    epochs=200,
    device="cuda",
    members=None,
    gpu_uuid=None,
):
    jobs = [("constants", None, epochs)]
    for i in range(n):
        jobs.extend(
            (f"i{i}_{j}", seeds(track, s, i, j, inner), epochs)
            for j in range(members or (4 if inner else 37))
        )
    return dict(
        pool_map(
            train_task,
            jobs,
            workers,
            device == "cuda",
            train_init,
            (track, inputs, folder, deny, inner, device, gpu_uuid),
        )
    )


def load_state(paths):
    return [pickle.loads(checked(p, h)) for p, h in paths.items()]


def teachers(track, models, x):
    from host_ext import predict

    p = np.stack([predict(track, model, x["graphs"]) for model in models])
    return dict(E1=p[0], E4=p[:4].mean(0), E37=p.mean(0))


def inner_infer(track, states, caches, path, deny):
    import host_ext  # noqa: F401

    guard("inner-infer", [*caches, *states], [path.parent], deny)
    st, *models = load_state(states)
    out = {
        h: {g: {} for g in GRID} for h in ("E37", "E1")
    }
    for tail, (p, h) in zip(TAILS, caches.items(), strict=True):
        x = load_cache(p, h)
        if not len(x["ids"]):
            continue
        args, _ = view(st, x)
        ps = teachers(track, models, x)
        for host in out:
            for g, opt in GRID.items():
                out[host][g][tail] = core.adapt(
                    *args, ps["E4" if host == "E37" else "E1"], **opt
                )
    return {path: publish(path, pickle.dumps((out, st["single"]), protocol=5))}


def inner_select(pred, shards, path, deny):
    guard("inner-select", [*pred, *shards], [path.parent], deny)
    values, single = load_state(pred)[0]
    tails = {
        k: np.load(io.BytesIO(checked(p, h)))
        for k, (p, h) in zip(TAILS, shards.items(), strict=True)
    }
    lock = score.select(tails, values, single)
    wins = {k: v for k, v in lock.items() if k.startswith("winner")}
    other = path.parent / "winners.json"
    return {path: publish(path, dump(lock)), other: publish(other, dump(wins))}


def arms(track, st, targets, lock):
    from host_ext import probability

    outputs, diags, views = {}, {}, {}
    for t, (x, ps) in targets.items():
        args, desc = view(st, x)
        views[t] = args[0]
        sw = probability(st["lr"], args[1])
        row = outputs[t] = {track + "_SourceW": sw}
        diag = diags[t] = dict(
            rank=st["rank"],
            nonzero=[
                np.mean(np.linalg.norm(x[k], axis=1) > 1e-10) for k in ("A1", "A2")
            ],
            winners=lock,
        )
        for host, p in ps.items():
            if host == "E4":
                continue
            prefix = track if host == "E37" else track + "_" + host
            row[track + "_" + host] = p
            d = diag[prefix] = {}

            def run(**kw):
                return core.adapt(*args, p, **kw)

            row[prefix + "_SourceW_Mix"] = 0.5 * (p + sw)
            row[prefix + "_Full"] = run(diag=d)
            row[prefix + "_Level"] = run(level_only=True)
            row[prefix + "_Shape"] = run(shape_only=True)
            row[prefix + "_DescReplace"] = core.adapt(*desc, p)
            for j in range(20):
                row[f"{prefix}_Shuffle_{j:02}"] = run(shuffle=1402 + j)
            winner = lock["winner_" + host]
            if host == "E37":
                for g, opt in GRID.items():
                    row[prefix + "_Grid_" + g] = run(**opt)
                row[prefix + "_Tuned"] = row[prefix + "_Grid_" + winner]
            else:
                row[prefix + "_Tuned"] = run(**GRID[winner])
            if winner == "H14":
                require(
                    row[prefix + "_Tuned"].tobytes() == row[prefix + "_Full"].tobytes(),
                    "Tuned",
                )
    for t, row in outputs.items():
        for prefix in (track, track + "_E1"):
            p = row[prefix + "_E37" if len(prefix) == 1 else prefix]
            for j, u in enumerate(sorted(set(outputs) - {t}), 1):
                row[f"{prefix}_Wrong{j}"] = core.wrong(views[t], p, diags[u][prefix])
        validate(track, row, len(targets[t][0]["ids"]))
    return outputs, diags


def validate(track, row, n):
    require(set(row) == {k for k in CFG["keys"] if k.startswith(track + "_")}, "keys")
    require(
        all(
            p.shape == (n,)
            and p.dtype == np.float64
            and np.isfinite(p).all()
            and np.all((0 <= p) & (p <= 1))
            for p in row.values()
        ),
        "predictions",
    )
    require(
        row[track + "_Grid_H14"].tobytes() == row[track + "_Full"].tobytes(),
        "grid identity",
    )


def blind(track, states, caches, win, folder, deny):
    import host_ext  # noqa: F401

    guard(
        "blind-adapt", [*states, *(p for p, h in caches.values()), *win], [folder], deny
    )
    st, *models = load_state(states)
    lock = json.loads(checked(*next(iter(win.items()))))
    targets = {}
    for t, (p, h) in caches.items():
        x = load_cache(p, h)
        targets[t] = x, teachers(track, models, x)
    rows, diags = arms(track, st, targets, lock)
    result = {}
    for t, row in rows.items():
        b = io.BytesIO()
        x = targets[t][0]
        np.savez(b, ids=x["ids"], m=x["m"], **row)
        path = folder / f"t{t}.npz"
        result[path] = publish(path, b.getvalue())
    return result, diags


def run_job(job):
    fn, *args = job
    return fn(*args)


def isolated(jobs, w):
    # Each child has an irreversible role. Never recycle it for another job.
    out = []
    for j in range(0, len(jobs), w):
        batch = jobs[j : j + w]
        # Each executor owns exactly one forked child and one immutable job.
        pools = [
            ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("fork"))
            for _ in batch
        ]
        try:
            futures = [pool.submit(run_job, j) for pool, j in zip(pools, batch)]
            out.extend(f.result() for f in futures)
        finally:
            for pool in pools:
                pool.shutdown()
    return out


def mkdir(path):
    path.mkdir(mode=0o700, parents=True)
    return path


def subset(ledger, *paths):
    return {p: ledger[p] for p in paths}


def payload(paths, s, t, i, ids):
    prev = None
    row = {}
    for track in TRACKS:
        p = next(
            p
            for p in paths
            if p.parts[-3:] == ("blind", f"{track}_{s}_{i}", f"t{t}.npz")
        )
        with np.load(io.BytesIO(checked(p, paths[p]))) as z:
            part = dict(z)
        require(np.array_equal(part.pop("ids"), ids), "target ids")
        m = part.pop("m")
        if row:
            require(np.array_equal(m, prev), "edge counts")
        prev = m
        validate(track, part, len(ids))
        require(row.keys().isdisjoint(part), "overlap")
        row.update(part)
    require(len(row) == OUTPUTS, "coverage")
    return row, m


def coordinator(pred, ids, manifest, report, receipt, deny, n):
    guard("blind-coordinator", pred, [report, receipt], deny)
    for s, t in score.DIR:
        for i in range(n):
            payload(pred, s, t, i, ids[t])
    manifest["grid_identity"] = True
    blind = publish(report / "blind_manifest.json", dump(manifest))
    publish(receipt / "blind.sha256", blind.encode())
    print("BLIND FREEZE", blind, flush=True)
    return blind


def source_ready(source, folder, deny):
    guard("source-ready", [Path(__file__)], [folder], deny)
    return publish(folder / "source.json", dump(source))


def check_commitments(paths, deny):
    guard("source-check", paths, [], deny)
    for path, h in paths.items():
        checked(path, h)


def files_map(ledger, work, receipt):
    return {
        (
            "work/" + str(p.relative_to(work))
            if p.is_relative_to(work)
            else "receipt/" + str(p.relative_to(receipt))
        ): h
        for p, h in ledger.items()
    }


def train_sources(
    work,
    receipt,
    sources,
    n=5,
    gpu_workers=CFG["hardware_budget"]["default_gpu_workers"],
    device="cuda",
    epochs=200,
    members=None,
    gpu_uuid=None,
):
    for p in [work, receipt]:
        mkdir(p)
    ledger = {}

    def cache(t, s, k=""):
        return work / "cache" / t / f"domain_{s}{k}.npz"

    def shard(s, k=""):
        return work / "labels" / str(s) / f"labels_s{s}{k}.npy"

    start = time.monotonic()

    def log(stage):
        print(stage, "elapsed_s", round(time.monotonic() - start, 2), flush=True)

    def inventory():
        return [LABEL, *IDX, *data.raw_paths("S"), *ledger]

    for t in TRACKS:
        parts, hashes = isolated([(prepare_graphs, t, mkdir(work / "cache" / t))], 1)[0]
        ledger.update(hashes)
    log("prepare-graphs")
    folders = [mkdir(shard(s).parent) for s in range(4)]
    for s in sources:
        denied = [*inventory(), *(d for d in folders if d != folders[s])]
        job = (
            prepare_source,
            s,
            parts[s],
            folders[s],
            mkdir(receipt / "prepare" / str(s)),
            denied,
        )
        ledger.update(isolated([job], 1)[0])
    log("prepare-source")
    bundles = {s: {} for s in sources}
    for inner in [True, False]:
        k = "_H" if inner else ""
        for t in TRACKS:
            for s in sources:
                folder = mkdir(work / ("inner" if inner else "source") / f"{t}_{s}")
                deny = inventory()
                trained = train(
                    t,
                    s,
                    subset(ledger, cache(t, s, k), shard(s, k)),
                    folder,
                    deny,
                    inner,
                    n,
                    gpu_workers,
                    epochs,
                    device,
                    members,
                    gpu_uuid=gpu_uuid,
                )
                ledger.update(trained)
                for p, h in trained.items():
                    bundles[s][str(p.relative_to(work))] = h
                log(str(folder.name) + " " + folder.parent.name)
    for s in sources:
        bundles[s] = dict(snapshot=sha(dump(snapshot())), source=s,
                          shard=ledger[shard(s)], files=bundles[s])
        bpath = work / f"source_bundle_s{s}.json"
        bsha = publish(bpath, dump(bundles[s]))
        publish(receipt / bpath.name, bsha.encode())
        print(f"SOURCE_BUNDLE s={s} files={len(bundles[s])} sha256={bsha}", flush=True)
    log("train-source-done")


def automatic(
    work,
    receipt,
    report,
    n=5,
    w=8,
    gpu_workers=CFG["hardware_budget"]["default_gpu_workers"],
    device="cuda",
    epochs=200,
    members=None,
    from_dirs=None,
    gpu_uuid=None,
):
    start_sha = sha(dump(snapshot()))
    for p in [work, receipt]:
        mkdir(p)
    report.mkdir(parents=True, exist_ok=True)
    ledger = {}

    def cache(t, s, k=""):
        return work / "cache" / t / f"domain_{s}{k}.npz"

    def shard(s, k=""):
        return work / "labels" / str(s) / f"labels_s{s}{k}.npy"

    def states(t, s, i, inner):
        folder = work / ("inner" if inner else "source") / f"{t}_{s}"
        return subset(
            ledger,
            folder / "constants",
            *(folder / f"i{i}_{j}" for j in range(members or (4 if inner else 37))),
        )

    def lock(t, s, i):
        return work / "locks" / f"{t}_{s}_{i}" / "winners.json"

    start = time.monotonic()

    def log(stage):
        print(stage, "elapsed_s", round(time.monotonic() - start, 2), flush=True)

    def inventory():
        return [LABEL, *IDX, *data.raw_paths("S"), *ledger]

    for t in TRACKS:
        parts, hashes = isolated([(prepare_graphs, t, mkdir(work / "cache" / t))], 1)[0]
        ledger.update(hashes)
    log("prepare-graphs")
    folders = [mkdir(shard(s).parent) for s in range(4)]
    for s in range(4):
        denied = [*inventory(), *(d for d in folders if d != folders[s])]
        job = (
            prepare_source,
            s,
            parts[s],
            folders[s],
            mkdir(receipt / "prepare" / str(s)),
            denied,
        )
        ledger.update(isolated([job], 1)[0])
    log("prepare-source")
    tasks = [(t, s, i) for t in TRACKS for s in range(4) for i in range(n)]

    def by_track(jobs):
        for start in range(0, len(jobs), 4 * n):
            batch = jobs[start : start + 4 * n]
            denied = inventory()
            yield from isolated([(*job, denied) for job in batch], w)

    if from_dirs is not None:
        found = {}
        for d in from_dirs:
            d = Path(d).resolve()
            for s in range(4):
                bf = d / f"source_bundle_s{s}.json"
                if bf.is_file():
                    require(s not in found, f"duplicate source bundle {s}")
                    require(d.parent == ROOT / "results" / ID, "bundle dataset")
                    rec = receipt.parent / f"{ID}_{d.name}" / bf.name
                    bundle = json.loads(checked(bf, rec.read_text()))
                    require(bundle["snapshot"] == start_sha and bundle["source"] == s
                            and bundle["shard"] == ledger[shard(s)], "bundle identity")
                    found[s] = (d, bundle["files"])
        require(set(found) == {0, 1, 2, 3}, "missing source bundles")
        for s in range(4):
            src_root, bmap = found[s]
            for rel, expected_h in bmap.items():
                require(
                    ".." not in Path(rel).parts
                    and (rel.startswith(f"inner/S_{s}/") or rel.startswith(f"source/S_{s}/")),
                    "bundle path",
                )
                dst = work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = checked(src_root / rel, expected_h)
                ledger[dst] = publish(dst, raw_bytes)
        log("import-sources")
        jobs = []
        for t, s, i in tasks:
            path = mkdir(work / "infer" / f"{t}_{s}_{i}") / "pred"
            jobs.append(
                (
                    inner_infer,
                    t,
                    states(t, s, i, True),
                    subset(ledger, *(cache(t, s, v) for v in TAILS)),
                    path,
                )
            )
        for hashes in by_track(jobs):
            ledger.update(hashes)
        log("inner-infer")
        jobs = []
        for t, s, i in tasks:
            path = mkdir(lock(t, s, i).parent) / f"search_lock_{t}_s{s}_i{i}.json"
            jobs.append(
                (
                    inner_select,
                    subset(ledger, work / "infer" / f"{t}_{s}_{i}" / "pred"),
                    subset(ledger, *(shard(s, v) for v in TAILS)),
                    path,
                )
            )
        for hashes in by_track(jobs):
            ledger.update(hashes)
        log("inner-select")
    else:
        for inner in [True, False]:
            k = "_H" if inner else ""
            for t in TRACKS:
                for s in range(4):
                    folder = mkdir(work / ("inner" if inner else "source") / f"{t}_{s}")
                    deny = inventory()
                    ledger.update(
                        train(
                            t,
                            s,
                            subset(ledger, cache(t, s, k), shard(s, k)),
                            folder,
                            deny,
                            inner,
                            n,
                            gpu_workers,
                            epochs,
                            device,
                            members,
                            gpu_uuid=gpu_uuid,
                        )
                    )
                    log(str(folder.name) + " " + folder.parent.name)
            if not inner:
                break
            jobs = []
            for t, s, i in tasks:
                path = mkdir(work / "infer" / f"{t}_{s}_{i}") / "pred"
                jobs.append(
                    (
                        inner_infer,
                        t,
                        states(t, s, i, True),
                        subset(ledger, *(cache(t, s, v) for v in TAILS)),
                        path,
                    )
                )
            for hashes in by_track(jobs):
                ledger.update(hashes)
            log("inner-infer")
            jobs = []
            for t, s, i in tasks:
                path = mkdir(lock(t, s, i).parent) / f"search_lock_{t}_s{s}_i{i}.json"
                jobs.append(
                    (
                        inner_select,
                        subset(ledger, work / "infer" / f"{t}_{s}_{i}" / "pred"),
                        subset(ledger, *(shard(s, v) for v in TAILS)),
                        path,
                    )
                )
            for hashes in by_track(jobs):
                ledger.update(hashes)
            log("inner-select")
    # Verify every committed object in separate read-only processes before release.
    checks = []
    for t in TRACKS:
        for s in range(4):
            for i in range(n):
                chosen = states(t, s, i, False)
                chosen[lock(t, s, i)] = ledger[lock(t, s, i)]
                chosen.update(
                    subset(
                        ledger, lock(t, s, i).parent / f"search_lock_{t}_s{s}_i{i}.json"
                    )
                )
                checks.append((check_commitments, chosen, inventory()))
    isolated(checks, w)
    source = files_map(ledger, work, receipt)
    source_dir = mkdir(receipt / "source")
    ready = isolated([(source_ready, source, source_dir, inventory())], 1)[0]
    ledger[source_dir / "source.json"] = ready
    print("SOURCE READY", ready, flush=True)
    jobs = []
    for t, s, i in tasks:
        targets = {u: (cache(t, u), ledger[cache(t, u)]) for u in range(4) if u != s}
        jobs.append(
            (
                blind,
                t,
                states(t, s, i, False),
                targets,
                subset(ledger, lock(t, s, i)),
                mkdir(work / "blind" / f"{t}_{s}_{i}"),
            )
        )
    pred, diag = {}, {}
    for key, (hashes, d) in zip(tasks, by_track(jobs), strict=True):
        pred.update(hashes)
        ledger.update(hashes)
        diag[key] = d
    log("blind-adapt")
    require(
        len(diag) == len(tasks)
        and sum(len(d[next(iter(d))]["winners"]) for d in diag.values()) == 2 * len(tasks),
        "selection count",
    )
    from collections import Counter

    choices = Counter()
    activations = {}
    for (t, s, i), targets in diag.items():
        choices.update(
            t + "_" + k + "_" + h
            for k, h in next(iter(targets.values()))["winners"].items()
        )
        for values in targets.values():
            for key, v in values.items():
                if isinstance(v, dict) and "level" in v:
                    activations.setdefault(key, []).append(
                        [
                            v.get(k, False)
                            for k in ("level", "shape", "level_cap", "shape_cap")
                        ]
                        + [not (v["level"] or v["shape"])]
                    )
    summary = {
        k: dict(
            zip(
                ("level", "shape", "level_cap", "shape_cap", "no_update"),
                np.mean(rows, 0),
            )
        )
        for k, rows in activations.items()
    }
    manifest = dict(
        run=dict(snapshot=snapshot(), dataset=ID),
        selection_counts=choices,
        activation_rates=summary,
        source=ready,
        outputs=files_map(pred, work, receipt),
        raw=PLAN["raw_sha256"],
        pins=PLAN["pins"],
        diagnostics=diag,
        units=12 * n,
        predictions=12 * n * OUTPUTS,
    )
    require(sha(dump(manifest["run"]["snapshot"])) == start_sha, "snapshot changed")
    return isolated(
        [
            (
                coordinator,
                pred,
                [parts[s][""] for s in range(4)],
                manifest,
                report,
                mkdir(receipt / "blind"),
                inventory(),
                n,
            )
        ],
        1,
    )[0]


def shard_paths(work):
    return [
        work / "labels" / str(s) / f"labels_s{s}{suffix}.npy"
        for s in range(4)
        for suffix in ("", "_H", *TAILS)
    ]


def verify_public(work, receipt, report, blind, verify, n, snap):
    """A read-only child validates all non-label commitments before scoring."""
    manifest = report / "blind_manifest.json"
    external = receipt / "blind" / "blind.sha256"
    source_file = receipt / "source" / "source.json"
    score_file = receipt / "score" / "score.sha256"
    diagnostic = report / "diagnostic_manifest.json"
    approved = (
        [
            report / k
            for k in (
                "REPORT.md",
                "results_units.json",
                "results_aggregate.json",
                "diagnostic_summary.json",
            )
        ]
        if verify
        else []
    )
    reads = [
        manifest,
        external,
        source_file,
        receipt / "prepare",
        *IDX,
        *data.raw_paths("S"),
        *(work / k for k in ("cache", "inner", "infer", "locks", "source", "blind")),
    ]
    if verify:
        reads.extend([diagnostic, score_file, *approved])
    guard("receipt-check", reads, [], [LABEL, *shard_paths(work)])
    require(external.read_text() == blind, "external blind")
    m = json.loads(checked(manifest, blind))
    require(
        m["run"]["snapshot"] == snap
        and m["pins"] == PLAN["pins"]
        and m["raw"] == PLAN["raw_sha256"]
        and m["units"] == 12 * n
        and m["predictions"] == 12 * n * OUTPUTS,
        "identity",
    )
    source = json.loads(checked(source_file, m["source"]))

    def resolve(key):
        root, rel = key.split("/", 1)
        base = {"work": work, "receipt": receipt}[root]
        path = base / rel
        require(path.resolve() == path and path.is_relative_to(base), "receipt path")
        return path

    paths = {resolve(k): v for k, v in m["outputs"].items()}
    shards = {}
    for k, h in source.items():
        path = resolve(k)
        if path.is_relative_to(work / "labels"):
            shards[path] = h
        else:
            checked(path, h)
    require(set(shards) == set(shard_paths(work)), "shard coverage")
    require(len(paths) == len(TRACKS) * 12 * n, "payload count")
    for p, h in paths.items():
        checked(p, h)
    for p in data.raw_paths("S"):
        checked(p, PLAN["raw_sha256"][p.name])
    ids = data.indices()
    record = None
    if verify:
        record = json.loads(checked(diagnostic, score_file.read_text()))
        require(record["blind_sha256"] == blind, "score identity")
        for k, h in record["files"].items():
            checked(report / k, h)
    return m, paths, ids, record, approved, shards


def verify_shards(shards):
    guard("shard-check", shards, [], [LABEL])
    for path, h in shards.items():
        checked(path, h)


def rescore(work, receipt, report, blind, verify, n=5):
    m, paths, ids, record, approved, shards = isolated(
        [(verify_public, work, receipt, report, blind, verify, n, snapshot())], 1
    )[0]
    isolated([(verify_shards, shards)], 1)
    score_dir = receipt / "score"
    writes = [] if verify else [report, mkdir(score_dir)]
    guard(
        "verify" if verify else "score",
        [report / "blind_manifest.json", *paths, LABEL, *approved],
        writes,
        [
            *shards,
            receipt / "blind" / "blind.sha256",
            receipt / "source" / "source.json",
            *(receipt / "prepare" / str(s) / "prepare.json" for s in range(4)),
        ],
    )
    diagnostic = report / "diagnostic_manifest.json"
    ys = [labels(a) for a in ids]
    for s, y in enumerate(ys):
        b = io.BytesIO()
        np.save(b, y)
        require(
            sha(b.getvalue()) == shards[work / "labels" / str(s) / f"labels_s{s}.npy"],
            "label identity",
        )
    units = {}
    for s, t in score.DIR:
        for i in range(n):
            row, edges = payload(paths, s, t, i, ids[t])
            units[s, t, i] = score.unit(row, ys[t], ids[t], edges)
    files = dataset_reports(
        units,
        n,
        {
            k: m[k]
            for k in (
                "diagnostics",
                "selection_counts",
                "activation_rates",
                "grid_identity",
            )
        },
    )
    rec = dict(
        blind_sha256=blind,
        units=len(units),
        predictions=len(units) * OUTPUTS,
        files={k: sha(b) for k, b in files.items()},
    )
    if verify:
        require(rec == record, "score receipt")
        for name, b in files.items():
            require((report / name).read_bytes() == b, "rescore")
    else:
        for name, b in files.items():
            publish(report / name, b)
        publish(score_dir / "score.sha256", publish(diagnostic, dump(rec)).encode())
    line = (
        ("INDEPENDENT VERIFY" if verify else "SCORED")
        + f" {blind} units={len(units)} predictions={len(units) * OUTPUTS}"
        + (" rescored=True" if verify else "")
    )
    print(line, flush=True)
    return line


def main():
    global LABEL
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "preflight",
            "automatic",
            "train-source",
            "assemble",
            "score",
            "verify",
            "snapshot",
            "gpu",
        ],
    )
    parser.add_argument("--digest-dir", type=Path)
    parser.add_argument("--snapshot")
    parser.add_argument("--blind-sha256")
    parser.add_argument("--gpu-index", type=int, default=None)
    parser.add_argument("--sources", default="")
    parser.add_argument("--from-dirs", nargs="*", type=Path)
    parser.add_argument(
        "--gpu-workers",
        type=int,
        default=int(os.getenv("GPU_WORKERS", CFG["hardware_budget"]["default_gpu_workers"])),
    )
    parser.add_argument(
        "--cpu-workers", type=int, default=int(os.getenv("CPU_WORKERS", 8))
    )
    a = parser.parse_args()
    os.umask(0o077)
    import tempfile

    tempfile.tempdir = "/root/autodl-tmp"
    digest = sha(dump(snapshot()))
    if a.action == "snapshot":
        print(digest)
        return
    require(digest == LOCK.read_text().strip(), "execution snapshot")
    for key, h in PLAN["pins"].items():
        checked(data.REPO / key, h)
    if a.action == "gpu":
        gpu(a.gpu_index)
        return
    if a.action == "preflight":
        import scipy
        import torch

        print(
            "runtime", sys.version, torch.__version__, np.__version__, scipy.__version__
        )
        isolated([(prepare_graphs, t, None) for t in TRACKS], len(TRACKS))
        print("PREFLIGHT OK", digest)
        return
    require(a.snapshot == digest and min(a.cpu_workers, a.gpu_workers) > 0, "review")
    LABEL = data.RAW / f"{ID}_graph_labels.txt"
    r = a.digest_dir
    require(
        r.parent == Path("/root/autodl-tmp/v14_receipts")
        and r.resolve() == r
        and re.fullmatch(rf"{ID}_[A-Za-z0-9][A-Za-z0-9_.-]*", r.name),
        "receipt",
    )
    work = ROOT / "results" / ID / r.name[len(ID) + 1:]
    report = ROOT / "reports" / ID
    require(work.resolve() == work and report.resolve() == report, "output paths")
    if a.action == "train-source":
        import scipy

        srcs = [int(x) for x in a.sources.split(",") if x.strip() != ""]
        require(srcs and set(srcs).issubset({0, 1, 2, 3}) and len(srcs) == len(set(srcs)), "sources")
        print("runtime", np.__version__, scipy.__version__, os.uname(), flush=True)
        gpu_uuid = gpu(a.gpu_index)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        print(
            "snapshot",
            digest,
            "sources",
            srcs,
            "gpu_uuid",
            gpu_uuid,
            "workers",
            a.gpu_workers,
            flush=True,
        )
        train_sources(work, r, srcs, gpu_workers=a.gpu_workers, gpu_uuid=gpu_uuid)
        return
    if a.action == "assemble":
        require(a.from_dirs, "source bundle directories required")
    if a.action in ("automatic", "assemble"):
        import scipy

        print("runtime", np.__version__, scipy.__version__, os.uname(), flush=True)
        gpu_uuid = None
        if a.action == "automatic":
            gpu_uuid = gpu(a.gpu_index)
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        print(
            "snapshot",
            digest,
            "action",
            a.action,
            "workers",
            a.gpu_workers,
            a.cpu_workers,
            "python",
            sys.version,
            flush=True,
        )
        blind = automatic(
            work,
            r,
            report,
            w=a.cpu_workers,
            gpu_workers=a.gpu_workers,
            from_dirs=a.from_dirs if a.action == "assemble" else None,
            gpu_uuid=gpu_uuid,
        )
        for action in ["score", "verify"]:
            started = time.monotonic()
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    action,
                    "--digest-dir",
                    str(r),
                    "--snapshot",
                    digest,
                    "--blind-sha256",
                    blind,
                ],
                check=True,
            )
            print(action, "elapsed_s", round(time.monotonic() - started, 2), flush=True)
    else:
        rescore(work, r, report, a.blind_sha256, a.action == "verify")


if __name__ == "__main__":
    main()
