"""Edge Shift runner. Run each CLI command in a fresh Linux process."""
import os
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1")
sys.dont_write_bytecode = True

import argparse
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import tempfile
import traceback

import numpy as np

if __package__:
    from .landlock import restrict_self
else:
    from landlock import restrict_self

SRC = Path(__file__).resolve().parent
INDEX = SRC.parents[2] / "data"
CODE = [SRC / x for x in ("pipeline_v15.py", "landlock.py", "model_v15.py", "pins.json")]
PINS = json.loads(CODE[-1].read_bytes())
CONFIG = {"NCI1": (37, 0, False), "Mutagenicity": (14, 3, False), "PROTEINS": (3, 0, True)}
DOM = range(4)
SEEDS = range(5)
METHODS = ("V15_Native", "V15_Full")
# DisRFM Edge Shift Tables 22, 20, 18, computed 12-direction ACC (%).
BASE = {"Mutagenicity": (22, 74.68, 74.32), "NCI1": (20, 68.99, 69.70),
        "PROTEINS": (18, 73.73, 75.38)}


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def dump(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    require(not path.is_symlink(), path)
    data = path.read_bytes()
    require(sha(data) == expected, f"hash mismatch {path}")
    return data


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.link(f.name, path)
    os.unlink(f.name)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha(data)


def receipt(w):
    return w.with_name(w.name + ".receipts")


def label(raw, ds):
    return raw / f"{ds}_graph_labels.txt"


def inputs(ds, raw):
    return [(INDEX if name.startswith("idx_") else raw) / name for name in PINS[ds]]


def snapshot(ds, raw):
    for p in inputs(ds, raw):
        checked(p, PINS[ds][p.name])
    return dict(dataset=ds, raw=str(raw), pins=PINS[ds],
                code={p.name: sha(p.read_bytes()) for p in CODE},
                python=sys.version, numpy=np.__version__)


def indices(ds):
    result = []
    for s in DOM:
        name = f"idx_{ds}_{s}.npy"
        ids = np.load(io.BytesIO(checked(INDEX / name, PINS[ds][name])))
        require(ids.ndim == 1 and ids.dtype.kind == "i" and len(ids), name)
        result.append(ids)
    return result


def graphs(ds, raw):
    def load(key, dtype=np.int64):
        name = f"{ds}_{key}.txt"
        return np.loadtxt(io.BytesIO(checked(raw / name, PINS[ds][name])),
                          dtype=dtype, delimiter=",")
    g = load("graph_indicator") - 1
    x = load("node_labels") - int(ds == "NCI1")
    u, v = (load("A").reshape(-1, 2) - 1).T
    nodes, edges, continuous = CONFIG[ds]
    require(len(x) == len(g) and x.min() >= 0 and x.max() < nodes, "nodes")
    require(g[0] == 0 and np.isin(np.diff(g), (0, 1)).all(), "graph ids")
    require(min(u.min(), v.min()) >= 0 and max(u.max(), v.max()) < len(g)
            and (g[u] == g[v]).all(), "edge endpoints")
    if edges:
        ea = load("edge_labels")
        require(len(ea) == len(u) and ea.min() >= 0 and ea.max() < edges, "edge types")
    if continuous:
        cont = load("node_attributes", np.float64).reshape(-1, 1)
        require(len(cont) == len(x) and np.isfinite(cont).all(), "continuous attributes")
    order = np.lexsort((v, u, g[u]))
    bounds = np.searchsorted(g, np.arange(g[-1] + 2))
    offsets = np.searchsorted(g[u[order]], np.arange(g[-1] + 2))
    records = []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        ix = order[offsets[i]:offsets[i+1]]
        rec = dict(x=x[lo:hi].tolist(), edges=(np.stack((u[ix], v[ix])) - lo).tolist())
        if edges:
            rec["edge_type"] = ea[ix].tolist()
        if continuous:
            rec["cont"] = cont[lo:hi].tolist()
        records.append(rec)
    ids = indices(ds)
    require(np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(records))), "coverage")
    return ids, records


def read_labels(ds, raw, ids, count):
    values = []
    with label(raw, ds).open("rb", buffering=0) as f:
        width, rem = divmod(os.fstat(f.fileno()).st_size, count)
        require(not rem and width in (2, 3), "label format")
        for i in ids:
            row = os.pread(f.fileno(), width, int(i) * width)
            require(len(row) == width and row[1:] in (b"\n", b"\r\n"), "label row")
            values.append(int(row) - int(ds == "PROTEINS"))
    require(set(values) <= {0, 1}, "classes")
    return np.array(values, dtype=np.int64)


def shard(w, s):
    return w / f"private{s}" / "labels.npy"


def cache_path(w, s):
    return w / "graphs" / f"{s}.json"


def source_dir(w, s, seed):
    return w / "sources" / f"{s}-{seed}"


def pred_dir(w, s, seed):
    return w / "predictions" / f"{s}-{seed}"


def prepare_shard(w, ds, raw, s):
    path = shard(w, s)
    restrict_self([label(raw, ds), *[p for p in inputs(ds, raw) if p.suffix == ".npy"]],
                  [path.parent, receipt(w) / str(s)], [cache_path(w, s)], f"prepare {s}")
    ids = indices(ds)
    y = read_labels(ds, raw, ids[s], sum(map(len, ids)))
    stream = io.BytesIO()
    np.save(stream, y)
    digest = publish(path, stream.getvalue())
    publish(receipt(w) / str(s) / "source.json", dump(dict(ids=ids[s].tolist(), sha=digest)))


def child(fn, *args):
    sys.stdout.flush()
    pid = os.fork()
    if not pid:
        try:
            fn(*args)
            sys.stdout.flush()
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    return pid


def join(pids):
    statuses = [os.waitpid(pid, 0)[1] for pid in pids]
    require(not any(statuses), f"child failure {statuses}")


def build_cache(w, ds, raw):
    restrict_self(inputs(ds, raw) + CODE, [w / "graphs"], [label(raw, ds)], "graphs")
    ids, records = graphs(ds, raw)
    hashes = [publish(cache_path(w, s), dump([records[i] for i in ids[s]])) for s in DOM]
    publish(w / "graphs" / "assets.json", dump(dict(snapshot=snapshot(ds, raw), caches=hashes)))


def prepare(w, ds, raw):
    require(not w.exists() or not any(w.iterdir()), "use empty work directory")
    w.mkdir(parents=True, exist_ok=True, mode=0o700)
    w.chmod(0o700)
    r = receipt(w)
    r.mkdir(mode=0o700)
    (r / "blind").mkdir(mode=0o700)
    (w / "blind_manifest.json").symlink_to("seal/blind_manifest.json")
    for name in ("graphs", "sources", "predictions", "reports", "seal"):
        (w / name).mkdir(mode=0o700)
    for s in DOM:
        shard(w, s).parent.mkdir(mode=0o700)
        (r / str(s)).mkdir(mode=0o700)
        for seed in SEEDS:
            source_dir(w, s, seed).mkdir(mode=0o700)
            pred_dir(w, s, seed).mkdir(mode=0o700)
    join([child(build_cache, w, ds, raw)])
    join([child(prepare_shard, w, ds, raw, s) for s in DOM])
    restrict_self([w / "graphs/assets.json", r], [r], [label(raw, ds), *[shard(w, s) for s in DOM]], "prepare")
    assets = json.loads((w / "graphs/assets.json").read_bytes())
    assets["sources"] = [sha((r / str(s) / "source.json").read_bytes()) for s in DOM]
    publish(r / "prepare.json", dump(assets))
    print("PREPARED", ds, flush=True)


def read_cache(w, s, assets):
    data = json.loads(checked(cache_path(w, s), assets["caches"][s]))
    return [{k: np.asarray(v, dtype=np.float64 if k == "cont" else np.int64)
             for k, v in g.items()} for g in data]


def private_info(w, s, assets):
    p = receipt(w) / str(s) / "source.json"
    return json.loads(checked(p, assets["sources"][s]))


def checkpoint(w, s, seed):
    return source_dir(w, s, seed) / "stage_a.pt"


def worker(w, ds, raw, s, seeds, phase, gpu, epochs, gate):
    if os.read(gate, 1) != b"1":
        return
    os.close(gate)
    import torch._dynamo
    if __package__:
        from . import model_v15 as model
    else:
        import model_v15 as model
    device = "cuda" if gpu else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if gpu:
        torch.cuda.init()
        actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
        require(actual == gpu.removeprefix("GPU-").lower(), "GPU identity")
    r = receipt(w)
    own = shard(w, s)
    allowed = [own, r / "prepare.json", r / str(s) / "source.json", *CODE, cache_path(w, s)]
    denied = [label(raw, ds), *[shard(w, t) for t in DOM if t != s]]
    others = [cache_path(w, t) for t in DOM if t != s]
    if phase == "A":
        denied.extend(others)
        write = [source_dir(w, s, k) for k in seeds]
    else:
        allowed.extend(others + [source_dir(w, s, k) for k in seeds])
        write = [pred_dir(w, s, k) for k in seeds]
    tempfile.tempdir = str(write[0])
    restrict_self(allowed, write, denied, f"stage {phase} source {s}")
    assets = json.loads((r / "prepare.json").read_bytes())
    info = private_info(w, s, assets)
    require(stat.S_IMODE(own.stat().st_mode) == 0o600, "shard permissions")
    y = np.load(io.BytesIO(checked(own, info["sha"])))
    graphs_s = read_cache(w, s, assets)
    require(len(y) == len(graphs_s), "source size")
    for seed in seeds:
        path = checkpoint(w, s, seed)
        ready = path.with_suffix(".sha256")
        if phase == "A":
            if ready.exists():
                checked(path, ready.read_text())
                continue
            frozen, hidden, stats = model.stage_a(graphs_s, y, CONFIG[ds], seed, device, epochs[0])
            buf = io.BytesIO()
            torch.save(dict(state=frozen.cpu().state_dict(), h2=torch.cat(hidden),
                            stats=[torch.from_numpy(x) for x in stats] if stats else None,
                            source=s, seed=seed, inputs=sha(dump(assets)),
                            torch_version=str(torch.__version__), gpu_uuid=gpu), buf)
            publish(ready, publish(path, buf.getvalue()).encode())
        else:
            data = torch.load(io.BytesIO(checked(path, ready.read_text())), weights_only=True,
                              map_location="cpu")
            require((data["source"], data["seed"], data["inputs"]) ==
                    (s, seed, sha(dump(assets))), "checkpoint identity")
            frozen = model.Backbone(*CONFIG[ds])
            frozen.load_state_dict(data["state"])
            frozen.to(device).eval().requires_grad_(False)
            hidden = data["h2"].split([len(g["x"]) for g in graphs_s])
            stats = tuple(x.numpy() for x in data["stats"]) if data["stats"] else None
            for t in DOM:
                if s == t:
                    continue
                out = pred_dir(w, s, seed) / f"{t}.json"
                if out.exists():
                    checked(out, out.with_suffix(".sha256").read_text())
                    continue
                target = read_cache(w, t, assets)
                logits, diag = model.stage_b(frozen, graphs_s, y, hidden, stats, target,
                                             seed, device, epochs[1])
                record = dict(source=s, target=t, seed=seed, checkpoint=ready.read_text(),
                              diagnostics=diag, logits=dict(zip(METHODS, logits.tolist())))
                publish(out.with_suffix(".sha256"), publish(out, dump(record)).encode())
                print("SEALED", ds, s, t, seed, diag, flush=True)


def gpu_identity(index):
    result = subprocess.check_output(["nvidia-smi", "-i", str(index),
        "--query-gpu=pci.bus_id,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True).strip()
    pci, uuid, memory, util = map(str.strip, result.split(","))
    print(f"GPU PCI={pci} UUID={uuid} memory={memory}MiB utilization={util}%", flush=True)
    busy = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    require(pci and uuid.startswith("GPU-") and int(memory) < 512 and int(util) <= 5
            and not busy, "selected GPU busy or unknown")
    return uuid


def validate_assets(w, ds, raw):
    assets = json.loads((receipt(w) / "prepare.json").read_bytes())
    require(assets["snapshot"] == snapshot(ds, raw), "input snapshot changed")
    checked(w / "graphs/assets.json", sha(dump({k: assets[k] for k in ("snapshot", "caches")})))
    for s in DOM:
        checked(cache_path(w, s), assets["caches"][s])
    return assets


def adapt(w, ds, raw, sources, seeds, workers, gpu_index, epochs=(60, 140)):
    require(workers > 0 and not (w / "blind_manifest.json").exists(), "invalid or frozen run")
    gpu = gpu_identity(gpu_index) if gpu_index is not None else None
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu or ""
    # CUDA workers import PyTorch only after fork. CPU tests may share library pages.
    if not gpu:
        import torch._dynamo
        require(not torch.cuda.is_initialized(), "CUDA initialized before fork")
    jobs = [(s, list(map(int, part))) for s in sources
            for part in np.array_split(seeds, min(len(seeds), (workers+len(sources)-1)//len(sources)))]
    gates = []
    try:
        # Children cannot inherit the coordinator's tighter, irreversible Landlock rules.
        for phase in ("A", "B"):
            for s, group in jobs:
                rd, wr = os.pipe()
                def gated():
                    os.close(wr)
                    for _, _, prior in gates:
                        os.close(prior)
                    worker(w, ds, raw, s, group, phase, gpu, epochs, rd)
                pid = child(gated)
                os.close(rd)
                gates.append((phase, pid, wr))
        restrict_self([receipt(w) / "prepare.json", w / "graphs", *CODE, *inputs(ds, raw)],
                      [], [label(raw, ds), *[shard(w, s) for s in DOM]], "blind coordinator")
        validate_assets(w, ds, raw)
        for phase in ("A", "B"):
            while gates and gates[0][0] == phase:
                active = []
                while gates and gates[0][0] == phase and len(active) < workers:
                    _, pid, wr = gates.pop(0)
                    os.write(wr, b"1")
                    os.close(wr)
                    active.append(pid)
                join(active)
            if phase == "A":
                print("SOURCE READY", ds, sources, seeds, flush=True)
    finally:
        for _, pid, wr in gates:
            os.close(wr)
            os.waitpid(pid, 0)


def manifest(w, ds, raw):
    assets = validate_assets(w, ds, raw)
    ids = indices(ds)
    files = {}
    for root in ("sources", "predictions"):
        require({p.name for p in (w / root).iterdir()} ==
                {f"{s}-{k}" for s in DOM for k in SEEDS}, "unexpected run directories")
    for s in DOM:
        for k in SEEDS:
            cp = checkpoint(w, s, k)
            require(set(cp.parent.iterdir()) == {cp, cp.with_suffix(".sha256")}, "checkpoint files")
            digest = cp.with_suffix(".sha256").read_text()
            checked(cp, digest)
            files[str(cp.relative_to(w))] = digest
            folder = pred_dir(w, s, k)
            expected = set()
            for t in DOM:
                if t == s:
                    continue
                p = folder / f"{t}.json"
                side = p.with_suffix(".sha256")
                expected.update((p, side))
                h = side.read_text()
                obj = json.loads(checked(p, h))
                require((obj["source"], obj["seed"], obj["target"], obj["checkpoint"]) ==
                        (s, k, t, digest), "unit identity")
                require(set(obj["logits"]) == set(METHODS), "methods")
                for val in obj["logits"].values():
                    x = np.asarray(val, dtype=float)
                    require(x.shape == (len(ids[t]), 2) and np.isfinite(x).all(), "logits")
                files[str(p.relative_to(w))] = h
            require(set(folder.iterdir()) == expected, "unexpected predictions")
    return dump(dict(assets=assets, files=files, units=60, outputs=120))


def freeze(w):
    r = receipt(w)
    prep = r / "prepare.json"
    snap = json.loads(prep.read_bytes())["snapshot"]
    ds, raw = snap["dataset"], Path(snap["raw"])
    restrict_self([prep, w / "graphs", w / "sources", w / "predictions",
                   *inputs(ds, raw), *CODE], [w / "seal", r / "blind"],
                  [label(raw, ds), *[shard(w, s) for s in DOM]], "freeze")
    digest = publish(w / "seal/blind_manifest.json", manifest(w, ds, raw))
    publish(r / "blind/blind.sha256", digest.encode())
    print("BLIND FREEZE", digest, flush=True)


def metrics(y, logits):
    margin = np.asarray(logits, dtype=np.float64) @ np.array([-1., 1.])
    # Mann-Whitney AUC with half credit for ties.
    neg = np.sort(margin[y == 0])
    pos = margin[y == 1]
    require(len(neg) and len(pos), "AUC undefined")
    auc = (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean()
    return [float(100 * ((margin >= 0) == y).mean()), float(50 * auc / len(neg)),
            float(np.logaddexp(0, (1 - 2*y) * margin).mean())]


def reports(w, ds, raw, data):
    ids = indices(ds)
    labels = []
    for t in DOM:
        info = private_info(w, t, data["assets"])
        require(info["ids"] == ids[t].tolist(), "label order")
        require(stat.S_IMODE(shard(w, t).stat().st_mode) == 0o600, "shard permissions")
        y = read_labels(ds, raw, ids[t], sum(map(len, ids)))
        require(np.array_equal(y, np.load(io.BytesIO(checked(shard(w, t), info["sha"])))),
                "raw labels changed")
        labels.append(y)
    table, S, H = BASE[ds]
    result = dict(dataset=ds, units=60, outputs=120, metrics=["ACC %", "AUC %", "NLL"],
                  DisRFM=dict(table=table, S=S, H=H), methods={})
    lines = [f"# GraphCPF V15.1 · {ds} Edge Shift", "",
             "Five seeds per direction. Macro averages weight all 12 directions equally.",
             f"DisRFM Table {table} reports S at {S:.2f}% and H at {H:.2f}% ACC.",
             "Cross-protocol differences are descriptive percentage points.", ""]
    for method in METHODS:
        rows = {}
        units = {}
        lines += [f"## {method}", "", "| Direction | ACC % | AUC % | NLL |",
                  "|---|---:|---:|---:|"]
        for s in DOM:
            for t in DOM:
                if s == t:
                    continue
                key = f"{s}->{t}"
                units[key] = []
                for k in SEEDS:
                    p = pred_dir(w, s, k) / f"{t}.json"
                    obj = json.loads(checked(p, data["files"][str(p.relative_to(w))]))
                    units[key].append(metrics(labels[t], obj["logits"][method]))
                rows[key] = np.mean(units[key], 0).tolist()
        macro = np.mean(list(rows.values()), 0).tolist()
        for key, (acc, auc, nll) in [*rows.items(), ("Macro", macro)]:
            lines.append(f"| {key} | {acc:.4f} | {auc:.4f} | {nll:.6f} |")
        delta = dict(S=macro[0]-S, H=macro[0]-H)
        result["methods"][method] = dict(macro=macro, directions=rows, seeds=units, delta_pp=delta)
        lines += ["", f"Macro ACC differs from DisRFM-S by {delta['S']:+.4f} pp "
                  f"and DisRFM-H by {delta['H']:+.4f} pp.", ""]
    return {"REPORT.md": "\n".join(lines).encode(), "results_aggregate.json": dump(result)}


def score(w, ds, raw, verify):
    r = receipt(w)
    digest = (r / "blind/blind.sha256").read_text()
    require(os.readlink(w / "blind_manifest.json") == "seal/blind_manifest.json", "seal path")
    sealed = checked(w / "seal/blind_manifest.json", digest)
    require(sealed == manifest(w, ds, raw), "blind manifest mismatch")
    out = w / "reports"
    anchor = r / "score.sha256"
    if verify:
        hashes = json.loads(anchor.read_bytes())
        require(set(p.name for p in out.iterdir()) == set(hashes) ==
                {"REPORT.md", "results_aggregate.json"}, "report files")
        for name, h in hashes.items():
            checked(out / name, h)
    recomputed = reports(w, ds, raw, json.loads(sealed))
    if verify:
        require(set(recomputed) == set(hashes), "report names")
        for name, content in recomputed.items():
            require(checked(out / name, hashes[name]) == content, "rescore mismatch")
        print(f"INDEPENDENT VERIFY dataset={ds} units=60 rescored=True")
    else:
        hashes = {name: publish(out / name, b) for name, b in recomputed.items()}
        print("SCORED", publish(anchor, dump(hashes)))


def selection(value, allowed):
    vals = list(map(int, value.split(",")))
    require(len(vals) == len(set(vals)) and set(vals) <= set(allowed), "selection")
    return vals


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True, dest="command")
    for cmd in ("preflight", "prepare-sources", "adapt", "freeze", "score", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--work-dir", type=Path, required=True)
        if cmd != "freeze":
            p.add_argument("--dataset", choices=CONFIG, required=True)
            p.add_argument("--raw-dir", type=Path, required=True)
        if cmd == "adapt":
            p.add_argument("--gpu-index", type=int, required=True)
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--sources", default="0,1,2,3")
            p.add_argument("--seeds", default="0,1,2,3,4")
    a = parser.parse_args()
    w = a.work_dir.resolve()
    if a.command == "freeze":
        return freeze(w)
    ds, raw = a.dataset, a.raw_dir.resolve()
    if a.command == "preflight":
        restrict_self(inputs(ds, raw) + CODE, [], [label(raw, ds)], "preflight")
        ids, records = graphs(ds, raw)
        print("PREFLIGHT", ds, len(records), list(map(len, ids)), sha(dump(snapshot(ds, raw))))
    elif a.command == "prepare-sources":
        prepare(w, ds, raw)
    elif a.command == "adapt":
        adapt(w, ds, raw, selection(a.sources, DOM), selection(a.seeds, SEEDS), a.workers, a.gpu_index)
    else:
        score(w, ds, raw, a.command == "verify")


if __name__ == "__main__":
    main()
