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

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"
from .landlock import restrict_self
from . import methods_sota as methods
from importlib.metadata import version

VERSIONS = {
    name: version(name)
    for name in ("numpy", "scipy", "networkx", "torch", "scikit-learn", "joblib", "threadpoolctl")
}

SRC = Path(__file__).resolve().parent
INDEX = SRC.parents[2] / "data"
ROOT = SRC.parent
PLANS = {ds: ROOT / "datasets" / ds / "plan.json" for ds in ("Mutagenicity", "NCI1", "PROTEINS")}
DATA = {ds: json.loads(path.read_bytes()) for ds, path in PLANS.items()}
PINS = {ds: plan["pins"] for ds, plan in DATA.items()}
CONFIG = {ds: tuple(plan["fields"]) for ds, plan in DATA.items()}
BASE = {ds: tuple(plan["reference"][k] for k in ("table", "S", "H")) for ds, plan in DATA.items()}
CODE = [
    SRC / name
    for name in ("pipeline_sota.py", "landlock.py", "methods_sota.py", "backbone_bank.py")
]
CODE.extend(
    [
        ROOT / "run.sh",
        ROOT / "docs/EXPERIMENT_DESIGN.md",
        ROOT / "configs/plan.json",
        *PLANS.values(),
    ]
)
DOM = range(4)
SEEDS = range(5)
METHODS = tuple(f"{name}/{policy}" for name in methods.ROWS for policy in ("fixed", "selected"))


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
    return dict(
        dataset=ds,
        raw=str(raw),
        pins=PINS[ds],
        code={str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in CODE},
        python=sys.version,
        packages=VERSIONS,
    )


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
        return np.loadtxt(
            io.BytesIO(checked(raw / name, PINS[ds][name])), dtype=dtype, delimiter=","
        )

    g = load("graph_indicator") - 1
    x = load("node_labels") - int(ds == "NCI1")
    u, v = (load("A").reshape(-1, 2) - 1).T
    nodes, edges, continuous = CONFIG[ds]
    require(len(x) == len(g) and x.min() >= 0 and x.max() < nodes, "nodes")
    require(g[0] == 0 and np.isin(np.diff(g), (0, 1)).all(), "graph ids")
    require(
        min(u.min(), v.min()) >= 0 and max(u.max(), v.max()) < len(g) and (g[u] == g[v]).all(),
        "edge endpoints",
    )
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
        ix = order[offsets[i] : offsets[i + 1]]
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


def source_dir(w, s):
    return w / "sources" / str(s)


def pred_dir(w, s, t):
    return w / "predictions" / f"{s}-{t}"


def prepare_shard(w, ds, raw, s):
    path = shard(w, s)
    restrict_self(
        [label(raw, ds), *[p for p in inputs(ds, raw) if p.suffix == ".npy"]],
        [path.parent, receipt(w) / str(s)],
        [cache_path(w, s)],
        f"prepare {s}",
    )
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

    def summarize(s):
        domain = [records[i] for i in ids[s]]
        for g in domain:
            g["summary"] = methods.summary(g)
        publish(cache_path(w, s), dump(domain))

    join([child(summarize, s) for s in DOM])
    hashes = [sha(cache_path(w, s).read_bytes()) for s in DOM]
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
        source_dir(w, s).mkdir(mode=0o700)
        for t in DOM:
            if t != s:
                pred_dir(w, s, t).mkdir(mode=0o700)
    join([child(build_cache, w, ds, raw)])
    join([child(prepare_shard, w, ds, raw, s) for s in DOM])
    restrict_self(
        [w / "graphs/assets.json", r], [r], [label(raw, ds), *[shard(w, s) for s in DOM]], "prepare"
    )
    assets = json.loads((w / "graphs/assets.json").read_bytes())
    assets["sources"] = [sha((r / str(s) / "source.json").read_bytes()) for s in DOM]
    publish(r / "prepare.json", dump(assets))
    print("PREPARED", ds, flush=True)


def read_cache(w, s, assets):
    data = json.loads(checked(cache_path(w, s), assets["caches"][s]))
    return [
        {
            k: np.asarray(v, dtype=np.float64 if k in ("cont", "summary") else np.int64)
            for k, v in g.items()
        }
        for g in data
    ]


def private_info(w, s, assets):
    p = receipt(w) / str(s) / "source.json"
    return json.loads(checked(p, assets["sources"][s]))


def worker(w, ds, raw, s, t, gpu, epochs, gate):
    if os.read(gate, 1) != b"1":
        return
    os.close(gate)
    import torch._dynamo
    from . import backbone_bank as bank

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
    root = source_dir(w, s)
    allowed = [own, r / "prepare.json", r / str(s) / "source.json", *CODE, cache_path(w, s)]
    denied = [
        label(raw, ds),
        *[shard(w, u) for u in DOM if u != s],
        *[cache_path(w, u) for u in DOM if u not in (s, t)],
    ]
    out = root
    if t is not None:
        allowed.extend([root, cache_path(w, t)])
        out = pred_dir(w, s, t)
    tempfile.tempdir = str(out)
    restrict_self(allowed, [out], denied, f"source={s} destination={t}")
    assets = json.loads((r / "prepare.json").read_bytes())
    info = private_info(w, s, assets)
    require(stat.S_IMODE(own.stat().st_mode) == 0o600, "shard permissions")
    y = np.load(io.BytesIO(checked(own, info["sha"])))
    graphs_s = read_cache(w, s, assets)
    require(len(y) == len(graphs_s), "source size")
    key = (ds, s)
    if t is None:
        files = {}

        def save(name, data):
            files[name] = publish(root / name, data)

        duration = epochs if epochs is not None else (200 if len(y) >= 500 else 60)
        record = bank.source_bank(key, graphs_s, y, info["ids"], CONFIG[ds], device, duration, save)
        record.update(
            source=s,
            files=files,
            inputs=sha(dump(assets)),
            epochs=duration,
            gpu=gpu,
            torch=str(torch.__version__),
        )
        publish(root / "bank.sha256", publish(root / "bank.json", dump(record)).encode())
    else:
        digest = (root / "bank.sha256").read_text()
        record = json.loads(checked(root / "bank.json", digest))
        require(record["source"] == s and record["inputs"] == sha(dump(assets)), "bank identity")

        def load(name):
            return checked(root / name, record["files"][name])

        target = read_cache(w, t, assets)
        for j, pred in bank.deploy(key, graphs_s, y, CONFIG[ds], device, record, target, t, load):
            unit = dict(source=s, target=t, seed=j, bank=digest, probabilities=pred)
            dest = out / f"{j}.json"
            publish(dest.with_suffix(".sha256"), publish(dest, dump(unit)).encode())
        print("SEALED", ds, s, t, flush=True)


def gpu_identity(index):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=pci.bus_id,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    pci, uuid, memory, util = map(str.strip, result.split(","))
    print(f"GPU PCI={pci} UUID={uuid} memory={memory}MiB utilization={util}%", flush=True)
    busy = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    require(
        pci and uuid.startswith("GPU-") and int(memory) < 512 and int(util) <= 5 and not busy,
        "selected GPU busy or unknown",
    )
    return uuid


def validate_assets(w, ds, raw):
    assets = json.loads((receipt(w) / "prepare.json").read_bytes())
    require(assets["snapshot"] == snapshot(ds, raw), "input snapshot changed")
    checked(w / "graphs/assets.json", sha(dump({k: assets[k] for k in ("snapshot", "caches")})))
    for s in DOM:
        checked(cache_path(w, s), assets["caches"][s])
    return assets


def run(w, ds, raw, sources, workers, gpu_index, epochs=None):
    require(workers > 0 and not (w / "blind_manifest.json").exists(), "invalid or frozen run")
    gpu = gpu_identity(gpu_index) if gpu_index is not None else None
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu or ""
    # CUDA workers import PyTorch only after fork. CPU tests may share library pages.
    if not gpu:
        import torch._dynamo
        from . import backbone_bank  # Share CPU split libraries across test processes.

        require(not torch.cuda.is_initialized(), "CUDA initialized before fork")
    jobs = [(s, t) for s in sources for t in DOM if s != t]
    gates = []
    try:
        # Children cannot inherit the coordinator's tighter, irreversible Landlock rules.
        for phase in ("A", "B"):
            for s, target in [(s, None) for s in sources] if phase == "A" else jobs:
                rd, wr = os.pipe()

                def gated():
                    os.close(wr)
                    for _, _, prior in gates:
                        os.close(prior)
                    worker(w, ds, raw, s, target, gpu, epochs, rd)

                pid = child(gated)
                os.close(rd)
                gates.append((phase, pid, wr))
        restrict_self(
            [receipt(w) / "prepare.json", w / "graphs", *CODE, *inputs(ds, raw)],
            [],
            [label(raw, ds), *[shard(w, s) for s in DOM]],
            "blind coordinator",
        )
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
                print("SOURCE READY", ds, sources, flush=True)
    finally:
        for _, pid, wr in gates:
            os.close(wr)
            os.waitpid(pid, 0)


def manifest(w, ds, raw):
    assets = validate_assets(w, ds, raw)
    ids = indices(ds)
    files = {}
    require({p.name for p in (w / "sources").iterdir()} == {str(s) for s in DOM}, "banks")
    require(
        {p.name for p in (w / "predictions").iterdir()}
        == {f"{s}-{t}" for s in DOM for t in DOM if s != t},
        "directions",
    )
    for s in DOM:
        root = source_dir(w, s)
        digest = (root / "bank.sha256").read_text()
        bank = json.loads(checked(root / "bank.json", digest))
        files[str((root / "bank.json").relative_to(w))] = digest
        require(bank["source"] == s and bank["inputs"] == sha(dump(assets)), "bank identity")
        require(
            set(bank["selected"]) == set(methods.ROWS)
            and all(i in methods.ROWS[k] for k, i in bank["selected"].items()),
            "selector",
        )
        groups = {f"{role}-{j}" for role in ("oof", "final") for j in SEEDS}
        if "proxy-0" in bank["plan"]:
            groups.update(("proxy-0", "proxy-1"))
        require(set(bank["plan"]) == groups, "splits")
        require(bank["fallback"] or len(groups) == 12, "missing proxy")
        require(not bank["fallback"] or not any(bank["selected"].values()), "fallback")
        all_rows = list(range(len(ids[s])))
        held = []
        for group, split in bank["plan"].items():
            require(sorted(split["R"] + split["held"] + split["target"]) == all_rows, "partition")
            if group.startswith("oof"):
                held.extend(split["held"])
            if group.startswith("final"):
                require(split["R"] == all_rows, "final training rows")
        require(sorted(held) == all_rows, "OOF coverage")
        expected = {f"{g}-{i}.npz" for g in groups for i in range(4)}
        require(
            set(bank["files"]) == expected
            and {p.name for p in root.iterdir()} == expected | {"bank.json", "bank.sha256"},
            "bank files",
        )
        for name, h in bank["files"].items():
            checked(root / name, h)
            files[str((root / name).relative_to(w))] = h
        for t in DOM:
            if s == t:
                continue
            folder = pred_dir(w, s, t)
            expected = set()
            for k in SEEDS:
                p = folder / f"{k}.json"
                side = p.with_suffix(".sha256")
                expected.update((p, side))
                h = side.read_text()
                obj = json.loads(checked(p, h))
                require(
                    (obj["source"], obj["seed"], obj["target"], obj["bank"]) == (s, k, t, digest),
                    "unit identity",
                )
                require(set(obj["probabilities"]) == set(METHODS), "methods")
                for val in obj["probabilities"].values():
                    x = np.asarray(val, dtype=float)
                    require(
                        x.shape == (len(ids[t]),) and ((x >= 0) & (x <= 1)).all(), "probabilities"
                    )
                files[str(p.relative_to(w))] = h
            require(set(folder.iterdir()) == expected, "unexpected predictions")
    return dump(dict(assets=assets, files=files, units=60, outputs=60 * len(METHODS)))


def freeze(w):
    r = receipt(w)
    prep = r / "prepare.json"
    snap = json.loads(prep.read_bytes())["snapshot"]
    ds, raw = snap["dataset"], Path(snap["raw"])
    restrict_self(
        [prep, w / "graphs", w / "sources", w / "predictions", *inputs(ds, raw), *CODE],
        [w / "seal", r / "blind"],
        [label(raw, ds), *[shard(w, s) for s in DOM]],
        "freeze",
    )
    digest = publish(w / "seal/blind_manifest.json", manifest(w, ds, raw))
    publish(r / "blind/blind.sha256", digest.encode())
    print("BLIND FREEZE", digest, flush=True)


def reports(w, ds, raw, data):
    ids = indices(ds)
    labels = []
    for t in DOM:
        info = private_info(w, t, data["assets"])
        require(info["ids"] == ids[t].tolist(), "label order")
        require(stat.S_IMODE(shard(w, t).stat().st_mode) == 0o600, "shard permissions")
        y = read_labels(ds, raw, ids[t], sum(map(len, ids)))
        require(
            np.array_equal(y, np.load(io.BytesIO(checked(shard(w, t), info["sha"])))),
            "raw labels changed",
        )
        labels.append(y)
    table, S, H = BASE[ds]
    result = dict(
        dataset=ds,
        units=60,
        outputs=60 * len(METHODS),
        metrics=["ACC %", "AUC %", "NLL"],
        DisRFM=dict(table=table, S=S, H=H),
        methods={},
    )
    lines = [
        f"# GraphCPF SOTA · {ds} Edge Shift",
        "",
        "Five seeds per direction. Macro averages weight all 12 directions equally.",
        f"DisRFM Table {table} reports S at {S:.2f}% and H at {H:.2f}% ACC.",
        "Cross-protocol differences are descriptive percentage points.",
        "",
    ]
    result["selected"] = {}
    for s in DOM:
        path = source_dir(w, s) / "bank.json"
        result["selected"][str(s)] = json.loads(
            checked(path, data["files"][str(path.relative_to(w))])
        )["selected"]
    units_data = {}
    for s in DOM:
        for t in DOM:
            if t == s:
                continue
            for k in SEEDS:
                path = pred_dir(w, s, t) / f"{k}.json"
                units_data[s, t, k] = json.loads(
                    checked(path, data["files"][str(path.relative_to(w))])
                )["probabilities"]
    summary = [
        "| System | Fixed ACC % | Selected ACC % | Fixed ΔS / ΔH (pp) | Selected ΔS / ΔH (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        rows = {}
        units = {}
        lines += [f"## {method}", "", "| Direction | ACC % | AUC % | NLL |", "|---|---:|---:|---:|"]
        for s in DOM:
            for t in DOM:
                if s == t:
                    continue
                key = f"{s}->{t}"
                units[key] = []
                for k in SEEDS:
                    acc, nll, auc = methods.metrics(
                        labels[t], np.array(units_data[s, t, k][method])
                    )
                    units[key].append([100 * acc, 100 * auc, nll])
                rows[key] = np.mean(units[key], 0).tolist()
        macro = np.mean(list(rows.values()), 0).tolist()
        for key, (acc, auc, nll) in [*rows.items(), ("Macro", macro)]:
            lines.append(f"| {key} | {acc:.4f} | {auc:.4f} | {nll:.6f} |")
        delta = dict(S=macro[0] - S, H=macro[0] - H)
        result["methods"][method] = dict(
            macro=macro, directions=rows, seeds=units, delta_pp=delta, win=macro[0] > max(S, H)
        )
        lines += [
            "",
            f"Macro ACC differs from DisRFM-S by {delta['S']:+.4f} pp "
            f"and DisRFM-H by {delta['H']:+.4f} pp.",
            "",
        ]
    for name in methods.ROWS:
        a, b = (
            result["methods"][f"{name}/{policy}"]["macro"][0] for policy in ("fixed", "selected")
        )
        summary.append(
            f"| {name} | {a:.4f} | {b:.4f} | {a - S:+.4f} / {a - H:+.4f} | {b - S:+.4f} / {b - H:+.4f} |"
        )
    lines[6:6] = summary + [""]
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
        require(
            set(p.name for p in out.iterdir())
            == set(hashes)
            == {"REPORT.md", "results_aggregate.json"},
            "report files",
        )
        for name, h in hashes.items():
            checked(out / name, h)
    recomputed = reports(w, ds, raw, json.loads(sealed))
    if verify:
        require(set(recomputed) == set(hashes), "report names")
        for name, content in recomputed.items():
            require(checked(out / name, hashes[name]) == content, "rescore mismatch")
        print(f"INDEPENDENT VERIFY dataset={ds} rescored=True units=60 outputs={60 * len(METHODS)}")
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
    for cmd in ("preflight", "prepare-sources", "run", "freeze", "score", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--work-dir", type=Path, required=True)
        if cmd != "freeze":
            p.add_argument("--dataset", choices=CONFIG, required=True)
            p.add_argument("--raw-dir", type=Path, required=True)
        if cmd == "run":
            p.add_argument("--gpu-index", type=int, required=True)
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--sources", default="0,1,2,3")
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
    elif a.command == "run":
        run(w, ds, raw, selection(a.sources, DOM), a.workers, a.gpu_index)
    else:
        score(w, ds, raw, a.command == "verify")


if __name__ == "__main__":
    main()
