"""Edge Shift runner. Run each CLI command in a fresh Linux process."""

import os
import sys

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1")
sys.dont_write_bytecode = True

import time
import signal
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
from . import methods_v4 as methods
from importlib.metadata import distribution, distributions, version

VERSIONS = {
    name: version(name)
    for name in (
        "numpy",
        "scipy",
        "networkx",
        "torch",
        "scikit-learn",
        "joblib",
        "threadpoolctl",
    )
}

VERSIONS.update({d.name: d.version for d in distributions()
                 if d.name and d.name.startswith(("nvidia-", "triton"))})
INTERPRETER = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()

DEPENDENCIES = {
    name: hashlib.sha256(distribution(name).read_text("RECORD").encode()).hexdigest()
    for name in VERSIONS
}

SRC = Path(__file__).resolve().parent
INDEX = SRC.parents[2] / "data"
ROOT = SRC.parent
DATA = {
    "Mutagenicity": {
        "pins": {
            "Mutagenicity_A.txt": "ae85e22b4b898ebd819d2ed3adc8f06a7bf1cda746b333086472d19b36711145",
            "Mutagenicity_edge_labels.txt": "bf8e783386ac22e6033bbce56d765c0a4336649bd590a6f1e467b27b549f2114",
            "Mutagenicity_graph_indicator.txt": "88b2d83ff10fad75b3280654061e965976f74e75620058c371ed23567236b4bc",
            "Mutagenicity_node_labels.txt": "b429ec418c831d02dc3088b2fe08d11214627850d2bbdacfa9797c0510e70ae7",
            "idx_Mutagenicity_0.npy": "3851c87429bccf05241cefe1599350f0e39fa9903b35966915f6388a2dc764c9",
            "idx_Mutagenicity_1.npy": "4539b47175179d94a03ac03b3499e5f259150585cce8715ca690f2f61ae8806b",
            "idx_Mutagenicity_2.npy": "0cc8c27db27cd8133de90591e37f2b152460182858c65c8f66c3b1e351b3c15b",
            "idx_Mutagenicity_3.npy": "dd20a9dbbcd7d083a37cf8ecf25e1313bdca88b5b24e58236841d2ae83809d48",
        },
        "reference": {"table": 22, "S": 74.68, "H": 74.32},
        "fields": [14, 3, False],
    },
    "NCI1": {
        "pins": {
            "NCI1_A.txt": "2c028eda59a5fe96e2265a63d9ac236901bd9a7dc658498be13cd704a703076d",
            "NCI1_graph_indicator.txt": "ffe5acfa754b057d5ce0dc725c5aadb631628161886cc040d38c719635257dc5",
            "NCI1_node_labels.txt": "dc0a22b6cbff0c939de00373e823977ba32b358f560e4288d7602f7b51407ee2",
            "idx_NCI1_0.npy": "b4213925bcbdbc8ff8d97e73491361cea837892385a01b4eb55ad3d446eed2b8",
            "idx_NCI1_1.npy": "6f78c32b047d77340659c9d0a1cd960c4f9eac6555383d368d8d412c46f0271f",
            "idx_NCI1_2.npy": "4a154448c13d839cab7a4c628fc04b912ae51adc307d75d65b3b0eb1405370fa",
            "idx_NCI1_3.npy": "adc00d80aceefe02334ccf635fbc553ff973d47d43527767a18555618fdcd5da",
        },
        "reference": {"table": 20, "S": 68.99, "H": 69.7},
        "fields": [37, 0, False],
    },
    "PROTEINS": {
        "pins": {
            "PROTEINS_A.txt": "4c4b33e272fc95cac6d27ed6d5d12b9a852c8610e91fff59f8f0dbdd5a20df67",
            "PROTEINS_graph_indicator.txt": "8d4ff1e852a5c28561e9bffb44cf9490bc552b13a3b6156dd12dc7f44e9afc4a",
            "PROTEINS_node_attributes.txt": "54eef829abb37e458a5fbf3a3c581e48e5810e220463c2cd951856b9ceb08f07",
            "PROTEINS_node_labels.txt": "f758e8ad3d6e3c026b50833d75f6f90735b94eb3345e4243707f495ca8afea8d",
            "idx_PROTEINS_0.npy": "15efc5669142619fcde99efadd676c39a64230fa527920ebad6b295b9eae0363",
            "idx_PROTEINS_1.npy": "f56835ca9f8705f1c57eae8907146b94bfdb0358732eac081cc00b44a31771a0",
            "idx_PROTEINS_2.npy": "96885b7aea84d74a9cd7dd996c444dd23dc6e985d481cbe9bd852ae317e7eb0d",
            "idx_PROTEINS_3.npy": "1e403ed63dd28ddf9658bb8452ce11a38f98ff8290e5c004c165859ef1a4b643",
        },
        "reference": {"table": 18, "S": 73.73, "H": 75.38},
        "fields": [3, 0, True],
    },
}
PINS = {ds: plan["pins"] for ds, plan in DATA.items()}
CONFIG = {ds: tuple(plan["fields"]) for ds, plan in DATA.items()}
BASE = {
    ds: tuple(plan["reference"][k] for k in ("table", "S", "H"))
    for ds, plan in DATA.items()
}
CODE = [
    SRC / name
    for name in ("pipeline_v4.py", "landlock.py", "methods_v4.py", "backbone_v4.py")
]
CODE.append(ROOT / "run.sh")
DOM = range(4)
SEEDS = range(5)
METHODS = tuple(f"{name}/{policy}" for name in methods.ACTIVE for policy in ("fixed",))


DEADLINE = None
LOCKED = None


def arm():
    if DEADLINE is not None:
        left = DEADLINE - time.time()
        if left <= 0:
            raise TimeoutError("3300 second campaign deadline")
        signal.setitimer(signal.ITIMER_REAL, left)


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def dump(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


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
    snap = dict(
        dataset=ds,
        raw=str(raw),
        pins=PINS[ds],
        deadline=DEADLINE,
        code={str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in CODE},
        python=sys.version,
        interpreter=INTERPRETER,
        packages=VERSIONS,
        dependencies=DEPENDENCIES,
        plans=DATA,
    )
    require(LOCKED is None or sha(dump(snap)) == LOCKED, "preflight mismatch")
    return snap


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
        min(u.min(), v.min()) >= 0
        and max(u.max(), v.max()) < len(g)
        and (g[u] == g[v]).all(),
        "edge endpoints",
    )
    if edges:
        ea = load("edge_labels")
        require(len(ea) == len(u) and ea.min() >= 0 and ea.max() < edges, "edge types")
    if continuous:
        cont = load("node_attributes", np.float64).reshape(-1, 1)
        require(
            len(cont) == len(x) and np.isfinite(cont).all(), "continuous attributes"
        )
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
    require(
        np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(records))),
        "coverage",
    )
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
        [*[p for p in inputs(ds, raw) if p.suffix == ".npy"], label(raw, ds)],
        [path.parent, receipt(w) / str(s)],
        [cache_path(w, s)],
        f"prepare {s}",
    )
    ids = indices(ds)
    y = read_labels(ds, raw, ids[s], sum(map(len, ids)))
    stream = io.BytesIO()
    np.save(stream, y)
    digest = publish(path, stream.getvalue())
    publish(
        receipt(w) / str(s) / "source.json", dump(dict(ids=ids[s].tolist(), sha=digest))
    )


def child(fn, *args):
    sys.stdout.flush()
    pid = os.fork()
    if not pid:
        try:
            arm()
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
            # Restore raw NCI1 categories for keys while keeping zero-based embedding indices.
            typed = dict(g, x=[x + 1 for x in g["x"]]) if ds == "NCI1" else g
            g["motifs"] = [list(c.items()) for c in methods.motifs(typed)]
            g["local"] = [list(c.items()) for c in methods.local_counts(typed)]
        publish(cache_path(w, s), dump(domain))

    join([child(summarize, s) for s in DOM])
    hashes = [sha(cache_path(w, s).read_bytes()) for s in DOM]
    publish(
        w / "graphs" / "assets.json",
        dump(dict(snapshot=snapshot(ds, raw), caches=hashes)),
    )


def prepare(w, ds, raw):
    require(not w.exists() or not any(w.iterdir()), "use empty work directory")
    w.mkdir(parents=True, exist_ok=True, mode=0o700)
    w.chmod(0o700)
    r = receipt(w)
    r.mkdir(mode=0o700)
    (r / "scoring").mkdir(mode=0o700)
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
        [w / "graphs/assets.json", r],
        [r],
        [label(raw, ds), *[shard(w, s) for s in DOM]],
        "prepare",
    )
    assets = json.loads((w / "graphs/assets.json").read_bytes())
    assets["sources"] = [sha((r / str(s) / "source.json").read_bytes()) for s in DOM]
    publish(r / "prepare.json", dump(assets))
    for s in DOM:
        publish(r / str(s) / "permit.json", dump(permit(assets, s)))
    print("PREPARED", ds, flush=True)


def permit(assets, s):
    # No other source receipt or fitted state is visible to this task.
    return dict(
        inputs=sha(dump(assets)),
        caches=assets["caches"],
        source=assets["sources"][s],
        index=s,
    )


def read_cache(w, s, assets):
    data = json.loads(checked(cache_path(w, s), assets["caches"][s]))

    def nested(x):
        return tuple(map(nested, x)) if isinstance(x, list) else x

    for g in data:
        counts = {field: g.pop(field) for field in ("motifs", "local")}
        for k, v in g.items():
            g[k] = np.asarray(
                v, dtype=np.float64 if k in ("cont", "summary") else np.int64
            )
        for field, blocks in counts.items():
            g[field] = [{nested(k): v for k, v in c} for c in blocks]
    return data


def private_info(w, s, assets):
    p = receipt(w) / str(s) / "source.json"
    return json.loads(checked(p, assets["sources"][s]))


def schedule(n):
    return 180 if n >= 500 else 60


def worker(w, ds, raw, s, t, gpu, gate):
    if os.read(gate, 1) != b"1":
        return
    os.close(gate)
    import torch._dynamo
    from . import backbone_v4 as bank

    device = "cuda" if gpu else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if gpu:
        torch.cuda.init()
        actual = (
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
        )
        require(actual == gpu.removeprefix("GPU-").lower(), "GPU identity")
    r = receipt(w)
    own = shard(w, s)
    root = source_dir(w, s)
    allowed = [
        own,
        r / str(s) / "permit.json",
        r / str(s) / "source.json",
        *CODE,
        cache_path(w, s),
    ]
    denied = [
        label(raw, ds),
        *[shard(w, u) for u in DOM if u != s],
        r / "prepare.json",
        *[r / str(u) / "permit.json" for u in DOM if u != s],
        *[r / str(u) / "source.json" for u in DOM if u != s],
        *[source_dir(w, u) / "bank.json" for u in DOM if u != s and t is not None],
        *[cache_path(w, u) for u in DOM if u not in (s, t)],
    ]
    out = root
    if t is not None:
        allowed.extend([root, cache_path(w, t)])
        out = pred_dir(w, s, t)
    tempfile.tempdir = str(out)
    restrict_self(allowed, [out], denied, f"source={s} destination={t}")
    assets = json.loads((r / str(s) / "permit.json").read_bytes())
    require(assets["index"] == s, "source permit")
    info = json.loads(checked(r / str(s) / "source.json", assets["source"]))
    require(
        stat.S_IMODE(own.parent.stat().st_mode) == 0o700
        and stat.S_IMODE(own.stat().st_mode) == 0o600,
        "shard permissions",
    )
    y = np.load(io.BytesIO(checked(own, info["sha"])))
    graphs_s = read_cache(w, s, assets)
    require(len(y) == len(graphs_s), "source size")
    key = (ds, s)
    if t is None:
        files = {}

        def save(name, data):
            files[name] = publish(root / name, data)

        duration = schedule(len(y))
        record = bank.source_bank(
            key, graphs_s, y, info["ids"], CONFIG[ds], device, duration, save
        )
        record.update(
            source=s,
            files=files,
            inputs=assets["inputs"],
            epochs=duration,
            learning_rates=[bank.learning_rate(e, duration) for e in range(1,duration+1)],
            averaging_epochs=list(range(4*duration//5+1,duration+1)),
            gpu=gpu,
            torch=str(torch.__version__),
        )
        publish(
            root / "bank.sha256", publish(root / "bank.json", dump(record)).encode()
        )
    else:
        digest = (root / "bank.sha256").read_text()
        record = json.loads(checked(root / "bank.json", digest))
        require(
            record["source"] == s and record["inputs"] == assets["inputs"],
            "bank identity",
        )

        def load(name):
            return checked(root / name, record["files"][name])

        target = read_cache(w, t, assets)
        for j, pred, diagnostics in bank.deploy(
            key, graphs_s, y, CONFIG[ds], device, record, target, t, load
        ):
            unit = dict(
                source=s,
                target=t,
                seed=j,
                bank=digest,
                probabilities=pred,
                diagnostics=diagnostics,
            )
            dest = out / f"{j}.json"
            publish(dest.with_suffix(".sha256"), publish(dest, dump(unit)).encode())
        print("SEALED", ds, s, t, flush=True)


def gpu_identity(index):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=name,pci.bus_id,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    model, pci, uuid, memory, util = map(str.strip, result.split(","))
    print(
        f"GPU PCI={pci} UUID={uuid} memory={memory}MiB utilization={util}%", flush=True
    )
    busy = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uuid,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    print(f"GPU compute processes={busy or 'none'}", flush=True)
    require(
        "RTX 4080 SUPER" in model
        and pci
        and uuid.startswith("GPU-")
        and int(memory) < 512
        and int(util) <= 5
        and not busy,
        "selected GPU busy or unknown",
    )
    return uuid


def validate_assets(w, ds, raw):
    assets = json.loads((receipt(w) / "prepare.json").read_bytes())
    require(assets["snapshot"] == snapshot(ds, raw), "input snapshot changed")
    checked(
        w / "graphs/assets.json",
        sha(dump({k: assets[k] for k in ("snapshot", "caches")})),
    )
    for s in DOM:
        checked(receipt(w) / str(s) / "permit.json", sha(dump(permit(assets, s))))
        checked(cache_path(w, s), assets["caches"][s])
    return assets


def run(w, ds, raw, sources, workers, gpu_index):
    require(
        workers > 0 and not (w / "blind_manifest.json").exists(),
        "invalid or frozen run",
    )
    require(sources == list(DOM) and 1 <= workers <= 4, "full source matrix required")
    gpu = gpu_identity(gpu_index) if gpu_index is not None else None
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu or ""
    # CUDA workers import PyTorch only after fork. CPU tests may share library pages.
    if not gpu:
        import torch._dynamo
        from . import backbone_v4  # Share CPU split libraries across test processes.

        require(not torch.cuda.is_initialized(), "CUDA initialized before fork")
    jobs = [(s, (s + offset) % 4) for offset in (1, 2, 3) for s in sources]
    timings = {}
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
                    worker(w, ds, raw, s, target, gpu, rd)

                pid = child(gated)
                os.close(rd)
                gates.append((phase, pid, wr))
        restrict_self(
            [
                receipt(w) / "prepare.json",
                *[receipt(w) / str(s) / "permit.json" for s in DOM],
                w / "graphs",
                *CODE,
                *inputs(ds, raw),
            ],
            [receipt(w) / "blind"],
            [label(raw, ds), *[shard(w, s) for s in DOM]],
            "blind coordinator",
        )
        validate_assets(w, ds, raw)
        for phase in ("A", "B"):
            phase_start = time.time()
            while gates and gates[0][0] == phase:
                active = []
                while gates and gates[0][0] == phase and len(active) < workers:
                    _, pid, wr = gates.pop(0)
                    os.write(wr, b"1")
                    os.close(wr)
                    active.append(pid)
                join(active)
            timings[phase] = time.time() - phase_start
            print(f"phase={phase} seconds={time.time() - phase_start:.3f}", flush=True)
            if phase == "A":
                print("SOURCE READY", ds, sources, flush=True)
        timings["elapsed"] = time.time() - (DEADLINE - 3300)
        publish(receipt(w) / "blind/timing.json", dump(timings))
    finally:
        for _, pid, wr in gates:
            os.close(wr)
            os.waitpid(pid, 0)


def validate_solvers(records, expected):
    require(
        len(records) == expected
        and all(a["status"] == 0 and 0 <= a["iterations"] <= 5000 for a in records),
        "solver records",
    )


def validate_member(payload, sizes, total, config):
    n = len(sizes)
    with np.load(io.BytesIO(payload), allow_pickle=False) as a:
        rank = a["P"].shape[1]
        epochs = schedule(total)
        require(a["n0"] == np.median(sizes) and a["cap"] == sizes.max()
                and a["epochs"] == epochs and a["averaged"] == epochs - 4*epochs//5,
                "readout and average")
        nodes, edges, continuous = config
        params = {"nodes.weight": (nodes,128), "head.weight": (2,384), "head.bias": (2,)}
        if edges:
            params["edge.weight"] = (edges,128)
        if continuous:
            params["cont.weight"] = (128,1)
        for i in range(3):
            for j in (0,2,3):
                params[f"layers.{i}.{j}.weight"] = (128,) if j == 3 else (128,128)
                params[f"layers.{i}.{j}.bias"] = (128,)
        require({k[4:] for k in a if k.startswith("net.")} == set(params), "state keys")
        for key, shape in params.items():
            param = a["net."+key]
            require(param.dtype == np.float32 and param.shape == shape and np.isfinite(param).all(), "averaged state")
        shapes = dict(
            P=(128, rank),
            L=(128, rank),
            mu=(128,),
            W=(total, rank, rank),
            C=(total, rank, rank),
            means=(total, rank),
            x=(total, 384),
            w=(385,),
            u=(total, 640),
            wu=(641,),
            rms=(5,),
            offset=(n,),
            headfold=(n,),
            solver_status=(6,),
            iterations=(6,),
            scale=(), stats=(2,1) if continuous else (0,),
        )
        require(
            rank <= 16 and all((value := a[k]).shape == shape and np.isfinite(value).all() for k, shape in shapes.items()),
            "member shapes",
        )
        require(
            set(a["headfold"]) == set(range(4))
            and not a["solver_status"].any()
            and ((a["iterations"] >= 0) & (a["iterations"] <= 5000)).all(),
            "member fits",
        )
        return int(rank >= 2)


def validate_prior(prior, bank, t):
    counts = np.asarray(prior["counts"])
    lengths = np.array([len(bank["plan"][f"oof-{j}"]["held"]) for j in SEEDS])
    w = lengths / lengths.sum()
    require(counts.shape == (5,2) and counts.dtype.kind in "iu" and counts.min() >= 0
            and np.array_equal(counts.sum(1), lengths)
            and prior["weights"] == w.tolist(), "fold matching")
    pi = counts[:,1].sum() / lengths.sum()
    require(prior["pi"] == pi, "source prior")
    reason = None
    if t < 2 or counts.min() < 2:
        reason = "insufficient counts"
    elif not 0.02 <= pi <= 0.98:
        reason = "extreme source prior"
    else:
        cj, var, means = (np.asarray(prior[k]) for k in ("cj","sample_variances","target_means"))
        require(cj.shape == var.shape == (5,2) and means.shape == (5,)
                and np.all((0 <= cj) & (cj <= 1)) and np.all((0 <= means) & (means <= 1))
                and np.all((0 <= var) & (var <= .5)) and 0 <= prior["variance"] <= .25/(t-1),
                "U statistics")
        c = w @ cj
        V = w**2 @ (var/counts)
        mj = means - cj @ np.array([1-pi,pi])
        d = c[1]-c[0]
        for key, ref in dict(c=c,V=V,d=d,mj=mj,m=w@mj,target=w@means).items():
            require(np.shape(prior[key]) == np.shape(ref) and
                    np.allclose(prior[key], ref, rtol=0, atol=1e-12), "U "+key)
        if d <= 1.5*np.sqrt(V.sum()):
            reason = "weak separation"
    expected = dict(prior, Q=None, q=None, passes=[], reason=reason, F=None,
                    s=None, balanced=None, endpoint=None, agree=None, unanimous_votes=None,
                    d_eff=None, d_r=None, v=None)
    if reason is None:
        methods.policy(expected)
    elif reason != "weak separation":
        require(all(prior[k] is None for k in ("cj","c","V","d","m","mj","target",
                "variance","sample_variances","target_means")), "unavailable statistics")
    require(expected == prior, "prior policy")


def validate_diagnostics(diag, bank, k, t, ranks, probabilities):
    require(set(diag["standard_errors"]) == set(methods.ACTIVE), "standard errors")
    validate_prior(diag["prior"], bank, t)
    for name, cols in methods.ACTIVE.items():
        lam, e = diag["weights"][name], diag["standard_errors"][name]
        require(
            len(lam) == len(e) == len(cols)
            and all(0 <= x <= 1 for x in lam)
            and all(x >= 0 for x in e),
            "fusion",
        )
        change = diag["changes"][name]
        z = np.asarray(change["logits"], float)
        require(z.shape == (t,), "logit shape")
        details = methods.action(z, diag["prior"])
        prob = methods.probability(z + details["delta"])
        details.update(logits=z.tolist(), post_mean=prob.mean(), pre=(z>=0).mean(),
                       post=(prob>=.5).mean(), flips=int(((z>=0)!=(prob>=.5)).sum()))
        require(change == details and probabilities[name+"/fixed"] == prob.tolist(),
                "prior action")
    validate_solvers(diag["oof_solvers"], 2 + sum(ranks[f"oof-{j}"] for j in SEEDS))
    validate_solvers(diag["final_solvers"], ranks[f"final-{k}"])


def validate_transform(model, sizes):
    blocks = model["blocks"]
    width = 2 * sum(map(len, blocks))
    boundary = 2 * sum(min(len(block),128) for block in blocks)
    idx, keep = model["idx"], model["keep"]
    core = sum(i < boundary for i in idx)
    require(model["cap"] == sizes.max() and model["core"] == core
            and model["extension"] == len(idx)-core
            and idx == sorted(set(idx)) and all(0 <= i < width for i in idx)
            and len(model["mu"]) == len(model["sd"]) == len(idx)
            and all(0 <= u <= 1 for u in model["mu"])
            and all(.1 <= sd <= .5 + 1e-12 for sd in model["sd"])
            and np.shape(model["cuts"]) == (48,9)
            and keep == sorted(set(keep)) and all(0 <= i < 432 for i in keep)
            and len(model["freq"]) == len(keep) and all(0 < f < 1 for f in model["freq"]),
            "motif transform")


def manifest(w, ds, raw):
    assets = validate_assets(w, ds, raw)
    ids = indices(ds)
    files = {}
    require(
        {p.name for p in (w / "sources").iterdir()} == {str(s) for s in DOM}, "banks"
    )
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
        require(
            bank["source"] == s and bank["inputs"] == sha(dump(assets)), "bank identity"
        )
        groups = {f"{role}-{j}" for role in ("oof", "final") for j in SEEDS}
        require(set(bank["plan"]) == groups, "splits")
        require(
            len(bank["temperatures"]) == 3
            and all(0.1 <= a <= 3 for a in bank["temperatures"]),
            "temperatures",
        )
        epochs = schedule(len(ids[s]))
        rates = [5e-5 + 9.5e-4*(1+np.cos(np.pi*max(0, 2*e/epochs-1)))/2
                 for e in range(1,epochs+1)]
        require(bank["epochs"] == epochs and bank["learning_rates"] == rates
                and bank["averaging_epochs"] == list(range(4*epochs//5+1,epochs+1)),
                "training schedule")
        require(dump(bank) == (root / "bank.json").read_bytes(), "canonical bank")
        all_rows = list(range(len(ids[s])))
        sizes = np.array([len(g["x"]) for g in json.loads(cache_path(w,s).read_bytes())])
        require(len(sizes) == len(all_rows), "graph sizes")
        held = []
        for group, split in bank["plan"].items():
            require(sorted(split["R"] + split["held"]) == all_rows, "partition")
            require(
                split["R"] == sorted(split["R"])
                and split["held"] == sorted(split["held"]),
                "fold order",
            )
            local, dictionary = split["local"], split["dictionary"]
            require(
                len(local["blocks"]) == 3
                and len(dictionary["blocks"]) == methods.radii(len(all_rows))
                and len(split["theta"])
                == len(dictionary["keep"]) + len(dictionary["idx"]),
                "dictionary",
            )
            validate_transform(dictionary, sizes[split["R"]])
            for kind, model, limit in (
                ("local", local, 256),
                ("motifs", dictionary, 128),
            ):
                n = len(split["R"])
                for radius, block in enumerate(model["blocks"]):
                    if radius == 2:
                        limit = 256
                    ordered = [(-count, methods.nested(key)) for key,count in block]
                    require(ordered == sorted(ordered) and len({k for _,k in ordered}) == len(block), "key order")
                    require(
                        len(block) <= limit
                        and all(
                            max(5, np.ceil(0.01 * n))
                            <= count
                            <= (n if kind == "local" else 0.95 * n)
                            for _, count in block
                        ),
                        "support",
                    )
            beta = local["beta"]
            require(
                beta is None or len(beta) == 1 + sum(map(len, local["blocks"])),
                "local head",
            )
            validate_solvers(split["local_solvers"], int(beta is not None))
            if group.startswith("oof"):
                require(bool(split["held"]), "empty fold")
                held.extend(split["held"])
            if group.startswith("final"):
                require(split["R"] == all_rows, "final training rows")
        require(sorted(held) == all_rows, "OOF coverage")
        expected = {f"{g}-{i}.npz" for g in groups for i in range(6)}
        require(
            set(bank["files"]) == expected
            and {p.name for p in root.iterdir()}
            == expected | {"bank.json", "bank.sha256"},
            "bank files",
        )
        ranks = dict.fromkeys(groups, 0)
        for name, h in bank["files"].items():
            payload = checked(root / name, h)
            group = name.rsplit("-", 1)[0]
            ranks[group] += validate_member(
                payload, sizes[bank["plan"][group]["R"]], len(all_rows), CONFIG[ds]
            )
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
                    (obj["source"], obj["seed"], obj["target"], obj["bank"])
                    == (s, k, t, digest),
                    "unit identity",
                )
                require(set(obj["probabilities"]) == set(METHODS), "methods")
                diag = obj["diagnostics"]
                require(
                    diag["temperatures"] == bank["temperatures"]
                    and set(diag["weights"]) == set(methods.ACTIVE)
                    and set(diag["changes"]) == set(methods.ACTIVE),
                    "diagnostics",
                )
                validate_diagnostics(diag, bank, k, len(ids[t]), ranks, obj["probabilities"])
                shared = {
                    name: diag[name]
                    for name in ("weights", "standard_errors", "prior", "oof_solvers")
                }
                if k == 0:
                    frozen = shared
                require(frozen == shared, "seed-dependent calibration")
                require(dump(obj) == p.read_bytes(), "noncanonical unit")
                for val in obj["probabilities"].values():
                    x = np.asarray(val, dtype=float)
                    require(
                        x.shape == (len(ids[t]),) and ((x >= 0) & (x <= 1)).all(),
                        "probabilities",
                    )
                files[str(p.relative_to(w))] = h
            require(set(folder.iterdir()) == expected, "unexpected predictions")
    timings = json.loads((receipt(w) / "blind/timing.json").read_bytes())
    require(
        set(timings) == {"A", "B", "elapsed"} and min(timings.values()) > 0
        and timings["A"] + timings["B"] <= timings["elapsed"] <= 3300,
        "phase elapsed",
    )
    return dump(
        dict(
            assets=assets,
            files=files,
            units=60,
            outputs=60 * len(METHODS),
            timings=timings,
        )
    )


def freeze(w, ds, raw):
    r = receipt(w)
    prep = r / "prepare.json"
    restrict_self(
        [
            prep,
            *[r / str(s) / "permit.json" for s in DOM],
            w / "graphs",
            w / "sources",
            w / "predictions",
            *inputs(ds, raw),
            *CODE,
        ],
        [w / "seal", r / "blind"],
        [label(raw, ds), *[shard(w, s) for s in DOM]],
        "freeze",
    )
    digest = publish(w / "seal/blind_manifest.json", manifest(w, ds, raw))
    publish(r / "blind/blind.sha256", digest.encode())
    publish(r / "blind" / f"{ds}.json", checked(w / "seal/blind_manifest.json", digest))
    print("BLIND FREEZE", digest, flush=True)


def reports(w, ds, raw, data):
    ids = indices(ds)
    labels = []
    for t in DOM:
        info = private_info(w, t, data["assets"])
        require(info["ids"] == ids[t].tolist(), "label order")
        require(
            stat.S_IMODE(shard(w, t).parent.stat().st_mode) == 0o700
            and stat.S_IMODE(shard(w, t).stat().st_mode) == 0o600,
            "shard permissions",
        )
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
        K=0,
        policy="fixed",
        deadline=DEADLINE,
        timings=data["timings"],
    )
    lines = [
        f"# GraphCPF SOTA v4 · {ds} Edge Shift",
        "",
        "Five seeds per direction. Macro averages weight all 12 directions equally.",
        f"DisRFM Table {table} reports S at {S:.2f}% and H at {H:.2f}% ACC.",
        "Cross-protocol differences on previously examined splits are descriptive percentage points.",
        "K=0 uses one fixed policy. Track 1 is v15_sota_v4 and Track 2 is stacked_sota_v4.",
        f"Source training took {data['timings']['A']:.3f} s and replay took {data['timings']['B']:.3f} s. Elapsed through replay was {data['timings']['elapsed']:.3f} s.",
        "",
    ]
    result["prior"] = {}
    units_data = {}
    for s in DOM:
        for t in DOM:
            if t == s:
                continue
            for k in SEEDS:
                path = pred_dir(w, s, t) / f"{k}.json"
                unit = json.loads(
                    checked(path, data["files"][str(path.relative_to(w))])
                )
                units_data[s, t, k] = unit["probabilities"]
                if k == 0:
                    prior = unit["diagnostics"]["prior"]
                    q = prior["q"]
                    truth = labels[t].mean()
                    result["prior"][f"{s}->{t}"] = dict(
                        actual=truth,
                        Q=prior["Q"],
                        Q_error=None if prior["Q"] is None else prior["Q"]-truth,
                        source=prior["pi"],
                        estimate=q,
                        error=None if q is None else q - truth,
                        sign=None if q is None else np.sign(q - prior["pi"]),
                        actual_sign=np.sign(truth - prior["pi"]),
                        abstention=prior["reason"],
                    )
    summary = [
        "| System | ACC % | AUC % | NLL | ΔS pp | ΔH pp | Win |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for method in METHODS:
        rows = {}
        units = {}
        lines += [
            f"## {method}",
            "",
            "| Direction | ACC % | AUC % | NLL | ΔACC vs Track 1 | ΔAUC vs Track 1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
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
        baseline = result["methods"].get(
            METHODS[0], dict(macro=macro, directions=rows, seeds=units)
        )
        paired = {}
        for key, (acc, auc, nll) in [*rows.items(), ("Macro", macro)]:
            ref = baseline["macro"] if key == "Macro" else baseline["directions"][key]
            paired[key] = [acc - ref[0], auc - ref[1]]
            lines.append(
                f"| {key} | {acc:.4f} | {auc:.4f} | {nll:.6f} | {acc - ref[0]:+.4f} | {auc - ref[1]:+.4f} |"
            )
        delta = dict(S=macro[0] - S, H=macro[0] - H)
        win = macro[0] > max(S, H)
        result["methods"][method] = dict(
            macro=macro,
            directions=rows,
            seeds=units,
            delta_pp=delta,
            win=win,
            paired_pp=paired,
            regressions=[k for k, v in paired.items() if v[0] < 0],
            seed_changes_pp={
                k: (np.array(v)[:, :2] - np.array(baseline["seeds"][k])[:, :2]).tolist()
                for k, v in units.items()
            },
        )
        if ds == "Mutagenicity":
            result["methods"][method]["M3"] = {
                k: dict(mean=rows[k], sample_sd=np.std(units[k], axis=0, ddof=1).tolist(),
                        minimum=np.min(units[k],axis=0).tolist(), maximum=np.max(units[k],axis=0).tolist())
                for k in ("3->0","3->1")
            }
            lines.append("")
            for key, stats in result["methods"][method]["M3"].items():
                for i, metric in enumerate(result["metrics"]):
                    lines.append(f"{key} {metric} sample SD {stats['sample_sd'][i]:.5f}, range {stats['minimum'][i]:.5f} to {stats['maximum'][i]:.5f}.")
        summary.append(
            f"| {method} | {macro[0]:.4f} | {macro[1]:.4f} | {macro[2]:.6f} | {delta['S']:+.4f} | {delta['H']:+.4f} | {win} |"
        )
        lines += [
            "",
            "ACC regressions against Track 1 by direction",
            "",
            ", ".join(k for k in rows if paired[k][0] < 0) or "None",
            "",
            "| Direction | Seed | ACC % | AUC % | NLL |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, values in units.items():
            for k, (acc, auc, nll) in enumerate(values):
                lines.append(f"| {key} | {k} | {acc:.4f} | {auc:.4f} | {nll:.6f} |")
        lines.append("")
    lines += [
        "## Prior diagnostics",
        "",
        "| Direction | Actual | Estimate | Error | Estimated / actual sign | Abstention |",
        "|---|---:|---:|---:|---|---|",
    ]
    for key, v in result["prior"].items():
        lines.append(
            f"| {key} | {v['actual']:.5f} | {v['estimate']} | {v['error']} | {v['sign']} / {v['actual_sign']} | {v['abstention'] or '-'} |"
        )
    lines.append("")
    lines[8:8] = summary + [""]
    return {
        "REPORT.md": "\n".join(lines).encode(),
        "results_aggregate.json": dump(result),
    }


def score(w, ds, raw, verify, freezes):
    r = receipt(w)
    out = w / "reports"
    # The other hosts supply copies of their external manifests over the
    # authenticated campaign channel. Digest strings alone are insufficient.
    proofs = {name: r / "blind" / f"{name}.json" for name in DATA}
    allowed = [
        *proofs.values(),
        r / "prepare.json",
        r / "blind/blind.sha256",
        r / "blind/timing.json",
        w / "seal/blind_manifest.json",
        w / "graphs",
        w / "sources",
        w / "predictions",
        *inputs(ds, raw),
        *CODE,
        label(raw, ds),
        *[shard(w, s) for s in DOM],
        *[r / str(s) / "source.json" for s in DOM],
        *[r / str(s) / "permit.json" for s in DOM],
    ]
    outputs = [out, r / "scoring"]
    restrict_self(
        allowed + (outputs if verify else []),
        [] if verify else outputs,
        [Path("/proc/version")],
        "verify" if verify else "score",
    )
    digest = (r / "blind/blind.sha256").read_text()
    require(
        set(freezes) == set(DATA)
        and freezes[ds] == digest
        and len(set(freezes.values())) == 3
        and all(len(h) == 64 and bytes.fromhex(h).hex() == h for h in freezes.values()),
        "three blind freezes required",
    )
    require(
        os.readlink(w / "blind_manifest.json") == "seal/blind_manifest.json",
        "seal path",
    )
    sealed = checked(w / "seal/blind_manifest.json", digest)

    local = json.loads(sealed)["assets"]["snapshot"]
    for name, path in proofs.items():
        proof = json.loads(checked(path, freezes[name]))
        snap = proof["assets"]["snapshot"]
        require(
            snap["dataset"] == name
            and snap["pins"] == PINS[name]
            and all(
                snap[k] == local[k]
                for k in (
                    "plans",
                    "code",
                    "deadline",
                    "packages",
                    "dependencies",
                    "python",
                    "interpreter",
                )
            )
            and proof["units"] == 60
            and proof["outputs"] == 120
            and len(proof["files"]) == 304,
            "campaign receipt",
        )
    out = w / "reports"
    anchor = r / "scoring/score.sha256"
    if verify:
        record = json.loads(anchor.read_bytes())
        hashes = record["hashes"]
        require(
            record == dict(hashes=hashes, blind=digest, freezes=freezes)
            and dump(record) == anchor.read_bytes(),
            "score receipt",
        )
        require(
            set(p.name for p in out.iterdir())
            == set(hashes)
            == {"REPORT.md", "results_aggregate.json"},
            "report files",
        )
        for name, h in hashes.items():
            checked(out / name, h)
    require(sealed == manifest(w, ds, raw), "blind manifest mismatch")
    recomputed = reports(w, ds, raw, json.loads(sealed))
    if verify:
        require(set(recomputed) == set(hashes), "report names")
        for name, content in recomputed.items():
            require(checked(out / name, hashes[name]) == content, "rescore mismatch")
        print(
            f"INDEPENDENT VERIFY dataset={ds} rescored=True units=60 outputs={60 * len(METHODS)}"
        )
    else:
        hashes = {name: publish(out / name, b) for name, b in recomputed.items()}
        print(
            "SCORED",
            publish(anchor, dump(dict(hashes=hashes, blind=digest, freezes=freezes))),
        )


def selection(value, allowed):
    vals = list(map(int, value.split(",")))
    require(len(vals) == len(set(vals)) and set(vals) <= set(allowed), "selection")
    return vals


def main():
    global DEADLINE, LOCKED
    start = time.time()
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True, dest="command")
    for cmd in ("preflight", "prepare-sources", "run", "freeze", "score", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--work-dir", type=Path, required=True)
        if cmd != "freeze":
            p.add_argument("--dataset", choices=CONFIG, required=True)
            p.add_argument("--raw-dir", type=Path, required=True)
        if cmd in ("score", "verify"):
            p.add_argument(
                "--freezes", nargs=3, metavar=("M_SHA", "N_SHA", "P_SHA"), required=True
            )
        if cmd == "run":
            p.add_argument("--gpu-index", type=int, required=True)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--sources", default="0,1,2,3")
    a = parser.parse_args()
    w = a.work_dir.resolve()
    stamp = w.with_name(w.name + ".preflight.json")
    require(
        not w.is_relative_to(ROOT.parents[1]),
        "use external work and receipt directories",
    )
    if a.command == "preflight":
        LOCKED = None
        w.parent.mkdir(parents=True, exist_ok=True)
        require(
            not receipt(w).exists() and (not w.exists() or not any(w.iterdir())),
            "fresh run required",
        )
        campaign_start = float(os.environ.get("GRAPHCPF_START", start))
        require(
            np.isfinite(campaign_start) and campaign_start <= start, "campaign start"
        )
        DEADLINE = campaign_start + 3300
    else:
        plan = json.loads(stamp.read_bytes())
        DEADLINE = plan["start"] + 3300
        LOCKED = plan["hash"]
    arm()
    if a.command != "preflight":
        require(
            plan["start"] <= start and np.isfinite(plan["start"]),
            "invalid campaign clock",
        )
        require(dump(plan) == stamp.read_bytes(), "preflight receipt")
    if a.command == "freeze":
        freeze(w, plan["dataset"], Path(plan["raw"]))
        print(
            f"freeze seconds={time.time() - start:.3f} elapsed={time.time() - DEADLINE + 3300:.3f}",
            flush=True,
        )
        return
    ds, raw = a.dataset, a.raw_dir.resolve()
    if a.command != "preflight":
        require(plan["dataset"] == ds and plan["raw"] == str(raw), "preflight identity")

    if a.command == "preflight":
        rd, wr = os.pipe()

        def preflight():
            restrict_self(inputs(ds, raw) + CODE, [], [label(raw, ds)], "preflight")
            ids, records = graphs(ds, raw)
            digest = sha(dump(snapshot(ds, raw)))
            os.write(wr, digest.encode())
            print(
                "PREFLIGHT",
                ds,
                len(records),
                list(map(len, ids)),
                digest,
            )

        join([child(preflight)])
        os.close(wr)
        digest = os.read(rd, 64).decode()
        os.close(rd)
        require(len(digest) == 64, "missing preflight digest")
        publish(
            stamp,
            dump(
                dict(
                    start=campaign_start,
                    dataset=ds,
                    raw=str(raw),
                    hash=digest,
                )
            ),
        )
    elif a.command == "prepare-sources":
        prepare(w, ds, raw)
    elif a.command == "run":
        run(w, ds, raw, selection(a.sources, DOM), a.workers, a.gpu_index)
    else:
        score(w, ds, raw, a.command == "verify", dict(zip(DATA, a.freezes)))
    print(
        f"{a.command} seconds={time.time() - start:.3f} elapsed={time.time() - DEADLINE + 3300:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
