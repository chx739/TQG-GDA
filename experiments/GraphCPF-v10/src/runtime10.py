"""Bound assets, exclusive publication and role-local Landlock.
GPU checks and fork harness adapted from GraphCPF-v8/src/isolation.py.
"""

import ctypes, resource, subprocess, traceback, fcntl, shutil, platform, stat
import json, os, sys, hashlib, io, tempfile
from pathlib import Path
from time import sleep, monotonic
import torch, numpy as np, scipy


def require(ok, reason="contract"):
    if not ok:
        raise ValueError(reason)


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
ID = os.environ["GRAPHCPF_DATASET"]
require(ID in ("Mutagenicity", "NCI1", "PROTEINS"))
PLAN = ROOT / "datasets" / ID / "plan.json"
require(Path(os.environ.get("GRAPHCPF_PLAN", PLAN)) == PLAN)
D = range(4)
I = range(3)
DIRS = [(s, t) for s in D for t in D if s != t]
KEYS = [(i, s, t) for s, t in DIRS for i in I]


def unit(i, s, t):
    return f"{i}-{ID[0]}{s}-{ID[0]}{t}"


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(p):
    require(p.resolve(strict=True) == p and p.is_file() and p.stat().st_nlink == 1, str(p))
    return p


def get(p, h=None):
    b = regular(p).read_bytes()
    require(h is None or sha(b) == h, "digest " + str(p))
    return b


def read(p, h=None):
    return json.loads(get(p, h))


def digest(p):
    return sha(get(p))


def blob(x):
    f = io.BytesIO()
    torch.save(x, f)
    return f.getvalue()


def load(p, h):
    return torch.load(io.BytesIO(get(p, h)), map_location="cpu", weights_only=True)


def publish(p, b):
    require(p.parent.resolve() == p.parent)
    fd, tmp = tempfile.mkstemp(dir=p.parent)
    with os.fdopen(fd, "wb") as f:
        f.write(b)
        f.flush()
        os.fsync(fd)
    os.link(tmp, p)
    os.unlink(tmp)
    fd = os.open(p.parent, os.O_DIRECTORY)
    os.fsync(fd)
    os.close(fd)
    return sha(b)


P = read(ROOT / "configs/runtime.json")
A = read(ROOT / "configs/plan.json")
C = read(PLAN)
require(
    C["dataset"] == ID and C["status"] == "ready" and C["dataset_code"] == A["dataset_order"].index(ID)
)
RAWROOT = Path(os.environ[C["raw_root_env"]])
require(RAWROOT.is_absolute() and RAWROOT.resolve() == RAWROOT)
RAW = RAWROOT / f"{ID}_graph_labels.txt"
EDGE = RAWROOT / f"{ID}_edge_labels.txt"
FORBIDDEN = [RAW] + ([EDGE] if EDGE.exists() else [])
PUBLIC = {REPO / k: h for k, h in C["pins"].items()}
INPUT = {RAWROOT / k: h for k, h in C["raw_sha256"].items()}
DEPS = {p: h for p, h in PUBLIC.items() if p.suffix == ".py"}
for p, h in DEPS.items():
    get(p, h)
from protection10 import allow_reads, check_denied, configure_runtime, runtime_paths


def snapshot():
    for p, h in PUBLIC.items():
        if p.suffix != ".npy" and p != REPO / C["history_score_only"]["path"]:
            get(p, h)
    return {
        str(p.relative_to(ROOT)): digest(p)
        for folder in ("scripts", "src", "tests", "configs", "docs", "datasets")
        for p in (ROOT / folder).rglob("*")
        if p.suffix in (".sh", ".py", ".json", ".md")
    }


def setup():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)


def env():
    versions = [
        platform.python_version(),
        torch.__version__,
        torch.version.cuda,
        np.__version__,
        scipy.__version__,
    ]
    abi = ctypes.CDLL(None).syscall(444, None, 0, 1)
    require(abi >= 3 and versions == P["versions"] and Path(sys.prefix).name == "bfn4jet", "runtime")
    require(
        all(
            os.environ[k] == "1"
            for k in [
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            ]
        )
        and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    )
    for p, h in DEPS.items():
        get(p, h)
    require(shutil.disk_usage(ROOT).free > 2**30)
    return dict(
        versions=versions,
        abi=abi,
        kernel=platform.release(),
        batch=64,
        domain="whole",
        cards=cards(),
        python=sys.executable,
    )


def guard(allowed, denied, out=(), cuda=False, late=()):
    allowed = set(allowed) | {PLAN}
    denied = set(denied) - allowed
    require(not set(late) & denied)
    # Concurrent siblings can be between link and unlink. Only authorised inputs
    # must be immutable and single-linked. Forbidden opens must still fail.
    for p in allowed | set(late):
        regular(p)
    devices = [Path("/dev/null")]
    if cuda:
        devices.extend(p for p in Path("/dev").glob("nvidia*") if p.is_char_device())
    rt = [
        p
        for p in runtime_paths()
        if p != Path("/dev/shm") and (cuda or not str(p).startswith("/dev/nvidia"))
    ]
    allow_reads([*rt, ROOT / "src", *allowed, *late, *out], out, devices)
    check_denied(denied)
    check_denied(allowed, os.O_WRONLY)
    for p in allowed:
        os.close(os.open(p, os.O_RDONLY | os.O_NOFOLLOW))
    if out:
        configure_runtime(out[0])
    setup()
    if cuda:
        require(
            torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3090"
        )
        buf = ctypes.create_string_buffer(32)
        require(ctypes.CDLL("libcuda.so.1").cuDeviceGetPCIBusId(buf, 32, 0) == 0)
        pci = next(x[1] for x in P["devices"] if x[2] == os.environ["CUDA_VISIBLE_DEVICES"])
        require(buf.value.decode().upper() == pci[-12:])
    return dict(allowed=len(allowed), denied=len(denied))


def cards():
    ids = list(map(int, os.environ.get("V10_GPUS", "0,1,2,3").split(",")))
    require(ids and len(set(ids)) == len(ids) and set(ids) <= set(D) and len(ids) in (1, 2, 4))
    return ids


class ResidualUtilization(ValueError):
    """Only nonzero utilization can be retried after all other gates pass."""


def gpu_gate(rows, compute, check_idle=True):
    require(
        len(rows) == 4
        and [r[:4] for r in rows] == P["devices"]
        and all(len(r) == 7 and all(x.isdigit() for x in r[4:]) for r in rows),
        "GPU identity or query",
    )
    selected = cards()
    if check_idle:
        for j in selected:
            require(
                rows[j][2] not in compute and int(rows[j][4]) < 512 and int(rows[j][5]) >= 24000,
                "reserved GPU busy",
            )
        require(all(int(rows[j][6]) <= 100 for j in selected), "GPU utilization query")
        if any(int(rows[j][6]) for j in selected):
            raise ResidualUtilization("reserved GPU busy")
    return [rows[i][2] for i in selected]


def inventory(check_idle=True):
    for attempt in range(11):
        try:
            return _sample(check_idle)
        except ResidualUtilization:
            if attempt == 10:
                raise
            sleep(1)


def _sample(check_idle):
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,uuid,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    print(
        "GPU PCI UUID model used/total MiB utilization %",
        data,
        "compute UUID PID",
        [line.split(", ")[:2] for line in busy.splitlines()],
        flush=True,
    )
    for line in busy.splitlines():
        fields = line.split(", ", 2)
        require(
            len(fields) == 3 and fields[0] in {r[2] for r in P["devices"]} and fields[1].isdigit(),
            "GPU process query",
        )
    return gpu_gate([line.split(", ") for line in data.splitlines()], busy, check_idle)


def clean_fds(keep):
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd == keep:
            continue
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        if (
            fd <= 2
            and stat.S_ISREG(st.st_mode)
            and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_WRONLY
        ):
            raise PermissionError("inherited readable file")
        if fd > 2:
            os.close(fd)


def launch(jobs):
    # No graph, checkpoint, label or prediction is opened in this process.
    require(
        len(os.listdir("/proc/self/task")) == 1 and not torch.cuda.is_initialized(), "unclean launcher"
    )
    sys.stdout.flush()
    children = []
    for name, card, fn in jobs:
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                clean_fds(w)
                os.environ["CUDA_VISIBLE_DEVICES"] = card or ""
                start = monotonic()
                result = fn()
                with os.fdopen(w, "wb") as f:
                    f.write(encode(result))
                print(
                    f"OK {name} seconds {monotonic()-start:.3f} RSS_KiB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} VRAM {torch.cuda.max_memory_allocated() if card else 0}",
                    flush=True,
                )
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
                os._exit(1)
        os.close(w)
        children.append((pid, r, name))
    results = []
    failed = []
    for pid, r, name in children:
        with os.fdopen(r, "rb") as f:
            data = f.read()
        _, code = os.waitpid(pid, 0)
        if code or not data:
            failed.append((name, os.waitstatus_to_exitcode(code)))
        results.append(data)
    require(not failed, str(failed))
    return [json.loads(d) for d in results]


def one(name, fn):
    return launch([(name, None, fn)])[0]
