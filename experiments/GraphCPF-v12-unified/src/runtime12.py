"""Bound assets, exclusive publication and role-local Landlock.
GPU checks and fork harness adapted from GraphCPF-v11/src/runtime11.py.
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
ID = os.environ.get("GRAPHCPF_DATASET", "Mutagenicity")
require(ID in ("Mutagenicity", "NCI1", "PROTEINS"))
PLAN = ROOT / "datasets" / ID / "plan.json"
require(Path(os.environ.get("GRAPHCPF_PLAN", PLAN)) == PLAN)
D = range(4)
I = range(3)
DIRS = [(s, t) for s in D for t in D if s != t]
KEYS = [(i, s, t) for s, t in DIRS for i in I]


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
    return torch.load(io.BytesIO(get(p, h)), map_location="cpu", weights_only=False)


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


P = {
    "devices": [
        ["0", "00000000:18:00.0", "GPU-dead5896-7e10-7cb3-96f7-819bc26acb37", "NVIDIA GeForce RTX 3090"],
        ["1", "00000000:3B:00.0", "GPU-aba9eeb5-277e-770c-962b-b80ac464d085", "NVIDIA GeForce RTX 3090"],
        ["2", "00000000:86:00.0", "GPU-8a1d841e-6dac-8c99-2c1a-3d6671089cbd", "NVIDIA GeForce RTX 3090"],
        ["3", "00000000:AF:00.0", "GPU-91b7cede-7553-1dbe-a515-dc768498db98", "NVIDIA GeForce RTX 3090"],
    ],
    "versions": ["3.12.4", "2.5.1", "12.1", "1.26.4", "1.15.2"],
    "batch": 64,
}

A = read(ROOT / "configs/plan.json")
C = read(PLAN)
require(ROOT.name == A["method"] == "GraphCPF-v12-unified")
require(not C["edge_categories"] and C["strong_host"] == dict(
    layers=3, width=64, message="GIN", arm="D3W64", head="R1", origin="fresh",
    pooling="mean", head_dtype="float64"), "unified host")
require(C["dataset"] == ID and C["K"] == A["K"] == 0 and C["seeds"] == list(I))
RAWROOT = Path(os.environ.get(C["raw_root_env"], "/nonexistent"))
require(RAWROOT.is_absolute() and RAWROOT.resolve() == RAWROOT)
PUBLIC = {REPO / k: h for k, h in C["pins"].items()}
DEPS = {p: h for p, h in PUBLIC.items() if p.suffix == ".py"}
from protection12 import allow_reads, check_denied, configure_runtime, runtime_paths


def snapshot():
    return {
        str(p.relative_to(ROOT)): digest(p)
        for folder in ("scripts", "src", "tests", "configs", "docs", "datasets/" + ID)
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
    for p, h in PUBLIC.items():
        get(p, h)
    require(shutil.disk_usage(ROOT).free > 8 * 2**30)
    return dict(
        versions=versions,
        abi=abi,
        kernel=platform.release(),
        batch=64,
        domain="whole",
        cards=cards(),
        shared=shared_gpus(),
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
    allow_reads([*rt, *sorted((ROOT / "src").glob("*.py")), *allowed, *late, *out], out, devices)
    check_denied(denied)
    check_denied(allowed | set(late), os.O_WRONLY)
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
    ids = list(map(int, os.environ.get("V12_GPUS", "0,1,2,3").split(",")))
    require(ids and len(set(ids)) == len(ids) and set(ids) <= set(D) and len(ids) in (1, 2, 4))
    return ids


class ResidualUtilization(ValueError):
    """Only nonzero utilization can be retried after all other gates pass."""


class MemoryBudget(ValueError):
    """A candidate cannot leave the required 20% board memory available."""


# Prior synthetic measurements were below 700 MiB/process including the CUDA context.
# Re-estimate upwards from this floor, never from another job's board footprint.
WORKER_MIB = 1024


def shared_gpus():
    flag = os.environ.get("V12_SHARED_GPUS", "0")
    require(flag in ("0", "1"), "invalid sharing flag")
    if flag == "1":
        require(os.environ.get("V12_GPUS") == "0,1,2,3", "shared mode requires explicit GPUs 0,1,2,3")
    return flag == "1"


def process_rows(rows):
    seen = set()
    for row in rows:
        require(
            len(row) == 3
            and row[0] in {r[2] for r in P["devices"]}
            and row[1].isdigit()
            and int(row[1]) > 0
            and row[2].isdigit()
            and int(row[2]) <= 24576
            and tuple(row[:2]) not in seen,
            "GPU process query",
        )
        seen.add(tuple(row[:2]))
    return rows


def gpu_gate(rows, compute, check_idle=True, expected_mib=WORKER_MIB):
    require(
        len(rows) == 4
        and [r[:4] for r in rows] == P["devices"]
        and all(len(r) == 7 and all(x.isdigit() for x in r[4:]) for r in rows),
        "GPU identity or query",
    )
    selected = cards()
    sharing = shared_gpus()
    require(
        all(int(rows[j][6]) <= 100 and int(rows[j][4]) <= int(rows[j][5]) == 24576 for j in selected),
        "GPU utilization or memory query",
    )
    if check_idle:
        require(type(expected_mib) is int and expected_mib > 0, "GPU reservation")
        for j in selected:
            used, total = map(int, rows[j][4:6])
            if not sharing:
                require(rows[j][2] not in compute and used < 512, "reserved GPU busy")
            if (used + expected_mib) * 5 > total * 4:
                raise MemoryBudget(f"GPU {j}: {used}+{expected_mib} MiB exceeds 80% of {total}")
        if not sharing and any(int(rows[j][6]) for j in selected):
            raise ResidualUtilization("reserved GPU busy")
    return [rows[i][2] for i in selected]


def inventory(check_idle=True, expected_mib=WORKER_MIB):
    for attempt in range(11):
        try:
            return _sample(check_idle, expected_mib)
        except ResidualUtilization:
            if attempt == 10:
                raise
            sleep(1)


def _sample(check_idle, expected_mib):
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,uuid,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    busy = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    processes = process_rows([line.split(", ") for line in busy.splitlines()])
    print(
        "shared",
        shared_gpus(),
        "expected extra MiB per GPU",
        expected_mib,
        "GPU PCI UUID model used/total MiB utilization %",
        data,
        "compute UUID PID MiB",
        processes,
        flush=True,
    )
    return gpu_gate(
        [line.split(", ") for line in data.splitlines()],
        {p[0] for p in processes},
        check_idle,
        expected_mib,
    )


def clean_fds(keep):
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd in keep:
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


def launch(jobs, limit=None, keep=(), monitor=None, spans=None):
    """Single-threaded clean broker. Refill a slot on completion, return in key order."""
    import selectors

    require(
        len(os.listdir("/proc/self/task")) == 1 and not torch.cuda.is_initialized(), "unclean broker"
    )
    sys.stdout.flush()
    sys.stderr.flush()
    active = {}
    results = [None] * len(jobs)
    pending = list(enumerate(jobs))
    errors = []
    with selectors.DefaultSelector() as selector:
        while active or (pending and not errors):
            for idx, (name, card, fn) in pending.copy():
                if sum(j[2] == card for j in active.values()) >= (limit or len(jobs)):
                    continue
                pending.remove((idx, (name, card, fn)))
                r, w = os.pipe()
                if spans is not None and card:
                    spans.setdefault(card, [monotonic(), None])
                pid = os.fork()
                if not pid:
                    try:
                        clean_fds([w, *keep])
                        os.environ["CUDA_VISIBLE_DEVICES"] = card or ""
                        result = encode(fn())
                        with os.fdopen(w, "wb") as f:
                            f.write(result)
                        os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                        sys.stderr.flush()
                        os._exit(1)
                os.close(w)
                active[r] = (idx, pid, card, name, bytearray())
                selector.register(r, selectors.EVENT_READ)
            if monitor:
                monitor([j[1] for j in active.values()])
            for event, _ in selector.select(0.12 if monitor else None):
                fd = event.fd
                idx, pid, card, name, buffer = active[fd]
                data = os.read(fd, 65536)
                if data:
                    buffer.extend(data)
                    continue
                selector.unregister(fd)
                os.close(fd)
                del active[fd]
                _, code = os.waitpid(pid, 0)
                if spans is not None and card:
                    spans[card][1] = monotonic()
                if code or not buffer:
                    errors.append((name, os.waitstatus_to_exitcode(code)))
                else:
                    results[idx] = json.loads(buffer)
    require(not errors, str(errors))
    return results


def one(name, fn):
    return launch([(name, None, fn)])[0]
