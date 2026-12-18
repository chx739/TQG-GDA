"""Bound assets, exclusive publication and role-local Landlock.
GPU checks and fork harness adapted from GraphCPF-v12/src/runtime12.py.
"""

import ctypes, subprocess, traceback, fcntl, shutil, platform, stat
import json, os, sys, hashlib, io, tempfile
from pathlib import Path
from time import sleep, monotonic
import torch, numpy as np, scipy


def require(ok, reason="contract"):
    if not ok:
        raise ValueError(reason)


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]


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
        [
            "0",
            "00000000:18:00.0",
            "GPU-dead5896-7e10-7cb3-96f7-819bc26acb37",
            "NVIDIA GeForce RTX 3090",
        ],
        [
            "1",
            "00000000:3B:00.0",
            "GPU-aba9eeb5-277e-770c-962b-b80ac464d085",
            "NVIDIA GeForce RTX 3090",
        ],
        [
            "2",
            "00000000:86:00.0",
            "GPU-8a1d841e-6dac-8c99-2c1a-3d6671089cbd",
            "NVIDIA GeForce RTX 3090",
        ],
        [
            "3",
            "00000000:AF:00.0",
            "GPU-91b7cede-7553-1dbe-a515-dc768498db98",
            "NVIDIA GeForce RTX 3090",
        ],
    ],
    "versions": ["3.12.4", "2.5.1", "12.1", "1.26.4", "1.15.2"],
    "batch": 64,
}

from protection13 import allow_reads, check_denied, configure_runtime, runtime_paths


def snapshot(dataset):
    return {
        str(p.relative_to(ROOT)): digest(p)
        for folder in ("scripts", "src", "tests", "configs", "docs", "datasets/" + dataset)
        for p in (ROOT / folder).rglob("*")
        if p.suffix in (".sh", ".py", ".json", ".md")
    }


def setup():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)


def guard(allowed, denied, out=(), cuda=False, late=()):
    allowed = set(allowed) | {ROOT / "configs/plan.json"}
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


def launch(jobs, limit=None, *, keep=()):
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
    deadline = float(os.environ.get("V13_DEADLINE", "inf"))
    from time import time

    begin = last = monotonic()
    finished = 0
    with selectors.DefaultSelector() as selector:
        while active or (pending and not errors):
            if not errors and deadline - time() <= 300:
                errors.append(("safety cutoff", 124))
            for idx, (name, card, fn) in [] if errors else pending.copy():
                if sum(j[2] == card for j in active.values()) >= (limit or len(jobs)):
                    continue
                pending.remove((idx, (name, card, fn)))
                r, w = os.pipe()
                pid = os.fork()
                if not pid:
                    try:
                        clean_fds([w, *keep])
                        os.environ["CUDA_VISIBLE_DEVICES"] = (
                            card if card and card.startswith("GPU-") else ""
                        )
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
            if not active:
                break
            for event, _ in selector.select():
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
                if code or not buffer:
                    errors.append((name, os.waitstatus_to_exitcode(code)))
                    print("worker failure", errors[-1], flush=True)
                else:
                    results[idx] = json.loads(buffer)
                    finished += 1
                    now = monotonic()
                    if deadline < float("inf") and (finished == 1 or now - last >= 300):
                        print(
                            "completed",
                            name,
                            finished,
                            len(jobs),
                            "elapsed",
                            round(now - begin, 1),
                            "seconds to safety cutoff",
                            round(deadline - time() - 300, 1),
                            flush=True,
                        )
                        last = now
    require(not errors, str(errors))
    return results


def one(name, fn, *, keep=()):
    return launch([(name, None, fn)], keep=keep)[0]


def environment():
    versions = [
        platform.python_version(),
        torch.__version__,
        torch.version.cuda,
        np.__version__,
        scipy.__version__,
    ]
    abi = ctypes.CDLL(None).syscall(444, None, 0, 1)
    require(abi >= 3 and versions == P["versions"] and Path(sys.prefix).name == "bfn4jet", versions)
    require(
        sys.dont_write_bytecode
        and all(
            os.environ[k] == "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        )
        and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    )
    setup()
    n = len(os.sched_getaffinity(0))
    cg = Path("/sys/fs/cgroup")
    leaf = cg / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    mem = (
        int(
            next(
                x.split()[1]
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            )
        )
        * 1024
    )
    while leaf != cg:
        if (leaf / "cpu.max").exists():
            q, p = (leaf / "cpu.max").read_text().split()
            if q != "max":
                n = min(n, int(q) // int(p))
        if (leaf / "memory.max").exists():
            q = (leaf / "memory.max").read_text().strip()
            if q != "max":
                mem = min(mem, int(q) - int((leaf / "memory.current").read_text()))
        leaf = leaf.parent
    return dict(
        versions=versions,
        abi=abi,
        kernel=platform.release(),
        cpus=n,
        memory=mem,
        disk=shutil.disk_usage(ROOT).free,
    )


def inventory():
    def query(q):
        return [
            line.split(", ")
            for line in subprocess.check_output(
                ["nvidia-smi", "--query-" + q, "--format=csv,noheader,nounits"], text=True
            ).splitlines()
        ]

    for attempt in range(6):
        gpu = query("gpu=index,pci.bus_id,uuid,name,memory.used,memory.total,utilization.gpu")
        busy = query("compute-apps=gpu_uuid,pid,used_gpu_memory")
        require(
            [r[:4] for r in gpu] == P["devices"]
            and all(
                len(r) == 7
                and all(x.isdigit() for x in r[4:])
                and int(r[5]) == 24576
                and int(r[6]) <= 100
                for r in gpu
            ),
            "GPU identity",
        )
        require(not busy, f"GPU busy {busy}")
        if all(int(r[4]) < 512 and int(r[6]) == 0 for r in gpu):
            print("GPU gate", gpu, "compute", busy, flush=True)
            return gpu
        sleep(2)
    raise RuntimeError(f"GPU busy {gpu}")


def pins(cfg):
    # Historical per-unit metrics remain score-only, including during preflight.
    deferred = {a["historical"]["score_only"] for a in cfg["tracks"].values()}
    require(
        set(cfg["score_only_pins"]) == deferred and not deferred.intersection(cfg["pins"]),
        "deferred pins",
    )
    for k, h in cfg["pins"].items():
        get(REPO / k, h)


def git_record(cfg):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=REPO)

    pins(cfg)
    return dict(
        head=git("rev-parse", "HEAD").decode().strip(),
        branch=git("branch", "--show-current").decode().strip(),
        status=git("status", "--porcelain", "--untracked-files=normal").decode().splitlines(),
        diff=sha(git("diff", "--binary", "HEAD")),
        protected=sha(encode(cfg["pins"] | cfg["score_only_pins"])),
    )
