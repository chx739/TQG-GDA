"""One fresh single-thread process per job. The launcher holds only control data."""

import ctypes, resource, subprocess, traceback, fcntl, shutil, platform
from importlib.metadata import version
from common import (
    P,
    INPUTS,
    Path,
    ROOT,
    REPO,
    RAW,
    PLAN,
    HISTORY,
    V6,
    assets,
    snapshot,
    digest,
    sha,
    encode,
    read,
    os,
    sys,
    stat,
    np,
    torch,
    setup,
    monotonic,
    require,
    json,
    regular,
)
from graphcpf_protection import allow_reads, check_denied, configure_runtime, runtime_paths
from geometry import source_key, old_key, index, modules, extract, Inputs, pack, scales, canonical_edges
from worker_env import THREAD_ENV


def gpu_gate(rows, compute):
    require(
        len(rows) == 4
        and [r[:4] for r in rows] == P["devices"]
        and all(len(r) == 7 and all(x.isdigit() for x in r[4:]) for r in rows),
        "GPU identity or query",
    )
    require(not compute.strip(), "compute process on reserved device")
    return [r[2] for r in rows]


def inventory():
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,uuid,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"], text=True
    )
    print("GPU PCI UUID model used/total MiB utilization %", data, "compute", repr(busy), flush=True)
    return gpu_gate([line.split(", ") for line in data.splitlines()], busy)


def env():
    require(all(os.environ.get(k) == v for k, v in THREAD_ENV.items()), "thread settings")
    return dict(
        python=platform.python_version(),
        executable=sys.executable,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        pyg=version("torch-geometric"),
        numpy=np.__version__,
        scipy=version("scipy"),
        kernel=platform.release(),
        abi=ctypes.CDLL(None).syscall(444, None, 0, 1),
        settings=THREAD_ENV,
        devices=P["devices"],
    )


def guard(allowed, denied, out, cuda, late=(), write_only=False):
    code = [ROOT / k for k in snapshot()] + list(HISTORY)
    for p in set(allowed) | set(denied):
        regular(p)
    devices = [Path("/dev/null")]
    if cuda:
        devices.extend(p for p in Path("/dev").glob("nvidia*") if p.is_char_device())
    runtime = [p for p in runtime_paths() if p != Path("/dev/shm")]
    allow_reads([*runtime, *code, *allowed, *late, *([] if write_only else out)], out, devices)
    check_denied(denied)
    check_denied([PLAN, *allowed], os.O_WRONLY)
    for p in [PLAN, *allowed]:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
        os.close(fd)
    if out:
        configure_runtime(out[0])
    setup()
    if cuda:
        require(
            torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3090"
        )
        # Check the CUDA ordinal against the driver, independently of NVML.
        drv = ctypes.CDLL("libcuda.so.1")
        buf = ctypes.create_string_buffer(32)
        require(drv.cuDeviceGetPCIBusId(buf, 32, 0) == 0)
        expected = next(x[1] for x in P["devices"] if x[2] == os.environ["CUDA_VISIBLE_DEVICES"])
        require(buf.value.decode().upper() == expected[-12:])
    return dict(allowed=len(allowed) + 1, denied=len(denied), writes_denied=len(allowed) + 1)


def clean_fds(keep):
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd == keep:
            continue
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_WRONLY:
            raise PermissionError("inherited readable file")
        if fd > 2:
            os.close(fd)


def launch(jobs):
    # No graph, checkpoint, label or prediction is opened in this process.
    require(len(os.listdir("/proc/self/task")) == 1 and not torch.cuda.is_initialized(), "unclean launcher")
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


def preflight():
    pins = assets()
    probes = guard(list(pins), [RAW], [], False)
    require(digest(ROOT / "docs/EXPERIMENT_DESIGN.md") == P["design"])
    require(V6 == ROOT.parent / "GraphCPF-v6/results/formal.Qk7wfUUR" and V6.resolve() == V6)
    for path, d in pins.items():
        require(digest(path) == d, str(path))
    manifest = read(ROOT.parent / "GraphCPF-v6/reports/blind_manifest.json")
    require(manifest["work"] == str(V6) and manifest["source_barrier"] == P["source_barrier"])
    require(P["history"] == {k: v for k, v in manifest["code"].items() if "/src/" in k})
    expected = {
        source_key(i, s): manifest["source_assets"][source_key(i, s)] for s in range(4) for i in range(3)
    }
    expected.update(
        {
            old_key(i, s, t): manifest["files"][old_key(i, s, t)]
            for i in range(3)
            for s in range(4)
            for t in range(4)
            if s != t
        }
    )
    require(len(expected) == 48 and expected == P["assets"])
    ids = [index(s) for s in range(4)]
    require(sorted(sum(ids, [])) == list(range(4337)))
    inputs = Inputs(P)
    sizes = []
    for s in range(4):
        for i in range(3):
            modules(i, s, ids[s], "cpu")
        m = [len(canonical_edges(g.edge_index, g.edge_attr)) for g in inputs.graphs(ids[s])]
        sizes.append([sum(m), min(m), int(np.median(m)), max(m)])
    require(
        sizes == [[57230, 38, 46, 112], [35285, 28, 32, 38], [25651, 19, 24, 28], [15281, 3, 15, 19]],
        str(sizes),
    )
    free = shutil.disk_usage(ROOT).free
    require(free > 0 and os.access(ROOT, os.W_OK) and os.access(ROOT / "reports", os.W_OK))
    return dict(
        probes=probes,
        inputs=8,
        sources=12,
        historical_payloads=36,
        outer=len(P["outer"]),
        sizes=sizes,
        free=free,
        pins=sha(encode({str(k): v for k, v in pins.items()})),
        snapshot=sha(encode(snapshot())),
    )


def geometry_check(s):
    allowed = [*INPUTS.values(), *[V6 / source_key(i, s) for i in range(3)]]
    guard(allowed, [RAW, V6 / old_key(0, s, (s + 1) % 4)], [], True)
    ids = index(s)
    archive = pack(Inputs(P).graphs(ids), ids)
    rows = []
    for i in range(3):
        nets = modules(i, s, ids, "cuda")
        g = extract(nets, archive, "cuda")
        measured = scales(g)
        from common import error

        rows.append(error(measured, nets[-1], absolute=True))
    return rows
