"""One fresh single-thread process per job. The launcher holds only control data."""

import ctypes, resource, subprocess, traceback, fcntl, shutil, platform
from importlib.metadata import version
from time import sleep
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


def cards():
    ids = list(map(int, os.environ.get("V8_GPUS", "0,3").split(",")))
    require(ids and len(set(ids)) == len(ids) and set(ids) <= set(P["cards"]))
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
                rows[j][2] not in compute and int(rows[j][4]) < 512,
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
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"], text=True
    )
    print("GPU PCI UUID model used/total MiB utilization %", data, "compute", repr(busy), flush=True)
    for line in busy.splitlines():
        fields = line.split(", ", 2)
        require(
            len(fields) == 3 and fields[0] in {r[2] for r in P["devices"]} and fields[1].isdigit(),
            "GPU process query",
        )
    return gpu_gate([line.split(", ") for line in data.splitlines()], busy, check_idle)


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
    runtime = [
        p for p in runtime_paths() if p != Path("/dev/shm") and (cuda or not str(p).startswith("/dev/nvidia"))
    ]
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
        require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3090")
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
    from common import SPEC

    original = read(ROOT.parent / "GraphCPF-v6/configs/plan.json")
    require(P["outer"] == SPEC["anchors_under_experiments"])
    require(P["pins"] == SPEC["pins"] == original["pins"] == manifest["unlabeled"])
    require(all(SPEC[k] == original[k] for k in ("raw", "transport", "disrfm_table22")))
    require(P["raw"] == SPEC["raw"])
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
    expected.update(
        {k[:-4] + "net": manifest["files"][k[:-4] + "net"] for k in expected if k.endswith(".json")}
    )
    require(len(expected) == 84 and expected == P["assets"])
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
    require(free > 8 * 2**30 and os.access(ROOT, os.W_OK) and os.access(ROOT / "reports", os.W_OK))
    from transfer import inspect_history

    audit = [inspect_history(i, s, t, ids) for i in range(3) for s in range(4) for t in range(4) if s != t]
    return dict(
        opportunity=dict(
            n=sum(r["n"] for r in audit),
            empty=sum(r["empty"] for r in audit),
            h=float(np.mean([r["h"] for r in audit])),
            possible=sum(r["possible"] for r in audit),
            raw=sum(r["raw_flips"] for r in audit),
            OneHop=sum(r["flips"]["OneHop"] for r in audit),
            Damp=sum(r["flips"]["Damp"] for r in audit),
        ),
        audit=audit,
        networks=36,
        probes=probes,
        inputs=8,
        sources=12,
        historical_payloads=36,
        outer=len(P["outer"]),
        sizes=sizes,
        free=free,
        pins=sha(encode({str(k): v for k, v in pins.items()})),
        snapshot=sha(encode(snapshot())),
        code=snapshot(),
        files={str(k): v for k, v in pins.items()},
    )
