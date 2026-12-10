"""Linux Landlock read allowlists for the coordinator and each source worker."""
from contextlib import contextmanager, ExitStack
import ctypes
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import tempfile

from graphcpf_entry import SOURCE_STAGES, data_assets, raw_asset, regular_file
from graphcpf_preflight import scored_paths
from graphcpf_storage import experiment_lock
from graphcpf_seal import historical_paths


READ_FILE = 1 << 2
REFER = 1 << 13
WRITE_FILE = 1 << 1
DIRECTORY_WRITES = sum(1 << bit for bit in range(4, 13))
TRUNCATE = 1 << 14
SHM = Path("/dev/shm")
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def allow_reads(paths, writable, devices=(), directory_moves=()):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise OSError("GraphCPF blind requires Linux Landlock on x86_64 or aarch64")
    kernel = ctypes.CDLL(None, use_errno=True)
    kernel.syscall.restype = ctypes.c_long

    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"Landlock: {os.strerror(error)}")
        return result

    abi = checked(kernel.syscall(CREATE_RULESET, None, 0, 1))
    if abi < 2:
        raise OSError("GraphCPF blind requires Landlock ABI 2 or newer")
    writes = WRITE_FILE | DIRECTORY_WRITES | (TRUNCATE if abi >= 3 else 0)
    access = ctypes.c_uint64(READ_FILE | REFER | writes)
    rules = checked(kernel.syscall(CREATE_RULESET, ctypes.byref(access), ctypes.sizeof(access), 0))
    try:
        rules_by_path = {Path(path).resolve(strict=True): READ_FILE for path in paths}
        for path in writable:
            path = path.resolve(strict=True)
            rules_by_path[path] = rules_by_path.get(path, 0) | writes
        for path in directory_moves:
            path = path.resolve(strict=True)
            rules_by_path[path] = rules_by_path.get(path, 0) | (1 << 4) | (1 << 7)
        for path in devices:
            path = path.resolve(strict=True)
            rules_by_path[path] = rules_by_path.get(path, 0) | WRITE_FILE
        for path, permissions in sorted(rules_by_path.items()):
            fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                rule = PathRule(permissions, fd)
                checked(kernel.syscall(ADD_RULE, rules, 1, ctypes.byref(rule), 0))
            finally:
                os.close(fd)
        checked(kernel.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(kernel.syscall(RESTRICT_SELF, rules, 0))
    finally:
        os.close(rules)


def check_denied(paths, mode=os.O_RDONLY):
    for path in paths:
        try:
            fd = os.open(path, mode | os.O_CLOEXEC)
        except PermissionError:
            continue
        os.close(fd)
        raise PermissionError(f"Landlock permitted protected access at {path}")


def runtime_paths(root, files, plan):
    system = (
        "/usr/lib", "/usr/lib64", "/usr/share", "/lib", "/lib64", "/sys", "/proc/cpuinfo",
        "/proc/meminfo", "/proc/stat", "/proc/self/maps", "/proc/self/status", "/proc/self/mountinfo",
        "/proc/driver/nvidia", "/proc/sys/kernel", "/proc/sys/vm", "/etc/ld.so.cache", "/etc/localtime",
        "/etc/passwd", "/etc/group", "/etc/hosts", "/dev/null", "/dev/urandom", "/dev/random",
        "/dev/zero", "/dev/shm",
    )
    historical = [path for manifest, artifacts in historical_paths(root, plan).values()
                  for path in (manifest, *artifacts.values())]
    runtime = [*historical, Path(sys.prefix), Path(sys.base_prefix), *map(Path, system), *Path("/dev").glob("nvidia*")]
    return [p for p in runtime if p.exists()] + [
        *(regular_file(root / path) for path in files),
        *(regular_file(path) for path in data_assets(root.parents[1], plan).values()),
    ]


def protected_paths(root, plan):
    shards = {domain: root / "results/source_labels" / f"M{domain}.json" for domain in plan["domains"]}
    return raw_asset(plan, "graph_labels"), shards


def require_shard(path):
    if stat.S_IMODE(regular_file(path).stat().st_mode) != 0o600:
        raise PermissionError(f"source shard requires mode 0600 at {path}")


def configure_runtime(directory):
    temporary = Path(directory)
    os.environ.update(TMPDIR=str(temporary), XDG_CACHE_HOME=str(temporary / "cache"),
                      CUDA_CACHE_PATH=str(temporary / "cuda"))
    tempfile.tempdir = str(temporary)


def historical_writes_denied(root, plan):
    paths = [path for manifest, artifacts in historical_paths(root, plan).values()
             for path in (manifest, *artifacts.values())]
    check_denied([*paths, *scored_paths(root)], os.O_WRONLY)


def archived_shards(root, plan):
    return [path for archive in ("GraphCPF-v1", "GraphCPF-v2")
            for path in protected_paths(root.parent / archive, plan)[1].values() if path.exists()]


def isolate_coordinator(root, stage, candidate, files, plan):
    raw, shards = protected_paths(root, plan)
    manifest = root / "reports/blind_manifest.json"
    sealed = root / "results/blind"
    runtime_writes = (SHM,) if SHM.is_dir() else ()
    allow_reads([*runtime_paths(root, files, plan), stage, candidate,
                 *(path for path in (manifest, sealed) if path.exists())],
                (stage, candidate, root / "reports", *runtime_writes),
                devices=(Path("/dev/null"),), directory_moves=(root / "results",))
    check_denied([raw, *shards.values(), *archived_shards(root, plan), *scored_paths(root)])
    check_denied([raw, *shards.values()], os.O_WRONLY)
    historical_writes_denied(root, plan)


def isolate_source(root, stage, source, files, plan):
    raw, shards = protected_paths(root, plan)
    own_stage = stage / f"M{source}"
    if source not in shards or own_stage.is_symlink() or not own_stage.is_dir():
        raise ValueError("invalid source staging directory")
    require_shard(shards[source])
    runtime_writes = (SHM,) if SHM.is_dir() else ()
    devices = [Path("/dev/null"), *(p for p in Path("/dev").glob("nvidia*") if p.is_char_device())]
    allow_reads([*runtime_paths(root, files, plan), own_stage, shards[source]],
                (own_stage, *runtime_writes), devices)
    check_denied([raw, *archived_shards(root, plan), *scored_paths(root),
                  *(shard for domain, shard in shards.items() if domain != source)])
    check_denied([raw, *shards.values()], os.O_WRONLY)
    historical_writes_denied(root, plan)


def start_worker(stack, root, stage, source, device, role, digest):
    command = [sys.executable, "-IB", str(root / "src/graphcpf_entry.py"), role, "--source", str(source),
               "--device", device, "--stage-dir", str(stage), "--code-sha256", digest, "--wait-for-coordinator"]
    process = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE))

    def stop():
        if process.poll() is None:
            process.terminate()

    stack.callback(stop)
    return process


@contextmanager
def blind_session(root, device, files, plan, digest):
    with experiment_lock(root) as results, ExitStack() as stack:
        raw, shards = protected_paths(root, plan)
        regular_file(raw)  # Check metadata so a missing file cannot masquerade as a denial.
        for shard in shards.values():
            require_shard(shard)
        stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".blind-", dir=results)))
        candidate = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".assemble-", dir=results)))
        workers = {}
        if not (results / "blind").exists() and not (root / "reports/blind_manifest.json").exists():
            # Child processes inherit Landlock at fork. Start them on private gates before applying
            # the coordinator policy so each child can install its narrower, source-specific policy.
            for source in plan["domains"]:
                (stage / f"M{source}").mkdir(mode=0o700)
                for role in SOURCE_STAGES:
                    workers[source, role] = start_worker(stack, root, stage, source, device, role, digest)
        isolate_coordinator(root, stage, candidate, files, plan)
        # Workers already inherited the selected CUDA device. The coordinator
        # only deserializes CPU checkpoint data inside its existing sandbox.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

        def advance(source, role):
            worker = workers[source, role]
            worker.stdin.write(b"1")
            worker.stdin.close()
            status = worker.wait()
            if status:
                raise OSError(f"{role} M{source} exited with status {status}")

        with tempfile.TemporaryDirectory(prefix=".runtime-", dir=stage) as temporary:
            configure_runtime(temporary)
            yield stage, candidate, advance
