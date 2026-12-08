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
from graphcpf_storage import experiment_lock


READ_FILE = 1 << 2
REFER = 1 << 13
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def allow_reads(paths):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise OSError("GraphCPF blind requires Linux Landlock on x86_64 or aarch64")
    kernel = ctypes.CDLL(None, use_errno=True)
    kernel.syscall.restype = ctypes.c_long

    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"Landlock: {os.strerror(error)}")
        return result

    if checked(kernel.syscall(CREATE_RULESET, None, 0, 1)) < 2:
        raise OSError("GraphCPF blind requires Landlock ABI 2 or newer")
    access = ctypes.c_uint64(READ_FILE | REFER)
    rules = checked(kernel.syscall(CREATE_RULESET, ctypes.byref(access), ctypes.sizeof(access), 0))
    try:
        for path in sorted({Path(path).resolve(strict=True) for path in paths}):
            fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                rule = PathRule(READ_FILE, fd)
                checked(kernel.syscall(ADD_RULE, rules, 1, ctypes.byref(rule), 0))
            finally:
                os.close(fd)
        checked(kernel.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(kernel.syscall(RESTRICT_SELF, rules, 0))
    finally:
        os.close(rules)


def check_denied(paths):
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except PermissionError:
            continue
        os.close(fd)
        raise PermissionError(f"Landlock permitted a protected read at {path}")


def runtime_paths(root, files, plan):
    system = (
        "/usr/lib", "/usr/lib64", "/usr/share", "/lib", "/lib64", "/sys", "/proc/cpuinfo",
        "/proc/meminfo", "/proc/stat", "/proc/self/maps", "/proc/self/status", "/proc/self/mountinfo",
        "/proc/driver/nvidia", "/proc/sys/kernel", "/proc/sys/vm", "/etc/ld.so.cache", "/etc/localtime",
        "/etc/passwd", "/etc/group", "/etc/hosts", "/dev/null", "/dev/urandom", "/dev/random",
        "/dev/zero", "/dev/shm",
    )
    runtime = [Path(sys.prefix), Path(sys.base_prefix), *map(Path, system), *Path("/dev").glob("nvidia*")]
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


def isolate_coordinator(root, stage, candidate, files, plan):
    raw, shards = protected_paths(root, plan)
    manifest = root / "reports/blind_manifest.json"
    sealed = root / "results/blind"
    allow_reads([*runtime_paths(root, files, plan), stage, candidate,
                 *(path for path in (manifest, sealed) if path.exists())])
    check_denied([raw, *shards.values()])


def isolate_source(root, stage, source, files, plan):
    raw, shards = protected_paths(root, plan)
    own_stage = stage / f"M{source}"
    if source not in shards or own_stage.is_symlink() or not own_stage.is_dir():
        raise ValueError("invalid source staging directory")
    require_shard(shards[source])
    allow_reads([*runtime_paths(root, files, plan), own_stage, shards[source]])
    check_denied([raw, *(shard for domain, shard in shards.items() if domain != source)])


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

        def advance(source, role):
            worker = workers[source, role]
            worker.stdin.write(b"1")
            worker.stdin.close()
            status = worker.wait()
            if status:
                raise OSError(f"{role} M{source} exited with status {status}")

        yield stage, candidate, advance
