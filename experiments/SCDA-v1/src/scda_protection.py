"""Landlock read allowlists and process setup for SCDA blind roles."""
from contextlib import contextmanager, ExitStack
import ctypes
import fcntl
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from scda_entry import data_assets, regular_file


READ_FILE = 1 << 2
REFER = 1 << 13
PATH_BENEATH = 1
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
PR_SET_NO_NEW_PRIVS = 38


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def allow_reads(paths):
    """Deny file reads outside the explicit paths and deny cross-directory moves."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise OSError("SCDA blind requires Linux Landlock on this runner")
    kernel = ctypes.CDLL(None, use_errno=True)
    kernel.syscall.restype = ctypes.c_long

    def checked(result):
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, f"SCDA blind Landlock: {os.strerror(code)}")
        return result

    if checked(kernel.syscall(CREATE_RULESET, None, 0, 1)) < 2:
        raise OSError("SCDA requires Landlock ABI 2 or newer")
    access = ctypes.c_uint64(READ_FILE | REFER)
    rules = checked(kernel.syscall(CREATE_RULESET, ctypes.byref(access), ctypes.sizeof(access), 0))
    try:
        for path in sorted({Path(path).resolve(strict=True) for path in paths}):
            fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                rule = PathRule(READ_FILE, fd)
                checked(kernel.syscall(ADD_RULE, rules, PATH_BENEATH, ctypes.byref(rule), 0))
            finally:
                os.close(fd)
        checked(kernel.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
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
        raise PermissionError(f"SCDA Landlock permitted read of protected path {path}")


def runtime_paths(root, paths, plan):
    # CUDA and Python load system libraries and query kernel/device metadata.
    runtime = [Path(sys.prefix), Path(sys.base_prefix), *map(Path, (
        "/usr/lib", "/usr/lib64", "/usr/share", "/lib", "/lib64", "/sys",
        "/proc/cpuinfo", "/proc/meminfo", "/proc/stat", "/proc/self/maps", "/proc/self/status",
        "/proc/self/mountinfo", "/proc/driver/nvidia", "/proc/sys/kernel", "/proc/sys/vm",
        "/etc/ld.so.cache", "/etc/localtime", "/etc/passwd", "/etc/group", "/etc/hosts",
        "/dev/null", "/dev/urandom", "/dev/random", "/dev/zero", "/dev/shm",
    )), *Path("/dev").glob("nvidia*")]
    return [p for p in runtime if p.exists()] + [
        *(root / path for path in paths), *(regular_file(p) for p in data_assets(root.parents[1], plan)),
    ]


def protected_paths(root, plan):
    raw = Path(plan["raw"]) / "Mutagenicity_graph_labels.txt"
    shards = {source: root / "results/source_labels" / f"M{source}.json" for source in plan["domains"]}
    return raw, shards


def require_shards(shards):
    for source, shard in shards.items():
        if shard.is_symlink() or not shard.is_file() or shard.stat().st_mode & 0o077:
            raise PermissionError(f"run prepare-source --source {source} to create a private regular shard")


def configure_runtime(temporary):
    temporary = Path(temporary)
    os.environ["TMPDIR"] = str(temporary)
    os.environ["XDG_CACHE_HOME"] = str(temporary / "cache")
    os.environ["CUDA_CACHE_PATH"] = str(temporary / "cuda")
    os.environ["HF_HOME"] = str(temporary / "cache/huggingface")
    os.environ["HF_HUB_CACHE"] = str(temporary / "cache/huggingface/hub")
    tempfile.tempdir = str(temporary)


def isolate_coordinator(root, stage, temporary, files, plan):
    raw, shards = protected_paths(root, plan)
    sealed = [root / "reports/blind_manifest.json", root / "results/blind"]
    allow_reads([*runtime_paths(root, files, plan), stage, temporary, *(p for p in sealed if p.exists())])
    check_denied([raw, *shards.values()])


def isolate_source(root, stage, source, files, plan):
    raw, shards = protected_paths(root, plan)
    own_stage = stage / f"M{source}"
    if source not in shards or own_stage.is_symlink() or not own_stage.is_dir():
        raise ValueError("missing registered source role directory or shard")
    own_shard = shards[source]
    require_shards({source: own_shard})
    allow_reads([*runtime_paths(root, files, plan), own_stage, own_shard])
    check_denied([raw, *(path for domain, path in shards.items() if domain != source)])


def start_worker(stack, root, stage, source, device, mode, code_digest):
    command = "train-source" if mode == "train" else "blind-source"
    argv = [sys.executable, "-IB", str(root / "src/scda_entry.py"), command,
            "--source", str(source), "--stage-dir", str(stage), "--device", device,
            "--code-sha256", code_digest, "--wait-for-coordinator"]
    if mode == "variance":
        argv.append("--variance-only")
    process = stack.enter_context(subprocess.Popen(argv, stdin=subprocess.PIPE))

    def stop_if_running():
        if process.poll() is None:
            process.terminate()

    stack.callback(stop_if_running)
    return process


@contextmanager
def blind_session(root, args, files, plan, code_digest):
    results = root / "results"
    results.mkdir(exist_ok=True)
    with ExitStack() as stack:
        handle = stack.enter_context((results / ".scda.lock").open("a"))
        fcntl.flock(handle, fcntl.LOCK_EX)
        require_shards(protected_paths(root, plan)[1])
        # Workers wait on private pipes. Landlock is inherited at fork, so they
        # must be launched before the coordinator installs its stricter rules.
        stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".blind-", dir=results)))
        temporary = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".runtime-", dir=results)))
        workers = {}
        if not (results / "blind").exists() and not (root / "reports/blind_manifest.json").exists():
            for source in plan["domains"]:
                (stage / f"M{source}").mkdir(mode=0o700)
                for mode in ("train", "blind", "variance"):
                    workers[source, mode] = start_worker(
                        stack, root, stage, source, args.device, mode, code_digest,
                    )
        configure_runtime(temporary)
        isolate_coordinator(root, stage, temporary, files, plan)

        def advance(source, mode):
            process = workers[source, mode]
            process.stdin.write(b"1")
            process.stdin.close()
            if (status := process.wait()) != 0:
                raise OSError(f"{mode} source M{source} worker exited with status {status}")

        yield stage, advance
