"""Linux Landlock rules for workers, coordinator, and preparation."""
import ctypes
import os
from pathlib import Path
import platform
import stat
import sys
import tempfile

from graphcpf_entry import data_assets, raw_asset, regular_file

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
    if abi < 3:
        raise OSError("GraphCPF blind requires Landlock ABI 3 for write and truncate isolation")
    writes = WRITE_FILE | DIRECTORY_WRITES | TRUNCATE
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
            path = Path(path).resolve(strict=True)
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



def runtime_paths():
    system = (
        "/usr/lib", "/usr/lib64", "/usr/share", "/lib", "/lib64", "/sys", "/proc/cpuinfo",
        "/proc/meminfo", "/proc/stat", "/proc/self/maps", "/proc/self/status", "/proc/self/mountinfo",
        "/proc/driver/nvidia", "/proc/sys/kernel", "/proc/sys/vm", "/etc/ld.so.cache", "/etc/localtime",
        "/etc/passwd", "/etc/group", "/etc/hosts", "/dev/null", "/dev/urandom", "/dev/random",
        "/dev/zero", "/dev/shm",
    )
    paths = [Path(sys.prefix), Path(sys.base_prefix), *map(Path, system), *Path("/dev").glob("nvidia*")]
    return [p for p in paths if p.exists()]


def configure_runtime(directory):
    temporary = Path(directory)
    os.environ.update(TMPDIR=str(temporary), XDG_CACHE_HOME=str(temporary / "cache"),
                      CUDA_CACHE_PATH=str(temporary / "cuda"))
    tempfile.tempdir = str(temporary)


def label_denials(root, plan, allowed=None):
    from graphcpf_assets import shard_paths

    files = [raw_asset(plan, "graph_labels")]
    files.extend(path for source, path in shard_paths(root, plan).items() if source != allowed)
    for archive in ("GraphCPF-v1", "GraphCPF-v1-diag", "GraphCPF-v2", "GraphCPF-v2-noedge",
                    "GraphCPF-v2-scale-tune", "GraphCPF-v3"):
        files.extend(path for path in shard_paths(root.parent / archive, plan).values() if path.exists())
    return files


def immutable_probe(paths):
    check_denied(paths, os.O_WRONLY)


def verify_shards(root, plan):
    from graphcpf_assets import shard_paths

    regular_file(raw_asset(plan, "graph_labels"))
    for path in shard_paths(root, plan).values():
        if stat.S_IMODE(regular_file(path).stat().st_mode) != 0o600:
            raise PermissionError(f"source labels require mode 0600 at {path}")


def isolate_worker(root, plan, job, source, output, previous, device):
    from graphcpf_assets import graph_path, shard_paths

    cv = job["stage"] in ("A1", "A2")
    own = shard_paths(root, plan)[source]
    graphs = [graph_path(root, d) for d in plan["domains"] if not cv or d == source]
    blocked_graphs = [graph_path(root, d) for d in plan["domains"] if cv and d != source]
    features = data_assets(root.parents[1], plan)
    raw = [path for name, path in features.items() if not name.startswith("data/")]
    ids = [path for name, path in features.items() if name.startswith("data/")
           and (not cv or name == f"data/idx_Mutagenicity_{source}.npy")]
    unused_ids = [path for name, path in features.items() if name.startswith("data/") and path not in ids]
    historical = [root.parent / name for name in job["history_allow"][str(source)]]
    denied_history = [root.parent / name for name in job["history"]["files"]
                      if name not in job["history_allow"][str(source)]
                      and name not in job["history"]["missing_references"]]
    devices = [Path("/dev/null")]
    if device == "cuda":
        devices.extend(path for path in Path("/dev").glob("nvidia*") if path.is_char_device())
    allow_reads([*runtime_paths(), output, *previous, own, *graphs, *ids, *historical],
                [output, *([SHM] if SHM.is_dir() and device == "cuda" else [])], devices)
    check_denied([*label_denials(root, plan, source), *raw, *blocked_graphs, *unused_ids, *denied_history])
    immutable_probe([own, *graphs, *historical, *previous])
    workspace = output.parent.parent
    peers = [p for p in workspace.glob("*/*") if p != output and p.is_dir()]
    check_denied([p / ".landlock-probe" for p in peers], os.O_CREAT | os.O_WRONLY)
    print(f"LANDLOCK WORKER {job['stage']} M{source} labels=private shared_raw=denied"
          f" target_graphs={'denied' if cv else 'read_only'} peer_writes=denied", flush=True)


def isolate_coordinator(root, plan, workspace, output, archive_paths, prior_paths, work_parent):
    from graphcpf_assets import graph_path

    write = [workspace, *output]
    allow_reads([*runtime_paths(), *write], write, [Path("/dev/null")], directory_moves=[work_parent])
    check_denied([*label_denials(root, plan), *data_assets(root.parents[1], plan).values(),
                  *(graph_path(root, d) for d in plan["domains"])])
    immutable_probe([*archive_paths, *prior_paths])
    check_denied([*archive_paths, *prior_paths])
    print("LANDLOCK COORDINATOR labels=denied source_graphs=denied archives=denied", flush=True)
