"""Linux Landlock rules for workers, coordinator, and preparation."""

import ctypes
import os
from pathlib import Path
import platform
import sys
import tempfile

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
        "/usr/lib",
        "/usr/lib64",
        "/usr/share",
        "/lib",
        "/lib64",
        "/sys",
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/proc/stat",
        "/proc/self/maps",
        "/proc/self/status",
        "/proc/self/mountinfo",
        "/proc/driver/nvidia",
        "/proc/sys/kernel",
        "/proc/sys/vm",
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/etc/passwd",
        "/etc/group",
        "/etc/hosts",
        "/dev/null",
        "/dev/urandom",
        "/dev/random",
        "/dev/zero",
        "/dev/shm",
    )
    paths = [Path(sys.prefix), Path(sys.base_prefix), *map(Path, system), *Path("/dev").glob("nvidia*")]
    return [p for p in paths if p.exists()]


def configure_runtime(directory):
    temporary = Path(directory)
    os.environ.update(
        TMPDIR=str(temporary),
        XDG_CACHE_HOME=str(temporary / "cache"),
        CUDA_CACHE_PATH=str(temporary / "cuda"),
    )
    tempfile.tempdir = str(temporary)
