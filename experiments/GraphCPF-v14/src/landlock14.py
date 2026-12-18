"""Linux x86-64 Landlock v1. Call once in a fresh process."""

import ctypes as ct
import errno
import os
import sys
from pathlib import Path

lib = ct.CDLL(None, use_errno=True)


def call(number, *args):
    rc = lib.syscall(number, *args)
    if rc < 0:
        e = ct.get_errno()
        raise OSError(e, os.strerror(e))
    return rc


def restrict_self(read, write, deny, role):
    if call(444, 0, 0, 1) < 1 or not deny:
        raise RuntimeError("Landlock unavailable")
    mask = ct.c_uint64((1 << 13) - 1)
    fd = call(444, ct.byref(mask), 8, 0)
    rules = {}
    for p in [
        *read,
        sys.prefix,
        "/usr",
        "/etc/ld.so.cache",
        "/sys",
        "/proc/self/maps",
        "/proc/self/status",
        "/proc/cpuinfo",
    ]:
        p = Path(p).resolve(strict=True)
        rules[p] = 12 if p.is_dir() else 4
    for p in write:
        rules[Path(p).resolve(strict=True)] = 12 | 2 | 32 | 64 | 128 | 256
    for p in Path("/dev").glob("nvidia*"):
        rules[p] = 14 if p.is_dir() else 6
    rules[Path("/dev/null")] = 6
    rules[Path("/dev/urandom")] = 4
    try:
        for path, rights in rules.items():
            item = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                attr = (ct.c_uint64 * 2)(rights, item)
                call(445, fd, 1, ct.byref(attr), 0)
            finally:
                os.close(item)
        if lib.prctl(38, 1, 0, 0, 0):
            raise RuntimeError("no_new_privs")
        call(446, fd, 0)
    finally:
        os.close(fd)
    with open(read[0], "rb") as f:
        f.read(1)
    for p in deny:
        try:
            with open(p, "rb"):
                pass
        except PermissionError as exc:
            if exc.errno == errno.EACCES:
                continue
            raise
        raise RuntimeError(f"Landlock leak {p}")
    # Probe write access without O_TRUNC, O_CREAT or a data write.
    for path in deny:
        if path.name in {"prepare.json", "source.json", "blind.sha256", "score.sha256"}:
            try:
                probe = os.open(path, os.O_WRONLY | os.O_CLOEXEC)
            except PermissionError as exc:
                if exc.errno == errno.EACCES:
                    continue
                raise
            os.close(probe)
            raise RuntimeError(f"Landlock receipt write leak {path}")
    print(role, "Landlock allowed", read[0], "EACCES", len(deny), "paths", flush=True)
