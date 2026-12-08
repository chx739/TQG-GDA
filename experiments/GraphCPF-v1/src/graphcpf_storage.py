"""Atomic publication and exact artifact/asset identities."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
import secrets

from graphcpf_entry import data_assets, regular_file


def sha256_file(path):
    with regular_file(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_pins(root, plan):
    for key, path in data_assets(root.parents[1], plan).items():
        if sha256_file(path) != plan["pins"][key]:
            raise ValueError(f"unlabeled asset pin mismatch for {key}")


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, contents, mode=0o644):
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(12)}.tmp")
    # The coordinator can publish in reports/ without read access to its other files.
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), mode)
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def experiment_lock(root):
    results = root / "results"
    results.mkdir(exist_ok=True)
    if results.resolve() != results:
        raise ValueError("results must be a regular experiment directory")
    fd = os.open(results / ".graphcpf.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield results


def checkpoint_name(seed, source):
    return f"checkpoint-seed{seed}-M{source}.pt"


def adapter_name(seed, source, target):
    return f"adapter-seed{seed}-M{source}-M{target}.pt"


def unit_name(seed, source, target):
    return f"unit-seed{seed}-M{source}-M{target}.json"


def directions(plan):
    return [(s, t) for s in plan["domains"] for t in plan["domains"] if s != t]
