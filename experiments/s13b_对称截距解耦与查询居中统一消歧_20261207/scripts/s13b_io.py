"""Registered upstream code and immutable experiment artifact I/O."""
from contextlib import contextmanager
import fcntl
from hashlib import file_digest, sha256
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import spec_from_file_location
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
REGISTERED_PLAN_SHA256 = '99c8a6313ede314d5fe9d4677f62d1b8260794bc143cdc756dab687f3d6770fe'
SHA = re.compile(r'[0-9a-f]{64}')


def digest(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def check_digest(actual, expected, path):
    if not isinstance(expected, str) or not SHA.fullmatch(expected) or actual != expected:
        raise PermissionError(f'SHA-256 mismatch for {path}')


def read_bound(path, expected):
    raw = path.read_bytes()
    check_digest(digest(raw), expected, path)
    return raw


def canonical_path(root, relative):
    rel = Path(relative)
    path = root / rel
    if rel.is_absolute() or '..' in rel.parts or path.resolve() != root.resolve() / rel:
        raise PermissionError(f'Invalid registered path {path}')
    return path


def read_json(path):
    return json.loads(path.read_bytes())


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def publish(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
            sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def private_file(path, flags, *, lock=False):
    """Use only a private regular inode, checking the same fd after locking."""
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    mode = 'r+b' if flags & os.O_RDWR else 'rb'
    with os.fdopen(fd, mode, buffering=0) as stream:
        if lock:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_private(path, stream)
        yield stream


def check_private(path, stream):
    opened = os.fstat(stream.fileno())
    named = path.stat(follow_symlinks=False)
    if (not stat.S_ISREG(opened.st_mode) or stat.S_IMODE(opened.st_mode) != 0o600
            or opened.st_nlink != 1 or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
        raise PermissionError(f'Expected a private 0600 regular file at {path}')
    return opened


@contextmanager
def stage_lock(folder):
    with private_file(canonical_path(folder, '.s13b.lock'), os.O_CREAT | os.O_RDWR, lock=True):
        yield


def load_registered():
    raw = read_bound(EXP / 'configs/plan.json', REGISTERED_PLAN_SHA256)
    plan = json.loads(raw)
    verify_pins(plan)
    return plan


def verify_pins(plan):
    if not set(plan['modules'].values()) <= set(plan['pins']):
        raise PermissionError('Unpinned frozen module registration')
    for rel, expected in plan['pins'].items():
        path = canonical_path(ROOT, rel)
        check_digest(file_hash(path), expected, path)


class FrozenSource(SourceFileLoader):
    """Authenticate the exact source bytes that Python executes."""

    def __init__(self, name, path, expected):
        super().__init__(name, str(path))
        self.expected = expected

    def get_code(self, fullname):
        return self.source_to_code(read_bound(Path(self.path), self.expected), self.path)


class FrozenImports(MetaPathFinder):
    def __init__(self, plan):
        self.modules = plan['modules']
        self.pins = plan['pins']

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            rel = self.modules[fullname]
            source = canonical_path(ROOT, rel)
            return spec_from_file_location(fullname, source, loader=FrozenSource(fullname, source, self.pins[rel]))
        spec = PathFinder.find_spec(fullname, path)
        if spec and spec.origin and Path(spec.origin).is_absolute():
            rel = Path(spec.origin).resolve()
            if rel.is_relative_to(ROOT) and not rel.is_relative_to(EXP):
                raise ImportError(f'Unregistered repository import {fullname} from {rel}')
        return spec


def install_frozen_imports(plan):
    # Refuse ambient modules even if their reported filename happens to match.
    existing = next((v for v in sys.meta_path if isinstance(v, FrozenImports)), None)
    if existing is not None:
        if existing.modules != plan['modules'] or existing.pins != plan['pins']:
            raise PermissionError('Frozen import registration changed in process')
        return
    if set(plan['modules']).intersection(sys.modules):
        raise PermissionError('Frozen modules were imported before registration')
    sys.meta_path.insert(0, FrozenImports(plan))


def code_manifest(folder):
    expected = {'.gitignore', 'EXPERIMENT_DESIGN.md', 'configs/plan.json', 'run.sh'}
    for directory in ('scripts', 'tests'):
        expected.update(p.relative_to(folder).as_posix() for p in (folder / directory).glob('*.py'))
    return {rel: file_hash(canonical_path(folder, rel)) for rel in sorted(expected)}
