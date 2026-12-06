"""Check registered code and frozen S10a/S11A manifests before importing experiment modules."""
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S10A = ROOT / 'experiments/s10a_路线B三载体无标签预检与同规模验证_20261206'
S11A = ROOT / 'experiments/s11a_规模差WL不变正则前置验证_20261206'
PLAN_SHA = '4c55caf51e3404b691e512cab57ac5378f994ad8d4084ef4a5c2aad50a45635b'
S10_SHA = 'e8e90611ec4acbd95ca8009adaa45616ad474e52a441845144d1f41fe3a0058a'
S11A_SHA = '340fd6e819792107c9406f6289c48d4c4b5facccb6c61a08766c5a3b287b6002'


def verified_bytes(path, digest):
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise PermissionError(f'Unsafe frozen input {path}')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        start = os.fstat(stream.fileno())
        raw = stream.read()
        end = path.stat()
        if (start.st_dev, start.st_ino, start.st_size, start.st_mtime_ns, start.st_ctime_ns) != (
                end.st_dev, end.st_ino, end.st_size, end.st_mtime_ns, end.st_ctime_ns):
            raise PermissionError(f'Input moved while reading {path}')
    if sha256(raw).hexdigest() != digest:
        raise PermissionError(f'Changed frozen input {path}')
    return raw


def registered_s10a():
    return json.loads(verified_bytes(S10A / 'blind_manifest.json', S10_SHA))


def registered_s11a():
    return json.loads(verified_bytes(S11A / 'blind_manifest.json', S11A_SHA))


def check_code():
    verified_bytes(Path(__file__).resolve().parents[1] / 'configs/plan.json', PLAN_SHA)
    for folder, loader in ((S10A, registered_s10a), (S11A, registered_s11a)):
        manifest = loader()
        for name, digest in manifest['code'].items():
            verified_bytes(folder / name, digest)
        for name, digest in manifest['upstream'].items():
            path = ROOT / name
            if path.suffix == '.py':
                verified_bytes(path, digest)


if __name__ == '__main__':
    check_code()
