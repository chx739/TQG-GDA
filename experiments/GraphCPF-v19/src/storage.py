"""Canonical bytes, exclusive creation and content-addressed receipts."""
import hashlib
import json
import os

from config import require


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    require(path.is_file() and not path.is_symlink(), f'not a regular file: {path}')
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


def read_json(path, expected=None):
    require(not path.is_symlink(), f'symlink {path}')
    raw = path.read_bytes()
    require(expected is None or sha(raw) == expected, f'digest mismatch {path}')
    return json.loads(raw)


def save(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        f.write(raw)
    return sha(raw)


def record(path, obj):
    return save(path, encode(obj))
