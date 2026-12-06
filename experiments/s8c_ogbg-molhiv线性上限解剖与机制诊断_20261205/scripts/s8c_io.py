"""Path registration and deterministic artifact I/O."""
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
S6 = EXP.parent / 's6_ogbg-molhiv节点规模迁移_20261201'
S8 = EXP.parent / 's8_Mutagenicity目标结构对比引导的源监督残差适配_20261204'
S8B = EXP.parent / 's8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205'
sys.path.extend((str(S6 / 'scripts'), str(S8 / 'scripts'), str(ROOT)))
TORCH_PYTHON = '/home/hxchen/anaconda3/envs/bfn4jet/bin/python'
ROLES = ('train', 'val', 'H0_A', 'H0_H', 'H3_A', 'H3_H')
SCORED = ('val', 'H0_H', 'H3_H')
REFERENCE = {'val': 'train', 'H0_H': 'H0_A', 'H3_H': 'H3_A'}
BACKBONES = ('full_gine', 'strict_gine')
BLOCKS = ('L0_mean', 'L0_max', 'L1_mean', 'L1_max')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path, digest):
    if path.is_symlink() or sha(path) != digest:
        raise ValueError(f'Unexpected asset digest at {path}')
    return path


def load(path):
    return json.loads(path.read_bytes())


def _convert(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(type(item).__name__)


def encode(item):
    return (json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                       allow_nan=False, default=_convert) + '\n').encode()


def _publish(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.is_symlink() or sha(path) != sha(tmp):
                    raise ValueError(f'Existing artifact differs at {path}') from None
        finally:
            tmp.unlink()


def publish(path, data):
    _publish(path, lambda stream: stream.write(data))


def save(path, data):
    publish(path, encode(data))


def save_npz(path, arrays):
    _publish(path, lambda stream: np.savez(stream, **arrays))


def max_error(tag, got, expected, tolerance):
    a, b = np.asarray(got), np.asarray(expected)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'{tag} shape or finiteness differs')
    error = float(np.max(np.abs(a - b), initial=0.))
    if error >= tolerance:
        raise ValueError(f'{tag} absolute replay error {error:.12g} exceeds {tolerance:g}')
    return error
