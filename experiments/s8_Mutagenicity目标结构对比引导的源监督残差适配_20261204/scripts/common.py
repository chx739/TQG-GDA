"""File formats, registered unit IDs and repository locations."""
from dataclasses import dataclass
import hashlib
import json
import os
import sys
from pathlib import Path
import tempfile

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))
S2_PACKAGE = 'experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts'
S2 = ROOT / 'experiments/s2_Mutagenicity单源P1与强基线_20261128/results/p1-001'
S3 = ROOT / 'experiments/s3_共享结构偏移与源损失诊断_20261129/results/dev-001/oracle'
S7 = ROOT / 'experiments/s7_Mutagenicity直接估计强源排序的净纠错_20261202'
S7_RUN = S7 / 'results/run-001'
TORCH_PYTHON = '/home/hxchen/anaconda3/envs/bfn4jet/bin/python'


@dataclass(frozen=True, order=True)
class Unit:
    track: str
    split: str
    case: str
    seed: int

    @property
    def name(self):
        return f'{self.split}-{self.seed}-{self.track}-{self.case}'

    @property
    def group(self):
        return self.track, self.split, self.case


def units(plan):
    return [Unit(track, split, case, seed)
            for track in sorted(plan['tracks'])
            for split, cases in sorted(plan['splits'].items())
            for case in cases for seed in plan['seeds']]


def suite_methods(plan, unit):
    result = {'main': plan['primary_methods'] + plan['mechanism_methods']}
    sensitivity = plan['sensitivity']
    if unit.track == sensitivity['track'] and unit.case in sensitivity['cases']:
        for suite in sensitivity['suites']:
            if suite == 'lambda_sweep':
                result.update({lambda_key(value): sensitivity['lambda_methods']
                               for value in plan['lambda_grid']})
            else:
                result[suite] = sensitivity['core_methods']
    return result


def lambda_key(value):
    return f'lambda_sweep/{value:g}'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Frozen digest mismatch at {path}')
    return json.loads(data)


def seed_for(salt, *parts):
    data = json.dumps([salt, *parts], ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big')


def array_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':'), default=array_json) + '\n').encode()


def publish(path, data):
    """Atomically install immutable bytes with idempotent retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data:
                    raise FileExistsError(f'Existing artifact differs: {path}') from None
        finally:
            temporary.unlink()


def save(path, value):
    publish(path, encode_json(value))
