"""Paths, pinned read-only S11B-v2/S11A/S10a imports, unit registry, and deterministic I/O."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np


EXP = Path(__file__).resolve().parents[1]
REGISTERED_PLAN_SHA256 = '90ffd8d765896cf183c216e169efe10f9d897678b5192ce2319a881f0007e4da'
ROOT = EXP.parent.parent
_FROZEN_ROOT = ROOT
DATASETS_DIR = ROOT.parent / 'datasets'
DATA_DIR = ROOT / 'data'
S6_DATA = ROOT / 'experiments/s6_ogbg-molhiv节点规模迁移_20261201/results/a-3405-native/data'
S9 = ROOT / 'experiments/s9_CELAv4前置生杀门槛检验_20261206'
S10A = ROOT / 'experiments/s10a_路线B三载体无标签预检与同规模验证_20261206'
S11A = ROOT / 'experiments/s11a_规模差WL不变正则前置验证_20261206'
S11B_V2 = ROOT / 'experiments/s11b_v2_稀有阳性感知与方向锚定主动消歧_20261206'
UPSTREAM_PIN_PATHS = {
    (folder / 'scripts' / name).relative_to(ROOT).as_posix()
    for folder, names in (
        (S11B_V2, ('s11b_v2_hypotheses.py', 's11b_v2_query.py', 's11b_v2_update.py', 's11b_v2_oracle.py', 's11b_v2_io.py', 's11b_v2_blind.py')),
        (S11A, ('s11_operators.py',)),
        (S10A, ('s10_laplacian.py', 's10_linear.py', 's10_io.py', 's10_stats.py')),
        (S9, ('s9_math.py', 's9_io.py')),
    )
    for name in names
} | {
    (ROOT / 'experiments/s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/scripts/s8c_probes.py').relative_to(ROOT).as_posix(),
}
UPSTREAM_MODULE_PATHS = {
    's11b_v2_hypotheses': S11B_V2 / 'scripts/s11b_v2_hypotheses.py',
    's11b_v2_query': S11B_V2 / 'scripts/s11b_v2_query.py',
    's11b_v2_update': S11B_V2 / 'scripts/s11b_v2_update.py',
    's11b_v2_oracle': S11B_V2 / 'scripts/s11b_v2_oracle.py',
    's11b_v2_io': S11B_V2 / 'scripts/s11b_v2_io.py',
    's11b_v2_blind': S11B_V2 / 'scripts/s11b_v2_blind.py',
    's11_operators': S11A / 'scripts/s11_operators.py',
    's10_laplacian': S10A / 'scripts/s10_laplacian.py',
    's10_linear': S10A / 'scripts/s10_linear.py',
    's10_io': S10A / 'scripts/s10_io.py',
    's10_stats': S10A / 'scripts/s10_stats.py',
    's9_math': S9 / 'scripts/s9_math.py',
    's9_io': S9 / 'scripts/s9_io.py',
    's8c_probes': ROOT / 'experiments/s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/scripts/s8c_probes.py',
}

TORCH_PYTHON = Path('/home/hxchen/anaconda3/envs/bfn4jet/bin/python')
BASE_PYTHON = Path('/home/hxchen/anaconda3/bin/python')

for _p in (S11B_V2 / 'scripts', S11A / 'scripts', S10A / 'scripts', S9 / 'scripts'):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.append(_s)

ZERO_METHODS = (
    'gnn_raw',
    'tent',
    'wl_raw',
    'fixed_fusion',
    'plain_source_ridge',
    'size_weighted_wl/1|S',
    'dir_source_anchor|S',
)

ACTIVE_METHODS = (
    'random_dfr',
    'entropy_dfr',
    'simatta_dfr',
    'naive_divdis_select',
    'ad_v2_dir_anchored',
    'ad_v2_unified',
)

QUERY_STRATEGIES = (
    'random',
    'entropy',
    'simatta',
    'ad_v2_query',
)

VIEWS = ('single', 'wl')


@dataclass(frozen=True)
class Unit:
    dataset: str
    direction: str
    backbone: str
    seed: int

    @property
    def name(self) -> str:
        return f'{self.dataset}-{self.direction}-{self.backbone}-{self.seed}'

    @property
    def split_key(self) -> str:
        return f'{self.dataset}_{self.direction}'

    @property
    def scope(self) -> str:
        return f'{self.dataset}/{self.direction}/{self.backbone}'


def units(plan: dict) -> tuple[Unit, ...]:
    out = []
    for ds, cfg in plan['datasets'].items():
        for direction in cfg['directions']:
            for backbone in cfg['backbones']:
                for seed in cfg['seeds']:
                    out.append(Unit(ds, direction, backbone, int(seed)))
    return tuple(out)


def digest_file(path: Path) -> str:
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_pin(path: Path, expected: str) -> Path:
    path = Path(path)
    actual = digest_file(path)
    _require_sha(path, expected, actual)
    return path


def verify_registered_plan(path: Path, supplied: dict | None = None) -> dict:
    path = Path(path).resolve()
    if path != (EXP / 'configs/plan.json').resolve():
        raise PermissionError('S12 requires the canonical registered plan path')
    raw = read_pinned(path, REGISTERED_PLAN_SHA256)
    pinned = json.loads(raw)
    if supplied is not None and supplied != pinned:
        raise PermissionError('Supplied plan differs from the registered plan snapshot')
    return pinned


def _require_sha(path, expected, actual):
    if actual != expected:
        raise PermissionError(f'SHA-256 mismatch for {path}: expected {expected}, got {actual}')


def read_pinned(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    _require_sha(path, expected, sha256(data).hexdigest())
    return data


def verify_upstream_pins(plan: dict) -> dict[str, str]:
    pins = {}
    registered = plan['pinned_upstream_scripts']
    if set(registered) != UPSTREAM_PIN_PATHS:
        raise PermissionError('Invalid roster of frozen upstream scripts')
    for rel, expected in registered.items():
        path = check_pin(ROOT / rel, expected)
        pins[rel] = expected
    for name, frozen_path in UPSTREAM_MODULE_PATHS.items():
        module = sys.modules.get(name)
        rel = frozen_path.relative_to(_FROZEN_ROOT).as_posix()
        expected_path = ROOT / rel
        if ROOT == _FROZEN_ROOT and module is not None and Path(module.__file__).resolve() != expected_path.resolve():
            raise PermissionError(f'Unexpected imported module origin for {name}: {module.__file__}')
        if module is not None:
            check_pin(expected_path, registered[rel])
    return pins


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_text(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


def save_json(path: Path, obj, *, mode: int | None = None) -> Path:
    return save_text(path, json_text(obj), mode=mode)


def save_text(path: Path, text: str, *, mode: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    if mode is not None:
        os.chmod(tmp_path, mode)
    tmp_path.replace(path)
    return path


@contextmanager
def artifact_writer_lock(exp_dir: Path, *, exclusive: bool, inherited_fd: int | None = None):
    """Coordinate Stage-A/blind writers with the one-way blind freeze."""
    if inherited_fd is not None:
        fd = int(inherited_fd)
        # The child inherited the same open file description while its parent owns
        # the exclusive lock. flock is associated with that description.
        yield fd
        return
    lock_dir = Path(exp_dir) / 'results'
    lock_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_dir / '.writer.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield fd
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def save_npz(path: Path, arrays: dict, *, mode: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('wb', dir=path.parent, delete=False, suffix='.npz') as tmp:
        np.savez(tmp, **arrays)
        tmp_path = Path(tmp.name)
    if mode is not None:
        os.chmod(tmp_path, mode)
    tmp_path.replace(path)
    return path


def rng_for(plan: dict, *parts) -> np.random.Generator:
    raw = json.dumps([plan['salt'], *parts], ensure_ascii=False, separators=(',', ':')).encode()
    seed = int.from_bytes(sha256(raw).digest()[:8], 'big')
    return np.random.default_rng(seed)


def tag(method: str, k: int, seed: int, view: str) -> str:
    return f'{method}__K{int(k)}__R{int(seed)}__{view}'


def query_tag(strategy: str, k: int, seed: int) -> str:
    return f'{strategy}__K{int(k)}__R{int(seed)}'


def cohorts(plan: dict) -> list[tuple[str, int, int]]:
    out = []
    for k in plan['budgets']:
        k = int(k)
        for qseed in plan['query_seeds']:
            out.append(('random', k, int(qseed)))
            out.append(('simatta', k, int(qseed)))
        out.append(('entropy', k, 0))
        out.append(('ad_v2_query', k, 0))
    k_div = int(plan['div_seed_budget'])
    for dseed in plan['div_seeds']:
        out.append(('ad_v2_query', k_div, int(dseed)))
        if plan.get('unified_div_seed_audit', False):
            out.append(('ad_v2_unified', k_div, int(dseed)))
    return out


def code_files(exp_dir: Path = EXP) -> dict[str, str]:
    rel_paths = [
        '.gitignore',
        'EXPERIMENT_DESIGN.md',
        'configs/plan.json',
        'run.sh',
    ]
    for folder in ('scripts', 'tests'):
        d = exp_dir / folder
        if d.is_dir():
            for p in sorted(d.glob('*.py')):
                rel_paths.append(p.relative_to(exp_dir).as_posix())
    return {rel: digest_file(exp_dir / rel) for rel in sorted(rel_paths) if (exp_dir / rel).is_file()}


