"""Frozen V18 grid. Data identities are used only by the adapter and reporting."""
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
import json
import os
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / 'configs/plan.json').read_bytes())
ADAPTERS = {ds: json.loads((ROOT / 'datasets' / ds / 'plan.json').read_bytes()) for ds in PLAN['datasets']}
COUNTS = {ds: spec['graphs'] for ds, spec in ADAPTERS.items()}
PREFIX = {'edge': 'idx', 'node': 'node'}
SEEDS = tuple(PLAN['seeds'])
FROZEN = ('gine', 'kernel', 'anchor')
REFERENCES = ('anchor', 'direct_view', 'source_map', 'shuffle_T', 'ordinary_aux', 'stop_task')
DIRECTIONS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
WIDTH, STUDENT_WIDTH, DEPTH, DIM = (PLAN[k] for k in ('width', 'student_width', 'depth', 'dim'))
FOLDS, EPOCHS, BATCH, STEPS = (PLAN[k] for k in ('folds', 'epochs', 'batch', 'steps'))
BASE_OPT, STUDENT_OPT = PLAN['base_opt'], PLAN['student_opt']
CLIP, REG = PLAN['clip'], PLAN['regularization']


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Method:
    key: str
    alpha: float = 0.2
    lam: float = 0.5
    cap: float = 1.0


def students(profile):
    require(profile in ('quick', 'main', 'full'), 'bad PROFILE')
    methods = [Method(k) for k in ('v18', *REFERENCES[2:])]
    if profile != 'quick':
        methods.extend([Method('no_cross_loss', lam=0.), Method('no_partial'), Method('free_update')])
        for field, low, high in [('alpha', 0.05, 0.8), ('lam', 0.15, 1.5), ('cap', 0.5, 2.)]:
            for tag, value in zip(('half', 'double') if field == 'cap' else ('low', 'high'), (low, high)):
                methods.append(replace(Method(f'{field}_{tag}'), **{field: value}))
    if profile == 'full':
        for a, l, c in product((0.05, 0.8), (0.15, 1.5), (0.5, 2.)):
            methods.append(Method(f'corner_{a}_{l}_{c}', a, l, c))
    return tuple(methods)


def keys(profile):
    return (*FROZEN, 'direct_view', *(m.key for m in students(profile)))


@dataclass(frozen=True)
class Plan:
    repo: Path
    data: Path
    out: Path
    run_id: str
    profile: str
    units: tuple[str, ...]

    @classmethod
    def current(cls):
        scope, shift = os.getenv('SCOPE', 'all').lower(), os.getenv('SHIFT', 'both').lower()
        units = tuple(f'{ds}_{s}' for ds in COUNTS for s in PREFIX
                      if scope in ('all', ds.lower()) and shift in ('both', s))
        require(units, 'invalid SCOPE or SHIFT')
        rid = os.getenv('RUN_ID', '')
        require(not rid or re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]*', rid), 'invalid RUN_ID')
        repo, data, out = (Path(os.environ[k]).resolve() for k in ('REPO', 'DATA', 'OUT'))
        require(ROOT == repo / 'experiments/GraphCPF-v18', 'wrong REPO')
        require(not out.is_relative_to(repo) and not out.is_relative_to(data), 'OUT overlaps inputs')
        for base in (Path(sys.prefix).resolve(), Path(os.environ['DEPS']).resolve()):
            require(base.is_dir() and not any(p.is_relative_to(base) or base.is_relative_to(p)
                                              for p in (repo, data, out)), 'dependency roots overlap task data')
        return cls(repo, data, out, rid, os.getenv('PROFILE', 'main'), units)

    @property
    def work(self):
        return self.out / self.run_id

    @property
    def receipts(self):
        return self.out / (self.run_id + '.receipts')

    def specification(self):
        grid = students(self.profile)
        base = 4 * len(SEEDS) * FOLDS
        directions = len(DIRECTIONS) * len(SEEDS)
        return dict(primary_key=PLAN['primary_key'], profile=self.profile, dataset_shifts=self.units,
                    seeds=SEEDS, frozen=FROZEN, direct_view=asdict(Method('direct_view', lam=0.)),
                    students=[asdict(m) for m in grid], student_count=len(grid),
                    backbone=dict(width=WIDTH, student_width=STUDENT_WIDTH, depth=DEPTH, dim=DIM),
                    base=dict(folds=FOLDS, epochs=EPOCHS, batch=BATCH, **BASE_OPT),
                    update=dict(steps=STEPS, clip=CLIP, l2=REG, **STUDENT_OPT),
                    fits_per_unit=dict(gine=base, svm=base, lr=base, calibration=4 * len(SEEDS) * 3,
                                       direct_view=directions, student=len(grid) * directions,
                                       probe=len(grid) * directions),
                    gpu='RTX 4080 SUPER >= 15000 MiB', primary_metric=PLAN['primary_metric'],
                    inputs='current source + unlabeled target, K=0', status=PLAN['status'])
