"""Frozen V19 grid. Data identities are used only by the adapter and reporting."""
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
FROZEN = ('gine', 'kernel', 'anchor', 'raw_pair', 'raw_gine', 'raw_kernel')
REFERENCES = ('anchor', 'source_ce', 'shuffle_T', 'marginals', 'stop_body', 'evidence_only')
DIRECTIONS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
WIDTH, DEPTH, DIM = (PLAN[k] for k in ('width', 'depth', 'dim'))
FOLDS, EPOCHS, BATCH, STEPS = (PLAN[k] for k in ('folds', 'epochs', 'batch', 'steps'))
BASE_OPT = PLAN['base_opt']
CLIP, REG = PLAN['clip'], PLAN['regularization']


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Method:
    key: str
    strength: float = 1.0
    keep: float = 0.5
    lr: float = PLAN['lr']
    steps: int = STEPS


def students(profile):
    require(profile in ('quick', 'main', 'full'), 'bad PROFILE')
    out = [Method(k) for k in ('v19', *REFERENCES[1:])]
    if profile != 'quick':
        out += [Method('fixed_mix'), Method('plain_view'), Method('no_keep', keep=0.)]
        for field, a, b in [('strength', .25, 4.), ('keep', .125, 2.),
                            ('lr', .00003, .0003), ('steps', 8, 32)]:
            for side, v in [('low', a), ('high', b)]:
                out.append(replace(Method(field+'_'+side), **{field:v}))
    if profile == 'full':
        for i,(a,b,c) in enumerate(product((.25,4.), (.125,2.), (.00003,.0003))):
            out.append(Method(f'joint_{i:02}', a,b,c))
    return tuple(out)


def keys(profile):
    return (*FROZEN, *(m.key for m in students(profile)))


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
        require(ROOT == repo / 'experiments/GraphCPF-v19', 'wrong REPO')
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
                    seeds=SEEDS, frozen=FROZEN, arms=[asdict(m) for m in grid],
                    backbone=dict(width=WIDTH, depth=DEPTH, trainable='all GINE + neural coefficients'),
                    base=dict(folds=FOLDS, epochs=EPOCHS,batch=BATCH, **BASE_OPT),
                    update=dict(head_lr=PLAN['head_lr'], clip=CLIP, chunk=PLAN['chunk']),
                    fits_per_unit=dict(gine=base, svm=base, lr=base, calibration=4*len(SEEDS)*3,
                        adaptation=len(grid)*directions*FOLDS,
                        optimizer_steps=sum(m.steps for m in grid)*directions*FOLDS),
                    gpu='RTX 4080 or RTX 4080 SUPER >= 15000 MiB', primary_metric=PLAN['primary_metric'],
                    inputs='current source + unlabeled target, K=0', status=PLAN['status'])
