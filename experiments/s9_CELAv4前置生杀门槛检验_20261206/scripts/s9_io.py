"""Registered units and shared deterministic artifact helpers."""
from dataclasses import dataclass
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
S8 = EXP.parent/'s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204'
S8B = EXP.parent/'s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205'
S8C = EXP.parent/'s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205'
sys.path.extend(str(p/'scripts') for p in (S8, S8B, S8C))
from s8c_io import TORCH_PYTHON, ROOT, check, encode, load, max_error, publish, save, save_npz, sha
from common import seed_for


@dataclass(frozen=True)
class Unit:
    dataset: str
    backbone: str
    case: str
    seed: int

    @property
    def name(self):
        return f'{self.dataset}-{self.backbone}-{self.case}-{self.seed}'

    @property
    def source_key(self):
        return f'mut-{self.backbone}-{self.seed}' if self.dataset == 'mut' else 'mol-3405'

    @property
    def graph_key(self):
        return self.backbone if self.dataset == 'mut' else 'mol'


def units(plan):
    mut, mol = plan['mutagenicity'], plan['molhiv']
    return ([Unit('mut', split, case, seed) for split in mut['splits'] for seed in mut['seeds'] for case in mut['cases']]
            + [Unit('mol', model, case, plan['seed']) for model in mol['backbones'] for case in mol['cases']])


def model_units(plan, key):
    return [u for u in units(plan) if u.source_key == key]


def history_key(name):
    return f'{name:g}'
