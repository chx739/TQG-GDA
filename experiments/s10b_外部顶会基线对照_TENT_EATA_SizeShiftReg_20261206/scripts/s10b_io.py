"""Shared S10b identities, methods, paths and immutable writes."""
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
S9 = EXP.with_name('s9_CELAv4前置生杀门槛检验_20261206')
S10A = EXP.with_name('s10a_路线B三载体无标签预检与同规模验证_20261206')
sys.path[:0] = [str(S9/'scripts'), str(S10A/'scripts')]
from s9_io import S8, S8B, S8C, TORCH_PYTHON, check, encode, load, publish, save, save_npz, seed_for, sha, units

PLAN = EXP/'configs/plan.json'
TTA_KINDS = ('tent','eata','sar')
BASELINES = ('gine_raw','wl_raw','fixed_fusion')


def source_key(u):
    return u.source_key if u.dataset=='mut' else 'mol-'+u.backbone


def groups(plan):
    out = {}
    for u in units(plan):
        out.setdefault(source_key(u),[]).append(u)
    return out


def train_name(lam):
    return 'gine_repro' if lam==0 else f'sizeshiftreg_{lam:g}'


def methods(plan):
    singles = [f'{name}_ep{ep}' for name in TTA_KINDS for ep in plan['adapt']['epochs']]
    singles += [train_name(x) for x in plan['regularize']['lambda']]+['sizeshiftreg_selected']
    return (*BASELINES,*singles,*(name+'_wl' for name in singles))


def prepared(folder,key,kind):
    return folder/'results/prepared'/f'{key}-{kind}.npz'


def checkpoint(folder,key,lam):
    return folder/'results/models'/key/f'{train_name(lam)}.pt'


def source_receipt(folder,key,lam):
    return checkpoint(folder,key,lam).with_suffix('.json')


def prediction(folder,key,kind):
    return folder/'results/predictions'/f'{key}-{kind}.npz'


def read_npz(path,keys=None):
    import numpy as np
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (f.files if keys is None else keys)}


def key_for(u,method,role):
    return f'{u.name}__{method}__{role}'
