"""Registered model groups, immutable IO and file identities."""
from pathlib import Path
import sys

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
S10A=EXP.with_name('s10a_路线B三载体无标签预检与同规模验证_20261206')
sys.path.insert(0,str(S10A/'scripts'))
from s10_io import S8B,S8C,S9,check,encode,load,publish,read_arrays,rng_for,save,save_npz,sha,units

PLAN=EXP/'configs/plan.json'
BASELINES=('gine_raw','wl_raw','fixed_fusion')
PROTOCOLS=('iid_val','size_cv_up','size_cv_bi')
PRIMARY=('iso_wl_lap','size_weighted_wl','contrastive_wl_debias','hard_gap_wl')
PLAIN='plain_source_ridge'


def source_key(unit):
    return unit.source_key if unit.dataset=='mut' else 'mol-'+unit.backbone


def source_groups(plan):
    result={}
    for unit in units(plan):
        result.setdefault(source_key(unit),[]).append(unit)
    return result


def model_rows(plan):
    cfg=plan['grid']
    out={PLAIN:(PLAIN,0.,0.)}
    for family,grid in zip(PRIMARY,('iso','size','debias','gap'),strict=True):
        for lam in cfg[grid]:
            for gamma in cfg['gamma'] if grid=='debias' else (0.,):
                suffix=f'/{lam:g}'+(f'/gamma={gamma:g}' if grid=='debias' else '')
                out[family+suffix]=(family,float(lam),float(gamma))
    for depth in plan['wl']['ablation_depths']:
        name=f'size_weighted_wl_h{depth}'
        out[name]=(name,1.,0.)
    return out


def names(plan):
    cells=list(model_rows(plan))+[f'{f}/{p}' for f in PRIMARY for p in PROTOCOLS]
    cells+=['exposure_source','gated_exposure']
    return (*cells,)


def views(plan):
    return (*BASELINES,*(f'{f}|{v}' for f in names(plan) for v in ('single','wl')))


def source_path(folder,key):
    return folder/'results/source'/f'{key}.json'


def blind_paths(folder,u):
    stem=folder/'results/blind'/u.name
    return stem.with_suffix('.json'),stem.with_suffix('.npz')


def score_paths(folder,u):
    stem=folder/'results/scores'/u.name
    return stem.with_suffix('.json'),stem.with_suffix('.npz')
