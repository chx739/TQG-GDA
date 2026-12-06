"""Registered S11B grid and paths."""
from pathlib import Path
import sys

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
S10A=EXP.with_name('s10a_路线B三载体无标签预检与同规模验证_20261206')
sys.path.insert(0,str(S10A/'scripts'))
from s10_io import S8C,S9,check,encode,load,publish,read_arrays,rng_for,save,save_npz,sha,units

PLAN=EXP/'configs/plan.json'
ANCHORS=('gine_raw','wl_raw','fixed_fusion','source_wl_laplacian|S','exposure_hazard|S')
MAIN=('ad_disambig','ad_source_reweight','ad_anchored_dfr')
COMPARATORS=('random_dfr','entropy_dfr','simatta_dfr','naive_divdis_select')
QUERY_METHODS=dict(random=(COMPARATORS[0],),entropy=(COMPARATORS[1],),
                   simatta_style=(COMPARATORS[2],),naive_divdis=(COMPARATORS[3],),
                   ad_composite=MAIN,ad_no_tail=('ad_no_tail',),ad_no_div=('ad_no_div',),ad_2round=('ad_2round',))


def cohorts(plan):
    for k in plan['budgets']:
        for strategy in ('random','entropy','simatta_style','naive_divdis','ad_composite'):
            seeds=plan['query_seeds'] if strategy in ('random','simatta_style') else (
                [0,*plan['div_seeds']] if strategy=='ad_composite' else [0])
            for seed in seeds:
                yield strategy,k,seed
        if k==plan['ablation_budget']:
            for name in ('ad_no_tail','ad_no_div','ad_2round'):
                yield name,k,0


def tag(name,k,seed,view):
    return f'{name}__K{k}__R{seed}__{view}'


def query_tag(name,k,seed):
    return f'{name}__K{k}__R{seed}'


def methods(plan):
    yield from ((name,0,0,view) for name in ANCHORS for view in ('single','wl'))
    for strategy,k,seed in cohorts(plan):
        yield from ((method,k,seed,view) for method in QUERY_METHODS[strategy] for view in ('single','wl'))


def source_key(u):
    return u.source_key if u.dataset=='mut' else 'mol-'+u.backbone


def groups(plan):
    result={}
    for u in units(plan):
        result.setdefault(source_key(u),[]).append(u)
    return result


def blind_files(folder,u):
    d=folder/'results'/u.name
    return d/'blind_artifacts.json',d/'blind_predictions.npz'


def oracle_files(folder,u):
    d=folder/'results'/u.name
    return d/'query_registration.json',d/'oracle_receipts.jsonl'


def scored_files(folder,u):
    d=folder/'results'/u.name
    return d/'scored.json',d/'paired.npz'
