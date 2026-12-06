"""Registered S11B-v2 method grid, ablation cohorts, and artifact paths."""
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
S10A = EXP.with_name('s10a_路线B三载体无标签预检与同规模验证_20261206')
S11A = EXP.with_name('s11a_规模差WL不变正则前置验证_20261206')
for _p in (S11A / 'scripts', S10A / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from s10_io import S8C, S9, check, encode, load, publish, read_arrays, rng_for, save, save_npz, sha, units

PLAN = EXP / 'configs/plan.json'

ANCHORS = (
    'gine_raw',
    'wl_raw',
    'fixed_fusion',
    'plain_source_ridge',
    'size_weighted_wl/1|S',
    'dir_source_anchor|S',
    'exposure_hazard|S',
)

COMPARATORS = (
    'random_dfr',
    'entropy_dfr',
    'simatta_dfr',
    'naive_divdis_select',
    'v1_disambig',
)

MAIN = (
    'ad_v2_disambig',
    'ad_v2_reweight',
    'ad_v2_dir_anchored',
    'ad_v2_unified',
)

ABLATION_STRATEGIES = (
    'v2_no_jsd',
    'v2_no_cluster',
    'v2_no_divdis',
    'v2_no_dir_anchor',
    'v2_simatta_query',
)

QUERY_METHODS = dict(
    random=('random_dfr',),
    entropy=('entropy_dfr',),
    simatta_style=('simatta_dfr',),
    naive_divdis=('naive_divdis_select',),
    ad_v1_composite=('v1_disambig',),
    ad_v2_query=MAIN,
    v2_no_jsd=('v2_no_jsd_dir_anchored', 'v2_no_jsd_unified'),
    v2_no_cluster=('v2_no_cluster_dir_anchored', 'v2_no_cluster_unified'),
    v2_no_divdis=('v2_no_divdis_dir_anchored', 'v2_no_divdis_unified'),
    v2_no_dir_anchor=('v2_no_dir_anchor_dir_anchored', 'v2_no_dir_anchor_unified'),
    v2_simatta_query=('v2_simatta_query_dir_anchored', 'v2_simatta_query_unified'),
)

OFFICIAL_FALLBACK_METHODS = frozenset((
    'random_dfr',
    'entropy_dfr',
    'simatta_dfr',
    'v1_disambig',
    'ad_v2_disambig',
))

DIR_ANCHORED_METHODS = frozenset((
    'ad_v2_dir_anchored',
    'v2_no_jsd_dir_anchored',
    'v2_no_cluster_dir_anchored',
    'v2_no_divdis_dir_anchored',
    'v2_no_dir_anchor_dir_anchored',
    'v2_simatta_query_dir_anchored',
))

UNIFIED_METHODS = frozenset((
    'ad_v2_unified',
    'v2_no_jsd_unified',
    'v2_no_cluster_unified',
    'v2_no_divdis_unified',
    'v2_no_dir_anchor_unified',
    'v2_simatta_query_unified',
))


def cohorts(plan):
    for k in plan['budgets']:
        for strategy in ('random', 'entropy', 'simatta_style', 'naive_divdis', 'ad_v1_composite', 'ad_v2_query'):
            seeds = plan['query_seeds'] if strategy in ('random', 'simatta_style') else (
                [0, *plan['div_seeds']] if strategy == 'ad_v2_query' else [0]
            )
            for seed in seeds:
                yield strategy, k, seed
        if k == plan['ablation_budget']:
            for name in ABLATION_STRATEGIES:
                yield name, k, 0


def tag(name, k, seed, view):
    return f'{name}__K{k}__R{seed}__{view}'


def query_tag(name, k, seed):
    return f'{name}__K{k}__R{seed}'


def methods(plan):
    yield from ((name, 0, 0, view) for name in ANCHORS for view in ('single', 'wl'))
    for strategy, k, seed in cohorts(plan):
        yield from ((method, k, seed, view) for method in QUERY_METHODS[strategy] for view in ('single', 'wl'))


def source_key(u):
    return u.source_key if u.dataset == 'mut' else 'mol-' + u.backbone


def groups(plan):
    result = {}
    for u in units(plan):
        result.setdefault(source_key(u), []).append(u)
    return result


def blind_files(folder, u):
    d = folder / 'results' / u.name
    return d / 'blind_artifacts.json', d / 'blind_predictions.npz'


def oracle_files(folder, u):
    d = folder / 'results' / u.name
    return d / 'query_registration.json', d / 'oracle_receipts.jsonl'


def scored_files(folder, u):
    d = folder / 'results' / u.name
    return d / 'scored.json', d / 'paired.npz'
