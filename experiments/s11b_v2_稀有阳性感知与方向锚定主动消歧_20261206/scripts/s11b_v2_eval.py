"""Post-seal evaluation metrics and synchronous paired graph bootstrap for S11B-v2."""
from collections import defaultdict

import numpy as np
from scipy.special import expit

from s11b_v2_io import COMPARATORS, MAIN, methods, rng_for, tag
from s10_linear import nll
from s10_stats import PairAUC, bootstrap_weights, interval, metrics, sampled_ap

KEYS = ('auc', 'ap', 'same_v', 'near_v', 'nll', 'brier')


def scalar(m, key):
    return m[key]['auc'] if key in ('same_v', 'near_v') else m[key]


def metric_boot(y, size, s, l, w, wf, has_logit, keys):
    result = {}
    for key in keys:
        if key in ('auc', 'same_v', 'near_v'):
            v, r = (np.zeros_like(size), 0) if key == 'auc' else (size, 0 if key == 'same_v' else 2)
            _, pairs, credit = PairAUC(y, v, s, r).counts(w)
            result[key] = np.divide(credit, pairs, out=np.full(len(w), np.nan), where=pairs != 0)
        elif key == 'ap':
            result[key] = sampled_ap(y, s, w)
        elif has_logit:
            loss = nll(y, l) if key == 'nll' else (expit(l) - y) ** 2
            result[key] = (wf @ loss) / w.sum(1)
        else:
            result[key] = np.full(len(w), np.nan)
    return result


def score(u, y, meta, arrays, plan):
    ids, sizes = arrays['H_ids'], arrays['H_sizes']
    if y.shape != ids.shape or not np.isin(y, [0, 1]).all():
        raise PermissionError('Evaluation labels and sealed H roster differ')
    role = {'all': np.arange(len(y))}
    if u.dataset == 'mol' and u.case == 'H3':
        role['Q5'] = arrays['Q5']
    cases = {}
    draws = {}
    k0 = plan['p1']['budget']
    boot_ks = set(plan['bootstrap_budgets'])
    for name, rows in role.items():
        yy, ii, sz = y[rows], ids[rows], sizes[rows]
        if not len(rows):
            raise ValueError('Empty registered H evaluation subpool')
        cluster = (u.dataset, u.backbone, u.case) if u.dataset == 'mut' else (u.dataset, u.case)
        inverse = np.argsort(np.argsort(ii, kind='stable'), kind='stable')
        w = bootstrap_weights(len(rows), plan['bootstrap'], rng_for(plan, *cluster, name, 'bootstrap'))[:, inverse]
        wf = w.astype(float)
        cache = {}
        boot_cache = {}
        point = {}
        accum = defaultdict(list)
        for method, k, seed, view in methods(plan):
            t = tag(method, k, seed, view)
            cfg = meta['methods'][t]
            slot = cfg['slot']
            sc, log, call = [arrays[v][slot, rows] for v in ('score', 'logit', 'calls')]
            tie = meta['methods'][cfg['tie']]['slot'] if cfg['tie'] is not None else None
            limit = cfg['threshold']
            fingerprint = (slot, tie, limit, cfg['has_logit'])
            if fingerprint not in cache:
                secondary = arrays['score'][tie, rows] if tie is not None else None
                cache[fingerprint] = metrics(
                    yy, sz, sc, log if cfg['has_logit'] else None, call, limit, ii, secondary,
                )
            point[t] = cache[fingerprint]
            if k in (0, k0):
                keys = KEYS
            elif k in boot_ks and method in (*MAIN, *COMPARATORS):
                keys = ('auc',)
            else:
                continue
            prefix = tag(method, k, 0, view)
            signature = (slot, cfg['has_logit'], keys)
            if signature not in boot_cache:
                boot_cache[signature] = metric_boot(yy, sz, sc, log, w, wf, cfg['has_logit'], keys)
            for field, p in boot_cache[signature].items():
                accum[f'{name}__{prefix}__{field}__mean'].append(p)
                if seed == 0:
                    draws[f'{name}__{prefix}__{field}__main'] = p
        draws.update({key: np.stack(series).mean(0) for key, series in accum.items()})
        cases[name] = dict(n=len(yy), positives=int(yy.sum()), metrics=point)
    return dict(unit=vars(u), pools=cases), draws


def seed_stats(v):
    a = [x for x in v if x is not None]
    return (
        dict(mean=float(np.mean(a)), sd=float(np.std(a)), p10=float(np.quantile(a, .1)), n_seeds=len(a))
        if a else dict(mean=None, sd=None, p10=None, n_seeds=0)
    )


def attribute(rows, sub, tag_, metric):
    values = [scalar(row['pools'][sub]['metrics'][tag_], metric) for row in rows]
    return float(np.mean(values)) if all(x is not None for x in values) else None


def grouped_points(rows, sub, plan):
    grid = defaultdict(list)
    for method, k, seed, view in methods(plan):
        grid[tag(method, k, 0, view)].append(tag(method, k, seed, view))
    out = {}
    for key, members in grid.items():
        stats = {}
        for metric in (*KEYS, 'natural_acc', 'equal_acc'):
            v = [attribute(rows, sub, r, metric) for r in members]
            stats[metric] = dict(primary=v[0], **seed_stats(v))
        source = [r['pools'][sub]['metrics'][members[0]] for r in rows]
        for field in ('same_v', 'near_v'):
            stats[field].update({
                k: float(np.mean([v[field][k] for v in source]))
                if all(v[field][k] is not None for v in source) else None
                for k in ('pairs', 'coverage', 'positives')
            })
        out[key] = stats
    return out


def compare(scope, part, draws, sub, method, k, view, baseline, budget, base_view, metric,
            which='primary', reference='mean'):
    t = tag(method, k, 0, view)
    other = tag(baseline, budget, 0, base_view)
    a = part[t][metric][which]
    b = part[other][metric]['mean' if reference == 'mean' else 'primary']
    key = f'{sub}__{t}__{metric}__' + ('main' if which == 'primary' else 'mean')
    ref = f'{sub}__{other}__{metric}__' + ('main' if reference == 'main' else 'mean')
    if key not in draws[0] or ref not in draws[0]:
        return dict(delta=None, low=None, high=None, valid=0)
    d = np.stack([r[key] - r[ref] for r in draws]).mean(0)
    bounds = interval(d)
    if bounds['valid'] < .8 * len(d):
        bounds.update(low=None, high=None)
    return dict(delta=a - b if a is not None and b is not None else None, **bounds)


def comparisons(scope, part, draws, sub, plan):
    result = {}
    used = {(m, k, v) for m, k, _, v in methods(plan) if k > 0}
    k0 = plan['p1']['budget']
    boot_ks = set(plan['bootstrap_budgets'])
    for method, k, view in sorted(used):
        base = ()
        if k == k0:
            base = (
                ('fixed_fusion', 0, 'single', 'main'),
                ('dir_source_anchor|S', 0, view, 'main'),
                ('size_weighted_wl/1|S', 0, view, 'main'),
                ('random_dfr', k, view, 'mean'),
            )
            if method in MAIN:
                base = tuple(dict.fromkeys((*base, *[(r, k, view, 'mean') for r in COMPARATORS])))
        elif k in boot_ks and method in MAIN:
            base = (
                ('fixed_fusion', 0, 'single', 'main'),
                *[(r, k, view, 'mean') for r in COMPARATORS],
            )
        if not base:
            continue
        comp_row = {}
        for name, budget, base_view, ref in base:
            if k == k0 and name in ('fixed_fusion', 'dir_source_anchor|S', 'random_dfr'):
                keys = KEYS
            elif k == k0 and name == 'size_weighted_wl/1|S':
                keys = ('auc', 'same_v')
            elif k == k0 and method in MAIN:
                keys = ('auc', 'ap')
            else:
                keys = ('auc',)
            comp_row[name] = {
                metric: compare(scope, part, draws, sub, method, k, view, name, budget, base_view, metric, reference=ref)
                for metric in keys
            }
        result[tag(method, k, 0, view)] = comp_row
    return result
