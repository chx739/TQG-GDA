"""Reconcile the on-disk full S2 score tables against the registered grid."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path

from .full_score_tables import (COUNTS, DELTA, METHODS, METRICS, METRIC_KEYS, PAIR_KEYS, PROTOCOLS,
                                comparisons, summarize)
from .warm_score import require


UNIT = ('setting', 'source', 'target', 'seed')
INTERVALS = tuple(field + suffix for field in METRICS for suffix in ('_ci_low', '_ci_high', '_valid_draws'))


def _index(path, keys, required=()):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        require(set((*keys, *required)) <= set(header) and len(set(header)) == len(header), f'invalid columns in {path.name}')
        by_key = {}
        for row in reader:
            key = tuple(row[k] for k in keys)
            require(None not in row and None not in row.values() and key not in by_key,
                    f'duplicate key or malformed row in {path.name}: {key}')
            by_key[key] = row
    return by_key


def _number(value):
    if value == '':
        return None
    n = float(value)
    require(isfinite(n), 'nonfinite published statistic')
    return n


def _check_intervals(row, samples, two_classes, common_draws):
    for field in METRICS:
        draws = int(row[field + '_valid_draws'])
        lo, hi = (_number(row[field + suffix]) for suffix in ('_ci_low', '_ci_high'))
        if field in ('ba', 'auroc'):
            require(0 <= draws <= samples and (two_classes or draws == 0), 'invalid two-class bootstrap count')
            if common_draws is None:
                common_draws = draws
            require(draws == common_draws, 'two-class bootstrap counts differ on identical draws')
        else:
            require(draws == samples, 'incomplete bootstrap for accuracy or NLL')
        if not draws:
            require(lo is None and hi is None, 'unexpected interval without valid draws')
        else:
            require(lo is not None and hi is not None and lo <= hi and (draws > 1 or lo == hi),
                    'invalid paired bootstrap interval')
            require(field == 'nll' or -100 <= lo <= hi <= 100, 'bootstrap percentage-point interval out of bounds')
    return common_draws


def _verify_summary(path, raw, keys, fields, plan):
    typed = [r | {f:_number(r[f]) for f in fields} for r in raw.values()]
    expected = summarize(typed, keys, fields, plan)
    columns = ('setting', *keys, 'level', 'source', 'target', 'seed')
    observed = _index(path, columns)
    require(len(observed) == len(expected), f'incomplete summary in {path.name}')
    for row in expected:
        # These tables are serialized with csv.DictWriter, including empty fields for undefined SDs.
        strings = {k:'' if v is None else str(v) for k,v in row.items()}
        key = tuple(strings[k] for k in columns)
        require(observed.get(key) == strings, f'summary differs in {path.name}: {key}')
    return len(observed)


def verify_tables(directory, plan, frozen):
    directory = Path(directory)
    units = {(s,str(src),str(t),str(seed)) for s,src,t,seed in
             product(plan['settings'],plan['domains'],plan['domains'],plan['seeds']) if t != src}
    methods = list(product(PROTOCOLS, METHODS))
    pairs = [(*left,*right) for left,right in comparisons()]
    folds = [('crossfit',str(f)) for f in range(plan['folds'])] + [('transductive','')]
    metrics = _index(directory/'metrics.csv', UNIT+METRIC_KEYS)
    contrasts = _index(directory/'paired.csv', UNIT+PAIR_KEYS, (*COUNTS, *DELTA, *INTERVALS))
    fits = _index(directory/'fits.csv', UNIT+('protocol','fold','method'))
    require(set(metrics) == {unit+key for unit,key in product(units, methods)}, 'incomplete registered metrics.csv grid')
    require(set(contrasts) == {unit+key for unit,key in product(units, pairs)}, 'incomplete registered paired.csv grid')
    require(set(fits) == {(*unit,p,f,m) for unit,(p,f),m in product(units, folds, METHODS)},
            'incomplete registered fits.csv grid')

    application_ids = set()
    for unit in units:
        s,src,target,seed = unit
        n = len(frozen['H'][f'{s}/t{target}'])
        for protocol, method in methods:
            fit_rows = []
            for p,fold in folds:
                if p != protocol:
                    continue
                fit = fits[(*unit,p,fold,method)]
                tag = f'fold-{fold}' if fold else 'full'
                fid = f'{s}/s{src}-t{target}/seed-{seed}/{tag}'
                require(fit['fit_id'] == fid, f'wrong method application in fits.csv {fid}')
                application_ids.add(fid)
                pool, use, predicted = (int(fit[k]) for k in ('n_pool','n_target_fit','n_predict'))
                require(pool > 0 and predicted > 0 and (pool+predicted == n if fold else pool == predicted == n)
                        and use == (0 if method in ('gin_ce','zero') else pool), f'invalid pool counts {fid}')
                allowed = ({'source_only'} if method in ('gin_ce','zero') else
                           {'fitted','no_comparisons','no_calibration_information','fit_failed'})
                require(fit['status'] in allowed, f'invalid method application status {fid}')
                fit_rows.append(fit)
            ok = all(fit['status'] != 'fit_failed' for fit in fit_rows)
            row = metrics[unit+(protocol,method)]
            require(int(row['n']) == n == sum(int(fit['n_predict']) for fit in fit_rows)
                    and row['status'] == ('complete' if ok else 'missing')
                    and bool(row['reason']) != ok, f'inconsistent metric coverage {unit} {protocol} {method}')
            pos = int(row['actual_positives'])
            require(0 <= pos <= n, 'invalid target class count')
            for field in METRICS:
                value = _number(row[field])
                defined = ok and (field not in ('ba','auroc') or 0 < pos < n)
                require((value is not None) == defined and (value is None or
                        (value >= 0 if field == 'nll' else 0 <= value <= 1)), 'invalid recorded metric')

        common_draws = None
        for p,m,q,b in pairs:
            left, right = metrics[unit+(p,m)], metrics[unit+(q,b)]
            row = contrasts[unit+(p,m,q,b)]
            ok = left['status'] == right['status'] == 'complete'
            require(int(row['n']) == n and row['status'] == ('complete' if ok else 'missing')
                    and bool(row['reason']) != ok, f'inconsistent paired coverage {unit} {p}/{m} {q}/{b}')
            if not ok:
                require(all(row[field] == '' for field in (*COUNTS,*DELTA,*INTERVALS)), 'partial contrast marked missing')
                continue
            common_draws = _check_intervals(row, plan['score_bootstrap_samples'],
                                            0 < int(left['actual_positives']) < n, common_draws)
            for field in METRICS:
                a, base = _number(left[field]), _number(right[field])
                delta = _number(row[field+'_delta'])
                require(delta == (None if a is None else (a-base)*(1 if field == 'nll' else 100)),
                        'paired delta differs from metric values')
            for prefix in ('','same_'):
                corrected, harmed, net = (int(row[prefix+k]) for k in ('corrected','harmed','net'))
                require(0 <= corrected and 0 <= harmed and corrected+harmed <= n and corrected-harmed == net,
                        'invalid correction counts')

    require(frozen['units'] == len(units) and frozen['fits'] == len(application_ids), 'frozen and scored grid differ')
    summary = _verify_summary(directory/'summary.csv', metrics, METRIC_KEYS, METRICS, plan)
    effects = _verify_summary(directory/'effects.csv', contrasts, PAIR_KEYS, (*DELTA, *COUNTS), plan)
    return dict(metrics=len(metrics), contrasts=len(contrasts), units=len(units), fits=len(application_ids),
                fit_applications=len(fits), metric_summaries=summary, contrast_summaries=effects)
