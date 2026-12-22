"""Summarize aggregate fold rows only. There is no target scoring path."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as st
import sys

EPOCHS = (10, 20, 30, 45, 60, 75, 90)
UNITS = tuple(d + '_' + s for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('edge', 'node'))
RULES = 'ABCDEF'


def check(flag, detail):
    if not flag:
        raise ValueError(detail)


def replay(rows):
    by = {(r['fold'], r['epoch']): r for r in rows}
    check(len(by) == len(rows) == 21, 'inner grid')
    # Match the original fold order and float64 mean (three terms).
    def means(key):
        return {e: sum(by[j, e][key] for j in range(3)) / 3 for e in EPOCHS}
    a, n = means('auroc'), means('nll')
    best = max(a.values())
    pick = lambda tol: min((round(n[e], 9), e) for e in EPOCHS if best - tol <= a[e])[1]
    peaks = [max(EPOCHS, key=lambda e: by[j, e]['auroc']) for j in range(3)]
    return dict(A=90, B=max(a, key=a.get), C=pick(math.inf),
                D=pick(1.), E=pick(.5), F=st.median(peaks))


def fold_result(obj, unit, src, k):
    choices = replay(obj['inner'])
    check(choices == obj['choices'], (unit, src, k, 'choice mismatch'))
    outer = {r['epoch']: r for r in obj['outer']}
    check(len(obj['outer']) == 7 and set(outer) == set(EPOCHS), 'outer grid')
    for phase, folds in [('inner', range(3)), ('outer', [-1])]:
        for r in obj[phase]:
            check(r['fold'] in folds and r['fit_seed'] == 3405 + 100*k + 17*max(0, r['fold']), 'seed')
            check(all(math.isfinite(x) for x in r.values() if isinstance(x, (int, float))), 'finite')
            check(r['min_val_cls'] > 0 and 0 <= r['auroc'] <= 100 and r['nll'] >= 0, 'metrics')
            check((r['width'], r['depth'], r['pool'], r['gates']) == (128, 3, 'sum_sqrt', 0), 'backbone')
    for rule, e in choices.items():
        row = dict(unit=unit, source=src, outer_fold=k, rule=rule, epoch=e)
        for key in ('auroc', 'nll', 'lr_acc', 'lr_bal_acc'):
            row[key] = outer[e][key]
            row['delta_' + key] = outer[e][key] - outer[90][key]
        yield row


def summarize(rows):
    for rule in RULES:
        group = [r for r in rows if r['rule'] == rule]
        epochs = [r['epoch'] for r in group]
        stats = {key: st.mean(r[key] for r in group)
                 for key in ('auroc', 'nll', 'lr_acc', 'lr_bal_acc', 'delta_auroc',
                             'delta_nll', 'delta_lr_acc', 'delta_lr_bal_acc')}
        stats.update({f'count_{e}': epochs.count(e) for e in EPOCHS})
        yield dict(rule=rule, folds=len(group), median_epoch=st.median(epochs), **stats)


def output(root):
    dest = root / 'reports'
    dest.mkdir(exist_ok=True)
    hashes, inputs = {}, {}
    def emit(name, rows):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        blob = buf.getvalue().encode()
        with (dest / name).open('xb') as f:
            f.write(blob)
        hashes[name] = hashlib.sha256(blob).hexdigest()

    summary, sources, all_choices = [], [], []
    for u in UNITS:
        curves, selected = [], []
        for i in range(4):
            rows = []
            for k in range(4):
                name = f'{u}/s{i}/fold{k}.json'
                blob = (root / name).read_bytes()
                inputs[name] = hashlib.sha256(blob).hexdigest()
                obj = json.loads(blob)
                rows.extend(fold_result(obj, u, i, k))
                for part in ('inner', 'outer'):
                    curves.extend(dict(unit=u, source=i, outer_fold=k, phase=part, **r)
                                  for r in obj[part])
            selected.extend(rows)
            sources.extend(dict(unit=u, source=i, **r) for r in summarize(rows))
        check(len(curves) == 448 and len(selected) == 96, 'missing rows')
        emit(u + '_source_curves.csv', curves)
        all_choices.extend(selected)
        summary.extend(dict(unit=u, **r) for r in summarize(selected))
    emit('choices.csv', all_choices)
    emit('per_source.csv', sources)
    emit('summary.csv', summary)
    with (dest / 'check.json').open('x') as f:
        json.dump(dict(run_id=root.name, seed=3405, source_only=True, folds=len(inputs),
                       choices_replayed=len(all_choices), input_sha256=inputs, csv_sha256=hashes),
                  f, sort_keys=True, indent=2)
        f.write('\n')
    print('SOURCE CV CHECK folds=96 choices_replayed=576', flush=True)


def self_test():
    inner = [dict(fold=j, epoch=e, auroc={10: 89., 20: 89.5, 30: 90.}.get(e, 80.),
                  nll=e / 100.) for j in range(3) for e in EPOCHS]
    check(replay(inner) == dict(A=90, B=30, C=10, D=10, E=20, F=30), 'replay')
    try:
        replay(inner[:-1])
    except ValueError:
        print('REPORT TEST PASS')
    else:
        raise AssertionError('accepted incomplete grid')


if __name__ == '__main__':
    if sys.argv[1] == '--self-test':
        self_test()
    else:
        output(Path(sys.argv[1]))
