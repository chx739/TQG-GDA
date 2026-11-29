"""Paired evaluation on the S3 development holdout, with graphs shared across seeds."""

from itertools import product

import numpy as np

from cela.metrics import equal_positive_corrections, metrics
from legacy.s2_20261126.scripts.full_score_tables import bootstrap


SEEDS = tuple(range(3405, 3410))
METHODS = ('zero', 'hat', 'sphere', 'free', 'gine_meanmax')
PAIRS = (('hat', 'zero'), ('sphere', 'zero'), ('free', 'zero'), ('gine_meanmax', 'zero'),
         ('free', 'sphere'), ('sphere', 'gine_meanmax'), ('free', 'gine_meanmax'))
FIELDS = ('accuracy', 'ba', 'auroc', 'nll')


def _interval(draws):
    return np.quantile(draws, [.025, .975]).tolist() if len(draws) else [None, None]


def _mean(values):
    return None if any(x is None for x in values) else float(np.mean(values))


def score(ids, labels, logs):
    """Return JSON-safe scores. Accuracy/BA/AUROC use fractions, NLL uses nats."""
    y = np.asarray(labels)
    if (y.shape != (len(ids),) or y.dtype.kind not in 'iu' or len(set(ids)) != len(ids)
            or not len(ids) or not np.isin(y, [0, 1]).all()):
        raise ValueError('Invalid oracle development evaluation labels or roster')
    if set(logs) != set(SEEDS) or any(set(logs[s]) != set(METHODS) for s in SEEDS):
        raise ValueError('Incomplete oracle prediction matrix')
    z = {(s,m):np.asarray(logs[s][m], dtype=np.float64) for s,m in product(SEEDS, METHODS)}
    per_seed = {}
    for key, logp in z.items():
        if logp.shape != (len(ids), 2) or not np.isfinite(logp).all():
            raise ValueError('Expected one finite binary log posterior per development graph')
        measured = metrics(np.exp(logp), y, log_probabilities=logp)
        per_seed[key] = dict(accuracy=measured['accuracy'], ba=measured['balanced_accuracy'],
                             auroc=measured['auroc'], nll=measured['nll'],
                             positives=measured['predicted_counts'][1])
    # One call for the complete matrix ensures identical resampled IDs across seeds and methods.
    boot = bootstrap(z, y, 2000, 20261129)
    paired, pooled = [], []
    for left, right in PAIRS:
        data = []
        for s in SEEDS:
            a, b = z[s,left], z[s,right]
            right_ok = b.argmax(axis=1) == y
            left_ok = a.argmax(axis=1) == y
            equal = equal_positive_corrections(np.exp(b), np.exp(a), y, ids=ids,
                reference_log_probabilities=b, candidate_log_probabilities=a)
            row = dict(seed=s, left=left, right=right,
                       corrected=int((left_ok & ~right_ok).sum()), harmed=int((right_ok & ~left_ok).sum()),
                       equal_positive_count=equal['positive_count'], equal_corrected=equal['corrected'],
                       equal_harmed=equal['harmed'])
            for field in FIELDS:
                lval, rval = per_seed[s,left][field], per_seed[s,right][field]
                row[field] = lval - rval if lval is not None and rval is not None else None
                row[field + '_ci'] = _interval(boot[s,left][field] - boot[s,right][field])
            data.append(row)
        summary = dict(left=left, right=right)
        for field in FIELDS:
            seed_draws = np.stack([boot[s,left][field] - boot[s,right][field] for s in SEEDS])
            if field == 'accuracy':
                # Correct decisions are integers. Use their exact counts to retain ties at zero.
                draws = np.rint(seed_draws * len(ids)).sum(axis=0) / (len(SEEDS) * len(ids))
            else:
                draws = np.mean(seed_draws, axis=0)
            summary[field] = _mean([rw[field] for rw in data])
            summary[field + '_ci'] = _interval(draws)
            summary[field + '_valid_draws'] = len(draws)
        for key in ('corrected','harmed','equal_positive_count','equal_corrected','equal_harmed'):
            summary[key] = sum(rw[key] for rw in data)
        pooled.append(summary)
        paired.extend(data)
    return dict(evaluation_graphs=len(ids), class_counts=np.bincount(y, minlength=2).tolist(),
                class_values=[0,1], seed_count=len(SEEDS), bootstrap_samples=2000, bootstrap_seed=20261129,
                bootstrap_unit='same_graph_ids_across_methods_and_seeds', metric_scale='fractions_except_nll',
                methods={m:{f:_mean([per_seed[s,m][f] for s in SEEDS]) for f in FIELDS} for m in METHODS},
                per_seed=[dict(seed=s, method=m, **per_seed[s,m]) for s,m in product(SEEDS,METHODS)],
                paired=paired, pooled_paired=pooled)
