"""Post-freeze evaluation and descriptive graph-domain audits."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from residual import bce

PRIMARY = ('natural_acc', 'natural_ba', 'auc', 'equal_acc')


def metrics(y, pred):
    natural = np.asarray(pred['natural'])
    row = dict(natural_acc=float(np.mean(y == natural)),
               natural_ba=float(balanced_accuracy_score(y, natural)),
               auc=float(roc_auc_score(y, pred['score'])) if len(np.unique(y)) == 2 else None,
               equal_acc=float(np.mean(y == np.asarray(pred['equal']))),
               n_positive=int(np.count_nonzero(natural)), positive_fraction=float(natural.mean()), n=len(y))
    if pred['logit'] is not None:
        logit = np.asarray(pred['logit'])
        row.update(brier=float(np.mean((expit(logit) - y) ** 2)), nll=float(bce(logit, y).mean()))
    return row


def deltas(row, base):
    return {key: row[key] - base[key] if row[key] is not None and base[key] is not None else None
            for key in PRIMARY}


def corr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    x, y = a - a.mean(), b - b.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / den, -1., 1.)) if den > 0. else None


def domain_stats(sizes, y=None):
    nodes, edges = sizes.T
    result = dict(n=len(nodes), mean_v=float(nodes.mean()), median_v=float(np.median(nodes)),
                  mean_e=float(edges.mean()), median_e=float(np.median(edges)))
    if y is not None:
        result.update(positive_rate=float(np.mean(y)), log_v_corr=corr(np.log(nodes), y),
                      log_e_corr=corr(np.log1p(edges), y))
    return result


def evaluate_blind(data, blind, y, source_y, source_cal):
    """Score the already frozen blind predictions, without refitting any transform."""
    methods = data.s8['methods']
    anchors = {key: metrics(y, methods[key]) for key in (
        'gine', 'wl', 'fixed_fusion', 'source_residual', 'uniform_pair', 'target_contrast')}
    base = anchors['fixed_fusion']
    align = {key: {mode: metrics(y, pred) for mode, pred in values.items()}
             for key, values in blind['alignment'].items()}
    pools = {name: dict(rho=item['rho'], scores={mode: metrics(y, pred)
                                              for mode, pred in item['predictions'].items()})
             for name, item in blind['pooling'].items()}
    sharp = {}
    for kernel, masses in blind['sharpness'].items():
        sharp[kernel] = {}
        for mass, row in masses.items():
            sharp[kernel][mass] = {}
            for method, out in row['methods'].items():
                scored = metrics(y, out['prediction'])
                sharp[kernel][mass][method] = dict(metrics=scored,
                    vs_source_residual=deltas(scored, anchors['source_residual']),
                    vs_uniform_pair=deltas(scored, anchors['uniform_pair']),
                    vs_fixed_fusion=deltas(scored, base))
    sizes = data.arrays['sizes']
    domains = {'P1_train': domain_stats(sizes[data.source], source_y),
               'P1_cal': domain_stats(sizes[data.cal], source_cal),
               'A': domain_stats(sizes[data.target]), 'H': domain_stats(sizes[data.held], y)}
    fixed = np.asarray(methods['fixed_fusion']['natural']) == y
    complementarity = {}
    for method in ('gine', 'wl'):
        baseline = np.asarray(methods[method]['natural']) == y
        complementarity[method] = dict(
            metrics_delta=deltas(base, anchors[method]),
            fixed_only_correct=int(np.count_nonzero(fixed & ~baseline)),
            baseline_only_correct=int(np.count_nonzero(baseline & ~fixed)),
            either_correct=float(np.mean(fixed | baseline)))
    return dict(anchors=anchors, alignment=align, pooling=pools, sharpness=sharp,
                domains=domains, complementarity=complementarity)
