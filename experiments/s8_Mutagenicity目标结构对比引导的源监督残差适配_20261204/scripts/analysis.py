"""Post-freeze scoring and across-seed paired graph-cluster bootstrap."""
from collections import defaultdict
from dataclasses import asdict

import numpy as np
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from access import read_evaluation
from adapt import geometry_key, group_path, unit_path
from common import load, save, units
from residual import bce
from seal import verify_seal

SENSITIVITY_CONTRASTS = (
    ('target_contrast', 'fixed_fusion'),
    ('target_contrast', 'source_residual'),
    ('target_contrast', 'uniform_pair'),
    ('target_contrast', 'endpoint_brier'),
    ('source_residual', 'fixed_fusion'),
)


def metrics(y, pred, gine, mid):
    natural = np.asarray(pred['natural'])
    equal = np.asarray(pred['equal'], dtype=bool)
    logit = np.asarray(pred['logit'])
    tp = int(y[equal].sum())
    return dict(natural_acc=float(np.mean(y == natural)),
                natural_ba=float(balanced_accuracy_score(y, natural)),
                auc=float(roc_auc_score(y, pred['score'])) if len(np.unique(y)) == 2 else None,
                equal_acc=float(np.mean(y == equal)),
                delta_tp_vs_gine=tp - int(y[np.asarray(gine['equal'], dtype=bool)].sum()),
                delta_tp_vs_mid=tp - int(y[np.asarray(mid['equal'], dtype=bool)].sum()),
                n_positive=int(natural.sum()), brier=float(np.mean((expit(logit) - y) ** 2)),
                nll=float(np.mean(bce(logit, y))))


def flip_audit(y, pred, baseline):
    action, original = np.asarray(pred['natural']), np.asarray(baseline['natural'])
    flip = action != original
    corrected = int(np.count_nonzero(flip & (action == y)))
    harmed = int(np.count_nonzero(flip & (original == y)))
    if corrected + harmed != int(flip.sum()):
        raise ValueError('Invalid binary flip audit')
    return dict(flips=corrected + harmed, corrected=corrected, harmed=harmed, net_corrected=corrected - harmed)


def cluster_weights(pools, reps, seed):
    """Resample within exact graph-membership strata, with one shared draw per graph."""
    memberships = defaultdict(list)
    for pool, ids in sorted(pools.items()):
        for gid in ids:
            memberships[gid].append(pool)
    gids = sorted(memberships)
    index = {gid: i for i, gid in enumerate(gids)}
    strata = defaultdict(list)
    for gid in gids:
        strata[tuple(memberships[gid])].append(index[gid])
    rng = np.random.default_rng(seed)
    w = np.zeros((reps, len(gids)), dtype=np.int32)
    for _, members in sorted(strata.items()):
        n = len(members)
        w[:, members] = rng.multinomial(n, np.full(n, 1 / n), size=reps)
    return index, w


def weighted_metrics(y, model, weights, budget):
    """Each duplicated graph contributes its multiplicity to AUROC and budget."""
    natural, score, order = (np.asarray(model[key]) for key in ('natural', 'score', 'order'))
    n = weights.sum(axis=1)
    positives = weights[:, y == 1].sum(axis=1)
    negatives = n - positives
    correct = y == natural
    acc = weights[:, correct].sum(axis=1) / n
    tp = weights[:, correct & (y == 1)].sum(axis=1)
    tn = weights[:, correct & (y == 0)].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        ba = .5 * (tp / positives + tn / negatives)

    ascending = order[::-1]
    breaks = np.r_[0, np.flatnonzero(np.diff(score[ascending]) != 0.) + 1]
    sorted_y = y[ascending]
    sorted_w = weights[:, ascending]
    pos_group = np.add.reduceat(sorted_w * sorted_y, breaks, axis=1, dtype=np.int64)
    neg_group = np.add.reduceat(sorted_w * (1 - sorted_y), breaks, axis=1, dtype=np.int64)
    concordant = (pos_group * (np.cumsum(neg_group, axis=1) - .5 * neg_group)).sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        auc = concordant / (positives * negatives)

    ordered = weights[:, order]
    before = np.cumsum(ordered, axis=1) - ordered
    included = np.clip(budget[:, None] - before, 0, ordered)
    equal_tp = included[:, y[order] == 1].sum(axis=1)
    equal_acc = (n - positives - budget + 2 * equal_tp) / n
    return dict(natural_acc=acc, natural_ba=ba, auc=auc, equal_acc=equal_acc)


def clustered_intervals(observations, cfg):
    """Average within direction across seeds, then average directions equally."""
    pools = {}
    for obs in observations:
        key = obs['split'], obs['case']
        ids = tuple(obs['ids'])
        if pools.setdefault(key, ids) != ids:
            raise ValueError('Bootstrap roster changed across seeds or tracks')
    index, weights = cluster_weights(pools, cfg['reps'], cfg['seed'])
    contrasts = cfg['contrasts']
    metrics_in_ci = cfg['metrics']
    per_direction = defaultdict(list)
    for obs in observations:
        w = weights[:, [index[gid] for gid in obs['ids']]]
        predictions = obs['predictions']
        budget = w[:, np.asarray(predictions['gine']['natural']) == 1].sum(axis=1)
        y = np.asarray(obs['y'])
        by_method = {m: weighted_metrics(y, pred, w, budget) for m, pred in predictions.items()
                     if any(m in pair for pair in contrasts)}
        for left, right in contrasts:
            for name in metrics_in_ci:
                key = obs['track'], obs['split'], obs['case'], f'{left}-{right}', name
                per_direction[key].append(by_method[left][name] - by_method[right][name])

    def interval(values):
        valid = values[np.isfinite(values)]
        bounds = np.quantile(valid, cfg['quantiles']).tolist() if len(valid) else None
        return dict(ci95=bounds, valid_replicates=len(valid))

    pooled, groups = defaultdict(list), defaultdict(lambda: defaultdict(dict))
    for (track, split, case, contrast, metric), value in sorted(per_direction.items()):
        mean = np.mean(value, axis=0)
        groups[f'{track}/{split}/{case}'][contrast][metric] = interval(mean)
        pooled[track, contrast, metric].append(mean)
    by_track = defaultdict(lambda: defaultdict(dict))
    for (track, contrast, metric), value in sorted(pooled.items()):
        by_track[track][contrast][metric] = interval(np.mean(value, axis=0))
    return dict(groups=groups, pooled=by_track, unique_graphs=len(index), resamples=cfg['reps'],
                seed=cfg['seed'])


def _source_stats(suite, geo, inherited_source=None):
    src = suite.get('source', inherited_source)
    fits = {}
    for method, fit in suite['fits'].items():
        optimizer = fit['optimizer']
        fits[method] = dict(theta_norm=fit['theta_norm'], theta_shift=fit['theta_shift'],
                            target_pair_loss=fit['target_pair_loss'],
                            **{key: optimizer[key] for key in (
                                'converged', 'status', 'nit', 'nfev', 'grad_inf_norm',
                                'obj_start', 'obj_end', 'aux_start', 'aux_end')})
    return dict(geometry=geo, alpha=src['temperature']['alpha'], temperature=src['temperature'],
                **{key: src[key] for key in ('n_source', 'n_calibration', 'rho', 'd_eff', 't0', 'source_residual_mean_zero',
                                             'source_residual_mean_fitted', 'source_pair_loss',
                                             'theta_source_norm', 'pair_diff_fraction',
                                             'pair_diff_weight_fraction')}, fits=fits)


def summarize_unit(unit, item, y, geos):
    base = item['suites']['main']
    predictions = base['methods']
    results = {}
    for name, suite in item['suites'].items():
        if name == 'main':
            geom = geos['main']
        else:
            geom = geos.get(name, geos['main'])
        mid = suite['methods'].get('fixed_fusion', predictions['fixed_fusion'])
        src = suite['methods'].get('source_residual', predictions['source_residual'])
        rows = {}
        for method, pred in suite['methods'].items():
            rows[method] = dict(metrics=metrics(y, pred, predictions['gine'], mid),
                                flips=dict(fixed_fusion=flip_audit(y, pred, mid),
                                           source_residual=flip_audit(y, pred, src)))
        results[name] = dict(methods=rows, diagnostics=_source_stats(suite, geom, base['source']))
    return dict(**asdict(unit), n=len(y), positive_truth=int(y.sum()), suites=results,
                ids=item['ids'], y=y,
                predictions={name: suite['methods'] for name, suite in item['suites'].items()})


def average(values):
    available = [v for v in values if v is not None]
    return float(np.mean(available)) if available else None


def summarize_group(rows):
    bundles = defaultdict(list)
    for row in rows:
        for name, suite in row['suites'].items():
            bundles[name].append(suite)
    output = {}
    for name, suites in bundles.items():
        methods = {}
        for method, first in suites[0]['methods'].items():
            items = [s['methods'][method] for s in suites]
            methods[method] = dict(
                metrics={metric: average([item['metrics'][metric] for item in items]) for metric in first['metrics']},
                flips={baseline: {key: sum(item['flips'][baseline][key] for item in items)
                                  for key in counts}
                       for baseline, counts in first['flips'].items()})
        diag = [s['diagnostics'] for s in suites]
        primary = {key: average([d[key] for d in diag]) for key in (
            'n_source', 'n_calibration', 'alpha', 'rho', 'd_eff', 'source_residual_mean_zero', 'source_residual_mean_fitted',
            'source_pair_loss', 'theta_source_norm', 'pair_diff_fraction', 'pair_diff_weight_fraction')}
        geometry = {key: average([d['geometry'][key] for d in diag]) for key in (
            'qbar', 'q_above_0_1', 'q_zero', 'tau2', 'node_tau2', 'median_source_d2', 'median_cross_d2',
            'tv', 'ess', 'ess_fraction', 'top_10_mass', 'n_source_pairs', 'n_target_pairs')}
        geometry['degenerate_units'] = sum(d['geometry']['degenerate'] for d in diag)
        geometry['q_quantiles'] = {key: average([d['geometry']['q_quantiles'].get(key) for d in diag])
                                   for key in ('min', 'p10', 'p50', 'p90', 'max')}
        geometry['overlap'] = [dict(layer=layer, **{
            key: average([d['geometry']['overlap'][layer][key] for d in diag])
            for key in ('source_colors', 'target_colors', 'target_only_colors',
                        'target_only_node_mass', 'target_only_graph_mean_mass')})
            for layer in range(len(diag[0]['geometry']['overlap']))]
        fits = {method: dict(
            converged=sum(d['fits'][method]['converged'] for d in diag),
            max_grad_inf_norm=max(d['fits'][method]['grad_inf_norm'] for d in diag),
            **{key: average([d['fits'][method][key] for d in diag]) for key in (
                'theta_norm', 'theta_shift', 'target_pair_loss', 'nit', 'nfev',
                'obj_start', 'obj_end', 'aux_start', 'aux_end')}) for method in diag[0]['fits']}
        output[name] = dict(units=len(suites), methods=methods, diagnostics=dict(**primary, geometry=geometry, fits=fits))
    return output


def _paired_observation(row, suite):
    predictions = row['predictions']
    # Every sensitivity suite uses the same frozen GINE budget as the main run.
    ranked = {**predictions[suite], 'gine': predictions['main']['gine']}
    return dict(track=row['track'], split=row['split'], case=row['case'],
                ids=row['ids'], y=row['y'], predictions=ranked)


def score(seal):
    freeze = verify_seal(seal)
    truth, geos = {}, {}
    evaluated = []
    for unit in units(seal.plan):
        pair = unit.split, unit.case
        item = load(unit_path(seal.folder, unit))
        if pair not in truth:
            labels = read_evaluation(seal, *pair, item['ids'], freeze)
            truth[pair] = np.asarray([labels[i] for i in item['ids']], dtype=np.int8)
        key = geometry_key(unit, seal.plan)
        if key not in geos:
            geos[key] = {
                variant: load(group_path(seal.folder, key, variant))['geometry']['diagnostics']
                for variant in ('main', 'B_unseen_source')
                if group_path(seal.folder, key, variant).is_file()}
        evaluated.append(summarize_unit(unit, item, truth[pair], geos[key]))

    intervals, groups, pooled = {}, {}, {}
    for track in sorted(seal.plan['tracks']):
        for split, cases in seal.plan['splits'].items():
            for case in cases:
                rows = [row for row in evaluated if (row['track'], row['split'], row['case']) == (track, split, case)]
                groups[f'{track}/{split}/{case}'] = summarize_group(rows)
        for family in ('six', 'S3'):
            rows = [r for r in evaluated if r['track'] == track and (r['case'] == 'S3') == (family == 'S3')]
            if rows:
                pooled[f'{track}/{family}'] = summarize_group(rows)
    for family in ('six', 'S3'):
        obs = [_paired_observation(r, 'main') for r in evaluated if (r['case'] == 'S3') == (family == 'S3')]
        if obs:
            intervals[family] = clustered_intervals(obs, seal.plan['bootstrap'])
    sensitivity = seal.plan['sensitivity']
    rows = [r for r in evaluated if r['track'] == sensitivity['track'] and r['case'] in sensitivity['cases']]
    cfg = dict(seal.plan['bootstrap'], contrasts=SENSITIVITY_CONTRASTS)
    intervals['sensitivity'] = {
        suite: clustered_intervals([_paired_observation(row, suite) for row in rows], cfg)
        for suite in sensitivity['suites'] if rows and suite != 'lambda_sweep'
    }
    aggregate = dict(schema=1, frozen_sha256=freeze, independent_test=False,
                     tracks={track: settings['reference'] for track, settings in seal.plan['tracks'].items()},
                     groups=groups, pooled=pooled, intervals=intervals, unit_count=len(evaluated))
    return dict(**aggregate, units=evaluated), aggregate


def save_scores(folder, summary, aggregate):
    save(folder / 'results_summary.json', summary)
    save(folder / 'results_aggregate.json', aggregate)
