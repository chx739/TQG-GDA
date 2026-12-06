"""Post-freeze scoring and explicitly label-dependent diagnostic probes."""
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from s8c_io import BLOCKS, REFERENCE
from b_score import nll, pair_change
from phase_a import ranking_metrics
from residual import Standardizer
from s8c_extract import pool_view
from s8c_probes import complement, corr, fit_linear, key_for, threshold

ORACLE = '[DIAGNOSTIC-ORACLE]'
RANKING = ('roc_auc', 'average_precision', 'pr_auc_trapezoid')
METRICS = (*RANKING, 'nll', 'brier', 'natural_acc', 'natural_ba', 'pred_pos_rate_mean_p',
           'equal_rate_ba', 'top_source_rate_recall')


def score(y, s, cut, is_logit):
    y, s = np.asarray(y), np.asarray(s)
    both = len(np.unique(y)) == 2
    if both:
        ranks = ranking_metrics(y, s)
    else:
        ranks = {key: None for key in RANKING}
    result = {key: ranks[key] for key in RANKING}
    result.update({key: None for key in METRICS[len(RANKING):]})
    positive = y == 1
    calls = s >= cut
    if positive.any():
        result['top_source_rate_recall'] = float(calls[positive].mean())
    if both:
        result['equal_rate_ba'] = float(.5 * (calls[positive].mean() + (~calls[~positive]).mean()))
    if is_logit:
        p = expit(s)
        native = s >= 0.
        result.update(nll=nll(y, s), brier=float(np.mean((p-y)**2)), natural_acc=float(np.mean(native == y)),
                      pred_pos_rate_mean_p=float(p.mean()))
        if both:
            result['natural_ba'] = float(.5 * (native[positive].mean() + (~native[~positive]).mean()))
    return result


def blind_scores(model, artifact, predictions, labels, roles):
    result = {}
    for role, item in artifact['rows'].items():
        y = labels[role]
        vals = {key: predictions[key_for(model, role, key)] for key in item['methods']}
        scored = {key: score(y, vals[key], cfg['threshold'], cfg['log_odds'])
                  for key, cfg in item['methods'].items()}
        g_key, w_key = (key_for(model, role, key) for key in ('gine_raw','wl_raw'))
        compare = {}
        for baseline in ('gine_raw', 'wl_raw'):
            base, fused = scored[baseline], scored['fixed_fusion_cal']
            pairs = pair_change(y, vals[baseline], vals['fixed_fusion_cal'])
            delta = {key: fused[key] - base[key] for key in RANKING}
            if abs(delta['roc_auc'] - pairs['delta_roc_auc']) >= 1e-12:
                raise ValueError('Pair-change audit disagrees with AUC')
            compare[baseline] = dict(delta=delta, pair_change=pairs)
        result[role] = dict(metrics=scored, comparison=compare,
            complement_scored=complement(vals['gine_raw'], vals['wl_raw'], np.asarray(roles[role]),
                                         predictions[f'{g_key}__reference'], predictions[f'{w_key}__reference']))
    return result


def folds_for(y, cfg):
    if set(np.unique(y)) != {0, 1} or min(np.bincount(y.astype(int))) < cfg['folds']:
        raise ValueError('Not enough examples of both classes for the registered stratified CV')
    return list(StratifiedKFold(cfg['folds'], shuffle=True, random_state=cfg['seed']).split(np.zeros(len(y)), y))


def cv_probe(design_h, design_r, base_h, base_r, y, folds, rho, bias, pi, optimizer):
    logit, cuts = np.empty(len(y)), np.empty(len(y))
    fits = []
    for tr, te in folds:
        theta, b, state = fit_linear(design_h[tr], base_h[tr], y[tr], rho, bias, optimizer)
        logit[te] = base_h[te] + design_h[te] @ theta + b
        cuts[te] = threshold(base_r + design_r @ theta + b, pi)
        fits.append(state)
    return dict(metrics=score(y, logit, cuts, True), fits=fits), logit


def best_ridges(trials):
    result = {}
    for key in ('roc_auc', 'average_precision', 'nll'):
        candidates = [rho for rho, trial in trials.items() if trial['metrics'][key] is not None
                      and all(state['converged'] for state in trial['fits'])]
        sign = -1 if key == 'nll' else 1
        result[key] = max(candidates, key=lambda r: (sign * trials[r]['metrics'][key], float(r))) if candidates else None
    return result


def subspace_design(h, ref, train, size_h, size_r, size_s, plan):
    scaler = Standardizer.fit(train['full'], plan['std_floor'])
    columns = np.flatnonzero(scaler.kept)
    z_h, z_r = scaler.transform(h['full']), scaler.transform(ref['full'])
    size = [np.log(np.column_stack((x[:, 0], x[:, 1]+1))) for x in (size_h, size_r, size_s)]
    if len(size_s) != len(train['full']):
        raise ValueError('Source size roster differs')
    ss = Standardizer.fit(size[2], plan['std_floor'])
    bs = Standardizer.fit(train['terms'], plan['std_floor'])
    return dict(full=(z_h, z_r), last=(z_h[:, columns >= 256], z_r[:, columns >= 256]),
                mean=(z_h[:, (columns >= 256) & (columns < 384)], z_r[:, (columns >= 256) & (columns < 384)]),
                max=(z_h[:, columns >= 384], z_r[:, columns >= 384]),
                empty=(np.empty((len(h['full']), 0)), np.empty((len(ref['full']), 0))),
                size=(ss.transform(size[0]), ss.transform(size[1])),
                blocks=(bs.transform(h['terms']), bs.transform(ref['terms'])),
                kept_columns=columns)


def norm_shares(theta, indices, names):
    norm = theta @ theta
    return {name: float(np.sum(theta[indices // 128 == BLOCKS.index(name)] ** 2)/norm) if norm else None
            for name in names}


def diagnostic_oracle(model, role, data, wl, artifact, predictions, target_y, pi, plan):
    ref_role = REFERENCE[role]
    h, r, s = (data[name] for name in (role, ref_role, 'train'))
    sizes = [wl[name]['sizes'] for name in (role, ref_role, 'train')]
    x = subspace_design(h, r, s, *sizes, plan)
    folds = folds_for(target_y, plan['cv'])

    def archived(name):
        key = key_for(model, role, name)
        return predictions[key], predictions[f'{key}__reference']

    g, w, base = (archived(k) for k in ('gine_raw','wl_raw','fixed_fusion_cal'))
    zero = np.zeros(len(g[0])), np.zeros(len(g[1]))
    specs = {
        'gine_only': (g, 'empty', False), 'wl_only': (w, 'empty', False), 'base_only': (base, 'empty', False),
        'bias_only': (base, 'empty', True), 'size_affine_gine': (g, 'size', True),
        'size_affine_base': (base, 'size', True), 'pool_4scalars_gine': (zero, 'blocks', True),
        'pool_4scalars_base': (base, 'blocks', True), 'mean_only_128_bias': (base, 'mean', True),
        'max_only_128_bias': (base, 'max', True), 'full_256_nobias': (base, 'last', False),
        'full_256_bias': (base, 'last', True), 'full_256_from_zero': (zero, 'last', True),
        'full_512_from_zero': (zero, 'full', True),
    }
    results, selected_scores = {}, None
    for name, (offset, feature, bias) in specs.items():
        trials, by_rho = {}, {}
        for rho in plan['rho']:
            key = f'{rho:g}'
            if name in ('gine_only','wl_only','base_only'):
                s_h, s_r = offset
                outcome = dict(metrics=score(target_y, s_h, threshold(s_r, pi), name != 'wl_only'), fits=[])
            else:
                outcome, by_rho[key] = cv_probe(*x[feature], *offset, target_y, folds, rho, bias, pi, plan['optimizer'])
            trials[key] = outcome
        best = best_ridges(trials)
        results[name] = dict(trials=trials, best=best)
        if name == 'full_256_bias' and best['roc_auc'] is not None:
            selected_scores = by_rho[best['roc_auc']]

    vectors = {}
    retained = x['kept_columns']
    columns = retained[retained >= 256]
    for rho in plan['cv']['vector_rho']:
        theta, bias, state = fit_linear(x['last'][0], base[0], target_y, rho, False, plan['optimizer'])
        correction = x['last'][0] @ theta
        vectors[f'{rho:g}'] = dict(theta=theta, optimizer=state, norm_share=norm_shares(theta, columns, BLOCKS[2:]),
                                   corr_log_v=corr(correction, np.log(sizes[0][:, 0])),
                                   corr_gine=corr(correction, g[0]), corr_wl=corr(correction, w[0]))
    theta, bias, state = fit_linear(x['full'][0], zero[0], target_y, .01, True, plan['optimizer'])
    vectors['full_512'] = dict(theta=theta, bias=bias, optimizer=state, norm_share=norm_shares(theta, retained, BLOCKS))
    pools = {}
    for pool in plan['pooling']:
        standardizer = Standardizer.fit(pool_view(s, pool), plan['std_floor'])
        xh, xr = (standardizer.transform(pool_view(v, pool)) for v in (h, r))
        fits = {}
        for rho in plan['rho']:
            fits[f'{rho:g}'], _ = cv_probe(xh, xr, *zero, target_y, folds, rho, True, pi, plan['optimizer'])
        pools[pool] = dict(trials=fits, best=best_ridges(fits), drift=artifact['pooling'][pool]['drift'][ref_role])
    return dict(label=ORACLE, subspaces=results, pooling=pools, full_h=vectors, kept_columns=retained,
                test_ids=[h['ids'][te] for _, te in folds], full_256_bias_oof=selected_scores)


def physical(sizes, y=None):
    def stats(x):
        return dict(mean=float(x.mean()), median=float(np.median(x)), min=int(x.min()), max=int(x.max()))
    result = dict(n=len(sizes), nodes=stats(sizes[:, 0]), edges=stats(sizes[:, 1]))
    if y is not None:
        result.update(positive_rate=float(y.mean()), log_v_corr=corr(np.log(sizes[:, 0]), y),
                      log_e_corr=corr(np.log1p(sizes[:, 1]), y))
    return result


def quintiles(ids, sizes, y, margins):
    order = np.lexsort((ids, sizes))
    out = []
    for i, ix in enumerate(np.array_split(order, 5), start=1):
        two = len(np.unique(y[ix])) == 2
        metrics = {}
        for name, margin in margins.items():
            values = ranking_metrics(y[ix], margin[ix]) if two and margin is not None else {}
            metrics[name] = {key: values.get(key) for key in ('roc_auc', 'average_precision')}
        out.append(dict(name=f'Q{i}', n=len(ix), positives=int(y[ix].sum()),
                        rate=float(y[ix].mean()) if len(ix) else None,
                        min_v=int(sizes[ix].min()) if len(ix) else None,
                        max_v=int(sizes[ix].max()) if len(ix) else None, metrics=metrics))
    return out
