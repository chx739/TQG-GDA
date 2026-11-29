"""Registered H-only metrics, paired contrasts, coverage checks and fixed A/H report."""
from collections import Counter
from itertools import product

import numpy as np

from cela.metrics import equal_positive_corrections, metrics
from .full_score_tables import COUNTS, DELTA, METRICS, METRIC_KEYS, PAIR_KEYS, _display, bootstrap, summarize
from .full_score_verify import INTERVALS, UNIT, _check_intervals, _index, _number, _verify_summary
from .warm_score import METHODS, STRICT_PAIRS, require


PROTOCOL = 'fixed_heldout'
PAIRS = STRICT_PAIRS


def evaluate_direction(identity, ids, y, scores, missing, samples, *, methods=METHODS, pairs=PAIRS):
    n = len(ids)
    require(len(set(ids)) == n > 0 and y.shape == (n,) and y.dtype.kind in 'iu'
            and np.isin(y, [0, 1]).all(), 'invalid H IDs or classes')
    require(samples > 0 and not scores.keys() & missing.keys() and scores.keys() | missing.keys() == set(methods),
            'invalid registered method roster or bootstrap count')
    observed = {}
    for method in methods:
        row = dict(identity, protocol=PROTOCOL, method=method, n=n, status='complete', reason='',
                   **dict.fromkeys(METRICS), positives=None, actual_positives=int(y.sum()))
        if method in missing:
            row.update(status='missing', reason=missing[method])
        else:
            z = scores[method]
            value = metrics(np.exp(z), y, log_probabilities=z)
            row.update(accuracy=value['accuracy'], ba=value['balanced_accuracy'], auroc=value['auroc'],
                       nll=value['nll'], positives=value['predicted_counts'][1])
        observed[method] = row
    boot = bootstrap(scores, y, samples, identity['seed'])
    results = []
    for left, right in pairs:
        row = dict(identity, left_protocol=PROTOCOL, left=left, right_protocol=PROTOCOL, right=right,
                   n=n, status='complete', reason='', **dict.fromkeys((*COUNTS, *DELTA, *INTERVALS)))
        results.append(row)
        if left in missing or right in missing:
            reason = ' | '.join(f'{method} {missing[method]}' for method in (left, right) if method in missing)
            row.update(status='missing', reason=reason)
            continue
        a, b = scores[left], scores[right]
        correct_a, correct_b = a.argmax(1) == y, b.argmax(1) == y
        corrected = int((correct_a & ~correct_b).sum())
        harmed = int((~correct_a & correct_b).sum())
        equal = equal_positive_corrections(np.exp(b), np.exp(a), y, ids=ids,
                                           reference_log_probabilities=b, candidate_log_probabilities=a)
        row.update(corrected=corrected, harmed=harmed, net=corrected-harmed,
                   same_n_positive=equal['positive_count'], same_corrected=equal['corrected'],
                   same_harmed=equal['harmed'], same_net=equal['net_corrections'])
        for field in METRICS:
            scale = 1 if field == 'nll' else 100
            values = scale * (boot[left][field] - boot[right][field])
            if observed[left][field] is not None:
                row[field+'_delta'] = scale * (observed[left][field] - observed[right][field])
            row[field+'_valid_draws'] = len(values)
            if len(values):
                row[field+'_ci_low'], row[field+'_ci_high'] = map(float, np.quantile(values, [.025, .975]))
    return list(observed.values()), results


def verify_tables(directory, plan, frozen, *, method_names=METHODS, contrasts=PAIRS, directions=None,
                  source_only=('gin_ce', 'zero'), fit_template='{setting}/s{source}-t{target}/seed-{seed}/fixed',
                  extra_counts=()):
    if directions is None:
        directions = [(s,t) for s in plan['domains'] for t in plan['domains'] if s != t]
    units = {(s, str(src), str(t), str(seed)) for s, (src, t), seed in
             product(plan['settings'], directions, plan['seeds'])}
    methods = [(PROTOCOL, method) for method in method_names]
    pairs = [(PROTOCOL, left, PROTOCOL, right) for left, right in contrasts]
    counts = (*COUNTS, *extra_counts)
    metrics_rows = _index(directory/'metrics.csv', UNIT+METRIC_KEYS,
                          ('n', 'status', 'reason', *METRICS, 'positives', 'actual_positives'))
    paired = _index(directory/'paired.csv', UNIT+PAIR_KEYS, ('n', 'status', 'reason', *counts, *DELTA, *INTERVALS))
    fits = _index(directory/'fits.csv', UNIT+METRIC_KEYS)
    require(len(units) == frozen['units'] == frozen['fits'], 'incomplete frozen fixed A/H grid')
    method_keys = {unit + key for unit, key in product(units, methods)}
    require(metrics_rows.keys() == fits.keys() == method_keys, 'incomplete registered metrics.csv or fits.csv grid')
    require(paired.keys() == {unit + key for unit, key in product(units, pairs)}, 'incomplete registered paired.csv grid')
    require(len(frozen['applications']) == len(method_keys), 'incomplete frozen method applications')
    expected_fits = {tuple(str(r[k]) for k in UNIT+METRIC_KEYS): {k:str(v) for k,v in r.items()}
                     for r in frozen['applications']}
    require(fits == expected_fits, 'fit applications differ from the freeze')

    for unit in units:
        setting, source, target, seed = unit
        grant = f'{setting}/t{target}'
        n, pool = len(frozen['H'][grant]), len(frozen['A'][grant])
        common_pos = int(metrics_rows[unit+(PROTOCOL, 'zero')]['actual_positives'])
        require(0 <= common_pos <= n, 'invalid H class count')
        for protocol, method in methods:
            key = unit+(protocol, method)
            fit, row = fits[key], metrics_rows[key]
            complete = fit['status'] != 'fit_failed'
            direct = method in source_only
            require(fit['fit_id'] == fit_template.format(setting=setting, source=source, target=target, seed=seed)
                    and int(fit['n_predict']) == int(row['n']) == n and int(fit['n_pool']) == pool
                    and int(fit['n_target_fit']) == (0 if direct else pool), 'invalid fixed A/H fit counts')
            require(int(row['actual_positives']) == common_pos and (row['positives'] != '') == complete
                    and (not complete or 0 <= int(row['positives']) <= n)
                    and row['status'] == ('complete' if complete else 'missing')
                    and bool(row['reason']) != complete, 'inconsistent metric coverage')
            for field in METRICS:
                value = _number(row[field])
                defined = complete and (field not in ('ba', 'auroc') or 0 < common_pos < n)
                require((value is not None) == defined and (value is None or
                        (value >= 0 if field == 'nll' else 0 <= value <= 1)), 'invalid recorded metric')

        common_draws = None
        for p, left, q, right in pairs:
            a, b = metrics_rows[unit+(p, left)], metrics_rows[unit+(q, right)]
            row = paired[unit+(p, left, q, right)]
            ok = a['status'] == b['status'] == 'complete'
            require(int(row['n']) == n and row['status'] == ('complete' if ok else 'missing')
                    and bool(row['reason']) != ok, 'inconsistent paired coverage')
            if not ok:
                require(all(row[k] == '' for k in (*counts, *DELTA, *INTERVALS)), 'partial contrast marked missing')
                continue
            common_draws = _check_intervals(row, plan['score_bootstrap_samples'], 0 < common_pos < n, common_draws)
            for field in METRICS:
                lval, rval = _number(a[field]), _number(b[field])
                delta = None if lval is None else (lval-rval) * (1 if field == 'nll' else 100)
                require(_number(row[field+'_delta']) == delta, 'paired delta differs from methods')
            for prefix in ('', 'same_'):
                corrected, harmed, net = (int(row[prefix+k]) for k in ('corrected', 'harmed', 'net'))
                require(0 <= corrected and 0 <= harmed and corrected+harmed <= n and corrected-harmed == net,
                        'invalid correction counts')
            require(int(row['same_n_positive']) == int(a['positives'])
                    and np.isclose(int(row['net']), n*(float(a['accuracy'])-float(b['accuracy'])), atol=1e-9, rtol=0),
                    'corrections differ from natural decisions')
    summaries = _verify_summary(directory/'summary.csv', metrics_rows, METRIC_KEYS, METRICS, plan)
    effects = _verify_summary(directory/'effects.csv', paired, PAIR_KEYS, (*DELTA, *counts), plan)
    return dict(units=len(units), fits=len(units), fit_applications=len(fits), metrics=len(metrics_rows),
                contrasts=len(paired), metric_summaries=summaries, contrast_summaries=effects)


def report_text(plan, frozen, sha, summary, effects):
    profile = '工程验收' if plan['profile'] == 'smoke' else '正式复测'
    domains = plan['domains']
    ndir = len(domains)*(len(domains)-1)
    seeds = '、'.join(map(str, plan['seeds']))
    lines = [f'# S2 固定 A/H {profile}', '', f'全局冻结 SHA-256 `{sha}`。', '',
             f"共 {frozen['units']} 个方向与种子组合。每个组合在目标域固定的无标签 A 上拟合，在固定 H 上预测。"
             f"按 TU 图 ID 去重，共有 {frozen['unique_heldout_graphs']:,} 张 H 图。"
             f"将每种划域分别计算，共有 {frozen['setting_heldout_graphs']:,} 个划域与图的组合。"
             f"计入源域和训练种子，共有 {frozen['evaluation_slots']:,} 个 H 评分位置。",
             '',
             '| 划域 | 目标域 | A 图数 | H 图数 |', '|---|---|---:|---:|']
    for setting, target in product(plan['settings'], domains):
        key = f'{setting}/t{target}'
        lines.append(f"| {setting} | M{target} | {len(frozen['A'][key])} | {len(frozen['H'][key])} |")
    lines.extend(['', f'每个种子先对 {ndir} 个迁移方向等权平均，再对种子 {seeds} 报告均值与样本标准差。'
                  'Accuracy 和 BA 采用自然 argmax 判决，NLL 以 nat/图计。', '',
                  '| 划域 | 方法 | 完整种子 | Accuracy (%) | BA (%) | AUROC (%) | NLL |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for row in summary:
        if row['level'] == 'directions_then_seeds':
            vals = [_display(row[k], row[k+'_sd'], 1 if k == 'nll' else 100) for k in METRICS]
            lines.append('| ' + ' | '.join([row['setting'], row['method'], f"{row['complete']}/{row['expected']}", *vals]) + ' |')
    lines.extend(['', '## 配对差值与判决修正', '',
                  f"每个方向和种子用同一组 {plan['score_bootstrap_samples']} 次 H 图级有放回重抽计算配对差值的 95% 分位区间。"
                  'BA 和 AUROC 只计两类均出现的重抽。差值取左组减右组，前三项以百分点计。'
                  '等阳性数比较采用左组自然判决的阳性数，按各自的对数优势排序，并用图 ID 打破平局。', '',
                  '| 划域 | 左组 | 右组 | 完整种子 | Δ Accuracy | Δ BA | Δ AUROC | Δ NLL | 自然净修正 | 等阳性数净修正 |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in effects:
        if row['level'] == 'directions_then_seeds':
            vals = [_display(row[k], row[k+'_sd']) for k in (*DELTA, 'net', 'same_net')]
            labels = [row['setting'], row['left'], row['right'], f"{row['complete']}/{row['expected']}"]
            lines.append('| ' + ' | '.join(labels + vals) + ' |')
    lines.extend(['', '## 方法应用与求解状态', '',
                  'gin_ce 与 zero 直接使用源模型。其余方法使用整个 A 池估计目标参数。'
                  '求解失败的方法、依赖该方法的配对及不完整的宏平均保留缺失状态。', '',
                  '| 方法 | 状态 | 应用次数 |', '|---|---|---:|'])
    counts = Counter((r['method'], r['status']) for r in frozen['applications'])
    lines.extend(f'| {m} | {status} | {count} |' for (m, status), count in sorted(counts.items()))
    lines.extend(['', '[逐种子指标](score/metrics.csv) · [配对区间、有效次数与修正数](score/paired.csv) · '
                  '[方向与种子汇总](score/summary.csv) · [配对差值汇总](score/effects.csv) · '
                  '[逐方法拟合状态](score/fits.csv) · [H 读标签凭据](score/receipt.json)', ''])
    return '\n'.join(lines)
