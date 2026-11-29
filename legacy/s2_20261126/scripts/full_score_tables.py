"""Graph-paired statistics and strictly complete seed/direction summaries for full S2."""
from collections import Counter, defaultdict
from statistics import fmean, stdev

import numpy as np

from cela.metrics import equal_positive_corrections, metrics
from .warm_score import METHODS, STRICT_PAIRS, boot_metrics, require


PROTOCOLS = ('crossfit', 'transductive')
PAIRS = STRICT_PAIRS
METRIC_KEYS = ('protocol', 'method')
PAIR_KEYS = ('left_protocol', 'left', 'right_protocol', 'right')
METRICS = ('accuracy', 'ba', 'auroc', 'nll')
COUNTS = ('corrected', 'harmed', 'net', 'same_n_positive', 'same_corrected', 'same_harmed', 'same_net')
DELTA = tuple(f'{field}_delta' for field in METRICS)


def comparisons():
    for protocol in PROTOCOLS:
        for left, right in PAIRS:
            yield (protocol, left), (protocol, right)
    for method in METHODS:
        yield ('transductive', method), ('crossfit', method)


def bootstrap(scores, y, samples, seed):
    """Identical graph resamples across methods/protocols. Chunk the rank-count matrices."""
    rng = np.random.default_rng(seed)
    parts = {key: defaultdict(list) for key in scores}
    for start in range(0, samples, 64):
        draws = rng.integers(len(y), size=(min(64, samples-start), len(y)))
        counts = np.zeros_like(draws)
        np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
        for key, z in scores.items():
            chunk = boot_metrics(z, y, draws, counts)
            chunk['accuracy'] = (z.argmax(1) == y)[draws].mean(1)
            for field, values in chunk.items():
                parts[key][field].append(values)
    return {key: {field: np.concatenate(chunks) for field, chunks in values.items()}
            for key, values in parts.items()}


def evaluate_direction(identity, ids, y, scores, reasons, samples):
    n = len(ids)
    require(y.shape == (n,) and y.dtype.kind in 'iu' and np.isin(y, [0, 1]).all(), 'invalid target classes')
    require(samples > 0, 'invalid graph bootstrap count')
    observed, totals, paired = {}, [], []
    for protocol in PROTOCOLS:
        for method in METHODS:
            key = (protocol, method)
            row = dict(identity, protocol=protocol, method=method, n=n, status='complete', reason='',
                       **dict.fromkeys(METRICS), positives=None, actual_positives=int(y.sum()))
            if key in scores:
                z = scores[key]
                m = metrics(np.exp(z), y, log_probabilities=z)
                row.update(accuracy=m['accuracy'], ba=m['balanced_accuracy'], auroc=m['auroc'], nll=m['nll'],
                           positives=m['predicted_counts'][1])
            else:
                row.update(status='missing', reason=reasons[key])
            totals.append(row)
            observed[key] = row
    resampled = bootstrap(scores, y, samples, identity['seed'])
    for left, right in comparisons():
        row = dict(identity, left_protocol=left[0], left=left[1], right_protocol=right[0], right=right[1],
                   n=n, status='complete', reason='', **dict.fromkeys(COUNTS))
        for field in METRICS:
            row.update({field+suffix: None for suffix in ('_delta', '_ci_low', '_ci_high', '_valid_draws')})
        if left not in scores or right not in scores:
            reason = ' | '.join(f'{p}/{m} {reasons[p,m]}' for p,m in (left,right) if (p,m) not in scores)
            row.update(status='missing', reason=reason)
        else:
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
                # Accuracy, BA and AUROC deltas use percentage points, NLL uses nats per graph.
                scale = 1 if field == 'nll' else 100
                delta = scale * (resampled[left][field] - resampled[right][field])
                row[field+'_valid_draws'] = len(delta)
                if observed[left][field] is not None:
                    row[field+'_delta'] = scale * (observed[left][field] - observed[right][field])
                if len(delta):
                    row[field+'_ci_low'], row[field+'_ci_high'] = map(float, np.quantile(delta, [.025, .975]))
        paired.append(row)
    return totals, paired


def summarize(rows, keys, fields, plan):
    """Average within each seed over every registered direction before computing between-seed SD."""
    directions, by_seed, by_setting = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        series = tuple(row[k] for k in ('setting', *keys))
        directions[(*series, row['source'], row['target'])].append(row)
        by_seed[(*series, row['seed'])].append(row)

    def summary(level, series, group, expected, *, seed=None, source=None, target=None, sd=False):
        require(len(group) == expected, f'incomplete registered group for {level} {series}')
        complete = sum(r['status'] == 'complete' for r in group)
        item = dict(zip(('setting', *keys), series, strict=True))
        item.update(level=level, seed=seed, source=source, target=target, expected=expected, complete=complete,
                    status='complete' if complete == expected else 'missing')
        for field in fields:
            values = [r[field] for r in group if r[field] is not None]
            valid = complete == expected and len(values) == expected
            item[field] = fmean(values) if valid else None
            item[field+'_sd'] = stdev(values) if valid and sd and len(values) > 1 else None
        return item

    result = []
    for (*series, source, target), group in directions.items():
        result.append(summary('direction_over_seeds', series, group, len(plan['seeds']),
                              source=source, target=target, sd=True))
    ndir = plan.get('directions_per_seed', len(plan['domains']) * (len(plan['domains']) - 1))
    for (*series, seed), group in by_seed.items():
        item = summary('directions_within_seed', series, group, ndir, seed=seed)
        result.append(item)
        by_setting[tuple(series)].append(item)
    for series, group in by_setting.items():
        result.append(summary('directions_then_seeds', series, group, len(plan['seeds']), sd=True))
    return result


def _display(mean, sd, scale=1):
    if mean is None:
        return '缺失'
    if sd is None:
        return f'{mean*scale:.3f}（SD 未定义）'
    return f'{mean*scale:.3f} ± {sd*scale:.3f}'


def report_text(plan, summary, effects, statuses, sha, frozen):
    seeds = '、'.join(map(str, plan['seeds']))
    directions = len(plan['domains']) * (len(plan['domains']) - 1)
    profile = '工程验收' if plan['profile'] == 'smoke' else '正式复测'
    lines = [f'# S2 全目标域分类{profile}报告', '', f'冻结清单 SHA-256 `{sha}`。种子 {seeds}。', '',
             f"各目标域按数据集、划域和图 ID 去重，共 {frozen['unique_setting_target_graphs']:,} 个目标图位置。"
             f"计入每个源域和训练种子，每种协议有 {frozen['evaluation_slots_per_protocol']:,} 个逐图评分位置，"
             f"两种协议逐图配对后共计 {frozen['evaluation_slots_both_protocols']:,} 条协议级预测记录。", '',
             f'每个种子先对 {directions} 个迁移方向等权平均，再对种子报告均值与样本标准差。'
             'crossfit 在另外两折拟合后对留出折预测，transductive 在整个无标签目标域拟合和预测。'
             '两组使用相同的逐图配对。Accuracy 和 BA 来自自然 argmax；NLL 的单位为 nat/图。', '',
             '| 划域 | 协议 | 方法 | 完整种子 | Accuracy (%) | BA (%) | AUROC (%) | NLL |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['level'] == 'directions_then_seeds':
            vals = [_display(row[f], row[f+'_sd'], 1 if f == 'nll' else 100) for f in METRICS]
            lines.append('| ' + ' | '.join([row['setting'], row['protocol'], row['method'],
                         f"{row['complete']}/{row['expected']}", *vals]) + ' |')
    lines.extend(['', '## 配对差值', '', '差值为左组减右组，前三项以百分点计，NLL 以 nat/图计。'
                  '自然判决及等阳性数判决的净修正以每方向修正图数减损害图数计。', '',
                  '| 划域 | 左组 | 右组 | 完整种子 | Δ Accuracy | Δ BA | Δ AUROC | Δ NLL | 自然净修正 | 等阳性数净修正 |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in effects:
        if row['level'] == 'directions_then_seeds':
            vals = [_display(row[f], row[f+'_sd']) for f in (*DELTA, 'net', 'same_net')]
            labels = [row['setting'], row['left_protocol']+'/'+row['left'], row['right_protocol']+'/'+row['right'],
                      f"{row['complete']}/{row['expected']}"]
            lines.append('| ' + ' | '.join(labels + vals) + ' |')
    lines.extend(['', '## 方法应用与求解状态', '',
                  '每条记录对应一个协议拟合池上的一次方法应用。gin_ce 和 zero 直接应用源模型，实际用于目标拟合的图数为 0。'
                  '详表列出拟合池大小（n_pool）、实际参与目标估计的图数（n_target_fit）及预测图数（n_predict）。', '',
                  '| 协议 | 方法 | 状态 | 应用次数 |', '|---|---|---|---:|'])
    counts = Counter((s['protocol'], s['method'], s['status']) for s in statuses)
    lines.extend(f'| {p} | {m} | {status} | {count} |' for (p,m,status),count in sorted(counts.items()))
    lines.extend(['', f"各方向和种子的配对区间取 {plan['score_bootstrap_samples']} 次图级重抽的差值分位数。"
                  '同一方向中所有方法和协议使用相同抽样。BA 和 AUROC 仅使用包含两类的重抽，表中保留有效次数。'
                  '任一所需折拟合失败，即将该方法在相应方向和种子的整域指标标记缺失。宏平均亦要求全部方向和种子。', '',
                  '[逐种子指标](score/metrics.csv) · [配对区间及修正／损害数](score/paired.csv) · '
                  '[逐方向及宏平均指标](score/summary.csv) · [逐方向及宏平均差值](score/effects.csv) · '
                  '[逐池方法应用与求解状态](score/fits.csv) · [读标签凭据](score/receipt.json)', ''])
    return '\n'.join(lines)
