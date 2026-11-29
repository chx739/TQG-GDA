"""Freeze six native CELA deployments and independently score H."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
from statistics import fmean
from tempfile import mkdtemp

import numpy as np
import torch

from cela.artifacts import digest, output_file, read_json, write_json
from cela.metrics import equal_positive_corrections, metrics
from cela.pipeline import Settings
from cela.warmup import encoder_digest
from . import inputs, native_diagnostics, warm_protocol, warm_run
from .score import paired, write_csv


CLASSES = {'mutagenicity_edge': [0, 1], 'proteins_edge': [1, 2]}
NAMES = {'mutagenicity_edge': 'Mutagenicity-edge', 'proteins_edge': 'PROTEINS-edge'}
TARGETS = (1, 2, 3)
METHODS = ('gin_ce', 'zero', 'structural_only', 'prior_only', 'prior_calibrated', 'v2_global')
PAIRS = (('structural_only', 'zero'), ('prior_only', 'zero'), ('prior_calibrated', 'zero'),
         ('v2_global', 'zero'), ('zero', 'gin_ce'), ('prior_calibrated', 'prior_only'),
         ('prior_calibrated', 'structural_only'), ('v2_global', 'structural_only'),
         ('prior_calibrated', 'gin_ce'))
STRICT_PAIRS = PAIRS + (('structural_only', 'prior_only'), ('structural_only', 'gin_ce'))
OUTPUTS = ('metrics.csv', 'paired.csv', 'receipt.json')
DELTA = (('accuracy_pp', 'ci_low_pp', 'ci_high_pp'),
         ('ba_delta', 'ba_ci_low', 'ba_ci_high'), ('auroc_delta', 'auroc_ci_low', 'auroc_ci_high'),
         ('nll_delta', 'nll_ci_low', 'nll_ci_high'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(record, expected, name):
    require(all(k in record and record[k] == v for k,v in expected.items()), f'lineage mismatch: {name}')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def selected_epoch(losses, epochs):
    require(len(losses) == epochs and all(type(loss) in (float, int) and np.isfinite(loss)
                                          and loss >= 0 for loss in losses), 'invalid validation CE history')
    return 1 + int(np.argmin(losses))


def source_checks(root, plan, classes, roles, protocol_sha, seal):
    opts = Settings(**plan['cela'])
    stage_name, baseline_opts = warm_run.baseline_stage(opts, plan)
    warm, joint = root/stage_name, root/'cela'
    sources = {'gin_ce': seal(warm/'source.pt'), 'cela': seal(joint/'source.pt')}
    shared = dict(setting=root.name, protocol_sha256=protocol_sha,
                  train_ids=list(map(str, roles['train'])), val_ids=list(map(str, roles['val'])))
    settings = vars(opts)
    expected = dict(version=1, dataset=plan['datasets'][root.name]['dataset'],
                    source_ids=shared['train_ids'] + shared['val_ids'], settings=settings)
    wc = torch.load(warm/'source.pt', weights_only=True, map_location='cpu')
    enc_sha = encoder_digest(wc['encoder'])
    warm_epochs = baseline_opts.warmup_epochs
    best = selected_epoch(wc['validation_ce'], warm_epochs)
    fields(wc, shared | expected | dict(settings=vars(baseline_opts), kind='cela-source-warmup', best_epoch=best,
           encoder_sha256=enc_sha), str(warm))
    require(wc['preprocessing']['class_values'] == classes and bool(wc['head']) and bool(wc['encoder']),
            'invalid GIN-CE preprocessing or prediction head')
    seal(warm/'history.json')
    fields(read_json(warm/'history.json'), shared | dict(epoch_count=warm_epochs, best_epoch=best,
           validation_ce=wc['validation_ce'], source_sha256=sources['gin_ce'], encoder_sha256=enc_sha),
           str(warm/'history.json'))

    chain = warm_run.joint_lineage(shared, opts, wc, sources['gin_ce'])
    ck = torch.load(joint/'source.pt', weights_only=True, map_location='cpu')
    if not opts.warmup_epochs:
        require('warmup_sha256' not in ck, 'unexpected strict source warmup lineage')
    epochs = settings['epochs']
    best = selected_epoch(ck['validation_ce'], epochs)
    fields(ck, chain | expected | dict(kind='cela-source', best_epoch=best, preprocessing=wc['preprocessing']),
           str(joint/'source.pt'))
    seal(joint/'history.json')
    history = read_json(joint/'history.json')
    fields(history, chain | dict(source_sha256=sources['cela'], best_epoch=best), str(joint/'history.json'))
    rows = history['history']
    require([r['epoch'] for r in rows] == list(range(1, epochs + 1))
            and [r['ce'] for r in rows] == ck['validation_ce'], 'incomplete joint source history')
    seal(joint/'latest.pt')
    latest = torch.load(joint/'latest.pt', weights_only=True, map_location='cpu')
    fields(latest, dict(epoch=epochs, best_epoch=best, best_ce=ck['validation_ce'][best-1],
                        history=rows, identity=chain), str(joint/'latest.pt'))
    require(bool(ck['model']) and set(ck['model']) == set(latest['best'])
            and all(torch.equal(v, latest['best'][k]) for k, v in ck['model'].items()),
            'joint source weights differ from the selected validation checkpoint')
    return sources


def predictions(blob, ids, modes):
    rows = blob['records']
    require([row['id'] for row in rows] == list(map(str, ids)), 'incorrect H IDs or order')
    methods = ('gin_ce', *modes)
    require(all(set(row['decisions']) == set(row['log_probability']) == set(methods) for row in rows),
            'incorrect H method roster')
    if blob['version'] == 2:
        for row in rows:
            native_diagnostics.validate_sensitivity(row, modes, len(blob['class_values']))
    matrices = {}
    for method in methods:
        z = np.asarray([row['log_probability'][method] for row in rows])
        require(z.shape == (len(ids), 2) and z.dtype.kind in 'fi' and np.isfinite(z).all()
                and (z <= 0).all() and np.allclose(np.logaddexp(z[:, 0], z[:, 1]), 0, atol=1e-8, rtol=0),
                f'invalid natural log posterior: {method}')
        decisions = [row['decisions'][method] for row in rows]
        require(all(type(d) is int for d in decisions) and np.array_equal(z.argmax(1), decisions),
                f'incorrect posterior argmax: {method}')
        matrices[method] = z.astype(np.float64)
    return matrices


def collect(run, config):
    plan = warm_protocol.current(run, config)
    strict = plan['protocol'] == warm_protocol.STRICT
    opts = Settings(**plan['cela'])
    require(set(plan['datasets']) == set(CLASSES) and plan['targets'] == list(TARGETS),
            'expected both S2 datasets and six directions')
    members = {}

    def seal(path):
        require(path.resolve().is_relative_to(run), f'file outside run: {path}')
        key = str(path.relative_to(run))
        if key not in members:
            members[key] = digest(path)
        return members[key]

    protocol_sha = seal(run/'protocol.json')
    info_path = run/'inputs/inputs.json'
    require(seal(info_path) == plan['inputs_sha256'], 'input receipt differs')
    prepared = read_json(info_path)
    require(set(prepared) == set(CLASSES), 'unexpected input datasets')
    grants, matrices, outcomes = {}, {}, {}
    for setting, classes in CLASSES.items():
        info, spec = prepared[setting], plan['datasets'][setting]
        local = run/'inputs'/setting
        require(set(info['directions']) == set(map(str, TARGETS))
                and set(info['labels_sha256']) == {'train-labels.json', 'val-labels.json'},
                f'incorrect registered roles: {setting}')
        for name, sha in info['labels_sha256'].items():
            require(seal(local/name) == sha, f'source labels differ: {name}')
        seen = set()
        for target in TARGETS:
            key = f'{setting}/M{target}'
            manifest = local/f'M{target}.json'
            role_sha = seal(manifest)
            registration = info['directions'][str(target)]
            require(role_sha == registration['manifest_sha256']
                    and seal(local/f'M{target}-index.json') == registration['index_sha256'],
                    f'role manifest or index differs: {key}')
            role_record = read_json(manifest)
            fields(role_record, dict(dataset=spec['dataset'], tu_index=f'M{target}-index.json',
                   source_labels=dict(train='train-labels.json', val='val-labels.json')), key)
            roles = role_record['roles']
            require(set(roles) == {'train', 'val', 'A', 'H'}
                    and all(type(ids) is list and ids and all(type(i) is int for i in ids)
                            for ids in roles.values()), f'malformed roles: {key}')
            train, val, adapt, held = (roles[k] for k in ('train', 'val', 'A', 'H'))
            require([len(train), len(val)] == spec['counts'][0]
                    and [len(adapt), len(held)] == spec['counts'][target], f'incorrect role counts: {key}')
            if target == TARGETS[0]:
                source_roles = dict(train=train, val=val)
                seen.update(train + val)
                require(len(seen) == len(train) + len(val), 'source roles overlap')
                sources = source_checks(run/setting, plan, classes, source_roles, protocol_sha, seal)
            require(source_roles == dict(train=train, val=val) and not seen.intersection(adapt + held)
                    and len(set(adapt + held)) == len(adapt) + len(held), f'overlapping or changed roles: {key}')
            seen.update(adapt + held)
            out = run/key
            identity = dict(setting=setting, target=target, role_sha256=role_sha, protocol_sha256=protocol_sha)
            adapt_sha = seal(out/'adaptation.json')
            fit = read_json(out/'adaptation.json')
            fields(fit, identity | dict(kind='cela-adaptation', version=2 if strict else 1, ids=list(map(str, adapt)),
                   source_sha256=sources['cela']), f'{key} adaptation')
            modes = METHODS[1:]
            if strict:
                fields(fit, dict(graph_bootstrap_samples=opts.bootstrap_samples), f'{key} A bootstrap')
                modes = native_diagnostics.available_modes(fit, opts)
                outcomes[key] = fit['diagnostics']['mode_status']
            else:
                require(set(fit['modes']) == set(modes), f'incorrect five native modes: {key}')
            seal(out/'predictions.json')
            pred = read_json(out/'predictions.json')
            kind = 'strict-gin-cela-predictions' if strict else 'warm-gin-cela-predictions'
            fields(pred, identity | dict(kind=kind, version=2 if strict else 1, sources=sources,
                   adaptation_sha256=adapt_sha, class_values=classes), f'{key} predictions')
            if strict:
                fields(pred, dict(mode_status=outcomes[key], inference_orders=opts.inference_orders), key)
            error = pred['native_zero_max_abs_logp_difference']
            require(type(pred['native_zero_checked']) is int and pred['native_zero_checked'] == len(held)
                    and type(error) in (float, int) and 0 <= error <= 1e-10,
                    f'native zero check differs from direct source posterior: {key}')
            matrices[setting, target] = predictions(pred, held, modes)
            grants[key] = held
    frozen = dict(kind='strict-cela-s2-freeze-v2' if strict else 'warm-cela-s2-freeze-v1',
                  protocol=plan['protocol'], protocol_sha256=protocol_sha,
                  config_sha256=digest(config), inputs_sha256=plan['inputs_sha256'], members=members,
                  methods=list(METHODS), pairs=[list(pair) for pair in (STRICT_PAIRS if strict else PAIRS)], H=grants)
    if strict:
        frozen.update(mode_status=outcomes, inference_orders=opts.inference_orders,
                      A_graph_bootstrap_samples=opts.bootstrap_samples, H_paired_bootstrap_samples=plan['bootstrap_samples'])
    return frozen, prepared, matrices, plan


def boot_metrics(z, y, draws, counts):
    # Use the S2 tie-aware grouped-rank estimator with identical bootstrap draws for all six methods.
    positive = y == 1
    n_pos = counts[:, positive].sum(1)
    n_neg = len(y) - n_pos
    valid = (n_pos > 0) & (n_neg > 0)
    weights = counts[valid]
    correct = z.argmax(1) == y
    ba = .5 * (weights[:, positive & correct].sum(1)/n_pos[valid]
               + weights[:, ~positive & correct].sum(1)/n_neg[valid])
    odds = z[:, 1] - z[:, 0]
    order = np.argsort(odds, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(odds[order]))+1]
    ranked = weights[:, order]
    pos = np.add.reduceat(ranked * positive[order], starts, axis=1)
    neg = np.add.reduceat(ranked * ~positive[order], starts, axis=1)
    auc = (pos * (np.cumsum(neg, axis=1) - .5*neg)).sum(1)/(n_pos[valid]*n_neg[valid])
    losses = -z[np.arange(len(y)), y]
    return dict(ba=ba, auroc=auc, nll=losses[draws].mean(1))


def evaluate(frozen, prepared, matrices, plan, sha):
    totals, comparisons = [], []
    for (setting, target), scores in matrices.items():
        ids = frozen['H'][f'{setting}/M{target}']
        y = np.asarray(inputs.score_labels(prepared[setting], ids))
        identity = dict(setting=setting, source=0, target=target, seed=plan['seed'], n=len(ids))
        draws = np.random.default_rng(plan['seed']).integers(len(ids), size=(plan['bootstrap_samples'], len(ids)))
        counts = np.zeros_like(draws)
        np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
        observed, resampled = {}, {}
        for method, z in scores.items():
            m = metrics(np.exp(z), y, log_probabilities=z)
            row = dict(method=method, accuracy=m['accuracy'], ba=m['balanced_accuracy'], auroc=m['auroc'],
                       nll=m['nll'], macro_f1=m['macro_f1'], positives=m['predicted_counts'][1],
                       actual_positives=m['class_counts'][1], confusion=m['confusion_matrix'])
            totals.append(identity | row)
            observed[method] = row
            resampled[method] = boot_metrics(z, y, draws, counts)
        for left, right in frozen['pairs']:
            if left not in scores or right not in scores:
                continue
            a, b = scores[left], scores[right]
            pair = paired(y, a.argmax(1), b.argmax(1), draws)
            for field in ('ba', 'auroc', 'nll'):
                scale = 1 if field == 'nll' else 100
                x, baseline = observed[left][field], observed[right][field]
                delta = scale * (resampled[left][field] - resampled[right][field])
                pair[field+'_delta'] = None if x is None else scale * (x-baseline)
                lo, hi = np.quantile(delta, [.025, .975]) if len(delta) else (None, None)
                pair[field+'_ci_low'], pair[field+'_ci_high'] = lo, hi
            eq = equal_positive_corrections(np.exp(b), np.exp(a), y, ids=ids,
                                            reference_log_probabilities=b, candidate_log_probabilities=a)
            comparisons.append(identity | dict(left=left, right=right, **pair, same_n_positive=eq['positive_count'],
                               same_changed=eq['changed'], same_corrected=eq['corrected'], same_harmed=eq['harmed'],
                               same_net=eq['net_corrections'], same_accuracy_pp=100 * eq['net_correction_rate']))
    return totals, comparisons, dict(freeze_sha256=sha, H=frozen['H'], label_reader='inputs.score_labels')


def verify_tables(run, frozen, matrices, plan, sha):
    commit = read_json(run/'.score-commit.json')
    final = read_json(run/'FINAL.json')
    require(set(final['members']) == {'score/'+name for name in OUTPUTS} and sha == commit['freeze_sha256']
            and final == dict(freeze_sha256=sha, members=commit['members']), 'invalid score seal')
    for name, checksum in final['members'].items():
        require(digest(run/name) == checksum, f'score output changed: {name}')
    require(read_json(run/'score/receipt.json') == dict(freeze_sha256=sha, H=frozen['H'],
            label_reader='inputs.score_labels'), 'score receipt differs from H grant')
    rows, pairs = (read_csv(run/'score'/name) for name in OUTPUTS[:2])
    by_method = {(r['setting'], int(r['target']), r['method']): r for r in rows}
    by_pair = {(p['setting'], int(p['target']), p['left'], p['right']): p for p in pairs}
    require(len(rows) == len(by_method) and set(by_method) == {(s,t,m) for (s,t),scores in matrices.items() for m in scores}
            and len(pairs) == len(by_pair) and set(by_pair) == {(s,t,a,b) for (s,t),scores in matrices.items()
                for a,b in frozen['pairs'] if a in scores and b in scores},
            'incomplete score tables')
    for (s,t,m), r in by_method.items():
        z = matrices[s,t][m]
        cm = np.asarray(json.loads(r['confusion']))
        require(cm.shape == (2,2) and cm.dtype.kind in 'iu' and (cm >= 0).all() and cm.sum() == len(z)
                and int(r['n']) == len(z) and r['source'] == '0' and int(r['seed']) == plan['seed']
                and cm[:,1].sum() == int(r['positives']) == z.argmax(1).sum()
                and cm[1].sum() == int(r['actual_positives'])
                and np.isclose(cm.trace()/len(z), float(r['accuracy']), rtol=0, atol=1e-14),
                f'inconsistent natural confusion matrix: {s}/M{t}/{m}')
    for (s,t,a,b), p in by_pair.items():
        left, right = by_method[s,t,a], by_method[s,t,b]
        n = int(p['n'])
        c,h,ec,eh = [int(p[k]) for k in ('corrected','harmed','same_corrected','same_harmed')]
        require(p['seed'] == left['seed'] and p['source'] == '0' and n == int(left['n'])
                and min(c,h,ec,eh) >= 0 and c+h == (matrices[s,t][a].argmax(1) != matrices[s,t][b].argmax(1)).sum()
                and c-h == int(p['net']) and ec-eh == int(p['same_net']) and ec+eh == int(p['same_changed'])
                and int(p['same_n_positive']) == int(left['positives'])
                and np.isclose(c-h, n*(float(left['accuracy'])-float(right['accuracy'])), rtol=0, atol=1e-10)
                and np.isclose(100*(ec-eh)/n, float(p['same_accuracy_pp']), rtol=0, atol=1e-11),
                f'inconsistent paired corrections: {s}/M{t}/{a}/{b}')
        for (point, _, _), key in zip(DELTA, ('accuracy','ba','auroc','nll'), strict=True):
            if left[key] == '' or right[key] == '':
                require(left[key] == right[key] == p[point] == '', f'inconsistent undefined metric: {point}')
            else:
                scale = 1 if key == 'nll' else 100
                expected = scale * (float(left[key]) - float(right[key]))
                require(np.isclose(float(p[point]), expected, rtol=0, atol=1e-11), f'inconsistent delta: {point}')
    return rows, pairs


def number(x, scale=1):
    return '无定义' if x in (None, '') else f'{float(x)*scale:.3f}'


def mean(rows, key, scale=1):
    if not rows or any(row[key] in (None, '') for row in rows):
        return '无定义'
    return number(fmean(float(row[key]) for row in rows), scale)


def report_text(run, rows, pairs, plan):
    seed, samples = plan['seed'], plan['bootstrap_samples']
    strict = plan['protocol'] == warm_protocol.STRICT
    title = '随机初始化的原生 CELA 与独立 GIN-CE' if strict else 'GIN 预训练后的原生 CELA'
    source_description = ('gin_ce 用 M0 完整源图训练监督分类器。CELA 用随机初始化的同构 GIN/GINE 编码器直接优化源联合目标。'
                          '两个模型分别按源验证集 CE 选取权重。' if strict else
                          '各数据集各自用 M0 训练集预训练 GIN 编码器和临时分类头，按 M0 验证集 CE 选取权重。'
                          'gin_ce 直接用选中的编码器和临时头预测。CELA 从同一编码器初始化，随后联合训练并在源验证集选取最终模型。')
    lines = ['# S2｜' + title, '', source_description +
             'zero 是该模型的原生无更新后验。其余四种模式在同一源模型上按各方向的无标签 A 拟合。'
             '六个方向的 H 预测全部冻结后统一评分。H 是复用的开发留出集。', '',
             '## 每个数据集与全部方向的等权均值', '',
             '| 数据集 | 方向数 | 方法 | Accuracy % | BA % | AUROC % | 自然 NLL |',
             '|---|---:|---|---:|---:|---:|---:|']
    groups = list(NAMES.items()) + [(None, '全部')]
    for setting, title in groups:
        for method in METHODS:
            selected = [r for r in rows if r['method'] == method and (setting is None or r['setting'] == setting)]
            lines.append(f"| {title} | {len(selected)} | {method} | {mean(selected,'accuracy',100)} | "
                         f"{mean(selected,'ba',100)} | {mean(selected,'auroc',100)} | {mean(selected,'nll')} |")
    lines += ['', '## 主对照 structural_only 减 zero', '',
              '自然判决取逐图后验 argmax。Accuracy、BA 和 AUROC 的差值以百分点计，NLL 使用自然对数，下降表示改善。'
              f'每个方向内按图配对重抽样 {samples:,} 次，固定种子 {seed}，给出百分位 95% 区间。'
              'BA 和 AUROC 的区间仅包含两类均有样本的抽样。'
              '等正例数对照以候选方法自然判为正例的数量为预算，双方按正类 log-odds 选图，同分按图 ID 排序。', '',
              '| 数据集 | 方向 | H | ΔAccuracy [95%] | ΔBA [95%] | ΔAUROC [95%] | ΔNLL [95%] | '
              '自然纠正／误改 | 等正例数纠正／误改 |',
              '|---|---|---:|---|---|---|---|---:|---:|']
    primary = [p for p in pairs if (p['left'],p['right']) == PAIRS[0]]
    for p in primary:
        estimates = [f'{number(p[field])} [{number(p[lo])}, {number(p[hi])}]' for field, lo, hi in DELTA]
        lines.append('| ' + ' | '.join([NAMES[p['setting']], f"M0→M{p['target']}", p['n'], *estimates,
                     f"{p['corrected']}／{p['harmed']}", f"{p['same_corrected']}／{p['same_harmed']}"]) + ' |')
    lines += ['', '| 数据集 | 方向数 | 平均 ΔAccuracy | 平均 ΔBA | 平均 ΔAUROC | 平均 ΔNLL | '
              '自然纠正／误改合计 | 等正例数纠正／误改合计 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for setting, title in groups:
        selected = [p for p in primary if setting is None or p['setting'] == setting]
        averages = [mean(selected, field) for field, _, _ in DELTA]
        counts = [sum(int(p[k]) for p in selected) for k in ('corrected','harmed','same_corrected','same_harmed')]
        lines.append('| ' + ' | '.join([title, str(len(selected)), *averages, f'{counts[0]}／{counts[1]}',
                                        f'{counts[2]}／{counts[3]}']) + ' |')
    lines += ['', '均值给每个方向相同权重。纠正与误改合计按图计数。同一数据集的三个方向共享一份源模型。', '',
              '## 自然判决与概率', '',
              '正类取源类别顺序的第二类。Mutagenicity 的类别为 0、1，PROTEINS 的类别为 1、2。'
              '混淆矩阵的行是真值，列是预测。', '',
              '| 数据集 | 方向 | H | 方法 | Accuracy % | BA % | AUROC % | 自然 NLL | 预测／实际正例 | 混淆矩阵 |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {NAMES[r['setting']]} | M0→M{r['target']} | {r['n']} | {r['method']} | "
                     f"{number(r['accuracy'],100)} | {number(r['ba'],100)} | {number(r['auroc'],100)} | "
                     f"{number(r['nll'])} | {r['positives']}／{r['actual_positives']} | {r['confusion']} |")
    lines += ['', '## 其他配对', '',
              '| 数据集 | 方向 | 候选减参照 | ΔAccuracy | ΔBA | ΔAUROC | ΔNLL | 自然纠正／误改 | 等正例数纠正／误改 |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        if (p['left'], p['right']) == PAIRS[0]:
            continue
        lines.append('| ' + ' | '.join([NAMES[p['setting']], f"M0→M{p['target']}", p['left']+' − '+p['right'],
                     *[number(p[field]) for field, _, _ in DELTA], f"{p['corrected']}／{p['harmed']}",
                     f"{p['same_corrected']}／{p['same_harmed']}"]) + ' |')
    lines += ['', '## 源域训练与选择', '',
              '| 数据集 | 阶段 | 源训练／验证图数 | 轮数 | 选中轮次 | 最低源验证 CE |',
              '|---|---|---:|---:|---:|---:|']
    for setting, title in NAMES.items():
        baseline = ('gin_ce', '独立 GIN-CE') if strict else ('warmup', 'GIN 分类预训练')
        for stage, label in [baseline, ('cela','CELA 联合训练')]:
            history = read_json(run/setting/stage/'history.json')
            losses = history['validation_ce'] if stage != 'cela' else [r['ce'] for r in history['history']]
            lines.append(f"| {title} | {label} | {len(history['train_ids'])}／{len(history['val_ids'])} | "
                         f"{len(losses)} | {history['best_epoch']} | {number(min(losses))} |")
    if strict:
        lines.extend(diagnostic_report(run, plan))
    lines += ['', '[冻结清单](FROZEN.json) · [H 读取记录](score/receipt.json) · [评分封存](FINAL.json) · '
              '[自然指标](score/metrics.csv) · [全部配对与区间](score/paired.csv)', '']
    return '\n'.join(lines)


def diagnostic_report(run, plan):
    settings = Settings(**plan['cela'])
    lines = ['', '## A 图重采样与 H 排列敏感性', '',
             f'每个目标域按完整 A 图有放回抽取 {settings.bootstrap_samples} 次，每次重估 η 和比较分量。'
             '每个词元仅汇总成功求解且完整保留其原 A 比较分量的重复，按这些重复计算分量内中心化 η 的总体标准差。'
             '原分量为孤点时支持数为 0，支持少于两次时标准差记为无定义。无比较的零回退计入有效求解数。'
             '表内按词元编号顺序列出支持数，最大值只汇总有定义的标准差。逐重复求解状态和分量见适配记录。'
             f'H 指标区间另用 {plan["bootstrap_samples"]:,} 次留出图配对重采样。', '',
             '| 方向与适配记录 | A 图数 | 有效重复 | 失败重复 | 每个词元的支持数 | 最大词元 η 标准差 |',
             '|---|---:|---:|---:|---:|---|---:|']
    sensitivity = ['', f'主预测均匀平均 {settings.inference_orders} 个排列的类别后验。'
                   '排列标准差先在每图每类的排列间计算，表内给出图、类等权的均值。'
                   '总变差为似然加权后验与均匀平均后验的半 L1 距离，表内给出逐图最大值。决策变化按图计。'
                   '逐图预测保存全部类别的排列标准差、似然加权概率及其自然对数。', '',
                   '| 方向与预测记录 | 模式 | 拟合状态 | 平均排列标准差 | 最大总变差 | 决策变化 |',
                   '|---|---|---|---:|---:|---:|']
    for setting in NAMES:
        for target in TARGETS:
            key = f'{setting}/M{target}'
            label = f'{NAMES[setting]} M0→M{target}'
            fit = read_json(run/key/'adaptation.json')
            boot = fit['diagnostics']['structure']['graph_bootstrap']
            max_sd = max((sd for sd in boot['eta_std'] if sd is not None), default=None)
            lines.append(f'| [{label}]({key}/adaptation.json) | {len(fit["ids"])} | {boot["valid_samples"]} | '
                         f'{boot["failed_samples"]} | {boot["eta_support_count"]} | {number(max_sd)} |')
            records = read_json(run/key/'predictions.json')['records']
            for mode in native_diagnostics.MODES:
                status = fit['diagnostics']['mode_status'][mode]
                prefix = f'| [{label}]({key}/predictions.json) | {mode} | {status} |'
                if status == 'fit_failed':
                    sensitivity.append(prefix + ' 无估计 | 无估计 | 无估计 |')
                    continue
                sd = np.asarray([r['order_sd'][mode] for r in records])
                main = np.asarray([r['log_probability'][mode] for r in records])
                weighted = np.asarray([r['likelihood_weighted_log_probability'][mode] for r in records])
                tv = 0.5 * np.abs(np.exp(main) - np.exp(weighted)).sum(1)
                changed = np.count_nonzero(main.argmax(1) != weighted.argmax(1))
                sensitivity.append(prefix + f' {sd.mean():.6g} | {tv.max():.6g} | {changed} |')
    return lines + sensitivity


def publish_score(run, sha):
    commit = read_json(run/'.score-commit.json')
    name = commit['staging']
    require(Path(name).name == name and name.startswith('.warm-score-') and sha == commit['freeze_sha256']
            and set(commit['members']) == {'score/'+n for n in OUTPUTS}, 'invalid pending score publication')
    out = run/'score'
    stage = out if out.exists() else run/name
    for n in OUTPUTS:
        require(digest(stage/n) == commit['members']['score/'+n], f'pending score changed: {n}')
    if stage != out:
        stage.rename(out)
    write_json(run/'FINAL.json', dict(freeze_sha256=sha, members=commit['members']))


def execute(phase, run, config, freeze_sha=None):
    run, config = Path(run).resolve(), Path(config).resolve()
    require(phase in ('freeze','score','verify','report') and (phase == 'score') == (freeze_sha is not None),
            'supply --freeze-sha256 only for score')
    with (run/'.warm-score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen, prepared, matrices, plan = collect(run, config)
        freeze = run/'FROZEN.json'
        if phase == 'freeze':
            if freeze.exists():
                require(frozen == read_json(freeze), 'run changed after freeze')
            else:
                write_json(freeze, frozen)
            return digest(freeze)
        sha = digest(freeze)
        require(frozen == read_json(freeze), 'run changed after freeze')
        if phase == 'score':
            require(sha == freeze_sha, 'unrecognized freeze digest')
            if (run/'FINAL.json').exists():
                raise FileExistsError(run/'FINAL.json')
            commit = run/'.score-commit.json'
            if not commit.exists():
                require(not (run/'score').exists(), 'uncommitted score directory')
                rows, pairs, receipt = evaluate(frozen, prepared, matrices, plan, sha)
                require(collect(run, config)[0] == frozen and digest(freeze) == sha, 'run changed during scoring')
                stage = Path(mkdtemp(dir=run, prefix='.warm-score-'))
                write_csv(stage/'metrics.csv', rows)
                write_csv(stage/'paired.csv', pairs)
                write_json(stage/'receipt.json', receipt)
                members = {'score/'+n: digest(stage/n) for n in OUTPUTS}
                write_json(commit, dict(freeze_sha256=sha, members=members, staging=stage.name))
            publish_score(run, sha)
        rows, pairs = verify_tables(run, frozen, matrices, plan, sha)
        report = run/'report.md'
        if phase == 'report' or report.exists():
            body = report_text(run, rows, pairs, plan)
            if report.exists():
                require(report.read_text(encoding='utf-8') == body, 'report differs from verified scores')
            else:
                with output_file(report) as tmp:
                    tmp.write_text(body, encoding='utf-8')
        return dict(metrics=len(rows), contrasts=len(pairs), H_ids=sum(map(len, frozen['H'].values())),
                    freeze_sha256=sha, final_sha256=digest(run/'FINAL.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('freeze','score','verify','report'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--freeze-sha256')
    args = parser.parse_args()
    print(args.phase.upper(), execute(args.phase, args.run, args.config, args.freeze_sha256), flush=True)


if __name__ == '__main__':
    main()
