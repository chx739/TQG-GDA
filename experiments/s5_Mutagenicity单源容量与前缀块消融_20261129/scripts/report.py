"""Summarize the registered S5 source validation and unlabelled A fits."""
import argparse
import csv
import io
import math
import os
import statistics
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(EXPERIMENT.parents[1]))

from cela.artifacts import digest, output_file, read_json


S2 = EXPERIMENT.parent / 's2_Mutagenicity单源P1与强基线_20261128/results/p1-001'
S4A = EXPERIMENT.parent / 's4a_Mutagenicity单源P1损失权重五种子复验_20261129/results/s4a-001'
SOURCE_CSV = S4A / 'source-cells.csv'
A_CSV = S4A / 'A-cells.csv'
HISTORY = S2 / 'sources/mutagenicity_node/P1-seed3405/cela/history.json'
ARCHIVE_HASHES = {
    SOURCE_CSV: 'ff2807425b23076069026a1033ceb9b6b454e6bbb6773b33026b1192c66b9538',
    A_CSV: '335be281cf9b0bd36eb69440efc7f1b836f1ca40c94ccc90e59c7811baec628c',
    HISTORY: 'be2db1eb05e40af6491199a22917dbbb755d3a1edff65fd12025b27ced24c3c3',
}
TARGETS = (0, 2, 3)
HISTORICAL = 'h64_b4_l1'
WIDE = 'h128_b4_l1'
GINE = 'gine128'
STRUCTURE = ('token_nll_per_graph', 'token_nll_per_step', 'edge_nll_per_graph', 'edge_nll_per_step',
             'multi_token_steps_per_graph', 'multi_token_step_fraction')
A_METRICS = ('eta_l2', 'nll_reduction_nat_per_graph', 'L', 'comparison_steps_per_graph',
             'effective_dimension', 'conditional_nll_zero', 'conditional_nll_fitted')


def archived_cells(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return [r for r in csv.DictReader(stream) if (r['setting'], r['seed'], r['arm']) ==
                ('mutagenicity_node', '3405', 'cela_lambda1')]


def target_columns(target, success, status, metrics):
    prefix = f'A_P{target}_'
    return {prefix + 'fit_status': status, prefix + 'success': success,
            **{prefix + key: metrics.get(key) for key in A_METRICS}}


def historical_row():
    for path, expected in ARCHIVE_HASHES.items():
        if digest(path) != expected:
            raise ValueError(f'Historical artifact changed: {path}')
    source, = archived_cells(SOURCE_CSV)
    train = read_json(HISTORY)
    epochs = train['history']
    if [e['epoch'] for e in epochs] != list(range(1, 101)):
        raise ValueError('Incomplete historical epoch timing')
    row = dict(model=HISTORICAL, origin='S2/S4a', hidden=64, blocks=4, joint_weight=1.0,
               accuracy=float(source['accuracy']), classification_nll=float(source['classification_nll']),
               epoch_seconds_mean=statistics.mean(e['seconds'] for e in epochs),
               selected_epoch=train['best_epoch'], epochs=len(epochs))
    row.update({k: float(source[k]) if k in source else None for k in STRUCTURE})
    targets = archived_cells(A_CSV)
    if sorted(int(r['target']) for r in targets) != list(TARGETS):
        raise ValueError('Historical A coverage differs')
    for r in targets:
        metrics = {k: float(r[k]) for k in A_METRICS if k in r}
        metrics.update(L=int(r['L']), effective_dimension=int(r['effective_dimension']))
        row.update(target_columns(int(r['target']), r['success'] == 'True', r['fit_status'], metrics))
    return row


def current_row(run, key, blocks, weight):
    source = read_json(run / 'sources' / key / 'receipt.json')
    structure = source['structure'] or {}
    row = dict(model=key, origin='S5', hidden=128, blocks=blocks, joint_weight=weight,
               accuracy=source['classification']['accuracy'],
               classification_nll=source['classification']['classification_nll'],
               epoch_seconds_mean=source['epoch_seconds_mean'], selected_epoch=source['selected_epoch'],
               epochs=len(source['history']))
    row.update({k: structure[k] if blocks is not None else None for k in STRUCTURE})
    for target in TARGETS:
        if blocks is None:
            row.update(target_columns(target, None, None, {}))
            continue
        cell = read_json(run / 'targets' / key / f'P{target}.json')
        if cell['model'] != key or cell['target'] != target:
            raise ValueError(f'A cell identity differs: {key}, P{target}')
        row.update(target_columns(target, cell['success'], cell['fit_status'], cell['metrics']))
    return row


def fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def triple(row, metric, digits=3):
    return ' / '.join(fmt(row[f'A_P{target}_{metric}'], digits) for target in TARGETS)


def name(row):
    if row['model'] == GINE:
        return 'GINE-meanmax 128'
    source = '（历史）' if row['model'] == HISTORICAL else ''
    return f"CELA {row['hidden']} / B{row['blocks']} / λ={row['joint_weight']:g}{source}"


def target_text(row, target):
    prefix = f'A_P{target}_'
    if row[prefix + 'success'] is None:
        return '—'
    values = [fmt(row[prefix + 'eta_l2']), fmt(row[prefix + 'nll_reduction_nat_per_graph'], 4),
              fmt(row[prefix + 'L'], 0), fmt(row[prefix + 'comparison_steps_per_graph'], 2)]
    text = ' / '.join(values)
    if not row[prefix + 'success']:
        text += f"（未收敛，{row[prefix + 'fit_status']}）"
    return text


def paired_source(end, start):
    accuracy_pp = 100 * (end['accuracy'] - start['accuracy'])
    nll = end['classification_nll'] - start['classification_nll']
    edge = end['edge_nll_per_graph'] - start['edge_nll_per_graph']
    return f'源 Acc 变化 {accuracy_pp:+.2f} 个百分点，分类 NLL 变化 {nll:+.4f} nat/图，全候选边 NLL 变化 {edge:+.3f} nat/图'


def markdown(run, rows, best_key, simple_key, limit):
    by_id = {r['model']: r for r in rows}
    hist, wide, best, simple = (by_id[k] for k in (HISTORICAL, WIDE, best_key, simple_key))
    lines = [
        '# Mutagenicity 节点数划域 P1 单源容量与前缀块消融',
        '',
        '种子 3405 的 P1 训练集有 867 张图，验证集有 217 张图。P0、P2、P3 各取固定的 759 张无标签 A 图。'
        '源分类使用验证集的自然 argmax 和分类 NLL，CELA 在 η=ν=0 时计算。全表只使用源验证和 A。',
        '',
        '| 模型 / 宽度 / 块数 / 权重 | 源 Acc % | 距 GINE128（百分点） | 分类 NLL | 词元 NLL | 词元倍率 | 全候选边 NLL | 秒/轮 | P0 A | P2 A | P3 A |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|',
    ]
    for r in rows:
        cells = [name(r), fmt(100 * r['accuracy'], 2), f"{r['accuracy_delta_pp_vs_gine128']:+.2f}",
                 fmt(r['classification_nll'], 4), fmt(r['token_nll_per_graph']), fmt(r['token_ratio_vs_h128_b4_l1']),
                 fmt(r['edge_nll_per_graph']), fmt(r['epoch_seconds_mean'], 2),
                 *(target_text(r, t) for t in TARGETS)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    eligible = [r for r in rows if r['eligible_for_weight_selection'] is True]
    weights = '、'.join(f"{r['joint_weight']:g}" for r in eligible)
    lines += [
        '',
        '源 NLL 单位均为 nat/图。词元倍率的分母是 h128、B4、λ=1 的源词元 NLL。'
        'A 栏依次给出 η 的欧氏范数、拟合前减拟合后的未惩罚词元条件 NLL（nat/图）、词元比较图的连通分量数 L、'
        '以及每图平均可比较步数。可比较步指观测组中有至少两个可行词元的步，先在同一图的排列上取均值。'
        'GINE 仅提供源分类指标。历史汇总未提供可比较步数，空项以 — 表示。',
        '',
        f"**宽度。** 固定 B4、λ=1，从 64 加宽到 128，{paired_source(wide, hist)}。"
        f"词元 NLL 从 {hist['token_nll_per_graph']:.3f} 变为 {wide['token_nll_per_graph']:.3f} nat/图，"
        f"新模型距同宽 GINE 的 Acc 为 {wide['accuracy_delta_pp_vs_gine128']:+.2f} 个百分点。",
        '',
        f"**权重。** 在 128 维 B4 下，源词元 NLL ≤ {limit:g} × {wide['token_nll_per_graph']:.3f} nat/图的 λ 为 {weights}。"
        f"在这些配置中按 Acc 降序、分类 NLL 升序、词元 NLL 升序、λ 降序选出 λ★={best['joint_weight']:g}，"
        f"源 Acc 为 {100*best['accuracy']:.2f}%，距 GINE128 为 {best['accuracy_delta_pp_vs_gine128']:+.2f} 个百分点。"
        '选模和选权重共用这 217 张验证图。',
        '',
        f"**块数。** 固定 128 维和 λ★={best['joint_weight']:g}，由 B4 减至 B2，{paired_source(simple, best)}。"
        f"源组内词元 NLL 从 {best['token_nll_per_graph']:.3f} 变为 {simple['token_nll_per_graph']:.3f} nat/图，"
        f"源每图可比较步数从 {best['multi_token_steps_per_graph']:.2f} 变为 {simple['multi_token_steps_per_graph']:.2f}。"
        f"P0/P2/P3 的 A 每图可比较步数分别从 {triple(best, 'comparison_steps_per_graph', 2)} 变为 "
        f"{triple(simple, 'comparison_steps_per_graph', 2)}。B2 的首块使用空前缀，此时所有端点对共享同一度词元，"
        '仅剩末尾单边块可能产生多词元比较。按图累计的词元 NLL 因此受块数改变后的比较机会影响。'
        '全候选边 NLL 在两组都衡量整条实际边序列，用于比较同一预测任务。',
        '',
        f"**结构拟合。** 在 h128、λ★ 下，P0/P2/P3 的 A 条件 NLL 降幅由 B4 的 "
        f"{triple(best, 'nll_reduction_nat_per_graph', 4)} 变为 B2 的 "
        f"{triple(simple, 'nll_reduction_nat_per_graph', 4)} nat/图。A 同时用于估计 η 和计算降幅。"
        '这些数刻画各 A 上的拟合量。单种子结果只覆盖该源划分与三个 A 池，未评估目标分类。',
        '',
        '秒/轮取每个训练器 100 个 epoch 的墙钟均值，含当轮源验证，计时在保存 checkpoint 前结束。'
        f"同 λ★ 的 B4 与 B2 分别为 {best['epoch_seconds_mean']:.2f} 和 {simple['epoch_seconds_mean']:.2f} 秒/轮。"
        '并发与机器负载影响跨运行耗时。',
        '',
        '历史源和 A 点估计取自 S4a 的节点数划域、seed 3405、cela_lambda1 行。历史耗时来自同一 S2 源训练日志的逐轮 seconds。'
        f' [源汇总]({os.path.relpath(SOURCE_CSV, run)}) · [A 汇总]({os.path.relpath(A_CSV, run)}) · '
        f'[历史计时]({os.path.relpath(HISTORY, run)}) · [本轮选权重记录](selection.json) · [完整精度汇总](summary.csv)',
    ]
    return '\n'.join(lines) + '\n'


def publish(path, content):
    if path.is_file():
        if path.read_bytes() != content.encode('utf-8'):
            raise ValueError(f'Existing report differs from current receipts: {path}')
    else:
        with output_file(path) as temporary:
            temporary.write_text(content, encoding='utf-8')


def report(run):
    run = Path(run).resolve()
    plan = read_json(EXPERIMENT / 'configs/plan.json')
    decision = read_json(run / 'selection.json')
    best_key, simple_key = decision['selected_model'], decision['simplified_model']
    scanned = {f'h128_b4_l{suffix}': value for suffix, value in plan['weights'].items()}
    if best_key not in scanned or simple_key != best_key.replace('_b4_', '_b2_'):
        raise ValueError('Invalid selected models')
    rows = [historical_row(), *(current_row(run, k, 4, v) for k, v in scanned.items()),
            current_row(run, simple_key, 2, scanned[best_key]), current_row(run, GINE, None, None)]
    by_id = {r['model']: r for r in rows}
    denominator = by_id[WIDE]['token_nll_per_graph']
    limit = plan['selection']['token_ratio_max']
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError('Undefined source token NLL ratio')
    for r in rows:
        token = r['token_nll_per_graph']
        r['token_ratio_vs_h128_b4_l1'] = None if token is None else token / denominator
        r['accuracy_delta_pp_vs_gine128'] = 100 * (r['accuracy'] - by_id[GINE]['accuracy'])
        r['eligible_for_weight_selection'] = (r['token_ratio_vs_h128_b4_l1'] <= limit
                                              if r['model'] in scanned else None)
    eligible = [r for r in rows if r['eligible_for_weight_selection'] is True]
    elected = min(eligible, key=lambda r: (-r['accuracy'], r['classification_nll'],
                                           r['token_nll_per_graph'], -r['joint_weight']))
    if best_key != elected['model']:
        raise ValueError('Frozen weight choice differs from source-only selection')
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    narrative = markdown(run, rows, best_key, simple_key, limit)
    publish(run / 'summary.csv', output.getvalue())
    publish(run / 'report.md', narrative)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    report(parser.parse_args().run)
