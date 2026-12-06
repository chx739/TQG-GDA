"""Deterministic aggregate and Chinese report, with oracle results kept separate."""
from collections import defaultdict

import numpy as np

from s8b_measure import PRIMARY
from s8b_oracle import ORACLE_LABEL
from s8b_pairs import sharpness_specs
from report import fmt, section, table

SCORES = (*PRIMARY, 'brier', 'nll')


def _numeric_tree_mean(items):
    first = items[0]
    if isinstance(first, dict):
        if any(set(row) != set(first) for row in items):
            raise ValueError('Aggregate inputs have different schemas')
        return {key: _numeric_tree_mean([row[key] for row in items]) for key in first}
    valid = [v for v in items if v is not None]
    return float(np.mean(valid)) if valid else None


def _overview(row):
    blind, scored, oracle = (row[key] for key in ('blind', 'scored', 'diagnostic_oracle'))
    sharpness = {}
    for kernel, masses in blind['sharpness'].items():
        sharpness[kernel] = {}
        for mass, info in masses.items():
            methods = {name: dict(**scored['sharpness'][kernel][mass][name], theta_shift=fit['theta_shift'],
                                  cos_dt_du=fit['cos_dt_du'], converged=float(fit['optimizer']['converged']))
                       for name, fit in info['methods'].items()}
            sharpness[kernel][mass] = {**info, 'methods': methods}
    pairs = oracle['pairs']
    return dict(anchors=scored['anchors'], domains=scored['domains'], complementarity=scored['complementarity'],
                block_drift=blind['block_drift'], alignment=scored['alignment'], sharpness=sharpness,
                pooling={name: dict(**value, drift=blind['pooling'][name]['drift'])
                         for name, value in scored['pooling'].items()},
                oracle={
                    'subspaces': {name: {rho: fit['metrics'] for rho, fit in trials.items()}
                                  for name, trials in oracle['subspaces']['cv'].items()},
                    'theta_hstar': {key: oracle['subspaces']['full'][key] for key in (
                        'mean_norm_share', 'max_norm_share', 'corr_log_v', 'corr_gine', 'corr_wl')},
                    'pooling': {name: {rho: fit['metrics'] for rho, fit in trials.items()}
                                for name, trials in oracle['pooling'].items()},
                    'pair_alignment': pairs['alignment'], 'helpful_pair_fraction': pairs['helpful_pair_fraction'],
                    'vstar_norm': pairs['vstar_norm'],
                    'oracle_weights': {name: {k: v for k, v in fit.items() if k in (
                        'metrics', 'vs_fixed_fusion', 'vs_source_residual', 'vs_uniform_pair',
                        'mass', 'theta_shift', 'cos_dt_vstar')}
                        for name, fit in pairs['reweighted'].items()},
                })


def aggregate(rows):
    by_direction = defaultdict(list)
    for item in rows:
        unit = item['unit']
        overview = _overview(item)
        by_direction[f'{unit["split"]}/{unit["case"]}'].append(overview)
    directions = {key: _numeric_tree_mean(val) for key, val in sorted(by_direction.items())}
    return dict(unit_count=len(rows), directions=directions, pooled=_numeric_tree_mean(list(directions.values())))


def _display(score, keys=PRIMARY):
    return [fmt(score[key]) for key in keys]


def _best(trials):
    available = [key for key, value in trials.items() if value['auc'] is not None]
    return max(available, key=lambda key: (trials[key]['auc'], float(key))) if available else None


def oracle_cv_table(lines, scopes, attr, names, rho_grid):
    rows = []
    for scope, overview in scopes:
        for name in names:
            trials = overview['oracle'][attr][name]
            best = _best(trials)
            for rho in rho_grid:
                key = f'{rho:g}'
                rows.append([scope, name, f'{key} ★' if key == best else key, *_display(trials[key], SCORES)])
    table(lines, ('范围', '配置', 'ρ', *SCORES), rows)


def _diagnostic_summary(scopes):
    for scope, result in scopes:
        fixed = result['anchors']['fixed_fusion']
        subspaces = result['oracle']['subspaces']
        names = ('bias_only', 'size_affine', 'pool_4scalars', 'full_128_nobias')
        recovery = {name: subspaces[name][_best(subspaces[name])] for name in names}
        subtext = '，'.join(f'{name} ΔAcc {fmt(recovery[name]["natural_acc"] - fixed["natural_acc"])}'
                            f' / ΔAUC {fmt(recovery[name]["auc"] - fixed["auc"])}' for name in names)

        align_mode = max(((name, pair['wl_fusion']['auc']) for name, pair in result['alignment'].items()),
                         key=lambda item: item[1])
        pool_mode = max(((name, row['scores']['wl_fusion']['auc']) for name, row in result['pooling'].items()),
                        key=lambda item: item[1])
        evidence = (f'对齐 {align_mode[0]} ΔAUC {fmt(align_mode[1] - fixed["auc"])}，'
                    f'源池化 {pool_mode[0]} ΔAUC {fmt(pool_mode[1] - fixed["auc"])}')

        sharp = result['sharpness']
        align = result['oracle']['pair_alignment']
        best_name = max(sharp, key=lambda name: sharp[name]['matched_mass']['methods']
                        ['target_contrast']['vs_source_residual']['auc'])
        best = sharp[best_name]['matched_mass']['methods']['target_contrast']['vs_source_residual']['auc']
        gradient = align[best_name]['matched_mass']
        cv = result['oracle']['oracle_weights']['w_oracle_cv']['vs_source_residual']['auc']
        matched = result['oracle']['oracle_weights']['w_oracle_matched']['vs_source_residual']['auc']
        strong = result['oracle']['oracle_weights']['w_oracle_strong']['vs_source_residual']['auc']
        positive = lambda value: value is not None and value > 0.
        if (best_name != 'gamma_1' and positive(best) and positive(gradient['spearman'])
                and positive(gradient['cos_dt_vstar'])):
            implication = '等质量锐化的收益、排序相关和方向余弦均为正，支持优先复核核锐度'
        elif positive(cv) and not all(map(positive, (best, gradient['spearman'], gradient['cos_dt_vstar']))):
            implication = '折外全知赋权有收益，优先复核 WL 描述符及邻域匹配'
        elif not any(map(positive, (cv, matched, strong))):
            implication = '当前全知加权构造未显示 AUROC 增益，优先复核可用源图对与表示'
        else:
            implication = '各诊断信号混合，需结合方向结果与准确率核对'
        evidence_pair = (f'{best_name} ΔAUC {fmt(best)}，Spearman {fmt(gradient["spearman"])}，'
                         f'折外全知 ΔAUC {fmt(cv)}')
        yield [scope, subtext, evidence, evidence_pair, implication]


def render(results, plan):
    scopes = [('六方向汇总', results['pooled']), *sorted(results['directions'].items())]
    lines = ['# S8b Mutagenicity 线性上限解剖与核锐度反事实诊断', '',
             f'复用 S8 冻结摘要 `{results["s8_sha256"]}`。S8b 盲封存摘要 `{results["blind_sha256"]}`。', '',
             f'{results["unit_count"]} 个 Track B 开发评价单元。H 标签仅在盲封存后用于评分或明确标记的机制诊断。',
             '同方向按种子等权汇总，六方向等权汇总。等量准确率使用冻结 GINE 自然阳性数。',
             'WL 的自然阳性使用原始 log-odds > 0。', '']
    section(lines, '盲探针与冻结基线的开发评价')
    lines.extend(['特征对齐使用源图和无标签 A。池化读出只用源标签，核反事实只用源标签和 A 的结构。',
                  '本节的 H 指标来自对已封存预测的评分。', '', '### 模块 1A 四块分布漂移', ''])
    block_keys = ('mean_shift', 'std_ratio', 'contribution_shift', 'contribution_std_ratio')
    table(lines, ('范围', '块', '标准化均值漂移', '标准差比', 'log-odds 贡献偏移', '贡献标准差比'),
          ([scope, block, *_display(value, block_keys)]
           for scope, result in scopes for block, value in sorted(result['block_drift'].items())))
    lines.extend(['### 模块 1C 无标签协变量对齐', ''])
    table(lines, ('范围', '变换', '模式', *PRIMARY),
          ([scope, method, mode, *_display(score)]
           for scope, result in scopes for method, by_mode in sorted(result['alignment'].items())
           for mode, score in sorted(by_mode.items())))
    lines.extend(['### 模块 2A 源监督池化读出', ''])
    table(lines, ('范围', '池化', '模式', '平均所选 ρ', '均值漂移', '方差比', *PRIMARY),
          ([scope, pool, mode, fmt(row['rho']), fmt(row['drift']['mean_shift']),
            fmt(row['drift']['variance_ratio']), *_display(score)]
           for scope, result in scopes for pool in plan['pooling'] for row in (result['pooling'][pool],)
           for mode, score in sorted(row['scores'].items())))
    lines.extend(['### 模块 3A 核锐度反事实', '',
                  '支持衰减 q̄ 随软核温度变化。实际权重质量使用表中的 mass。'
                  '列 ESS 与汇总 ESS 均除以源图对数。'
                  '余弦以冻结 S8 均匀图对更新为参照。', ''])
    geo = ('qbar', 'mass', 'col_ess_fraction', 'tv', 'ess_fraction', 'top_10_mass', 'pair_diff_weight_fraction')
    table(lines, ('范围', '核', '质量口径', 'q̄', 'mass', '列 ESS 比例', 'TV',
                  '汇总 ESS 比例', '前 10% 质量', '异类质量比例'),
          ([scope, name, mass, *_display(result['sharpness'][name][mass], geo)]
           for scope, result in scopes for name, _, _ in sharpness_specs(plan) for mass in plan['pair']['mass']))
    table(lines, ('范围', '核', '质量口径', '方法', '参数位移', '与均匀更新余弦',
                  *PRIMARY, 'ΔAcc 源', 'ΔAUC 源', 'ΔAcc 均匀', 'ΔAUC 均匀'),
          ([scope, name, mass, method, fmt(row['theta_shift']), fmt(row['cos_dt_du']),
            *_display(row['metrics']), *_display(row['vs_source_residual'], ('natural_acc', 'auc')),
            *_display(row['vs_uniform_pair'], ('natural_acc', 'auc'))]
           for scope, result in scopes for name, _, _ in sharpness_specs(plan) for mass in plan['pair']['mass']
           for method in plan['pair']['controls'] for row in (result['sharpness'][name][mass]['methods'][method],)))
    lines.extend(['### 模块 4 图规模、标签关联与基线互补性', ''])
    fields = ('mean_v', 'median_v', 'mean_e', 'median_e', 'positive_rate', 'log_v_corr', 'log_e_corr')
    table(lines, ('范围', '数据角色', '节点均值', '节点中位数', '边均值', '边中位数', '阳性率', 'log V 相关',
                  'log(E+1) 相关'),
          ([scope, f'{scope.split("/")[-1]} {role}' if role in ('A', 'H') and '/' in scope else role,
            *(fmt(values.get(key)) for key in fields)]
           for scope, result in scopes for role, values in sorted(result['domains'].items())))
    table(lines, ('范围', '方法', '自然准确率', 'AUROC', '预测阳性比例'),
          ([scope, method, fmt(values['natural_acc']), fmt(values['auc']), fmt(values['positive_fraction'])]
           for scope, result in scopes for method in ('gine', 'wl', 'fixed_fusion')
           for values in (result['anchors'][method],)))
    table(lines, ('范围', '融合对照', 'ΔAcc', 'ΔAUC', '仅融合正确数', '仅对照正确数', '任一正确率'),
          ([scope, name, *_display(vals['metrics_delta'], ('natural_acc', 'auc')),
            fmt(vals['fixed_only_correct']), fmt(vals['baseline_only_correct']), fmt(vals['either_correct'])]
           for scope, result in scopes for name, vals in sorted(result['complementarity'].items())))

    section(lines, f'{ORACLE_LABEL} 目标标签机制诊断')
    lines.extend(['**本节使用目标 H 标签拟合方向或权重，仅供机制诊断。严禁作为无监督域适配结果引用。**',
                  '线性探针采用五折分层折外预测。★ 标记当前范围按 AUROC 最高的 ρ，平分时选较大 ρ。',
                  '全 H 图对权重在同批 H 评分。CV 图对权重以四折标签构造，在留出折评估。', '',
                  '### 模块 1B 线性残差子空间', ''])
    oracle_cv_table(lines, scopes, 'subspaces', plan['oracle']['subspaces'], plan['oracle']['rho'])
    hstar = ('mean_norm_share', 'max_norm_share', 'corr_log_v', 'corr_gine', 'corr_wl')
    table(lines, ('范围', 'mean 范数占比', 'max 范数占比', '修正与 log V 相关', '修正与 GINE 相关',
                  '修正与 WL 相关'),
          ([scope, *_display(result['oracle']['theta_hstar'], hstar)] for scope, result in scopes))
    lines.extend(['### 模块 2B 冻结池化的目标线性上限', ''])
    oracle_cv_table(lines, scopes, 'pooling', plan['pooling'], plan['oracle']['rho'])
    lines.extend(['### 模块 3B 目标有益度、更新方向与全知重加权', ''])
    pair_diag = ('cos_dt_vstar', 'pearson', 'spearman', 'helpful_weight_mass')
    table(lines, ('范围', '核', '质量口径', '有益图对占比', '与目标方向余弦', 'Pearson', 'Spearman', '有益权重占比'),
          ([scope, name, mass, fmt(result['oracle']['helpful_pair_fraction']), *_display(row, pair_diag)]
           for scope, result in scopes for name, _, _ in sharpness_specs(plan) for mass in plan['pair']['mass']
           for row in (result['oracle']['pair_alignment'][name][mass],)))
    table(lines, ('范围', '全知加权', *PRIMARY, 'ΔAcc 源', 'ΔAUC 源', '与全 H 方向余弦'),
          ([scope, name, *_display(fit['metrics']), *_display(fit['vs_source_residual'], ('natural_acc', 'auc')),
            fmt(fit.get('cos_dt_vstar'))]
           for scope, result in scopes for name, fit in sorted(result['oracle']['oracle_weights'].items())))
    lines.extend(['### 面向 S9 的自动诊断总结', '',
                  '本表依据开发集点估计归纳，折外全知赋权的结果只约束当前有益度构造。子空间和对齐增益以固定融合为参照。', ''])
    table(lines, ('范围', '子空间恢复', '盲探针', '核与全知折外证据', 'S9 诊断重点'), _diagnostic_summary(scopes))
    return '\n'.join(lines) + '\n'
