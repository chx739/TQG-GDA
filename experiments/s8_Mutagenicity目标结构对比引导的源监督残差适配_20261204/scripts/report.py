"""Deterministic Chinese report from sealed development-evaluation results."""
from common import publish

METRICS = ('natural_acc', 'natural_ba', 'auc', 'equal_acc', 'delta_tp_vs_gine',
           'delta_tp_vs_mid', 'n_positive', 'brier', 'nll')
BASELINES = ('gine', 'wl', 'fixed_fusion', 'source_residual', 'uniform_pair', 'endpoint_brier', 'target_contrast')
CONTROLS = ('permuted_weight_pair', 'graph_kernel_brier', 'same_class_pair', 'diff_class_pair')
PAIRED_HEADER = ('范围', '配对差', '自然准确率', '平衡准确率', 'AUROC', '等量准确率')


def fmt(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def table(lines, header, rows):
    def row(items):
        return '| ' + ' | '.join(map(str, items)) + ' |'
    lines.extend([row(header), row(['---'] * len(header)), *(row(r) for r in rows), ''])


def section(lines, name):
    lines.extend(['## ' + name, ''])


def metric_rows(groups, methods):
    for label, suite in groups:
        for method in methods:
            if method in suite['methods']:
                m = suite['methods'][method]['metrics']
                yield [label, method, *(fmt(m[key]) for key in METRICS)]


def metrics_table(lines, groups, methods):
    table(lines, ('范围', '方法', *METRICS), metric_rows(groups, methods))


def paired_rows(name, suite, contrasts):
    methods = suite['methods']
    for key, fields in sorted(contrasts.items()):
        left, right = key.split('-')
        cells = []
        for metric in ('natural_acc', 'natural_ba', 'auc', 'equal_acc'):
            ci = fields[metric]['ci95']
            a = methods[left]['metrics'][metric]
            b = methods[right]['metrics'][metric]
            delta = fmt(a - b) if a is not None and b is not None else '—'
            cells.append(f'{delta} [{fmt(ci[0])}, {fmt(ci[1])}]' if ci else delta)
        yield [name, key, *cells]


def suite_order(variant):
    name, _, strength = variant.partition('/')
    return name, float(strength) if name == 'lambda_sweep' else 0.


def geometry_tables(lines, groups):
    rows, colors, health, optimization = [], [], [], []
    for name, summary in groups:
        d = summary['diagnostics']
        geo = d['geometry']
        quant = geo['q_quantiles']
        rows.append([name, *(fmt(v) for v in (
            geo['qbar'], *(quant[k] for k in ('min', 'p10', 'p50', 'p90', 'max')), geo['q_above_0_1'],
            geo['q_zero'], geo['tau2'], geo['node_tau2'], geo['median_source_d2'],
            geo['median_cross_d2'], geo['tv'], geo['ess'], geo['ess_fraction'], geo['top_10_mass'])),
            geo['degenerate_units']])
        for layer in geo['overlap']:
            colors.append([name, layer['layer'], *(fmt(layer[k]) for k in (
                'source_colors', 'target_colors', 'target_only_colors', 'target_only_node_mass',
                'target_only_graph_mean_mass'))])
        fit = d['fits']['target_contrast']
        health.append([name, *(fmt(value) for value in (
            d['n_source'], d['n_calibration'], d['pair_diff_fraction'], d['pair_diff_weight_fraction'],
            d['alpha'], d['rho'], d['d_eff'],
            d['source_residual_mean_zero'], d['source_residual_mean_fitted'], d['source_pair_loss'],
            fit['target_pair_loss'], d['theta_source_norm'], fit['theta_norm'], fit['theta_shift']))])
        for method, fitted in sorted(d['fits'].items()):
            optimization.append([name, method, f'{fitted["converged"]}/{summary["units"]}',
                                 f'{fitted["max_grad_inf_norm"]:.3e}',
                                 *(fmt(fitted[key]) for key in ('nit', 'nfev', 'obj_start', 'obj_end',
                                                               'aux_start', 'aux_end'))])
    table(lines, ('范围', 'q̄', 'min', 'p10', 'p50', 'p90', 'max', 'q > .1', 'q = 0', 'τ²', '单图 τ²',
                  '源内 D²', '跨域 D²', 'TV', 'ESS', 'ESS 比例', '前 10% 质量', '退化单元'), rows)
    table(lines, ('范围', 'WL 层', '源颜色', '目标颜色', '目标独有', '目标独有节点质量', '逐图平均质量'), colors)
    table(lines, ('范围', '平均源拟合图数', '平均源校准图数', '异类比例', '加权异类比例', 'α', 'ρ', '有效维数', '零头残差', '源头残差',
                  '源头比较损失', '适配后比较损失', '源头范数', '适配后范数', '参数变化范数'), health)
    table(lines, ('范围', '方法', '收敛数', '最大终点梯度范数', '平均迭代数', '平均求值数',
                  '总目标起点', '总目标终点', '辅助项起点', '辅助项终点'), optimization)


def findings(data):
    pool = data['pooled']['B/six']['main']
    diagnostics = pool['diagnostics']
    intervals = data['intervals']['six']['pooled']['B']
    primary = ('natural_acc', 'natural_ba', 'auc')

    def evidence(contrast):
        return ', '.join(f'{metric} {fmt(ci[0])} 至 {fmt(ci[1])}' if ci else f'{metric} 缺失'
                         for metric in primary
                         for ci in (intervals[contrast][metric]['ci95'],))

    def supported(contrast):
        return all(intervals[contrast][key]['ci95'] is not None
                   and intervals[contrast][key]['ci95'][0] > 0 for key in primary)

    def excludes_gain(contrast):
        return all(intervals[contrast][key]['ci95'] is not None
                   and intervals[contrast][key]['ci95'][1] <= 0 for key in primary)

    target = 'target_contrast-'
    qbar = diagnostics['geometry']['qbar']
    tv = diagnostics['geometry']['tv']
    shift = diagnostics['fits']['target_contrast']['theta_shift']
    source_gain = supported('source_residual-fixed_fusion')
    required = ['fixed_fusion', 'source_residual', 'uniform_pair', 'endpoint_brier',
                'permuted_weight_pair', 'graph_kernel_brier']
    no_extra = excludes_gain(target + 'source_residual')
    source_message = (
        '源读出有改善，目标对比的区间上界均不为正。'
        if source_gain and no_extra else
        '源读出有改善，目标对比的增量仍有不确定性。'
        if source_gain and not supported(target + 'source_residual') else
        '依据所列区间分别判断源读出与目标对比的增量。')
    yield ('仅源监督残差获得全部收益', evidence('source_residual-fixed_fusion') + ' / ' +
           evidence(target + 'source_residual'), source_message)
    for control, condition, conclusion in (
            ('uniform_pair', '与同质量均匀比较相当', '目标结构选择的附加收益仍待建立'),
            ('endpoint_brier', '与端点 Brier 相当', '成对耦合的附加收益仍待建立')):
        contrast = target + control
        if supported(contrast):
            verdict = '三项主指标的区间下界均为正，支持目标对比存在额外收益。'
        elif excludes_gain(contrast):
            verdict = f'{conclusion}，三项主指标的区间上界均不为正。'
        else:
            verdict = f'{conclusion}，区间可支持的范围见左列。'
        yield condition, evidence(contrast), verdict
    yield ('结构支持低且模型变化小', f'q̄={fmt(qbar)}，平均参数变化范数={fmt(shift, 8)}',
           '结构比较质量为零，源读出保持一致。' if qbar == 0 and shift == 0
           else '结合各方向衰减分布和参数位移判断支持情况。')
    yield ('权重近似均匀且辅助项有效',
           f'TV={fmt(tv, 8)}，' + evidence('uniform_pair-source_residual'),
           '权重在数值精度内均匀，均匀比较的三项主指标区间下界为正。'
           if tv is not None and tv <= 1e-12 and supported('uniform_pair-source_residual')
           else '结合 TV 与均匀比较增益判断普通比较正则的作用。')
    positive = [m for m in required if supported(target + m)]
    yield ('稳定超过配套对照与强固定融合',
           f'三项主指标区间下界均为正的对照 {len(positive)}/{len(required)}' +
           ('（' + '、'.join(positive) + '）' if positive else ''),
           '开发评价支持目标局部结构比较有效重新分配源监督。' if len(positive) == len(required)
           else '开发评价尚未建立超越全部配套对照的稳定收益。')


def render(summary, aggregate):
    if summary['frozen_sha256'] != aggregate['frozen_sha256'] or len(summary['units']) != aggregate['unit_count']:
        raise ValueError('Report inputs refer to different freezes')
    data = aggregate
    lines = ['# S8 Mutagenicity 目标结构对比引导的源监督残差适配', '',
             f'全局封存 SHA-256 {data["frozen_sha256"]}', '',
             f'共 {data["unit_count"]} 个基础单元。历史 S2 H 与 S3 eval 均为开发评价集。'
             'Track B 使用独立源校准并在同方向五种子间共享几何。'
             'Track A 逐种子复用 S2 冻结源折及其实际样本数，源选模折为非独立参考。',
             '', '主指标与辅助指标按单元等权平均。Brier 与 NLL 使用模型 logit，固定融合使用源校准后的 logit。',
             '等量指标以同单元 GINE 的自然阳性数为预算。翻转数按图×种子位置计数。',
             '`wl` 自然准确率采用原生 `log-odds > 0` 截点。S7 的 WL 候选行采用参考预算截点。'
             '等预算排序和分数与 S7 逐图一致。', '']
    scopes = {**data['groups'], **data['pooled']}
    main = {k: v['main'] for k, v in sorted(scopes.items())}
    duplicate_s3 = {f'{track}/node/S3' for track in data['tracks'] if f'{track}/S3' in data['pooled']}
    unique_scopes = [key for key in main if key not in duplicate_s3]
    section(lines, 'Track B 六方向主结果')
    six = [(key, suite) for key, suite in main.items() if key.startswith('B/') and not key.endswith('/S3')]
    metrics_table(lines, six, BASELINES)
    section(lines, '跨种子同步图簇配对 95% 区间')
    lines.extend(['同一图在所属方向、所有种子与所有方法中共享重抽样计数。'
                  '区间以方法减对照计算，先按种子平均，再按方向平均。'
                  '缺少任一类别的重抽样在 BA 与 AUROC 区间中按未定义处理。', ''])
    for family in ('six', 'S3'):
        if family in data['intervals']:
            result = data['intervals'][family]
            lines.extend([f'### {family} 开发评价', '',
                          f'{result["resamples"]} 次重抽样，{result["unique_graphs"]} 张唯一图。', ''])
            by_scope = {**result['groups'], **{f'{track}/{family}': rows for track, rows in result['pooled'].items()}}
            table(lines, PAIRED_HEADER,
                  (row for key, contrasts in sorted(by_scope.items())
                   for row in paired_rows(key, main[key], contrasts)))
    section(lines, '结构几何与源模型诊断')
    geometry_tables(lines, [(key, main[key]) for key in unique_scopes])
    section(lines, '附加机制对照')
    metrics_table(lines, [(key, main[key]) for key in unique_scopes], CONTROLS)
    section(lines, '预登记敏感性')
    sensitivity_intervals = data['intervals'].get('sensitivity', {})
    for name in ('rep_256', 'full_A_ref', 'B_unseen_source', 'lambda_sweep'):
        lines.extend([f'### {name}', ''])
        blocks = [(key if variant == name else f'{key} λ={variant.split("/")[1]}', scopes[key][variant])
                  for key in unique_scopes for variant in sorted(scopes[key], key=suite_order)
                  if variant == name or variant.startswith(name + '/')]
        methods = ('fixed_fusion', 'source_residual', 'uniform_pair', 'endpoint_brier', 'target_contrast')
        metrics_table(lines, blocks, methods)
        if name in sensitivity_intervals:
            lines.extend(['Track B 六方向汇总配对 95% 区间', ''])
            contrasts = sensitivity_intervals[name]['pooled']['B']
            table(lines, PAIRED_HEADER, paired_rows('B/six', scopes['B/six'][name], contrasts))
        if name == 'B_unseen_source' and blocks:
            table(lines, ('范围', '配置', '零头残差', '源头残差', 'q̄', 'α', 'ρ', '参数变化范数'),
                  ([key, label, *(fmt(value) for value in (
                      d['source_residual_mean_zero'], d['source_residual_mean_fitted'], d['geometry']['qbar'],
                      d['alpha'], d['rho'], d['fits']['target_contrast']['theta_shift']))]
                   for key, suite in blocks
                   for label, d in (('主配置', main[key]['diagnostics']), ('未见源配置', suite['diagnostics']))))
    section(lines, 'Track A 副轨')
    metrics_table(lines, [(k, v) for k, v in main.items() if k.startswith('A/') and not k.endswith('/S3')], BASELINES)
    section(lines, 'S3 开发评价')
    metrics_table(lines, [(k, v) for k, v in main.items() if k.endswith('/S3') and len(k.split('/')) == 2], BASELINES)
    section(lines, '自然预测翻转审计')
    table(lines, ('范围', '配置', '方法', '基准', '翻转', '纠正', '误改', '净纠正'),
          ([scope, name, method, baseline, audit['flips'], audit['corrected'], audit['harmed'], audit['net_corrected']]
           for scope in unique_scopes for name in sorted(scopes[scope], key=suite_order)
           for method, item in sorted(scopes[scope][name]['methods'].items())
           for baseline, audit in sorted(item['flips'].items())))
    section(lines, '研究判定（方法设计 §11.5）')
    lines.extend(['依据 Track B 六方向的配对区间及结构诊断。稳定增益要求三项主指标的 95% 区间下界均为正。', ''])
    if 'B/six' in data['pooled']:
        table(lines, ('判据', '观察', '研究判断'), findings(data))
    return '\n'.join(lines) + '\n'


def save_report(folder, summary, aggregate):
    publish(folder / 'REPORT.md', render(summary, aggregate).encode())
