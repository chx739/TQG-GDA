"""Deterministic Chinese report with clearly identified oracle-only sections."""
from s8c_eval import METRICS, ORACLE, RANKING

BASELINES = ('gine_raw', 'wl_raw', 'fixed_fusion_rank', 'fixed_fusion_cal')


def _best(suite, key='roc_auc'):
    return suite['trials'][suite['best'][key]]['metrics'] if suite['best'][key] is not None else dict.fromkeys(METRICS)


def summarize(summary, cross, plan):
    models = {}
    for name, details in summary['models'].items():
        blind = summary['blind']['models'][name]
        oracle = {}
        for role, item in details['oracle'].items():
            oracle[role] = dict(label=ORACLE, kept_count=len(item['kept_columns']),
                rows={key: {space: dict(best=suite['best'], trials={
                    rho: dict(metrics=fit['metrics'], converged=sum(v['converged'] for v in fit['fits']),
                              n_folds=len(fit['fits'])) for rho, fit in suite['trials'].items()},
                    **({'drift': suite['drift']} if 'drift' in suite else {}))
                    for space, suite in item[key].items()} for key in ('subspaces','pooling')},
                full_h={rho: {k: v for k, v in vector.items() if k not in ('theta','bias')}
                        for rho, vector in item['full_h'].items()})
        models[name] = dict(scores=details['scores'], oracle=oracle, physical=details['physical'],
                            size_correlations=details['size_correlations'], quintiles=details['quintiles'],
                            oracle_quintiles=details['oracle_quintiles'],
                            blind={role: {k: v for k, v in info.items() if k != 'methods'}
                                   for role, info in blind['rows'].items()},
                            pooling={pool: dict(drift=info['drift'], selected=info['selected'],
                                               converged=sum(t['optimizer']['converged'] for t in info['trials']),
                                               trials=len(info['trials']))
                                     for pool, info in blind['pooling'].items()},
                            calibration=blind['base_calibration'], replay=blind['replay'])
    s8b_fixed = cross['anchors']['fixed_fusion']['auc']
    s8b_oracle = cross['oracle']
    cross_trials = s8b_oracle['subspaces']['full_128_nobias']
    shared_grid = sorted(set(map(float, cross_trials)).intersection(plan['rho']))
    best_b = max(row['auc'] for rho,row in cross_trials.items() if float(rho) in shared_grid)
    b_align = max(cross['alignment'][name]['wl_fusion']['auc'] for name in cross['alignment'] if name != 'gine_raw')
    b_pool = max(pool['scores']['wl_fusion']['auc'] for pool in cross['pooling'].values())
    s8b = dict(frozen_aggregate_sha256=plan['s8b_aggregate_sha256'], fusion_auc=s8b_fixed,
               full_linear_cv_delta=best_b - s8b_fixed, best_blind_alignment_delta=b_align - s8b_fixed,
               best_source_pool_delta=b_pool - s8b_fixed,
               oracle_rho_grid=shared_grid,
               oracle_weight_cv_delta=s8b_oracle['oracle_weights']['w_oracle_cv']['vs_source_residual']['auc'])
    return dict(schema=1, blind_sha256=summary['blind_sha256'], independent_test=False, diagnostic_only=True,
                s6=summary['s6'], source_prior=summary['blind']['source_prior'],
                wl=summary['blind']['wl_receipt'], models=models, s8b=s8b)


def fmt(value):
    if isinstance(value, float):
        return f'{value:.5f}'
    return '—' if value is None else str(value)


def table(lines, headings, rows, *, oracle_title=None):
    if oracle_title is not None:
        lines.extend([f'**{ORACLE} {oracle_title}**', ''])

    def line(values):
        return '| ' + ' | '.join(map(fmt, values)) + ' |'

    lines.extend([line(headings), line(['---']*len(headings)), *(line(row) for row in rows), ''])


def values(row, keys=METRICS):
    return [row[k] for k in keys]


def _fitness(rows, name, ref):
    v = _best(rows[name])
    return [v[key] - ref[key] if v[key] is not None else None for key in ('roc_auc','average_precision')]


def diagnostics(result, common_grid):
    def positive(delta):
        return delta is not None and delta > 0

    for model, item in result['models'].items():
        for role in ('H0_H','H3_H'):
            scores = item['scores'][role]['metrics']
            ref = scores['fixed_fusion_cal']
            spaces = item['oracle'][role]['rows']['subspaces']
            offset, zero, full = tuple(_fitness(spaces, name, ref) for name in (
                'full_256_nobias','full_256_from_zero','full_512_from_zero'))
            scale_gain = _fitness(spaces, 'size_affine_base', ref)
            best_align = max((key for key in scores if key.endswith('_wl_fusion') and key != 'gine_raw_wl_fusion'),
                             key=lambda key: scores[key]['roc_auc'])
            align = scores[best_align]['roc_auc'] - ref['roc_auc']
            best_pool = max((k for k in scores if k.startswith('pool_') and k.endswith('_auc_fusion')),
                            key=lambda k: scores[k]['roc_auc'])
            pool = scores[best_pool]['roc_auc'] - ref['roc_auc']
            best_pool_nll = max((k for k in scores if k.startswith('pool_') and k.endswith('_nll_fusion')),
                                key=lambda k: scores[k]['roc_auc'])
            pool_nll = scores[best_pool_nll]['roc_auc'] - ref['roc_auc']
            em = item['blind'][role]['em']['fusion_em']['pi_target']
            prior = item['physical'][role]['positive_rate']
            ood = result['wl']['support'][role.replace('_H','_A')]['3']['unseen_l2_energy_fraction_mean']
            trials = spaces['full_256_nobias']['trials']
            candidates = [v['metrics']['roc_auc'] - ref['roc_auc'] for rho,v in trials.items()
                          if float(rho) in common_grid and v['converged'] == v['n_folds']]
            if positive(offset[0]) and positive(offset[1]):
                interpretation = '残差折外读出显示可恢复的排序空间'
            elif positive(zero[0]) or positive(full[0]):
                interpretation = '纯特征读出提示可恢复信息，融合残差增益有限'
            elif offset[0] is None:
                interpretation = '残差网格缺少完全收敛的五折结果'
            else:
                interpretation = '本次线性探针增益有限，仍需验证表示信息量'
            yield dict(model=model, role=role, residual_auc=offset[0], residual_ap=offset[1],
                       last_auc=zero[0], full_auc=full[0], size_auc=scale_gain[0],
                       best_align=best_align, align_auc=align, best_pool=best_pool, pool_auc=pool,
                       estimated_prior=em, actual_prior=prior, prior_error=abs(em-prior),
                       unseen_energy=ood, finding=interpretation, fixed_auc=ref['roc_auc'], pool_nll_auc=pool_nll,
                       common_delta=max(candidates, default=None))


def pool_diagnoses(result):
    for model,row in sorted(result['models'].items()):
        for role,item in sorted(row['oracle'].items()):
            metrics = row['scores'][role]['metrics']
            suites = item['rows']['pooling']
            block = row['blind'][role]['block_drift']['L1_max']
            for name, baseline in (('mean','max'),('q90','max'),('mean_q90','mean_max')):
                base_oracle = _best(suites[baseline])['roc_auc']
                delta = (metrics[f'pool_{name}_auc_single']['roc_auc']
                         - metrics[f'pool_{baseline}_auc_single']['roc_auc'])
                upper = _best(suites[name])['roc_auc']
                cv_delta = upper - base_oracle if upper is not None and base_oracle is not None else None
                if delta > 0 and cv_delta is not None and cv_delta > 0:
                    finding = '源迁移和折外读出均支持替换 max'
                elif delta > 0:
                    finding = '源迁移支持替换 max，折外上限未同向确认'
                else:
                    finding = '源迁移未显示优于 max 的排序收益'
                yield [model,role,f'{name} − {baseline}',delta,cv_delta,block['mean_shift'],
                       block['contribution_shift'],block['corr_target_log_v'],finding]


def render(result, plan):
    lines = [
        '# S8c ogbg-molhiv 线性上限解剖与跨规模退化诊断', '',
        f'盲封存摘要 {result["blind_sha256"]}。S6 资产为种子 3405 的冻结 A/B 运行。',
        'H0 和 H3 留出池用于开发评价。H1 val 同时承担 S6 选模和基础融合及 Platt 校准。',
        f'源先验为 {fmt(result["source_prior"])}。参考池依次为 train、H0_A、H3_A。经验秩和等源率阈值均来自对应参考池。',
        '概率指标以 log-odds 为输入。原生预测以零截点判正。未校准秩与 SVM 间隔仅报告排序和参考阈值指标。',
        '比例和指标按小数呈现。q90 使用 NumPy 线性插值，节点整倍复制跨越插值位置时可改变分位数。'
        'CORAL 使用 ddof=1 的协方差加正则项再进行变换。', '',
        '## 严格无标签探针与源监督迁移', '',
        '### 模块 0 冻结基线与融合', '',
    ]
    table(lines, ('骨干','角色','方法',*METRICS),
          ([model, role, method, *values(score)]
           for model, row in sorted(result['models'].items()) for role, item in sorted(row['scores'].items())
           for method in BASELINES for score in (item['metrics'][method],)))
    table(lines, ('骨干','角色','参照','ΔROC-AUC','ΔAP','ΔPR-AUC','改善对数','恶化对数','净排序信用'),
          ([model, role, method, *values(v['delta'], RANKING), v['pair_change']['improved_pair_count'],
            v['pair_change']['worsened_pair_count'], v['pair_change']['net_credit']]
           for model, row in sorted(result['models'].items()) for role, item in sorted(row['scores'].items())
           for method, v in sorted(item['comparison'].items())))
    table(lines, ('骨干','备案角色','统计池','Spearman','Pearson 秩相关','前 5% Jaccard'),
          ([model, role, label, v['spearman'], v['rank_pearson'], v['top5_jaccard']]
           for model, row in sorted(result['models'].items()) for role, item in sorted(row['scores'].items())
           for label, v in (('参考', row['blind'][role]['complement_reference']), ('评分', item['complement_scored']))))
    lines.extend(['### 模块 1A 四块漂移', ''])
    fields = ('dimensions','mean_shift','std_ratio','contribution_shift','contribution_std_ratio',
              'corr_source_log_v','corr_target_log_v')
    table(lines, ('骨干','方向','池化块', *fields),
          ([model, role, block, *values(v, fields)]
           for model,row in sorted(result['models'].items()) for role,item in sorted(row['blind'].items())
           for block,v in sorted(item.get('block_drift', {}).items())))
    lines.extend(['### 模块 1C 无标签对齐与 SLD-EM', ''])
    table(lines, ('骨干','方向','方法',*METRICS),
          ([model, role, method, *values(v)]
           for model,row in sorted(result['models'].items()) for role,item in sorted(row['scores'].items())
           for method,v in sorted(item['metrics'].items()) if method not in BASELINES and not method.startswith('pool_')))
    table(lines, ('骨干','方向','先验探针','估计阳性率','log-odds 位移','迭代步数','触及边界','真实 H 阳性率','绝对误差'),
          ([model,role,method,v['pi_target'],v['delta'],v['iterations'],v['boundary'],row['physical'][role]['positive_rate'],
            abs(v['pi_target']-row['physical'][role]['positive_rate'])]
           for model,row in sorted(result['models'].items()) for role,item in sorted(row['blind'].items())
           for method,v in sorted(item.get('em',{}).items())))
    lines.extend(['### 模块 2A 源监督池化迁移', ''])
    table(lines, ('骨干','备案角色','池化','源选参','ρ','收敛试验数','模式',*METRICS),
          ([model,role,pool,selection,row['pooling'][pool]['selected'][selection],
            f'{row["pooling"][pool]["converged"]}/{row["pooling"][pool]["trials"]}',mode,
            *values(item['metrics'][f'pool_{pool}_{selection}_{mode}'])]
           for model,row in sorted(result['models'].items()) for role,item in sorted(row['scores'].items())
           for pool in plan['pooling'] for selection in ('auc','nll') for mode in ('single','fusion')))
    dfields = ('mean_shift','std_ratio','pc1_source_log_v','pc1_target_log_v',
               'norm_source_log_v','norm_target_log_v')
    table(lines, ('骨干','无标签目标','池化',*dfields),
          ([model, role, pool, *values(d, dfields)] for model,row in sorted(result['models'].items())
           for pool,info in sorted(row['pooling'].items()) for role,d in sorted(info['drift'].items())))
    lines.extend(['### 模块 3A WL 支持度与节点嵌入', ''])
    fields = ('unseen_token_fraction','unseen_l2_energy_fraction_mean','unseen_l2_energy_fraction_median',
              'seen_unique_colors_per_graph','unseen_unique_colors_per_graph')
    table(lines, ('角色','WL 高度',*fields),
          ([r,level,*values(d,fields)] for r,levels in sorted(result['wl']['support'].items())
           for level,d in sorted(levels.items())))
    table(lines, ('骨干','方向','节点均值漂移范数','协方差迹比'),
          ([model,role,d['mean_shift'],d['trace_ratio']] for model,row in sorted(result['models'].items())
           for role,item in sorted(row['blind'].items()) for d in (item.get('node_embedding_drift'),) if d))
    lines.extend(['### 模块 3B 规模、物理分布与冻结基线五分位评分', ''])
    stats = ('mean','median','min','max')
    physical = next(iter(result['models'].values()))['physical']
    table(lines, ('角色','n',*(f'节点 {k}' for k in stats),*(f'边 {k}' for k in stats),
                  '阳性率','log V 与 Y','log(E+1) 与 Y'),
          ([r,d['n'],*values(d['nodes'],stats),*values(d['edges'],stats),d.get('positive_rate'),
            d.get('log_v_corr'),d.get('log_e_corr')] for r,d in sorted(physical.items())))
    table(lines, ('骨干','角色','方法','分数与 log V'),
          ([model,role,method,corr] for model,row in sorted(result['models'].items())
           for role,scores in sorted(row['size_correlations'].items()) for method,corr in sorted(scores.items())))
    q_head = ('骨干','方向','五分位','n','阳性数','阳性率','最少节点','最多节点','方法','ROC-AUC','AP')

    def q_rows(key):
        return ([model,role,q['name'],q['n'],q['positives'],q['rate'],q['min_v'],q['max_v'],method,
                 v['roc_auc'],v['average_precision']]
                for model,row in sorted(result['models'].items()) for role,qs in sorted(row[key].items())
                for q in qs for method,v in sorted(q['metrics'].items()))

    table(lines,q_head,q_rows('quintiles'))
    lines.extend([f'## {ORACLE} 有标签上限解剖', '',
                  '**本章使用 H 标签拟合读出，只作机制诊断。**',
                  '五折按类别分层。每折以对应 A 的预测计算等源率阈值，再对留出折评分。'
                  '折外拼接后计算排序指标。各折拟合的偏置可改变跨折排序。',
                  '★ 标记折外 ROC-AUC 最高的 ρ。另列 AP 和 NLL 的最优 ρ。只有全部折收敛的拟合可参与选参。', ''])
    for label, key in (('模块 1B 线性子空间', 'subspaces'),('模块 2B 池化线性上限', 'pooling')):
        lines.extend([f'### {ORACLE} {label}', ''])
        table(lines, ('骨干','方向','配置','ρ','收敛折数','AP 最优 ρ','NLL 最优 ρ',*METRICS),
              ([model,role,method,f'{rho} ★' if rho == info['best']['roc_auc'] else rho,
                f'{v["converged"]}/{v["n_folds"]}' if v['n_folds'] else '冻结',
                info['best']['average_precision'],info['best']['nll'],*values(v['metrics'])]
               for model,row in sorted(result['models'].items()) for role,item in sorted(row['oracle'].items())
               for method,info in sorted(item['rows'][key].items())
               for rho,v in sorted(info['trials'].items(),key=lambda item: float(item[0]))), oracle_title=label)
    table(lines, ('骨干','方向','配置','优化状态','L0 mean','L0 max','L1 mean','L1 max','与 log V','与 GINE','与 WL'),
          ([model,role,rho,v['optimizer']['status'],*(v['norm_share'].get(k) for k in ('L0_mean','L0_max','L1_mean','L1_max')),
            v.get('corr_log_v'),v.get('corr_gine'),v.get('corr_wl')]
           for model,row in sorted(result['models'].items()) for role,item in sorted(row['oracle'].items())
           for rho,v in sorted(item['full_h'].items())), oracle_title='模块 1B 全 H 参数方向')
    lines.extend([f'### {ORACLE} 模块 3B 五分位与跨数据集诊断', ''])
    table(lines,q_head,q_rows('oracle_quintiles'),oracle_title='全 256 维含偏置折外结果的五分位拆解')
    s8b = result['s8b']
    common = s8b['oracle_rho_grid']
    diagnosis = list(diagnostics(result, common))
    fields = ('model','role','residual_auc','residual_ap','last_auc','full_auc','size_auc','best_align',
              'align_auc','best_pool','pool_auc','estimated_prior','actual_prior','prior_error','unseen_energy','finding')
    table(lines, ('骨干','方向','256 残差 ΔAUC','256 残差 ΔAP','纯 256 ΔAUC','纯 512 ΔAUC','规模 ΔAUC',
                  '最强对齐','对齐 ΔAUC','最强源池化','池化 ΔAUC','EM 先验','真实先验','绝对先验偏差',
                  'A 三层 WL 未见能量','读出诊断'),
          (values(row, fields) for row in diagnosis), oracle_title='S8c 自动诊断')
    table(lines, ('骨干','方向','等维池化对照','源迁移 ΔAUC','折外 ΔAUC','L1 max 均值漂移',
                  'L1 max 贡献偏移','L1 max 贡献与规模相关','诊断'),
          pool_diagnoses(result), oracle_title='max 上漂与替代池化诊断')
    grid = ', '.join(f'{rho:g}' for rho in common)
    comparison = [[row['model']+' '+row['role'], grid, row['fixed_auc'], row['common_delta'],
                   row['align_auc'], row['pool_nll_auc'], row['finding']] for row in diagnosis]
    comparison.append(['S8b Mutagenicity 六方向均值', grid,
                       s8b['fusion_auc'], s8b['full_linear_cv_delta'],
                       s8b['best_blind_alignment_delta'], s8b['best_source_pool_delta'],
                       f'全知重加权折外 ΔAUC {fmt(s8b["oracle_weight_cv_delta"])}，参照纯源残差'])
    table(lines, ('研究','全知 ρ 网格','固定融合 AUC','无偏置末层 CV ΔAUC','最佳盲对齐 ΔAUC',
                  '最佳源池化 ΔAUC（源 NLL 选参）','机制证据'),
          comparison, oracle_title='S8c ogbg-molhiv 与 S8b Mutagenicity 开发诊断对照')
    lines.extend(['S8c 展示每个单元的开发评价最优配置。S8b 先汇总六方向，再选配置。'
                  '源池化的 ρ 统一按源 NLL 选择。以上均为开发集点估计。', ''])
    return '\n'.join(lines)
