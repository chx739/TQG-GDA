"""Summarize paired active-learning diagnostics and render the Chinese report."""
from collections import defaultdict

import numpy as np
from scipy.stats import hypergeom

from s11b_io import COMPARATORS, MAIN, QUERY_METHODS, cohorts, tag, units
from s11b_eval import comparisons, grouped_points, seed_stats


def enrichment_p(total, n, positives, budget, hits, alpha=.05):
    """Conservative one-sided tail using a finite-pool upper confidence bound."""
    if n <= 0:
        return None
    lo, hi = positives, total-n+positives
    while lo < hi:
        mid = (lo+hi+1)//2
        if hypergeom.cdf(positives,total,mid,n) >= alpha/2:
            lo = mid
        else:
            hi = mid-1
    return min(1.,alpha/2+float(hypergeom.sf(hits-1,total,lo,budget)))


def query_stats(metas, plan):
    result = {}
    groups = defaultdict(list)
    for strategy,k,seed in cohorts(plan):
        groups[strategy,k].append(seed)
    for (strategy,k),seeds in groups.items():
        subsets = [[m['queries'][f'{strategy}__K{k}__R{s}'] for m in metas] for s in seeds]
        hit = [float(np.mean([row['queried_positives'] for row in rows])) for rows in subsets]
        rates = [m['random_reference'][str(k)]['positives']/m['random_reference'][str(k)]['n'] for m in metas]
        base = float(np.mean(rates))
        pvalues = [enrichment_p(m['eligible'],ref['n'],ref['positives'],k,q['queried_positives'])
                   for m,q in zip(metas,subsets[0],strict=True) for ref in [m['random_reference'][str(k)]]]
        updated = {}
        for method in QUERY_METHODS[strategy]:
            rows = [row['updates'][method] for series in subsets for row in series]
            updated[method] = dict(fallback_rate=float(np.mean([row.get('fallback',False) for row in rows])),
                                   kl=seed_stats([row.get('kl') for row in rows]),
                                   weights=np.mean([row['weights'] for row in rows],axis=0).tolist()
                                   if 'weights' in rows[0] else None)
        primary_sizes=[m['query_sizes'][f'{strategy}__K{k}__R{seeds[0]}'] for m in metas]
        result[f'{strategy}__K{k}'] = dict(primary=hit[0],hits=seed_stats(hit),hit_rate=float(np.mean(hit))/k,
                                           eligible_fraction=float(np.mean([k/m['eligible'] for m in metas])),
                                           full_a_fraction=float(np.mean([k/m['n_a'] for m in metas])),
                                           distinct_sizes=float(np.mean([len(set(v)) for v in primary_sizes])),
                                           random_rate=base,enrichment=float(np.mean(hit))/(k*base) if base else None,
                                           p=max(pvalues) if all(p is not None for p in pvalues) else None,
                                           by_seed={str(s):v for s,v in zip(seeds,hit,strict=True)},updates=updated)
    return result


def p0(scopes, plan):
    p = plan['p0']
    mol = ('mol/full_gine/H3','mol/strict_gine/H3')
    weak = [s for s in scopes if s.startswith('mut/') or s.endswith('/H0')]
    rows = {}
    for method in MAIN:
        for view in ('single','wl'):
            t = tag(method,p['budget'],0,view)
            values = {}
            def get(scope,sub,table,key,metric,field,ref=None):
                row = scopes.get(scope,{}).get(sub,{}).get(table,{}).get(key,{})
                if ref is not None:
                    row = row.get(ref,{})
                return row.get(metric,{}).get(field)
            def check(key,x,cut,strict=False):
                values[key] = x
                return x is not None and (x > cut if strict else x >= cut)
            threshold_checks = [
                check('full_auc',get(mol[0],'all','points',t,'auc','primary'),p['full_auc']),
                check('full_q5',get(mol[0],'Q5','points',t,'auc','primary'),p['full_q5']),
                check('strict_auc',get(mol[1],'all','points',t,'auc','primary'),p['strict_auc']),
            ]
            for scope,prior in zip(mol,(p['previous_full'],p['previous_strict']),strict=True):
                threshold_checks.append(check(scope+'/historical_auc',
                                               get(scope,'all','points',t,'auc','primary'),prior,True))
            active_checks = []
            for scope in mol:
                for k in p['active_budgets']:
                    key = tag(method,k,0,view)
                    for other in COMPARATORS:
                        active_checks.append(check(f'{scope}/{k}/{other}',
                                                   get(scope,'all','paired',key,'auc','low',other),0,True))
                    hits = scopes.get(scope,{}).get('queries',{}).get(f'ad_composite__K{k}',{})
                    pv = hits.get('p')
                    expected = hits.get('random_rate',1.)*k
                    values[f'{scope}/{k}/hit_p'] = pv
                    active_checks.append(pv is not None and pv <= .05 and hits['primary'] > expected)
            weak_checks = [check(s+'/fixed_lower',get(s,'all','paired',t,'auc','low','fixed_fusion'),
                                 p['noninferiority']) for s in weak]
            conditions = dict(breakthrough=all(threshold_checks), active_advantage=bool(active_checks) and all(active_checks),
                              noninferiority=len(weak)==8 and all(weak_checks))
            rows[t] = dict(**conditions, passed=all(conditions.values()),evidence=values)
    return dict(passed=any(row['passed'] for row in rows.values()),methods=rows)


def summarize(plan, metas, per_unit, draws, token):
    groups = defaultdict(list)
    for u in units(plan):
        groups[f'{u.dataset}/{u.backbone}/{u.case}'].append(u.name)
    scopes = {}
    for key,names in groups.items():
        row = [per_unit[n] for n in names]
        boot = [draws[n] for n in names]
        notes = [metas[n] for n in names]
        parts = {}
        for sub in row[0]['pools']:
            part = grouped_points(row,sub,plan)
            parts[sub] = dict(points=part,paired=comparisons(key,part,boot,sub,plan))
        parts['queries'] = query_stats(notes,plan)
        parts['eligible'] = [m['eligible'] for m in notes]
        parts['same_v_mean_abs_rank_correlation'] = [m['hyp']['0']['mean_abs_rank_corr'] for m in notes]
        parts['exact_size_mean_abs_rank_correlation'] = [m['hyp']['0']['exact_abs_rank_corr'] for m in notes]
        parts['unique_heads'] = [m['hyp']['0']['unique_heads'] for m in notes]
        parts['wl_zero_rows'] = [m['groups']['wl_zero_rows'] for m in notes]
        scopes[key] = parts
    aggregate = dict(schema=1,blind_sha256=token,independent_test=False,scopes=scopes,gate=p0(scopes,plan))
    summary = dict(**aggregate,units={n:dict(blind=metas[n],evaluation=per_unit[n]) for n in per_unit})
    return summary,aggregate


def number(value):
    return '—' if value is None else f'{value:.4f}'


def triple(row):
    return ' / '.join(number(row[k]) for k in ('mean','sd','p10'))


def render(aggregate):
    gate = aggregate['gate']
    status = {True:'PASS',False:'FAIL'}
    lines = [
        '# S11B 极少目标标签主动消歧', '', '**[PRE-GATE DIAGNOSTIC]**',
        '', f'**P0 总判定 {status[gate["passed"]]}**', '',
        '| 方法 | 条件 1 极低预算突破 | 条件 2 主动基线优势 | 条件 3 非劣性 | 总判定 |',
        '| --- | --- | --- | --- | --- |',
    ]
    for name,row in sorted(gate['methods'].items()):
        lines.append('| '+name+' | '+' | '.join(status[row[k]] for k in
                     ('breakthrough','active_advantage','noninferiority','passed'))+' |')
    lines += ['', 'P0 要求同一主方法和融合口径同时通过三关。主结果使用确定性主查询种子，同预算随机基线使用查询种子均值。',
              '突破关采用正式设计的全体 AUC 与 full Q5 AUC，并核对 S10a 的备案基线。非劣性使用相对冻结融合的区间下界。',
              'P0 是探索性门槛。这里使用逐项区间，六个方法与视图组合没有跨候选族错误率校正。'
              '配对区间以该次查询和模型为条件，只反映 H 图抽样变动。有效重采样低于 80% 时留空。',
              '主动优势关要求两种 H3 骨干在 K=10、20、30 上同时占优，并通过经超几何上限校正的阳性命中单侧检验。', '',
              '## 无标签假设集与受审计查询', '',
              '全量 A 用于无标签建模和秩参考。查询池排除所有已登记的 H 图、源训练图和源校准图。'
              '随机参考率估计来自同预算均匀查询去重并集。富集和命中检验均使用可查询池，置信上限计入参考率估计的不确定性。', '',
              '表中均值、标准差与 p10 沿查询种子计算。Mutagenicity 先按方向平均五个源模型种子。'
              '主种子为 0，wl 表示与冻结 WL 按备案参考池进行 50/50 中秩融合。', '']
    for scope,parts in sorted(aggregate['scopes'].items()):
        corr = ', '.join(number(v) for v in parts['same_v_mean_abs_rank_correlation'])
        exact=', '.join(number(v) for v in parts['exact_size_mean_abs_rank_correlation'])
        unique=', '.join(map(str,parts['unique_heads']))
        zeros=', '.join(map(str,parts['wl_zero_rows']))
        lines += [f'### {scope}', '', '可查询池大小 '+', '.join(map(str,parts['eligible']))+'。规模桶秩相关 '+corr
                  +'，精确同规模秩相关 '+exact+'。互异秩头 '+unique+'，WL 零向量数 '+zeros+'。', '',
                  '| 查询 | 阳性数均值 / SD / p10 | 主种子阳性数 | 阳性比例 | 随机参考率 | 富集倍数 | 单侧 p | K/全 A | K/可查询 A | 覆盖规模数 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for name,row in sorted(parts['queries'].items(),key=lambda p:(int(p[0].split('__K')[1]),p[0])):
            lines.append(f'| {name} | {triple(row["hits"])} | '+ ' | '.join(number(row[k]) for k in
                         ('primary','hit_rate','random_rate','enrichment','p','full_a_fraction','eligible_fraction','distinct_sizes'))+' |')
        lines += ['', '| 查询 | 更新器 | 回退率 | KL 均值 | 平均头权重（备案顺序） |',
                  '| --- | --- | --- | --- | --- |']
        for name,row in sorted(parts['queries'].items()):
            for method,v in sorted(row['updates'].items()):
                weights = ', '.join(number(x) for x in v['weights']) if v['weights'] is not None else '—'
                lines.append(f'| {name} | {method} | {number(v["fallback_rate"])} | {number(v["kl"]["mean"])} | {weights} |')
        lines.append('')
    lines += ['## 封存后盲预测评分', '',
              '同节点数与近同规模 AUC 仅计入符合条件的正负图对。表中三元组依次为均值、标准差、p10。', '']
    for scope,parts in sorted(aggregate['scopes'].items()):
        for subset in ('all','Q5'):
            if subset not in parts:
                continue
            part = parts[subset]
            lines += [f'### {scope} · {subset}', '',
                      '| 方法 | AUC | AP | 同节点数 AUC | 近同规模 AUC | NLL | Brier |',
                      '| --- | --- | --- | --- | --- | --- | --- |']
            for key,stats in sorted(part['points'].items(),key=lambda p:(int(p[0].split('__')[1][1:]),p[0])):
                name = key.replace('|','\\|')
                lines.append('| '+name+' | '+' | '.join(triple(stats[m]) for m in
                             ('auc','ap','same_v','near_v','nll','brier'))+' |')
            lines += ['', '| 方法 | 配对参照 | 指标 | 差值 | 95% 下界 | 95% 上界 | 有效重采样 |',
                      '| --- | --- | --- | --- | --- | --- | --- |']
            for key,comparators in sorted(part['paired'].items()):
                for ref,metrics in sorted(comparators.items()):
                    for metric,pair in sorted(metrics.items()):
                        name,reference = [s.replace('|','\\|') for s in (key,ref)]
                        lines.append(f'| {name} | {reference} | {metric} | '+' | '.join(number(pair[x]) for x in
                                     ('delta','low','high'))+f' | {pair["valid"]} |')
            lines.append('')
    return '\n'.join(lines)+'\n'
