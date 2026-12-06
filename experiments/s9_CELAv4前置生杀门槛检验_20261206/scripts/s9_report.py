"""Direction-level scoring and transparent development-only gate decisions."""
from collections import defaultdict

import numpy as np

from s9_evaluate import ORACLE,ORACLE_METHODS


def average(values):
    clean=[v for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


def combine(rows,fields):
    return {k:average([r[k] for r in rows]) for k in fields}


def scalar_metrics(rows):
    return combine(rows,[key for key,val in rows[0].items() if key!='pair_change'])


PAIR_FIELDS=('improved_pair_count','worsened_pair_count','gained_credit','lost_credit','net_credit','delta_roc_auc')


def summarize_pairs(rows,reducer):
    if 'pair_change' not in rows[0]:
        return {}
    return {m:{k:float(reducer([r['pair_change'][m][k] for r in rows])) for k in PAIR_FIELDS}
            for m in rows[0]['pair_change']}


def summarize_group(rows):
    scores={m:scalar_metrics([r['scores'][m] for r in rows]) for m in rows[0]['scores']}
    shuffles={m:{k:scalar_metrics([r['shuffles'][m][k] for r in rows]) for k in ('mean','sd')}
              for m in rows[0]['shuffles']}
    pairs={m:summarize_pairs([r['scores'][m] for r in rows],np.mean) for m in scores}
    pair_sds={}
    for m in shuffles:
        draws=[draw for r in rows for draw in r['shuffles'][m]['draws']]
        pairs[m]=summarize_pairs(draws,np.mean)
        pair_sds[m]=summarize_pairs(draws,np.std)
    auc='auc' if 'auc' in scores['fixed_fusion'] else 'roc_auc'
    cv,direction={},{}
    for method in ORACLE_METHODS:
        trials={}
        for rho in rows[0]['diagnostic_oracle']['cv'][method]['grid']:
            fold=[r['diagnostic_oracle']['cv'][method]['grid'][rho] for r in rows]
            trials[rho]=dict(metrics=scalar_metrics([f['metrics'] for f in fold]),
                             converged=sum(s['converged'] for f in fold for s in f['folds']),
                             folds=sum(len(f['folds']) for f in fold))
        good=[rho for rho,f in trials.items() if f['converged']==f['folds']]
        best=max(good,key=lambda rho:(trials[rho]['metrics'][auc],float(rho))) if good else None
        cv[method]=dict(grid=trials,best=best)
        if method!='oracle_eta_struct_only':
            reports=[r['diagnostic_oracle']['directions'][method] for r in rows]
            direction[method]=dict(**combine(reports,('cos_eta','cos_delta','inner','perm_z','perm_p')),
                                   cos_eta_defined=sum(v['cos_eta'] is not None for v in reports),
                                   converged=sum(v['optimizer']['converged'] for v in reports))
    proof=[r['proofs']['fit'] for r in rows]
    em=[r['proofs']['em'] for r in rows]
    em_base=[r['proofs']['em_base'] for r in rows]
    prior_checks=[]
    for r in rows:
        fit=r['proofs']['em']
        if not fit['converged'] or not r['proofs']['fit']['optimizer']['converged']:
            prior_checks.append(None)
            continue
        correct=fit['nu']*(r['actual_prior']-r['source']['pi_s'])>0.
        lower_guard=not(r['unit']['dataset']=='mol' and r['unit']['case']=='H3') or not fit['at_lower']
        prior_checks.append(bool(correct and lower_guard and
                                 r['scores']['cela_v4_full']['nll']<r['scores']['cela_v4_struct']['nll']))
    source=dict(**combine([r['source'] for r in rows],('beta','pi_s','epoch')),
                metrics=combine([r['source']['metrics'] for r in rows],('auc','ap','mean_abs_node_llr')))
    helm=combine(proof,('effective_fraction','in_support_fraction','fisher_min','fisher_max','fisher_condition',
                        'theta_norm','nll_drop'))
    return dict(n=len(rows),scores=scores,shuffles=shuffles,pair_change=pairs,pair_change_shuffle_sd=pair_sds,
                cv=cv,directions=direction,source=source,fit=helm,
                eta_converged=sum(r['optimizer']['converged'] for r in proof),
                target_prior=average([r['actual_prior'] for r in rows]),em=combine(em,('pi','nu')),
                em_base=combine(em_base,('pi','nu')),prior_passes=prior_checks.count(True),
                prior_unknown=prior_checks.count(None),
                at_lower=sum(r['at_lower'] for r in em),auc=auc)


def verdict(checks):
    if not checks:
        return 'MIXED'
    return 'PASS' if all(v is True for v in checks) else 'FAIL' if all(v is False for v in checks) else 'MIXED'


def auc_increment(result,method,base,rho):
    trial=result['cv'][method]['grid'][f'{rho:g}']
    if trial['converged'] != trial['folds']:
        return None
    metric=result['auc']
    return trial['metrics'][metric]-result['scores'][base][metric]


def threshold_pass(value,threshold):
    return value>=threshold if value is not None else None


def gate_checks(scopes,plan):
    focus={key:summary for key,summary in scopes.items() if key=='mut/P3' or key.startswith('mol/') and key.endswith('/H3')}
    g1,g2a,g2b={},{},{}
    cfg=plan['gates']
    for key,s in focus.items():
        df=auc_increment(s,'oracle_eta_fusion','fixed_fusion',cfg['oracle_rho'])
        dg=auc_increment(s,'oracle_eta_gine','gine_raw',cfg['oracle_rho'])
        if key=='mut/P3':
            limits=(cfg['mut_auc'],None)
            decision=threshold_pass(df,cfg['mut_auc'])
        else:
            limits=(cfg['mol_fusion_auc'],cfg['mol_gine_auc'])
            compare=[threshold_pass(v,t) for v,t in zip((df,dg),limits,strict=True)]
            decision=True if any(v is True for v in compare) else None if None in compare else False
        g1[key]=dict(delta_fusion=df,delta_gine=dg,thresholds=limits,passed=decision)
        g2a[key]={}
        for out,base,flip,shuffle,oracle in (
                ('cela_v4_struct','fixed_fusion','cela_v4_flipped_eta','cela_v4_shuffled_eta','oracle_eta_fusion'),
                ('cela_v4_gine_only','gine_raw','gine_flipped_eta','gine_shuffled_eta','oracle_eta_gine')):
            m=s['auc']
            p=s['scores'][out][m]
            details=dict(delta=p-s['scores'][base][m],delta_fixed=p-s['scores']['fixed_fusion'][m],
                         delta_wl=p-s['scores']['wl_raw'][m],delta_flipped=p-s['scores'][flip][m],
                         delta_shuffled=p-s['shuffles'][shuffle]['mean'][m],inner=s['directions'][oracle]['inner'],
                         cos_eta=s['directions'][oracle]['cos_eta'])
            direction=s['directions'][oracle]
            available=direction['converged']==direction['cos_eta_defined']==s['eta_converged']==s['n']
            passed=all(v>0 for v in details.values()) if available and None not in details.values() else None
            g2a[key][out]=dict(**details,passed=passed)
    for key,s in scopes.items():
        if (key.startswith('mol/') or key.startswith('mut/') and len(key.split('/'))==2):
            g2b[key]=dict(passed=s['prior_passes'],unknown=s['prior_unknown'],n=s['n'],
                          source=s['source']['pi_s'],actual=s['target_prior'],
                          nu=s['em']['nu'],base_nu=s['em_base']['nu'],at_lower=s['at_lower'],
                          nll_delta=s['scores']['cela_v4_full']['nll']-s['scores']['cela_v4_struct']['nll'])
    b_checks=[v for row in g2b.values() for v,n in (
        (True,row['passed']),(None,row['unknown']),(False,row['n']-row['passed']-row['unknown'])) for _ in range(n)]
    return {'Gate 1':dict(status=verdict([v['passed'] for v in g1.values()]),checks=g1),
            'Gate 2a':dict(status=verdict([row['passed'] for v in g2a.values() for row in v.values()]),checks=g2a),
            'Gate 2b':dict(status=verdict(b_checks),checks=g2b)}


def aggregate(summary,plan):
    groups=defaultdict(list)
    for row in summary['rows']:
        u=row['unit']
        name=f'{u["dataset"]}/{u["backbone"]}/{u["case"]}'
        groups[name].append(row)
        if u['dataset']=='mut':
            groups[f'mut/{u["case"]}'].append(row)
    scopes={k:summarize_group(v) for k,v in sorted(groups.items())}
    return dict(blind_sha256=summary['blind_sha256'],independent_test=False,units=len(summary['rows']),
                scopes=scopes,gates=gate_checks(scopes,plan))


def fmt(value):
    if isinstance(value,bool):
        return '是' if value else '否'
    return '—' if value is None else f'{value:.5f}' if isinstance(value,float) else str(value)


def table(lines,header,rows):
    def as_row(row):
        return '| '+' | '.join(map(fmt,row))+' |'
    lines.extend([as_row(header),as_row(['---']*len(header)),*(as_row(row) for row in rows),''])


def render(result,plan):
    scopes=result['scopes']
    lines=['# S9 CELA v4 前置生杀门槛检验','',
           f'[PRE-GATE DIAGNOSTIC] {result["units"]} 个开发评价单元。盲封存 SHA-256 {result["blind_sha256"]}。','',
           '## 严格无标签适配与盲预测评分','',
           '源词表与模型使用源训练折。源校准折确定尺度。A 决定 Helmert 子空间、倾斜和 EM。'
           '本节对已封存的预测评分。Mutagenicity 等量口径沿用冻结 GINE 预算。molhiv 等源率阈值由 A 给出。','']
    fields=('beta','pi_s','epoch')
    stats=('effective_fraction','in_support_fraction','fisher_min','fisher_max','fisher_condition','theta_norm','nll_drop')
    table(lines,('范围','源 β','源先验','最佳轮次','源校准 AUC','源校准 AP','节点平均绝对 LLR',*stats,'收敛单元'),
          ([name,*(s['source'][k] for k in fields),*(s['source']['metrics'][k] for k in ('auc','ap','mean_abs_node_llr')),
            *(s['fit'][k] for k in stats),f'{s["eta_converged"]}/{s["n"]}'] for name,s in scopes.items()))
    table(lines,('范围','H 阳性率','倾斜估计 π','倾斜 log-odds','底座估计 π','底座 log-odds','触及下界单元'),
          ([name,s['target_prior'],s['em']['pi'],s['em']['nu'],s['em_base']['pi'],s['em_base']['nu'],s['at_lower']]
           for name,s in scopes.items()))
    for dataset,fields in (
            ('mut',('auc','natural_acc','natural_ba','equal_acc','nll','brier')),
            ('mol',('roc_auc','average_precision','pr_auc_trapezoid','nll','brier',
                    'equal_rate_ba','pred_pos_rate_mean_p'))):
        lines.extend([f'### {dataset} 盲预测',''])
        table(lines,('范围','方法',*fields),
              ([name,method,*(row[k] for k in fields)] for name,s in scopes.items() if name.startswith(dataset+'/')
               for method,row in sorted(s['scores'].items())))
        table(lines,('范围','置乱对照','汇总',*fields),
              ([name,method,kind,*(values[k] for k in fields)]
               for name,s in scopes.items() if name.startswith(dataset+'/')
               for method,row in sorted(s['shuffles'].items()) for kind,values in row.items()))
    lines.extend(['### molhiv 正负对变化',''])
    table(lines,('范围','方法','参照','汇总',*PAIR_FIELDS),
          ([name,method,base,kind,*(row[k] for k in PAIR_FIELDS)]
           for name,s in scopes.items() if name.startswith('mol/')
           for kind in ('均值','置乱标准差')
           for method,by_base in sorted(s['pair_change' if kind=='均值' else 'pair_change_shuffle_sd'].items())
           for base,row in sorted(by_base.items())))
    lines.extend([f'## {ORACLE} Gate 1 折外上界与 Gate 2a 方向','',
                  f'各折只用 H 的训练折拟合 ζ。Gate 1 固定使用登记的 ρ={plan["gates"]["oracle_rho"]:g}。'
                  '网格最佳值仅作描述性诊断，Mutagenicity 判决以固定融合为参照。'
                  '方向余弦与图置换使用全 H 拟合，仅作有标签机制审计。','',
                  f'### {ORACLE} 折外网格',''])
    table(lines,('范围','方法','ρ','ROC-AUC','AP','NLL','收敛折数'),
          ([name,method,f'{rho} ★' if rho==cv['best'] else rho,row['metrics'][s['auc']],
            row['metrics'].get('average_precision'),row['metrics']['nll'],f'{row["converged"]}/{row["folds"]}']
           for name,s in scopes.items() for method,cv in s['cv'].items() for rho,row in cv['grid'].items()))
    lines.extend([f'### {ORACLE} 方向与图置换',''])
    table(lines,('范围','底座','η 余弦','η 余弦可定义单元','Δ 余弦','一阶内积','单元平均 z 值','单元平均 p 值'),
          ([name,method,row['cos_eta'],f'{row["cos_eta_defined"]}/{s["n"]}',
            *(row[k] for k in ('cos_delta','inner','perm_z','perm_p'))]
           for name,s in scopes.items() for method,row in s['directions'].items()))
    lines.extend([f'### {ORACLE} Gate 1 与 Gate 2a 明细',''])
    g=result['gates']
    table(lines,('范围','融合 ΔAUC','单主干 ΔAUC','融合门槛','单主干门槛','通过'),
          ([k,v['delta_fusion'],v['delta_gine'],*v['thresholds'],v['passed']]
           for k,v in g['Gate 1']['checks'].items()))
    criteria=('delta','delta_fixed','delta_wl','delta_flipped','delta_shuffled','inner','cos_eta','passed')
    table(lines,('范围','方法',*criteria),
          ([k,m,*(v[c] for c in criteria)] for k,by_method in g['Gate 2a']['checks'].items()
           for m,v in by_method.items()))
    lines.extend(['## Gate 2b 先验判定明细',''])
    table(lines,('范围','通过单元','不可判单元','总数','真实源先验','真实 H 先验','倾斜 ν','底座 ν','触底单元','倾斜 EM ΔNLL'),
          ([k,*(v[c] for c in ('passed','unknown','n','source','actual','nu','base_nu','at_lower','nll_delta'))]
           for k,v in g['Gate 2b']['checks'].items()))
    lines.extend(['## 自动判决','',
                  'Gate 1 和 Gate 2a 的判决使用明确标注的目标标签诊断。'
                  'Gate 2b 比较结构加倾斜先验与相同结构分数的 NLL。'
                  '全部通过记 PASS，全部失败记 FAIL，结果分化或缺少可判证据记 MIXED。',''])
    table(lines,('门槛','判决'),([name,value['status']] for name,value in g.items()))
    return '\n'.join(lines)
