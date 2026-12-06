"""Paired baseline summaries and a deterministic Chinese report."""
from collections import defaultdict

import numpy as np

from s10b_io import methods


def mean(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def one_scope(rows):
    first=rows[0]
    out={}
    for pool in first:
        group=[r[pool] for r in rows]
        scores={}
        for name,r in group[0]['metrics'].items():
            measures=[item['metrics'][name] for item in group]
            combined={}
            for key,value in r.items():
                combined[key]=({k:mean([x[key][k] for x in measures]) for k in value}
                               if isinstance(value,dict) else mean([x[key] for x in measures]))
            scores[name]=combined
        out[pool]=dict(n=mean([r['n'] for r in group]),positive=mean([r['positive'] for r in group]),metrics=scores)
    return out


def aggregate(summary):
    grouped=defaultdict(list)
    for row in summary['rows']:
        u=row['unit']
        grouped[f'{u["dataset"]}/{u["backbone"]}/{u["case"]}'].append(row['scores'])
        if u['dataset']=='mut':
            grouped['mut/all'].append(row['scores'])
    scopes={key:dict(units=len(rows),scores=one_scope(rows)) for key,rows in sorted(grouped.items())}
    return dict(blind_sha256=summary['blind_sha256'],independent_test=False,scopes=scopes,
                source_models=len(summary['sources']),units=len(summary['rows']))


def fmt(x):
    return '—' if x is None else f'{x:.5f}' if isinstance(x,float) else str(x)


def table(lines,header,rows):
    def row(r):
        return '| '+' | '.join(fmt(x) for x in r)+' |'
    lines.extend((row(header),row(['---']*len(header)),*(row(r) for r in rows),''))
 

def report(summary,overview,plan):
    lines=['# S10b 外部基线客观标尺','',
           f'开发评价共 {overview["units"]} 个单元和 {overview["source_models"]} 个源模型。'
           'TTA 从同一冻结 GINE 权重开始。SizeShiftReg 在源训练折重新训练。','',
           f'盲封存 SHA-256 {summary["blind_sha256"]}。','',
           '这四项方法按 S10b 二分类 GINE 协议改写。TENT、EATA 与 SAR 更新四个 LayerNorm 的仿射参数。'
           'SizeShiftReg 使用源端图粗化与图级多带宽 RBF MMD。所有方法均报告单模型与 50/50 WL 秩融合。','',
           '## Mutagenicity Track B','',
           '等量正例预算由各 H 上的冻结 GINE 自然预测数给定。固定融合沿用冻结判决。'
           '新融合使用 A_r 上的原 GINE 自然预算构造词典序截点。mut/all 按六方向等权汇总。','']
    for ds,columns in (('mut',('auc','natural_acc','natural_ba','equal_acc','nll','brier')),
                       ('mol',('roc_auc','average_precision','pr_auc_trapezoid','nll','brier',
                               'equal_rate_ba','pred_pos_rate_mean_p'))):
        if ds=='mol':
            lines.extend(['## ogbg-molhiv','',
                          '等源率阈值来自各方法 A 分数的源先验分位点。原生 WL margin 保留排序及阈值指标。'
                          'Q5 由图节点数和图 ID 划分，单类子池排序指标留空。',''])
        scored=[(group,pool,view) for group,val in overview['scopes'].items() if group.startswith(ds+'/')
                for pool in ('all','Q5') if (view:=val['scores'].get(pool)) is not None]
        auc=columns[0]
        def rows():
            for group,pool,view in scored:
                for method in methods(plan):
                    m=view['metrics'][method]
                    base=view['metrics']['fixed_fusion' if method.endswith('_wl') else 'gine_raw'][auc]
                    gain=m[auc]-base if m[auc] is not None and base is not None else None
                    yield [group,pool,method,*[m[k] for k in columns],gain,m['same_v']['auc'],
                           m['same_v']['pairs'],m['same_v']['coverage'],m['same_v']['positives'],
                           m['near_v']['auc'],m['near_v']['pairs'],m['near_v']['coverage']]
        table(lines,('单元范围','评价池','方法',*columns,'配对底座 ΔAUC','同规模 AUC','同规模异类对','同规模覆盖率',
                     '同规模阳性数','近同规模 AUC','近同规模异类对','近同规模覆盖率'),rows())
    lines.extend(['## 无标签适配与源端重训审计','',
                  '重训模型按冻结源协议选轮次。Mutagenicity 用 S7 val CE 选轮次，再按独立 cal CE 选 λ。'
                  'molhiv 用 H1 val ROC-AUC 选轮次和 λ。并列时取最早轮次或较小 λ。'
                  'λ=0 单列相对冻结验证值之差、H 分数与 AUC 趋势。数值一致以工作设备回放误差阈值为准。'
                  '出现差异仍报告结果。CPU 回放校验的是同一冻结检查点。',''])
    def source_rows():
        for key,info in sorted(summary['sources'].items()):
            for lam,trial in sorted(info['trials'].items(),key=lambda pair:float(pair[0])):
                yield [key,lam,info['device'],trial['epoch'],len(trial['history']),trial['val_metric'],
                       trial['val_value'],trial['frozen_validation'],trial['cal_selection'],
                       '*' if float(lam)==info['selection'] else '',
                       info['repro_validation_parity'] if float(lam)==0 else None,max(info['cpu_replay'].values()),
                       max(info['device_replay'].values()),info['source_fisher']['total']]
    table(lines,('源模型','λ','设备','选中轮次','训练轮次','源验证指标','重训值','冻结值','λ 选择值','预选 λ',
                 'λ=0 验证值一致','CPU 回放最大误差','工作设备回放最大误差','Fisher 迹'),source_rows())
    table(lines,('单元','TTA','A 熵前','A 熵后','A 阳性概率前','A 阳性概率后','LN 位移范数',
                 '末轮可靠比例','末轮保留比例','累计恢复次数'),
          ([r['name'],k,d['before']['entropy'],d['after']['entropy'],d['before']['mean_positive_probability'],
            d['after']['mean_positive_probability'],d['ln_delta_norm'],d['history'][-1]['reliable_fraction'],
            d['history'][-1]['retained_fraction'],d['reset_count']] for r in summary['rows']
           for k,d in sorted(r['tta'].items())))
    table(lines,('单元','λ=0 对冻结分数的最大误差','平均绝对误差','Spearman','自然判决一致率','分数一致'),
          ([r['name'],*[r['repro_H_blind'][k] for k in ('max_abs','mean_abs','spearman','natural_agreement','score_parity')]]
           for r in summary['rows']))
    return '\n'.join(lines)
