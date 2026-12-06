"""Deterministic report with a preregistered same-candidate P0 decision."""
from collections import defaultdict

import numpy as np

from s11_eval import MEASURES,paired_blocks
from s11_io import views


def mean(values):
    good=[v for v in values if v is not None]
    return float(np.mean(good)) if good else None


def combine(values):
    return {k:combine([v[k] for v in values]) if isinstance(value,dict) else mean([v[k] for v in values])
            for k,value in values[0].items()}


def evaluate_gates(scopes,plan):
    cfg=plan['gate_p0']
    tested=[]
    for family in ('size_weighted_wl','contrastive_wl_debias'):
        defaults=[family+'/1'] if family=='size_weighted_wl' else [f'{family}/1/gamma={g:g}' for g in plan['grid']['gamma']]
        tested.extend(defaults+[family+'/size_cv_up',family+'/size_cv_bi'])
    def metric(scope,sub,method,key):
        try:
            row=scopes[scope][sub]['methods'][method]
            return row[key]['auc'] if key=='same_v' else row[key]
        except KeyError:
            return None
    def paired(scope,method,ref):
        try:
            return scopes[scope]['all']['paired'][method][ref]['auc']
        except KeyError:
            return dict(delta=None,low=None,high=None,valid=0)
    def ge(x,t):
        return x is not None and x>=t
    result={}
    for candidate in tested:
        single,wl=candidate+'|single',candidate+'|wl'
        full,strict='mol/full_gine/H3','mol/strict_gine/H3'
        first=dict(full_q5_auc=metric(full,'Q5',single,'auc'),full_q5_same=metric(full,'Q5',single,'same_v'),
                   strict_auc=metric(strict,'all',single,'auc'))
        c1=all(ge(v,cfg[k]) for v,k in zip(first.values(),('full_q5_auc','full_q5_same_v','strict_h3_auc'),strict=True))
        second={p:{r:paired(f'mut/{p}/P3',wl,r) for r in ('fixed_fusion','iso')} for p in ('node','edge')}
        c2=all(ge(r['fixed_fusion']['low'],cfg['mut_fixed_noninferiority'])
               and ge(r['iso']['delta'],cfg['mut_iso_improvement'])
               and r['iso']['low'] is not None and r['iso']['low']>0. for r in second.values())
        third={p:{'gine_raw':paired(f'mol/{p}/H0',single,'gine_raw'),
                  'fixed_fusion':paired(f'mol/{p}/H0',wl,'fixed_fusion')} for p in ('full_gine','strict_gine')}
        c3=all(ge(r['low'],cfg['h0_noninferiority']) for scope in third.values() for r in scope.values())
        result[candidate]=dict(conditions=[bool(c1),bool(c2),bool(c3)],passed=bool(c1 and c2 and c3),
                               h3=first,mut=second,h0=third)
    return dict(status='PASS' if any(r['passed'] for r in result.values()) else 'FAIL',candidates=result)


def aggregate(rows,draws,plan):
    scopes=defaultdict(list)
    for i,r in enumerate(rows):
        u=r['unit']
        scopes[f'{u["dataset"]}/{u["backbone"]}/{u["case"]}'].append(i)
    result={}
    for key,ix in sorted(scopes.items()):
        current=[rows[i] for i in ix]
        group_draws=[draws[i] for i in ix]
        result[key]={}
        for sub in current[0]['pools']:
            pool=[r['pools'][sub] for r in current]
            scores={name:combine([r['methods'][name] for r in pool]) for name in views(plan)}
            result[key][sub]=dict(n=mean([p['n'] for p in pool]),positive=mean([p['positive'] for p in pool]),
                                  methods=scores,paired=paired_blocks(current,group_draws,sub,plan),units=len(ix))
    return dict(scopes=result,gate=evaluate_gates(result,plan))


def fmt(x):
    return '—' if x is None else f'{x:.5f}' if isinstance(x,float) else str(x).replace('|',' / ')


def table(lines,header,rows):
    def item(r):
        return '| '+' | '.join(map(fmt,r))+' |'
    lines.extend([item(header),item(['---']*len(header)),*(item(r) for r in rows),''])


def report(summary,overview,plan):
    gate=overview['gate']
    lines=['# S11A 规模差 WL 不变正则前置验证','',
           f'[PRE-GATE DIAGNOSTIC] P0 综合判定 **{gate["status"]}**','',
           '## P0 生杀标准','',
           '每行是同一个登记候选。H3 使用单模型读出。Mutagenicity P3 使用 WL 融合，'
           '对固定融合要求 95% 区间下限达到 −0.005，对各向同性要求点增益达到 +0.020 且下限为正。'
           'H0 在单模型对 GINE、融合对固定融合两个口径下均要求下限达到 −0.010。','']
    table(lines,('候选','H3 条件','Mutagenicity P3 条件','H0 条件','综合','full H3 Q5 AUC','full H3 Q5 同规模AUC',
                 'strict H3 AUC'),
          ([name,*['PASS' if p else 'FAIL' for p in r['conditions']],'PASS' if r['passed'] else 'FAIL',
            *[r['h3'][k] for k in ('full_q5_auc','full_q5_same','strict_auc')]]
           for name,r in sorted(gate['candidates'].items())))
    lines.extend([f'盲封存 SHA-256 {summary["blind_sha256"]}。开发评价 {len(summary["rows"])} 个单元。','',
                  '## 源端机制与选参','',
                  '同一源模型共享源参数。源内各折仅在训练子折拟合标准化和新 WL 图。'
                  '对比算子为迹归一后之差的 PSD 截断。A 只提供 WL 融合的秩参考。','',
                  '各向同性对照沿用 S10a 的孤立点单位对角。新增规模差、同规模、硬间隔和深度消融算子'
                  '将孤立点对角设为零，无保留边时附加罚项为零。','',
                  f'暴露门控的对比头固定登记为 λ={plan["gate_exposure"]["lambda"]:g}、'
                  f'γ={plan["gate_exposure"]["gamma"]:g}。大 30% 源图仅用于检验该对比头与源秩融合。',''])
    sources=summary['sources']
    table(lines,('源模型','ρ','规模差迹','同规模迹','前16主夹角平均余弦','有效轴','非零规模边比例','硬间隔 δ',
                 '非零硬间隔边比例','规模差孤立图数','硬间隔孤立图数','暴露门控','门控 ΔAUC','门控 ΔNLL'),
          ([key,src['rho'],*[src['operators'][k] for k in ('trace_size','trace_same','principal_cosine','principal_axes',
                  'nonzero_size_fraction','delta','nonzero_gap_fraction','isolates_size','isolates_gap')],
            src['gate']['on'],src['gate']['auc_gain'],
            src['gate']['nll_change']] for key,src in sorted(sources.items())))
    table(lines,('源模型','选参协议','λ','γ','生效 λ','回退 IID','最终瑞利商比值'),
          ([key,name,r['lam'],r['gamma'],r['effective_lambda'],r['fallback'],src['rayleigh'][r['model']]]
           for key,src in sorted(sources.items()) for name,r in sorted(src['selection'].items())))
    lines.extend(['## 全集、H3 Q5 与同规模评分',''])
    table(lines,('方向','评价池','方法','AUC','AP','NLL','Brier','NatAcc','EqAcc','同规模 AUC','同规模覆盖率',
                 '同规模异类对','近同规模 AUC','近同规模覆盖率','近同规模异类对'),
          ([scope,sub,method,*[r[k] for k in MEASURES[:6]],
            *[r['same_v'][k] for k in ('auc','coverage','pairs')],*[r['near_v'][k] for k in ('auc','coverage','pairs')]]
           for scope,value in sorted(overview['scopes'].items()) for sub in ('all','Q5') if sub in value
           for method in views(plan) for r in (value[sub]['methods'][method],)))
    lines.extend(['## 同图配对 95% 区间','',
                  '同方向种子按图 ID 同步重抽。下表展示排序区间，其余指标区间与逐单元明细见 JSON。',''])
    table(lines,('方向','评价池','方法','参照','指标','差值','95% 下限','95% 上限','有效抽样'),
          ([scope,sub,m,base,k,d[k]['delta'],d[k]['low'],d[k]['high'],d[k]['valid']]
           for scope,value in sorted(overview['scopes'].items()) for sub in ('all','Q5') if sub in value
           for m,b in sorted(value[sub]['paired'].items()) for base,d in sorted(b.items()) if base!='gine_raw'
           for k in ('auc','same_v','near_v')))
    return '\n'.join(lines)
