"""Deterministic Chinese report with a separate labelled capacity chapter."""
from collections import defaultdict

import numpy as np

from s10_eval import ORACLE
from s10_stats import interval


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


FLAT = ('auc','ap','nll','brier','natural_acc','equal_acc','positive_rate')
PAIR = ('same_v','near_v')


def mean_score(rows):
    out = {k:mean([r[k] for r in rows]) for k in FLAT}
    for key in PAIR:
        out[key] = {metric:mean([r[key][metric] for r in rows])
                    for metric in ('auc','pairs','positives','coverage')}
    return out


def average_draws(rows):
    mat = np.asarray([[np.nan if v is None else v for v in r] for r in rows])
    # A group draw represents all registered seeds; discard it when any seed
    # has no admissible unlike pair in that draw.
    return interval(mat.mean(axis=0))


def overview(summary):
    groups = defaultdict(list)
    for row in summary['rows']:
        u = row['unit']
        groups[f'{u["dataset"]}/{u["backbone"]}/{u["case"]}'].append(row)
    scopes = {}
    for name,items in sorted(groups.items()):
        score, pai, oracle = {}, {}, {}
        first = items[0]
        for pool,scores in first['scores'].items():
            score[pool] = {m:mean_score([r['scores'][pool][m] for r in items]) for m in scores}
            pai[pool] = {}
            for method,row in first['paired_delta'][pool].items():
                pai[pool][method] = {key:{
                    'delta':mean([r['paired_delta'][pool][method][key]['delta'] for r in items]),
                    **average_draws([r['bootstrap_draws'][pool][method][key] for r in items])
                } for key in row}
            names=set.intersection(*(set(r['diagnostic_oracle']['methods']) for r in items))
            oracle[pool] = {k:mean_score([r['diagnostic_oracle']['methods'][k]['metrics'][pool] for r in items])
                            for k in sorted(names)}
        scopes[name] = dict(n=len(items),scores=score,paired_delta=pai,diagnostic_oracle=oracle,
                            oracle_units=sum(bool(r['diagnostic_oracle']['methods']) for r in items))
    return dict(units=len(summary['rows']),blind_sha256=summary['blind_sha256'],scopes=scopes,
                independent_test=False)


def clean_summary(summary):
    return {**summary,'rows':[{k:v for k,v in r.items() if k!='bootstrap_draws'} for r in summary['rows']]}


def fmt(x):
    return '—' if x is None else f'{x:.5f}' if isinstance(x,float) else str(x)


def table(lines,heading,rows):
    def row(cells):
        return '| '+' | '.join(fmt(x).replace('|',' / ') for x in cells)+' |'
    lines.extend([row(heading),row(['---']*len(heading)),*(row(r) for r in rows),''])


def render(summary, result, plan):
    lines = ['# S10a 路线 B 三载体无标签预检与同规模验证','',
             f'[PRE-GATE DIAGNOSTIC] 共 {result["units"]} 个开发评价单元。盲封存 SHA-256 {result["blind_sha256"]}。','',
             '## 无标签预检','',
             '训练、词表、主轴与校准均使用源端，载体参数在 A 拟合。预检表的秩界由 A 的固定排序和假定阳性数确定。'
             '全先验上界穷举阳性数。两半稳定性在同一完整 A 与盲 H 上比较。','',
             '### 预检秩界与等节点数换序','']
    def precheck():
        for row in summary['rows']:
            name = unit_name(row['unit'])
            for family,views in sorted(row['blind']['notes'].items()):
                for view,x in sorted(views.items()):
                    for pool in ('all','Q5'):
                        if pool not in x:
                            continue
                        for base,r in sorted(x[pool]['bounds'].items()):
                            text = ', '.join(f'{p} [{fmt(v["lower"])}, {fmt(v["upper"])}]'
                                             for p,v in r['scenarios'].items()) if r is not None else None
                            yield [name,family,view,pool,base,r['all_upper'] if r else None,text,
                                   x[pool]['reorder'].get(base),x['a_spearman'],x['h_spearman']]
    table(lines,('单元','载体','读出','范围','参照','全先验上界','先验情景区间','同规模换序','A Spearman','盲 H Spearman'),
          precheck())
    lines.extend(['### 暴露、代理、图流形与节点诊断',''])
    def mechanism():
        for row in summary['rows']:
            d = row['blind']['carrier']
            e,b,l,n = [d[k] for k in ('exposure','bridge','laplacian','node')]
            residual = [abs(x) for f in b['held_residuals'] for x in f['standardized'] if x is not None]
            jvals = [f['source_holdout']['p'] for f in b['folds'] if f['source_holdout']['p'] is not None]
            yield [unit_name(row['unit']), e['event'], ', '.join(map(fmt,e['prior'])),e['regret_reduction'],
                   str(e['active']),b['p_w'],b['effective_z_rank'],fmt(min(b['singular'],default=None)),
                   b['null_singular_95'][-1],min(f['singular_lower'][-1] for f in b['folds']),
                   max(residual,default=None),', '.join(map(fmt,jvals)) or None,
                   ', '.join(map(fmt,b['prior_interval'])),b['prior_width'],b['top_sign_stable'],
                   b['mean_weak_width'],b['shuffle_shift'],l['projected_target_coverage'],
                   l['depth2_coverage']['token_mass'],l['depth2_coverage']['l2_energy'],
                   l['trace_target'],max(n['replay'].values())]
    table(lines,('单元','事件','Y=1 先验包络','后悔降幅','保留模板','W 维','Z 有效秩','最小非平凡奇异值',
                 '对应排列零阈值','最弱轴秩下界','源折最大标准化剩余矩','C 独立 GMM J p 值',
                 '桥先验 95% 区间','桥先验区间宽','最强对符号稳定','弱空间宽度','同规模 W 置乱位移',
                 'WL 任意深度非空图比例','WL 2-hop 词元保留比例','WL 2-hop L2 能量保留比例',
                 '目标拉普拉斯迹','GINE 回放误差'),mechanism())
    lines.extend([f'主拉普拉斯强度预设为 λ₀={plan["laplacian"]["primary"]:g}。'
                  '桥先验区间以冻结源折主轴与桶为条件。排列零阈值与秩下界分别描述总体独立性与最弱方向。'
                  'J p 值来自独立 C 上的两步 GMM，仅报告强识别且有非退化剩余矩的折。',''])
    lines.extend(['## 盲预测统一评分','',
                  '全部 Q5 按节点数和图 ID 排序后取最高五分位。等预算评分沿用 Mutagenicity 冻结 GINE 预算与 molhiv A 参考池阈值。'
                  '分层对统计以正负图对为分母，同分记半分。molhiv 冻结 WL 分数使用原生 margin 排序，'
                  '此行的校准指标留空。多种子方向以下列每项的种子均值汇总。','',
                  '### 全集、Q5 与同规模评分',''])
    def scores():
        for scope,g in result['scopes'].items():
            for pool,rows in g['scores'].items():
                for name,m in rows.items():
                    yield [scope,pool,name,*(m[k] for k in ('auc','ap','nll','brier','natural_acc','equal_acc')),
                           *(m['same_v'][k] for k in ('auc','positives','pairs','coverage')),
                           m['near_v']['auc'],m['near_v']['pairs'],m['near_v']['coverage']]
    table(lines,('方向','范围','方法','AUC','AP','NLL','Brier','NatAcc','EqAcc','同规模 AUC',
                 '同规模阳性数','同规模异类对','同规模覆盖','近同规模 AUC','近同规模异类对','近同规模覆盖'),scores())
    lines.extend(['### 同容量适配增益与配对区间','',
                  f's_A − s_S 的 95% 区间使用 {plan["bootstrap"]} 次图配对重抽。Mutagenicity 同方向种子共享图 ID 抽样权重。',''])
    table(lines,('方向','范围','载体','指标','适配减源','95% 下限','95% 上限','有效抽样'),
          ([scope,pool,m,key,d['delta'],d['low'],d['high'],d['valid']] for scope,g in result['scopes'].items()
           for pool,p in g['paired_delta'].items() for m,v in p.items() for key,d in v.items()))
    lines.extend([f'## {ORACLE} 有标签容量审计','',
                  '本节允许使用 H 训练折的标签。每个图的折外预测由该图未参与拟合的折生成。'
                  '这些结果仅用于诊断基函数或源重加权容量，禁止引用为 UDA 结果。','',
                  f'### {ORACLE} 折外容量',''])
    table(lines,(ORACLE,'方向','范围','方法','有效单元','AUC','AP','同规模 AUC','近同规模 AUC'),
          ([ORACLE,scope,pool,method,g['oracle_units'],m['auc'],m['ap'],m['same_v']['auc'],m['near_v']['auc']]
           for scope,g in result['scopes'].items() for pool,p in g['diagnostic_oracle'].items() for method,m in p.items()))
    return '\n'.join(lines)


def unit_name(unit):
    return '/'.join(str(unit[k]) for k in ('dataset','backbone','case','seed'))
