"""Render the Chinese report solely from the already-scored, frozen results."""
from __future__ import annotations

from collections import Counter
from statistics import mean


METHODS = {'gine': 'GINE-meanmax', 'wl': 'WL-SVM', 'mid': '等权秩平均',
           'source': '源端固定', 'ce': '上一版 CE（重构）', 'structure': '无标签结构选择', 'oracle': '监督 Oracle'}
SCALES = ('0', '0.5', '1', '2')
CANDIDATES = ('0.5', '1')
FAMILIES = ('S3', 'S3_alt', 'six')
FAMILY_NAMES = {'S3': 'S3 主切分', 'S3_alt': 'S3 敏感性切分', 'six': 'P1 六方向'}
TRACKS = {'A': 'A（源选模折非独立参考）', 'B': 'B（独立源校准）'}
REASONS = {'reference_budget_degenerate': '参考预算退化', 'source_exchange_class_sparse': '源交换分类格不足5图',
           'source_direction_unresolved': '源方向区间含零', 'source_size_stratum_direction_nonpositive': '源规模层方向非正',
           'target_exchange_sparse': '判断折交换组不足5图', 'source_size_drift_unidentified': '源规模漂移幅度缺少支持',
           'margin_nonpositive': '结构余量非正', 'frozen_gain_nonpositive': '冻结收益下界非正'}


def num(x, places=3):
    return '—' if x is None else f'{x:.{places}f}'


def pct(x):
    return '—' if x is None else f'{100*x:.2f}'


def pn(x):
    return '—' if x is None else f'{x:+.2f}'


def vec(xs, fn=num):
    return ' / '.join(fn(x) if x is not None else '—' for x in xs)


def ci(value):
    return '—' if not value else f'[{pct(value[0])}, {pct(value[1])}]'


def table(out, headings, rows):
    out.append('| ' + ' | '.join(headings) + ' |')
    out.append('|' + '|'.join(['---'] * len(headings)) + '|')
    for row in rows:
        if len(row) != len(headings):
            raise ValueError('Report table/header length mismatch')
        out.append('| ' + ' | '.join(str(x).replace('|', '\\|') for x in row) + ' |')
    out.append('')


def details(out, title):
    out.extend(['<details>', f'<summary>{title}</summary>', ''])


def close(out):
    out.extend(['</details>', ''])


def setting(unit):
    if unit['case'].startswith('S3'):
        return FAMILY_NAMES[unit['case']]
    return ('节点' if unit['split'] == 'node' else '边') + ' P1→' + unit['case']


def family(unit):
    return unit['case'] if unit['case'].startswith('S3') else 'six'


def members(summary, track, fam):
    return [u for u in summary['units'] if u['track'] == track and family(u) == fam]


def avg(units, method, item):
    return mean(u['metrics'][method][item] for u in units)


def diff(units, a, b, item='equal_acc'):
    return 100 * (avg(units, a, item) - avg(units, b, item))


def initials(choices):
    c = Counter(choices)
    return f"{c['gine']} / {c['mid']} / {c['wl']}"


def pairs(summary, track, fam, a, b, metric='equal_acc_delta'):
    iv = summary['intervals'][track + '/' + fam]
    if b == 'gine':
        return iv['pooled'][a][metric]
    record = iv.get('paired', {}).get(a + '-' + b, {})
    return record.get('pooled', {}).get(metric)


def protocol(out, summary):
    units = summary['units']
    s3 = [u for u in units if family(u) == 'S3']
    main = s3[0]
    nfit = main['n_reference'] + main['n_judge']
    nh = main['metrics']['gine']['n']
    out.extend(['## 设计与读表口径', '',
        f'历史 S3 的 {nfit} 张拟合图按图 ID 哈希分为参考折和判断折，另 {nh} 张固定评价图评分。敏感性切分更换哈希盐，两次评价使用同一批图。历史 S2 留出 H 和 S3 评价集均为形成或开发本假设时可见的数据，本次不作为最终独立外部测试集。', '',
        'Track A 复用 S2 冻结权重、核词表与源训练折的 WL 概率映射，在 S3 对冻结 WL 做前向评分。其结构校准使用允许访问的原选模图，统计量只作参考。Track B 先从 P1 排除两种划域全部 H 与 S3 评价图的并集，再按预注册图 ID 划分 60% / 15% / 25% 的训练、选模与独立校准折；两个基模型使用相同的图和种子预算。源端按训练预处理保存的常见节点类型映射 χ，其他类型统一归入剩余类。W 由原图无向边计算，空边图取 1/2。', '',
        '参考折冻结经验中秩、GINE 预测阳性数和截点。两个端点保留原始连续分；中间候选并列时依次使用原 GINE 分与图 ID。冻结截点下按图独立部署；等预算评分对每个留出单元复用 GINE 的自然阳性数 k。AUROC 采用连续评分，同分的正负样本对计半分，和等预算决策的破平规则分别计算。源端固定策略在同一划域及种子的所有目标共用一个系数；Oracle 仅可在判断折中获准读取标签的图上比较三种排名。跨角色重合的图一律从 Oracle 标签授权中排除。', '',
        '结构选择在判断折一次比较两个候选。源折按类别分层抽图，目标折成对抽图，两个候选共享同一批抽取的独立图 ID。方向选择和 J、u、d、d₀、d₁、g_D 的区间采用同时双向 Bonferroni 校正。规模分层以源图规模中位数划分；两层均有每侧每类至少 5 张图时，以两层 dᵧ 的绝对差估计该类工作幅度，否则该幅度未知。两类分别计算。默认幅度下，仅在 e_L 和不平衡惩罚后的冻结收益下界都严格为正且样本支持充足时接受。', '',
        'CE 对照依据设计中的分歧区间和加权结构矩重构。Track B 在独立源图上拟合共享单调 Platt 概率映射，仅用于比较连续插值系数的目标 CE；预测使用原 logit 尺度和零截点。缺少独立校准、分歧类太少或目标矩不支持混合估计时记录不可估并回退。Track A 的 CE 行给出占位回退的分数，其可估计次数为零。', '',
        '单元是一条轨道、一种源划域、一个目标及一个种子。表中的准确率、BA、AUROC 均以百分数显示，变化量用百分点（pp）。跨种子数字是描述性均值，累计 ΔTP 只计算图×种子位置。95% 区间按独立图 ID 同步重采样，并按图所属评价池组合分层；一个图的所有方法与种子共用同一次抽样权重，每次重算等阳性预算。六方向宏平均让每个方向权重相等。', ''])


def core(out, summary):
    out.extend(['## 核心结果', '', 'ΔTP 为相对 GINE 在相同阳性数下多命中的真阳性图数。六方向行的五种子和方向均取等权平均。选择数按基线 / 中间 / WL 排列。', ''])
    rows = []
    for tr in TRACKS:
        for fam in FAMILIES:
            us = members(summary, tr, fam)
            estimated = sum(u['ce']['status'] == 'estimated' for u in us)
            rows.append([TRACKS[tr], FAMILY_NAMES[fam], len(us), num(avg(us,'mid','delta_tp'),2),
                         num(avg(us,'oracle','delta_tp'),2), num(avg(us,'source','delta_tp'),2),
                         num(avg(us,'structure','delta_tp'),2), initials(u['choices']['structure'] for u in us),
                         ci(pairs(summary,tr,fam,'structure','source')), f'{estimated}/{len(us)}'])
    table(out,['轨道','评价','单元','中间 ΔTP','Oracle ΔTP','源固定 ΔTP','结构 ΔTP','结构选择数','结构−源固定 等量 Acc 95% CI（pp）','CE 可估'],rows)
    b = members(summary,'B','six')
    diffs = [diff(b,'structure',base) for base in ('gine','mid','source')]
    out.extend([f'独立源校准轨上，结构选择在六方向的平均等量 Accuracy 为 {pct(avg(b,"structure","equal_acc"))}%，相对 GINE、固定中间排序、源端固定策略分别为 {vec(diffs,pn)} pp。冻结截点下，相对 GINE 的自然 Accuracy 变化为 {pn(diff(b,"structure","gine","natural_acc"))} pp。', ''])


def decisions(out, summary):
    out.extend(['## 设计 §3.7 的五项研究决定', '', '第一项按预设顺序读取 Track A 主切分的独立评价点值，后续机制和源端对照以 Track B 为主。退出表示本轮开发门槛未过。区间反映有限评价图造成的不确定性。', ''])
    a = members(summary, 'A', 'S3')
    b = members(summary, 'B', 'six')
    best = max(('gine','wl'), key=lambda m: avg(a,m,'equal_acc'))
    om, ob = diff(a,'oracle','mid'), diff(a,'oracle',best)
    passes = min(om, ob) > 1e-9
    row1 = ['1 · 监督选择能否越过固定候选', '成立（通过筛查）' if passes else '触发退出',
            f'Oracle−中间 {pn(om)} pp，95% CI {ci(pairs(summary,"A","S3","oracle","mid"))}；'
            f'Oracle−较强端点 {METHODS[best]} {pn(ob)} pp，95% CI {ci(pairs(summary,"A","S3","oracle",best))}。'
            + ('两项评价点值均为正。' if passes else '监督选择未在同一评价上同时超过两者。')]
    aud = [record for u in b for record in u['audit'].values()]
    sparse = sum(min(*r['source']['count_U_y'], *r['source']['count_D_y']) < 5 for r in aud)
    weak = sum(not r['direction_supported'] for r in aud)
    reversal = sum(r['target_labeled']['g_D'] is not None and r['target_labeled']['g_D'] <= 0 for r in aud)
    nsign = sum(r['target_labeled']['g_D'] is not None for r in aud)
    row2 = ['2 · 有监督收益时检验源端结构支持', '触发退出' if passes and (sparse or weak) else '证据不足',
            f'第 1 项{"通过" if passes else "未通过"}。Track B 六方向的 {len(aud)} 个候选单元中，{sparse} 个至少一源交换分类格不足 5 图，{weak} 个源 g_D 未通过方向区间。评价上可估 g_D 的 {nsign} 个中有 {reversal} 个定向后非正。']
    large = [r for r in aud if r['max_extra_drift'] is not None and r['max_extra_drift'] > 0]
    check = [r for r in large if all(x is not None for x in r['drift_exceeded'])]
    bad = sum(any(r['drift_exceeded']) for r in check)
    measurable = [r for r in large if all(r['target_labeled'][key] is not None for key in ('d_0','d_1'))]
    above_jl = sum(max(r['target_labeled']['d_0'], r['target_labeled']['d_1']) > r['target_ci']['J'][0]
                   for r in measurable)
    row3 = ['3 · J 的正余量能否承受同类别偏差漂移', '触发退出' if bad else '证据不足',
            f'{len(large)}/{len(aud)} 个候选的判断折 J 下端超过源偏差上端。其中 H 实测 max(d₀,d₁)>判断折 J_L 的有 {above_jl}/{len(measurable)} 个，'
            f'至少一类 H 实测 dᵧ 超过默认 Dᵧ 的有 {bad}/{len(check)} 个。两项均为有对应读数的候选中的描述性计数。']
    matrix = Counter(r['sign_assessment'] for r in aud)
    mid = sum(u['choices']['structure']=='mid' for u in b)
    has_both = matrix['hit'] > 0 and matrix['true_nonpositive'] > 0
    exact = has_both and not (matrix['miss'] or matrix['false_positive'] or matrix['unknown']) and mid == len(b)
    row4 = ['4 · 符号可靠但选择集中于中间排序', '成立' if exact else '证据不足',
            f'命中 / 漏报 / 误报 / 真非正 / 缺真值为 {vec([matrix[k] for k in ("hit","miss","false_positive","true_nonpositive","unknown")],str)}。'
            f'选择中间排序 {mid}/{len(b)}。报告实际比例；无预注册的“几乎全部”阈值。']
    wins = sum(diff([u for u in b if u['split']==s and u['case']==c],'structure','source')>1e-9
               for s,c in sorted({(u['split'],u['case']) for u in b}))
    better_both = sum(diff([u for u in b if u['split']==s and u['case']==c],'mid','gine')>1e-9 and
                      diff([u for u in b if u['split']==s and u['case']==c],'mid','wl')>1e-9
                      for s,c in sorted({(u['split'],u['case']) for u in b}))
    row5 = ['5 · 能否支持独立迁移上的 GDA 主张','证据不足',
            f'中间排序点值超过两端点 {better_both}/6 个方向；结构胜源固定 {wins}/6 个方向。六方向结构−源固定 '
            f'{pn(diff(b,"structure","source"))} pp，95% CI {ci(pairs(summary,"B","six","structure","source"))}；'
            f'结构相对 GINE 等量 ΔTP/单元为 {num(avg(b,"structure","delta_tp"),2)}。本轮缺少独立外部评价。']
    table(out,['设计观察项','本轮判定','实测依据与适用范围'],[row1,row2,row3,row4,row5])


def comparison(out, summary, ordered):
    out.extend(['## 七组方法与两种评价口径', '', '每行是同一目标的五种子均值。自然阳性数来自逐图冻结截点；k 是等预算预测阳性数。ΔTP Σ 表示五种子累计位置数，和图 ID 重采样时的样本数分别报告。', ''])
    for tr in TRACKS:
        details(out, f'Track {TRACKS[tr]} · S3 两种切分及六方向')
        rows=[]
        for key,group in ordered:
            if key[0] != tr:
                continue
            _,sp,c = key
            fam = c if c.startswith('S3') else 'six'
            for m,label in METHODS.items():
                q = group['methods'][m]
                iv = summary['intervals'][tr+'/'+fam]['per_group'][f'{sp}/{c}/{m}']
                rows.append([setting({'case':c,'split':sp}),label,pct(q['natural_acc']),pct(q['natural_ba']),num(q['n_positive'],1),
                             num(q['k'],1),num(q['delta_tp'],2),q['net_tp_sum_positions'],pct(q['equal_acc']),pct(q['auc']),
                             ci(iv['natural_acc_delta']),ci(iv['equal_acc_delta'])])
        table(out,['评价','方法','自然 Acc %','自然 BA %','自然阳性数','k','ΔTP','ΔTP Σ','等量 Acc %','AUROC %','自然 ΔAcc 95% CI（pp）','等量 ΔAcc 95% CI（pp）'],rows)
        close(out)
    details(out,'六方向及 S3 的跨种子配对比较')
    rows=[]
    for tr in TRACKS:
        for fam in FAMILIES:
            iv=summary['intervals'][tr+'/'+fam]
            us=members(summary,tr,fam)
            for a,b in [('mid','gine'),('mid','wl'),('oracle','mid'),('oracle','wl'),('structure','source')]:
                rows.append([tr,FAMILY_NAMES[fam],iv['unique_graphs'],iv['resamples'],f'{METHODS[a]} − {METHODS[b]}',
                             pn(diff(us,a,b,'natural_acc')),ci(pairs(summary,tr,fam,a,b,'natural_acc_delta')),
                             pn(diff(us,a,b)),ci(pairs(summary,tr,fam,a,b))])
    table(out,['轨','评价','独立图数','图 ID 重采样次数','配对','自然 ΔAcc pp','95% CI（pp）','等量 ΔAcc pp','95% CI（pp）'],rows)
    close(out)


def oracle_report(out, units):
    out.extend(['## 监督诊断的拟合上限与留出兑现量', '',
                '拟合上限为同一获准判断子集上三候选 ΔTP 的最大值，是样本内描述量。留出列使用该次锁定的候选，在另一个图池上按等预算重新评分。S3 主切分和敏感性切分共享评价图。', ''])
    for tr in TRACKS:
        details(out, 'Track ' + TRACKS[tr] + ' · 逐种子选择与独立评价')
        rows=[]
        for u in units:
            if u['track']!=tr:
                continue
            o = u['oracle_fit']
            m = u['metrics']
            rows.append([setting(u),u['seed'],u['n_reference'],u['n_judge'],o['n'],o['k'],vec(o['delta_tp'],str),
                         o['in_sample_ceiling'] if o['in_sample_ceiling'] is not None else '—',o['selected_lambda'],
                         m['gine']['n'],m['mid']['delta_tp'],m['wl']['delta_tp'],m['oracle']['delta_tp'],
                         pct(m['oracle']['equal_acc']),pct(m['oracle']['natural_acc'])])
        table(out,['评价','种子','参考图','判断图','可供 Oracle 标注图','标注池 k','拟合 ΔTP（0 / ½ / 1）','样本内上限','锁定 λ',
                   '留出图数','留出 ΔTP ½','留出 ΔTP 1','留出 ΔTP Oracle','Oracle 等量 Acc %','Oracle 自然 Acc %'],rows)
        close(out)


def selection(out, ordered, units):
    out.extend(['## 漂移敏感性、回退与符号诊断', '',
                '每个方向的计数以种子为单位；同一批图上的种子共享观测。符号诊断把判断折“允许该候选”与留出冻结截点下真实 π_U−π_D>0 配对；真实值为零归为非正，无交换组记缺真值。候选通过数和最终部署数可不同。', ''])
    rows=[]
    for (tr,sp,c),g in ordered:
        us=[u for u in units if (u['track'],u['split'],u['case'])==(tr,sp,c)]
        signs=g['sign_confusion']
        rows.append([TRACKS[tr],setting(us[0]),len(us),pct(1-g['fallback_rate']),pct(g['fallback_rate']),
                     initials(u['choices']['structure'] for u in us),*[signs.get(k,0) for k in ('hit','miss','false_positive','true_nonpositive','unknown')],
                     f"{sum(u['ce']['status']=='estimated' for u in us)}/{len(us)}"])
    table(out,['轨道','方向','种子','结构接受更新 %','回退 %','选 0 / ½ / 1','命中','漏报','误报','真非正','缺真值','CE 可估'],rows)
    details(out,'四档 ε 敏感性曲线 · 系数选择与两种评价口径')
    rows=[]
    for (tr,sp,c),g in ordered:
        us=[u for u in units if (u['track'],u['split'],u['case'])==(tr,sp,c)]
        for k in SCALES:
            choices=[u['choices']['eps_'+k] for u in us]
            q=g['methods']['eps_'+k]
            rows.append([TRACKS[tr],setting(us[0]),k,initials(choices),pct(Counter(choices)['gine']/len(us)),
                         pct(q['natural_acc']),pct(q['natural_ba']),num(q['n_positive'],1),num(q['delta_tp'],2),pct(q['equal_acc']),pct(q['auc'])])
    table(out,['轨道','方向','工作幅度倍数','选 0 / ½ / 1','回退 %','自然 Acc %','自然 BA %','自然阳性数','等量 ΔTP','等量 Acc %','AUROC %'],rows)
    close(out)
    details(out,'CE 和源端固定策略 · 逐单元可用性')
    rows=[]
    for u in units:
        ce=u['ce']; platt=ce['platt'] or {}; sf=u['source_fixed']
        rows.append([TRACKS[u['track']],setting(u),u['seed'],sf['n'],sf['selected_lambda'],
                     '可估' if ce['status']=='estimated' else '不可估，回退',num(ce['alpha']),
                     vec([platt.get('slope'),platt.get('intercept')]),num(ce.get('estimated_ev_y')),
                     num(ce.get('estimated_ce_change'),5),', '.join(ce['reasons']) or '通过'])
    table(out,['轨道','方向','种子','源校准图','源端固定 λ','CE 状态','α','Platt 斜率 / 截距','E[vY]','估计 ΔCE（nat/图）','CE 不可估原因'],rows)
    close(out)


def mechanism(out, units):
    out.extend(['## 逐候选机制审计', '',
                'U、D 指按同一冻结截点相对 GINE 调入、调出的独立图。每项按方向定向为 W 或 1−W。源、判断、留出三折均用同一冻结判决。SD 使用组内样本标准差，SE(J) 为两组均值差的标准误；缺组或重复性不足的读数留空。区间端点与余量保留原 W 单位。', ''])
    for tr in TRACKS:
        items=[(u,k,u['audit'][k]) for u in units if u['track']==tr for k in CANDIDATES]
        details(out,'Track '+TRACKS[tr]+' · 人数、样本方差与判断折统计量')
        rows=[]
        for u,k,r in items:
            pre=[setting(u),u['seed'],k]
            for role,stat in [('源校准',r['source']),('无标签判断 A_j',r['target_J_unlabeled']),('评价 H',r['target_labeled'])]:
                rows.append(pre+[role,stat['n'],stat['n_U'],stat['n_D'],vec(stat.get('count_U_y',[None,None]),str),
                                 vec(stat.get('count_D_y',[None,None]),str),vec([stat['sd_U'],stat['sd_D']]),num(stat['se_J']),num(stat['J']),
                                 vec(stat.get('sd_U_y',[None,None])),vec(stat.get('sd_D_y',[None,None]))])
        table(out,['方向','种子','λ','图池','总图数','调入图数','调出图数','U 类0/1数','D 类0/1数','W SD U/D','SE(J)','J','W SD U 类0/1','W SD D 类0/1'],rows)
        close(out)
        details(out,'Track '+TRACKS[tr]+' · 源与目标类内对比、上界与真实符号')
        rows=[]
        for u,k,r in items:
            src,hold=r['source'],r['target_labeled']
            c=r['default']; source_ci=r['source_ci']
            drift=' / '.join('—' if x is None else '超界' if x else '界内' for x in r['drift_exceeded'])
            assessment={'hit':'命中','miss':'漏报','false_positive':'误报','true_nonpositive':'真非正','unknown':'缺真值'}[r['sign_assessment']]
            rows.append([setting(u),u['seed'],k,'W' if r['orientation']==1 else '1−W',vec([src['g_D'],hold['g_D']]),
                         vec(source_ci['g_D']),vec([src['d_0'],src['d_1']]),vec([hold['d_0'],hold['d_1']]),
                         vec([source_ci[f'd_{y}'][1] for y in (0,1)]),vec(r['epsilon_work']),vec(c['D']),drift,
                         vec([hold['pi_U'],hold['pi_D']]),num(hold['pi_diff']),assessment])
        table(out,['方向','种子','λ','定向','g_D 源/H','源 g_D 区间','源 d₀/d₁','H d₀/d₁','源 D₀⁺/D₁⁺','ε 工作 0/1',
                   '默认 D₀/D₁','H 类0/1越界','H π_U/π_D','H π_U−π_D','符号'],rows)
        close(out)
        details(out,'Track '+TRACKS[tr]+' · 判断折联合区间、漂移余量和四档收益下界')
        rows=[]
        for u,k,r in items:
            p=r['target_J_unlabeled']; intervals=r['target_ci']; d=r['default']
            vals=[u['sensitivity'][scale]['candidates'][k]['gain_lower'] for scale in SCALES]
            rows.append([setting(u),u['seed'],k,num(p['J']),vec(intervals['J']),vec([p['u'],p['d']]),vec(intervals['u']),vec(intervals['d']),
                         num(r['max_extra_drift']),num(d['e_L']),vec(vals),
                         '允许' if d['accepted'] else '回退', '、'.join(REASONS.get(x,x) for x in d['reasons']) or '通过'])
        table(out,['方向','种子','λ','J_T（A_j）','J 同时区间','u/d','u 同时区间','d 同时区间','最大额外漂移','默认 e_L',
                   '收益下界（0 / 0.5 / 1 / 2 倍）','默认判定','原因'],rows)
        close(out)
        details(out,'Track '+TRACKS[tr]+' · 源端规模分层复核')
        rows=[]
        for u,k,r in items:
            for name,st in r['size_strata'].items():
                rows.append([setting(u),u['seed'],k,'≤中位数' if name=='le_median' else '>中位数',st['n'],
                             vec(st['count_U_y'],str),vec(st['count_D_y'],str),num(st['g_D']),vec([st['d_0'],st['d_1']])])
        table(out,['方向','种子','λ','源规模层','图数','调入类0/1数','调出类0/1数','g_D','d₀/d₁'],rows)
        close(out)


def render(summary: dict, elapsed_seconds: float, freeze_sha: str) -> str:
    """Produce the report without loading model outputs, files or labels."""
    if not freeze_sha or summary['frozen_sha256'] != freeze_sha:
        raise ValueError('Scored result and supplied freeze digests differ')
    units=sorted(summary['units'],key=lambda u:(u['track'],FAMILIES.index(family(u)),u['split'],u['case'],u['seed']))
    keys = [(u['track'],u['split'],u['case']) for u in units]
    ordered=[(k,summary['groups']['/'.join(k)]) for k in dict.fromkeys(keys)]
    n=len(units)
    out=['# Mutagenicity 单源 P1 · 直接估计强源排序的净纠错','',
         f'共评分 {n} 个单元，覆盖 Track A、Track B、节点与边划域的六个迁移方向，以及 S3 主切分和敏感性切分。', '',
         f'运行耗时 {elapsed_seconds:,.1f} 秒（{elapsed_seconds/3600:.2f} 小时）。评分与报告核对的联合冻结清单 SHA-256 为 `{freeze_sha}`。', '']
    core(out,summary)
    protocol(out,summary)
    comparison(out,summary,ordered)
    oracle_report(out,units)
    selection(out,ordered,units)
    mechanism(out,units)
    out.extend(['## 复核产物','',
                '联合冻结清单登记拟合权重、参考秩、冻结截点、各系数选择、同时区间和全部留出预测。`unit_tests.log` 记录真实数据运行前的公式和边界测试。`results_summary.json` 保存逐单元完整精度值、拟合与评价结果、机制审计和图 ID 区间。',''])
    decisions(out,summary)
    return '\n'.join(out)
