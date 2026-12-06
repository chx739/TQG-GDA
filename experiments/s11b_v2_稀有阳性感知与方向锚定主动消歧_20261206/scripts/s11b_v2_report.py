"""Summarize paired active-disambiguation diagnostics, evaluate P1 gate, and render REPORT.md."""
from collections import defaultdict

import numpy as np
from scipy.stats import hypergeom

from s11b_v2_io import ANCHORS, COMPARATORS, MAIN, QUERY_METHODS, cohorts, methods, tag, units
from s11b_v2_eval import comparisons, grouped_points, seed_stats


def enrichment_p(total, n, positives, budget, hits, alpha=.05):
    """Conservative one-sided tail using a finite-pool upper confidence bound."""
    if n <= 0:
        return None
    lo, hi = positives, total - n + positives
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if hypergeom.cdf(positives, total, mid, n) >= alpha / 2:
            lo = mid
        else:
            hi = mid - 1
    return min(1., alpha / 2 + float(hypergeom.sf(hits - 1, total, lo, budget)))


def query_stats(metas, plan):
    result = {}
    groups = defaultdict(list)
    for strategy, k, seed in cohorts(plan):
        groups[strategy, k].append(seed)
    for (strategy, k), seeds in groups.items():
        subsets = [[m['queries'][f'{strategy}__K{k}__R{s}'] for m in metas] for s in seeds]
        hit = [float(np.mean([row['queried_positives'] for row in rows])) for rows in subsets]
        rates = [m['random_reference'][str(k)]['positives'] / m['random_reference'][str(k)]['n'] for m in metas]
        base = float(np.mean(rates))
        pvalues = [
            enrichment_p(m['eligible'], ref['n'], ref['positives'], k, q['queried_positives'])
            for m, q in zip(metas, subsets[0], strict=True)
            for ref in [m['random_reference'][str(k)]]
        ]
        updated = {}
        for method in QUERY_METHODS[strategy]:
            rows = [row['updates'][method] for series in subsets for row in series]
            updated[method] = dict(
                fallback_rate=float(np.mean([row.get('fallback', False) for row in rows])),
                mu=seed_stats([row.get('mu') for row in rows]),
                beta=seed_stats([row.get('beta') for row in rows]),
                kl=seed_stats([row.get('kl') for row in rows]),
                weights=np.mean([row['weights'] for row in rows], axis=0).tolist()
                if 'weights' in rows[0] else None,
            )
        primary_sizes = [m['query_sizes'][f'{strategy}__K{k}__R{seeds[0]}'] for m in metas]
        result[f'{strategy}__K{k}'] = dict(
            primary=hit[0],
            hits=seed_stats(hit),
            hit_rate=float(np.mean(hit)) / k,
            primary_hit_rate=float(hit[0]) / k,
            eligible_fraction=float(np.mean([k / m['eligible'] for m in metas])),
            full_a_fraction=float(np.mean([k / m['n_a'] for m in metas])),
            distinct_sizes=float(np.mean([len(set(v)) for v in primary_sizes])),
            random_rate=base,
            primary_enrichment=float(hit[0]) / (k * base) if base else None,
            enrichment=float(np.mean(hit)) / (k * base) if base else None,
            p=max(pvalues) if all(p is not None for p in pvalues) else None,
            by_seed={str(s): v for s, v in zip(seeds, hit, strict=True)},
            updates=updated,
        )
    return result


def macro_table(scopes, plan):
    """Objective macro-average AUC across all scopes and molhiv H3 mean AUC."""
    all_scopes = sorted(scopes)
    h3_scopes = [s for s in all_scopes if s.startswith('mol/') and s.endswith('/H3')]
    grid = sorted({(m, k, v) for m, k, _, v in methods(plan)}, key=lambda r: (r[1], r[0], r[2]))
    out = {}
    for m, k, view in grid:
        t = tag(m, k, 0, view)
        field = 'mean' if m in ('random_dfr', 'simatta_dfr') else 'primary'
        vals_all = [scopes[s]['all']['points'][t]['auc'][field] for s in all_scopes]
        vals_h3 = [scopes[s]['all']['points'][t]['auc'][field] for s in h3_scopes]
        out[t] = dict(
            which=field,
            macro_auc=float(np.mean(vals_all)) if vals_all and all(v is not None for v in vals_all) else None,
            h3_mean_auc=float(np.mean(vals_h3)) if vals_h3 and all(v is not None for v in vals_h3) else None,
        )
    return out


def p1(scopes, plan):
    p = plan['p1']
    k0 = p['budget']
    expected_mol_h3 = [f'mol/{b}/H3' for b in plan['molhiv']['backbones'] if 'H3' in plan['molhiv']['cases']]
    expected_mut = [
        f'mut/{s}/{c}' for s in plan['mutagenicity']['splits'] for c in plan['mutagenicity']['cases']
    ]
    expected_mol_h0 = [f'mol/{b}/H0' for b in plan['molhiv']['backbones'] if 'H0' in plan['molhiv']['cases']]
    expected_p3 = [f'mut/{s}/P3' for s in plan['mutagenicity']['splits'] if 'P3' in plan['mutagenicity']['cases']]
    expected_all = expected_mut + expected_mol_h0 + expected_mol_h3

    rows = {}
    for method in MAIN:
        for view in ('single', 'wl'):
            t20 = tag(method, k0, 0, view)
            values = {}

            def get(scope, sub, table, key, metric, field, ref=None):
                row = scopes.get(scope, {}).get(sub, {}).get(table, {}).get(key, {})
                if ref is not None:
                    row = row.get(ref, {})
                return row.get(metric, {}).get(field)

            def check(key, x, cut, strict=False):
                values[key] = x
                return x is not None and (x > cut if strict else x >= cut)

            # Condition 1: K=20 breakthrough on molhiv H3
            c1 = []
            if 'mol/full_gine/H3' in expected_mol_h3:
                s_full = 'mol/full_gine/H3'
                c1.extend((
                    check('full_h3_auc', get(s_full, 'all', 'points', t20, 'auc', 'primary'), p['full_auc']),
                    check('full_h3_q5_auc', get(s_full, 'Q5', 'points', t20, 'auc', 'primary'), p['full_q5']),
                    check('full_h3_vs_fixed_low',
                          get(s_full, 'all', 'paired', t20, 'auc', 'low', 'fixed_fusion'), 0., True),
                    check('full_h3_vs_s10a_prior',
                          get(s_full, 'all', 'points', t20, 'auc', 'primary'), p['previous_full'], True),
                ))
            if 'mol/strict_gine/H3' in expected_mol_h3:
                s_strict = 'mol/strict_gine/H3'
                c1.extend((
                    check('strict_h3_auc', get(s_strict, 'all', 'points', t20, 'auc', 'primary'), p['strict_auc']),
                    check('strict_h3_q5_auc', get(s_strict, 'Q5', 'points', t20, 'auc', 'primary'), p['strict_q5']),
                    check('strict_h3_vs_fixed_low',
                          get(s_strict, 'all', 'paired', t20, 'auc', 'low', 'fixed_fusion'), 0., True),
                    check('strict_h3_vs_s10a_prior',
                          get(s_strict, 'all', 'points', t20, 'auc', 'primary'), p['previous_strict'], True),
                ))

            # Condition 2: Rare-positive enrichment & macro-AUC superiority over all active baselines
            c2 = []
            for scope in expected_mol_h3:
                q_row = scopes.get(scope, {}).get('queries', {}).get(f'ad_v2_query__K{k0}', {})
                r_row = scopes.get(scope, {}).get('queries', {}).get(f'random__K{k0}', {})
                prim_hits = q_row.get('primary')
                rand_mean = r_row.get('hits', {}).get('mean')
                enrich = q_row.get('primary_enrichment')
                values[f'{scope}/K{k0}/primary_hits'] = prim_hits
                values[f'{scope}/K{k0}/random_mean_hits'] = rand_mean
                c2.append(prim_hits is not None and rand_mean is not None and prim_hits > rand_mean)
                c2.append(check(f'{scope}/K{k0}/primary_enrichment', enrich, p['min_enrichment']))

            for kb in p['macro_budgets']:
                tk = tag(method, kb, 0, view)
                m_vals = [get(s, 'all', 'points', tk, 'auc', 'primary') for s in expected_all]
                m_macro = float(np.mean(m_vals)) if m_vals and all(x is not None for x in m_vals) else None
                values[f'macro_auc/K{kb}'] = m_macro
                for comp in COMPARATORS:
                    ck = tag(comp, kb, 0, view)
                    c_field = 'mean' if comp in ('random_dfr', 'simatta_dfr') else 'primary'
                    c_vals = [get(s, 'all', 'points', ck, 'auc', c_field) for s in expected_all]
                    c_macro = float(np.mean(c_vals)) if c_vals and all(x is not None for x in c_vals) else None
                    values[f'macro_auc/K{kb}/{comp}'] = c_macro
                    diff = (m_macro - c_macro) if (m_macro is not None and c_macro is not None) else None
                    c2.append(check(f'macro_gain/K{kb}/vs_{comp}', diff, 0., True))
                if expected_mol_h3:
                    mh3_vals = [get(s, 'all', 'points', tk, 'auc', 'primary') for s in expected_mol_h3]
                    sh3_vals = [
                        get(s, 'all', 'points', tag('simatta_dfr', kb, 0, view), 'auc', 'mean')
                        for s in expected_mol_h3
                    ]
                    h3_diff = (
                        float(np.mean(mh3_vals) - np.mean(sh3_vals))
                        if all(x is not None for x in mh3_vals + sh3_vals) else None
                    )
                    c2.append(check(f'h3_mean_diff/K{kb}/vs_simatta_dfr', h3_diff, p['h3_simatta_margin']))

            # Condition 3: Zero negative transfer across Mutagenicity + molhiv H0 & positive gain on P3
            c3 = []
            for s in expected_mut + expected_mol_h0:
                c3.append(check(
                    f'{s}/vs_fixed_delta',
                    get(s, 'all', 'paired', t20, 'auc', 'delta', 'fixed_fusion'),
                    p['point_noninferiority'],
                ))
            for s in expected_mut:
                c3.append(check(
                    f'{s}/vs_fixed_low',
                    get(s, 'all', 'paired', t20, 'auc', 'low', 'fixed_fusion'),
                    p['mut_ci_lower'],
                ))
            for s in expected_p3:
                c3.append(check(
                    f'{s}/p3_positive_gain',
                    get(s, 'all', 'paired', t20, 'auc', 'delta', 'fixed_fusion'),
                    0.,
                    True,
                ))

            conditions = dict(
                breakthrough=bool(c1) and all(c1),
                active_advantage=bool(c2) and all(c2),
                noninferiority=bool(c3) and all(c3),
            )
            rows[t20] = dict(**conditions, passed=all(conditions.values()), evidence=values)

    return dict(passed=any(row['passed'] for row in rows.values()), methods=rows)


def summarize(plan, metas, per_unit, draws, token):
    groups = defaultdict(list)
    for u in units(plan):
        groups[f'{u.dataset}/{u.backbone}/{u.case}'].append(u.name)
    scopes = {}
    for key, names in groups.items():
        row = [per_unit[n] for n in names]
        boot = [draws[n] for n in names]
        notes = [metas[n] for n in names]
        parts = {}
        for sub in row[0]['pools']:
            part = grouped_points(row, sub, plan)
            parts[sub] = dict(points=part, paired=comparisons(key, part, boot, sub, plan))
        parts['queries'] = query_stats(notes, plan)
        parts['eligible'] = [m['eligible'] for m in notes]
        parts['delta_size'] = [m['groups']['delta_size'] for m in notes]
        parts['up_scale'] = [m['groups']['up_scale'] for m in notes]
        parts['same_v_mean_abs_rank_correlation'] = [m['hyp']['0']['mean_abs_rank_corr'] for m in notes]
        parts['exact_size_mean_abs_rank_correlation'] = [m['hyp']['0']['exact_abs_rank_corr'] for m in notes]
        parts['unique_heads'] = [m['hyp']['0']['unique_heads'] for m in notes]
        parts['effective_classes'] = [m['hyp']['0']['effective_classes'] for m in notes]
        parts['div_fallback_count'] = [m['hyp']['0']['fallback_count'] for m in notes]
        parts['wl_zero_rows'] = [m['groups']['wl_zero_rows'] for m in notes]
        scopes[key] = parts
    macro = macro_table(scopes, plan)
    aggregate = dict(
        schema=1,
        blind_sha256=token,
        independent_test=False,
        macro=macro,
        scopes=scopes,
        gate=p1(scopes, plan),
    )
    summary = dict(**aggregate, units={n: dict(blind=metas[n], evaluation=per_unit[n]) for n in per_unit})
    return summary, aggregate


def number(value):
    return '—' if value is None else f'{value:.4f}'


def triple(row):
    return ' / '.join(number(row[k]) for k in ('mean', 'sd', 'p10'))


def render(aggregate):
    gate = aggregate['gate']
    status = {True: 'PASS', False: 'FAIL'}
    lines = [
        '# S11B-v2 稀有阳性感知与方向锚定主动消歧数据账本',
        '',
        '**[PRE-GATE DIAGNOSTIC]**',
        '',
        f'**P1 总判定: {status[gate["passed"]]}**',
        '',
        '| 主方法与视图 | 条件 1 (K=20 突破 H3 天花板) | 条件 2 (主动基线优势与阳性富集) | 条件 3 (零负迁移与 P3 正增益) | 总判定 |',
        '| --- | --- | --- | --- | --- |',
    ]
    for name, row in sorted(gate['methods'].items()):
        lines.append(
            '| ' + name + ' | ' + ' | '.join(
                status[row[k]] for k in ('breakthrough', 'active_advantage', 'noninferiority', 'passed')
            ) + ' |'
        )

    lines += [
        '',
        '## 全方向宏平均 AUC 与 H3 均值账本',
        '',
        '| 方法 | 统计口径 | 全方向宏平均 AUC | molhiv H3 均值 AUC |',
        '| --- | --- | --- | --- |',
    ]
    for key, row in aggregate['macro'].items():
        esc = key.replace('|', '\\|')
        lines.append(
            f'| {esc} | {row["which"]} | {number(row["macro_auc"])} | {number(row["h3_mean_auc"])} |'
        )

    lines += [
        '',
        '## 无标签假设集、方向门控与受审计查询明细',
        '',
    ]
    for scope, parts in sorted(aggregate['scopes'].items()):
        corr = ', '.join(number(v) for v in parts['same_v_mean_abs_rank_correlation'])
        exact = ', '.join(number(v) for v in parts['exact_size_mean_abs_rank_correlation'])
        unique = ', '.join(map(str, parts['unique_heads']))
        eff_cls = ', '.join(map(str, parts['effective_classes']))
        fb_cnt = ', '.join(map(str, parts['div_fallback_count']))
        zeros = ', '.join(map(str, parts['wl_zero_rows']))
        deltas = ', '.join(f'{v:+.1f}' for v in parts['delta_size'])
        gates = ', '.join('up(sw_wl)' if v else 'down(ridge)' for v in parts['up_scale'])
        lines += [
            f'### {scope}',
            '',
            f'可查询池大小 {", ".join(map(str, parts["eligible"]))}；规模差中位数 Δ_size = {deltas}（门控: {gates}）；'
            f'divdis_v2 回退头数 {fb_cnt}，有效等价类 {eff_cls}，互异秩头 {unique}；'
            f'规模桶秩相关 {corr}，精确同规模秩相关 {exact}，WL 零向量数 {zeros}。',
            '',
            '| 查询批次 | 阳性数均值 / SD / p10 | 主种子阳性数 | 主种子阳性率 | 随机参考率 | 主种子富集倍数 | 种子均富集倍数 | 单侧 p | K/全 A | K/可查询 A | 覆盖规模数 |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
        ]
        for name, row in sorted(parts['queries'].items(), key=lambda p: (int(p[0].split('__K')[1]), p[0])):
            lines.append(
                f'| {name} | {triple(row["hits"])} | ' + ' | '.join(
                    number(row[k]) for k in (
                        'primary',
                        'primary_hit_rate',
                        'random_rate',
                        'primary_enrichment',
                        'enrichment',
                        'p',
                        'full_a_fraction',
                        'eligible_fraction',
                        'distinct_sizes',
                    )
                ) + ' |'
            )
        lines += [
            '',
            '| 查询批次 | 更新器 | 回退率 | mu 均值 | beta 均值 | KL 均值 | 平均头权重（备案顺序） |',
            '| --- | --- | --- | --- | --- | --- | --- |',
        ]
        for name, row in sorted(parts['queries'].items(), key=lambda p: (int(p[0].split('__K')[1]), p[0])):
            for method, v in sorted(row['updates'].items()):
                weights = ', '.join(number(x) for x in v['weights']) if v['weights'] is not None else '—'
                lines.append(
                    f'| {name} | {method} | {number(v["fallback_rate"])} | '
                    f'{number(v["mu"]["mean"])} | {number(v["beta"]["mean"])} | '
                    f'{number(v["kl"]["mean"])} | {weights} |'
                )
        lines.append('')

    lines += [
        '## 封存后盲预测全指标与同步配对区间',
        '',
    ]
    for scope, parts in sorted(aggregate['scopes'].items()):
        for subset in ('all', 'Q5'):
            if subset not in parts:
                continue
            part = parts[subset]
            lines += [
                f'### {scope} · {subset}',
                '',
                '| 方法 | 主种子 AUC | AUC (mean / sd / p10) | AP | 同节点数 AUC | 近同规模 AUC | NLL | Brier |',
                '| --- | --- | --- | --- | --- | --- | --- | --- |',
            ]
            for key, stats in sorted(part['points'].items(), key=lambda p: (int(p[0].split('__')[1][1:]), p[0])):
                name = key.replace('|', '\\|')
                lines.append(
                    f'| {name} | {number(stats["auc"]["primary"])} | ' + ' | '.join(
                        triple(stats[m]) for m in ('auc', 'ap', 'same_v', 'near_v', 'nll', 'brier')
                    ) + ' |'
                )
            lines += [
                '',
                '| 方法 | 配对参照 | 指标 | 差值 | 95% 下界 | 95% 上界 | 有效重采样 |',
                '| --- | --- | --- | --- | --- | --- | --- |',
            ]
            for key, comparators in sorted(part['paired'].items()):
                for ref, metric_map in sorted(comparators.items()):
                    for metric, pair in sorted(metric_map.items()):
                        name, reference = [s.replace('|', '\\|') for s in (key, ref)]
                        lines.append(
                            f'| {name} | {reference} | {metric} | ' + ' | '.join(
                                number(pair[x]) for x in ('delta', 'low', 'high')
                            ) + f' | {pair["valid"]} |'
                        )
            lines.append('')
    return '\n'.join(lines) + '\n'
