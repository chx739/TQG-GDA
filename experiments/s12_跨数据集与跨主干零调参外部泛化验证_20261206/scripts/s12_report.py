"""Objective ledger REPORT.md generator for S12 cross-dataset & cross-backbone generalization."""
from __future__ import annotations

from s12_io import ACTIVE_METHODS, VIEWS, ZERO_METHODS


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return 'N/A'
    try:
        if v != v:
            return 'NaN'
        return f'{float(v):.{digits}f}'
    except Exception:
        return str(v)


def _fmt_pp(v) -> str:
    if v is None or v != v:
        return 'NaN'
    return f'{float(v) * 100:+.2f} pp'


def _code(value) -> str:
    escaped = str(value).replace('|', chr(92) + '|')
    return f'`{escaped}`'


def render_report(agg: dict, plan: dict) -> str:
    k_main = f'K{int(plan["p2"]["budget"])}'
    lines = [
        '# S12 客观实验台账：跨数据集与跨主干零调参外部泛化验证（P2）',
        '',
        f'- **Blind Manifest SHA-256**: `{agg["blind_sha256"]}`',
        f'- **总实验单元数**: `{agg["n_units"]}`（3 个新数据集 × 2 方向 × 3 主干 × 3 种子 + `molhiv H3` × 2 新主干 × 3 种子）',
        f'- **P2 预注册门槛总判定**: `{"PASS" if agg["p2_gate"]["all_passed"] else "PARTIAL/CHECK"}`',
        '',
        '## 1. 预注册 P2 门槛结果',
        '',
    ]

    p2 = agg['p2_gate']
    lines.append(f'- **P2-1（3 新数据集宏观胜出，{k_main}）**: `{"PASS" if p2["P2_1_cross_dataset_macro"]["passed"] else "FAIL"}`')
    for view in VIEWS:
        vv = p2['P2_1_cross_dataset_macro']['views'][view]
        lines.append(
            f'  - `{view}`: `ad_v2_dir_anchored={_fmt(vv["ad_v2_dir_anchored"])}` '
            f'(vs `gnn_raw` {_fmt_pp(vv["vs_gnn_raw"])}, vs `fixed_fusion` {_fmt_pp(vv["vs_fixed_fusion"])}, '
            f'vs `random_dfr` {_fmt_pp(vv["vs_random_dfr"])}, vs `simatta_dfr` {_fmt_pp(vv["vs_simatta_dfr"])})'
        )

    lines.append(f'- **P2-2（跨主干一致性 GCN/GIN/GINE，{k_main} single）**: `{"PASS" if p2["P2_2_cross_backbone"]["passed"] else "FAIL"}`')
    for bb, bv in p2['P2_2_cross_backbone']['backbones'].items():
        lines.append(
            f'  - `{bb}`: `AUC={_fmt(bv["auc"])}` (vs `gnn_raw` {_fmt_pp(bv["vs_gnn_raw"])}, '
            f'vs `dir_source_anchor|S` {_fmt_pp(bv["vs_dir_anchor"])}) -> `{"PASS" if bv["passed"] else "FAIL"}`'
        )

    lines.append(f'- **P2-3（molhiv H3 稀有阳性跨主干 GCN/GIN，{k_main} single）**: `{"PASS" if p2["P2_3_molhiv_rare_pos"]["passed"] else "FAIL"}`')
    for bb, bv in p2['P2_3_molhiv_rare_pos']['backbones'].items():
        lines.append(
            f'  - `{bb}`: `AUC={_fmt(bv["auc"])}`, 富集率 `{_fmt(bv["enrichment"], 2)}×` '
            f'(vs `gnn_raw` {_fmt_pp(bv["vs_gnn_raw"])}, vs `fixed_fusion` {_fmt_pp(bv["vs_fixed_fusion"])}, '
            f'vs `simatta_dfr` {_fmt_pp(bv["vs_simatta_dfr"])}) -> `{"PASS" if bv["passed"] else "FAIL"}`'
        )

    lines.append(f'- **P2-4（双方向安全性 up/down，{k_main} single）**: `{"PASS" if p2["P2_4_bidirectional_safety"]["passed"] else "FAIL"}`')
    for d, dv in p2['P2_4_bidirectional_safety']['directions'].items():
        lines.append(
            f'  - `{d}`: `AUC={_fmt(dv["auc"])}` (vs `dir_source_anchor|S` {_fmt_pp(dv["vs_dir_anchor"])}) -> `{"PASS" if dv["passed"] else "FAIL"}`'
        )

    # Section 2: Macro table across budgets on 3 new datasets
    lines.extend(['', '## 2. 3 个全新数据集（NCI1 / DD / molbbbp，54 单元）宏观汇总（ROC-AUC）', ''])
    for view in VIEWS:
        lines.append(f'### View: `{view}`')
        lines.append('')
        budget_heads = ' | '.join(f'K={int(k)}' for k in plan['budgets'])
        lines.append(f'| 方法 | K=0 | {budget_heads} |')
        lines.append('|---|' + '---:|' * (len(plan['budgets']) + 1))
        v = agg['summary']['new_3_datasets']['views'][view]
        for meth in ZERO_METHODS:
            lines.append(f'| {_code(meth)} | {_fmt(v["zero"][meth]["auc"])} | '
                         + ' | '.join('—' for _ in plan['budgets']) + ' |')
        for meth in ACTIVE_METHODS:
            vals = [_fmt(v['active'][f'K{int(k)}'][meth]['auc']) for k in plan['budgets']]
            lines.append(f'| {_code(meth)} | — | {" | ".join(vals)} |')
        lines.append('')

    # Section 3: Breakdown by backbone & direction
    lines.extend(['## 3. 按主干（GCN / GIN / GINE）与偏移方向（up / down）拆解（K=20, single & +WL）', ''])
    lines.append('| 分组 | 视图 | `gnn_raw` | `tent` | `fixed_fusion` | `dir_anchor` | `random_dfr` | `simatta_dfr` | `ad_v2_dir_anchored` | `ad_v2_unified` |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    groups = (
        [(f'backbone:{bb} (new3)', agg['by_backbone_new'][bb]) for bb in ('gcn', 'gin', 'gine') if bb in agg['by_backbone_new']]
        + [(f'dir:{d} (new3)', agg['by_direction_new'][d]) for d in ('up', 'down') if d in agg['by_direction_new']]
        + [(f'dataset:{ds}', agg['by_dataset'][ds]) for ds in ('NCI1', 'DD', 'molbbbp', 'molhiv') if ds in agg['by_dataset']]
    )
    for gname, gdoc in groups:
        for view in VIEWS:
            v = gdoc['views'][view]
            a = v['active'][k_main]
            z = v['zero']
            lines.append(
                f'| {gname} | `{view}` | {_fmt(z["gnn_raw"]["auc"])} | {_fmt(z["tent"]["auc"])} | '
                f'{_fmt(z["fixed_fusion"]["auc"])} | {_fmt(z["dir_source_anchor|S"]["auc"])} | '
                f'{_fmt(a["random_dfr"]["auc"])} | {_fmt(a["simatta_dfr"]["auc"])} | '
                f'**{_fmt(a["ad_v2_dir_anchored"]["auc"])}** | {_fmt(a["ad_v2_unified"]["auc"])} |'
            )

    # Section 4: Complete 20-scope ledger (single & wl at K=20)
    lines.extend(['', '## 4. 全 20 个 Scope（Dataset / Direction / Backbone，3 种子均值，K=20）明细', ''])
    lines.append('| Scope | View | `gnn_raw` | `tent` | `fixed_fus` | `dir_anc` | `rand_dfr` | `sim_dfr` | `ad_v2_dir` | `AUC_=V` | `div_fb` | `enr(K20)` |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for sc, sdoc in sorted(agg['by_scope'].items()):
        for view in VIEWS:
            v = sdoc['views'][view]
            z = v['zero']
            a = v['active'][k_main]
            lines.append(
                f'| `{sc}` | `{view}` | {_fmt(z["gnn_raw"]["auc"])} | {_fmt(z["tent"]["auc"])} | '
                f'{_fmt(z["fixed_fusion"]["auc"])} | {_fmt(z["dir_source_anchor|S"]["auc"])} | '
                f'{_fmt(a["random_dfr"]["auc"])} | {_fmt(a["simatta_dfr"]["auc"])} | '
                f'**{_fmt(a["ad_v2_dir_anchored"]["auc"])}** | {_fmt(a["ad_v2_dir_anchored"]["same_v_auc"])} | '
                f'{_fmt(sdoc["div0_fallbacks_mean"], 2)} | {_fmt(sdoc["enrichment_K20"]["ad_v2_query"]["enrichment_mean"], 2)}× |'
            )

    return '\n'.join(lines) + '\n'
