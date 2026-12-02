"""Write the Phase A public summary from aggregate metrics and frozen manifests."""
from pathlib import Path
import json

RUN=Path(__file__).resolve().parents[1]/'results/a-3405-native'


def read(name):
    return json.loads((RUN/name).read_bytes())


def report():
    audit=read('audit.json')
    prevalence=read('domain-labels.json')
    source=read('source-score.json')
    if source['frozen_sha256']!=prevalence['frozen_sha256'] or (RUN/'target-score.json').exists():
        raise ValueError('Expected a single native source-only Phase A freeze')
    roles=audit['split']['sizes']
    lines=['# S6 阶段 A · ogbg-molhiv 源验证与数据体检','',
           f"使用原仓库域号。H1 为源域，种子 3405，训练 {roles['train']:,} 图、验证 {roles['val']:,} 图。各基线只训练一次。",'',
           '| 模型 | H1 验证 ROC-AUC | PR-AUC（梯形积分） | AP | 源 ROC-AUC 选中的配置 |',
           '|---|---:|---:|---:|---|']
    for name,display in [('gin','GIN + BN + sum'),('gine','GINE-meanmax 128 + LayerNorm'),('wl','WL-SVM')]:
        obj=read(f'models/{name}/predictions.json')
        metric=source['metrics'][name]['val']
        if name=='wl':
            hp=obj['selected_params']
            setting=f"h={hp['height']}，C={hp['C']:g}，{hp['normalization']}"
        else:
            setting=f"epoch {obj['selected_epoch']}"
        lines.append(f"| {display} | {metric['roc_auc']:.4f} | {metric['pr_auc_trapezoid']:.4f} | {metric['average_precision']:.4f} | {setting} |")
    lines+=['', '| 域 | 图数 | 节点数 min / median / p95 / max | 无向边 min / median / max | 阳性数 | 阳性率 |',
            '|---|---:|---|---|---:|---:|']
    for i in range(4):
        key=f'H{i}'
        row=audit['domains'][key]
        n,m=row['nodes'],row['bonds']
        y=prevalence['domains'][key]
        lines.append(f"| {key} | {y['graphs']:,} | {n['min']:g} / {n['median']:g} / {n['p95']:g} / {n['max']:g} | {m['min']:g} / {m['median']:g} / {m['max']:g} | {y['positives']:,} | {y['positive_fraction']:.2%} |")
    degree=audit['feature_schema']['degree_check']
    top=audit['tokenizer']['top4_atoms']
    atom_numbers=', '.join(str(item['atomic_number']) for item in top)
    lines+=['',f"41,127 张图均覆盖一次，节点总数 {audit['atoms']:,}，无向边 {audit['bonds']:,} 条。四域使用同一批原图 ID 的互斥名单，节点数相同的边界图保留原归属。",'',
            f"H1→H0 降规模，H0 的 A/留出为 {roles['H0_A']:,}/{roles['H0_H']:,}。H1→H3 升规模，H3 的 A/留出为 {roles['H3_A']:,}/{roles['H3_H']:,}。三组模型均已封存两套留出分数。正式阶段 A 只输出 H1 源验证指标；四域阳性率在封存后按完整域独立累计。",'',
            'OGB 原始节点字段按零基下标为 0 原子序数、1 手性、2 总度、3 形式电荷、4 氢数、5 自由基电子数、6 杂化、7 芳香性、8 是否在环。原始边字段为 0 键类型、1 键的立体化学、2 是否共轭。全图神经基线使用原始原子列，GINE 还使用三种键字段及完整图显式邻接度。 [OGB 特征源代码](https://github.com/snap-stanford/ogb/blob/master/ogb/utils/features.py)','',
            f"OGB 第 2 列定义为 RDKit GetTotalDegree()。在 {degree['comparable_with_h']:,} 个可比较原子中，{degree['equal_explicit_plus_num_h']:,} 个满足总度等于显式邻居数加氢数；仅 {degree['fraction_equal_explicit']:.2%} 直接等于显式邻居数。剔除该列后剩余 8 个类别字段，包含环等全图派生属性。严格外生投影只使用原子序数 1 个类别字段。阶段 B 的候选组由源训练集 Top-4 原子序数（本轮为 {atom_numbers}）加 OTHER 的无序端点对及候选键类型构成，已揭示的边可提供键型。",'',
            '阶段 B 尚待确认。H0 内最大图与全数据最大图属于不同压力水平，测试二者时须分别标明域和图规模。','',
            '[实验配置](../../configs/phase_a.json) · [全部体检数据](audit.json) · [源验证指标](source-score.json) · [预测封存记录](FROZEN.json)']
    body='\n'.join(lines)+'\n'
    path=RUN/'report.md'
    if path.exists() and path.read_text()!=body:
        raise ValueError('An existing Phase A report differs')
    if not path.exists():
        path.write_text(body)


if __name__=='__main__':
    report()
