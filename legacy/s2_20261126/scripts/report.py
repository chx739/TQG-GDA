"""Build the S2 report from the sealed score table without reopening labels."""
import argparse
import csv
from pathlib import Path
from statistics import fmean


from cela.artifacts import digest, output_file, read_json, write_json


NAMES = dict(mutagenicity_edge='Mutagenicity-edge',proteins_edge='PROTEINS-edge')
METHODS = ('full_graph','zero','structural_only','prior_only','prior_calibrated','v2_global')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def number(x, scale=1., places=3):
    return f'{float(x)*scale:.{places}f}' if x not in ('',None) else 'NA'


def report(run, output):
    final = read_json(run/'FINAL.json')
    freeze = run/'FROZEN.json'
    if digest(freeze)!=final['freeze_sha256']:
        raise PermissionError('score manifest references a different freeze')
    for seal in (final,read_json(freeze)):
        for name,value in seal['members'].items():
            if digest(run/name)!=value:
                raise PermissionError(f'archive member changed: {name}')
    all_rows = read_csv(run/'score/metrics.csv')
    paired = read_csv(run/'score/paired.csv')
    if len(all_rows)!=36 or len(paired)!=48:
        raise ValueError('expected scores for six directions and six methods')
    rel = f'results/{run.name}' if output.parent == run.parent.parent else '.'
    lines = ['# S2｜CELA v3 首个正式实验', '',
             'Mutagenicity-edge 和 PROTEINS-edge 各覆盖 M0→M1、M0→M2、M0→M3，种子 3405。每个数据集训练一份 CELA 和一份全图 GINE/GIN + budget，各 100 epoch。六个方向分别在无标签 A 上适配，全部 H 自然后验和判决冻结后统一计分。H 为复用的开发留出集。', '',
             '## 方向等权均值', '', '| 数据集 | 方法 | Accuracy % | BA % | AUROC % | 自然 NLL |',
             '|---|---|---:|---:|---:|---:|']
    grouped = {}
    for setting, title in NAMES.items():
        for m in METHODS:
            values = [x for x in all_rows if x['setting']==setting and x['method']==m]
            if sorted(int(x['target']) for x in values)!=[1,2,3]:
                raise ValueError('missing source/target/method roster')
            averages = {k:fmean(float(x[k]) for x in values) if all(x[k] for x in values) else None
                        for k in ('accuracy','ba','auroc','nll')}
            grouped[setting,m] = averages
            lines.append(f"| {title} | {m} | {number(averages['accuracy'],100)} | {number(averages['ba'],100)} | "
                         f"{number(averages['auroc'],100)} | {number(averages['nll'])} |")

    lines += ['', '## 全部六方向', '',
              '| 数据集 | 方向 | H | 方法 | Accuracy % | BA % | AUROC % | 自然 NLL | 正例预测数／实际数 |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for row in all_rows:
        title = NAMES[row['setting']]
        lines.append(f"| {title} | M0→M{row['target']} | {row['n']} | {row['method']} | "
                     f"{number(row['accuracy'],100)} | {number(row['ba'],100)} | {number(row['auroc'],100)} | "
                     f"{number(row['nll'])} | {row['positives']}／{row['actual_positives']} |")

    lines += ['', '## 同图配对', '',
              '95% 区间以同一 H 的图为单位，固定种子 3405，配对重抽样 2,000 次。等正例数对照以候选预测的正例数为预算，按自然对数优势排名。',
              '', '| 数据集 | 方向 | 候选 − 参照 | Accuracy 差（pp） | 95% 区间（pp） | 纠正／误改 | 等正例数纠正／误改 |',
              '|---|---|---|---:|---:|---:|---:|']
    for row in paired:
        title = NAMES[row['setting']]
        lines.append(f"| {title} | M0→M{row['target']} | {row['left']} − {row['right']} | "
                     f"{float(row['accuracy_pp']):+.3f} | [{float(row['ci_low_pp']):+.3f}, {float(row['ci_high_pp']):+.3f}] | "
                     f"{row['corrected']}／{row['harmed']} | {row['same_corrected']}／{row['same_harmed']} |")

    lines += ['', '## 源验证与结构诊断', '',
              '| 数据集 | 源模型 | 最佳 epoch | 自然 CE | Accuracy % | 总 epochs | 训练墙钟时间（分钟） |',
              '|---|---|---:|---:|---:|---:|---:|']
    for setting,title in NAMES.items():
        for model in ('full_graph','cela'):
            val = read_json(run/setting/model/'history.json')
            e = val['best_epoch']
            best = val['history'][e-1]
            epochs = len(val['history'])
            if epochs!=100 or min(val['history'],key=lambda row:(row['ce'],row['epoch']))!=best:
                raise ValueError('source checkpoint does not satisfy the registered selection')
            minutes = sum(row["seconds"] for row in val["history"]) / 60
            lines.append(f"| {title} | {model} | {e} | {best['ce']:.5f} | {100*best['accuracy']:.2f} | {epochs} | {minutes:.2f} |")

    lines += ['', '| 数据集 | 方向 | A 分量数／结构维数 | A 条件 NLL（零／拟合） | prior_only／full 的 ν₁−ν₀ | H 结构变化最大绝对 log-odds | 结构／全局最大 log 后验差 |',
                '|---|---|---:|---:|---:|---:|---:|']
    for setting,title in NAMES.items():
        for target in (1,2,3):
            base = run/setting/f'M{target}'
            a = read_json(base/'adaptation.json')
            h = read_json(base/'predictions.json')
            shape = a['diagnostics']['structure']
            shift = []
            for row in h['records']:
                x,y = (row['log_probability'][k] for k in ('structural_only','zero'))
                shift.append((x[1]-x[0])-(y[1]-y[0]))
            nu = [a['modes'][k]['nu'] for k in ('prior_only','prior_calibrated')]
            lines.append(f"| {title} | M0→M{target} | {len(shape['components'])}／{shape['effective_dimension']} | "
                         f"{shape['conditional_nll_zero']:.4f}／{shape['conditional_nll_fitted']:.4f} | "
                         f"{nu[0][1]-nu[0][0]:+.4f}／{nu[1][1]-nu[1][0]:+.4f} | {max(map(abs,shift)):.5g} | "
                         f"{h['structural_global_max_logp_difference']:.3g} |")

    lines += ['', '## CPU 资源预检', '',
              'GPU 驱动不可用，正式 CELA 每个数据集使用 16 个 CPU 工作进程，每进程 1 线程。预检为单图前向和反向的进程峰值 RSS。', '',
              '| 数据集 | 源训练图 | 节点数 | 边数 | 秒 | 进程峰值 RSS（GiB） |',
              '|---|---|---:|---:|---:|---:|']
    for setting,title in NAMES.items():
        for row in read_json(run/setting/'preflight.json'):
            lines.append(f"| {title} | {row['quantile']} | {row['nodes']} | {row['edges']} | {row['seconds']:.3f} | "
                         f"{row['peak_rss_kib']/1024**2:.2f} |")

    lines += ['', '## 结果范围', '']
    for setting,title in NAMES.items():
        g = {m:grouped[setting,m]['accuracy'] for m in METHODS}
        delta = (lambda a,b:100*(g[a]-g[b]))
        lines.append(
            f"- **{title}**。全图源起点 {100*g['full_graph']:.2f}%，CELA zero {100*g['zero']:.2f}%。"
            f"结构更新对 zero {delta('structural_only','zero'):+.2f} pp，完整方法对 prior_only "
            f"{delta('prior_calibrated','prior_only'):+.2f} pp、对全图源基线 {delta('prior_calibrated','full_graph'):+.2f} pp。")
    lines += ['', '三个方向共享各自数据集的 M0 训练。区间描述这些图上的配对变化，种子间稳定性与其他源域仍待检验。',
              '', f'[冻结清单]({rel}/FROZEN.json) · [评分封存]({rel}/FINAL.json) · '
              f'[指标表]({rel}/score/metrics.csv) · [配对和等正例数统计]({rel}/score/paired.csv) · [日志]({rel}/logs/)', '']
    with output_file(output) as tmp:
        tmp.write_text('\n'.join(lines),encoding='utf-8')
    summaries = {setting:{m:grouped[setting,m] for m in METHODS} for setting in NAMES}
    write_json(run/'summary.json',summaries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    report(a.run.resolve(),a.output.resolve())


if __name__ == '__main__':
    main()
