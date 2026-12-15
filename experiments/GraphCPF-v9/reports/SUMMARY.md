# GraphCPF-v9 结果索引

首轮按[设计 §1.1](../docs/EXPERIMENT_DESIGN.md)逐集裁决。仅在独立复算后登记结果和分析链接。未触发的扩展不填成绩。

| 数据集 | 任务 | 主指标 | Full | SourceOnly | 配对差及 95% CI | 复算状态 |
|---|---|---|---|---|---|---|
| [Mutagenicity](Mutagenicity/REPORT.md) · [分析](Mutagenicity/ANALYSIS.md) | Edge Shift | ACC % | 71.0819 | 71.7277 | −0.6458 [−1.1506, −0.0358] | [36 单元复算通过](Mutagenicity/archive.json) |
| [NCI1](NCI1/REPORT.md) · [分析](NCI1/ANALYSIS.md) | Edge Shift | ACC % | 61.9495 | 62.1686 | −0.2191 [−0.7352, +0.2729] | [36 单元复算通过](NCI1/archive.json) |

每集 432 组预测，历史评分回放最大误差均为 0。两集在 GPU 0 和 3 顺序执行，分别耗时 525.067 秒和 493.990 秒。Q1 在 Mutagenicity 上退化，在 NCI1 上区间跨零。按设计 §7 停止，两集均不追加分支。

## 已归档的前置探索

[冻结主干的池化与线性读出对照](../frozen-readout/README.md)覆盖 Mutagenicity、NCI1 和 PROTEINS。六份收据、原始评分、复查脚本和[逐单元工作簿](../frozen-readout/reports/R0-R19.xlsx)单独保存。R0–R19 分数不计入上表的 V9 主比较。
