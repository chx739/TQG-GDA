# V23 结果总览

开发实验 `gcpf23-1222-1425` 已完成。六个划分共 120 个源任务包，按划分分别报告。主实验和超参搜索涉及的 36 份聚合表均与三端[独立复算收据](EVIDENCE.md)一致。

[方法入口](../README.md) · [设计问题](DESIGN_REVIEW.md) · [主实验](ANALYSIS.md) · [方向与种子](MAIN_DIRECTIONS.md) · [九组搜索](HYPERPARAM_SEARCH.md)

## 主指标

| 划分 | 纯源 ACC | V23 ACC | 差值 | 主实验胜/平/负 | 搜索提升数 | 12 方向 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 71.13 | 69.51 | -1.62 | 1/0/11 | 0/9 | [四臂](Mutagenicity_node/ANALYSIS.md) · [九配置](Mutagenicity_node/SEARCH_DIRECTIONS.md) |
| Mutagenicity Edge | 71.03 | 69.61 | -1.42 | 1/0/11 | 0/9 | [四臂](Mutagenicity_edge/ANALYSIS.md) · [九配置](Mutagenicity_edge/SEARCH_DIRECTIONS.md) |
| NCI1 Node | 62.01 | 62.51 | +0.50 | 9/0/3 | 8/9 | [四臂](NCI1_node/ANALYSIS.md) · [九配置](NCI1_node/SEARCH_DIRECTIONS.md) |
| NCI1 Edge | 62.83 | 62.01 | -0.82 | 3/0/9 | 1/9 | [四臂](NCI1_edge/ANALYSIS.md) · [九配置](NCI1_edge/SEARCH_DIRECTIONS.md) |
| PROTEINS Node | 66.18 | 67.00 | +0.83 | 8/1/3 | 9/9 | [四臂](PROTEINS_node/ANALYSIS.md) · [九配置](PROTEINS_node/SEARCH_DIRECTIONS.md) |
| PROTEINS Edge | 65.68 | 66.99 | +1.31 | 11/0/1 | 9/9 | [四臂](PROTEINS_edge/ANALYSIS.md) · [九配置](PROTEINS_edge/SEARCH_DIRECTIONS.md) |

ACC 为百分数，差值为百分点。主实验按 3405–3409 五个种子在方向内配对，再等权平均 12 个方向。最后一列提供两个实验各自的明细，搜索仅使用 3405、3406。九配置中的 main 与五种子主实验共用前两个种子，不能视作新的独立证据。

## 排序、类别平衡与概率损失

| 划分 | 源 AUROC | V23 AUROC | 差值 | 源 BACC | V23 BACC | 源 NLL | V23 NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](dual/score/main-raw-0f38eb343827/summary.csv) | 79.634 | 79.139 | -0.495 | 71.242 | 69.716 | 0.6545 | 0.6206 |
| [Mutagenicity Edge](dual/score/main-raw-85c08cd740c5/summary.csv) | 79.404 | 79.261 | -0.143 | 71.636 | 70.373 | 0.6735 | 0.6241 |
| [NCI1 Node](lab/score/main-raw-73b84dc8c4e6/summary.csv) | 67.261 | 67.510 | +0.249 | 62.711 | 62.705 | 0.8065 | 0.6975 |
| [NCI1 Edge](lab/score/main-raw-30dd9cda37e3/summary.csv) | 67.079 | 66.677 | -0.402 | 63.307 | 62.223 | 0.7757 | 0.7042 |
| [PROTEINS Node](single/score/main-raw-539ca713959c/summary.csv) | 66.252 | 67.305 | +1.053 | 63.036 | 63.579 | 0.7032 | 0.6445 |
| [PROTEINS Edge](single/score/main-raw-632b21c46112/summary.csv) | 65.118 | 66.162 | +1.044 | 61.974 | 62.365 | 0.7059 | 0.6526 |

AUROC 衡量排序，BACC 等权考虑两个类别的召回率，二者以百分数表示。NLL 越低越好。六处 NLL 均下降。Mutagenicity 的 ACC 和 AUROC 同时下降，NCI1 Node 上 ACC 增加但 BACC 几乎不变。现有表格不能把变化唯一归因于校准。

## DisRFM 外部参照

各方法的 ACC 采用[仓库基准登记](../../../docs/disrfm_baseline.md)同一表格的 Avg (computed) 列，保留两位小数。末三列是 V23 完整方法减相应外部参照的百分点差。数据协议不同，不进行逐种子配对或显著性判断。

| 划分 | 表号 | V23 | E | S | H | 对 E | 对 S | 对 H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 21 | 69.51 | 73.58 | 74.75 | 74.73 | -4.07 | -5.24 | -5.22 |
| Mutagenicity Edge | 22 | 69.61 | 72.92 | 74.68 | 74.32 | -3.31 | -5.07 | -4.71 |
| NCI1 Node | 19 | 62.51 | 68.92 | 69.82 | 70.49 | -6.41 | -7.31 | -7.98 |
| NCI1 Edge | 20 | 62.01 | 68.37 | 68.99 | 69.70 | -6.36 | -6.98 | -7.69 |
| PROTEINS Node | 17 | 67.00 | 73.87 | 74.83 | 75.68 | -6.87 | -7.83 | -8.68 |
| PROTEINS Edge | 18 | 66.99 | 73.12 | 73.73 | 75.38 | -6.13 | -6.74 | -8.39 |

即使在相对纯源收益最大的 PROTEINS Edge，完整方法仍低于 H 约 8.39 个百分点。单个方向的正差不能代表整个划分优于外部基准。

## 数据与证据

| 划分 | 预注册 | 结果摘要 | 主实验种子表 | 搜索种子表 | 批准与收据摘要 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | [plan](../datasets/Mutagenicity_node/plan.json) | [报告](Mutagenicity_node/REPORT.md) | [240 行](dual/score/main-raw-0f38eb343827/per_seed.csv) | [360 行](dual/score/sweep-raw-2618b32fffea/per_seed.csv) | [archive](Mutagenicity_node/archive.json) |
| Mutagenicity Edge | [plan](../datasets/Mutagenicity_edge/plan.json) | [报告](Mutagenicity_edge/REPORT.md) | [240 行](dual/score/main-raw-85c08cd740c5/per_seed.csv) | [360 行](dual/score/sweep-raw-3893f4bc8a2b/per_seed.csv) | [archive](Mutagenicity_edge/archive.json) |
| NCI1 Node | [plan](../datasets/NCI1_node/plan.json) | [报告](NCI1_node/REPORT.md) | [240 行](lab/score/main-raw-73b84dc8c4e6/per_seed.csv) | [360 行](lab/score/sweep-raw-071108cf0087/per_seed.csv) | [archive](NCI1_node/archive.json) |
| NCI1 Edge | [plan](../datasets/NCI1_edge/plan.json) | [报告](NCI1_edge/REPORT.md) | [240 行](lab/score/main-raw-30dd9cda37e3/per_seed.csv) | [360 行](lab/score/sweep-raw-f03749a320ef/per_seed.csv) | [archive](NCI1_edge/archive.json) |
| PROTEINS Node | [plan](../datasets/PROTEINS_node/plan.json) | [报告](PROTEINS_node/REPORT.md) | [240 行](single/score/main-raw-539ca713959c/per_seed.csv) | [360 行](single/score/sweep-raw-eadd3420a2af/per_seed.csv) | [archive](PROTEINS_node/archive.json) |
| PROTEINS Edge | [plan](../datasets/PROTEINS_edge/plan.json) | [报告](PROTEINS_edge/REPORT.md) | [240 行](single/score/main-raw-632b21c46112/per_seed.csv) | [360 行](single/score/sweep-raw-8b96a7cf73d4/per_seed.csv) | [archive](PROTEINS_edge/archive.json) |

[归档核验与复现说明](REPRODUCTION.md)给出原始快照还原方式、三机职责、拟合次数与单模型参数量。
