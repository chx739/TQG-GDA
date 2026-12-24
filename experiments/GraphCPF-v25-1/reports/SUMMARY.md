# V25.1 实验台账

[主报告](ANALYSIS.md) · [方向表](MAIN_DIRECTIONS.md) · [预注册](../docs/EXPERIMENT_DESIGN.md) · [实现与复核](IMPLEMENTATION_CHECKS.md) · [证据](EVIDENCE.md)

运行 `v251-dev-20261224-01` 已完成。六个划分均已封存和独立复算。开发探索，默认主方法无一达到预注册的四项稳定性条件。M、P、N 分别代表 Mutagenicity、PROTEINS、NCI1。ACC 以百分数计，点差为 pp。重拟合指 S00−S02，主比较为 S01−S00。

| 划分 | 原始 | 强源 | 主方法 | 重拟合 | 主比较 | 胜/平/负 | 正种子 | 最差 | Δ最差 | 稳定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M Node | 70.956 | 71.440 | 71.417 | +0.485 | -0.023 | 5/0/7 | 2 | 3→1 | -1.421 | 否 |
| M Edge | 70.424 | 70.944 | 70.778 | +0.520 | -0.166 | 4/0/8 | 1 | 3→0 | -1.181 | 否 |
| P Node | 66.626 | 64.029 | 67.506 | -2.597 | +3.477 | 7/0/5 | 5 | 1→2 | -1.942 | 否 |
| P Edge | 65.458 | 66.519 | 70.176 | +1.061 | +3.657 | 8/0/4 | 5 | 3→1 | -2.086 | 否 |
| N Node | 62.012 | 68.182 | 68.848 | +6.169 | +0.666 | 6/0/6 | 5 | 0→3 | -2.877 | 否 |
| N Edge | 62.380 | 67.924 | 68.710 | +5.544 | +0.786 | 7/0/5 | 5 | 0→3 | -3.654 | 否 |

## 每个划分的报告与结果

| 划分 | 解读 | 主实验 | 全量搜索 | 逐方向 | 逐种子 | 复算 |
|---|---|---|---|---|---|---|
| Mutagenicity Node | [分析](Mutagenicity_node/ANALYSIS.md) | [12 方向与基准](Mutagenicity_node/REPORT.md) | [135 格](Mutagenicity_node/grid_summary.csv) | [1,620 行](Mutagenicity_node/grid_directions.csv) | [8,100 行](Mutagenicity_node/grid_per_seed.csv) | [收据](Mutagenicity_node/verify.json) |
| Mutagenicity Edge | [分析](Mutagenicity_edge/ANALYSIS.md) | [12 方向与基准](Mutagenicity_edge/REPORT.md) | [135 格](Mutagenicity_edge/grid_summary.csv) | [1,620 行](Mutagenicity_edge/grid_directions.csv) | [8,100 行](Mutagenicity_edge/grid_per_seed.csv) | [收据](Mutagenicity_edge/verify.json) |
| PROTEINS Node | [分析](PROTEINS_node/ANALYSIS.md) | [12 方向与基准](PROTEINS_node/REPORT.md) | [135 格](PROTEINS_node/grid_summary.csv) | [1,620 行](PROTEINS_node/grid_directions.csv) | [8,100 行](PROTEINS_node/grid_per_seed.csv) | [收据](PROTEINS_node/verify.json) |
| PROTEINS Edge | [分析](PROTEINS_edge/ANALYSIS.md) | [12 方向与基准](PROTEINS_edge/REPORT.md) | [135 格](PROTEINS_edge/grid_summary.csv) | [1,620 行](PROTEINS_edge/grid_directions.csv) | [8,100 行](PROTEINS_edge/grid_per_seed.csv) | [收据](PROTEINS_edge/verify.json) |
| NCI1 Node | [分析](NCI1_node/ANALYSIS.md) | [12 方向与基准](NCI1_node/REPORT.md) | [135 格](NCI1_node/grid_summary.csv) | [1,620 行](NCI1_node/grid_directions.csv) | [8,100 行](NCI1_node/grid_per_seed.csv) | [收据](NCI1_node/verify.json) |
| NCI1 Edge | [分析](NCI1_edge/ANALYSIS.md) | [12 方向与基准](NCI1_edge/REPORT.md) | [135 格](NCI1_edge/grid_summary.csv) | [1,620 行](NCI1_edge/grid_directions.csv) | [8,100 行](NCI1_edge/grid_per_seed.csv) | [收据](NCI1_edge/verify.json) |

## 运行顺序

2026-12-24 北京时间，24369 双卡主机。0 卡依次执行 Mutagenicity Node、NCI1 Edge、PROTEINS Node，1 卡执行 NCI1 Node、Mutagenicity Edge、PROTEINS Edge。每项先用一个源种子及其三个目标与错域模型试跑，核对后单卡最多 8 进程完成余项。13:55 启动，14:10:06 两队列均已正常退出。试跑计入生产，不重复计费。

[消融及轮次](ABLATION_RESULTS.md) · [搜索与交互](HYPERPARAM_SEARCH.md) · [配对与敏感性](SENSITIVITY.md) · [训练与适配诊断](DIAGNOSTICS.md) · [成本](COSTS.md)
