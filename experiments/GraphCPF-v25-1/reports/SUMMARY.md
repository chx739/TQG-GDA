# V25.1 实验台账

[主报告](ANALYSIS.md) · [方向表](MAIN_DIRECTIONS.md) · [对比 DisRFM-H](DISRFM_H.md) · [预注册](../docs/EXPERIMENT_DESIGN.md) · [实现与复核](IMPLEMENTATION_CHECKS.md) · [证据](EVIDENCE.md)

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

## 从表格追溯数字

以 [PROTEINS Edge](PROTEINS_edge/ANALYSIS.md) 为例。下列行数均指单个划分，不含表头。其他五个划分使用相同表结构。

| 想查的内容 | 原始汇总表 | 查找方式 |
|---|---|---|
| 主结果、五个种子及其波动 | [summary.csv](PROTEINS_edge/summary.csv) · [mechanisms.csv](PROTEINS_edge/mechanisms.csv) | 在后者查 `method=S01`、`comparator=S00`。均值见 `dACC_pp`，用 `seed_3405_pp` 至 `seed_3409_pp` 和 `seed_sd_pp` 查种子值与标准差 |
| 哪个方向未达门槛 | [directions.csv](PROTEINS_edge/directions.csv) · [per_seed.csv](PROTEINS_edge/per_seed.csv) | 筛选 `method=S01`、`source=3`、`target=1`。前者的 `dS00_pp` 为 −2.086 pp，后者保留五个配对值 |
| 真实目标相对错域 | [mechanism_directions.csv](PROTEINS_edge/mechanism_directions.csv) · [wrong_per_seed.csv](PROTEINS_edge/wrong_per_seed.csv) | 前者选 `S01` 对 `WRONG_S01`，后者按 `third_domain` 区分两份错域预测的独立得分 |
| 搜索峰值的方向风险 | [grid_summary.csv](PROTEINS_edge/grid_summary.csv) · [grid_robustness.csv](PROTEINS_edge/grid_robustness.csv) | 查 `grid_id=G010` 的 `worst_pp` 和 `stable_gain`。后者首行为全划分，其余 12 行为各方向分位数 |
| 每张表的覆盖与来源 | [verified_tables.json](PROTEINS_edge/verified_tables.json) · [verify.json](PROTEINS_edge/verify.json) | 对照文件名、行数、字节数与 SHA-256，核验 [独立复算记录](../logs/PROTEINS_edge/verify.log) |

主表有 34 行，包括 75 轮 EMA 的 17 个方法、在线 25 轮与 EMA 25 轮及在线 75 轮各 5 个方法，以及两行错域评分均值。方向表 408 行，方向种子表 2,040 行。错域均值的组成另有 240 行。网格的 G067 和 G049 分别复用 S01 和 S03，不能把网格行数和主表行数直接相加当作独立训练次数。

## 运行顺序

2026-12-24 北京时间，24369 双卡主机。0 卡依次执行 Mutagenicity Node、NCI1 Edge、PROTEINS Node，1 卡执行 NCI1 Node、Mutagenicity Edge、PROTEINS Edge。每项先用一个源种子及其三个目标与错域模型试跑，核对后单卡最多 8 进程完成余项。13:55 启动，14:10:06 两队列均已正常退出。试跑任务已计入生产统计，后续仅执行剩余任务。

[消融及轮次](ABLATION_RESULTS.md) · [搜索与交互](HYPERPARAM_SEARCH.md) · [配对与敏感性](SENSITIVITY.md) · [训练与适配诊断](DIAGNOSTICS.md) · [成本](COSTS.md)
