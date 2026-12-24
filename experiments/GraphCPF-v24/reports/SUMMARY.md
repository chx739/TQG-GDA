# GraphCPF V24 实验结果索引

**2026-12-24　联合盲封存与独立复算通过，六个开发划分均未达到稳定获益标准。** 默认学生在 Mutagenicity Node 上升 0.063 pp，PROTEINS Edge 完全退回纯源，其余四项下降。全量搜索也没有达到门槛的配置。

[读主报告](ANALYSIS.md) · [离线交互查看](EXPLORE.html) · [设计稿](../docs/GraphCPF_V24_Message_Passing_GDA_CN.md) · [实验预注册](../docs/EXPERIMENT_DESIGN.md)

## 阅读路径

| 想核查的问题 | 报告及范围 |
|---|---|
| 设计稿的机制是否成立 | [主报告](ANALYSIS.md)按原稿环节和预注册 Q1–Q6 逐项回答，给出删域敏感性与局限 |
| 收益出现在哪些方向 | [主实验](MAIN_DIRECTIONS.md)列 6 × 12 方向、配对波动、V23 重跑与辅助指标 |
| 其他方法能否解释收益 | [消融](ABLATION_RESULTS.md)列 29 个学生臂、学生净胜与两种温度校准 |
| 教师获益为何没有传给学生 | [机制诊断](DIAGNOSTICS.md)分开翻转机会、证据、误差、硬覆盖与学生变化 |
| 参数是否改变判断 | [全量搜索](HYPERPARAM_SEARCH.md)列默认位置、峰值、分布、邻域、主效应及交互，附 116,640 行精简明细 |
| 实际用了多少算力 | [成本](COST.md)列 41,552 次学生续训、复用与跳过、物理资源与残差 |
| 哪些材料可复核 | [证据](EVIDENCE.md)列联合冻结、两机独立评分、240 张表逐字节复算和归档边界 |

## 分划分结果与数据

ACC 以 % 表示，Δ 及事后峰值均为相对同日程纯源 S00 的百分点差。逐划分检查，无跨划分总分。每个划分的分析均含完整方向结果、对照和前五组配置。

| 划分 | S00 | S01 | 默认 Δ | 事后峰值 Δ | 外部参照 | 搜索 | 精简明细 | 收据 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/ANALYSIS.md) | 71.641 | 71.705 | +0.063 | G029 +0.337 | [12 方向](Mutagenicity_node/REPORT.md) | [324 格](Mutagenicity_node/grid_summary.csv) | [种子](Mutagenicity_node/grid_per_seed_compact.csv) | [复算](Mutagenicity_node/verify.json) |
| [PROTEINS Edge](PROTEINS_edge/ANALYSIS.md) | 65.643 | 65.643 | +0.000 | G319 +0.012 | [12 方向](PROTEINS_edge/REPORT.md) | [324 格](PROTEINS_edge/grid_summary.csv) | [种子](PROTEINS_edge/grid_per_seed_compact.csv) | [复算](PROTEINS_edge/verify.json) |
| [NCI1 Edge](NCI1_edge/ANALYSIS.md) | 62.141 | 61.604 | -0.537 | G096 +0.068 | [12 方向](NCI1_edge/REPORT.md) | [324 格](NCI1_edge/grid_summary.csv) | [种子](NCI1_edge/grid_per_seed_compact.csv) | [复算](NCI1_edge/verify.json) |
| [Mutagenicity Edge](Mutagenicity_edge/ANALYSIS.md) | 71.315 | 71.174 | -0.141 | G177 +0.200 | [12 方向](Mutagenicity_edge/REPORT.md) | [324 格](Mutagenicity_edge/grid_summary.csv) | [种子](Mutagenicity_edge/grid_per_seed_compact.csv) | [复算](Mutagenicity_edge/verify.json) |
| [PROTEINS Node](PROTEINS_node/ANALYSIS.md) | 66.524 | 66.494 | -0.030 | G257 +0.126 | [12 方向](PROTEINS_node/REPORT.md) | [324 格](PROTEINS_node/grid_summary.csv) | [种子](PROTEINS_node/grid_per_seed_compact.csv) | [复算](PROTEINS_node/verify.json) |
| [NCI1 Node](NCI1_node/ANALYSIS.md) | 61.915 | 61.519 | -0.396 | G280 +0.131 | [12 方向](NCI1_node/REPORT.md) | [324 格](NCI1_node/grid_summary.csv) | [种子](NCI1_node/grid_per_seed_compact.csv) | [复算](NCI1_node/verify.json) |

## V23 与公开表参照

S00、S01、V23 和 iso 为本轮同一数据顺序下重跑的绝对 ACC（%）。最后三列采用正式方向报告的均值行，用 S01 的 12 方向等权均值减去 DisRFM 各自的公开平均值（pp）。公开均值沿用两位小数，不用已舍入的一位小数方向值反推。不同协议只能比较公开点值，不能作配对推断。六个划分的 S01 均低于对应的三列公开参照。

| 划分 | 表号 | S00 | S01 | V23 | iso | Δ纯源 | ΔE | ΔS | ΔH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 21 | 71.641 | 71.705 | 69.983 | 69.901 | +0.063 | -1.875 | -3.045 | -3.025 |
| PROTEINS Edge | 18 | 65.643 | 65.643 | 67.070 | 67.262 | +0.000 | -7.477 | -8.087 | -9.737 |
| NCI1 Edge | 20 | 62.141 | 61.604 | 61.478 | 61.439 | -0.537 | -6.766 | -7.386 | -8.096 |
| Mutagenicity Edge | 22 | 71.315 | 71.174 | 69.486 | 69.594 | -0.141 | -1.746 | -3.506 | -3.146 |
| PROTEINS Node | 17 | 66.524 | 66.494 | 67.370 | 67.310 | -0.030 | -7.376 | -8.336 | -9.186 |
| NCI1 Node | 19 | 61.915 | 61.519 | 62.534 | 62.611 | -0.396 | -7.401 | -8.301 | -8.971 |

## 报告的使用范围

六个划分都属于开发探索。主结论只按 G166 判断。搜索峰值需要先看目标标签，不能用于 K=0 线上选参。NCI1 Node 的 S12 中有 7 个方向种子不满足等翻转率条件，已保留记录并限制归因。报告索引保留以下交付清单，方便核对原有要求。

## 每划分必备内容

1. **主表和 12 方向。** S01 与 S00 的逐种子绝对 ACC、方向配对点差和标准差、完整 12 方向均值、最差方向、胜平负、种子波动、删源删目标敏感性、稳定性四项与退化标记。附 BACC、AUROC、NLL、ECE、预测正率。分栏对照 V23 三臂和公开 E/S/H。
2. **消融与机制。** 逐方向披露 S00–S28、C00/C01、T00 和核心 T01。用教师、提议硬覆盖、学生三层净纠正区分瓶颈。报告反向边、有效源图、放弃有益动作、误采有害动作、全退回、冲突、选中及未选中图损益。逐条回答 Q1–Q6，明确无法归因的情形。
3. **全量搜索。** 每划分 19,440 个学生种子结果、3,888 个配置方向、324 个配置汇总和 108 个教师策略汇总。每方向列出默认点和全部格子的表现，另报主效应、交互、邻域和事后上界。不允许只报最优格。
4. **过程与成本。** 按[诊断页](../docs/DIAGNOSTICS.md)交付源训练曲线、无标签适配曲线、教师与学生诊断、预测指标和分母表。给出实际唯一拟合、重试、共享、跳过、参数、视图、GPU 时间、峰值内存、耗时及复现入口。
5. **证据。** 每个 reports/&lt;ID&gt;/ 保留 ANALYSIS.md、REPORT.md、archive.json、blind_manifest.json、diagnostic_manifest.json、results_aggregate.json、批准摘要、完整性与独立复算记录、单元和诊断台账。大体积表留在获准位置，轻量归档保留摘要、行数、哈希及可恢复引用。逐图输出不入库。
