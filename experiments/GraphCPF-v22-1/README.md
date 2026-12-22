# GraphCPF V22.1 · 纯 GIN 的判别方向对齐

**2026-12-22 已完成六个划分的联合封存、评分与独立复算。** 十二份核心和网格收据全部通过。默认适配在两个划分提升、四个下降。PROTEINS Edge 选轮后提高 1.692 点，主要来自源模型。开发实验运行编号为 `v221-full-20261222-1542` 与 `v221-mut-20261222-3gpu-01`。[结果和分析](reports/SUMMARY.md) · [源码复审](logs/prereview-88138cfa/TIER1_REVIEW_R1.md) · [跨机复审](logs/prereview-88138cfa/TIER1_FEDERATION_R2_REVIEW.md)

## 先看实验结果

[12 个迁移方向总览](reports/DIRECTIONS.md) · [六个划分 72 行 CSV](reports/directions_72.csv)

| 报告 | 关键判断 |
|---|---|
| [主实验与机制检验](reports/ANALYSIS.md) | 逐项对照方法稿。PROTEINS Edge 的方向证据最强，但固定强度的 ACC 比源监督选强度高 0.468 点。 |
| [PROTEINS 选轮](reports/PROTEINS_EPOCH.md) | 两个划分的概率损失均下降，Node 的 ACC 反降。Edge 的 2→3 方向下降 15.341 点。 |
| [全量超参搜索](reports/HYPERPARAM_SEARCH.md) | 12 轴全组合，每划分 9,216 组。六个增量中位数均为负，41 组同时改善。 |
| [成本、审批、验证与重建](reports/EVIDENCE.md) | 两台原机、三张卡、2,400 次源拟合。保留原机证据摘要与聚合曲线。 |

[配置索引](reports/configurations.csv) · [六列增量](reports/six_deltas.csv) · [共同改善项](reports/all_positive.csv) · [报告校验清单](reports/SHA256SUMS)

| 数据集 | Node Shift | Edge Shift |
|---|---|---|
| Mutagenicity | [逐方向](reports/Mutagenicity_node/REPORT.md) · [分析](reports/Mutagenicity_node/ANALYSIS.md) | [逐方向](reports/Mutagenicity_edge/REPORT.md) · [分析](reports/Mutagenicity_edge/ANALYSIS.md) |
| NCI1 | [逐方向](reports/NCI1_node/REPORT.md) · [分析](reports/NCI1_node/ANALYSIS.md) | [逐方向](reports/NCI1_edge/REPORT.md) · [分析](reports/NCI1_edge/ANALYSIS.md) |
| PROTEINS | [逐方向](reports/PROTEINS_node/REPORT.md) · [分析](reports/PROTEINS_node/ANALYSIS.md) | [逐方向](reports/PROTEINS_edge/REPORT.md) · [分析](reports/PROTEINS_edge/ANALYSIS.md) |

## 方法与预注册

核心问题是，隐藏边测得的节点属性关系能否指导同一源 GIN 改善目标图分类。默认主方法为 `v22_1_full90`，主比较为相对同权重纯源 GIN 的目标 ACC 点差。设计与注册保留运行前版本，跨机流程另见 [R2 SOP](closeout/SOP.md)。六个划分均已参与过开发，未作独立确认。

| 设计入口 | 内容 |
|---|---|
| [设计复核记录](docs/DESIGN_REVIEW.md) | 初审发现、修订与复验结论 |
| [实验预注册](docs/EXPERIMENT_DESIGN.md) | 主假设、统一协议、统计、复核与止损 |
| [方法原稿](docs/METHOD_CN.md) | GIN、交叉矩、受限旋转与源组监督公式 |
| [机制消融](docs/MECHANISM.md) | A–J 配对干预、观测量与反证 |
| [PROTEINS 源域选轮](docs/SOURCE_EPOCH.md) | 固定 90 轮与源内四折选轮的配对比较 |
| [全量搜索](docs/GRID.md) | 9,216 种配置、对照身份、去重预算与报告方式 |
| [机器可读配置](configs/plan.json) · [六个划分](datasets/README.md) | 默认项、搜索轴、指标、索引和输入摘要 |
| [结果汇总](reports/SUMMARY.md) | 六个划分的主比较、消融、选轮与全量超参搜索 |
