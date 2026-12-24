# GraphCPF V25.1 · 无标签目标图能为强源模型增加多少收益？

[实验报告](reports/ANALYSIS.md) · [12 方向明细](reports/MAIN_DIRECTIONS.md) · [对比 DisRFM-H](reports/DISRFM_H.md) · [135 组超参搜索](reports/HYPERPARAM_SEARCH.md) · [六个划分的表格](reports/SUMMARY.md) · [实验台账](../README.md)

**开发探索，2026-12-24 完成。** 在同一个 GIN 上，先重拟合源分类头，再使用目标图的预测曲率调整参数。第二步在 PROTEINS 和 NCI1 上提高了平均准确率，在 Mutagenicity 上略有下降。六项均未同时满足预注册稳定性条件。

## 从原始模型到主方法

| 步骤 | 可用信息 | 做了什么 | 比较回答的问题 |
|---|---|---|---|
| S02 原始模型 | 源图及其标签 | 训练 75 轮，采用指数移动平均参数（EMA） | 原始 GIN 表现如何？ |
| S00 强源 | 同一批源图及标签 | 固定表示，从零出发做一次类平衡的牛顿更新以重拟合分类头 | S00−S02 衡量仅靠源监督能提高多少 |
| S01 主方法 | 再加入当前目标的无标签图 | 在 S00 上联合求解分类头和三个 GIN 层的更新量，写回单个网络 | **S01−S00 是唯一主比较** |

在 K=0 协议下，源域标签决定希望模型往哪个方向变。目标图用于估计这一步会怎样改变目标预测。实际评分使用写回后的网络输出。目标类别在六个划分联合盲封后才交给独立评分进程。

## 固定配置的主结果

单元格中的 ACC 为百分数，Δ 为百分点（pp）。Node 按节点数划分，Edge 按边数划分。每个划分有四个域，排除自迁移后共 12 个有向任务。先在同一方向配对种子 3405–3409，再对 12 个方向等权平均。各行独立解释。

| 划分 | 原始 S02 | 强源 S00 | 主方法 S01 | Δ 对强源 | 获益方向 | 最差方向及 Δ |
|---|---:|---:|---:|---:|---:|---:|
| [Mutagenicity Node](reports/Mutagenicity_node/ANALYSIS.md) | 70.956 | 71.440 | 71.417 | −0.023 | 5/12 | 3→1　−1.421 |
| [Mutagenicity Edge](reports/Mutagenicity_edge/ANALYSIS.md) | 70.424 | 70.944 | 70.778 | −0.166 | 4/12 | 3→0　−1.181 |
| [PROTEINS Node](reports/PROTEINS_node/ANALYSIS.md) | 66.626 | 64.029 | 67.506 | +3.477 | 7/12 | 1→2　−1.942 |
| [PROTEINS Edge](reports/PROTEINS_edge/ANALYSIS.md) | 65.458 | 66.519 | 70.176 | +3.657 | 8/12 | 3→1　−2.086 |
| [NCI1 Node](reports/NCI1_node/ANALYSIS.md) | 62.012 | 68.182 | 68.848 | +0.666 | 6/12 | 0→3　−2.877 |
| [NCI1 Edge](reports/NCI1_edge/ANALYSIS.md) | 62.380 | 67.924 | 68.710 | +0.786 | 7/12 | 0→3　−3.654 |

[稳定性标准](docs/EXPERIMENT_DESIGN.md)要求平均提高至少 0.50 pp、至少 8 个方向获益、至少 4 个种子的方向均值为正、最差方向不低于 −2 pp。PROTEINS Node 少赢一个方向，Edge 的最差方向低于下限 0.086 pp。

![六个划分的 12 方向准确率差。PROTEINS 在源域 0 到域 1、2 的改善最大，NCI1 两项在 0 到 3 均退化超过 2 个百分点。](reports/direction_gains.svg)

[图中全部数值与对照](reports/MAIN_DIRECTIONS.md) · [配对种子和逐源分析](reports/SENSITIVITY.md)

## 与 DisRFM-H 比较

**相对强源提升最多的划分，与外部基准仍有差距。** PROTEINS Edge 比 S00 提高 3.657 pp，平均准确率仍比 DisRFM-H 低 5.204 pp。NCI1 Edge 与 H 相差不到 1 pp，但在 1→2 方向低 5.228 pp。

| 划分 | V25.1 S01 (%) | DisRFM-H (%) | S01−H (百分点) |
|---|---:|---:|---:|
| [Mutagenicity Node](reports/DISRFM_H.md#mutagenicity-node) | 71.417 | 74.73 | −3.313 |
| [Mutagenicity Edge](reports/DISRFM_H.md#mutagenicity-edge) | 70.778 | 74.32 | −3.542 |
| [PROTEINS Node](reports/DISRFM_H.md#proteins-node) | 67.506 | 75.68 | −8.174 |
| [PROTEINS Edge](reports/DISRFM_H.md#proteins-edge) | 70.176 | 75.38 | −5.204 |
| [NCI1 Node](reports/DISRFM_H.md#nci1-node) | 68.848 | 70.49 | −1.642 |
| [NCI1 Edge](reports/DISRFM_H.md#nci1-edge) | 68.710 | 69.70 | −0.990 |

[逐方向对照与点差图](reports/DISRFM_H.md)列出双方各自的均值和标准差。H 取自[基准表 17–22](../../docs/disrfm_baseline.md)，与 S01 跨协议比较，只报告点差。上面的预注册稳定性判据只适用于 S01 与 S00 的配对比较。

## 哪些设计值得保留

- **目标信息的价值因划分而异。** 只有 PROTEINS Edge 同时净胜四个纯源更新对照和错域均值。NCI1 Edge 用当前目标适配相对错域平均低 0.152 pp。[错域和纯源比较](reports/ANALYSIS.md#target)
- **分类头值得单独研究。** 联合更新在六个划分均未净胜仅头更新 S05。PROTEINS Edge 的 S05 达到 70.122%，最差方向为 −1.871 pp。主结果仍按预注册 S01 报告。[消融与训练轮数](reports/ABLATION_RESULTS.md)
- **最高分与稳定性需要分开看。** 每个划分完整搜索了参考阻尼、目标权重、分类头阻尼和主干阻尼。PROTEINS Node 最高分 69.041%，该配置的最差方向却下降 3.813 pp。搜索峰值只用于解盲后的诊断。[参数范围与结果](reports/HYPERPARAM_SEARCH.md)

## 如何核查实验

| 入口 | 内容 |
|---|---|
| [设计稿](docs/GraphCPF_V25_1_Review_and_Design_CN.md) · [实验预注册](docs/EXPERIMENT_DESIGN.md) | NCI1 开发观察、七个研究问题、对照和判据 |
| [六个数据登记](datasets/README.md) · [计划](configs/plan.json) · [网格](configs/grid.csv) | 划分、输入摘要、训练日程和配置编号 |
| [GIN](src/v251_gin.py) · [求解器](src/v251_solver.py) · [评分](src/v251_metrics.py) | 源训练、梯度方向、参数写回和配对统计 |
| [复现指南](reports/IMPLEMENTATION_CHECKS.md) · [运行入口](src/v251_pipeline.py) · [测试](tests/) | 归档检查、快照还原、环境和阶段顺序 |
| [成本](reports/COSTS.md) · [训练和输出诊断](reports/DIAGNOSTICS.md) | 120 次源训练、9,000 轮及各目标的求解与前向成本 |
| [封存与复算](reports/EVIDENCE.md) · [独立复算日志](logs/evidence/indscore.log) | 60,840 份冻结预测，六个划分共 108 张评分表逐字节一致 |

一次源训练在三个目标间复用。搜索在固定 75 轮 EMA 上重新求解并执行真实前向，未逐格重训 GIN。独立复算从冻结预测重建评分表。相同数据划分曾用于开发，本轮没有独立确认集。
