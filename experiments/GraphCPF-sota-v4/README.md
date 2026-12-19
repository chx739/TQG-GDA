# GraphCPF SOTA v4 · Edge Shift

本轮考察共享读出训练能否改善跨图规模迁移。严格 **K=0**，三个数据集使用同一固定策略，训练、调参和阈值选择均不使用目标标签。按[夜间实验总报告](../../docs/sota_proposals_20261219/OVERNIGHT_SOTA_REPORT.md)的正式独立复算记录，v4 在 Mutagenicity 和 PROTEINS 创下仓库新高。NCI1 回落，三集统一方案仍以 v3 表现最好。

## 方法与评估

- **共享底座**。沿用 E6，在 Stage A 让 Mean 与 Sum 读出共同训练同一编码器，同时学习节点平均特征和随图规模变化的总量信息。
- **Track 1 · `v15_sota_v4`**。使用 A+U 双读出、源端 RMS-L2 FP64 逻辑回归重拟合、源残差监督的有符号岭更新及零中心凸融合。仅用 U 视图（mean/std/max）执行带守卫的黑盒标签偏移估计（BBSE），放宽先验修正条件，避免 A 中的规模因子直接进入估计。
- **Track 2 · `stacked_sota_v4`**。在共享底座上叠加结构信息，恢复 v2 的带边 1 跳与 2 跳局部子图模式（motif）。

每个方向先平均 5 个种子，再对 12 个方向等权平均。下表本轮结果依次为 **ACC % / AUC % / NLL**，前两项越高越好，NLL 越低越好。外部行仅列 ACC %，取自 [DisRFM 表 22、20、18](../../docs/disrfm_baseline.md) 的 Edge Shift 列。跨协议点估计仅供描述性比较，不能据此判断显著性。

| 方法 | Mutagenicity | NCI1 | PROTEINS |
|---|---:|---:|---:|
| `v15_sota_v4` | 73.38 / 79.68 / 0.5621 | 66.38 / 68.62 / 0.6367 | 73.03 / 67.94 / 0.5697 |
| `stacked_sota_v4` | 73.66 / 79.84 / 0.5594 | 67.16 / 70.09 / 0.6289 | 73.07 / 67.71 / 0.5701 |
| DisRFM-E | 72.92 | 68.37 | 73.12 |
| DisRFM-S | 74.68 | 68.99 | 73.73 |
| DisRFM-H | 74.32 | 69.70 | 75.38 |
| GAA | 73.00 | 68.86 | 68.48 |
| DEAL | 69.77 | 68.86 | 69.99 |
| CIN | 59.20 | 49.62 | 72.86 |
| RieGrace | 72.72 | 65.62 | 68.75 |

## 复现与验收

在支持 Linux Landlock 的单机环境中，从本目录启动完整的原子化批次。

```bash
./run.sh campaign
```

按源域隔离权限为 `0600` 的标签分片，先执行 `BLIND FREEZE` 封存预测，再评分，最后由独立进程重新计分。下表摘录[验收台账](../../docs/sota_proposals_20261219/OVERNIGHT_SOTA_REPORT.md)中的评分摘要前缀及复算结果。

| 数据集与原始报告 | SCORED | INDEPENDENT VERIFY |
|---|---|---|
| [Mutagenicity](reports/Mutagenicity/REPORT.md) | `b836c6c2` | `units=60 outputs=120 rescored=True` |
| [NCI1](reports/NCI1/REPORT.md) | `49fb2466` | `units=60 outputs=120 rescored=True` |
| [PROTEINS](reports/PROTEINS/REPORT.md) | `07421781` | `units=60 outputs=120 rescored=True` |

[查看逐方向分析、v3 对照与后续验证建议](reports/ANALYSIS.md)
