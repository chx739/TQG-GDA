# GraphCPF-v15 · Track 0（V15.1）

本实验按 V15.1 原方案检验单边交互约束能否改善 Edge Shift 泛化。**完整模型仅在 NCI1 提高 ACC，三个数据集的 NLL 均上升。** PROTEINS 的 NLL 从 0.838 增至 2.025。

统一采用 3×128 LN-GINE 骨干（LN_GINE_MeanSumSqrtMax）。Stage A 训练 60 轮，V15_Native 保留原生分类头。V15_Full 在此基础上继续 140 轮 Stage B，以单边 hinge 约束交互幅度。两者均未使用 RMS-L2 特征上的逻辑回归重拟合。

严格 **K=0**。Linux Landlock 限制源任务只能读取本源私有标签，目标图仅以无标签形式参与适配。目标标签不参与训练、选参或定阈值。盲封存完成后才由独立进程评分和复算。

## 三集结果

各格依次为 **ACC % / ROC-AUC % / NLL**，前两项越高越好，NLL 越低越好。每方向先平均 5 个种子，再等权平均 12 个方向。末列对各集未舍入的内部宏值或外部表列宏值等权平均。

| 系统 | Mutagenicity | NCI1 | PROTEINS | 三集 ACC 均值 % |
| --- | ---: | ---: | ---: | ---: |
| V15_Native | 69.52 / 77.19 / 0.749 | 63.80 / 68.26 / 0.736 | 59.96 / 65.56 / 0.838 | 64.43 |
| V15_Full | 69.43 / 77.27 / 1.138 | 64.47 / 69.79 / 0.956 | 59.46 / 60.67 / 2.025 | 64.46 |
| DisRFM-E | 72.92 / — / — | 68.37 / — / — | 73.12 / — / — | 71.47 |
| DisRFM-S | 74.68 / — / — | 68.99 / — / — | 73.73 / — / — | 72.47 |
| DisRFM-H | 74.32 / — / — | 69.70 / — / — | 75.38 / — / — | 73.13 |
| GAA | 73.00 / — / — | 68.86 / — / — | 68.48 / — / — | 70.11 |
| DEAL | 69.77 / — / — | 68.86 / — / — | 69.99 / — / — | 69.54 |
| CIN | 59.20 / — / — | 49.62 / — / — | 72.86 / — / — | 60.56 |
| RieGrace | 72.72 / — / — | 65.62 / — / — | 68.75 / — / — | 69.03 |

外部 ACC 取自[DisRFM 基准](../../docs/disrfm_baseline.md)的 Edge Shift 表 22、20、18，依次对应 Mutagenicity、NCI1、PROTEINS。按仓库约定，跨协议只比较点估计，不能据此推断统计显著性。表中 — 表示外部表未提供该指标。

[逐方向分析与机制诊断](reports/ANALYSIS.md)列出相对各 DisRFM 版本的点差。从归档 JSON 直接计算的 Full 三集均值为 64.46%，夜间总报列为 64.45%，此处以未舍入输入为准。

## 封存与复算

下表为[夜间总报](../../docs/sota_proposals_20261219/OVERNIGHT_SOTA_REPORT.md)记录的摘要前缀。各行链接指向完整方向表，旁边的 results_aggregate.json 保存未舍入结果。

| 数据集与原始报告 | BLIND FREEZE | SCORED | INDEPENDENT VERIFY |
| --- | ---: | ---: | ---: |
| [Mutagenicity](reports/Mutagenicity/REPORT.md) | 77cc625c | 1ab05bd6 | `units=60 rescored=True` |
| [NCI1](reports/NCI1/REPORT.md) | dd186ff5 | 6ae03603 | `units=60 rescored=True` |
| [PROTEINS](reports/PROTEINS/REPORT.md) | bf9447d9 | 3938b797 | `units=60 rescored=True` |

## 复现

在本实验目录使用服务器的 gda 环境及已准备的原始数据。将 GPU_INDEX 设为已选空闲物理卡号，将 RUN_ROOT 设为全新的运行根目录，避免覆盖封存记录。

```bash
for ds in Mutagenicity NCI1 PROTEINS; do
  bash run.sh "$ds" "${GPU_INDEX:?}" 2 "${RUN_ROOT:?}/$ds" || break
done
```

脚本依次完成预检、分源准备、盲运行、封存、评分与独立复算。逐集核对 `rescored=True`。
