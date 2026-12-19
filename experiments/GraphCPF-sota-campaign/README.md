# GraphCPF SOTA campaign · Round 1

本轮检验共享 Stage A 特征后，校准、先验修正与算子更新能否提高 Edge Shift 分类准确率。**E4 + LR 在三个数据集的 ACC 均最高，三集均值 70.75%。** 固定叠加模型在 NCI1 和 PROTEINS 改善了排序和概率损失，但 ACC 均下降。

统一采用 3×128 LN-GINE 骨干，基线对 E4 成员的源端逻辑回归预测取平均。挑战系统包括 V15 改版、top1_answer、BBSE 先验修正、算子更新及其叠加，源端 Platt 校准允许自由截距。按[冻结设计](docs/EXPERIMENT_DESIGN.md)，fixed 使用默认配置，selected 仅由源域边密度两端的代理任务选配置。基线两行复用同一预测。

严格 **K=0**。Linux Landlock 限制源任务只能读取本源私有标签，目标图仅以无标签形式参与适配。目标标签不参与训练、选参或定阈值。盲封存完成后才由独立进程评分和复算。

## 三集结果

各格依次为 **ACC % / ROC-AUC % / NLL**，前两项越高越好，NLL 越低越好。每方向先平均 5 个种子，再等权平均 12 个方向。末列对各集未舍入的内部宏值或外部表列宏值等权平均。

| 系统 | Mutagenicity | NCI1 | PROTEINS | 三集 ACC 均值 % |
| --- | ---: | ---: | ---: | ---: |
| base_e4_lr/fixed | 72.81 / 79.23 / 0.757 | 67.49 / 70.23 / 0.707 | 71.95 / 67.76 / 0.597 | 70.75 |
| base_e4_lr/selected | 72.81 / 79.23 / 0.757 | 67.49 / 70.23 / 0.707 | 71.95 / 67.76 / 0.597 | 70.75 |
| v15_sota/fixed | 72.54 / 79.25 / 0.594 | 66.90 / 69.81 / 0.633 | 65.26 / 67.34 / 0.618 | 68.23 |
| v15_sota/selected | 72.52 / 79.24 / 0.589 | 67.24 / 70.02 / 0.626 | 65.26 / 67.57 / 0.618 | 68.34 |
| top1_answer/fixed | 72.11 / 79.24 / 0.593 | 65.94 / 70.45 / 0.625 | 65.40 / 67.66 / 0.618 | 67.82 |
| top1_answer/selected | 72.21 / 79.30 / 0.591 | 65.86 / 70.47 / 0.625 | 64.87 / 67.35 / 0.623 | 67.65 |
| top2_bbse/fixed | 72.13 / 79.23 / 0.595 | 66.42 / 70.23 / 0.646 | 67.84 / 67.76 / 0.598 | 68.80 |
| top2_bbse/selected | 72.22 / 79.23 / 0.591 | 66.56 / 70.23 / 0.639 | 67.72 / 67.76 / 0.601 | 68.83 |
| top3_operator/fixed | 72.18 / 79.27 / 0.592 | 66.14 / 70.23 / 0.626 | 67.51 / 68.62 / 0.599 | 68.61 |
| top3_operator/selected | 72.17 / 79.26 / 0.592 | 66.15 / 70.22 / 0.626 | 67.26 / 68.51 / 0.601 | 68.53 |
| stacked_sota/fixed | 71.92 / 79.20 / 0.598 | 66.61 / 70.47 / 0.646 | 68.94 / 68.59 / 0.592 | 69.16 |
| stacked_sota/selected | 71.96 / 79.18 / 0.595 | 67.04 / 70.38 / 0.638 | 68.37 / 67.94 / 0.598 | 69.12 |
| DisRFM-E | 72.92 / — / — | 68.37 / — / — | 73.12 / — / — | 71.47 |
| DisRFM-S | 74.68 / — / — | 68.99 / — / — | 73.73 / — / — | 72.47 |
| DisRFM-H | 74.32 / — / — | 69.70 / — / — | 75.38 / — / — | 73.13 |
| GAA | 73.00 / — / — | 68.86 / — / — | 68.48 / — / — | 70.11 |
| DEAL | 69.77 / — / — | 68.86 / — / — | 69.99 / — / — | 69.54 |
| CIN | 59.20 / — / — | 49.62 / — / — | 72.86 / — / — | 60.56 |
| RieGrace | 72.72 / — / — | 65.62 / — / — | 68.75 / — / — | 69.03 |

外部 ACC 取自[DisRFM 基准](../../docs/disrfm_baseline.md)的 Edge Shift 表 22、20、18，依次对应 Mutagenicity、NCI1、PROTEINS。按仓库约定，跨协议只比较点估计，不能据此推断统计显著性。表中 — 表示外部表未提供该指标。

[逐方向分析与机制诊断](reports/ANALYSIS.md)列出相对各 DisRFM 版本的点差。同一策略横向比较，避免按目标集择优拼接。

## 封存与复算

下表为[夜间总报](../../docs/sota_proposals_20261219/OVERNIGHT_SOTA_REPORT.md)记录的摘要前缀。各行链接指向完整方向表，旁边的 results_aggregate.json 保存未舍入结果。

| 数据集与原始报告 | BLIND FREEZE | SCORED | INDEPENDENT VERIFY |
| --- | ---: | ---: | ---: |
| [Mutagenicity](reports/Mutagenicity/REPORT.md) | 9b16c016 | 8872de0a | `units=60 outputs=720 rescored=True` |
| [NCI1](reports/NCI1/REPORT.md) | 5e5a9643 | 801ca297 | `units=60 outputs=720 rescored=True` |
| [PROTEINS](reports/PROTEINS/REPORT.md) | faa5d79b | 5a6b1fa9 | `units=60 outputs=720 rescored=True` |

## 复现

在本实验目录使用服务器的 gda 环境及已准备的原始数据和 graphcpf-sota-deps 依赖目录。将 GPU_INDEX 设为已选空闲物理卡号，将 RUN_ROOT 设为全新的运行根目录，避免覆盖封存记录。

```bash
for ds in Mutagenicity NCI1 PROTEINS; do
  bash run.sh "$ds" "${GPU_INDEX:?}" 2 "${RUN_ROOT:?}/$ds" || break
done
```

脚本依次完成预检、分源准备、盲运行、封存、评分与独立复算。逐集核对 `rescored=True`。
