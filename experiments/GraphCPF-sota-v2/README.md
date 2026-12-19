# GraphCPF-sota-v2 · Edge Shift

**NCI1 的 stacked_sota_v2 达到 69.82% ACC**，比 DisRFM-S 高 0.83 pp，比 DisRFM-H 高 0.12 pp。相对 base_e4_lr，全部 12 个方向都提高。该优势未扩展到另两集，Mutagenicity 和 PROTEINS 的 stacked ACC 分别比底座低 0.97 和 1.11 pp。

[逐方向分析与失效诊断](reports/ANALYSIS.md) · [夜间实验总报告](../../docs/sota_proposals_20261219/OVERNIGHT_SOTA_REPORT.md)

## 方法与隔离

本轮检验去掉 Platt 自由截距后的迁移效果。源端只做温度缩放，保留零决策边界。以 E4 逻辑回归为底座，分别报告 V15、答案分支、双视图 BBSE 先验修正、算子分支及叠加结果。带边的 1/2 跳 motif 补充局部结构信息。

三集统一使用 3×128 单编码器和 A+U 双读出。A 包含 Sum/√n，U 汇总 mean、std、max。严格 K=0，目标标签不参与训练、调参或阈值选择。Linux Landlock 隔离各源私有标签，盲协调器无类别读取权限。全部预测封存后才评分。

## 三集结果

单元格依次为 **ACC % / AUC % / NLL**，前两项越高越好，NLL 越低越好。外部表未给出的指标记为 —。本实验均采用 `fixed` 策略。

| 系统 | Mutagenicity | NCI1 | PROTEINS | 平均 ACC % |
| --- | ---: | ---: | ---: | ---: |
| `base_e4_lr` | 72.81 / 79.23 / 0.7571 | 67.49 / 70.23 / 0.7068 | 71.95 / 67.76 / 0.5974 | 70.75 |
| `v15_sota_v2` | 71.80 / 79.08 / 0.6091 | 68.70 / 70.24 / 0.6195 | 70.88 / 68.69 / 0.5887 | 70.46 |
| `top1_answer_v2` | 72.74 / 79.19 / 0.5872 | 68.71 / 71.72 / 0.6041 | 70.40 / 67.04 / 0.5782 | 70.62 |
| `top2_bbse_v2` | 72.04 / 79.23 / 0.6070 | 68.71 / 70.23 / 0.6184 | 70.50 / 67.76 / 0.5879 | 70.41 |
| `top3_operator_v2` | 72.61 / 79.10 / 0.5899 | 67.43 / 70.25 / 0.6181 | 71.99 / 69.34 / 0.5707 | 70.68 |
| `stacked_sota_v2` | 71.84 / 79.21 / 0.6085 | 69.82 / 71.72 / 0.6103 | 70.84 / 67.72 / 0.5860 | 70.83 |
| DisRFM-E | 72.92 / — / — | 68.37 / — / — | 73.12 / — / — | 71.47 |
| DisRFM-S | 74.68 / — / — | 68.99 / — / — | 73.73 / — / — | 72.47 |
| DisRFM-H | 74.32 / — / — | 69.70 / — / — | 75.38 / — / — | 73.13 |
| GAA | 73.00 / — / — | 68.86 / — / — | 68.48 / — / — | 70.11 |
| DEAL | 69.77 / — / — | 68.86 / — / — | 69.99 / — / — | 69.54 |
| CIN | 59.20 / — / — | 49.62 / — / — | 72.86 / — / — | 60.56 |
| RieGrace | 72.72 / — / — | 65.62 / — / — | 68.75 / — / — | 69.03 |

每个方向先平均 5 个种子，再等权平均 12 个方向。三集均值对数据集等权，不按图数加权。外部 ACC 取[DisRFM 基准](../../docs/disrfm_baseline.md)的 Edge Shift 表 22、20、18，仅作跨协议点估计比较。

## 封存与复算

下表摘自总报告，前两列摘要只展示前缀。点击数据集可查看方向明细。

| 数据集 | BLIND FREEZE | SCORED | INDEPENDENT VERIFY |
| --- | ---: | ---: | ---: |
| [Mutagenicity](reports/Mutagenicity/REPORT.md) | 93737a93 | 31a42bc6 | units=60 outputs=360 rescored=True |
| [NCI1](reports/NCI1/REPORT.md) | 35872b6f | 70f9f091 | units=60 outputs=360 rescored=True |
| [PROTEINS](reports/PROTEINS/REPORT.md) | c6c8423d | 2a1d1978 | units=60 outputs=360 rescored=True |

## 复现

在配置好数据和依赖的 Linux 服务器上，从本实验目录调用 [run.sh](run.sh)。将 `GPU` 设为所选物理卡号，`WORK` 设为仓库外新的绝对工作路径。下面按阶段展开，先完成全部盲封存。

```bash
set -eu
: "${GPU:?}" "${WORK:?}"
for ds in Mutagenicity NCI1 PROTEINS; do
  args=(--dataset "$ds" --raw-dir "/root/autodl-tmp/datasets/$ds" --work-dir "$WORK/$ds")
  bash run.sh preflight "${args[@]}"
  bash run.sh prepare-sources "${args[@]}"
  bash run.sh run "${args[@]}" --gpu-index "$GPU"
  bash run.sh freeze --work-dir "$WORK/$ds"
done
```

将本次输出的完整封存摘要按上述顺序赋给 `M_SHA`、`N_SHA`、`P_SHA`，再分别启动评分与独立复算进程。摘要前缀不能代替完整值。

```bash
for ds in Mutagenicity NCI1 PROTEINS; do
  args=(--dataset "$ds" --raw-dir "/root/autodl-tmp/datasets/$ds" --work-dir "$WORK/$ds"
        --freezes "$M_SHA" "$N_SHA" "$P_SHA")
  bash run.sh score "${args[@]}"
  bash run.sh verify "${args[@]}"
done
```
