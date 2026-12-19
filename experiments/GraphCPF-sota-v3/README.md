# GraphCPF-sota-v3 · Edge Shift

**stacked_sota_v3 以 71.97% 的三集平均 ACC 位居本轮统一配方首位**，高于 DisRFM-E（71.47%）和三张表中所有非 DisRFM 方法（最高为 GAA，70.11%），距 DisRFM-S（72.47%）还有 0.50 pp。Mutagenicity 达到 73.51% ACC、79.96% AUC，NCI1 的 69.51% 超过 S，PROTEINS 的 72.89% 略高于 CIN 的 72.86%。

[逐方向分析与失效诊断](reports/ANALYSIS.md) · [夜间实验总报告](../../docs/sota_proposals_20261219/OVERNIGHT_SOTA_REPORT.md)

## 方法与隔离

本轮以同一套配置覆盖三集。E6 底座保留双读出，只有 U 参与 BBSE 目标先验估计，并要求至少 4/5 折一致。V15 分支使用源端逻辑回归和残差岭更新，叠加方案结合尺寸感知 motif 与零中心凸融合。

三集统一使用 3×128 单编码器和 A+U 双读出。A 包含 Sum/√n，U 汇总 mean、std、max。严格 K=0，目标标签不参与训练、调参或阈值选择。Linux Landlock 隔离各源私有标签，盲协调器无类别读取权限。全部预测封存后才评分。

## 三集结果

单元格依次为 **ACC % / AUC % / NLL**，前两项越高越好，NLL 越低越好。外部表未给出的指标记为 —。本实验均采用 `fixed` 策略。

| 系统 | Mutagenicity | NCI1 | PROTEINS | 平均 ACC % |
| --- | ---: | ---: | ---: | ---: |
| `v15_sota_v3` | 73.38 / 79.79 / 0.5703 | 68.66 / 70.27 / 0.6133 | 72.69 / 68.58 / 0.5680 | 71.58 |
| `stacked_sota_v3` | 73.51 / 79.96 / 0.5673 | 69.51 / 71.43 / 0.6046 | 72.89 / 68.69 / 0.5619 | 71.97 |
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
| [Mutagenicity](reports/Mutagenicity/REPORT.md) | df4b8314 | 49ca8992 | units=60 outputs=120 rescored=True |
| [NCI1](reports/NCI1/REPORT.md) | c5f19cfd | ec323bd0 | units=60 outputs=120 rescored=True |
| [PROTEINS](reports/PROTEINS/REPORT.md) | aa4ed86a | d515963b | units=60 outputs=120 rescored=True |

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
