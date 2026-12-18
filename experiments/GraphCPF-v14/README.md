# GraphCPF V14 · 从图中属性的排列估计目标标签矩

**v1.4 · Mutagenicity S 轨已完成正式运行与独立复算（`rescored=True`），预注册 Q1–Q6 主门槛全部未通过，停止本版路线外推。**

[预注册设计](docs/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_V14_Graph_Label_Moments_CN.md) · [算法与输出清单](configs/plan.json) · [Mutagenicity 登记](datasets/Mutagenicity/plan.json) · [独立分析（按 Q1–Q6）](reports/Mutagenicity/ANALYSIS.md) · [客观台账](reports/Mutagenicity/REPORT.md) · [跨数据集汇总](reports/SUMMARY.md)

## 结果与证据

| 数据集及划分 | 主指标 | 预注册主比较与区间 | 公开参照（DisRFM Table 22） | 复算状态 | 证据 |
|---|---|---|---|---|---|
| Mutagenicity Edge Shift（12 方向 × 5 种子 = 60 单元，S 轨） | ACC (%) | `S_Full` **`69.12%`** vs `S_E37` **`73.18%`**，差 **`-4.0567 pp`**（Clustered 95% CI `[-4.2090, -3.9138]`；0/0/12 全负迁移） | 相对 DisRFM-H (`74.32%`) `-5.20 pp` / DisRFM-S (`74.68%`) `-5.56 pp`（跨协议点差） | `rescored=True`（`BLIND FREEZE 73b4d926...`） | [分析报告](reports/Mutagenicity/ANALYSIS.md) · [评分台账](reports/Mutagenicity/REPORT.md) · [运行日志](logs/Mutagenicity/run.log) |

## 预注册研究问题 Q1–Q6 结论一览

对照 [EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) §0 与 §5.3 顺序裁决表：

| 研究问题 | 主配对比较 | 实测差值 (pp) | Gate 裁决（生效） | 结论 |
|---|---|---:|---|---|
| **Q1 实用增量与防偏置** | `S_Full − S_E37` / `S_Level − S_E37` | `-4.0567` / `0.0000` | Gate 1 `FAIL` / Gate 1L `FAIL` | 6 项防偏置条件全败（BA `-4.33`、桶内 AUC `-4.96`、少数类召回 `-5.11` 且 12/12 方向下降）；`Level` 零激活 |
| **Q2 水平 vs 重排解耦** | `S_Full − S_Level` / `S_Shape − S_E37` | `-4.0567` / `-4.0567` | Gate 2 `NOT_ENTERED`（局部 `FAIL`） | 全部退化 100% 来自步骤二 `Shape`（激活率 `96.7%`，`66.7%` 撞限幅） |
| **Q3 目标配对信息必要性** | `S_Full − S_Shuffle` / `− S_WrongAvg` / `− S_SourceW_Mix` | `-3.6930` / `-0.0984` / `-0.9751` | Gate 3 `NOT_ENTERED`（局部 `FAIL`） | 核心可证伪预测被反向证伪：打乱配对后 ACC 回升至 `72.81%`，证实目标排列探针存在沿类别方向 $d$ 的共线规模漂移 |
| **Q4 属性排列独特性** | `S_Full − S_DescReplace` | ACC `+1.5595`（AUC `-0.5213`） | Gate 4 `NOT_ENTERED`（局部 `PASS`） | 仅因 `DescReplace`（`67.56%`）在默认阈值下亏得更惨，排序质量反低于 `DescReplace` |
| **Q5 单模型复核** | `S_E1_Full − S_E1` | `-3.1775` | Gate 5 `FAIL` | 单模型（`71.86% → 68.68%`）同样全线退化，不依赖集成 |
| **Q6 源内超参搜索可兑现性** | `S_Tuned − S_Full` / `S_Tuned − S_E37` | `+0.5195` / `-3.5372` | Gate 6 `FAIL` | 源内选参仍大幅落后源模型；事后 27 格最优 `H27` 仅 `71.39%`（`-1.79 pp`），排除超参原因 |

## 止损决定与执行摘要

- **止损决定**：按预注册 §5.3，Gate 1 与 Gate 1L 均未通过，**终止 V14 线性排列矩路线，不再投入算力运行 NCI1 / PROTEINS**（相关接入代码保留于 `datasets/{NCI1,PROTEINS,ext}/` 备查）。
- **底座复现与算力**：前 3 种子相对 V12 历史 RTX 3090 点差仅 `V12_S_E37: -0.19 pp`，证明源宿主训练正常。双机 3×RTX 4080 SUPER 分源训练（`S_0` `2306s`、`S_1` `2251s`、`S_2+S_3` `4406s`）+ `2 * 4080s` 汇合/盲封存/独立评分/复算（`75s`），锁定快照 `94745224cad7cc7478e6b2773bff286c5b726a8351efb94d8f0d900c8f8a968a`。
