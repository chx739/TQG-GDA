# GraphCPF V14 · 从图中属性的排列估计目标标签矩

**v1.4 · 已完成 Mutagenicity S 轨正式运行与独立复算（`rescored=True`），主门槛未通过（`-4.06 pp`），停止外推。**

[预注册设计](docs/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_V14_Graph_Label_Moments_CN.md) · [算法与输出清单](configs/plan.json) · [Mutagenicity 登记](datasets/Mutagenicity/plan.json) · [独立分析](reports/Mutagenicity/ANALYSIS.md) · [客观台账](reports/Mutagenicity/REPORT.md) · [跨数据集汇总](reports/SUMMARY.md)

## 结果与证据

| 数据集及划分 | 主指标 | 预注册主比较与区间 | 公开参照（DisRFM Table 22） | 复算状态 | 证据 |
|---|---|---|---|---|---|
| Mutagenicity Edge Shift（12 方向 × 5 种子 = 60 单元，S 轨） | ACC (%) | `S_Full` `69.12%` vs `S_E37` `73.18%`，差 **`-4.0567 pp`**（Clustered 95% CI `[-4.2090, -3.9138]`，Gate 1 `FAIL`） | 相对 DisRFM-H (`74.32%`) `-5.20 pp` / DisRFM-S (`74.68%`) `-5.56 pp`（跨协议点差） | `rescored=True`（`BLIND FREEZE 73b4d926...`） | [分析报告](reports/Mutagenicity/ANALYSIS.md) · [评分台账](reports/Mutagenicity/REPORT.md) · [运行日志](logs/Mutagenicity/run.log) |

## 核心结论

- **全部 12 方向负迁移（0/0/12）**：步骤一 `Level` 激活率 `0%`（`S_Level − S_E37 = 0.00 pp`），全部 `-4.06 pp` 退化均来自步骤二 `Shape`（激活率 `96.7%`，`66.7%` 撞限幅天花板）。
- **机制证伪**：打乱目标排列配对的 `S_Shuffle` 为 `72.81%`（`S_Full − S_Shuffle = -3.69 pp`，12/12 方向 `Full` 输给 `Shuffle`），证实目标批排列探针沿类别方向 $d$ 发生与外貌相关的系统性同向漂移且不被正交残差 $o$ 报警。
- **事后 27 格上界仍为负**：最保守挡位 `H27` 宏 ACC 仅 `71.39%`（仍低于 `S_E37` `-1.79 pp`）；源内选参 `S_Tuned` 为 `69.64%`（`-3.54 pp`）。按止损原则**停止扩展至 NCI1 / PROTEINS**（相关接入代码保留在 `datasets/{NCI1,PROTEINS,ext}/` 备查，未启动训练）。

## 执行摘要

- 锁定快照 SHA-256：`94745224cad7cc7478e6b2773bff286c5b726a8351efb94d8f0d900c8f8a968a`（见 [snapshot.sha256](scripts/snapshot.sha256)）
- 双机 3×RTX 4080 SUPER 分源训练（`S_0`: `2306s`、`S_1`: `2251s`、`S_2+S_3`: `4406s`）+ `2 * 4080s` 统一汇合/盲封存/独立评分/独立复算（`75s`）。
