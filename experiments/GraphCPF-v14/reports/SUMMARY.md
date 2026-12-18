# 跨数据集结果

按预注册的主指标和判据逐行更新。未复算的集合保留状态，不填正式成绩。公开参照只列同数据集、同划分的点差。

| 数据集及划分 | 角色 | 状态 | 主模型 | 主指标 | 主比较与 95% CI | 公开参照 | 报告 |
|---|---|---|---|---|---|---|---|
| Mutagenicity Edge Shift（12 方向 × 5 种子，S 轨） | 开发主集 | `rescored=True`（Gate 1 `FAIL`） | `S_Full` `69.12%`（`S_E37` `73.18%`） | ACC (%) | `S_Full − S_E37 = -4.0567 pp`（Clustered `[-4.2090, -3.9138]`）；`S_Full − S_Shuffle = -3.6930 pp` | DisRFM-H `-5.20 pp` / DisRFM-S `-5.56 pp`（Table 22，跨协议点差） | [分析报告](Mutagenicity/ANALYSIS.md) · [评分台账](Mutagenicity/REPORT.md) |
| NCI1 Edge Shift | 计划扩展集 | `ready`（已止损未运行） | — | ACC (%) | — | DisRFM Table 20 | — |
| PROTEINS Edge Shift | 计划扩展集 | `ready`（已止损未运行） | — | ACC (%) | — | DisRFM Table 18 | — |
