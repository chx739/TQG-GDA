# SCDA 实验台账

新建实验请先复制标准模板目录：[`_template/`](_template/README.md)（`cp -r experiments/_template experiments/<EXP_NAME>`），遵循 `README.md` / `docs/` / `src/` / `scripts/` / `configs/` / `tests/` / `logs/` / `reports/` / `results/` 标准布局。

| 实验 | 目录 | 范围 | 状态与核心结论 |
|---|---|---|---|
| SCDA S1 | [SCDA-v1](SCDA-v1/README.md) | Mutagenicity Edge Shift（3 层 `global_add_pool` GINE 主线 + 归档 `global_mean_pool` 对照），E0–E3，12 方向 × 3 种子 | **已完成并独立校验（`rescored=True`），跨池化双向证伪，不启动 E4**：`add_pool` B7 宏 ACC `67.93%`（vs B0 `67.26%` +0.67 pp / vs B1 `67.81%` +0.12 pp / vs 置乱 B4 `67.97%` −0.04 pp / vs DisRFM-S `74.68%` −6.75 pp，E0-b 自由范数上限 `75.33%`）；归档 `mean_pool` B7 宏 ACC `66.90%`（vs B4 `66.91%` −0.01 pp，E0-b 上限 `73.63%`）。[独立分析](SCDA-v1/reports/ANALYSIS.md) · [mean_pool 归档](SCDA-v1/reports/mean_pool_archive/ANALYSIS.md) |
