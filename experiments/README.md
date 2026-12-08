# GraphCPF 实验台账

新建实验请先复制标准模板目录（`cp -r experiments/_template experiments/<EXP_NAME>`），遵循 `README.md` / `docs/` / `src/` / `scripts/` / `configs/` / `tests/` / `logs/` / `reports/` / `results/` 标准布局，`results/` 由 Git 忽略。[实验模板](_template/README.md)

首个实验 GraphCPF-v1 的研究问题与方法见 [GraphCPF v1 设计](../docs/GraphCPF_v1_Design_CN_Condensed.md)。

| 实验 | 目录 | 范围 | 状态与核心结论 |
|---|---|---|---|
| GraphCPF v1 | [GraphCPF-v1](GraphCPF-v1/README.md) | Mutagenicity Edge Shift（2 层 `mean+max` GINE，A/B/C 严格对齐对照），12 方向 × 3 种子 | **已完成并独立校验（`rescored=True`），B/C 均发生严重退化与恢复 MSE/NLL 爆炸**：A 宏 ACC `69.23%`（AUC `75.92%` / NLL `1.24`），B `55.91%`（NLL `135.88`），C `56.12%`（NLL `135.00`）；$\Delta_{\mathrm{overall}} = C-A = -13.12\text{ pp}$，$\Delta_{\mathrm{target}} = C-B = +0.21\text{ pp}$（95% CI 跨零）。[独立分析](GraphCPF-v1/reports/ANALYSIS.md) · [客观台账](GraphCPF-v1/reports/REPORT.md) |
