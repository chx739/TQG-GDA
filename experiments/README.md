# GraphCPF 实验台账

新建实验请先复制标准模板目录（`cp -r experiments/_template experiments/<EXP_NAME>`），遵循 `README.md` / `docs/` / `src/` / `scripts/` / `configs/` / `tests/` / `logs/` / `reports/` / `results/` 标准布局，`results/` 由 Git 忽略。[实验模板](_template/README.md)

首个实验 GraphCPF-v1 的研究问题与方法见 [GraphCPF v1 设计](../docs/GraphCPF_v1_Design_CN_Condensed.md)。

| 实验 | 目录 | 范围 | 状态与核心结论 |
|---|---|---|---|
| GraphCPF v1 | [GraphCPF-v1](GraphCPF-v1/README.md) | Mutagenicity Edge Shift（2 层 `mean+max` GINE，A/B/C 严格对齐对照，修复 `amax(dim=0)` 池化），12 方向 × 3 种子 | **已完成并独立校验（`rescored=True`），训练完全收敛**：A 宏 ACC `70.84%`（AUC `77.10%` / NLL `1.09`），B `71.07%`（AUC `77.05%` / NLL `1.08`），C `71.09%`（AUC `77.05%` / NLL `1.07`）；$\Delta_{\mathrm{overall}} = C-A = +0.25\text{ pp}$（8/0/4，`downscale` 6/0/0 +0.40 pp），$\Delta_{\mathrm{target}} = C-B = +0.01\text{ pp}$（95% CI 跨零，5/3/4，真实目标输入净增量几乎为零）。[独立分析](GraphCPF-v1/reports/ANALYSIS.md) · [客观台账](GraphCPF-v1/reports/REPORT.md) |
