# GraphCPF 实验台账

新建实验请先复制标准模板目录（`cp -r experiments/_template experiments/<EXP_NAME>`），遵循 `README.md` / `docs/` / `src/` / `scripts/` / `configs/` / `tests/` / `logs/` / `reports/` / `results/` 标准布局，`results/` 由 Git 忽略。[实验模板](_template/README.md)

首个实验 GraphCPF-v1 的研究问题与方法见 [GraphCPF v1 设计](../docs/GraphCPF_v1_Design_CN_Condensed.md)。

| 实验 | 目录 | 范围 | 状态与核心结论 |
|---|---|---|---|
| GraphCPF v1 | [GraphCPF-v1](GraphCPF-v1/README.md) | Mutagenicity Edge Shift（2 层 `mean+max` GINE，A/B/C 严格对齐对照，修复 `amax(dim=0)` 池化），12 方向 × 3 种子 | **已完成并独立校验（`rescored=True`），训练完全收敛**：A 宏 ACC `70.84%`（AUC `77.10%` / NLL `1.09`），B `71.07%`（AUC `77.05%` / NLL `1.08`），C `71.09%`（AUC `77.05%` / NLL `1.07`）；$\Delta_{\mathrm{overall}} = C-A = +0.25\text{ pp}$（8/0/4，`downscale` 6/0/0 +0.40 pp），$\Delta_{\mathrm{target}} = C-B = +0.01\text{ pp}$（95% CI 跨零，5/3/4，真实目标输入净增量几乎为零）。[独立分析](GraphCPF-v1/reports/ANALYSIS.md) · [客观台账](GraphCPF-v1/reports/REPORT.md) |
| GraphCPF v1-diag | [GraphCPF-v1-diag](GraphCPF-v1-diag/README.md) | 机制验证与成分归因（Phase 1 全 36 单元 D1–D3 + Phase 2-Pilot 12 单元 E1/E2 消融与梯度探针，复用封存 v1 检查点） | **已完成并双阶段独立校验（`rescored=True`），E3 与 Stage 2-Full 均未触发**：D1 `eta_dec = 11.46%`（> 10%，H1 未达标）；D2 `MSE_C - MSE_B = -0.0189`、E2 `cos(g_rec1, g_rec2) = 0.357`（H2 未达标）；D3 支持尺度漂移与 `source_M3` 读出/校准瓶颈（`mean` AUC `74.16%` / `add` ACC `68.49%` vs `mean+max` `64.99%`）；E1 `B_node_mlp_rec` 相对 `B_v1` `+0.45 pp` ACC / `+0.26 pp` AUC，`B_edge_only` 几乎持平；E2 `scan_lam05` 与 `target_only_rec_10` 测得显著正 `C-B`（`+0.30 / +0.28 pp` ACC），`scan_lam100` `C-A = +0.91 pp` ACC。[诊断报告](GraphCPF-v1-diag/reports/DIAGNOSTIC_REPORT.md) |
