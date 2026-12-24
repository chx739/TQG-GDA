# GraphCPF V25.1 · 强源分类器之后的目标曲率

**开发探索，六个划分均已联合盲封、独立评分并复算通过。** 2026-12-24，仅双卡 RTX 4080 SUPER。主方法为 75 轮 EMA 的单个 GIN，将分类头与三个 GIN 层方向联合更新的 S01 与强源重拟合 S00 配对比较。每划分 12 方向、5 种子和 135 格全量搜索。

相对强源，Node / Edge 的平均 ACC 变化为 Mutagenicity −0.023 / −0.166 pp，PROTEINS +3.477 / +3.657 pp，NCI1 +0.666 / +0.786 pp。六个划分均未同时满足预注册稳定性条件。联合更新未在任何划分净胜仅头对照。所有数据均有开发历史，不能作为未见确认集。

- [主报告](reports/ANALYSIS.md) · [分划分台账](reports/SUMMARY.md) · [全部方向](reports/MAIN_DIRECTIONS.md)
- [消融与训练轮数](reports/ABLATION_RESULTS.md) · [全量超参搜索](reports/HYPERPARAM_SEARCH.md) · [敏感性](reports/SENSITIVITY.md) · [诊断](reports/DIAGNOSTICS.md)
- [用户原稿](docs/GraphCPF_V25_1_Review_and_Design_CN.md) · [预注册设计](docs/EXPERIMENT_DESIGN.md) · [数据登记](datasets/README.md) · [网格](configs/grid.csv)
- [实现、复核与复现](reports/IMPLEMENTATION_CHECKS.md) · [生产成本](reports/COSTS.md) · [封存和复算证据](reports/EVIDENCE.md)
