# GraphCPF 实验台账

新建实验请先复制标准模板目录（`cp -r experiments/_template experiments/<EXP_NAME>`），遵循 `README.md` / `docs/` / `src/` / `scripts/` / `configs/` / `tests/` / `logs/` / `reports/` / `results/` 标准布局，`results/` 由 Git 忽略。[实验模板](_template/README.md)

首个实验 GraphCPF-v1 的研究问题与方法见 [GraphCPF v1 设计](../docs/GraphCPF_v1_Design_CN_Condensed.md)。

| 实验 | 目录 | 范围 | 状态与核心结论 |
|---|---|---|---|
| GraphCPF v1 | [GraphCPF-v1](GraphCPF-v1/README.md) | Mutagenicity Edge Shift（2 层 `mean+max` GINE，A/B/C 严格对齐对照），12 方向 × 3 种子 | **代码、设计、Landlock 隔离与两轮独立审核均已完成（27/27 测试通过），待用户批准启动正式运行**。[预注册设计](GraphCPF-v1/docs/EXPERIMENT_DESIGN.md) |
