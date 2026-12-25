# GraphCPF V27.1-F · 去掉投影中的图表示模长

[复验机制与退化判据](reports/MECHANISMS.md) · [两轮最高分和超参配置](../../../reports/SEARCH_PEAKS.md)

[V27 系列联合报告与 72 个方向对照](../../../reports/COMPARISON.md) · [V27 母版](../../../README.md)

**开发探索 · rc03 独立 Tier-1 PASS，六项全量实验已封存并通过独立复算。**

[主报告](reports/SUMMARY.md) · [72 个方向](reports/directions_72.csv) · [全量搜索](reports/SEARCH.md) · [跨版本对照](reports/cross_version.csv) · [证据与成本](reports/EVIDENCE.md)

这次检验去掉投影输入的模长能否改善跨域迁移。建议保留 V27 的原投影。NCI1 Node、Edge 主方法准确率分别下降 5.076 和 4.932 个百分点。PROTEINS 近单类风险降低，但两个划分都未通过预注册的缓解标准。固定臂变弱造成的相对增益不能当成版本提升。

[预注册](docs/EXPERIMENT_DESIGN.md) · [共同方法与对照](../../../docs/METHOD_CONTRACT.md) · [三组搜索](../../../docs/SEARCH.md) · [运行说明](reports/IMPLEMENTATION_CHECKS.md)

使用分块仿射求值，禁止仅导出舍入后的扁平向量。此前 V27.1 的失败现场独立保留。本次是看过 V27 成绩后的开发探索，六项均使用相同的单位向量投影。主方法 R0.A01 与本轮固定系数 F01 配对，另对照母版以识别起点变化。按[登记](datasets/README.md)覆盖六项，所有统计按划分单列。

## 从干净工作树重建

**先按[导出说明](../../../reports/REBUILD.md)还原运行路径和共享基准表换行。** 下面的命令只在导出副本的 `experiments/GraphCPF-v27-1f` 中执行。归档目录与历史运行目录层级不同。

在一份全新的远端 Linux 工作树中保留本目录、母版 GraphCPF-v27、登记索引和仓库公共文件。以本方法为当前目录执行一次 `bash scripts/stage.sh`。脚本先按 [rc02 依赖清单](configs/parent-rc02.json)校验母版，在当前工作树补齐未变化的模块、测试和三个网格。脚本拒绝覆盖。重新建树时从原始目录开始。母版的任何结果、收据、模型、数据缓存均不参与重建。

运行 `bash scripts/pipeline.sh snapshot` 和 `bash scripts/pipeline.sh preflight`。按[母版流程](../../../reports/IMPLEMENTATION_CHECKS.md)执行合成测试与独立复核。真实执行使用本版本独立的批准、根目录和阶段摘要。联合封存后单独放行 score 与 verify。运行时模块名和环境变量继续使用 v27 前缀。完整操作以 SOP 和本次预注册为准。
