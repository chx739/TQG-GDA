**HOLD · 盲适配触发合并头硬判不一致，生产已停止，禁止评分和引用。** [失败记录](reports/SUMMARY.md)

# GraphCPF V27.1 · 去掉投影中的图表示模长

[预注册](docs/EXPERIMENT_DESIGN.md) · [共同方法与对照](../../../docs/METHOD_CONTRACT.md) · [三组搜索](../../../docs/SEARCH.md) · [进度与证据](reports/SUMMARY.md)

本次是看过 V27 成绩后的开发探索，[登记](datasets/README.md)的六项均使用相同的单位向量投影。计划将主方法 R0.A01 与本轮固定系数 F01 配对，另对照母版以识别起点变化。因硬判不一致，本轮未封存、未评分。后续 [V27.1-F](../GraphCPF-v27-1f/reports/SUMMARY.md) 单独预注册并从头训练，未复用本轮产物。

## 仅供回查失败现场

回查前先按[导出说明](../../../reports/REBUILD.md)还原共享基准表和原始路径。仅在导出副本的 `experiments/GraphCPF-v27-1` 中回查源码。

在一份全新的远端 Linux 工作树中保留本目录、母版 GraphCPF-v27、登记索引和仓库公共文件。以本方法为当前目录执行一次 `bash scripts/stage.sh`。脚本先按 [rc02 依赖清单](configs/parent-rc02.json)校验母版，在当前工作树补齐未变化的模块、测试和三个网格。脚本拒绝覆盖。重新建树时从原始目录开始。母版的任何结果、收据、模型、数据缓存均不参与重建。

上述步骤仅供追溯旧版本源码。原批次停止生产，禁止继续封存、评分或引用为实验结果。有效的对照见 [V27 系列联合报告](../../../reports/COMPARISON.md)。
