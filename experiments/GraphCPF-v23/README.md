# GraphCPF V23 · 用目标图识别消息传递方式

**实验已完成，三端均通过独立复算。** 在单源、目标标签预算 K=0 的六个开发划分中，V23 在 PROTEINS 两个划分及 NCI1 Node 超过纯源 GIN。三个划分也超过源内替代，但与等幅目标方向对照的差距均小于 0.05 个百分点。现有证据支持部分任务从真实目标图获益，无法确认源约束选向带来额外提升。

[原始设计稿](docs/GraphCPF_V23_Design_CN.md) · [设计逐项核对](reports/DESIGN_REVIEW.md) · [主实验分析](reports/ANALYSIS.md) · [主实验 12 方向](reports/MAIN_DIRECTIONS.md) · [超参搜索](reports/HYPERPARAM_SEARCH.md) · [结果与外部基准](reports/SUMMARY.md)

## 五种子主实验与两种子搜索

ACC 单位为 %，差值单位为百分点。主实验胜平负比较 12 个方向上的 target 与 src。搜索提升数统计九个配置中超过各自纯源基线的配置数。每行末尾都能查看完整方向明细。

| 划分 | 纯源 ACC | V23 ACC | 差值 | 主实验胜/平/负 | 搜索提升数 | 12 方向 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 71.13 | 69.51 | -1.62 | 1/0/11 | 0/9 | [四臂](reports/Mutagenicity_node/ANALYSIS.md) · [九配置](reports/Mutagenicity_node/SEARCH_DIRECTIONS.md) |
| Mutagenicity Edge | 71.03 | 69.61 | -1.42 | 1/0/11 | 0/9 | [四臂](reports/Mutagenicity_edge/ANALYSIS.md) · [九配置](reports/Mutagenicity_edge/SEARCH_DIRECTIONS.md) |
| NCI1 Node | 62.01 | 62.51 | +0.50 | 9/0/3 | 8/9 | [四臂](reports/NCI1_node/ANALYSIS.md) · [九配置](reports/NCI1_node/SEARCH_DIRECTIONS.md) |
| NCI1 Edge | 62.83 | 62.01 | -0.82 | 3/0/9 | 1/9 | [四臂](reports/NCI1_edge/ANALYSIS.md) · [九配置](reports/NCI1_edge/SEARCH_DIRECTIONS.md) |
| PROTEINS Node | 66.18 | 67.00 | +0.83 | 8/1/3 | 9/9 | [四臂](reports/PROTEINS_node/ANALYSIS.md) · [九配置](reports/PROTEINS_node/SEARCH_DIRECTIONS.md) |
| PROTEINS Edge | 65.68 | 66.99 | +1.31 | 11/0/1 | 9/9 | [四臂](reports/PROTEINS_edge/ANALYSIS.md) · [九配置](reports/PROTEINS_edge/SEARCH_DIRECTIONS.md) |

![五种子主实验在六个划分上的方向差异](reports/figures/main-direction-deltas.svg)

**方向比均值更能说明风险。** NCI1 Edge 从域 0 到域 3 提高 3.71 个百分点，反向却下降 6.89 个百分点。PROTEINS Edge 的 11 个方向提升，但与 iso 比较时仅 6 胜 6 负。

## 阅读与复核

- [运行登记](docs/EXPERIMENT_DESIGN.md)和[原配置](configs/plan.json)固定主键 `main/raw/main/target`。内含六个划分、主实验四臂和九组离散搜索。未追加 confirm，也没有根据结果切换主方法。
- [原始脚本](scripts/run_graphcpf_v23.sh)与设计稿保留附件字节。[实际调度](src/dispatch.py)加载原算法，隔离源训练、单目标盲适配、封存与评分。[增量调度](ops/README.md)将每卡并发上限调整为 12。
- [复算证据](reports/EVIDENCE.md)包括原始聚合 CSV、评分和独立复算收据。[归档核验与复现说明](reports/REPRODUCTION.md)列出运行文件清单、环境、训练预算和限制。仓库不含标签、逐图预测或模型。
- [实验总台账](../README.md)按方法组织本项目。六个 `plan.json` 中的 `planned` 保留预注册时的状态，最终状态见[汇总页](reports/SUMMARY.md)。
