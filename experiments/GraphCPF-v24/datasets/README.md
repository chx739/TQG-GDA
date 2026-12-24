# V24 数据与方向登记

[实验设计](../docs/EXPERIMENT_DESIGN.md) · [执行协议](../docs/PROTOCOL.md) · [DisRFM 原表](../../../docs/disrfm_baseline.md)

按沿用的公开划分登记图数、哈希和参考表。六份单元登记均为 ready，入口为 [pipeline.sh](../scripts/pipeline.sh)。配置总表中的 planned 和 authorization=false 是原始预注册状态，不提供执行权限。下列 H 为跨协议的原文平均 ACC 百分数，不是 V24 分数。E/S/H 三行全部列作参照，H 为主参照，逐方向按原表印刷精度（1 位小数）对齐，平均列保留原表 2 位小数。只报点差，若列胜平负则先把本方法四舍五入至同一印刷精度。与本轮配对比较分栏。

| 波次 | 划分计划 | 各域图数 0 / 1 / 2 / 3 | 参照表 | H |
|---|---|---|---:|---:|
| A | [Mutagenicity_node](Mutagenicity_node/plan.json) | 1084 / 1084 / 1084 / 1085 | 21 | 74.73 |
| A | [PROTEINS_edge](PROTEINS_edge/plan.json) | 278 / 278 / 278 / 279 | 18 | 75.38 |
| A | [NCI1_edge](NCI1_edge/plan.json) | 1027 / 1027 / 1027 / 1029 | 20 | 69.70 |
| B | [Mutagenicity_edge](Mutagenicity_edge/plan.json) | 1084 / 1084 / 1084 / 1085 | 22 | 74.32 |
| B | [PROTEINS_node](PROTEINS_node/plan.json) | 278 / 278 / 278 / 279 | 17 | 75.68 |
| B | [NCI1_node](NCI1_node/plan.json) | 1027 / 1027 / 1027 / 1029 | 19 | 70.49 |

- 方向为四域之间所有有序非自环对。种子固定 3405–3409，配对单位为同一划分、方向、种子。每划分 60 个单位，每单位 479 个去固定别名的向量键。Node 和 Edge 是两套划分，不共用词表、源拟合或验证结论。
- 每份计划的 registration 与 registration_sha256 追溯 V22.1 的同划分登记，pins 中的四个 data 路径指向现有域索引。Node 使用 node 前缀，Edge 使用 idx 前缀。路径从仓库根解析。raw_sha256 来自对应历史源输入登记，列图指示、邻接、节点类型及可用的连续节点输入。节点类型文件名中的 labels 指节点属性，与图分类类别分片分开。真实文件需在远端再次校验。
- 公共数据路径仅定位字段，不是分支条件。所有输入都经过相同的两列连续值与缺失位编码、源内离散嵌入和统一 GIN。图号、域号、路径与图大小均不得用作分类特征或切换逻辑。索引里的顺序固定，预处理限定在本源的相应拟合集。
- prior_target_results 列出近期已知的开发反馈入口，另有更早版本的历史使用。六个划分一律按参与开发处理。历史结果只用来提出问题，不进入训练角色的文件白名单。未读取真实目标类别作本轮选模。
