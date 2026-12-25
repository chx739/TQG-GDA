# V27 六个开发划分

[主预注册](../docs/EXPERIMENT_DESIGN.md) · [共享计划](../configs/plan.json) · [仓库登记接口](../../_template/datasets/README.md)

各划分仅复用 V25.1 登记中的索引、无类别输入摘要、图数和基准元数据。过滤连续节点属性。只读取无向连接、节点所属图、离散节点类型，类别限独立角色按图号授权。旧版模型、预测和类别缓存均不复用。正式端须重新核验资产与 Linux 快照。

| 登记 | 图数 | 方向 × 全源种子 | 基准表 | 状态 |
|---|---:|---:|---:|---|
| [Mutagenicity_node](Mutagenicity_node/plan.json) | 4337 | 12 × 10 | 21 | ready |
| [Mutagenicity_edge](Mutagenicity_edge/plan.json) | 4337 | 12 × 10 | 22 | ready |
| [NCI1_node](NCI1_node/plan.json) | 4110 | 12 × 10 | 19 | ready |
| [NCI1_edge](NCI1_edge/plan.json) | 4110 | 12 × 10 | 20 | ready |
| [PROTEINS_node](PROTEINS_node/plan.json) | 1113 | 12 × 10 | 17 | ready |
| [PROTEINS_edge](PROTEINS_edge/plan.json) | 1113 | 12 × 10 | 18 | ready |

`runner` 指向分阶段执行入口。ready 只表示可进行无标签预检。变更科学文件须同步更新登记摘要，重新定级复核。
