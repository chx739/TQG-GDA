# V22.1 数据集与划分登记

每个划分沿用仓库公开的四个域。源域和目标域互异，共 12 个有向任务。对每个方向配对使用 3405 至 3409 五个种子，得到 60 个方向与种子组合。每条输出是一种方法对该组合全部目标图给出的 logit 向量。

| 划分 | P0 / P1 / P2 / P3 图数 | 主矩阵输出向量数 | DisRFM-H 表号 |
|---|---|---:|---:|
| [Mutagenicity Node](Mutagenicity_node/plan.json) | 1084 / 1084 / 1084 / 1085 | 600 | 21 |
| [Mutagenicity Edge](Mutagenicity_edge/plan.json) | 1084 / 1084 / 1084 / 1085 | 600 | 22 |
| [NCI1 Node](NCI1_node/plan.json) | 1027 / 1027 / 1027 / 1029 | 600 | 19 |
| [NCI1 Edge](NCI1_edge/plan.json) | 1027 / 1027 / 1027 / 1029 | 600 | 20 |
| [PROTEINS Node](PROTEINS_node/plan.json) | 278 / 278 / 278 / 279 | 720 | 17 |
| [PROTEINS Edge](PROTEINS_edge/plan.json) | 278 / 278 / 278 / 279 | 720 | 18 |

主矩阵输出 A 至 J，另在每个 PROTEINS 划分上加入两条源内选轮输出。搜索按预注册网格单独封存。每个登记的 `pins` 以仓库根目录为基准，`inputs.raw_sha256` 的文件名以 `inputs.raw_root` 为基准。索引摘要、图数及图输入摘要来源于 V20 登记。本次文档核对覆盖索引文件的摘要与数组长度。原始输入文件的运行时完整性由远端预检核实。

`*_node_labels.txt` 提供可见的离散节点输入。分类任务的私有整图标签存于 `*_graph_labels.txt`，按源或评分角色授权读取。三个数据集统一使用源拟合节点编码、邻接端点、固定缺失值处理以及相同 GIN。Edge Shift 指既定的分域方式。各划分在 V19、V20 开发中均已看分。

[研究问题、实验臂及统计口径](../docs/EXPERIMENT_DESIGN.md) · [基准表](../../../docs/disrfm_baseline.md)
