# V28 数据登记

[统一实验设计](../docs/EXPERIMENT_DESIGN.md) · [参数与键表](../configs/plan.json) · [公开基准](../../../docs/disrfm_baseline.md)

| 数据集 | 图数 | Node · DisRFM-H | Edge · DisRFM-H |
|---|---:|---|---|
| Mutagenicity | 4,337 | [T21 · 74.73](Mutagenicity_node/plan.json) | [T22 · 74.32](Mutagenicity_edge/plan.json) |
| NCI1 | 4,110 | [T19 · 70.49](NCI1_node/plan.json) | [T20 · 69.70](NCI1_edge/plan.json) |
| PROTEINS | 1,113 | [T17 · 75.68](PROTEINS_node/plan.json) | [T18 · 75.38](PROTEINS_edge/plan.json) |

六项均为 `ready`，已通过远端无标签预检。每项沿用 V27 的四份域索引和三份非类别图输入摘要。V19 强源按各自已登记的输入模式额外读取边类型或连续节点属性，主方法的函数输入只含基础图结构和节点类型。同域的额外字段与基础图共用存储。图类别不进入公开文件或无标签预检。原始输入与运行环境在获准的远端流程中核验。
