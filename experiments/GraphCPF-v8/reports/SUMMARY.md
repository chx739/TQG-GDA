# GraphCPF-v8 分数据集结果

统一执行[公共 SOP](../../../docs/experiment_sop.md)和[数据集登记协议](../../_template/datasets/README.md)。主模型为 D64 Full。每个数据集按 12 个方向等权计算宏 ACC，分别检验 Full 相对 C 和 Damp 的配对差，两项 95% 区间下界均严格大于零才通过 Q1。先验附账不替代 Full。公开标尺的跨协议点差仅用于定位。

| 数据集 · Edge Shift | 状态 | 宏 ACC | Full − C（pp） | Full − Damp（pp） | DisRFM-H 表号 | 证据 |
|---|---|---:|---|---|---|---|
| Mutagenicity | 已复算，Q1 未过 | 73.86927% | +0.10756 [0.02558, 0.18698] | −0.07691 [−0.20245, 0.04096] | 22 | [分析](ANALYSIS.md) · [归档索引](Mutagenicity/archive.json) |
| NCI1 | 已登记，待实现和复核 | — | — | — | 20 | [计划](../datasets/NCI1/plan.json) |
| PROTEINS | 已登记，待实现和复核 | — | — | — | 18 | [计划](../datasets/PROTEINS/plan.json) |

Mutagenicity 是多轮开发集。新增验证独立发布，不能追溯改变原始裁决。每个数据集均计划 36 单元、15 个输出键、540 组预测。未完成数据集的成绩不从其他实验回填。
