# GraphCPF-v8 分数据集结果

统一执行[公共 SOP](../../../docs/experiment_sop.md)和[数据集登记协议](../../_template/datasets/README.md)。主模型为 D64 Full。每个数据集按 12 个方向等权计算宏 ACC，分别检验 Full 相对 C 和 Damp 的配对差，两项 95% 区间下界均严格大于零才通过 Q1。先验附账不替代 Full。公开标尺的跨协议点差仅用于定位。

| 数据集 · Edge Shift | 状态 | 宏 ACC | Full − C（pp） | Full − Damp（pp） | DisRFM-H 表号 | 证据 |
|---|---|---:|---|---|---|---|
| Mutagenicity | 已复算，Q1 未过 | 73.86927% | +0.10756 [0.02558, 0.18698] | −0.07691 [−0.20245, 0.04096] | 22 | [分析](ANALYSIS.md) · [归档索引](Mutagenicity/archive.json) |
| NCI1 | 已复算，Q1 未过 | 62.48197% | +0.56478 [0.44842, 0.67835] | +0.08087 [−0.05444, 0.20802] | 20 | [分析](NCI1/ANALYSIS.md) · [归档索引](NCI1/archive.json) |
| PROTEINS | 首次运行在盲阶段中断，未封存、未评分 | — | — | — | 18 | [计划](../datasets/PROTEINS/plan.json) |

Mutagenicity 是多轮开发集。NCI1 已有同划分探索，本轮按[冻结配方](../datasets/EXPERIMENT_DESIGN.md)复用底座并重新评分。两集各自完成 36 单元、15 个输出键、540 组预测，本轮墙钟分别约 55 分 36 秒和 15 分 18 秒，均不含历史底座成本。两集的 Full 相对 C 均有正向增益，相对 Damp 的区间均跨零。各集独立裁决，未发布的成绩不从其他实验回填。
