# 首轮数据集登记

三集计划只改变输入字段、图号、样本量、类别映射和公开参照。[共用方案](../configs/plan.json)和[实验设计](../docs/EXPERIMENT_DESIGN.md)保持一致。当前状态为 `ready`，已登记运行入口。

| ID | 代码 | 原始文件根目录环境变量 | 无类别原始文件数 | 域索引数 | 验收 |
|---|---:|---|---:|---:|---|
| [Mutagenicity](Mutagenicity/plan.json) | 0 | `GRAPHCPF_MUTAGENICITY_RAW` | 3 | 4 | full |
| [NCI1](NCI1/plan.json) | 1 | `GRAPHCPF_NCI1_RAW` | 3 | 4 | full |
| [PROTEINS](PROTEINS/plan.json) | 2 | `GRAPHCPF_PROTEINS_RAW` | 4 | 4 | full |

环境变量指向直接含 TU 文本文件的绝对目录。原始字段白名单见各集 `raw_sha256`，包含拓扑、节点归属、节点类型和适用的连续值。不得读取边属性。图类别不在此清单，另由获准的专用进程处理。公开 pins 从仓库根目录解析。历史分数仅在评分后作参照，不依赖历史私有权重。

共用数学、配对和并发测试同一路径只跑一次。各集另跑实际字段、分片权限、错域、统计及 CPU/CUDA 合成闭环。实测范围与日志见[验收记录](../ACCEPTANCE.md)。正式执行前需将实现、依赖、入口和计划纳入快照并完成[公共协议](../../../docs/experiment_sop.md)的完整验收。外部入口按[模板接口](../../_template/datasets/README.md)交接。
