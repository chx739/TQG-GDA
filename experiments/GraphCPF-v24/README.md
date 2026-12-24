# GraphCPF V24 · 消息调整收益能否跨域迁移

**V24 · 开发探索 · 已联合盲封存，6/6 划分独立复算通过（2026-12-24）**

默认学生在 Mutagenicity Node 相对纯源提高 0.063 pp，PROTEINS Edge 全部退回纯源，另外四项下降。每划分 324 组配置均无稳定获益。没有独立确认集。

[实验主报告](reports/ANALYSIS.md) · [离线交互查询](reports/EXPLORE.html) · [72 方向](reports/MAIN_DIRECTIONS.md) · [消融](reports/ABLATION_RESULTS.md) · [全量搜索](reports/HYPERPARAM_SEARCH.md) · [机制](reports/DIAGNOSTICS.md) · [算力](reports/COST.md) · [复算凭证](reports/EVIDENCE.md)

[实现与运行说明](docs/IMPLEMENTATION.md) · [代码入口](src/v24_pipeline.py) · [合成测试](tests/) · [远端核验记录](reports/IMPLEMENTATION_CHECKS.md)

**主问题**　当一次增加或减弱邻居消息的操作改变图分类决定时，能否用源域留出图的纠正与破坏记录，判断同一操作在未标注目标图上是否值得采用？最终考察一个普通 GIN 学生的 ACC。

[从主设计开始阅读](docs/EXPERIMENT_DESIGN.md) · [用户原始设计稿](docs/GraphCPF_V24_Message_Passing_GDA_CN.md) · [数据登记](datasets/README.md) · [全部报告与表格](reports/SUMMARY.md)

| 设计要点 | 预注册范围 |
|---|---|
| 唯一主比较 | S01 默认 V24 学生减 S00 纯源学生。相同源数据、全源预热、续训随机流和固定零阈值 |
| 两折教师 | 每折留出源和无标签目标均做零动作与三层正负调整。先估收益再挑组动作，只有实际翻转且无冲突的图进入辅助监督 |
| 默认设置 | r=0.25、ε=0.05、ρ=0.15、空匹配代价 0.50、λ=0.15，对应 G166 |
| 数据与配对 | Mutagenicity、PROTEINS、NCI1 各自 Node 和 Edge，逐划分 12 方向 × 5 种子，严格 K=0 |
| [消融与基线](docs/ABLATIONS.md) | 共 29 个学生臂，包含主方法和纯源。另有两项校准对照、原始教师及各动作策略的教师 |
| [运输对照](docs/TRANSPORT_CONTROLS.md) | 逐行核、平衡计划、空匹配、双边与双向、联合特征标签与直接特征回归，附原稿数值验收 |
| [机制诊断](docs/DIAGNOSTICS.md) | 翻转上界、单样本依赖、方向混合、预测偏差、退回、折间冲突、硬覆盖和未选中图的连带变化 |
| [全量搜索](docs/GRID.md) | [324 格](configs/grid.csv)，108 个教师策略，每格训练到学生，六划分共 116,640 个网格学生结果。预先登记别名与费用 |
| [执行协议](docs/PROTOCOL.md) | 远端合成验收、独立 Tier-1 源码复核与批准、全局盲封存、独立评分和逐字节复算 |

原稿 §3.8 优先的三个划分先排期，另三个一并纳入全量计划。各卡按自己的队列依次生产，三条队列并行。首次目标评分在六划分完整封存后。各划分单独报告方向等权 ACC 点差、退化和最差方向。六个划分均参与过 [V23](../GraphCPF-v23/reports/SUMMARY.md) 等方法开发，网格峰值只作描述。没有独立确认集，不作 SOTA 结论。

[配置总表](configs/plan.json)记录方法键、网格、种子与预算。与原稿相比，本轮新增了实现细节约定、具体对照定义、参数取值范围、稳定性判据和完整六划分的统一发布要求。原始设计稿保持原文。
