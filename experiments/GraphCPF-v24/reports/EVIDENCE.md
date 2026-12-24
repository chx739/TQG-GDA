# V24 联合盲封存、独立评分与复算记录

[实验报告](ANALYSIS.md) · [运行协议](../docs/PROTOCOL.md) · [实现与角色](../docs/IMPLEMENTATION.md) · [合成测试与独立源码复核](IMPLEMENTATION_CHECKS.md) · [快照](implementation_snapshot.json)

**本轮 6/6 划分通过独立复算。** 每划分 60 个方向种子任务，28,740 个物理预测键，独立重算的 40 张表全部逐字节一致。两台生产机最终均通过正式交接和封存检查。这个判断只适用于下列运行及其固定快照。实验结果是否支持方法，另按预注册的科学标准判断。

## 1　放行顺序

运行标识为 `v24full-20261223-1535`，以下日期与时间均按 2026 年北京时间。单卡机负责 NCI1，双卡机负责 Mutagenicity 与 PROTEINS。跨机联合封存只汇合凭证和元数据，评分各自使用原生产机的冻结输入。所有训练、评分及复算均在远端 Linux 运行。

| 时间 | 完成事项 | 验收依据 |
|---|---|---|
| 12 月 23 日，生产前 | 核对 65 项快照、34 项合成测试、独立源码复核与主控批准 | 原始合成验收页保留当时状态。生产批准与评分放行分别记录 |
| 12 月 23 日 15:37:16 至 24 日 06:42:59 | 三张 4080 SUPER 并行生产，批量阶段每卡 12 进程 | 每划分 20 项源任务与 60 项方向任务，先后顺序按各卡队列，详见[时间与成本](COST.md) |
| 12 月 24 日 09:26:09 | 六划分联合 BLIND FREEZE | 对照六份原始单元封存、试跑凭证和两机角色绑定。未在前一批看分 |
| 10:33:21 | 独立放行复核通过，主控签发本轮评分许可 | 核对原始收据及联合冻结摘要，放行仅限本次冻结输入 |
| 10:34:14 至 10:36:58 | 独立评分会话在两台原机先后运行 score 与 verify，各单元并行 | 6 个评分、6 个复算和 6 个流程均正常退出。所有单元记录 `rescored=True` |
| 10:38:43 | 收齐六份复算收据，经独立复查和主控确认后形成总凭证 | 核对六个 verify.json 摘要、原始批准和冻结标识 |
| 10:39:33 | 两机完成正式交接并检查封存状态 | [单卡交接](../logs/acceptance-19831/handoff.log) · [单卡检查](../logs/acceptance-19831/check.log) · [双卡交接](../logs/acceptance-24369/handoff.log) · [双卡检查](../logs/acceptance-24369/check.log) |

## 2　完整性和复算范围

同一快照、原始收据、主控批准和全局冻结贯穿六个单元。每个单元的 score 与 verify 均由新进程重新检查冻结对象、隔离角色并运行评分。各自日志含 FROZEN CHECK 和 SCORER 的 Landlock 拒读记录。verify 重新生成主实验、对照、搜索、机制和资源统计，对规范化输出逐字节比对。共核对 240 张表。复算不重训，也不能单凭表一致性证明上游无泄漏。

每个方向种子有 479 个实际存储的预测键，六划分共 172,440 个。该数包含教师等不同预测，并非拟合次数或图数。G166=S01，G148=S20，两组别名已核对方向、种子、摘要和拟合标识。P055、P049 的策略摘要也与相应核心教师一致。

| 归档记录 | 生产机 | 原始日志 | 表清单 | verify.json 的 SHA-256 |
| --- | --- | --- | --- | --- |
| [Mutagenicity Node](Mutagenicity_node/archive.json) | 24369 | [评分](../logs/Mutagenicity_node/score.log) · [复算](../logs/Mutagenicity_node/verify.log) · [正式](../logs/Mutagenicity_node/run.log) | [40 张表](Mutagenicity_node/verified_tables.json) | [461c5bdf4eb36df80479079024ea82bf6260ee6618290849e93ead1986fac2ec](Mutagenicity_node/verify.json) |
| [PROTEINS Edge](PROTEINS_edge/archive.json) | 24369 | [评分](../logs/PROTEINS_edge/score.log) · [复算](../logs/PROTEINS_edge/verify.log) · [正式](../logs/PROTEINS_edge/run.log) | [40 张表](PROTEINS_edge/verified_tables.json) | [e1052a85f5653dc69a6e36a4979ce16bd73f7d20df712404c2c8a680de8f45c7](PROTEINS_edge/verify.json) |
| [NCI1 Edge](NCI1_edge/archive.json) | 19831 | [评分](../logs/NCI1_edge/score.log) · [复算](../logs/NCI1_edge/verify.log) · [正式](../logs/NCI1_edge/run.log) | [40 张表](NCI1_edge/verified_tables.json) | [b661ec6365d5c8f8092e32e95413c3c4201876158556682ddd096c7cf270e5d0](NCI1_edge/verify.json) |
| [Mutagenicity Edge](Mutagenicity_edge/archive.json) | 24369 | [评分](../logs/Mutagenicity_edge/score.log) · [复算](../logs/Mutagenicity_edge/verify.log) · [正式](../logs/Mutagenicity_edge/run.log) | [40 张表](Mutagenicity_edge/verified_tables.json) | [aba31371a625e6754416155418111184648d98c32328d9d4ac515c318d6f3325](Mutagenicity_edge/verify.json) |
| [PROTEINS Node](PROTEINS_node/archive.json) | 24369 | [评分](../logs/PROTEINS_node/score.log) · [复算](../logs/PROTEINS_node/verify.log) · [正式](../logs/PROTEINS_node/run.log) | [40 张表](PROTEINS_node/verified_tables.json) | [595575345324dc53c2d6e1eed9d3bf9612603ee072e43ef2069348b3c0c94eb8](PROTEINS_node/verify.json) |
| [NCI1 Node](NCI1_node/archive.json) | 19831 | [评分](../logs/NCI1_node/score.log) · [复算](../logs/NCI1_node/verify.log) · [正式](../logs/NCI1_node/run.log) | [40 张表](NCI1_node/verified_tables.json) | [5a8154dc32a713941547d1ff1dcab25e94ba41c9ddc4cdf3bb2476c1fce70996](NCI1_node/verify.json) |

## 3　主控持有的原件

| 对象 | SHA-256 |
|---|---|
| Linux 实现与数据索引快照 | `a9286be9c451f8b23680d9f800e81afe2ba4f59c0d4a103f2bb7d93dd790dc74` |
| 生产批准 | `d6c5f589c97a6b93c4302678fefeb8b83b773f7c34d90671315d731b66d9c3b0` |
| 原始封存清单 | `90870620aa5fa59824aa8d0aaacbcdc3fc6c1824e34e453194cf2c63f78a7381` |
| 联合盲封存 | `d3cf0f2888b0233dc94131af8df92c01c03bc90212f1c83e365767adc24adbca` |
| 评分放行 | `ca4512b2799efec6c8620b3ab13ba41d1aaeb8e14a042d2d65fdb908a02ffd66` |
| 交接复核 | `f410dd65ff2fe9561b77c0ec40e0086d1c5ab319b977a6eac32f3d5f9d0445b6` |
| 六单元联合复算凭证 | `2af41e71ef963f80368fcd8cca2cf75d348a0af064e79e155db2aa9e6c833076` |

主控复核时，当前工作区的全部 65 项文件摘要与实现快照一致。六份复算收据逐项匹配总凭证，收据中的 240 个文件摘要与各自的表清单一致。报告目录收录每划分 14 张原始复算 CSV，合计 84 张，摘要均与收据相符。jobs.csv 是正式交接台账，另有精简种子表、二次统计、图表和文字说明，不能把衍生文件计入原始 40 张表。

## 4　如何追溯报告数字

1. 从[六划分索引](SUMMARY.md)选定一个划分。主比较用 summary.csv、directions.csv、per_seed.csv。对照用 mechanisms.csv 与 mechanism_directions.csv。训练轨迹见 source_curves.csv 和 adapt_curves.csv。
2. [搜索明细](HYPERPARAM_SEARCH.md)中每划分有 324 个学生配置、108 个教师策略和 3,888 项方向结果。六份 grid_per_seed_compact.csv 在原机以配置、源、目标、种子逐键核对，116,640 行无重无漏。15 列按原顺序投影后六份都与原表对应列逐字节一致。
3. [诊断](DIAGNOSTICS.md)和[成本](COST.md)由原机已复算表及任务记录整理。[二次汇总](diagnostic_totals.csv)保留输入文件摘要与来源。每个划分的 verified_tables.json 记录完整表的位置、行数、长度和摘要，位置相对原机本次运行的工作目录。
4. 19831 的两套 NCI1 评分结果另存于 24369 的 `/root/autodl-tmp/graphcpf-preserve-19831-20261223/NCI1_scores/`。加密包包含 80 张原始评分表及两份复算收据，共 83,269,060 字节，双端 SHA-256 为 `e190b6580d9c45400316d44b6042a28c3f982cdfddae23a42c0e3c94f87e5137`。该备份供恢复和核查，原始主机与角色绑定仍然有效。

## 5　证据边界

本轮采用同一开发划分。复算确认的是冻结预测到统计表的可重复性。本轮未做独立确认集实验，也未在全新环境从头冷启动再训练一次。报告不包含原始类别、模型权重、逐图数据、私有凭证或恢复密钥。复查时须保留原收据，不能用报告包代替正式放行。
