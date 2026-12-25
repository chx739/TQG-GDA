# V27 复算与成本索引

[主报告](SUMMARY.md) · [实现检查与复现入口](IMPLEMENTATION_CHECKS.md) · [批准摘要](approval_summary.json) · [预注册预算](../docs/SEARCH.md)

**开发探索，六项完成独立复算。** 运行 `v27full-24369-01`，每项 score、verify 使用不同进程，退出码均为 0，均有 `INDEPENDENT VERIFY ... rescored=True`。本页按原日志和收据整理。复算验证冻结输入上的评分一致性，不能替代独立源码审查和新确认集。

| 划分与归档 | 单次参数量与成本 | 评分 PID | 复算 PID | 同摘要文件 | 复算结束 +08:00 | 索引 |
|---|---:|---:|---:|---:|---|---|
| [Mutagenicity Node](Mutagenicity_node/archive.json) | [13249–13569](Mutagenicity_node/fit_cost.csv) | [379322](Mutagenicity_node/score-receipt.json) | [379479](Mutagenicity_node/verify-receipt.json) | 144/144 | [00:56:56](../logs/Mutagenicity_node/run.log) | [盲封](Mutagenicity_node/blind_manifest.json) · [诊断](Mutagenicity_node/diagnostic_manifest.json) · [主结果](Mutagenicity_node/results_aggregate.json) |
| [Mutagenicity Edge](Mutagenicity_edge/archive.json) | [13249–13505](Mutagenicity_edge/fit_cost.csv) | [379326](Mutagenicity_edge/score-receipt.json) | [379478](Mutagenicity_edge/verify-receipt.json) | 144/144 | [00:56:53](../logs/Mutagenicity_edge/run.log) | [盲封](Mutagenicity_edge/blind_manifest.json) · [诊断](Mutagenicity_edge/diagnostic_manifest.json) · [主结果](Mutagenicity_edge/results_aggregate.json) |
| [NCI1 Node](NCI1_node/archive.json) | [13313–14337](NCI1_node/fit_cost.csv) | [379324](NCI1_node/score-receipt.json) | [379468](NCI1_node/verify-receipt.json) | 144/144 | [00:56:42](../logs/NCI1_node/run.log) | [盲封](NCI1_node/blind_manifest.json) · [诊断](NCI1_node/diagnostic_manifest.json) · [主结果](NCI1_node/results_aggregate.json) |
| [NCI1 Edge](NCI1_edge/archive.json) | [13377–14337](NCI1_edge/fit_cost.csv) | [379323](NCI1_edge/score-receipt.json) | [379469](NCI1_edge/verify-receipt.json) | 144/144 | [00:56:42](../logs/NCI1_edge/run.log) | [盲封](NCI1_edge/blind_manifest.json) · [诊断](NCI1_edge/diagnostic_manifest.json) · [主结果](NCI1_edge/results_aggregate.json) |
| [PROTEINS Node](PROTEINS_node/archive.json) | [12865–12865](PROTEINS_node/fit_cost.csv) | [379325](PROTEINS_node/score-receipt.json) | [379430](PROTEINS_node/verify-receipt.json) | 144/144 | [00:55:43](../logs/PROTEINS_node/run.log) | [盲封](PROTEINS_node/blind_manifest.json) · [诊断](PROTEINS_node/diagnostic_manifest.json) · [主结果](PROTEINS_node/results_aggregate.json) |
| [PROTEINS Edge](PROTEINS_edge/archive.json) | [12801–12865](PROTEINS_edge/fit_cost.csv) | [379321](PROTEINS_edge/score-receipt.json) | [379429](PROTEINS_edge/verify-receipt.json) | 144/144 | [00:55:41](../logs/PROTEINS_edge/run.log) | [盲封](PROTEINS_edge/blind_manifest.json) · [诊断](PROTEINS_edge/diagnostic_manifest.json) · [主结果](PROTEINS_edge/results_aggregate.json) |

## 证据链

| 记录 | SHA-256 |
|---|---|
| rc02 Linux 快照 | `74e692907783b7acaa95e1dd550a87167e0153378329c949852abec88ee28b11` |
| 六项输入登记 | `8a1bb6ddae2e3bc9b4116f0bf28de0869b663a8017c31a97b5cb0ba360a0c092` |
| 独立审查 Tier1-rc02.md | `d0b658f8ad7a8351d9daac1c074c958ad3f10dc2e12e4d8ec8808ca7169ca592` |
| 外部批准 approval-rc02.json | `9da3adf55b69436089b7d2475492ebe4c3cbf52ced5db5b2500e4b19e82aa74d` |
| pilot | `29661d97e393ef46f97d1389148407f844eb27477fe1d6aa6851719e573f7c37` |
| main | `cff1fddccb7092a89586732ea7175d7aa39293c258db30bd4c907c2cb3edac46` |
| 联合封存 global.json | `d6b48132160b0e93d756787df9827c9882a7d997cb812a1d72d7fddd713b9a83` |
| 独立放行 release-rc02b.json | `a62a42f2b2e5251cb47dd15cff59d0372d21a83bc67d549e650d3d16534389a4` |

原批准、审查交接、放行与联合封存文件由主控保存在仓库外。rc01 被判 HOLD，未用于该次生产。rc02 已通过独立 Tier-1 复核、主控批准、远端合成测试与无标签预检。评分和复算收据为原始文件。其余 JSON 为封后制作的索引，不能代替原始批准或签发新的运行权限。

- 2026-12-24 23:37:01–23:40:16，双卡各一进程完成 pilot。Mutagenicity Node、PROTEINS Edge 各源 0 的默认日程分别耗时 151.54 和 139.08 秒，分配显存峰值为 312,473,088 和 185,805,824 字节。数值仅覆盖 pilot。
- 首次全量入口缺 `--pilot-pin`，新增训练前拒绝。核验原摘要后另建日志。23:41:09 至次日 00:08:19 的全量记录包括两张 RTX 4080 SUPER 的 PCI、UUID、每卡 12 个单线程进程、`SOURCE READY main`、`COMPLETED bulk` 和 `BLIND FREEZE`。六项共享同一全局封存。
- 首次执行 close.sh 时，PowerShell 将摘要序列化成了错误类型。校验在读取目标类别前阻断。保留原失败记录，以字符串封装相同批准和全局封存摘要，主控另存 release-rc02b.json。没有改动生产快照和封存内容。12 月 25 日 00:53:23 启动评分，各项独立复算结束时刻见表。
- 各 `run.log` 汇集共用 dispatch.log 与本项 verification.log 的原始阶段记录，文末另列带明确归档说明的已核验曲线和主差摘录。`archive.json` 保留两段原日志的 SHA-256。Landlock 拒读在指定进程与时点成立，不能排除进程外反馈。

## 有效训练及成本

按划分、源、日程和拟合 ID 去重。每项 `fit_cost.csv` 有 2,360 条不同拟合，与有效训练总数一致。不同源和不同划分不复用。每项 1,080 次全源、1,160 次随机半源和 120 次结构半源。70、140、210 步各有 720、920、720 条，合计 330,400 次更新。每项模式核 m、联合核 j、投影 p 的实测解数分别为 252、6,680、19,640。全量账中没有因半源缺类而减少的拟合。

| 范围 | 每源 | 六项 24 个源 | 口径 |
|---|---|---:|---|
| 默认 F01 | 10 全源 | 240 | 独立从零假设，无半源训练 |
| 默认 R0.A01 | 10 全源 + 10 随机半源 | 480 | 独立从零假设，R0 模拟器由十个种子和三个目标共享 |
| 核心全臂 | 10 全源 + 60 半源 | 1,680 | 从零预算，已含在实际搜索内 |
| 全量 G、F、S 及核心 | 270 全源 + 320 半源 | 14,160 | 实测去重，1,982,400 次更新 |

不存在另加的外部预训练。两项 pilot 分别取源 0 的日程 13。按两份 fit_cost.csv 核对，每项 10 次全源、30 次随机半源和 30 次结构半源，合计 140 次已计入全量，后续批次只增加 14,020 次。单次 GIN 为两层、64 维，参数量 12,673 + 64 × 源训练词表大小。源曲线记录活跃量和单视图，推理只需一个合并分类头。三轮风险模拟、核心对照和网格不组成部署集成。逐拟合秒数包含并发重叠，不能直接当作 GPU 小时。当前轻量包没有完整 CPU/GPU 小时、全程峰值显存、所有缓存命中、排序与风险求解的逐项总账，无法从这些材料独立核实上述实测量。合成链已核验，缺少另起干净环境下从零重建整套真实实验的证据。

[阶段资源表](worker_resources.csv)按原始封存摘要重新核对 26 份源训练收据和 78 份盲适配收据。单进程 PyTorch 已分配显存的最大值为 312,526,848 字节。工作进程计时会重叠，不能将各个峰值相加推断物理卡峰值。

## 轻量归档范围

每项保留两份收据及其共同覆盖的 20 张 CSV，逐文件与两份 SHA-256 清单核对。源曲线按源、模拟组、轮次聚合，目标曲线按方向、种子和方法汇总图级量，不保留图号或逐图张量。`diagnostic_manifest.json` 给出 CSV 的逐文件摘要，`blind_manifest.json` 摘取本项所用的盲块摘要，`results_aggregate.json` 保留原表的字符串精度，`archive.json` 连接上述材料及日志。

仓库不存类别分片、逐图预测、检查点、稠密分数或全网格大表。完整文件名及摘要在各项两份原始收据中。若获准在远端查阅封后材料，按[复现说明](IMPLEMENTATION_CHECKS.md)解读 `keys.csv.gz` 与各任务的压缩记录。任何评分输入不得回传盲适配。
