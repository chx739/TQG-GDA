# V27 全量搜索 · 封后诊断

**[两轮全部峰值与九轴参数](SEARCH_PEAKS.md)** · [并列配置及配对指标](search_peaks.csv) · [机制判断](MECHANISMS.md)

V27 的 R0.G 最高 ACC 代表键中，Mutagenicity 和 NCI1 的四项均通过稳定要求，PROTEINS 两项未通过。PROTEINS Node 只有一个稳定键 G01868，ACC 为 69.247%。Edge 最高分 G14508 在 R2 仍排第一，但对匹配固定系数的 R1 增益为 −0.069 pp。准确率排名和相对固定系数的收益回答不同问题。

[预注册搜索方案](../docs/SEARCH.md) · [全部 96 行分榜摘要](grid_summary.csv) · [唯一主比较](SUMMARY.md) · [成本与证据](EVIDENCE.md)

**搜索不能改变默认点的裁决。** Mutagenicity 两项与 NCI1 Node 有超过半数的 G 配置通过预注册稳定要求。NCI1 Edge 不到四分之一。PROTEINS Node 只有约 0.0057%，Edge 为零。这里考察的是同一划分上大量相依配置的响应，不解释为成功概率。

## ACC 与稳定性

G 每轮 17,496 格，三轮全部执行。F 有 243 格。S 有 243 格，每格四臂。每格每划分保留 12 个方向和 10 个种子。默认列为 R0.G13486，即 R0.A01。各峰值分别取本表 ACC 最高值，不能跨表相减估计学习的收益。稳定比例按同一 G 设置比较三轮 A01 类决策与五个条件匹配的 F，主门槛仍由 R0 的均值、方向、种子和尾部以及 R1、R2 各自均值共同判定。

| 划分 | 默认 % | R0 排名 | R0.G 峰值 % | 代表键 | 并列 | F 峰值 % | S.A01 峰值 % | G 稳定比例 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| [Mutagenicity Node](Mutagenicity_node/grid_summary.csv) | 72.49 | 6187 | 73.15 | R0.G00560 | 3 | 72.29 | 73.39 | 59.2193% |
| [Mutagenicity Edge](Mutagenicity_edge/grid_summary.csv) | 72.73 | 5395 | 73.18 | R0.G09470 | 3 | 72.51 | 72.91 | 51.6404% |
| [NCI1 Node](NCI1_node/grid_summary.csv) | 72.93 | 1264 | 73.27 | R0.G00190 | 2 | 72.49 | 72.95 | 52.8864% |
| [NCI1 Edge](NCI1_edge/grid_summary.csv) | 70.91 | 3127 | 71.60 | R0.G07400 | 3 | 70.98 | 71.21 | 23.8740% |
| [PROTEINS Node](PROTEINS_node/grid_summary.csv) | 71.09 | 2916 | 73.36 | R0.G08352 | 1 | 72.71 | 71.49 | 0.0057% |
| [PROTEINS Edge](PROTEINS_edge/grid_summary.csv) | 72.52 | 1980 | 73.87 | R0.G14508 | 1 | 73.75 | 73.24 | 0.0000% |

## 匹配后的学习增量

G 和 F 对齐事件上限、覆盖缺失率幂、收缩强度、判正比例边界及部署方向数。S 内逐格比较本格的 A01 和 F01。以下均为 ACC 点差，单位 pp。每行链接含 G 三轮、F 和 S 四臂的所有榜次，含各自的配对增量榜。默认点的名次按严格高出 10⁻⁷ pp 的格数加一，峰值展示容差内最小编号代表。

| 划分 | 默认差 | R0 Q1 | R0 中位 | R0 Q3 | R0 峰值 | R1 中位 | R2 中位 | S 中位 | S 峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Mutagenicity Node](Mutagenicity_node/REPORT.md) | +0.353 | +0.133 | +0.337 | +0.535 | +1.150 | +0.367 | +0.328 | +0.535 | +1.695 |
| [Mutagenicity Edge](Mutagenicity_edge/REPORT.md) | +0.412 | +0.096 | +0.277 | +0.408 | +0.689 | +0.171 | +0.175 | +0.470 | +1.493 |
| [NCI1 Node](NCI1_node/REPORT.md) | +0.755 | +0.199 | +0.403 | +0.674 | +1.134 | +0.318 | +0.313 | +0.540 | +1.204 |
| [NCI1 Edge](NCI1_edge/REPORT.md) | +0.321 | -0.072 | +0.107 | +0.299 | +1.428 | +0.131 | +0.048 | +0.496 | +1.139 |
| [PROTEINS Node](PROTEINS_node/REPORT.md) | -0.923 | -0.718 | -0.189 | -0.009 | +1.142 | -0.173 | -0.248 | -1.016 | -0.226 |
| [PROTEINS Edge](PROTEINS_edge/REPORT.md) | -0.508 | -0.565 | -0.153 | +0.027 | +3.340 | -0.043 | -0.239 | -0.361 | +0.617 |

- **Mutagenicity Node**　G 的学习增量中位数为正，S 的中间一半也为正。默认点只把部署集缩成一个方向会损失约 0.28 pp 的配对增量。五次改为三次分半的局部影响很小。
- **Mutagenicity Edge**　只保留一个部署方向时学习增量约减少 0.38 pp。将混合权重移到纯决策损失或把正则提高一档，也减少约 0.2 pp。S 的中位学习增量仍为正。
- **NCI1 Node**　关掉 g 输入、只保留一个部署方向或提高正则都会损失约 0.4 pp 或更多配对增量。S 中位差为正，但默认 R0 的学习差高于多数 G 配置，不能外推成全网格稳定。
- **NCI1 Edge**　G 的学习增量下四分位数为负。覆盖缺失率幂降至 0.5 会增加 0.71 pp 配对增量，去掉 g 项则减少约 0.46 pp，默认结论对设置敏感。
- **PROTEINS Node**　尽管个别 G 格点配对差为正，满足稳定门槛的比例约为 0.0057%。S 的最佳配对差仍为负。覆盖缺失率幂升至 2 会再损失约 1.54 pp，说明结论对该项敏感。
- **PROTEINS Edge**　R0 的 G 配对峰值超过 3 pp，但没有一个 G 格点通过稳定门槛。S 的中位学习差也为负。覆盖缺失率幂升至 2 或把正则降一档，都会再损失约 1 pp。

## 轴效应和覆盖

各轴报告固定其余参数后相邻档的配对差、均值与线性插值四分位。默认邻域只改一轴一档，`delta_pp` 量对应学习增量或该榜配对差的变化。交互按相邻四格的双重差分报告，覆盖 α×λ、覆盖幂×收缩、比例边界×方向数、事件数×覆盖幂、步数×学习率、核正则×投影正则。对默认与代表峰值另有方向及逐源、逐目标删除敏感性。

| 划分 | 轴效应 | 默认附近 | 交互 | 12 方向 | 去重与覆盖 |
|---|---|---|---|---|---|
| Mutagenicity Node | [全轴](Mutagenicity_node/axis_effects.csv) | [邻域](Mutagenicity_node/neighbours.csv) | [交互](Mutagenicity_node/interactions.csv) | [默认与峰值](Mutagenicity_node/grid_selected_directions.csv) | [逐任务](Mutagenicity_node/coverage.csv) |
| Mutagenicity Edge | [全轴](Mutagenicity_edge/axis_effects.csv) | [邻域](Mutagenicity_edge/neighbours.csv) | [交互](Mutagenicity_edge/interactions.csv) | [默认与峰值](Mutagenicity_edge/grid_selected_directions.csv) | [逐任务](Mutagenicity_edge/coverage.csv) |
| NCI1 Node | [全轴](NCI1_node/axis_effects.csv) | [邻域](NCI1_node/neighbours.csv) | [交互](NCI1_node/interactions.csv) | [默认与峰值](NCI1_node/grid_selected_directions.csv) | [逐任务](NCI1_node/coverage.csv) |
| NCI1 Edge | [全轴](NCI1_edge/axis_effects.csv) | [邻域](NCI1_edge/neighbours.csv) | [交互](NCI1_edge/interactions.csv) | [默认与峰值](NCI1_edge/grid_selected_directions.csv) | [逐任务](NCI1_edge/coverage.csv) |
| PROTEINS Node | [全轴](PROTEINS_node/axis_effects.csv) | [邻域](PROTEINS_node/neighbours.csv) | [交互](PROTEINS_node/interactions.csv) | [默认与峰值](PROTEINS_node/grid_selected_directions.csv) | [逐任务](PROTEINS_node/coverage.csv) |
| PROTEINS Edge | [全轴](PROTEINS_edge/axis_effects.csv) | [邻域](PROTEINS_edge/neighbours.csv) | [交互](PROTEINS_edge/interactions.csv) | [默认与峰值](PROTEINS_edge/grid_selected_directions.csv) | [逐任务](PROTEINS_edge/coverage.csv) |

每任务有 53,777 个逻辑键，含 A/F 核心 74 个、G 52,488 个、F 243 个和 S 972 个。剔除登记的 24 个别名后还有 53,753 个键。回退、同分和相同硬预测都保留。`coverage.csv` 按方向与种子列出唯一动作、重合率及各上限下的有效事件数。

逐格大表和所有逐任务压缩记录留在受控远端，摘要由各项 score 与 verify 收据绑定。轻量摘要只列并列数量和代表键，未在此展开全部并列键、同格跨轮波动及各峰值的完整次指标。核查这些内容时须回到授权的封后原表。禁止从目标成绩回写超参或按方向组合不同峰值。
