# GraphCPF V27 · 风险学习与投影归一化

**[两轮联合报告与 72 个方向对照](reports/COMPARISON.md)** · [两轮最高分与完整参数](reports/SEARCH_PEAKS.md) · [V27 机制检验](reports/MECHANISMS.md) · [V27.1-F 机制检验](archive/experiments/GraphCPF-v27-1f/reports/MECHANISMS.md) · [设计稿](docs/GraphCPF_V27_ICML_Risk_Design_CN.md) · [归档说明](archive/README.md) · [导出历史快照](reports/REBUILD.md)

V27 系列的两轮完整实验和一次中止记录都收在本目录。两轮均使用 6 个开发划分、每划分 12 个方向和 10 个配对种子。建议保留原始投影。单位向量投影降低了 PROTEINS 的近单类比例，但 NCI1 Node 和 Edge 的准确率分别下降 5.076 和 4.932 个百分点。

| 研究问题 | 设计与实现 | 主实验与消融 | 全量搜索 | 封存与复算 |
|---|---|---|---|---|
| V27 能否从源内模拟学到有效的风险系数？ | [预注册](docs/EXPERIMENT_DESIGN.md) · [代码](src/) | [分项报告](reports/SUMMARY.md) | [G、F、S](reports/SEARCH.md) | [六项通过](reports/EVIDENCE.md) |
| V27.1-F 去掉图表示的模长后会改善迁移吗？ | [预注册](archive/experiments/GraphCPF-v27-1f/docs/EXPERIMENT_DESIGN.md) · [代码](archive/experiments/GraphCPF-v27-1f/src/) | [分项报告](archive/experiments/GraphCPF-v27-1f/reports/SUMMARY.md) | [G、F、S](archive/experiments/GraphCPF-v27-1f/reports/SEARCH.md) | [六项通过](archive/experiments/GraphCPF-v27-1f/reports/EVIDENCE.md) |

**[V27.1 中止记录](archive/experiments/GraphCPF-v27-1/reports/SUMMARY.md) · HOLD**。合并头逐图判决不一致，未封存、未评分。V27.1-F 经单独预注册和复核后从头训练。

## V27 主实验

**开发探索，六项已联合盲封并通过独立复算。** 在相同的源模型、七个候选方向和阈值规则下，每源增加十次半源训练，Mutagenicity 的两项和 NCI1 Node 达到预注册稳定门槛。NCI1 Edge 改善了 7 个方向，少于要求的 8 个。PROTEINS 两项在三轮中均低于固定系数，且相对原模型有类别退化风险。没有一个划分同时净胜逐图和对角损失对照，尚不能把增益归给改判样本间的交叉项。

[主报告](reports/SUMMARY.md) · [全部 72 个方向](reports/directions_72.csv) · [搜索结果](reports/SEARCH.md) · [复算与成本](reports/EVIDENCE.md) · [复核与复现](reports/IMPLEMENTATION_CHECKS.md)

### V27 的唯一主比较

表中分数为方向等权 ACC %。主差为 `R0.A01−F01`，比较学习系数与固定系数。F00 为未适配原模型。DisRFM-H 引自[公开表](../../docs/disrfm_baseline.md)，仅列跨协议点差。

| 划分与分析 | R0.A01 | F01 | 主差 pp | 胜/平/负 | 稳定 | F00 | DisRFM-H | 相对 H pp |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| [Mutagenicity Node](reports/Mutagenicity_node/ANALYSIS.md) | 72.49 | 72.14 | +0.353 | 8/0/4 | 达标 | 72.29 | 74.73 | -2.241 |
| [Mutagenicity Edge](reports/Mutagenicity_edge/ANALYSIS.md) | 72.73 | 72.32 | +0.412 | 9/0/3 | 达标 | 72.51 | 74.32 | -1.586 |
| [NCI1 Node](reports/NCI1_node/ANALYSIS.md) | 72.93 | 72.17 | +0.755 | 9/0/3 | 达标 | 72.03 | 70.49 | +2.437 |
| [NCI1 Edge](reports/NCI1_edge/ANALYSIS.md) | 70.91 | 70.59 | +0.321 | 7/0/5 | 未达标 | 70.66 | 69.70 | +1.208 |
| [PROTEINS Node](reports/PROTEINS_node/ANALYSIS.md) | 71.09 | 72.01 | -0.923 | 1/6/5 | 未达标 | 63.34 | 75.68 | -4.594 |
| [PROTEINS Edge](reports/PROTEINS_edge/ANALYSIS.md) | 72.52 | 73.03 | -0.508 | 3/2/7 | 未达标 | 66.09 | 75.38 | -2.857 |

## 设计稿的三个假设验证了哪些？

| 假设 | 最有区分力的结果 | 判断 |
|---|---|---|
| 对整组改判建模能提供额外监督 | 六个划分均未同时净胜逐图平方损失和去交叉项对照 | 交叉项的独立价值未证实 |
| 源内模拟能学到超出固定系数的信息 | Mutagenicity 两项、NCI1 Node 有稳定增益。PROTEINS 两项连续三轮输给固定系数 | 部分划分支持，无法推广至全部任务 |
| 联合选头和阈值优于仅调阈值 | 前述三个正向划分还满足等判正数重排增益为正。只有 NCI1 Node 同时净胜锁定判正数的对照 | 局部支持。PROTEINS 主要靠改变判正数量，存在类别退化风险 |

完整的[逐问题证据](reports/MECHANISMS.md)列出 A01–A22 对照、方向胜数、反向重复、删域检验和风险边界。复验的[竞争解释与安全性](archive/experiments/GraphCPF-v27-1f/reports/MECHANISMS.md)进一步区分投影起点变化和风险系数学习。

## 全量超参搜索的最高准确率

**[全部最高分配置及稳定性](reports/SEARCH_PEAKS.md)** · [并列键与参数 CSV](reports/search_peaks.csv) · [按设计假设拆解机制](reports/MECHANISMS.md)

每个数都是该划分 12 个方向等权的 ACC（%），每个方向含 10 个种子。G 主轮固定源模型，搜索 17,496 个风险与部署设置。F 搜索 243 个固定系数设置。S 更换 243 个源配置，保留四种分类头。最右列比较 G 的三轮、F 和 S 的四个头。S 键中的 A01、A04 均指 R0。✓ 表示该 G 主轮最高分的代表配置对同参数 F 通过三轮稳定性判据。

### V27

| 划分 | 默认 A01 | G 主轮最高 | F 最高 | S 中 A01 最高 | 八个分榜最高 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 72.489 | 73.148 `G00560` ✓ | 72.286 | 73.386 | **73.496** `S165.F00` |
| Mutagenicity Edge | 72.734 | 73.179 `G09470` ✓ | 72.507 | 72.910 | **73.179** `R0.G09470` |
| NCI1 Node | 72.927 | 73.274 `G00190` ✓ | 72.488 | 72.947 | **73.274** `R0.G00190` |
| NCI1 Edge | 70.908 | 71.599 `G07400` ✓ | 70.975 | 71.211 | **71.748** `R1.G13961` |
| PROTEINS Node | 71.086 | 73.362 `G08352` | 72.705 | 71.490 | **73.362** `R0.G08352` |
| PROTEINS Edge | 72.523 | 73.874 `G14508` | 73.751 | 73.244 | **73.874** `R0.G14508` |

**为什么最高分和机制结论不同？** Mutagenicity Node 最高的 73.496% 来自未适配的 S165.F00。PROTEINS Edge 的 G14508 有 73.874%，但对同设置 F090 仅多 0.123 个百分点，12 个方向只赢了 3 个。两个例子都不能证明学习风险系数有稳定收益。

### V27.1-F

| 划分 | 默认 A01 | G 主轮最高 | F 最高 | S 中 A01 最高 | 八个分榜最高 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 72.400 | 72.827 `G09065` ✓ | 71.928 | 73.143 | **73.143** `S177.A01` |
| Mutagenicity Edge | 72.198 | 72.715 `G12224` ✓ | 71.997 | 72.740 | **72.877** `R2.G03953` |
| NCI1 Node | 67.851 | 68.905 `G14878` ✓ | 67.809 | 68.262 | **69.040** `S195.A04` |
| NCI1 Edge | 65.976 | 67.413 `G11915` ✓ | 66.640 | 67.055 | **67.518** `S204.A04` |
| PROTEINS Node | 71.189 | 73.740 `G08433` | 73.514 | 71.662 | **73.740** `R0.G08433` |
| PROTEINS Edge | 72.246 | 73.979 `G17262` | 74.018 | 72.599 | **74.018** `F171` |

同一划分的最高分使用了封存后才可见的目标标签，只用于比较搜索空间，不用于部署或替代默认结果。**两轮的 PROTEINS Node 和 Edge，G 主轮最高分均未通过稳定性门槛。** 第二轮 Edge 的八榜最高分来自固定系数 F171。

## 实验范围与复现

源内五次随机分半，每次双向模拟，在隐藏半部学习五个风险系数。目标阶段只看当前无标签图，允许保留原判或改用一个共有的分类头与阈值。所有划分均用二层 64 维 GIN 与源内 WL 词表，K=0。

| 覆盖 | 每个方向种子的逻辑键 | 用途 |
|---|---:|---|
| 核心 | 8 + 3 × 22 | 主比较、排序、阈值、收缩及同预算机制对照 |
| [G](configs/grid.csv) | 17,496 × 3 | 风险与部署参数，三轮分列 |
| [F](configs/grid_fixed.csv) | 243 | 与 G 的五个部署条件逐格匹配 |
| [S](configs/grid_source.csv) | 243 × 4 | 改变源起点，每格保留 F00、F01、A04、A01 |

单机双 RTX 4080 SUPER，`v27full-24369-01`，rc02 Tier-1 PASS。每划分 12 方向 × 10 种子，单任务去除 24 个别名后有 53,753 个预测键。每项 6,450,360 个登记预测，独立评分与复算均退出 0，`rescored=True`。完整搜索共 14,160 次 GIN 拟合，部署一个头。V26 与原稿 Pilot 缺少可独立配对的运行包。六项已有开发看分历史，未使用新确认集。峰值、历史成绩与跨协议差均不能作为 SOTA 证据。

[设计稿](docs/GraphCPF_V27_ICML_Risk_Design_CN.md) · [实验预注册](docs/EXPERIMENT_DESIGN.md) · [方法与消融](docs/METHOD_CONTRACT.md) · [搜索预注册](docs/SEARCH.md) · [配置](configs/plan.json) · [划分登记](datasets/README.md) · [分阶段入口](scripts/pipeline.sh)
