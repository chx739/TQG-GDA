# CELA v3 实验

每个实验直接使用 `experiments/<编号>_<中文主题>_<YYYYMMDD>/`。跨数据集实验在同一轮的 `configs/` 区分数据，脚本及结果与配置同轮保存。

| 编号 | 范围 | 入口 |
|---|---|---|
| S1 | 构造机制核验、合成全流程、Mutagenicity 与 PROTEINS 的无标签真实预测 | [设置与复现](s1_流程验收_20261126/README.md) · [验收结果](s1_流程验收_20261126/report.md) |
| S2 | Mutagenicity 节点数与边数两套划域，唯一源 P1，目标 P0/P2/P3，五种子；两种 GINE、WL-SVM 和五种 CELA 设置，固定 A 拟合、H 评分 | [实验设置与运行入口](s2_Mutagenicity单源P1与强基线_20261128/README.md) · [正式报告](s2_Mutagenicity单源P1与强基线_20261128/results/p1-001/report.md) |
| S3 | Mutagenicity 节点数 P1→P0 的共享 η 监督开发诊断，以及两套 P1 上种子 3405 的源联合 NLL 消融 | [实验设置](s3_共享结构偏移与源损失诊断_20261129/README.md) · [结果与研究取舍](s3_共享结构偏移与源损失诊断_20261129/report.md) |
| S4a | Mutagenicity 两套划域 P1，五种子比较 λg=0、0.1、1 的源验证分类、两种结构 NLL，以及 P0/P2/P3 无标签 A 的结构偏移和分类梯度 | [预登记计划](s4a_Mutagenicity单源P1损失权重五种子复验_20261129/README.md) · [正式报告](s4a_Mutagenicity单源P1损失权重五种子复验_20261129/results/s4a-001/report.md) · [研究解读](s4a_Mutagenicity单源P1损失权重五种子复验_20261129/review-s4a-001.md) · [执行与核验](s4a_Mutagenicity单源P1损失权重五种子复验_20261129/run.md) |
| S5 | Mutagenicity 节点数划域 P1，种子 3405，比较 CELA 加宽、损失权重和前缀块数 | [实验设置](s5_Mutagenicity单源容量与前缀块消融_20261129/README.md) · [结果汇总](s5_Mutagenicity单源容量与前缀块消融_20261129/report.md) |
| S6 | ogbg-molhiv，节点数划域，种子 3405，H1→H0/H3 | [实验设置](s6_ogbg-molhiv节点规模迁移_20261201/README.md) · [阶段 A 基线](s6_ogbg-molhiv节点规模迁移_20261201/results/a-3405-native/report.md) · [阶段 B 正式结果](s6_ogbg-molhiv节点规模迁移_20261201/phase-b-report.md) · [有标签机制诊断](s6_ogbg-molhiv节点规模迁移_20261201/s6b_diagnostics/report-public.md) |

S2、S3、S4a、S5、S6 的 GitHub 归档提供代码、配置、正式报告和汇总指标。报告中引用的逐图明细、模型权重和运行缓存保存在原实验机。重放正式实验需使用对应的 TU 或 OGB 数据及各轮登记的运行目录。

S2 和 S4a 的验真入口会对照封存时的代码摘要。复核这两轮既有归档时，使用[发布快照 `87be8e3`](https://github.com/chx739/TQG-GDA/tree/87be8e39ecacc3535d084662c2e5a63a6d2aec3a)及原实验路径。

S5 的 25 项登记代码及其 SHA-256 对应 [S5 发布快照 acae264](https://github.com/chx739/TQG-GDA/tree/acae264595cc86d82aa6ff678241c525ce49ae40)。
