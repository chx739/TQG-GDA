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
| S7 | Mutagenicity 单源 P1，两种划域、六个方向、五个种子。严格源校准轨上，固定等权秩平均比 GINE 的等预算 Accuracy 高 1.60 个百分点，无标签结构选择在 30/30 个单元回退至 GINE | [预登记方案](s7_Mutagenicity直接估计强源排序的净纠错_20261202/README.md) · [正式报告](s7_Mutagenicity直接估计强源排序的净纠错_20261202/REPORT.md) · [汇总指标与配对区间](s7_Mutagenicity直接估计强源排序的净纠错_20261202/results_aggregate.json) |
| S8 | Mutagenicity 单源 P1，两轨（Track B 主轨 / Track A 副轨）、两套划域、六方向加 S3、五种子共 70 单元。固定五五开融合基础上引入目标 2 层带边 WL 局部结构比较加权残差头及 10 组对照与 4 项预登记敏感性；Track B 六方向汇总 `target_contrast` 自然 Acc 73.38% / AUROC 79.70%，与 `source_residual`、`uniform_pair`、`endpoint_brier` 和置乱对照无稳定增量（§11.5 判定 0/6） | [设计规范](s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/EXPERIMENT_DESIGN.md) · [运行说明](s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/README.md) · [正式报告](s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/REPORT.md) · [汇总指标与配对区间](s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/results_aggregate.json) |
| S8b | Mutagenicity Track B 30 单元线性上限解剖与核锐度反事实诊断：确认 `P3` 冻结 `L1_mean` 线性旋转空间（+4.6–6.5 pp），排除无先验特征对齐与源整图图对重加权 | [设计规范](s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/EXPERIMENT_DESIGN.md) · [运行说明](s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/README.md) · [正式报告](s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/REPORT.md) · [汇总指标](s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/results_aggregate.json) |
| S8c | `ogbg-molhiv`（`full_gine` / `strict_gine` × `H0` / `H3`）线性上限解剖与跨规模退化诊断：揭示 `H3` 冻结 512 维线性上限达 0.8162 / 0.7979（Q5 +22–30 pp），证伪未适配 `p_base` SLD-EM | [设计规范](s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/EXPERIMENT_DESIGN.md) · [运行说明](s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/README.md) · [正式报告](s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/REPORT.md) · [汇总指标](s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/results_aggregate.json) |
| S9 | CELA v4（完整图交叉局部子结构指数倾斜）前置生杀门槛检验（双数据集 34 单元）：Gate 1 监督上界 0/3 FAIL（+0.04 / −0.02 / −0.05 pp），正式退役 CELA 指数倾斜路线 | [研究设计](s9_CELAv4前置生杀门槛检验_20261206/CELA_v4_Substructure_Shift_Adaptation_Design_CN.md) · [实验规范](s9_CELAv4前置生杀门槛检验_20261206/EXPERIMENT_DESIGN.md) · [正式报告](s9_CELAv4前置生杀门槛检验_20261206/REPORT.md) · [汇总指标](s9_CELAv4前置生杀门槛检验_20261206/results_aggregate.json) |
| S10a | 路线 B 三类升级载体（化学暴露部分识别、交叉拟合双代理桥、目标 WL 拉普拉斯与节点 DR）无标签预检与同规模验证（34 单元）：无标签目标增量 $s_A-s_S$ 无跨数据集胜者，但意外发现纯源 2-hop WL 拉普拉斯（`molhiv H3 Q5` 0.685 / `=V` 0.681）、1-hop 暴露风险（`H3` 0.680–0.701）及 `oracle_source_reweight`（`H3` 0.753） | [实验规范](s10a_路线B三载体无标签预检与同规模验证_20261206/EXPERIMENT_DESIGN.md) · [正式报告](s10a_路线B三载体无标签预检与同规模验证_20261206/REPORT.md) · [汇总指标](s10a_路线B三载体无标签预检与同规模验证_20261206/results_aggregate.json) |
| S10b | 外部顶会客观标尺对照（`TENT` / `EATA` / `SAR` / `SizeShiftReg` + `gine_repro`，34 单元）：三项 TTA 全部 0 增益或多数类熵崩塌，`SizeShiftReg` 利 `H0` 下迁但在 `Mutagenicity` $\lambda\ge 1$ 崩塌且 `H3` 落后于 S10a 纯源方法 | [实验规范](s10b_外部顶会基线对照_TENT_EATA_SizeShiftReg_20261206/EXPERIMENT_DESIGN.md) · [正式报告](s10b_外部顶会基线对照_TENT_EATA_SizeShiftReg_20261206/REPORT.md) · [汇总指标](s10b_外部顶会基线对照_TENT_EATA_SizeShiftReg_20261206/results_aggregate.json) |
| S11A | 方向 A P0 生杀门槛（规模差 WL 不变正则前置验证，34 单元）：综合 FAIL（0/7），揭示 $\hat{D}_{\text{size}}$ 与 $\hat{D}_{\text{same}}$ 前 16 维主夹角余弦达 0.933–0.995，证实冻结 GINE 内尺码漂移与长程特征线性不可分 | [方向 A 设计](s11a_规模差WL不变正则前置验证_20261206/DirectionA_Source_WL_Invariance_DG_Design_CN.md) · [方向 A 计划](s11a_规模差WL不变正则前置验证_20261206/DirectionA_Research_Plan_CN.md) · [实验规范](s11a_规模差WL不变正则前置验证_20261206/EXPERIMENT_DESIGN.md) · [正式报告](s11a_规模差WL不变正则前置验证_20261206/REPORT.md) · [汇总指标](s11a_规模差WL不变正则前置验证_20261206/results_aggregate.json) |
| S11B | 方向 B P0 生杀门槛（非可识别性理论与极少目标标签主动消歧前置验证，设计归档与实现中） | [方向 B 设计](s11b_极少目标标签主动消歧前置验证_20261206/DirectionB_Active_Disambiguation_SizeShift_Design_CN.md) · [方向 B 计划](s11b_极少目标标签主动消歧前置验证_20261206/DirectionB_Research_Plan_CN.md) · [实验规范](s11b_极少目标标签主动消歧前置验证_20261206/EXPERIMENT_DESIGN.md) |

S2、S3、S4a、S5、S6、S7、S8 的 GitHub 归档提供代码、配置、正式报告和汇总指标。报告中引用的逐图明细、模型权重和运行缓存保存在原实验机。重放正式实验需使用对应的 TU 或 OGB 数据及各轮登记的运行目录。

S2 和 S4a 的验真入口会对照封存时的代码摘要。复核这两轮既有归档时，使用[发布快照 `87be8e3`](https://github.com/chx739/TQG-GDA/tree/87be8e39ecacc3535d084662c2e5a63a6d2aec3a)及原实验路径。

S5 的 25 项登记代码及其 SHA-256 对应 [S5 发布快照 acae264](https://github.com/chx739/TQG-GDA/tree/acae264595cc86d82aa6ff678241c525ce49ae40)。

S7 报告中的 H 和 S3 评价图均用于方法开发。公开 JSON 提供两轨的方向均值和按图 ID 配对重抽的区间。核对原始运行可用[联合冻结清单](s7_Mutagenicity直接估计强源排序的净纠错_20261202/manifest_frozen.json)，完整复验还需要本地 S2、S3 和 S7 运行产物。从头重放时，在单独的实验副本中仅放入清单登记的 19 份代码、测试、方案和配置文件，再按 S7 方案启动。

S8 报告中的 H 和 S3 评价图同样仅用于方法开发。公开归档包含完整实验代码、20 项测试与日志、设计规范、汇总指标/配对区间及正式报告；逐图预测、特征缓存、几何明细和 `results_summary.json` 留在本地。完整复核需结合本地 S2、S3、S7 冻结资产与 [S8 全局冻结清单](s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/manifest_frozen.json) 运行 `bash run.sh verify`。
