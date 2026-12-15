# GraphCPF-v9 · 任务训练的目标条件函数层

**两集正式运行与独立复算通过，主检验均未达标。** 在冻结的两层 D64 GINE 上学习局部 key/value 投影，让源图分类损失通过可微 ridge 求解训练目标条件函数。检验等容量、等预算下使用无标签目标图能否改善分类。

[预注册设计](docs/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_v9_Task_Trained_Conditional_Functions_Design_CN.md) · [共享配置](configs/plan.json) · [数据集登记](datasets/README.md) · [结果索引](reports/SUMMARY.md)

## 前置探索 · 冻结读出

[三集 R0–R19 总表](frozen-readout/README.md) · [Stage 0](frozen-readout/stage0/REPORT.md) · [Stage 0.5](frozen-readout/stage05/REPORT.md) · [完整 Excel](frozen-readout/reports/R0-R19.xlsx)

两轮探索已完成，共 2,160 组评分，六次独立复算通过。固定主干时，Mutagenicity、NCI1、PROTEINS 观察到的最高宏 ACC 分别来自 R10（73.07258%）、R16（67.96318%）、R2（63.60636%）。这些结果用于解释静态对照的选择。下表只登记 V9 条件函数实验。

## 首轮验证

| 数据集 | Full ACC | SourceOnly ACC | 配对差 pp [95% CI] | 方向胜/平/负 | DisRFM-H |
|---|---:|---:|---:|---:|---:|
| [Mutagenicity](reports/Mutagenicity/REPORT.md) · [分析](reports/Mutagenicity/ANALYSIS.md) | 71.0819% | 71.7277% | −0.6458 [−1.1506, −0.0358] | 3/1/8 | 74.3167% |
| [NCI1](reports/NCI1/REPORT.md) · [分析](reports/NCI1/ANALYSIS.md) | 61.9495% | 62.1686% | −0.2191 [−0.7352, +0.2729] | 5/1/6 | 69.7000% |

Mutagenicity 退化，最大损失在 M3→M1（−4.0898 pp）。NCI1 未观察到统计确定增益，最大损失在 N2→N0（−1.7851 pp）。升规模方向的宏差分别为 −1.3735 和 −0.6167 pp，降规模为 +0.0819 和 +0.1784 pp。两集 Q1 均未通过，后续比较仅描述，不触发扩展。

每集 12 个纯源模型与 36 个传导模型，训练 800 步。每单元另有 7 个静态读出和 3 个历史概率参照。两集独立封存和复算。详细判据见设计 §1.1，后续机制验证与 R5 分支见 §7。公开点值只作跨协议定位。

## 当前可用命令

在此目录执行登记检查，无需读取真实图类别。

~~~bash
bash scripts/run.sh list
bash scripts/run.sh check --all
~~~

当前脚本是公共调度入口。模型、数据流水线和测试见[实现与验收](ACCEPTANCE.md)。登记检查不等于本机资产预检、独立复核或正式放行。仓库只保存设计和公开证据，复现实验还需要受保护的原始数据和已封存的私有模型与预测。见[实验 SOP](../../docs/experiment_sop.md)和[会话分工](../../docs/agent_workflow.md)。
