# GraphCPF · 图分类的无监督域适配

这个分支研究一个问题。给定一个有标签的源域和一个**没有可用标签的目标域**，当目标图的规模发生变化时，能否提高图分类准确率？

[实验台账](experiments/README.md) · [数据划分](data/README.md) · [实验协议](docs/experiment_sop.md) · [外部基准](docs/disrfm_baseline.md)

## V27 系列 · 学习风险系数和归一化投影分别有什么用？

**[两轮实验对照与全部 72 个方向](experiments/GraphCPF-v27/reports/COMPARISON.md)** · [原始设计稿](experiments/GraphCPF-v27/docs/GraphCPF_V27_ICML_Risk_Design_CN.md) · [V27 全量搜索](experiments/GraphCPF-v27/reports/SEARCH.md) · [V27.1-F 全量搜索](experiments/GraphCPF-v27/archive/experiments/GraphCPF-v27-1f/reports/SEARCH.md)

[V27](experiments/GraphCPF-v27/README.md) 用源域模拟迁移来学习风险系数。相对固定系数，Mutagenicity 的两个划分和 NCI1 Node 达到稳定增益门槛，PROTEINS 的两个划分都出现下降。[V27.1-F](experiments/GraphCPF-v27/archive/experiments/GraphCPF-v27-1f/README.md) 将投影输入归一化后，PROTEINS Edge 的近单类预测比例从 49.17% 降至 30.00%，NCI1 两个划分的准确率却各损失约 5 个百分点。**后续开发建议保留原投影，分开检验排序与阈值调整。**

两轮均为开发探索，按划分报告 12 个方向和 10 个配对种子的结果，均已联合盲封、独立评分并复算。中间的 [V27.1 记录](experiments/GraphCPF-v27/archive/experiments/GraphCPF-v27-1/reports/SUMMARY.md) 保留 **HOLD** 状态，未评分。

## V25.1 的主要发现

[GraphCPF V25.1](experiments/GraphCPF-v25-1/README.md) 先用源域标签重新拟合 GIN 分类头，再用目标图估计一次参数更新会怎样改变预测。下表只看**第二步**给准确率带来的变化，单位为百分点。每项覆盖 12 个迁移方向和 5 个配对种子。

| 数据集 | 按节点数划分 | 按边数划分 | 如何理解 |
|---|---:|---:|---|
| Mutagenicity | −0.023 | −0.166 | 重拟合带来的收益被后续更新部分抵消 |
| PROTEINS | +3.477 | +3.657 | 平均收益最大，主要集中在源域 0 发出的方向 |
| NCI1 | +0.666 | +0.786 | 大部分总收益来自源端重拟合，两个极端方向仍退化 |

**六个划分都没有同时满足预先设定的四项稳定性条件。** 其中 PROTEINS Edge 在 12 个方向里赢了 8 个，但最差方向下降 2.086 个百分点，低于 −2 的下限。这些划分参与过方法开发，结果用于判断设计取舍。

## V25.1 与 DisRFM-H 的差距

固定主方法 S01 在六个划分的平均准确率均低于 DisRFM-H。NCI1 Edge 最接近，两者相差 0.990 个百分点。下表按划分等权汇总各自的 12 个方向。两侧实验协议不同，点差仅作参考。

| 划分 | V25.1 S01 (%) | DisRFM-H (%) | S01−H (百分点) |
|---|---:|---:|---:|
| [Mutagenicity Node](experiments/GraphCPF-v25-1/reports/DISRFM_H.md#mutagenicity-node) | 71.417 | 74.73 | −3.313 |
| [Mutagenicity Edge](experiments/GraphCPF-v25-1/reports/DISRFM_H.md#mutagenicity-edge) | 70.778 | 74.32 | −3.542 |
| [PROTEINS Node](experiments/GraphCPF-v25-1/reports/DISRFM_H.md#proteins-node) | 67.506 | 75.68 | −8.174 |
| [PROTEINS Edge](experiments/GraphCPF-v25-1/reports/DISRFM_H.md#proteins-edge) | 70.176 | 75.38 | −5.204 |
| [NCI1 Node](experiments/GraphCPF-v25-1/reports/DISRFM_H.md#nci1-node) | 68.848 | 70.49 | −1.642 |
| [NCI1 Edge](experiments/GraphCPF-v25-1/reports/DISRFM_H.md#nci1-edge) | 68.710 | 69.70 | −0.990 |

[72 个方向的准确率、标准差和点差图](experiments/GraphCPF-v25-1/reports/DISRFM_H.md) · [DisRFM 基准原表](docs/disrfm_baseline.md)

## V25.1 实验报告与数据

| 想了解的问题 | 阅读入口 |
|---|---|
| 方法怎样工作，和哪些基线比较？ | [设计与实现](experiments/GraphCPF-v25-1/README.md) · [预注册](experiments/GraphCPF-v25-1/docs/EXPERIMENT_DESIGN.md) |
| 哪些方向改善，哪些方向退化？ | [实验报告](experiments/GraphCPF-v25-1/reports/ANALYSIS.md) · [72 项方向结果](experiments/GraphCPF-v25-1/reports/MAIN_DIRECTIONS.md) |
| 只更新分类头是否足够？训练多久合适？ | [消融和轮次](experiments/GraphCPF-v25-1/reports/ABLATION_RESULTS.md) · [诊断](experiments/GraphCPF-v25-1/reports/DIAGNOSTICS.md) |
| 135 组参数都跑了吗？最高分是否稳定？ | [全量搜索](experiments/GraphCPF-v25-1/reports/HYPERPARAM_SEARCH.md) · [分划分原表](experiments/GraphCPF-v25-1/reports/SUMMARY.md) |
| 如何查证和复现？ | [运行与依赖](experiments/GraphCPF-v25-1/reports/IMPLEMENTATION_CHECKS.md) · [封存与复算](experiments/GraphCPF-v25-1/reports/EVIDENCE.md) |

## 阅读历史实验

每个版本在 `experiments/` 中独立登记。可从 [V22.1](experiments/GraphCPF-v22-1/README.md)、[V23](experiments/GraphCPF-v23/README.md)、[V24](experiments/GraphCPF-v24/README.md) 回看设计演进。不同版本的参照模型和计算预算有差异，跨版本比较前请先核对各自的预注册和 [实验状态](experiments/README.md)。

Git 保存划分索引、实现、配置、测试、汇总表和核验记录。真实训练还需要远端数据与独立运行凭证。目标类别仅用于联合盲封后的独立评分，逐图预测、模型权重和类别分片保留在实验环境中。
