# GraphCPF V12 统一骨干验证

**NCI1 的 Full 在全部 12 个方向上提高准确率，但直接用单图规则答案修正分数更好。** 三集上 AnswerDirect 的宏 ACC 都高于 Full。按[预注册设计](docs/EXPERIMENT_DESIGN.md)，实用性第一关通过，第二关未过，尚未证实必须用整批目标图训练调整器。

## 实验要回答什么

在未标注的目标图上，可以用固定规则算出辅助题的答案，例如图的结构统计量是否超过源域阈值。辅助分类器在这些题上犯的错，能帮助纠正真实类别预测吗？如果可以，直接对每张图修正就够了，还是要在整批目标图上学习修正？

| 数据集与独立分析 | Strong | Full | Full − Strong，pp [95% 区间] | Direct | AnswerDirect | Ensemble | DisRFM-H |
|---|---:|---:|---|---:|---:|---:|---:|
| [NCI1](reports/NCI1/ANALYSIS.md) | 59.6702 | 60.8706 | +1.2005 [+1.0976, +1.3087] | 61.1681 | 61.2981 | 60.6195 | 69.7000 |
| [PROTEINS](reports/PROTEINS/ANALYSIS.md) | 59.3156 | 59.3755 | +0.0600 [−0.1503, +0.2498] | 59.3554 | 60.2640 | 60.5536 | 75.3750 |
| [Mutagenicity](reports/Mutagenicity/ANALYSIS.md) | 71.0178 | 71.0819 | +0.0641 [+0.0103, +0.1179] | 70.9923 | 71.4022 | 72.3988 | 74.3167 |

表中成绩为 12 方向等权宏 ACC（%）。NCI1 和 PROTEINS 为主判据集，Mutagenicity 为补充集。区间只反映固定划分下的种子波动。[DisRFM-H](../../docs/disrfm_baseline.md) 为跨协议公开参照。详见[三集汇总、机制分析及成本](reports/SUMMARY.md)。

## 设置与对照

- 三集采用 Edge Shift 四域划分，每集 12 方向 × 3 种子，逐任务 K=0。只使用节点输入和图拓扑，三集均不使用边属性。目标真实类别仅在盲封存后用于评分和复算。
- **Strong** 从头训练三层 64 维 GIN，末层 Mean，200 轮后冻结，用源图均值向量拟合逻辑回归。**Ensemble** 用和 Full 相同次数的源训练，全部训练真实任务再平均概率。
- **AnswerDirect** 按源标签学到的权重，把 36 道规则答案相对源均值的偏离加到 Strong 分数上。**Direct** 将参照量换为每张图的辅助分类器预测。两者都能单图计算。
- **Full** 用整批目标图上的辅助误差训练两层 64 维 GIN 调整器 100 步，输出整体偏移与逐图修正。**WrongAvg** 对另外两个域分别拟合的调整器取评分均值，检查适应域是否重要。

## 复核与归档

三集合计 108 单元、1,836 组预测，均通过盲封存、独立评分、逐字节复算和归档后公共复验。查看[实现验收](ACCEPTANCE.md)、[登记接口](datasets/README.md)及分集归档 [NCI1](reports/NCI1/archive.json)、[PROTEINS](reports/PROTEINS/archive.json)、[Mutagenicity](reports/Mutagenicity/archive.json)。在本目录运行 `bash scripts/run.sh check --all` 可校验公开归档。逐图复算另需原始资产、私有工作目录和外部收据。

本轮以统一配置为主。[此前分集设置的 V12](../GraphCPF-v12/reports/SUMMARY.md) 仅作历史敏感性比较，三集都已用于开发。
