# GraphCPF V14　从图中属性的排列估计目标标签矩

**Recovering Target Label Moments from Attribute Arrangement for Graph Domain Adaptation**

2026 年 12 月 18 日　｜　单源 · 图级二分类 · Edge Shift · 整批无标签目标图 · $K=0$  
**状态**　算法提案与可运行的数值核心。文中的真实任务成绩来自已封存的 V12、V13 和 DisRFM 论文。V14 尚无真实任务成绩。

**本轮决策**　停止扩展 V13 传播控制器。重新使用 V12 的强源预测，新增一个能从目标图直接计算的统计量，用它估计目标域里正类概率的平均水平，以及这些概率随图特征变化的方向。前者等效于移动决策阈值，后者允许图与图之间交换顺序。两种作用分别计分。最值得下注的是第二种作用，最大风险是源域和目标域的结构信号含义发生了变化。

**性能判断**　NCI1 和 Mutagenicity 的强源集成距离 DisRFM 各自的最佳单一变体约 1 至 1.4 个百分点，有现实的追赶空间。PROTEINS 差 7.67 个百分点，目前没有证据支持这一个适配器能全部补齐。建议把 V14 当作一次能决定方向取舍的主实验。若只够运行一个数据集，优先 PROTEINS，固定方案后再补齐另外两集。

## 1　Research question　无标签目标图能告诉我们哪些图应当排得更靠前吗？

考虑两批图。两批中正类比例都为 40%，强源模型给出的分数分布也相同。在第一批中，某类节点在拓扑上集中出现的图更可能为正类。在第二批中，这种集中现象大多来自图变小后可用的节点位置减少。两批数据可能需要不同的排序。只知道正类比例或分数直方图无法区分它们。这个例子也说明，结构信号本身会被域变化污染。

**研究问题**　在图规模和组成共同变化时，能否找到一种图上可观测的属性排列统计量，使它在扣除规模、组成和形状的影响后，仍能跨域测量类别差异？如果可以，能否用整批无标签目标图估计少量与类别相关的统计量，进而纠正强源分类器的排序？

令 $S=\{(G_i,y_i)\}_{i=1}^{n_s}$，$T=\{G_i\}_{i=1}^{n_t}$，$y_i\in\{0,1\}$。对图计算五维特征 $c(G)$，令 $\phi=(1,c^\top)^\top$。希望恢复的目标量是

$$
m_T=\mathbb E_T[\phi Y]
=\left(\mathbb E_T[Y],\ \mathbb E_T[cY]^\top\right)^\top .
$$

常数项对应正类比例。将后五项居中，就得到标签与五个图特征的协方差。例如，在总体正类比例相同的情况下，正类更多集中在相对较大还是相对较小的图中。模型只试图恢复这六个量，并将其投影到强源模型附近的一族预测上。六个量不能唯一确定每张图的真实标签。

**为什么这是 GDA**　相同的源模型面对不同目标集合，最终决策函数由每批目标图各自的属性排列与图特征的联合统计量决定。保持每张图原有源分数、目标批所有边际分布和已估计的平均正类概率不变，打乱排列统计量与图特征的对应关系，重排收益理应消失。这是这一工作的核心可证伪预测。

## 2　Motivation　离 DisRFM 到底差在哪里

### 2.1　先选对起点

按边数从大到小划四域，0 最大、3 最小。每方向先平均 3 个外层种子，再等权平均 12 个方向。下表为 ACC（%）。E37 指 V12 的纯源 Ensemble，由 Strong 与 36 个额外独立初始化的网络平均概率得到。V13 使用统一的三层 GIN，不能把 V13 的增量直接加到 E37 上。

| 数据集 | V13 Full | V12 强源单模型 | V12 E37 | DisRFM-H | DisRFM-S | E37 对该集较强变体的点差 |
|---|---:|---:|---:|---:|---:|---:|
| NCI1 | 59.97 | 67.96 | 68.64 | **69.70** | 68.99 | −1.06 pp |
| PROTEINS | 61.64 | 67.51 | 67.70 | **75.38** | 73.73 | −7.67 pp |
| Mutagenicity | 71.95 | 72.54 | 73.32 | 74.32 | **74.68** | −1.37 pp |

只比较 [DisRFM 论文 v2](https://arxiv.org/html/2602.00656v2) 的 Edge Shift，按表 20、18、22 的十二个方向重新求均值。统一比较 H 时，Mutagenicity 差 1.00 pp。若目标是超过该论文在每个数据集的最佳单一几何版本，提前固定 H、H、S，全文沿用，绝不逐方向挑最优。欧氏版本三集均低于上述参照。

**这些差距只是公开点差。** 对方附录 I.1 用 5 次独立运行，HGCN 框架配三层 128 维网络。仓库使用保存的无向边数排序索引，主干及输入特征也有差异。论文描述不足以确认图 ID、边数并列时的划分、属性预处理和模型选择完全一致。E37 的训练预算也远大于单网络。点值追平只能称为达到公开参照。声称同协议领先需要在相同索引、输入和标签权限下重跑 DisRFM，同时报告单模型及计算成本。

数据来自 [V12 汇总](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/reports/SUMMARY.md)、[NCI1 单元](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/reports/NCI1/results_units.json)、[PROTEINS 单元](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/reports/PROTEINS/results_units.json)、[Mutagenicity 单元](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/reports/Mutagenicity/results_units.json) 和 [V13 汇总](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v13/reports/SUMMARY.md)。所有点差先用未舍入值计算。三套数据都参与过方法开发。

### 2.2　七个方向承担了大部分差距

在各数据集内，把最值得关注的方向和剩余方向分开。分组来自对历史结果的事后分析，不用作目标域选择规则。

| 方向 | E37 ACC | 参照 ACC | 点差 | E37 AUC | 剩余方向的平均 ACC 点差 |
|---|---:|---:|---:|---:|---:|
| N0→N3、N3→N0 | 58.65 | 68.60 | −9.95 | 62.03 | 其余 10 向 +0.72 |
| P0、P1、P2→P3 | 57.07 | 75.43 | −18.36 | 59.57 | 其余 9 向 −4.11 |
| M3→M0、M3→M1 | 64.81 | 72.15 | −7.34 | 75.51 | 其余 10 向 −0.17 |

**NCI1 的两个反向迁移需要不同能力。** N3→N0 的 E37 AUC 为 69.79，预测正类占 52.97%，真实占 72.64%。调高整体正类概率有实证动机。反向 N0→N3 的 AUC 只有 54.28，同规模桶内也只有 55.10。任何严格单调的分数变换都会保留这套排序。只要在两向各追回约 6.37 pp、其余不变，宏平均即可追平 H。这个数字是算术目标，没有预测可达性。

**Mutagenicity 的排序基础相对好。** M3→M0、M3→M1 的预测正率为 65.16%、55.04%，真实正率为 48.62%、33.30%。两向同规模桶内 AUC 仍有 74.86。优先让整体概率调整发挥作用，同时保护其他方向。即使这两向追到 S，十个其余方向仍合计留下约 0.14 pp 的全局差距。

**PROTEINS 决定能否真正追上。** 迁入 P3 贡献了约 60% 的宏差。即使三向全追平，整个 PROTEINS 仍差 **3.08 pp**。更直接的预算是，若迁入 P3 的三向平均提高 15 pp，其余九向还需要平均提高 5.23 pp。任何只处理极小图的方法都无法宽松达标。

### 2.3　逐目标域复算揭示了两种不同的失败

下表按目标域聚合三个来源。真实正率、事后全判多数类的 ACC 只供解释历史结果。预测正率按 0.5 阈值得到，与平均正类概率是两个不同的量。各列单位均为 %。

| 目标 | 真实正率 | E37 预测正率 | 事后全判多数 | E37 AUC | E37 ACC | DisRFM ACC | E37 点差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| N0 | 72.64 | 68.42 | 72.64 | 78.26 | 74.10 | 76.30 | −2.20 |
| N1 | 48.98 | 43.64 | 51.02 | 75.55 | 68.16 | 66.77 | +1.39 |
| N2 | 46.84 | 38.20 | 53.16 | 72.91 | 66.37 | 66.73 | −0.36 |
| N3 | 31.78 | 29.60 | 68.22 | 65.66 | 65.92 | 69.00 | −3.08 |
| P0 | 16.55 | 16.75 | 83.45 | 71.03 | 80.70 | 84.57 | −3.87 |
| P1 | 26.62 | 28.14 | 73.38 | 67.09 | 70.50 | 75.43 | −4.93 |
| P2 | 42.45 | 37.13 | 57.55 | 66.33 | 62.55 | 66.07 | −3.52 |
| P3 | 75.99 | 54.80 | 75.99 | 59.57 | 57.07 | 75.43 | −18.36 |
| M0 | 48.62 | 53.79 | 51.38 | 80.28 | 72.21 | 74.63 | −2.42 |
| M1 | 33.30 | 40.03 | 66.70 | 82.88 | 75.38 | 77.97 | −2.59 |
| M2 | 42.99 | 46.69 | 57.01 | 84.15 | 76.68 | 75.10 | +1.58 |
| M3 | 53.64 | 49.24 | 53.64 | 76.95 | 68.99 | 71.03 | −2.04 |

P3 上全判正可达 75.99%，平衡准确率只有 50%。H 在这三向平均 75.43%。这说明 ACC 对类别比例敏感，无法据此推测 DisRFM 的具体预测。**更值得观察的是 P2**，其多数类参照只有 57.55%，DisRFM 达到 66.07%。在 P2 也有稳定区分能力，才有理由把宏平均提升归因于更好的分类。

再做一个限定非常明确的反事实。假设知道真实正例数，保持 E37 排序，按固定次序破同分，将前若干张恰好判为正类。按每个种子分别算，若原预测正率为 $\hat r$、真实正率为 $\pi$，那么最多只能提升 $100|\hat r-\pi|$ 个点，因为只有这些图会改判。

- P2→P0 和 P3→P0 每种子分别计算再平均，最多提高 0.96 和 2.88 pp，距 H 却有 2.53 和 6.58 pp。
- 三条迁入 P3 的方向，平均可改判 21.19% 的图。为追回 18.36 pp，按改判图次合计，需要其中约 $(1+18.36/21.19)/2=93.3\%$ 原来就判错。
- 这个界只适用于固定排序、精确匹配正例数。它不限制其他阈值，也不限制 V14 的概率调整。它排除了一个诱人的捷径，即只要把预测正例数对齐就足够。

### 2.4　从历轮失败和 DisRFM 各取一条约束

| 已有证据 | 对本轮的约束 |
|---|---|
| 早期 CELA 的低维共享修正即使用监督标签选择也提升有限。S7 中简单静态融合胜过所试选择器 | 不再训练离散专家选择器。V12 七个静态预测逐方向事后选三种子均值最高者，三集也只有 69.37、70.02、74.07。这只约束所列候选集 |
| V12 的逐图修正与真实残差相关分别为 −0.0024、−0.0059、−0.0237。两个主集换错目标集合反而更高 | 放弃把一个辅助任务的错误当作图标签错误。明确写出从可观测图统计量到标签相关量的必要条件 |
| V13 的 22 种控制器设置 × 3 数据集，66 个宏结果中 NLL、Brier 同时改善，少数类召回却全部下降。PROTEINS Full 比 Single 低 0.79 pp | 目标集合必须在强源和仅调截距之外提供增量。将重排贡献与先验效应分开，并检查少数类召回。66 格共享基础数据，不能当作独立重复 |
| V13 的固定远程传播对部分 PROTEINS 源有效，但 P3 有 132/279 张图的三跳外操作恒为零 | 使用每张图内部距离的相对次序，避免绝对跳数使整个操作在小图上消失。覆盖率提升本身没有任务含义 |

七个静态预测为 Strong、Ensemble、AnswerDirect、WL、WL_Fusion、Descriptor_LR、Descriptor_Fusion。依据 [V13 实验设计](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v13/docs/EXPERIMENT_DESIGN.md) 及 [NCI1](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v13/reports/NCI1/results_units.json)、[PROTEINS](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v13/reports/PROTEINS/results_units.json)、[Mutagenicity](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v13/reports/Mutagenicity/results_units.json) 复算宏指标，早期 CELA 和 S7 取项目历史记录。

**从 DisRFM 学什么。** 它把径向变化和角向语义分开处理，通过几何对齐与流匹配保留结构。表 14 中，三条迁入 P3 的方向去掉极坐标解耦（PE）后仍有 71.53%，去掉流匹配（FM）后仍有 72.53%，完整模型 75.43%。两项消融均保留其他适应机制。相对 E37 的 57.07%，不能把约 18 点落差归于某一个几何模块。从这里借鉴的是把两种变化分开建模。本方案直接在类别概率层面区分整体水平与条件排序，使二者可以独立检验。

**与近年方法的边界。** [CPSM（2025）](https://arxiv.org/abs/2503.02583) 已允许给定部分特征后的类别概率改变，并利用其余特征的条件分布建模。[RDALS（ICML 2026）](https://proceedings.mlr.press/v306/shi26f.html) 已用判别投影和矩方程处理标签偏移。[Hirose 等（AISTATS 2026）](https://proceedings.mlr.press/v300/hirose26a.html) 讨论了条件独立假设下的比例估计。因而“用矩估先验”本身没有足够新意。V14 要验证的具体贡献是，**以图拓扑上的属性排列作为类别测量，在有限个图特征上估计标签混合矩，并在保持平均概率的条件下恢复排序**。这仍是研究假设。若把排列换成普通描述符也有相同效果，图方法的独特性就很弱。

## 3　算法设计　用目标图的联合统计量修正强源预测

### 3.1　方法总览

**直观例子。** 取一条四节点路径，两次都放两个 A 和两个 B。AABB 与 ABBA 的图规模、节点组成、度直方图、环数完全一致，A 与 A 的距离却从 1 变成 3。下文第一个统计量中，AA 项会从 $1/12$ 变为 $-5/36$。如果这种差异在控制其他图特征后仍能反映类别，在很多目标图上观察它与图特征的共变，就有可能估计哪些图的源分数系统性偏高、哪些偏低。

整个模型只新增两步学习。源端用真实源标签标定两个排列统计量。目标端用整批无标签图解一个至多六维的凸优化问题。GNN 只承担原有分类任务，无需目标反向传播、伪标签迭代、额外神经网络或多损失联合训练。

| 量 | 维度 | 从哪里获得 | 起什么作用 |
|---|---:|---|---|
| $p_0(G)$ | 1 | 纯源分类器 | 保留原有逐图区分能力 |
| $\phi(G)$ | 6 | 图规模相对位置、节点组成、拓扑形状 | 限定能改变哪些排序 |
| $W(G)$ | 2 | 全图距离与属性排列，方向由源标签学习 | 提供区别类别的观测量 |
| $B,d,L$ | $6\times2,2,2\times2$ | 仅源数据 | 去掉图特征解释的部分，估计类别差异和噪声尺度 |
| $b,w$ | 至多 6 | 目标批联合矩 | 对应整体变化与重排 |

与项目中 COAST 的局部结构研究分工如下。此处不挖掘源目标之间匹配的局部子结构，也不对源样本损失重加权。排列统计量只在单图内部计算，跨域传递的是它与类别的统计关系。目标数据决定最终分类规则，不参与源模型拟合。

### 3.2　冻结高性能源模型

**主版本** 复用 [V12 的源模型实现](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/src/host12.py)、[概率头](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/src/host12_linear.py)、[训练配置](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/configs/plan.json) 和 [集成逻辑](https://github.com/chx739/TQG-GDA/blob/8aa28a85b6f4777841ca19265f68d20d05d4b3d9/experiments/GraphCPF-v12/src/adapters12.py)。优先读取相同检查点或已冻结的合法概率，缺失时原样重训。每个源域的每个成员只训练一次，复用于另外三个目标域。

| 数据集 | 已有图编码器 | 冻结后的特征 |
|---|---|---|
| NCI1 | 两层 GINE，宽 64 | R16，$\sqrt{n}$ 倍均值与总体标准差拼接 |
| PROTEINS | 三层 GINE，宽 128，连续属性按源节点标准化 | R2，逐维最大值 |
| Mutagenicity | 三层 GINE，宽 64，使用键类型 | R1，均值 |

沿用全源 MeanMax 分类头和平均交叉熵训练，AdamW，学习率 $10^{-3}$，权重衰减 $10^{-4}$，200 轮，批量 64，无 dropout。冻结后各块按源均值块 RMS 与本块 RMS 的比值缩放，两者下限 $10^{-6}$。双精度逻辑回归最小化求和 BCE 加 $\|\theta\|^2/2$，截距免罚。外层种子 $i$ 的第一个成员用 $i$，其他成员用 $1000+100i+j,\ j=1,\ldots,36$。

记成员概率均值为 $p_0$，$\ell=\operatorname{logit}(\operatorname{clip}(p_0,10^{-6},1-10^{-6}))$，$p=\sigma(\ell)$。最终无更新时直接返回原始 $p_0$。E37 只为检验高性能起点。同步把相同适配器接到首成员 E1，检查它是否依赖大量集成。两个版本分开报告，不做按数据集或方向切换。

### 3.3　把图拆为可调整的特征和用于测量的排列

**第一组，描述一张图是什么样。** 图有 $n$ 个节点、$m$ 条无向边、$k$ 个连通分量。所有图属性字典固定，不用图 ID 和类别确定特征。用以下三部分组成 $\phi$。

1. 相对规模 $r=2(\operatorname{midrank}(m)-0.5)/n_D-1$。在当前源集合和当前目标集合内分别计算，$n_D$ 为集合图数，排名从 1 开始，同边数取平均。它表达域内位置。绝对大小变化仍可能污染后面的类别测量。
2. 组成向量 $C$ 为节点类别频率逐项开平方。PROTEINS 另加连续属性 $v=\tanh(\log(1+\max(0,x))/3)$ 的均值和总体标准差。Mutagenicity 另加三类键频率的平方根，无边时填零。辅助分支对连续属性的变换不改变源 GNN 的原始输入。
3. 形状向量 $D$ 为度数 0、1、2、3、4、至少 5 六个桶的频率平方根，拼接 $k/n$ 与 $(m-n+k)/\max(m,1)$。

对 $C,D$ 各自在源域中心化后做 PCA，保留前两维。用同一源均值和基向量投影目标，按 $\max(s_j/\sqrt{n_s},0.05)$ 缩放后截断到 $[-2.5,2.5]$，$s_j$ 是源中心化矩阵奇异值。于是 $\phi=(1,r,C_1,C_2,D_1,D_2)^\top$。将每张图的 $\phi^\top$ 按行堆成 $\Phi_S,\Phi_T$。

**第二组，描述属性在拓扑上的排列。** 令 $X_G$ 为节点类型独热向量，PROTEINS 再拼接上面的连续属性 $v$。所有图均取无向、无权最短路，节点对只计 $u<v$。不同分量间距离为正无穷，同列最远一档。令 $N=n(n-1)/2$，

$$
t_{uv}=\frac{\operatorname{midrank}(d_{uv})-0.5}{N},\qquad
f_1(t)=1-2t,\qquad f_2(t)=6t(1-t)-1.
$$

在本图全部无序节点对上分别减去 $f_j$ 的均值，填入对称矩阵 $H_j$，对角置零。取

$$
A_j(G)=\operatorname{vech}\left(
\frac{X_G^\top H_j X_G}{n(n-1)}
\right),\qquad j=1,2.
$$

这里按行取上三角含对角。第一项区分偏近与偏远，第二项刻画中间距离相对两端的集中程度。若节点数小于 2 或全部距离相等，则两项为零。分子对每对节点计算两次，分母采用有序对数量。

固定图拓扑和属性多重集，均匀重排节点属性后，任意不同节点对的属性交叉项期望相同。由于 $H_j$ 元素和为零，排列基准的期望恰为零。无需生成打乱后的图，更不需要赋予它们源标签。此处只去掉了随机排列基准，度与属性的关联、分子化学约束及类别内的规模依赖仍可能影响 $A_j$。

### 3.4　用全部源数据标定排列与类别的关系

直接用训练内分数很容易高估测量能力。按冻结的源图顺序，以 PCG64 种子 1401 打乱 $i\bmod 4$ 得到四组编号，分组过程不看标签。每张源图使用另外三组拟合的测量方向生成自己的分数，四次轮转后所有源图都进入标定。主 GNN 始终用完整源集。这里没有留出验证集、选参或早停。

对每次的拟合集 $F$ 和每个通道 $j$，下式中 $A$ 代表排列向量堆成的矩阵，$P=\Phi_F$，$^+$ 表示相对容差 $10^{-9}$ 的 Moore–Penrose 伪逆。

$$
R=A_F-P(P^+A_F),\qquad u=y_F-P(P^+y_F),\qquad
\lambda=\|R\|_F^2/|F|,
$$

$$
v_j=(R^\top R+\lambda I)^{-1}R^\top u,\qquad
v_j\leftarrow v_j/\sqrt{\operatorname{mean}((Rv_j)^2)} .
$$

当 $\lambda<10^{-12}$ 或归一化分母不超过 $10^{-8}$ 时，该折该通道贡献为零。列多于行时可用对偶解。对本折待评分图及全部目标图，计算 $(A_j(G)-\bar A_{F,j})^\top v_j$。源图只取自身未参与拟合的那次，目标图取四次均值，得到 $W_S,W_T$。这是源端有监督的统计测量。目标端没有逐图伪标签。

使用全部源端折外分数拟合

$$
W_S=\Phi_SB+y_Sd^\top+E_S .
$$

具体地，令 $u_y=y_S-\Phi_S(\Phi_S^+y_S)$，$\nu=u_y^\top u_y$，

$$
d=W_S^\top u_y/\nu,\qquad B=\Phi_S^+(W_S-y_Sd^\top),
$$

$$
C_E=E_S^\top E_S/n_s,\qquad
LL^\top=0.8C_E+(0.1\operatorname{tr} C_E+10^{-6})I_2 .
$$

$L$ 取下三角 Cholesky 因子。$d$ 衡量固定 $\phi$ 后源端两个通道的平均类别差异。两个通道来自同一张图，可以高度相关。算法允许相关，两个通道也不必和源分类器独立。

### 3.5　关键假设和无标签目标信息

本轮用一个直接可写出的假设代替“结构有用所以能迁移”。对目标域只要求下面这组有限矩近似成立，

$$
\mathbb E_T\!\left[\phi\big(W-B^\top\phi-dY\big)^\top\right]\approx 0.
$$

于是有

$$
\underbrace{\frac{1}{n_t}\Phi_T^\top(W_T-\Phi_TB)}_{\text{目标图上可计算的量}}
\ \approx\ 
\underbrace{\mathbb E_T[\phi Y]}_{\text{希望估计的六个量}}d^\top .
$$

左边是一个 $6\times2$ 矩阵。若条件近似成立，两列沿源域标定的类别方向形成近似秩一关系。只要 $d$ 有足够强度，投影到类别方向就给出目标标签矩的估计。与之正交的部分反映这一解释遗漏了多少变化。无需假定整个图分布、全部类条件特征分布或源分类器的混淆矩阵不变。

**最危险的反例**是目标残差额外增加 $d\,a(G)$。此时左边看到的是 $\mathbb E_T[\phi(Y+a(G))]d^\top$。它和真实标签矩改变在该方程中完全混淆，正交方向也不会报警。对小图来说，属性排列变紧密恰好可能产生这种变化。只用无标签目标图无法排除它。下文给出实际数值反例。源端折外评分与目标四折平均的噪声尺度也不同，额外增加了迁移风险。

### 3.6　同一个估计器，分别估计整体偏差和排序偏差

以下 $n=n_t$。将两个通道按源噪声尺度白化，分出沿类别方向的观测 $z$ 和正交残差 $o$，

$$
a=L^{-1}d,\quad \kappa=\|a\|_2,\quad
Z=(W_T-\Phi_T B)L^{-\top},\quad
z=Za/\kappa,\quad o=Z(-a_2,a_1)^\top/\kappa .
$$

$z$ 只是有噪声的实数观测，不能当作概率逐图监督。若 $n<2$、源只有一个类别、$\nu<10^{-8}$ 或 $\kappa<10^{-6}$，直接返回 $p_0$。

**源端信号弱时缩小更新。** 因为每个 $v_j$ 都按正类方向学习，折外估出的反向分量不宜增加可信度。记 $[d]_+$ 为逐项取正部，设

$$
F_s=\nu\|L^{-1}[d]_+\|_2^2,\qquad
\alpha=\left(\frac{F_s}{F_s+4}\right)^2 .
$$

只在这个收缩因子里使用正部。$a$ 和投影本身始终使用原始 $d$。$\alpha=0$ 时原样返回 $p_0$。这个规则降低弱信号的风险，不能发现目标端类别语义反转。

**目标端只更新超出噪声尺度的部分。** 令 $U\in\mathbb R^{n\times r}$ 为当前的基，行向量写作 $u_i^\top$，$q$ 为当前概率。定义

$$
e_i=u_i(z_i-\kappa q_i),\quad
g=\frac1n\sum_i e_i,\quad
h=U^\top o/n,\quad
J=[\Phi_S,y_S],\quad K=U^\top[\Phi_T,q]/n .
$$

$$
V=\frac{\sum_i(e_i-g)(e_i-g)^\top}{n(n-1)}
  +K(J^\top J)^+K^\top+hh^\top+10^{-9}I_r ,
$$

$$
\Delta(U,q)=
\left[1-\frac{2r}{\max(g^\top V^{-1}g,10^{-12})}\right]_+\frac{g}{\kappa}.
$$

$g/\kappa$ 是由目标测量得到的标签矩与模型当前预测矩之差。$V$ 中三项依次反映目标观测波动、源标定外推和偏离源类别方向的变化。第二项近似使用白化后的单位残差方差，未精确建模折间依赖、$d$ 的方向估计及 $q$ 的拟合误差。整个式子是收缩规则，不构成显著性检验或安全保证。$2r$、4、后面的幅度限制都是固定工程选择，三集共用，不能宣称零超参。

### 3.7　先调平均概率，再在平均概率不变时重排

**步骤一，估计整体变化。** 取 $U=\mathbf1$，仅用批平均估计一个数。记 $\bar v$ 为向量均值，

$$
m=\operatorname{clip}\left(
\bar p+\Delta(\mathbf 1,p),\
\overline{\sigma(\ell-2)},\
\overline{\sigma(\ell+2)}
\right).
$$

求唯一 $b_0$ 满足 $\overline{\sigma(\ell+b_0)}=m$。令 $b=\alpha b_0$，$p_b=\sigma(\ell+b)$。若增量为零，令 $b=0$。这一步等价于统一移动源分数阈值，严格单调，因此在没有数值截断和并列分数变化时 AUC 不变。$m$ 是受限的估计量，经过收缩的 $\bar p_b$ 是下一步要保持的平均概率。

**步骤二，估计条件变化。** 对 $\Phi_T$ 去掉常数列并按目标均值居中，做薄 SVD 得 $U_T\operatorname{diag}(s)V_T^\top$。保留 $s_j\geq0.2\sqrt n$ 的列，令 $X=\sqrt n\,U_{T,\mathrm{keep}}$，$D_*=[\mathbf1,X]$。小方差轴被剔除，避免放大目标图中几乎没有的差异。

$$
\delta=\Delta(X,p_b),\qquad
M=D_*^\top p_b/n+\begin{pmatrix}0\\\delta\end{pmatrix}.
$$

若没有保留列或 $\delta=0$，返回步骤一结果。否则解下面这一个目标端优化问题。令 $\theta=(\beta,w^\top)^\top$，$\operatorname{sp}(t)=\log(1+\exp t)$，

$$
\hat\theta=\arg\min_\theta
\left\{\frac1n\sum_i\operatorname{sp}(\ell_i+D_{*,i}\theta)
-\theta^\top M+\frac{0.03}{2}\|w\|_2^2\right\}.
$$

目标只对斜率正则化。截距的一阶条件要求平均预测概率等于 $\bar p_b$，斜率的一阶条件让预测与图特征的混合矩接近 $M$。即使观测噪声使希望达到的混合矩超出可行范围，斜率正则仍然限制解的幅度。求解后再做保守收缩，

$$
w_*=\frac{\alpha\hat w}{\max(1,\|\hat w\|_2/1.5)},\qquad
\overline{\sigma(\ell+Xw_*+b_*)}=\bar p_b ,
$$

$$
q_i^*=\sigma(\ell_i+b_*+X_iw_*),\qquad
\hat y_i=\mathbf 1\{q_i^*\geq0.5\}.
$$

最后一次只解标量截距，消除斜率收缩对平均概率的影响。收缩后的结果不再严格满足原斜率一阶条件。若两步均不更新，精确返回 $p_0$。

**直观解释。** 假设第一步把某个目标批的平均概率估为 0.40。第二步观察到，当前模型在链状图上给出的概率偏高，在含环图上偏低。只要信号足够强，就允许把一部分概率从前一组移到后一组，同时保持整批平均值 0.40。平均概率相同并不保证两组用 0.5 判正的总图数相同。必须同时看 AUC、ACC 和分组召回。

**和早期 CELA 共享参数失效的区别与共性。** 本轮允许沿组成和形状重排图，更新量来自目标标签矩与当前分类概率矩的差。只要两个图的 $\phi$ 一样，二者获得的 logit 改变量仍然相同。若真正错误发生在相同 $\phi$ 内部，五个轴全都无能为力。这一风险不能靠更大更新步长解决。

### 3.8　数据路径与实现约束

1. 锁定本源全部标签和源模型权重。独立预计算单图 $C,D,m,A_1,A_2$，缓存中不含任何图类别。按任务提供的源集和目标集重新计算域内秩，PCA 只用源集拟合。
2. 每个源域标定一次测量方向。源类别只参与源分类器和源端测量的拟合。正式部署时，源进程输出 $B,d,L,\nu,(J^\top J)^+$ 和四折映射参数。目标端拿到这些常量即可求解。附录代码为方便单机核对合并了两段计算，正式盲测按权限拆开，目标程序不打开任何图类别文件。
3. 对每个来源和目标分别使用该目标域的全部无标签图计算 $p_0,W_T,\Phi_T$，一次求解，冻结全体分数。在每个迁移方向内都禁止使用其他域的标签、历史目标正率、手工方向标记和按方向调整的常数。
4. 除源 GNN 的原有 float32 训练外，新增计算均使用双精度。截距在 $[-80,80]$ 用 Brent 法求根，凸目标用带精确 Hessian 的信赖域法，最多 100 步。梯度无穷范数大于 $10^{-6}$ 或结果非有限值应记录为实现失败，不能默默回退。
5. 必须对整批目标图计算一次统计量。任意拆成测试小批会改变估计对象。训练期不留验证集，预测完成后先做盲态冻结，再交独立评分进程按仓库规范复算。

最贵的新增操作是单图全点对最短路。稀疏无权图逐点 BFS 需 $O(n_G(n_G+m_G))$，精确中秩可用距离频数计算。参考代码为便于核对采用稠密距离矩阵，额外峰值空间 $O(n_G^2)$，并对节点对排序。按图处理后只保留两个上三角向量即可。源端两组岭回归各做四次，原始解和对偶解择低维一侧。目标端每次迭代在至多六维上求解。总成本仍主要取决于 E37，不能把整套系统描述成只训练六个参数。

### 3.9　这次设计已经做过的检查

**只使用无标签真实图输入的可计算性检查。** [NCI1 图文件](https://github.com/jajupmochi/graphkit-learn/tree/b890a22f137178188af88be1373bfdf0d5046d34/datasets/NCI1) 和 [PROTEINS 图文件](https://github.com/yukiTakezawa/GraphIsomorphismNetwork/tree/df6c907f90fb558062a619bd367f1cd863d7f96a/dataset/PROTEINS) 的图结构、节点属性以及八份仓库索引均按 V12 清单核对哈希。没有读取这两套原始任务的图分类标签。历史任务结论来自已经公开的汇总表。本次没有检查 Mutagenicity 的原始图输入。

| 结果 | NCI1 | PROTEINS |
|---|---:|---:|
| 至少一个排列通道非零，范数大于 $10^{-10}$ | 4109 / 4110 | 1099 / 1113 |
| 源端 $\Phi_S$ 满列秩且目标保留五个重排轴 | 12 / 12 向 | 12 / 12 向 |
| 单用原始排列向量区分域 0 与 3 的 AUC | 0.801 | 0.631 |

P3 有 265/279 张图的排列向量非零。与 V13 远程操作的非零条件不同，不能换算成准确率增益。最后一行使用域编号、标准化、$C=0.1$ 逻辑回归，分层五折，随机种子 145。它只回答图统计量本身是否仍有域信息。NCI1 的域信息相当明显，**相对距离并未自动消除规模偏移**。这项检查没有验证第 3.5 节的跨域条件。

**真实拓扑配合成标签的空效应检查。** 保留上述图的真实属性与拓扑。以 $\sigma(\Phi\theta_0)$ 作为模拟真实条件概率，$\theta_0=(-0.4,0.65,-0.45,0.8,0,0)^\top$。源标签由该概率抽样，目标起始概率恰好等于真概率。此时任何额外调整都没有期望收益。每集 12 向 × 50 个模拟种子（500 至 549），对比同一组输入关闭和开启 $\alpha$。表中为按已知条件概率计算的期望 ACC 损失，单位 pp，越小越好。

| 真实图输入 | 关闭源信号收缩 | V14 均值 | V14 第 95 百分位 | V14 最坏单次 |
|---|---:|---:|---:|---:|
| NCI1 | 5.25 | 0.37 | 1.79 | 12.82 |
| PROTEINS | 3.20 | 0.27 | 1.81 | 9.52 |

这个结果促使设计保留源测量强度收缩。该规则降低平均伤害，但没有排除个别方向的大幅负迁移。模拟用于设计和压力测试，不能视作独立的任务成绩。

**完全合成的机制检查。** 每次源、目标各 280 个样本，首维常数，其余五维是截断到 $[-2.5,2.5]$ 的独立标准正态变量。源类别按上面的 $\theta_0$ 抽样。两个观测通道各 8 维，按线性背景项加类别信号加独立标准正态噪声生成，背景系数标准差 0.22。每个通道仅首坐标有类别信号，分别为 1.4、1.0。模拟起始模型在目标上使用源参数。下表为 100 个种子（500 至 599）按**当次生成的模拟目标标签**计分的平均 ACC（%），所有方法共用样本。

| 模拟情景 | 起始模型 | 仅整体调整 | 完整 V14 |
|---|---:|---:|---:|
| 分布不变 | 70.17 | 70.08 | 70.09 |
| 只有真实截距增加 1.7 | 55.99 | 75.70 | 75.72 |
| 真实条件系数改变，须重排 | 46.58 | 47.17 | 61.95 |
| 任务不变，观测整体沿类别方向移动 0.35 倍 | 70.17 | 55.04 | **55.19** |
| 任务不变，观测两通道首坐标分别移动 1 和 −0.5 | 70.17 | 70.17 | 70.15 |
| 任务不变，观测的类别语义反转 | 70.17 | 67.47 | **46.06** |

重排情景的真实系数增量为 $(0.6,-1,1.4,-0.3,0.45,0.7)$。反转情景把观测中的 $Y$ 换成 $1-Y$。模拟直接生成观测矩阵，没有训练真实 GNN。这组结果只表明程序在假设近似成立时具有重排能力，同时能在假设失效时严重退化。特别是沿类别方向的漂移会让无标签算法自信地得出错误结论。

数值核对另用种子 10 至 14，在两套真实拓扑的 24 个方向共 120 组输入上，对比下方参考实现和开发原型。逐图最大差异小于 $10^{-12}$，目标行顺序置换复原后的最大差异小于 $10^{-12}$，完整输出与仅整体调整的平均概率差也小于 $10^{-12}$。这些检查针对代码一致性，不能验证真实数据的类别测量强度。

### 3.10　一次主实验怎样裁决这套设计

**一次性保留以下输出，不再依据目标成绩搜索版本。** 全部方法共用同批图和同个源检查点。NCI1、PROTEINS 是主要数据集，Mutagenicity 同步报告。每集全 12 个迁移方向。先复现原有 0、1、2 三个外层种子，再按相同规则补 3、4 两个种子。五个种子的规则应在第一次评分前锁定。E1 与 E37 分开计费、分开报告。外部性能参照只用 DisRFM。

| 同一批次输出 | 实现 | 它排除什么解释 |
|---|---|---|
| E1、E37 | 原始预测 | 收益全部来自强主干或更多训练 |
| Source-W | 用源折外 $W_S$ 训练仅含两维的 $C=1$ 逻辑回归，直接给 $W_T$ 打分。另报它与 $p_0$ 平均概率的固定融合 | 只要把排列信息加入源预测就足够 |
| Level | 保留步骤一，$w=0$ | 只靠整体阈值变化 |
| Shape | 第一步固定 $b=0$，第二步保留，锁定 $\bar p$ | 效果必须依赖整体概率先移动 |
| Full | 两步均执行 | 预先指定的主模型 |
| Shuffle | 保留 Full 第一步的 $p_b$，第二步联合打乱 $(z_i,o_i)$ 的行，$\Phi_T,p_b$ 保持原序。固定 PCG64 种子 1402 至 1421，平均 20 次指标 | 目标批边际与噪声本身足以解释效果 |
| 普通特征替换 | 将 $A_1,A_2$ 分别替换为完整 $C,D$，重复相同源标定与目标求解，$\phi$ 不变 | 普通描述符也能提供同等测量 |
| 错域参数 | 固定同一源，在两个其他目标域各求一次参数，再迁回当前目标，平均两次指标 | 任意一批目标数据求出的方向都同样有效 |

错域参数需先从供体的 SVD 坐标还原。设供体中心为 $\mu$，$\gamma=V_{\mathrm{keep}}\operatorname{diag}(\sqrt n/s_j)w_*$，把截距还原为 $b_*-\mu^\top\gamma$。在当前目标的五维特征与源 logit 上直接应用这组系数，不在当前目标上重新拟合截距。供体的秩定义、PCA 基和类别编码必须一致，且绝不读取供体类别。未发生形状更新时 $\gamma=0$。错域比较可受供体强度影响，需与同域 Shuffle 一起解释。

**优先级一，是否有实用价值。** 每方向先做配对差，再平均种子与方向。主表只用 ACC，附 AUC、同规模桶内 AUC、平衡准确率和少数类召回。全量保留纠正数、破坏数及零更新比例。在 NCI1、PROTEINS 各自报告 Full 对 E37 的宏差、每源差和去掉最佳方向后的差。按源同步重抽外层种子给出区间，同源三个目标共享抽样。该区间只描述固定数据划分下的种子波动。若收益只在 E37 上出现，贡献范围必须限定在集成模型。

**优先级二，目标图的配对信息是否真的有用。** 如果 Full 和 Level 的 AUC、桶内 AUC 与 ACC 没有稳定差异，或 Full 不能超过 Shuffle，就放弃“目标标签混合矩改善重排”的主张。若只有 ACC 上升而 BA、桶内 AUC、少数类召回共同退化，按多数类偏置处理。若普通特征替换同样有效，停止把属性排列作为主要创新点。若大部分场景原样回退，按无有效适应计，禁止只报激活场景。

**优先级三，是否达到论文的性能目标。** 以锁定的 H、H、S 三行作为公开追赶线。若 NCI1 和 Mutagenicity 接近而 PROTEINS 仍低数个点，按数据集写出缺口。只有同协议复现后才作直接领先判断。模型已多轮使用这三个基准，即便超过所有公开点值，也仍需在未参与开发的划分或任务上用冻结规则复验，才能支持泛化主张。

**止损决策。** 如果收益全部来自 Level，当前证据只支持无标签概率校准。若重排有独立效果、P2 和迁入 P3 均提升、同域联合信息对照成立，且强于简单的 Source-W 融合，才推进图级 GDA 论文。若两者都失败，优先结束这套排列测量假设。继续加控制器、调收缩常数或挑选方向，不会补足缺失的类别信息。

### 3.11　可运行的 NumPy / SciPy 核心

以下代码用于核对第 3.3 至 3.7 节。依赖 NumPy 与 SciPy。传入不带自环的无向邻接、按固定字典构造的节点矩阵、上文定义的 $C,D,m$ 及现有源模型输出。`a_s` 和 `a_t` 的形状为图数 × 2 × 上三角长度。`y` 必须是一维浮点 0/1 源标签，`p0` 是一维目标正类概率。代码不包含训练 GNN、读取图标签、盲态封存或正式评分。

调用顺序为每图运行 `layout` 后堆叠，再运行 `ps, pt = features(cs, ct, ds, dt, ms, mt)`、`ws, wt = measure(ps, pt, a_s, a_t, y)`、`q = adapt(ps, pt, ws, wt, y, p0)`。加 `level_only=True` 可取仅整体调整的结果。

<details>
<summary>展开参考实现</summary>


```python
"""NumPy/SciPy reference for binary, transductive GraphCPF V14."""
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit, logit
from scipy.stats import rankdata


def layout(adjacency, attributes):
    """Unweighted distances on a symmetric adjacency. No graph labels."""
    x = np.asarray(attributes, dtype=float)
    n, p = x.shape
    if n < 2:
        return np.zeros((2, p * (p + 1) // 2))
    i, j = np.triu_indices(n, 1)
    dist = shortest_path(csr_matrix(adjacency), directed=False, unweighted=True)
    r = (rankdata(dist[i, j], method="average") - .5) / len(i)
    out = []
    for v in [1 - 2*r, 6*r*(1-r) - 1]:
        h = np.zeros((n, n))
        h[i, j] = h[j, i] = v - v.mean()
        out.append((x.T @ (h @ x))[np.triu_indices(p)] / (n * (n - 1)))
    return np.stack(out)


def features(cs, ct, ds, dt, ms, mt):
    """C, D and undirected edge counts. Use the same column dictionary."""
    def project(a, b):
        center = a.mean(axis=0)
        _, s, v = np.linalg.svd(a - center, full_matrices=False)
        scale = np.maximum(s[:2] / np.sqrt(len(a)), .05)
        return [np.clip((x-center) @ v[:2].T / scale, -2.5, 2.5)
                for x in (a, b)]

    pc, pd = project(cs, ct), project(ds, dt)
    return [np.column_stack((np.ones(len(m)),
                             2*(rankdata(m, method="average")-.5)/len(m)-1,
                             pc[j], pd[j])) for j, m in enumerate([ms, mt])]


def pinv(x):
    return np.linalg.pinv(x, rcond=1e-9)


def measure(ps, pt, a_s, a_t, y):
    """Rows in ps and a_s share one fixed order. Fold IDs have no task meaning."""
    ws, wt = np.zeros((len(ps), 2)), np.zeros((len(pt), 2))
    fold = np.random.default_rng(1401).permutation(np.arange(len(y)) % 4)
    for part in range(4):
        fit, hold = fold != part, fold == part
        f = ps[fit]
        u = y[fit] - f @ (pinv(f) @ y[fit])
        for j in range(2):
            a = a_s[fit, j]
            h = a - f @ (pinv(f) @ a)
            lam = np.sum(h*h) / len(h)
            if lam < 1e-12:
                continue
            if h.shape[1] < len(h):
                w = np.linalg.solve(h.T@h + lam*np.eye(h.shape[1]), h.T@u)
            else:
                w = h.T @ np.linalg.solve(h@h.T + lam*np.eye(len(h)), u)
            norm = np.sqrt(np.mean((h@w)**2))
            if norm <= 1e-8:
                continue
            w, mu = w/norm, a.mean(0)
            ws[hold, j] = (a_s[hold, j] - mu) @ w
            wt[:, j] += (a_t[:, j] - mu) @ w / 4
    return ws, wt


def adapt(ps, pt, ws, wt, y, p0, level_only=False):
    """Consumes source labels y, target probabilities p0 and observable views."""
    n = len(pt)
    y = np.asarray(y, float)
    p0 = np.asarray(p0, float)
    if n < 2 or len(np.unique(y)) < 2:
        return p0.copy()
    ny_vec = y - ps @ (pinv(ps) @ y)
    ny = ny_vec @ ny_vec
    if ny < 1e-8:
        return p0.copy()
    d = ny_vec @ ws / ny
    B = pinv(ps) @ (ws - y[:, None]*d)
    e = ws - ps@B - y[:, None]*d
    cov = e.T@e / len(e)
    L = np.linalg.cholesky(.8*cov + (.1*np.trace(cov)+1e-6)*np.eye(2))
    a = np.linalg.solve(L, d)
    k = np.linalg.norm(a)
    if k < 1e-6:
        return p0.copy()
    strength = ny*np.linalg.norm(np.linalg.solve(L, np.maximum(d, 0)))**2
    alpha = (strength/(strength+4))**2
    if alpha == 0:
        return p0.copy()
    zt = np.linalg.solve(L, (wt-pt@B).T).T
    z = zt @ (a/k)
    o = zt @ np.array([-a[1], a[0]]) / k
    design = np.column_stack([ps, y])
    G = pinv(design.T@design)
    ell = logit(np.clip(p0, 1e-6, 1-1e-6))
    p = expit(ell)

    def evidence(x, q):
        u = x * (z-k*q)[:, None]
        g = u.mean(0)
        u = u-g
        K = x.T @ np.column_stack((pt, q)) / n
        h = x.T @ o / n
        V = u.T@u/(n*(n-1)) + K@G@K.T + np.outer(h,h) + 1e-9*np.eye(len(g))
        strength_t = g @ np.linalg.solve(V, g)
        return max(0., 1-2*len(g)/max(strength_t, 1e-12))*g/k

    def intercept(base, desired):
        return brentq(lambda b: expit(base+b).mean()-desired, -80., 80.)

    inc = evidence(np.ones((n, 1)), p)[0]
    target = np.clip(p.mean()+inc, expit(ell-2).mean(), expit(ell+2).mean())
    b = alpha*intercept(ell, target) if inc != 0 else 0.
    pb = expit(ell+b)
    base = pb if b != 0 else p0.copy()
    if level_only:
        return base
    F = pt[:, 1:] - pt[:, 1:].mean(0)
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    X = U[:, s >= .2*np.sqrt(n)] * np.sqrt(n)
    if X.shape[1] == 0:
        return base
    inc_x = evidence(X, pb)
    if not np.any(inc_x):
        return base
    X1 = np.column_stack([np.ones(n), X])
    M = X1.T @ pb/n + np.r_[0., inc_x]
    ridge = np.r_[0., np.full(len(inc_x), .03)]

    def objective(t):
        v = ell + X1@t
        loss = np.logaddexp(0., v).mean()-t@M+.5*t@(ridge*t)
        grad = X1.T@expit(v)/n-M+ridge*t
        return loss, grad

    def hessian(t):
        q = expit(ell+X1@t)
        return (X1.T*(q*(1-q)))@X1/n+np.diag(ridge)

    res = minimize(objective, np.r_[b, np.zeros(X.shape[1])], jac=True,
                   hess=hessian, method="trust-exact",
                   options={"gtol":1e-10, "maxiter":100})
    if (not np.isfinite(res.x).all() or not np.isfinite(res.jac).all()
            or np.max(np.abs(res.jac)) > 1e-6):
        raise ArithmeticError("target moment solve did not converge")
    w = res.x[1:]
    w = alpha*w / max(1., np.linalg.norm(w)/1.5)
    new = ell + X@w
    return expit(new+intercept(new, pb.mean()))
```

</details>


<details>
<summary>展开第 3.9 节六种完全合成情景的复现代码</summary>

将下列代码接在上一个代码块之后运行。六行顺序同上表，三列依次为起始模型、仅整体调整、完整 V14。这里的 truth 只用于人工生成观测与最后评分，适配函数没有这个输入。

```python
def simulation(seed, n=280):
    rng = np.random.default_rng(seed)
    def basis():
        return np.c_[np.ones(n), np.clip(rng.normal(size=(n, 5)), -2.5, 2.5)]
    s, t = basis(), basis()
    b = np.array([-.4, .65, -.45, .8, 0., 0.])
    y = (rng.random(n) < expit(s@b)).astype(float)
    B = rng.normal(0, .22, size=(6, 2, 8))
    d = np.zeros((2, 8))
    d[:, 0] = [1.4, 1.]
    def observe(f, label):
        return (np.einsum("np,pjk->njk", f, B) + label[:, None, None]*d
                + rng.normal(size=(n, 2, 8)))
    a_s = observe(s, y)
    uniforms = rng.random(n)
    p0 = expit(t@b)
    rows = []
    for case in range(6):
        b_t = b.copy()
        if case == 1:
            b_t[0] += 1.7
        if case == 2:
            b_t += [.6, -1., 1.4, -.3, .45, .7]
        truth = (uniforms < expit(t@b_t)).astype(float)
        a_t = observe(t, 1.-truth if case == 5 else truth)
        if case == 3:
            a_t += .35*d
        if case == 4:
            a_t[:, :, 0] += [1., -.5]
        ws, wt = measure(s, t, a_s, a_t, y)
        level = adapt(s, t, ws, wt, y, p0, level_only=True)
        full = adapt(s, t, ws, wt, y, p0)
        rows.append([100*np.mean((p >= .5) == truth) for p in (p0, level, full)])
    return np.array(rows)


if __name__ == "__main__":
    scores = np.mean([simulation(seed) for seed in range(500, 600)], axis=0)
    print(np.round(scores, 2))
```

</details>
