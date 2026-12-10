# GraphCPF v3：以源条件预测为参照的图级增量适配

> 版本日期：2026-12-11。状态：基于 V2、noedge 与 scale-tune 结果提出的算法设计，尚未运行 V3。
>
> 本文仅包含 Research Question、Motivation 与算法设计。沿用已经准备好的 source/target，使用全部源标签和全部目标图输入，不新增验证集，不要求重新划域，不展开理论证明。
>
> 本版保留 64 维 noedge 条件模型。核心改动是：固定完整源条件分类器，用适配前后条件预测的差值构造图级增量；新的读出权重只作用于这个增量。新增一个分数变化软约束，总计两项辅助损失。

## 1. Research Question

### 1.1 主研究问题

**在图规模和连接分布变化时，如何把无标签目标图揭示的局部条件变化转化为图级判别增量，同时保留源监督已经学到的有效判别关系？**

英文工作表述：

> How can local conditional changes learned from unlabeled target graphs improve graph-level predictions while retaining the discriminative relations learned from labeled source graphs?

这里的“条件变化”指：对同一张图、同一个节点和同一个中心不可见上下文，适配后的条件预测与冻结源条件预测之间的差异。它不等同于目标类别标签，也不预先被解释为纯粹的领域差异。

本版关注三项相互衔接的操作：

1. 在同一冻结 GNN 坐标下，比较适配前后的局部条件预测。
2. 保留节点与上下文的真实对应关系，将预测变化汇聚为图级统计。
3. 让源标签学习如何使用这些变化，但不让读出权重的更新直接覆盖整个源关系得分。

### 1.2 两个具体方法问题

**RQ-A：怎样保留已有源判别能力，同时允许目标条件信息改变预测？**

保留完整源条件分类器作为固定参考。适配分支只表达相对该参考的条件变化，初始预测与源参考完全一致。源参考不仅包含 Mean 头，也包含已经有效的条件关系读出。

**RQ-B：怎样允许读出继续学习，又限制其更新作用于哪些信息？**

读出更新只乘以条件关系差值。当条件预测没有变化时，仅改变增量读出权重不能改变原有预测。目标输入引起的变化仍可包含方差平行分量，不对其做硬正交投影。

### 1.3 任务范围与工作前提

本版仍是单源、无监督目标域的 graph-level GDA。当前完整实现针对二分类图任务。

- 源图提供类别监督。
- 目标图提供完整图输入、节点条件恢复监督和分数变化约束，不提供类别标签。
- 冻结源 GNN 在目标图上保留一定任务信息，是使用源参考的前提。
- 源标签对条件变化的使用方式应具有一定可迁移性；任意类别规则变化不在本方法能够无条件解决的范围内。

本研究不假设“恢复更准确就必然分类更准确”，也不假设方差平行或正交方向天然对应领域信息与任务信息。

## 2. Motivation

### 2.1 已有结果支持保留条件模型，但要求重新组织读出

以下结果均来自 Mutagenicity Edge Shift 的 12 个有向任务、3 个种子。B 表示纯源条件训练，C 表示将第二路条件样本替换为目标图。

| 已有观察 | 实验结果 | 对 V3 的设计含义 |
|---|---|---|
| noedge 优于额外原语边路由 | 上轮目标模型 ACC/AUC 在 11/12 方向更好 | 保留 GINE 结构上下文，默认移除额外原语路由 |
| 最强整体配置仍为 64 维锁参 | C：73.516% ACC、79.684% AUC；纯源 B：73.290% ACC | 保留该宽度和源条件读出配方，不重做已有效的源模型 |
| 目标信息已经具有判别作用 | 128 维锁参 C−B：ACC +0.364 pp、AUC +0.118 pp、NLL −0.00815；ACC 8 胜、2 平、2 负 | 继续利用目标条件信息，不把这条路线判为无效 |
| 目标作用已经扩展到两个主要 M3 方向之外 | 128 维锁参其余十方向 ACC +0.169 pp、NLL −0.00767 | 不将“目标只对两个方向有用”作为方法的固有限制 |
| 恢复权重与判别表现存在取舍 | 64 维将 λ 从 0.5 降到 0.1，C 的 ACC +0.564 pp，NLL +0.02255；其中 B 的 ACC 已提高 0.472 pp | 恢复作为辅助任务，不能把恢复精度当作最终任务质量 |
| 读出权重交换具有配置依赖 | 64 维锁参使用源权重读取适配表示为 73.603%，完整 C 为 73.516%；128 维对应交换低于完整 C | 约束权重更新作用的位置，不一律冻结全部关系读出 |
| 删除方差平行项会明显掉分 | 64/128 维锁参仅正交读出 ACC 为 71.591%/69.050%，完整 C 为 73.516%/72.804% | 保留完整源关系，并允许适配增量保留有用的平行变化 |

上述数值是历史结果，不是 V3 的预测成绩。十方向结果是既有数据的事后分层；置信区间条件于当前划分与源检查点种子。

证据：

- [V2 主实验与分析](https://github.com/chx739/TQG-GDA/blob/3d68225e4ad999ff61f5b57bac501d827a1d3fbe/experiments/GraphCPF-v2/reports/ANALYSIS.md)
- [noedge 对照与诊断](https://github.com/chx739/TQG-GDA/blob/3d68225e4ad999ff61f5b57bac501d827a1d3fbe/experiments/GraphCPF-v2-noedge/reports/ANALYSIS.md)
- [scale-tune 完整分析](https://github.com/chx739/TQG-GDA/blob/3d68225e4ad999ff61f5b57bac501d827a1d3fbe/experiments/GraphCPF-v2-scale-tune/reports/ANALYSIS.md)

### 2.2 需要改变的是读出更新直接作用于整套源关系的路径

设源条件模型的关系向量、关系权重和分类分数分别为 $r_S(G)$、$w_S$ 和

$$
m_S(G)=m_\mu(G)+w_S^\top r_S(G),
$$

其中 $m_\mu(G)$ 是冻结的源 Mean 分类分数。

若直接继续更新 V2，令适配后的关系向量为 $r_\psi(G)=r_S(G)+\Delta r_\psi(G)$，关系权重为 $w_S+u$，则分数变化为

$$
\begin{aligned}
m_{\mathrm{direct}}(G)-m_S(G)
={}&w_S^\top\Delta r_\psi(G)\\
&+u^\top r_S(G)\\
&+u^\top\Delta r_\psi(G).
\end{aligned}
$$

三项分别对应：

1. 沿用源读出，使用条件关系变化；
2. 直接重新调整已有源关系的用途；
3. 学习如何使用条件关系变化。

V3 保留第一项和第三项，移除第二项的直接路径：

$$
\boxed{
m_{\psi,u}(G)
=m_S(G)+(w_S+u)^\top\Delta r_\psi(G).
}
$$

这允许读出继续学习，同时规定其更新只能通过条件关系变化进入最终分数。它不需要假设所有读出更新都有害。

64 维交换结果为这一约束提供了动机；128 维结果提示我们必须保留可学习的 $u$。这是一项尚待验证的结构归纳偏置，不是已经由终点交换证明有效的新训练结果。

### 2.3 比较条件变化，保留完整图中的方差信息

现有关系读出是逐坐标图内共变：

$$
r_\psi(G)=\mathcal C_G(x,p_\psi),
$$

其中 $x$ 是完整节点表示，$p_\psi$ 是由中心不可见上下文得到的条件预测，$\mathcal C_G$ 在第 3.3 节定义。

令恢复误差为 $e_\psi=x-p_\psi$，则

$$
r_\psi(G)
=\operatorname{Var}_G(x)-\mathcal C_G(x,e_\psi).
$$

所以恢复趋于完美时，该读出趋近普通节点方差。V3 使用同一张图上的条件差值：

$$
\Delta r_\psi(G)
=r_\psi(G)-r_S(G)
=\mathcal C_G(x,p_\psi-p_S).
$$

其中共有的显式方差项相消，而固定源分数 $m_S(G)$ 中的方差及其他关系证据仍然保留。

这一相消是同一图上的代数关系，不是几何投影。$\Delta r_\psi(G)$ 仍然可以与方差向量平行，也不因此成为纯粹的任务信息或领域不变信息。

### 2.4 在分数变化上约束幅度，而不是再次缩小整个源读出

scale-tune 表明，较弱的恢复约束有利于部分分类表现，但可能增加 NLL；关系头的参数收缩可以改善部分 NLL，却未形成统一的分类收益。

因此 V3 增加一个直接作用于“相对源参考的分数变化”的软约束。它控制适配预测器引起的改动，不重新惩罚完整源关系分数。

增量读出权重仍由源类别标签训练。该幅度约束中的读出向量停止梯度，避免无标签惩罚通过把读出压向零来消掉目标信号。具体规则见第 3.8 节。

### 2.5 方法贡献应落在实际运算与监督职责上

残差域适配、冻结骨干、遮蔽恢复和源模型锚定都有已有工作。V3 不把这些单独作为创新：

- [Residual Transfer Networks，NeurIPS 2016](https://proceedings.neurips.cc/paper/2016/hash/ac627ab1ccbdb62ec96e702f07f6425b-Abstract.html) 已研究用残差关系进行分类器适配。
- [L2-SP，ICML 2018](https://proceedings.mlr.press/v80/li18a.html) 已研究以预训练模型为参照的参数正则。
- [GraphMAE](https://arxiv.org/abs/2205.10803) 已研究图上的遮蔽特征恢复。
- [TTReFT，2026](https://arxiv.org/abs/2601.21615) 已研究冻结 GNN 下的节点表示干预与遮蔽自编码适配。

本版的具体贡献候选是：**在同一图、同一冻结坐标和同一源条件参考上构造局部预测差分；通过图内共变形成判别增量；将读出更新限制为只作用于该增量，并让目标约束与源类别监督承担不同职责。**

GraphCPF 保留为项目版本名，本版不再依赖原语路由。源分类损失继续按图等权，方法改变的是表示如何进入预测，没有引入目标诱导的源样本风险权重。

## 3. 算法设计

### 3.1 输入、输出与符号

给定已经处理好的源域与目标域：

$$
\mathcal S=\{(G_i^S,y_i^S)\}_{i=1}^{N_S},
\qquad
\mathcal T=\{G_j^T\}_{j=1}^{N_T},
\qquad
y_i^S\in\{0,1\}.
$$

一张图写为 $G=(V_G,E_G,X_G,B_G)$，分别表示节点、真实边、节点属性和边属性。默认每张图至少包含一个节点。算法输出目标图的分类分数 $m_{\psi,u}(G)$ 和阳性概率 $\sigma(m_{\psi,u}(G))$。

| 符号 | 定义 |
|---|---|
| $N_S,N_T$ | 源图、目标图数量 |
| $n_G=|V_G|$ | 图中节点总数 |
| $V_G^+=\{v:\deg_G(v)>0\}$，$k_G=|V_G^+|$ | 有邻域上下文的有效中心及数量 |
| $F_0$ | 冻结的源 GINE，默认两层、隐藏维度 $d=64$ |
| $q_v$ | 源 GINE 节点输入编码器的输出 |
| $\bar q_S$ | 按图等权计算的源输入编码均值，用作中心遮蔽值 |
| $h_v,h_v^-$ | 完整图表示、仅遮蔽中心 $v$ 后该中心的表示 |
| $\mu_S,s_S$ | 源完整节点表示的固定均值与标量尺度 |
| $x_v,z_v$ | 标准化完整表示、标准化单中心条件上下文 |
| $m_\mu(G)=w_\mu^\top\bar h_G+b_\mu$ | 冻结源 Mean 分类分数 |
| $p_S(z)=z+f_{\psi_S}(z)$ | 冻结源条件预测器 |
| $r_S(G)$，$w_S$ | 源条件关系向量及其分类权重，均在源阶段确定 |
| $m_S(G)$ | 冻结的完整源条件分类分数 |
| $p_\psi(z)=z+f_\psi(z)$ | 从源预测器克隆、可训练的条件预测器 |
| $\delta p_v$ | 同一上下文上的预测差值 $p_\psi(z_v)-p_S(z_v)$ |
| $d_\psi(G)$ | 图级条件变化向量，也记作 $\Delta r_\psi(G)$ |
| $u\in\mathbb R^d$ | 可训练的增量读出参数，初始为零 |
| $a=w_S+u$ | 当前条件变化读出向量 |
| $\Delta m_{\psi,u}(G)=a^\top d_\psi(G)$ | 相对源参考的分数增量 |
| $\operatorname{sg}(\cdot)$ | 前向值不变、反向梯度为零的操作 |
| $\lambda,\rho$ | 条件恢复、分数变化约束的固定权重 |
| $\mathcal D$ | 适配阶段第二池；正式 C 模型取 $\mathcal T$，纯源 B 对照取独立源采样流 |

### 3.2 固定图坐标与精确单中心上下文

#### 3.2.1 沿用源主干与源 Mean 头

使用既有两层 GINE(64)、逐节点 LayerNorm 的源检查点，进入本方法后保持冻结。若从头准备源主干，沿用现有 200 epochs 源监督训练配方，使用固定末轮，不按目标成绩选择模型。

原始完整节点表示为

$$
h_v=F_0(G)_v,
\qquad
\bar h_G=\frac1{n_G}\sum_{v\in V_G}h_v.
$$

源 Mean 头在原始 $\bar h_G$ 上拟合。其目标函数为

$$
\min_{w_\mu,b_\mu}
\sum_{(G,y)\in\mathcal S}
\ell_{\mathrm{BCE}}(w_\mu^\top\bar h_G+b_\mu,y)
+\frac12\|w_\mu\|_2^2.
$$

这对应现有 $C=1$、自由截距的 logistic regression。沿用 L-BFGS、最多 1000 次迭代；已有完全匹配资产可直接复用。之后冻结 $w_\mu,b_\mu$。

#### 3.2.2 源统计与遮蔽值

仅从当前源域计算：

$$
\bar q_S
=\frac1{N_S}\sum_{G\in\mathcal S}
\frac1{n_G}\sum_{v\in V_G}q_v,
$$

$$
\mu_S
=\frac1{N_S}\sum_{G\in\mathcal S}
\frac1{n_G}\sum_{v\in V_G}h_v,
$$

$$
s_S
=\max\left\{10^{-6},
\sqrt{\frac1{N_S}\sum_{G\in\mathcal S}
\frac1{n_Gd}\sum_{v\in V_G}\|h_v-\mu_S\|_2^2}
\right\}.
$$

按图等权，避免大图仅因节点更多而支配全局坐标。目标图不重新估计这些统计。

#### 3.2.3 条件上下文的精确定义

对于每个有效中心 $v$，构造一个概念上的输入视图：仅把节点输入编码 $q_v$ 替换为 $\bar q_S$，保持其他节点、原始边与边属性不变。冻结运行 $F_0$，取中心 $v$ 的最终表示为 $h_v^-$。

不同中心对应不同的单中心视图。当前两层、逐节点归一化的 GINE 可直接复用已有精确 cavity 缓存算法；其结果应与上述定义一致。更改主干后，必须重新保证这一等价关系。

定义

$$
x_v=\frac{h_v-\mu_S}{s_S},
\qquad
z_v=\frac{h_v^--\mu_S}{s_S}.
$$

两个表示使用同一组源统计。训练与推断都使用 $z_v$ 作为条件预测器输入。

条件视图仅用于计算同一原图的内部表示；分类标签仍对应原始完整图。该定义不要求把遮蔽视图当作一个标签不变的增强样本。

实现继承：[精确图上下文与源缓存](https://github.com/chx739/TQG-GDA/blob/3d68225e4ad999ff61f5b57bac501d827a1d3fbe/experiments/GraphCPF-v2-noedge/src/graphcpf_context.py)。

### 3.3 图内共变算子与条件恢复损失

对有效中心上的两个 $d$ 维量 $b_v,c_v$，当 $k_G\ge2$ 时，定义

$$
\bar b_G=\frac1{k_G}\sum_{v\in V_G^+}b_v,
\qquad
\bar c_G=\frac1{k_G}\sum_{v\in V_G^+}c_v,
$$

$$
\mathcal C_G(b,c)
=\frac1{k_G}\sum_{v\in V_G^+}
(b_v-\bar b_G)\odot(c_v-\bar c_G).
$$

$\odot$ 是逐坐标乘法。$k_G<2$ 时规定 $\mathcal C_G(b,c)=0$。

给定条件预测器 $p$，对 $k_G>0$ 的图定义

$$
\ell_{\mathrm{cond}}(G;p)
=\frac1{k_Gd}
\sum_{v\in V_G^+}
\|p(z_v)-x_v\|_2^2.
$$

条件损失先对图内有效节点与坐标平均，再对有效图平均。$k_G=0$ 的图不参与条件损失；某个批次没有有效图时，该批次条件损失记为零。分类和分数变化约束仍按全部图平均。

对单个有效中心，关系向量为零，但条件恢复损失仍可计算。图级 Mean 路径始终使用原图的全部节点。

### 3.4 阶段 S：建立完整源条件参考

#### 3.4.1 条件预测器

沿用无偏置两层 MLP：

$$
f_{\psi_S}(z)
=W_{2,S}\operatorname{GELU}(W_{1,S}z),
$$

$$
p_S(z)=z+f_{\psi_S}(z),
$$

其中 $W_{1,S}\in\mathbb R^{112\times64}$，$W_{2,S}\in\mathbb R^{64\times112}$。

源关系向量和源参考分数为

$$
r_S(G)=\mathcal C_G(x,p_S),
$$

$$
m_S(G)=m_\mu(G)+w_S^\top r_S(G).
$$

这里的 $m_S(G)$ 在目标图上也要按同一张目标图计算，并非一个源域常数。它保留原图自身的 Mean、方差及条件关系证据。

#### 3.4.2 源训练

以两条独立源采样流 $\mathcal S_1,\mathcal S_2$ 训练：

$$
\mathcal L_{\mathrm{source}}
=
\mathbb E_{(G,y)\sim\mathcal S_1}
\ell_{\mathrm{BCE}}(m_S(G),y)
+
\frac{\lambda}{2}
\left[
\mathbb E_{\mathcal S_1}\ell_{\mathrm{cond}}(G;p_S)
+
\mathbb E_{\mathcal S_2}\ell_{\mathrm{cond}}(G;p_S)
\right].
$$

两条源流只改变采样，所有源图与源标签均可使用，不划出验证集。条件项的期望等价于 $\lambda$ 倍源条件损失。

训练前令 $W_{2,S}=0$、$w_S=0$，按既有规则初始化 $W_{1,S}$。固定 $\lambda=0.1$，100 epochs，末轮作为参考。GINE、Mean 头、源统计在此阶段已经固定。

源参考只以“当前 source 与随机种子”为键建立，同一 source 面向不同 target 时使用同一个参考。源阶段步数只由源图数和固定训练规则决定。

已有 source-only B 资产在源数据、配方、坐标、初始化和采样规则一致时可以复用。若旧资产按 transfer 分别训练且不一致，应按上述源规则建立一次规范参考；不根据目标评分选择某个 B，也不使用目标适配后的 C 作为源参考。

### 3.5 阶段 A：克隆条件预测器，构造相对源参考的变化

冻结 $F_0,m_\mu,\mu_S,s_S,\bar q_S,\psi_S,w_S$。克隆条件预测器：

$$
\psi_0=\psi_S,
\qquad
p_\psi(z)=z+f_\psi(z).
$$

适配器仍为同样的 $64\to112\to64$ MLP。克隆后保留源训练所得全部权重，不将克隆模型的末层再次清零。显式恢复克隆模块的可训练状态；冻结源模块与克隆模块不共享参数存储。

在每个相同上下文 $z_v$ 上定义

$$
\delta p_v
=p_\psi(z_v)-p_S(z_v)
=f_\psi(z_v)-f_{\psi_S}(z_v).
$$

图级条件变化为

$$
\boxed{
d_\psi(G)=\mathcal C_G(x,\delta p).
}
$$

因两次计算共享完整图表示、有效中心和中心化规则，有

$$
d_\psi(G)
=r_\psi(G)-r_S(G).
$$

实现时先相减两个 MLP 残差输出，再做图内共变。这样共同的 $z_v$ 跳连直接相消，也避免先计算两个较大的图级向量再相减。

所有源参考输出均停止梯度。$d_\psi$ 不再单独做单位范数化、方差投影或按目标统计重新标准化，以保持相同参照下差值的含义。

### 3.6 增量分类读出

引入可训练向量 $u\in\mathbb R^{64}$：

$$
u_0=0,
\qquad
a=w_S+u.
$$

最终预测为

$$
\Delta m_{\psi,u}(G)=a^\top d_\psi(G),
$$

$$
\boxed{
m_{\psi,u}(G)
=m_S(G)+\Delta m_{\psi,u}(G).
}
$$

不新增自由截距。原源 Mean 截距完整保留；增量只有在条件预测发生变化时才可能非零。

初始化 $\psi=\psi_S,u=0$ 时，对每张图都有 $d_\psi=0$，预测等于 $m_S$。更一般地，只要 $p_\psi=p_S$，无论 $u$ 为何，预测仍等于 $m_S$。

初始化时，$u$ 的分类梯度为零；预测器仍通过源分类中的 $w_S$ 和条件恢复项接收更新。因此这不是死分支。随着预测器产生非零条件变化，源类别监督开始学习 $u$。零初始化的是 $u$，不是整个 $a$。

若始终固定 $u=0$，模型会退化为

$$
m_{\psi,0}(G)=m_\mu(G)+w_S^\top r_\psi(G).
$$

主模型允许 $u$ 学习，保留对条件变化重新读出的能力。

### 3.7 主损失与辅助损失一：源分类和条件恢复

源分类损失：

$$
\mathcal L_{\mathrm{cls}}
=
\mathbb E_{(G,y)\sim\mathcal S}
\ell_{\mathrm{BCE}}\big(m_{\psi,u}(G),y\big).
$$

使用稳定的 BCEWithLogits。该项同时更新 $\psi$ 和 $u$。

设阶段 A 的第二池为 $\mathcal D$，定义

$$
\mathcal L_{\mathrm{cond}}^{S,D}
=
\frac12
\left[
\mathbb E_{G\sim\mathcal S}
\ell_{\mathrm{cond}}(G;p_\psi)
+
\mathbb E_{G\sim\mathcal D}
\ell_{\mathrm{cond}}(G;p_\psi)
\right].
$$

正式适配时 $\mathcal D=\mathcal T$。恢复监督始终是完整、冻结的节点表示 $x_v$；恢复预测始终是完整的 $p_\psi(z_v)=z_v+f_\psi(z_v)$，而非单独将差值 $\delta p_v$ 当作恢复结果。

该项只更新 $\psi$。源域和第二池各自按图平均后等权组合，不按两池图数比例或总节点数混合。

### 3.8 辅助损失二：限制预测器引起的分数变化

定义仅在本约束中使用的固定读出副本：

$$
\tilde a=\operatorname{sg}(w_S+u).
$$

分数变化软约束为

$$
\boxed{
\mathcal L_{\mathrm{step}}^{S,D}
=
\frac14
\left[
\mathbb E_{G\sim\mathcal S}
\big(\tilde a^\top d_\psi(G)\big)^2
+
\mathbb E_{G\sim\mathcal D}
\big(\tilde a^\top d_\psi(G)\big)^2
\right].
}
$$

系数 $1/4$ 对应两个域等权平均后的二次代价 $z^2/2$。

这一项在所有图上计算，允许最终分类跨过原决策边界；它不是类别一致性的硬条件，也没有生成目标伪标签。

**停止梯度只作用于本项中的当前读出 $a$，不作用于 $d_\psi$，也不作用于源分类损失中的 $a$。**

这样规定的理由是：若源图上的条件差值很小而目标图上的差值较大，源标签对 $u$ 的监督较弱。让目标二次惩罚直接训练 $a$，可能通过把读出压向零来消掉整个适配分支。采用 $\operatorname{sg}(a)$ 后，该约束只限制预测器产生的分数变化，读出的任务方向仍由源标签学习。

这是一项软惩罚，不提供分数改变量的硬上界，也不保证目标准确率或校准改善。它不约束 $u$ 的范数；模型仍可能在目标域发生负迁移。

### 3.9 完整训练规则与信息流

阶段 A 使用

$$
\boxed{
\mathcal L
=\mathcal L_{\mathrm{cls}}
+\lambda\mathcal L_{\mathrm{cond}}^{S,D}
+\rho\mathcal L_{\mathrm{step}}^{S,D}.
}
$$

默认固定

$$
\lambda=0.1,
\qquad
\rho=0.1.
$$

$\lambda=0.1$ 沿用已有开发结果；$\rho=0.1$ 是本版尚未验证的初始设计选择。两者不是零超参数，也不声称是新任务上的最优值。本版不再使用四域标签汇总进行全局 CV。

包含停止梯度后，实际更新职责为：

| 参数或资产 | 源分类 | 条件恢复 | 分数变化约束 |
|---|---:|---:|---:|
| 可训练预测器 $\psi$ | 更新 | 更新 | 更新 |
| 增量读出 $u$ | 更新 | 无路径 | 停止梯度 |
| 源预测器 $\psi_S$、源权重 $w_S$ | 冻结 | 冻结 | 冻结 |
| GINE、Mean 头、源统计 | 冻结 | 冻结 | 冻结 |

一次反向传播即可实现这套分参数更新规则。停止梯度用于规定监督职责，不涉及梯度夹角、投影、旋转或梯度方向估计。

由于分数约束对 $a$ 停止梯度，上式应按计算图理解，不能在实现中把它替换为对所有变量都求导的普通二次目标。

目标图通过条件恢复和分数变化约束更新 $\psi$；$\psi$ 的变化随后影响源分类中 $u$ 的学习。目标标签不进入这条路径。

### 3.10 固定训练配方

| 项目 | 阶段 S：源参考 | 阶段 A：条件变化适配 |
|---|---|---|
| 主干 | 已有两层 GINE(64)，冻结 | 同一个主干，冻结 |
| 条件 MLP | $64\to112\to64$，无偏置，GELU | 克隆源 MLP，相同结构 |
| 分类读出 | 训练 $w_S$；Mean 头固定 | 训练 $u$；$w_S$ 作为固定 buffer |
| 初始化 | $W_{2,S}=0,w_S=0$ | $\psi=\psi_S,u=0$ |
| epochs | 100 | 100 |
| 图 batch size | 64 | 每池最多 64 |
| 优化器 | AdamW | 新建 AdamW，重置动量状态 |
| 学习率 | $10^{-3}$ 余弦下降到 $10^{-5}$ | 相同规则 |
| MLP weight decay | $10^{-4}$ | $10^{-4}$ |
| 分类向量 weight decay | $w_S$ 为 0 | $u$ 为 0 |
| 条件损失权重 | $\lambda=0.1$ | $\lambda=0.1$ |
| 分数变化约束 | 无 | $\rho=0.1$ |
| checkpoint | 固定末轮 | 固定末轮 |

这些默认值固定用于首版实现。全部源图和全部目标图参与适配，不新增验证集或早停。

阶段 S 每轮步数为 $\lceil N_S/64\rceil$；两条源流独立打乱，第二流按第一流所需数量循环取样。

阶段 A 每轮步数为

$$
J=\max\{\lceil N_S/64\rceil,\lceil N_T/64\rceil\}.
$$

源流、目标流分别独立打乱；较短流耗尽后重新打乱并循环，保证两池全部图参与。每步两池先分别平均，再按第 3.7–3.8 节组合。学习率按总更新步数推进。

对于节点规模远大的图，可用梯度累积维持相同的图级损失定义；不要因节点更多而增加该图在目标函数中的权重。

### 3.11 训练伪代码

下列伪代码省略缓存读取与已有图批处理实现。graph_cov 和 graph_mse 分别采用第 3.3 节的有效中心规则，graph_mean 对全部图等权平均。

~~~python
# 阶段 S 结束后：
# backbone, mean_head, source_coordinates 已冻结
# source_conditioner 只含 p_S 的条件 MLP 与固定跳连，不含关系头
# source_relation_weight = w_S
# 每图缓存 x, z, frozen_source_residual, frozen_source_margin

predictor = deepcopy(source_conditioner)
predictor.requires_grad_(True)  # deepcopy 会继承源模块的冻结状态
predictor.train()
u = Parameter(zeros_like(source_relation_weight))

optimizer = AdamW([
    {"params": predictor.parameters(), "weight_decay": 1e-4},
    {"params": [u], "weight_decay": 0.0},
], lr=1e-3)

for source_batch, second_batch, lr in fixed_schedule:
    set_learning_rate(optimizer, lr)
    a = source_relation_weight + u

    def branch(batch):
        residual = predictor.residual_mlp(batch.z)
        predicted = batch.z + residual
        delta_p = residual - batch.frozen_source_residual
        d = graph_cov(
            batch.x, delta_p, batch.graph_index,
            num_graphs=batch.num_graphs,  # 无有效中心的图也保留零向量
        )
        cond = graph_mse(predicted, batch.x, batch.graph_index)
        return d, cond

    d_s, cond_s = branch(source_batch)
    d_d, cond_d = branch(second_batch)

    logits_s = source_batch.frozen_source_margin + d_s @ a
    loss_cls = BCEWithLogits(logits_s, source_batch.labels)
    loss_cond = 0.5 * (cond_s + cond_d)

    a_step = a.detach()
    loss_step = 0.25 * (
        graph_mean((d_s @ a_step).square())
        + graph_mean((d_d @ a_step).square())
    )

    loss = loss_cls + 0.1 * loss_cond + 0.1 * loss_step
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
~~~

这里第二池只提供图输入；纯源对照也不为第二条源流额外加入分类损失。若复用旧 Adapter 类，应移除或冻结其不再使用的自由关系头，避免同时训练旧 $w_R$ 与新 $u$。

### 3.12 推断与缓存

对目标图 $G$：

1. 通过同一冻结主干、同一源统计获得完整表示 $x$ 和单中心上下文 $z$。
2. 计算冻结源残差 $f_{\psi_S}(z)$ 和适配残差 $f_\psi(z)$。
3. 求 $d_\psi(G)=\mathcal C_G(x,f_\psi-f_{\psi_S})$。
4. 计算同一图上的源分数 $m_S(G)$，再加 $(w_S+u)^\top d_\psi(G)$。
5. 输出 $\sigma(m_{\psi,u}(G))$；ACC 使用固定阈值 $m_{\psi,u}(G)\ge0$，AUC 使用连续分数。

对当前传导式目标池，可提前缓存：

- $x,z$ 及有效中心索引；
- 冻结源 MLP 残差；
- 完整源分数 $m_S(G)$；
- 图边界与图数量。

目标适配完成后，模型参数和源统计固定。对新到达的目标图也可执行相同前向，但本版已有证据仅来自既定目标池，不能用设计稿预先宣称新图泛化效果。

阶段 A 的可训练参数为一个现有宽度的条件 MLP 加 $u$，共 $2\times64\times112+64=14,400$ 个。源参考是额外保留的冻结资产，不增加可训练参数。缓存后，每步只需运行可训练 MLP；对未缓存的新图，需要额外运行冻结源 MLP。

### 3.13 目标净作用与同预算源对照的定义

为保持“源模型变强”与“目标输入有用”两个量的含义，定义三个模型：

| 模型 | 源参考 | 阶段 A 第二池 | 用途 |
|---|---|---|---|
| $M_{\mathrm{ref}}$ | 固定阶段 S 模型 | 不继续适配 | 保留现有源能力 |
| $B_3$ | 同一个源参考 | 独立等量源图 $\mathcal S_2$ | 额外纯源训练与新读出的参照 |
| $C_3$ | 同一个源参考 | 无标签目标图 $\mathcal T$ | 正式 GDA 模型 |

$B_3,C_3$ 共用初始化、源分类批次、第一路源条件批次、步数、学习率和超参。第二池在两个辅助损失中同时替换，并保持每步图数一致。

因此：

- $B_3-M_{\mathrm{ref}}$ 衡量继续源训练和新读出规则的作用。
- $C_3-B_3$ 衡量目标输入参与整套适配规则的净作用。
- $C_3-M_{\mathrm{ref}}$ 衡量最终总变化。

两阶段设计增加了训练过程。与 V2 比较时，需要保留从同一源参考继续训练、使用相同步数的 V2 直接读出作为计算预算参照；不能把额外训练带来的收益直接解释为差分读出的贡献。这是比较口径，不改变主模型，也不要求新增验证集。

### 3.14 信息可见性与实现边界

**当前任务的源标签**用于源 GINE、Mean 头、源条件参考，以及阶段 A 的源分类损失。

**当前任务的目标输入**用于冻结缓存、目标条件恢复和分数变化约束。目标类别标签只用于固定模型后的最终评价。

**其他域的标签与任务评分**不参与本任务的选参、轮次选择、参考模型选择或方向开关。$\lambda=0.1$ 是根据已有研发历史固定的版本配方，不能据此改写历史全域 CV 的信息可见性；新的实现不再汇总其他域标签重新选择它。新增 $\rho=0.1$ 同样作为固定设计值使用。

最后需要保持三项准确解释：

1. $d_\psi$ 是相对源参考的条件变化。继续源训练也可能产生它，因此它不是定义上已经识别出的纯目标信号。
2. 固定 $m_S$ 保留的是一条计算路径。增量仍能改变最终预测；分数约束是软惩罚，不提供零负迁移保证。
3. 当源图上的条件变化缺少类别信息时，$u$ 的监督仍然有限。源权重初始化提供可用起点，不能凭空解决无标签类别方向的不可辨识性。

这些边界不需要通过增加新的模型模块来掩盖。V3 的可检验主张应保持明确：**将可学习读出限制在相对源参考的条件变化上，能否比直接重读整个关系向量更有效地使用目标图信息。**
