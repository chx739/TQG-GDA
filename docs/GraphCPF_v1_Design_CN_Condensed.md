# GraphCPF v1：保留出现实例的图组合适配

## 1. Research Question

### 1.1 主研究问题

> **在图大小与连接组合分布发生变化时，能否用共享的源任务局部编码表示可复用类型，同时保留每个类型的真实出现实例，并利用无标签目标图训练这些实例的组合方式，从而改善图级迁移？**

英文工作表述：

> **Can shared local codes support graph-level domain adaptation when their occurrences are composed along actual graph relations, and unlabeled target graphs train the same compositional interface used for prediction?**

这里有三个明确对象：

- **共享什么：** 源任务表示上的局部编码坐标。
- **允许什么变化：** 原语出现频率、出现次数、邻居关系和图规模。
- **目标图参与什么：** 在实际图连接下学习组合响应，源标签决定该响应怎样服务分类。

### 1.2 两个具体方法问题

**RQ-A：怎样同时共享类型与保留实例？**  
固定一套原语坐标，但不将相同类型的不同节点合并成一个超级节点。组合发生在原图上，再进行图级汇聚。

**RQ-B：怎样让目标自监督训练实际使用的预测接口？**  
让同一个组合模块同时承担源分类和目标图内的表示恢复，不引入能独自吸收辅助任务的自由解码器。

这两个问题共同构成一条方法主线。本文不再研究如何由无标签统计恢复目标分类梯度。

---

## 2. Motivation

### 2.1 图级迁移不仅是整图分布变化，也涉及局部证据怎样组合

当图的大小发生变化时，局部模式的出现次数及其相互连接也可能变化。整图向量可以包含这些信息，却不保证下游分类器以可迁移的方式使用它们。此前冻结表征的监督可达空间提示，继续讨论表示中的信息组织是有意义的；它并未证明所有域差异都能由重组解决。

CPF 的启发是：将局部 token 组织成可复用的原语场，再交给下游任务。原工作研究的是视觉广义类别发现，采用可学习原语、图像条件调整和 token 重写；它没有验证我们这里的图级域适配问题。[CPF（ICML 2026）](https://proceedings.mlr.press/v306/dai26b.html)

对图而言，额外可用的信息是实际邻接及边属性。因此，可以研究：用共同的局部编码描述“是什么”，用实际连接描述“这些出现实例怎样组合”，避免将两者一起压入一个缺乏显式组织的整图读出。

### 2.2 同一种原语的两次出现不能被当作同一个节点

设一张图中有两个属于类型 $B$ 的节点 $v_1$、$v_2$。类型 $A$ 的节点连接 $v_1$，类型 $C$ 的节点连接 $v_2$，但不存在同一个 $B$ 实例同时邻接 $A$ 和 $C$。

若先形成类型级邻接 $Q^\top A Q$，再将其当成普通图传播，类型级的 $A$–$B$ 与 $B$–$C$ 可能被组合成一个二步关系。该关系未必对应原图上的同一个中间节点。

问题不在于粗化一定错误，而在于：**类型级边统计不足以单独承担本方法要保留的实例组合信息。** 因此本版本在原节点上组合，之后才汇聚。它不声称保留全部拓扑，也不声称超越某个 WL 层级。

### 2.3 目标图能提供条件结构，不能直接提供分类纠错答案

完整目标图提供节点属性、实际邻接与边属性。遮蔽部分输入后，可以询问：在其余可见信息和实际连接条件下，能否恢复固定源 GNN 的局部表示？

这个任务的答案来自目标输入本身，不需要目标类别。关键设计是让恢复任务训练**最终分类也使用的关系响应**，而不是训练一个独立、部署时无关的解码器。

该目标仍然是一种归纳偏置。它学习的是图内条件恢复，而非“完整目标图上的分类错误”。源标签与目标无标签条件关系能否通过共享组合模块形成有效迁移，正是待回答的研究问题。

### 2.4 可用于论文引言的精简版本

> Graph-level domain shifts can change the frequency and connectivity of recurring local patterns. A shared vocabulary alone does not preserve how different occurrences of a pattern participate in the graph, while matching global feature distributions may suppress these differences. We study an occurrence-preserving compositional interface over fixed source-trained node representations. The interface composes shared local codes along observed edges and centered two-hop structures before graph-level pooling. Unlabeled target graphs train the same interface through conditional recovery of masked local representations, while source supervision determines its classification use. This design allows compositional statistics to vary across domains without treating those statistics as target class labels.

这段只陈述问题与设计，不包含尚未取得的结果。

---

## 3. 算法设计

### 3.1 任务与假设范围

源数据与目标数据分别为：

$$
\mathcal S=\{(G_i^S,y_i^S)\}_{i=1}^{N_S},
\qquad
\mathcal T=\{G_j^T\}_{j=1}^{N_T}.
$$

每张图写作：

$$
G=(V,E,X,B),
$$

其中 $X$ 为节点输入，$B$ 为完整可用边属性。首版面向当前使用的无向、有节点属性、图级分类数据；类别集合在源目标间一致。

使用全部 $\mathcal S$ 标签和全部 $\mathcal T$ 无标签输入。一个迁移任务对应一个适配模型；不默认将其他目标域混入训练。

本方法依赖以下工作假设，而非已证明的事实：

1. 源任务 GNN 的局部表示在目标域仍保留一部分可复用信息。
2. 源与目标存在可共享的局部编码及部分组合规律；变化不完全来自全新的类别语义。
3. 目标图上的条件恢复能够为源分类使用的组合模块提供有用约束。

本设计不假设原语频率相同，不假设图规模与标签无关，不要求目标类别比例等于源域，也不把 arbitrary conditional shift 当成已解决问题。

---

### 3.2 模型总览与符号

最终模型写为：

$$
f_\psi(G)
=C_0\left(
\operatorname{MeanMax}
\left[
F_{\theta_0}(G)
+\sigma_S\,\Delta_\psi(G)
\right]
\right).
$$

$F_{\theta_0}$ 与 $C_0$ 是固定的源 GNN 和源分类头；$\Delta_\psi(G)$ 是逐节点的真实关系组合响应。

| 符号 | 含义 | 是否在适配阶段训练 |
|---|---|---|
| $F_{\theta_0}$ | 源监督 GNN，输出节点表示 $h_v^0\in\mathbb R^d$ | 否 |
| $C_0$ | 原源模型图分类头 | 否 |
| $\mu_S,\sigma_S$ | 源节点表示的图均衡中心与标量 RMS 尺度 | 否 |
| $P\in\mathbb R^{K\times d}$ | 源表示中拟合的公共原语中心 | 否 |
| $q_v\in\mathbb R^K$ | 节点的固定稀疏原语编码 | 无可训练参数 |
| $U,V\in\mathbb R^{K\times R}$ | 原语的端点、中心组合因子 | 是 |
| $\chi$ | 完整边属性到 $R$ 维关系门的映射 | 是 |
| $e_v,t_v\in\mathbb R^R$ | 实际边组合、中心二步组合 | 由当前图计算 |
| $\rho_\psi:\mathbb R^{2R}\to\mathbb R^d$ | 将组合响应写回节点表示的模块 | 是 |
| $\delta_v$ | $\rho_\psi([e_v,t_v])$ | 推理与辅助任务共用 |

这里的“原语”是源任务表示中的可复用编码单元，不预设其对应特定官能团或人类可命名概念。

---

### 3.3 模块一：建立并固定源任务坐标

#### 3.3.1 源模型

使用现有强源配置训练：

$$
h_v^0=F_{\theta_0}(G)_v,
\qquad
f_0(G)=C_0\left(
\left[
\frac1{|V|}\sum_{v\in V}h_v^0,\;
\max_{v\in V}h_v^0
\right]\right).
$$

默认复用两层 GINE、节点维度 $d=64$、逐节点 LayerNorm、mean+max 图读出。若实验已经使用其他主干，保留其节点表示和原读出，不能默默改变源基线。

源训练只使用源分类交叉熵。若已有使用完整 $\mathcal S$ 训练的源检查点，可直接复用；否则在完整 $\mathcal S$ 上按固定训练轮数训练，不额外抽出验证集。

适配阶段同时冻结：

- 节点与边输入编码器、全部 GNN 层；
- BatchNorm 的状态（若有）、其他运行统计；
- 原图分类头 $C_0$。

冻结模块保持 eval 行为。保留原 head 的数值坐标及原 readout；原语标准化不能悄悄改变送入 $C_0$ 的原始表示。

#### 3.3.2 图均衡的源标准化

避免大图仅因节点多而支配坐标：

$$
\mu_S
=\frac1{N_S}\sum_{G\in\mathcal S}
\frac1{|V_G|}\sum_{v\in V_G}h_v^0,
$$

$$
\sigma_S
=\max\left\{
10^{-6},
\sqrt{
\frac1{N_S}\sum_{G\in\mathcal S}
\frac1{|V_G|d}\sum_{v\in V_G}
\|h_v^0-\mu_S\|_2^2}
\right\}.
$$

定义：

$$
\bar h_v^0=(h_v^0-\mu_S)/\sigma_S.
$$

$\sigma_S$ 是一个标量，所有统计固定并停止梯度。不使用每目标域重新计算的标准化。

#### 3.3.3 公共原语中心

在全部源节点表示上做图均衡加权 K-means：

$$
\min_{P}
\frac1{N_S}\sum_{G\in\mathcal S}
\frac1{|V_G|}\sum_{v\in V_G}
\min_{k\le K}\|\bar h_v^0-p_k\|_2^2.
$$

默认 $K=32$。该步骤只在源域执行一次，之后 $P$ 固定，所有源目标图共享同一坐标。

不学习逐图 $\Delta P_G$，不建立每域独立字典，也不施加均匀原语占用。固定字典的理由是稳定编码身份；它并不保证目标表示受到正确的语义划分。

#### 3.3.4 节点编码

令 $D_{vk}=\|\bar h_v-p_k\|_2^2$，$\mathcal K_2(v)$ 为最近两个原语的索引，则：

$$
q_{vk}=
\begin{cases}
\dfrac{\exp[-(D_{vk}-D_{v(1)})/\tau]}
{\sum_{\ell\in\mathcal K_2(v)}
\exp[-(D_{v\ell}-D_{v(1)})/\tau]},
&k\in\mathcal K_2(v),\\[6pt]
0,&\text{otherwise}.
\end{cases}
$$

减去最近距离只为数值稳定。

温度由源距离固定：计算每个源节点的第二近与最近距离差 $g_v=D_{v(2)}-D_{v(1)}$，取按图均衡权重的加权中位数，设：

$$
\tau=\max\{\operatorname{WeightedMedian}_S(g_v),10^{-3}\}.
$$

这是一个明确的源尺度规则，不是“没有超参数”的主张。若只有一个可用原语，直接令 $q_v=[1]$。

原语编码只负责组织新增组合模块。原连续 $h_v^0$ 一直保留，因此不会将整条分类路径压成 $K$ 个类型或一个原语直方图。

---

### 3.4 模块二：在真实出现实例上组合

#### 3.4.1 实际邻居与边属性

组合模块使用原图真实无向边，不包含 GNN 为计算临时添加的 self-loop。无向边在实现中展开为两个方向，邻居按真实节点去重。

记：

$$
\mathcal N(v)=\{u:\{u,v\}\in E\},
\qquad d_v=|\mathcal N(v)|.
$$

边属性门为：

$$
c_{uv}
=\operatorname{sigmoid}\left(\chi(B_{uv})\right)
\in(0,1)^R.
$$

对多列离散边属性，$\chi$ 使用每列独立 embedding 后求和；如同时有连续边属性，再加一个线性映射。离散属性不能只保留“键型”而丢掉已有的立体、共轭等列。连续属性使用固定源尺度。

没有边属性时设 $c_{uv}=\mathbf1$，保留拓扑关系。无向边两个方向共用属性与映射。

#### 3.4.2 共享原语的端点与中心因子

令：

$$
A_p=\operatorname{sigmoid}(U),\qquad
B_p=\operatorname{sigmoid}(V),
\qquad A_p,B_p\in(0,1)^{K\times R}.
$$

对每条有向邻接：

$$
a_{u\to v}=(q_u^\top A_p)\odot c_{uv},
\qquad
b_v=q_v^\top B_p.
$$

这里将 $q_v$ 视作列向量，$q_v^\top A_p\in\mathbb R^R$。$A_p$ 与 $B_p$ 分别描述端点类型和中心类型在各组合通道上的响应。

定义可用 scatter-sum 计算的量：

$$
m_v=\sum_{u\in\mathcal N(v)}a_{u\to v},
\qquad
s_v=\sum_{u\in\mathcal N(v)}a_{u\to v}^{\odot2}.
$$

#### 3.4.3 一条真实边的组合

$$
e_v=
\begin{cases}
b_v\odot m_v/d_v,&d_v>0,\\
0,&d_v=0.
\end{cases}
$$

这个响应联合使用中心类型、邻居类型和真实边属性。每个中心节点单独计算。

#### 3.4.4 同一真实中心的二步组合

$$
t_v=
\begin{cases}
b_v\odot
\dfrac{m_v^{\odot2}-s_v}{d_v(d_v-1)},
&d_v\ge2,\\
0,&d_v<2.
\end{cases}
$$

分子等价于：

$$
\sum_{\substack{u,w\in\mathcal N(v)\\u\ne w}}
a_{u\to v}\odot a_{w\to v}.
$$

因此它仅组合共享**同一个实际中心 $v$** 的两条边，排除回到同一个端点的项。端点交换对称，适用于当前无向图任务。

该算子具体是 centered two-hop / wedge composition。它不判断两个端点之间是否另有边，因而不单独编码三角形闭合，也不是任意长路径或完整拓扑表示。

无需构造 $K^3$ 张量，也无需枚举全部邻居对。度归一化让相同组成在不同邻居数量下具有可比尺度；它同时弱化了纯计数差异，这是有意采用但可能不适合所有标签机制的偏置。

#### 3.4.5 组合发生在池化以前

计算顺序固定为：

> 每个节点的原语编码 → 实际边和同中心二步组合 → 节点表示重写 → 整图读出。

不在 $Q^\top A Q$ 上继续传播，不用类型级矩阵幂替代实际实例组合。

---

### 3.5 模块三：组合残差直接进入原分类器

采用小型无偏置 MLP：

$$
\delta_v
=\rho_\psi([e_v,t_v])
=W_2\operatorname{GELU}\left(W_1[e_v,t_v]\right),
$$

其中：

$$
W_1\in\mathbb R^{d\times2R},
\qquad
W_2\in\mathbb R^{d\times d}.
$$

$W_1$ 正常初始化，$W_2$ 全零初始化。由于 GELU$(0)=0$ 且没有偏置，$\rho_\psi(0)=0$ 在训练中持续成立。

节点表示为：

$$
h_v'=h_v^0+\sigma_S\delta_v.
$$

最终分类：

$$
f_\psi(G)
=C_0\left(
\left[
\operatorname{Mean}_{v\in V}(h_v'),
\operatorname{Max}_{v\in V}(h_v')
\right]\right).
$$

本版本明确作出四个取舍：

1. **连续残差保留。** 旧任务信息不会仅因原语量化而被不可逆删除；这不等于保证训练后性能不降。
2. **$\rho_\psi$ 只读关系字段。** 它不直接读取完整节点向量、原语重构 $q_v^\top P$ 或源 logits，避免新增分支变成纯节点映射。
3. **原图头固定。** 新模块将关系证据写入原分类器能够读取的表示坐标。无需额外分类头，也减少源头部 CE 续训造成的归因混杂。
4. **起点精确等于源模型。** 初始化时 $\delta_v=0$，故 $f_\psi=f_0$。这是初始化性质，不是无负迁移保证。

mean+max 同时保留平均响应与局部强响应，但不保证所有罕见判别结构都能被保留。原 GNN 若已经抹掉某类信息，本模块也不能凭空恢复。

---

### 3.6 目标数据入口：直接训练同一个组合残差

#### 3.6.1 为什么不使用独立 decoder

如果辅助任务可以通过一个自由 decoder 从 $h_v$ 恢复目标，该 decoder 可能吸收大部分学习，而最终分类使用的关系模块得到很少有效约束。

因此本方法不设置独立恢复 decoder。**推理使用哪个 $\delta_v$，辅助任务就直接训练哪个 $\delta_v$。**

#### 3.6.2 遮蔽位置必须在第一次消息传播之前

对每张源图或目标图，先取冻结 GNN 的节点输入 embedding，记为 $r_v$。

从 $d_v>0$ 的节点中均匀选取遮蔽集合 $M_G$。默认遮蔽比例 $p=0.15$，有合格节点时至少遮蔽一个，并保证整图至少留下一个未遮蔽节点。节点数不足或没有实际边时跳过该图的辅助项。

将 $v\in M_G$ 的输入 embedding 替换成固定源均值 $\bar r_S$：

$$
r_v^M=
\begin{cases}
\bar r_S,&v\in M_G,\\
r_v,&v\notin M_G.
\end{cases}
$$

$\bar r_S$ 同样按“每图先平均、再跨图平均”计算。拓扑与边属性保持可见。

随后从第一次消息传播开始重新计算**所有节点**的：

$$
H^M,\quad Q^M,\quad
e_v^M,\quad t_v^M,\quad\delta_v^M.
$$

不能只把最终缓存的中心 $h_v^0$ 置零，同时沿用完整邻居表示：完整邻居的 GNN 表示可能已编码被遮蔽节点的信息，造成恢复捷径。

不向组合模块提供 mask indicator，也不提供域 ID。这并不保证模型无法间接识别遮蔽，只是避免一个显式任务开关。

#### 3.6.3 恢复的是固定 GNN 因遮蔽缺失的表示分量

完整图教师表示为 $h_v^0$，遮蔽图冻结表示为 $h_v^M$。恢复目标定义为：

$$
r_v^{\mathrm{rec}}
=\operatorname{sg}\left(
\frac{h_v^0-h_v^M}{\sigma_S}
\right).
$$

图内辅助损失：

$$
\mathcal L_{\mathrm{rec}}(G)
=\frac1{|M_G|d}
\sum_{v\in M_G}
\left\|
\delta_v^M-r_v^{\mathrm{rec}}
\right\|_2^2.
$$

等价地，它要求：

$$
h_v^M+\sigma_S\delta_v^M\approx h_v^0.
$$

完整 $h_v^0$ 只能出现在停止梯度的目标中；不能作为遮蔽分支的输入。完整目标图产生教师表示属于输入自监督，不涉及目标标签。

辅助任务对分类共享模块的联系是直接的，但它恢复的是**遮蔽造成的表示缺失**。不得将该残差解释成“目标域分类误差残差”。

#### 3.6.4 图与域的权重

每张图先独立平均，再在域内按图平均，最后源目标等权：

$$
\mathcal L_{\mathrm{rec}}^{S,T}
=\frac12
\mathbb E_{G\sim\mathcal S^+}\mathcal L_{\mathrm{rec}}(G)
+\frac12
\mathbb E_{G\sim\mathcal T^+}\mathcal L_{\mathrm{rec}}(G).
$$

$\mathcal S^+$、$\mathcal T^+$ 是可形成有效 mask 的图。若某批次一侧为空，仅对存在的域取平均；两侧都为空时该批次辅助项为零。

避免将所有节点合成一个全局平均，否则大图会在图级学习任务中被自动赋予更高权重。

---

### 3.7 总损失与参数职责

#### 3.7.1 只有一个监督项和一个辅助项

$$
\boxed{
\mathcal L(\psi)
=
\underbrace{
\mathbb E_{(G,y)\sim\mathcal S}
\operatorname{CE}(f_\psi(G),y)
}_{\mathcal L_{\mathrm{cls}}^S}
+
\lambda\,
\underbrace{
\mathcal L_{\mathrm{rec}}^{S,T}
}_{\text{一个条件恢复辅助项}}
}
$$

默认 $\lambda=0.1$。这个数值是首版固定工程设置，没有经过本方法实验证明最优。

源分类只在完整原图上计算。遮蔽图不使用源标签作分类一致性训练，因此无需宣称任意遮蔽操作保持图类别。

源图与目标图使用的是同一个恢复任务；它们不是隐藏在一个名称下的两个不同目标。没有附加熵、伪标签、类比例、域对抗、频率对齐、VQ commitment 或对比损失。

#### 3.7.2 参数更新表

| 对象 | 源分类 CE | 源/目标恢复 | 推理是否使用 |
|---|---:|---:|---:|
| 原 GNN、输入编码器、运行统计 | 冻结 | 冻结 | 是 |
| 原分类头 $C_0$ | 冻结 | 不在该损失路径中 | 是 |
| $\mu_S,\sigma_S,\bar r_S,P,\tau$ | 固定 | 固定 | 是，$\bar r_S$ 仅训练遮蔽用 |
| 原语组合因子 $U,V$ | 更新 | 更新 | 是 |
| 边属性映射 $\chi$ | 更新 | 更新 | 是 |
| 残差写回 $W_1,W_2$ | 更新 | 更新 | 是 |
| 独立 decoder、目标分类校准器 | 不存在 | 不存在 | 不存在 |

这是普通反向传播的参数职责，不是梯度投影、梯度估计或梯度修正方法。

源分类与辅助任务仍可能在 $\psi$ 内竞争。冻结只限定冲突范围，不能证明两项已兼容。

---

### 3.8 完整训练与推理流程

#### 3.8.1 源初始化

1. 在全部有标签源图上训练现有强源 GNN 与图分类头；或复用满足该条件的源检查点。
2. 冻结源模型全部参数和状态，设为 eval。
3. 提取源节点表示与输入 embedding，计算图均衡源统计。
4. 拟合加权 K-means 原语并固定编码温度。
5. 初始化 $U,V,\chi,W_1$；令 $W_2=0$。

#### 3.8.2 适配

每步独立取源图批次 $B_S$ 与目标图批次 $B_T$。两个数据加载器分别随机打乱；较短一侧循环使用，使一个适配 epoch 覆盖较长一侧，并在训练期间使用全部源和目标图。

~~~text
输入：全部源图及标签 S，全部目标无标签图 T，固定源模型 F0、C0
固定：source 统计、原语 P、编码温度 tau
训练：组合模块 psi = {U, V, chi, W1, W2}

for 固定的适配轮数:
    for 源批次 BS 与目标批次 BT:
        1. 完整源图前向
           H0S = F0(BS)，停止梯度
           QS = Code(H0S; P, source_stats, tau)
           deltaS = Compose(QS, 实际边, 完整边属性; psi)
           logitsS = C0(原 readout(H0S + sigmaS * deltaS))
           Lcls = 源标签交叉熵

        2. 对 BS 与 BT 中每张有有效 mask 的图
           H0 = 冻结完整图前向；可以使用固定缓存
           在第一次消息传播前遮蔽部分节点输入 embedding
           HM = 冻结 GNN 在遮蔽输入上的全图前向
           QM = Code(HM; 同一 P、source_stats、tau)
           deltaM = Compose(QM, 同一实际边, 边属性; 同一 psi)
           target = stop_gradient((H0 - HM) / sigmaS)
           Lrec_graph = masked nodes 上每维 MSE(deltaM, target)

        3. 先按图、再按域平均 Lrec
           loss = Lcls + lambda * Lrec

        4. 普通反向传播，仅更新 psi

返回：F0、C0、固定原语坐标、训练后的 psi
~~~

**实现注意：** 冻结 $C_0$ 的参数不代表用 no-grad 包住它。适配时必须允许源 CE 经过 $C_0$ 对输入 $h'$ 反传，才能更新 $\psi$。$F_0$、固定编码和教师目标可用 no-grad；分类头前向不可截断对输入的梯度。

#### 3.8.3 推理

对完整图：

1. 固定源 GNN 输出 $H^0$。
2. 固定源坐标得到 $Q$。
3. 沿真实边计算 $e,t,\delta$。
4. 得到 $H'=H^0+\sigma_S\Delta$。
5. 原图读出与原分类头给出预测。

推理不遮蔽，不做目标标签查询，不调整原语字典，没有额外 decoder。除组合模块外，适配阶段固定的部分保持相同状态。

---

### 3.9 固定首版配置与边界处理

#### 3.9.1 默认配置

| 项目 | 首版值或规则 |
|---|---|
| 主干 | 当前强源两层 GINE；节点维度 $d=64$ |
| 图读出 | 原 mean+max，原分类头固定 |
| 原语数 $K$ | 32 |
| 原语编码 | 最近两个原语的 soft assignment |
| 温度 $\tau$ | 源距离差的图均衡加权中位数，下限 $10^{-3}$ |
| 组合通道 $R$ | 32 |
| 实际组合范围 | 一条边 + 同一中心的二步 wedge |
| 写回网络 | 无偏置 $2R\to d\to d$，GELU，末层零初始化 |
| 遮蔽比例 $p$ | 0.15 |
| 遮蔽值 | 固定源输入 embedding 均值 |
| 恢复权重 $\lambda$ | 0.1 |
| 适配优化器 | AdamW，学习率 $10^{-3}$，weight decay $10^{-4}$ |
| 适配时长 | 固定 100 epochs，余弦学习率降至 $10^{-5}$，使用最后一轮参数 |
| 批次 | 默认每域 64 张图；显存不足用梯度累积保留相同有效图批量 |
| K-means | 图均衡权重、固定随机种子、K-means++ 初始化、最多 50 次 Lloyd 更新 |
| 从头源训练 | 优先沿用既有强源固定训练配置；无既有配置时可用 200 epochs、AdamW $10^{-3}$、batch 64、仅源 CE |

这些是可复现的工程起点，不是跨数据集验证过的最佳设置。“源尺度自动计算”不等于算法没有超参数。本文不要求额外验证集来选择这些值。

#### 3.9.2 必须明确定义的边界

- **孤立节点：** $e_v=t_v=0$，因此始终 $\delta_v=0$；不参与恢复采样。
- **度为 1：** 使用边响应，二步响应为零。
- **全图无边：** 新模块不改变节点表示，冻结 readout 与 head 给出原源模型预测；辅助项跳过。
- **单节点图：** 同上，不形成恢复任务。
- **空图：** 不在当前图分类数据约定内，输入检查应报错，不能产生空集合 max。
- **重复无向边：** 两个方向是正常表示；同方向重复存储应去重。真实 multigraph 不属于此首版直接覆盖范围，不能静默当作重复记录删除。
- **数值误差：** $m_v^{\odot2}-s_v$ 使用 float32 或更高精度累加；对舍入产生的极小负值截为零。度为零或一时先分支，不能先除零再乘 mask。
- **原语数不足：** 若不同源表示数少于 32，则使用实际可用中心数；若仅一个中心则硬分配到该中心。
- **距离并列：** 用固定原语索引处理并列，不依赖节点顺序。
- **全量数据使用：** 原语拟合可以流式遍历全部源节点；不因大图而删除节点，只改变各节点的拟合权重。
- **无信息节点属性：** 如果所有输入 embedding 都相同，均值遮蔽可能不产生有效恢复任务。本版本此时不能声称已有效利用目标域；不临时增加另一种辅助损失掩盖这个边界。
- **批次内无可恢复图：** 跳过相应域辅助平均，保持源 CE。
- **source/target 标签字段：** 目标数据加载器仅输出图输入；评分标签不进入训练或选模接口。

---

### 3.10 复杂度与实现规模

固定 GNN 的复杂度沿用原模型。新增模块每张图主要包括：

1. 原语距离：$O(|V|Kd)$。
2. 因子混合：稀疏编码下约 $O(|V|R)$。
3. 边消息与二步组合：$O(|E|R)$；不枚举 $O(\sum_v d_v^2)$ 的邻居对。
4. 节点写回：$O(|V|(2Rd+d^2))$。

新增训练参数量：

$$
2KR+2Rd+d^2+\operatorname{Params}(\chi).
$$

当 $K=R=32,d=64$ 时，除边属性编码外为 10,240 个参数；固定原语 bank 额外存储 2,048 个数值。

适配训练需要完整图教师表示和遮蔽图前向。完整冻结表示可缓存；每次随机遮蔽后的 GNN 前向不能复用完整缓存。因而不能只根据新增参数少，就宣称总训练开销可以忽略。

源分类的 $C_0$ 需要对输入保留计算图；冻结 GNN 不需要参数梯度，能减少其反向开销。
