# GraphCPF v6：任务关系对应与目标上下文推断

**版本：2026-12-12。状态：研究候选，尚未运行 V6，也不将 V5 设计视为已经验证的性能结果。**

本文保留完整 V3 强预测器，吸收 V5 的源监督局部关系表示，新增一个直接使用全部目标图的预测机制：用部分局部对应和完整任务证据差异建立图间联系，再让真实源图标签通过目标图集合中的路径参与预测。正文只包含 Research Question、Motivation 和算法设计。

## 1. Research Question

### 1.1 主研究问题

**当源图与目标图在规模和局部结构组成上不同、只存在部分可比较的结构时，能否建立既允许不匹配、又不忽略稀有判别证据的图间对应，并利用无标签目标图形成的连接，把真实源监督传递到目标预测？**

该问题把 GDA 的作用对象明确为“源监督在哪些目标图及哪些结构关系上仍可使用”。目标数据提供可观察的关系与路径，源标签提供类别语义。

### 1.2 与 V5 的区别

V5 增加了局部关系编码与图级读出容量，但目标信息主要仍来自已有条件模型 $p_C$。V6 进一步改变预测方式：即使固定某张目标图自己的表示和基础分数，其他无标签目标图也可以改变它与源标签的连接路径，进而改变预测。

本版新增的目标机制不以恢复 MSE 为优化目标，也不需要先形成目标伪标签。它直接进入分类概率的计算。

### 1.3 任务设置与工作假设

输入为全部带标签源图与全部无标签目标图：

$$
\mathcal S=\{(G_i^s,y_i^s)\}_{i=1}^{N_s},
\qquad
\mathcal T=\{G_j^t\}_{j=1}^{N_t}.
$$

当前为二分类，$y_i^s\in\{0,1\}$。沿用现有 source、target 和种子划分，不新增验证集或 CV。目标标签只供运行结束后的评价程序使用；适配标注预算为 $K=0$。

这是一种图级、传导式 GDA：后文的“图间支持网络”中，每个节点代表一张完整的输入图，并非原始图中的一个节点。

方法的实质前提是：源任务关系表示中存在部分可迁移的判别信息，并且在同时考虑共享局部结构与完整任务证据差异后，图间邻域具有一定标签一致性。该前提不由无标签数据自动保证。无源监督支持、任意条件标签反转或源表示完全遗漏的结构，均不在本方法可保证解决的范围内。

## 2. Motivation

### 2.1 现有结果要求保留强预测路径，并增加新的目标信息入口

在当前 Mutagenicity Edge Shift 的 12 个方向、3 个种子中，同口径的 U0+R1 / V3 $\gamma=0.01$ 完整 C 为 **73.7617% ACC / 79.8770% AUROC**；完整 B 为 73.6157% ACC，源参考为 73.2877% ACC。V4 为 73.4696% ACC，新 U1+R2 轻正则 C 为 71.9757% ACC。[池化实验分析](https://github.com/chx739/TQG-GDA/blob/1f55a6671b01fc6f02acffa70391f08875a8cf08/experiments/GraphCPF-pool-readout/reports/ANALYSIS.md)

V4 的目标恢复 MSE 从 0.476925 降至 0.228975，而拟合 $u$ 相对 $u=0$ 的宏 ACC 增量约为 +0.0025 pp。恢复、数值条件和分类收益已有明显脱节。[V4 分析](https://github.com/chx739/TQG-GDA/blob/1f55a6671b01fc6f02acffa70391f08875a8cf08/experiments/GraphCPF-v4/reports/ANALYSIS.md)

因此，完整 V3 强预测器继续保留；V5 的局部表示可以用作新机制的输入，但仅增强源监督读出还不足以给出新的目标适配机制。V6 把目标图集合放入预测推断本身。

### 2.2 图规模变化不宜默认解释为可消除的特征风格偏移

在同一个冻结的两层 GINE、逐节点 LayerNorm 和相同输入处理下，相同的带属性局部计算结构会得到相同节点表示。图的域标记本身不会额外改变该计算。

Size-Shift 中仍可能变化的是局部结构的出现频率、连接组合、稀有模式在汇聚中的占比，以及规模与图标签的相关性。对这些变化直接执行整体均值对齐或节点分布搬运，可能删除任务信息。

本版据此采用的策略是：保留每张图的结构组成，判断哪些局部关系可比较；把比较结果用于源监督的使用方式，不把目标图整体改造成源分布。

### 2.3 2026 年相关技术的筛选结果

本轮按 2026 年 ICML、ICLR、NeurIPS 正式论文和相关 arXiv 进行专项检索，重点是域适配、局部对应、组合表示、记忆与目标上下文。该检索不声称穷尽全年全部 ML 论文。以下只列直接影响设计的原始工作；会议年份与预印本首发年份分开处理。

| 工作与状态 | 可借的技术或约束 | 本版的取舍 |
|---|---|---|
| [SCOT，NeurIPS 2026；arXiv 2026-04 首发](https://arxiv.org/abs/2604.07383) | 显式软对应直接参与学习，适用于不等大小实体集合 | 借鉴局部对应；不照搬其 balanced marginal、城市重构和多损失配置 |
| [Elastic Optimal Transport，ICLR 2026](https://openreview.net/pdf?id=gG09r15HhQ) | 用边际不等式与混合符号成本允许自适应的不匹配质量 | 借鉴可拒配的优化形式；类别预测相关成本不照搬 |
| [Partial Soft-Matching，ICLR 2026；arXiv 2026-02 首发](https://arxiv.org/html/2602.19331v1) | 部分单元没有可靠对应时，强制全匹配会制造错误联系 | 接受不匹配；不把其共享 probe stimuli 的条件误当成本任务已有条件 |
| [In Context Semi-Supervised Learning，ICLR 2026；首发 2025-12，2026-01 修订](https://proceedings.iclr.cc/paper_files/paper/2026/hash/89f070b65d292f47ae3aa1fa450c932c-Abstract-Conference.html) | 无标签上下文参与构造几何，标签决定任务读出 | 借鉴目标上下文直接进入推断的信息流；本版用显式稀疏算子，不训练 episodic Transformer |
| [Domain Transfer Becomes Identifiable via a Single Alignment，ICML 2026](https://proceedings.mlr.press/v306/shrestha26a.html) | 边际匹配不等于语义对应；其可识别结论还需要结构条件和真实配对锚点 | 作为边界约束；不把近邻或粗结构相似称作已识别语义锚点 |
| [NEO，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d147787263b9588e17d9445c193894a1-Abstract-Conference.html) | 目标 latent re-centering 可低成本改变预测 | 对固定目标均值和二分类线性头只产生共享截距，AUROC 不变，不作为本版主线 |
| [Importance Weighting in OT Domain Alignment，ICML 2026](https://proceedings.mlr.press/v306/koc26a.html) | source 输出分布加权与 unbalanced OT 联系 | 与已有 TILT 风险加权方向过近，本版不采用 |
| [A²Memory，ICML 2026](https://proceedings.mlr.press/v306/zhang26gj.html) | 从硬类别槽转向共享属性的软记忆组织 | 借鉴无需先把目标硬分到类的记忆组织；不引入 CLIP、文本属性或目标类记忆 |
| [Convex Distance Operator Transport，ICML 2026](https://proceedings.mlr.press/v306/chung26d.html) | 更稳定的几何对应求解 | 数值求解改进不自动提供任务语义；本版不再叠加全局结构运输目标 |
| [Relational Task Extrapolator，ICML 2026](https://arxiv.org/html/2605.30132v1) | 利用已知任务与变换组合进行外推 | 原方法使用目标 few-shot 标签推断任务，本版 $K=0$，不直接借用其外推能力主张 |

这些工作的共同启示是：目标数据需要改变一个实际用于分类的对象；对应、支持和上下文比再增加一个与标签联系不清楚的恢复目标更值得研究。它们并不证明当前图级任务一定适合标签传播。

### 2.4 只做局部部分匹配仍然有一个直接反例

设两张图分别为共同背景 $B$ 与带有稀有判别结构的 $B\cup M$，且 $M$ 改变图标签。仅做部分局部匹配时，优化器可以把大量背景匹配得很好，把 $M$ 留在未匹配部分。图越大，$M$ 在均匀边质量中的占比越小。

因此，“共享很多局部结构”不足以推导“可共享图标签”。本版用两个对象共同决定图间联系：

1. **局部对应质量：**两张图实际共享哪些真实边关系；
2. **完整任务证据差异：**平均证据和存在证据是否发生源分类头认为重要的变化。

第二项在完整原图上计算，不允许部分匹配把它丢弃。Max 相关差异采用逐通道任务权重与 $L_\infty$ 距离，避免单个可见判别通道又被高维平均稀释。该设计只能保护表示中已经表达出来的差异，不能发现源模型完全未识别的 motif。

### 2.5 新贡献应落在对应算子与目标推断，不以标签传播本身为新颖性

基于带标签和无标签样本图的传播是经典方法；[Gaussian Fields and Harmonic Functions，ICML 2003](https://www.cs.cmu.edu/~zhuxj/pub/zgl.pdf) 已建立相关框架，[LAME，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Boudiaf_Parameter-Free_Online_Test-Time_Adaptation_CVPR_2022_paper.pdf) 也在 TTA 中利用邻域正则。

本版提出的研究候选是：**面对图级规模迁移，用允许局部不对应、同时保留完整任务证据差异的图间支持算子，组织源标签与目标上下文。** 这是需要性能和同规格对照验证的具体方法主张。直接在整图向量上做 kNN，再将传播改名，不足以形成该贡献。

## 3. 算法设计

### 3.1 总体组成与保留的资产

保留当前完整 U0+R1 / V3 $\gamma=0.01$ 的目标臂 C，记其原始 margin 为 $m_C(G)$，基础概率为：

$$
p_0(G)=\sigma(m_C(G)).
$$

不退回 $M_{\rm ref}$。原 GINE、边属性处理、R1 读出、源续训和目标适配全部保留。首版不把历史温度参数重新用于一个未经该温度校准的新模型。

V6 新增机制使用一套**纯源训练的匹配表示**。它读取已有 V3-B 的 $p_B$，在所有源、目标图上使用同一函数。这样，新的目标贡献明确来自图集合关系，不需要再次优化 $p_C$。

| 组件 | 数据来源及处理 |
|---|---|
| 完整基础预测器 $m_C$ | 复用既有完整 V3-C，冻结 |
| 匹配骨干与条件表示 $F_0,p_B$ | 复用源资产，冻结 |
| 任务关系投影与任务头 | 全部源图标签训练一次；同源不同目标复用 |
| 局部跨图对应 | 使用实际源、目标图输入，固定表示下求解 |
| 图间支持网络 | 全部目标输入和源输入共同确定 |
| 类别证据 | 真实源图标签 |
| 最终剩余预测 | 每张目标图自己的 $p_0$ |

V5 的末端 source-offset 残差拟合不是 V6 必需步骤；它属于尚未证实的新分支，不能当作已经验证的有效资产。若 V5 已运行，保留它作为完整对照即可。

### 3.2 源监督任务关系表示

复用现有源坐标与 exact single-center cavity。对有效节点 $v$ 得到 $x_v,z_v\in\mathbb R^{64}$，并计算：

$$
c_v=p_B(z_v)=z_v+\operatorname{MLP}_B(z_v).
$$

固定 $r=16$，学习：

$$
q_v=
\frac{\tanh(Ax_v+a)\odot\tanh(Bc_v+b)}{\sqrt r},
$$

其中 $A,B\in\mathbb R^{r\times64}$，$a,b\in\mathbb R^r$。这里 $q_v$ 已包含 $1/\sqrt r$ 缩放。

对有效原图边 $e=\{u,v\}$ 定义：

$$
R_e=\frac12(q_uq_v^\top+q_vq_u^\top).
$$

有效中心集合 $V_G^+$ 沿用已有 cavity 接口；有效边集合 $E_G^+$ 包含两个端点均有效的原始边。对于当前无向图，统一使用去除双向重复后的无向边列表，不额外添加 self-loop。

图特征为：

$$
g(G)=\left[g_1(G);g_2(G);g_3(G);g_4(G)\right],
$$

$$
g_1=\operatorname{Mean}_{v\in V_G^+}q_v,
\quad g_2=\operatorname{Max}_{v\in V_G^+}q_v,
$$

$$
g_3=\operatorname{svec}(\operatorname{Mean}_{e\in E_G^+}R_e),
\quad g_4=\operatorname{svec}(\operatorname{Max}_{e\in E_G^+}R_e).
$$

`svec` 按固定上三角顺序展开，对角项不变、非对角项乘 $\sqrt2$。四块维数为 $16,16,136,136$，总维数 304。非空集合的 Max 使用真实最大值，不能零初始化；只有空集合对应块置零。

源任务头为：

$$
s_\theta(G)=v^\top g(G)+b_0,
\qquad v=[v_1;v_2;v_3;v_4].
$$

使用全部源图标签的平均 BCE 训练关系投影与任务头。固定 100 epoch、batch 64、AdamW、初始学习率 $10^{-3}$ 余弦降至 $10^{-5}$，矩阵与头权重的 weight decay 为 $10^{-4}$，偏置不衰减。Xavier 初始化矩阵和头权重，偏置零初始化，使用最终 epoch，不新增验证集。

训练结束后，冻结关系投影和 $v$。本版保留 $v$ 作为逐通道任务权重，$b_0$ 不进入匹配距离。源图标签仅用于图级 BCE，不能赋给图内每个节点或边作为局部真标签。

### 3.3 不可被局部匹配舍弃的任务证据

定义两组逐通道贡献：

$$
\psi_\mu(G)=
[v_1\odot g_1(G);\ v_3\odot g_3(G)],
$$

$$
\psi_{\max}(G)=
[v_2\odot g_2(G);\ v_4\odot g_4(G)].
$$

对任意两图：

$$
d_\mu(G,H)=\|\psi_\mu(G)-\psi_\mu(H)\|_\infty,
$$

$$
d_{\max}(G,H)=\|\psi_{\max}(G)-\psi_{\max}(H)\|_\infty.
$$

只在源图对上计算尺度：$s_\mu$ 和 $s_{\max}$ 分别取所有不同源图对的正距离中位数，下限 $10^{-8}$；若没有正距离，则取该下限。计算可分块完成。

定义：

$$
D_{\rm task}(G,H)
=\frac{d_\mu(G,H)}{s_\mu}
+\frac{d_{\max}(G,H)}{s_{\max}}.
$$

该距离保留平均组成与稀有存在两种任务证据。它使用逐通道贡献，不先把它们相加成一个 margin，也不根据两图当前预测类别是否相同来决定连接。

$L_\infty$ 避免把一个通道的差异除以 152 维后稀释；两组源尺度使其中一组不单纯因幅度较大而压倒另一组。若稀有结构没有进入 $q$ 或 Max 中，它仍不会被这项发现。

### 3.4 真实边关系的可比较性与局部代价

对边 $e=\{u,v\}$、$f=\{a,b\}$，定义方向不敏感的连续距离：

$$
d_e(e,f)
=\frac12\min\left\{
\|q_u-q_a\|_2^2+\|q_v-q_b\|_2^2,
\|q_u-q_b\|_2^2+\|q_v-q_a\|_2^2
\right\}.
$$

若数据集原本提供语义一致的离散节点类型、键型，则只允许类型兼容的端点配对和相同键型的边匹配。具体令 $\Omega(e,f)$ 为满足端点类型一致的排列集合，实际用于匹配的距离为：

$$
d_e^{\rm compatible}(e,f)
=\frac12\min_{\pi\in\Omega(e,f)}
\left(\|q_u-q_{\pi(a)}\|_2^2+\|q_v-q_{\pi(b)}\|_2^2\right).
$$

若 $\Omega(e,f)$ 为空或键型不兼容，禁止该边对运输；无离散节点类型时两种排列均允许。后续匹配奖励中的 $d_e$ 均指上述兼容距离。不能只检查无序端点类型集合相同，再允许不兼容的反向排列取得最小值。连续属性继续由冻结表示承载；兼容性只来自原始输入字段，不来自图类别预测。

源尺度 $s_e$ 使用固定的 4096 个跨源图边对估计：先均匀抽取两个不同的有效源图，再各均匀抽一条有效边，固定随机种子为 0；对本节首个公式中不受类型限制的连续距离正值取中位数，下限 $10^{-8}$，若无正值则取该下限。尺度估计不施加类型不兼容罚，避免稀有类别导致无限重抽样。该规则只读取源输入。

此处 4096 是固定计算预算，不按目标成绩选择。若源集合不足两张有有效边的图，本版新对应分支不启用，直接使用基础模型。

### 3.5 允许不匹配的局部对应质量

设两图的有效无向边数为 $m_G,m_H$，每条边的质量分别为：

$$
a_e=\frac1{m_G},\qquad b_f=\frac1{m_H}.
$$

对类型兼容的边对，定义匹配奖励：

$$
J_{ef}=1-\frac{d_e(e,f)}{s_e}.
$$

类型不兼容位置禁止运输。求解：

$$
\boxed{
Q(G,H)=
\max_{\Gamma\ge0}
\sum_{e,f}\Gamma_{ef}J_{ef},
\quad
\Gamma\mathbf1\le a,
\quad
\Gamma^\top\mathbf1\le b.
}
$$

零运输可行，因此 $Q\ge0$；$J_{ef}\le1$ 且总质量不超过 1，因此 $Q\le1$。奖励非正的位置无需运输，允许一部分边完全没有对应。$Q$ 是局部对应质量分数，不是类别相同概率。

固定表示下该问题是线性规划，无需对 OT 反向传播。实现可增加一个 dummy 行、一个 dummy 列，将边际扩为 $[a;1]$ 与 $[b;1]$，dummy 成本设零，真实边对成本为 $-J$，求精确最小费用运输；不引入额外熵温度。类型不兼容真实弧设为禁止弧，或使用严格正成本且允许 dummy 替代。

本轮 Mutagenicity 默认使用全部有效真实边，不先对图做裁剪。无有效边时 $Q=0$。只计算后文候选图对的 $Q$，并缓存对称结果，避免全图对枚举。

该算子匹配真实边关系的集合，未要求多条边共享一个全局一致的节点映射，因此不能称为全图同构匹配或完整拓扑保持。

### 3.6 同时考虑共享结构与任务差异的图间亲和

定义：

$$
\boxed{
A(G,H)=Q(G,H)\exp[-D_{\rm task}(G,H)].
}
$$

它有两个明确作用：

- 共享局部关系很少时，$Q$ 限制连接强度；
- 背景相似但平均组成或稀有任务证据不同，$D_{\rm task}$ 降低连接强度。

第二项在完整原图特征上计算，因此不会因某条边在 $\Gamma$ 中未匹配而消失。它是连续惩罚，不是语义正确性证明，也不保证所有异类图断开。

这里的 $A$ 只是非负亲和度。无需它为 Mercer kernel，不能未经证明将任意 OT 相似性称为正定核。

### 3.7 全部目标图参与构造支持网络

每张目标图 $G_t$ 先按 $D_{\rm task}$ 检索：

1. 最多 $k=16$ 张源候选图，不按类别分配名额；
2. 最多 $k=16$ 张其他目标候选图，排除自身；目标之间只保留互为候选的连接。

距离相同时按输入图的稳定 ID 排序；候选数不足时使用全部可用候选。之后对这些候选图对计算 $Q$ 与 $A$。候选检索只是限制计算量，实际亲和还需要真实边对应。

记源候选亲和矩阵为 $A_{TS}$，目标候选亲和矩阵为 $A_{TT}$。对互为候选的目标对 $(t,u)$，同时写入 $A_{TT,tu}=A_{TT,ut}=A(G_t,G_u)$，且 $A_{TT}$ 对角严格为零；源候选只写入相应目标行的 $A_{TS,ts}$。对目标行 $t$ 定义：

$$
d_t=1+\sum_s A_{TS,ts}+\sum_u A_{TT,tu},
$$

$$
P_{TS,ts}=\frac{A_{TS,ts}}{d_t},
\qquad
P_{TT,tu}=\frac{A_{TT,tu}}{d_t}.
$$

常数 1 表示未采用任何匹配的 null 质量。因此全弱邻居不会仅通过归一化就获得总传播质量 1。该常数与两组候选上限固定，不使用目标标签选择。

行归一化后，$P_{TT}$ 一般非对称，即使目标候选亲和本身对称。源图作为标签吸收边界，不再向目标返回新的未标注状态。

### 3.8 源标签吸收式预测

固定传播折扣 $\alpha=0.9$。记源标签列向量为 $Y_S$。定义：

$$
W=(I-\alpha P_{TT})^{-1}\alpha P_{TS},
$$

$$
h=W\mathbf1,
\qquad z=WY_S.
$$

最终二分类概率为：

$$
\boxed{
p_6=(\mathbf1-h)\odot p_0+z.
}
$$

预测类别为 $\widehat y_t=\mathbf1[p_{6,t}\ge0.5]$；AUROC 直接使用 $p_6$。

这个公式表示：从目标图出发，沿图间支持网络行走；到达源图时读取真实源图标签。没有被源标签吸收的剩余质量，使用起点目标图自己的完整基础预测。

它没有沿目标网络传播 $p_0$，也没有把目标预测写成标签再次训练。因此，新增类别证据来自 $Y_S$。即使旧模型已经很好地拟合源训练集，这些真实标签仍然可用；本版不依赖源残差足够大。

取 $\alpha=0.9$ 是为了允许目标连接有实质作用；$\alpha=0.5$ 会使两跳源路径的最大折扣质量仅为 0.25。本版固定 0.9，不以目标结果搜索传播深度或折扣。

### 3.9 吸收质量的含义与实际边界

上述非负次随机矩阵满足：

$$
0\le z_t\le h_t\le\alpha<1,
$$

因此 $p_6$ 为合法概率。$h_t$ 是这套候选、亲和、null 和折扣下的源吸收质量，不能称为正确率、可靠性或置信度。

若目标图没有任何正权重的可达源路径，则 $h_t=z_t=0$，预测精确等于 $p_{0,t}$。有路径但吸收质量小时：

$$
|p_{6,t}-p_{0,t}|\le h_t.
$$

指数项通常为正；固定源候选也使多数图具有某种源连接。因此，数学上的无路径回退不等于“无语义支持时必然自动识别并回退”。错误对应仍可传播错误标签。

### 3.10 高效求解与数值实现

无需显式形成 $N_t\times N_s$ 的 $W$。同时解两个固定点：

$$
h^{(l+1)}=\alpha(P_{TS}\mathbf1+P_{TT}h^{(l)}),
$$

$$
z^{(l+1)}=\alpha(P_{TS}Y_S+P_{TT}z^{(l)}).
$$

以零向量初始化，采用 FP64 稀疏矩阵乘法；固定最多 500 次迭代。当两项方程的最大绝对残差均小于 $10^{-10}$ 时停止。停止由数值收敛决定，不由目标成绩决定。

因为 $\|\alpha P_{TT}\|_\infty<0.9$，该迭代收敛。也可用稀疏 LU 求解；不能默认使用要求对称正定的 CG 或 Cholesky。

不将超出正常浮点容差的概率越界靠裁剪掩盖。NLL 计分时可使用统一的 $[10^{-12},1-10^{-12}]$ 数值夹取；ACC 和 AUROC 使用原始 $p_6$。

计算的主要新增成本是候选图对上的局部运输。每个目标最多连接 16 个源候选和 16 个互为候选的目标，$A$ 的存储是稀疏的。局部匹配仍依赖图边数；大图数据集不能直接宣称与 GINE 同级的成本。本轮不将压缩节点或删边加入模型定义。

### 3.11 完整伪代码

```python
def adapt_v6(source, y_source, target, full_v3_C, source_v3_B, seed):
    freeze(full_v3_C, source_v3_B)
    p_base = sigmoid(full_v3_C.raw_margin(target))

    # 局部匹配坐标始终来自同一个源资产。
    local_s = exact_local_inputs(source, source_v3_B)
    local_t = exact_local_inputs(target, source_v3_B)

    relation, task_head = fit_source_relation(
        local_s, y_source, r=16, epochs=100, batch_size=64,
        lr_start=1e-3, lr_end=1e-5, weight_decay=1e-4, seed=seed,
    )
    freeze(relation, task_head)
    q_s, g_s = full_relation_features(source, local_s, relation)
    q_t, g_t = full_relation_features(target, local_t, relation)
    evidence_s = task_channel_contributions(g_s, task_head.weight)
    evidence_t = task_channel_contributions(g_t, task_head.weight)

    scales = fit_source_scales(
        evidence_s, q_s, source, edge_pair_budget=4096, edge_pair_seed=0
    )
    candidates_ts = nearest_source_by_task_distance(
        evidence_t, evidence_s, scales, k=16
    )
    candidates_tt = mutual_target_neighbors_by_task_distance(
        evidence_t, scales, k=16, exclude_self=True
    )

    A_ts, A_tt = sparse_zeros_from_candidates(candidates_ts, candidates_tt)
    for pair in candidate_pairs(candidates_ts, candidates_tt):
        G, H = pair.graphs
        Q = optional_mass_real_edge_matching(
            G, H, q_s, q_t, scales.edge,
            use_observed_discrete_type_compatibility=True,
            solver="exact_min_cost_transport_with_dummy",
        )
        affinity = Q * exp(-task_distance(G, H, scales))
        if pair.kind == "TS":
            A_ts[pair.target_id, pair.source_id] = affinity
        else:
            t, u = pair.target_ids
            A_tt[t, u] = affinity
            A_tt[u, t] = affinity

    denom = 1.0 + row_sum(A_ts) + row_sum(A_tt)
    P_ts = row_divide(A_ts, denom)
    P_tt = row_divide(A_tt, denom)

    alpha = 0.9
    b_h = alpha * (P_ts @ ones(len(source)))
    b_z = alpha * (P_ts @ y_source)
    h, z = zeros(len(target)), zeros(len(target))
    for step in range(500):
        h = b_h + alpha * (P_tt @ h)
        z = b_z + alpha * (P_tt @ z)
        residual_h = max_abs(h - b_h - alpha * (P_tt @ h))
        residual_z = max_abs(z - b_z - alpha * (P_tt @ z))
        if max(residual_h, residual_z) < 1e-10:
            break
    assert_converged_and_finite(h, z, residual_h, residual_z)

    p_final = (1 - h) * p_base + z
    return p_final, h
```

目标对按无序对只求解一次，再对称写入；源—目标对按目标行写入。缓存只用于复用相同图对的对应分数，不保存任何目标伪标签。

### 3.12 首版固定配置与模型比较

| 项目 | 固定配置 |
|---|---|
| 基础预测器 | 完整 U0+R1 / V3 $\gamma=0.01$ C，原始概率 |
| 匹配表示的条件资产 | 纯源 B；同源不同目标复用 |
| 局部任务宽度 | 16 |
| 图级任务特征 | 节点 Mean/Max、真实边关系 Mean/Max，304 维 |
| 任务差异 | Mean 与 Max 两组逐通道贡献的源尺度 $L_\infty$ 距离 |
| 局部对应 | 可不匹配的真实边运输，无额外熵温度 |
| 候选 | 16 个源、16 个目标；目标互为候选，排除自身 |
| null 质量 | 1 |
| 折扣 | $\alpha=0.9$ |
| 目标新增训练损失 | 0 |
| 目标伪标签 | 不生成、不写入 memory |
| 目标标注预算 / 新 CV | 0 / 0 |

本轮应把主结果放在完整模型的 ACC/AUROC 上。当前 Mutagenicity 主指标为 ACC；molhiv 主指标为 AUROC。复用原有方向、种子和配对汇总口径。

与新设计直接对应的最小比较为：

1. **完整基础模型：**检查 V6 是否真正提高已有强预测器。
2. **直接源对应：**保留同一局部匹配，去掉目标—目标连接，并按该网络重新归一化；检查目标上下文的总体作用。
3. **普通全图上下文：**同一推断规则，以 $\exp(-D_{\rm task})$ 替代 $Q\exp(-D_{\rm task})$；检查真实边对应是否提供额外价值。

若论文主张稀有任务证据保护是贡献，再比较去除 $d_{\max}$ 的版本；该版本在候选检索与亲和中一致去除该项，其他参数不变。这些对照复用同一源关系模型，不需要重训 GINE 或新增诊断数据划分。

“完整上下文”与“直接源对应”之差同时包含目标路径和行质量分配变化，只能称为目标上下文总效应，不能据此单独声称识别了纯多跳效应。

### 3.13 研究判断与适用边界

V6 比 V5 多了一个明确的目标作用对象：当前目标集合中的监督支持网络。它能改变预测排序，且不依赖源训练残差；这使它值得作为新的模型候选。

其主要风险也更明确：局部对应和任务证据接近仍可能连接异类图；源标签密度、目标密度与候选数量仍会影响吸收结果；源从未识别的稀有模式仍可能被忽略。方法不强制源目标类别比例相同，但也不保证消除先验变化的影响。

本版没有把“已有局部表示更丰富”直接写成迁移成立。真正需要成立的经验事实是：**新增对应算子能建立比普通整图相似性更有任务意义的跨域连接，而且目标图集合通过这些连接为最终预测提供了有效源监督。** 若收益只来自直接源近邻，或普通全图传播同样有效，就应收缩相应贡献主张。

目前的 12 个迁移方向已用于多轮研究开发。它们可以决定该设计是否值得继续，但独立数据集和不同骨干上的结果才支持其一般性。当前设计不提供尚未取得的性能数值，也不预先宣称达到 ICML 接收标准。
