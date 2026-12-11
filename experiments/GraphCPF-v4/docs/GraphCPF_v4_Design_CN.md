# GraphCPF v4：独立条件估计与图级差分判别

版本日期：2026-12-11。本文是尚未运行的新设计，不包含 V4 性能结论。内容限于 Research Question、Motivation 和算法设计。

## 1. Research Question

### 1.1 主研究问题

**在无目标标签的图级域适配中，能否先在固定的图表示坐标内估计目标数据引起的局部条件关系变化，再由源标签解释这些固定变化的分类用途，从而减少条件恢复与源分类共同训练所造成的信息混杂？**

英文表述：

> Can graph domain adaptation benefit from estimating target-induced changes in local conditional relations before learning their predictive meaning from labeled source graphs?

本问题包含两个必须区分的对象：

- **条件统计对象**：在中心输入不可见的上下文下，完整中心表示怎样随上下文变化。这一对象有可观测的训练目标，可以利用源图和目标图输入估计。
- **图级判别对象**：这些局部关系变化在一张完整图中的响应，怎样影响图标签。这一对象的监督只来自源标签。

V4 的方法假设是：先固定前一个对象，再学习后一个对象，能够比同时修改二者更可靠地使用目标输入。它没有假定恢复误差降低就一定带来分类提升。

### 1.2 任务范围

输入为单个带标签源域

$$
\mathcal S=\{(G_i^S,y_i^S)\}_{i=1}^{N_S}
$$

和一个无标签目标域

$$
\mathcal T=\{G_j^T\}_{j=1}^{N_T}.
$$

当前具体实现针对二分类图任务。全部源标签与全部目标图输入可用；目标图标签不参与训练、模型选择或预测变换。目标输入参与统计估计，因此仍然是 transductive unsupervised graph domain adaptation。

主干、源分类参考与源表示坐标均由当前源域建立。同一源域、同一种子面向不同目标域时共享这些源资产。适配阶段不新增验证集，不用目标伪标签，也不做跨域标签汇总选参。

当前开发依据是 **Mutagenicity Edge Shift 的四个域、12 个有向迁移任务、每任务 3 种子**，不是此前 Mutagenicity 与 molhiv 各 6 个场景的混合台账。

### 1.3 方法成立所需的实际前提

目标条件变化必须能够在固定源表示中表达；这些变化在源图上必须产生足够可见的响应，才能由源标签学习其分类用途；这种用途还需要在目标域具有一定稳定性。

共享坐标不能保证共享类别含义。V4 不声称解决任意条件偏移、任意类别先验变化或源域从未覆盖的目标类别方向。

## 2. Motivation

### 2.1 多轮结果揭示的是目标信息使用不足，不能只解释为正则强度不合适

下表采用同一套 Mutagenicity Edge Shift 宏 ACC。B 是各版本的纯源训练对照，C 是使用目标输入的模型；所有差值单位为百分点。固定 Mean 基线为 71.542754%。

| 版本 | B ACC | C ACC | B 相对 Mean | C 相对 B |
|---|---:|---:|---:|---:|
| V2-noedge | 72.818757% | 72.952034% | +1.276003 | +0.133277 |
| V2，64 维调参配方 | 73.290269% | 73.515769% | +1.747515 | +0.225500 |
| V3，去掉分数软约束 | 73.564450% | 73.764220% | +2.021696 | +0.199771 |
| V3，完整软约束版本 | 73.636127% | 73.295316% | +2.093373 | −0.340811 |
| V3-reg，锁定 γ=0.5 | 73.518293% | 73.610528% | +1.975540 | +0.092234 |

原始依据：[V2-noedge](https://github.com/chx739/TQG-GDA/tree/GraphCPF/experiments/GraphCPF-v2-noedge)、[V2 scale-tune](https://github.com/chx739/TQG-GDA/tree/GraphCPF/experiments/GraphCPF-v2-scale-tune)、[V3 分析](https://github.com/chx739/TQG-GDA/blob/74c064a9ec6c5adf7b50e00dc2fd27dbabcd778e/experiments/GraphCPF-v3/reports/ANALYSIS.md)、[V3-reg 分析](https://github.com/chx739/TQG-GDA/blob/74c064a9ec6c5adf7b50e00dc2fd27dbabcd778e/experiments/GraphCPF-v3-reg/reports/ANALYSIS.md)。跨版本表用于呈现累计趋势，各版本内部的配对对照才用于归因。

V3 去软约束后的目标净 ACC 为 +0.199771 pp，报告的 95% 配对区间为 [+0.043431,+0.366260]，说明目标信息确实有效。同时，累计提升主要来自源表示的读出和源监督学习，目标独立贡献仍较小。

差分读出本身应保留：V3 去软约束相对同预算 V2 目标模型，ACC +0.325337 pp、AUC +0.297674 pp、NLL −0.033679；目标效应差中差的 ACC 为 +0.176727 pp。该证据支持改变读出接口，但并未证明继续缩放同一接口即可突破当前平台。

### 2.2 条件预测器在当前联合目标下同时承担了两种职责

V3 的适配阶段同时优化

$$
\mathcal L_{\mathrm{cls}}^S(\psi,u)
+\lambda\mathcal L_{\mathrm{cond}}^{S,T}(\psi)
+\text{正则项}.
$$

其中 $\psi$ 既接受恢复监督，也接受源分类监督。恢复项要求 $p_\psi(z)$ 接近完整中心表示 $x$；分类项允许它偏离这一统计目标，只要偏离后的图级关系更适合拟合源标签。

因此，

$$
p_\psi-p_{\mathrm{ref}}
$$

是联合训练相对旧检查点的变化，包含源判别改造、源恢复、目标恢复与读出共同调整的结果。它不能直接解释为目标域条件规律相对源域的变化。

这一问题在恢复诊断中有具体证据。按相同目标图、相同有效中心与相同源坐标复算，36 单元等权均值为：

| 模型 | 目标条件 MSE |
|---|---:|
| 冻结源参考 $M_{\mathrm{ref}}$ | 0.476925 |
| V3-rho0 纯源续训 B | 0.557376 |
| V3-rho0 使用目标输入 C | 0.486383 |

B 相对参考在 36/36 单元恢复变差。C 相对 B 在 34/36 单元恢复改善，但 C 相对参考仍在 23/36 单元变差。目标恢复的宏平均改善因此包含对纯源续训造成的恢复退化的抵消。

这不是说分类改造一定错误，也不是说 C 只在修复源端问题：例如 M3→M0 的 C 恢复 MSE 确实优于源参考。准确判断是：**恢复精度与判别能力已经发生分离，而当前模型把两者混在同一套可移动参数里。**

依据：[逐单元诊断](https://github.com/chx739/TQG-GDA/blob/74c064a9ec6c5adf7b50e00dc2fd27dbabcd778e/experiments/GraphCPF-v3/reports/diagnostic_summary.json)、[共同训练与恢复损失实现](https://github.com/chx739/TQG-GDA/blob/74c064a9ec6c5adf7b50e00dc2fd27dbabcd778e/experiments/GraphCPF-v3/src/graphcpf_train.py)。上述证据支持职责冲突这一解释，但尚未将它确认为全部性能损失的唯一原因。

### 2.3 仅改变更新幅度会同时压掉有效信号

V3 的分数软约束使 NLL 降低，但相对 rho0，ACC 下降 0.468904 pp、AUC 下降 0.228995 pp。V3-reg 的 γ=0.5 又将 NLL 从 0.765537 降至 0.703310，同时使 M3→M0/M1 的 ACC 分别下降约 1.20/1.38 pp。

这说明有效判别变化与过大的概率分数混在同一个适配分支里。统一压小分支可以改善概率损失，也会删除有效排序和边界变化。下一版需要给条件变化一个独立、固定的统计定义，再学习分类用途。

当前没有足够证据把问题归结为主干已到极限、对角关系池完全缺少跨维信息，或只有温度校准。条件 MLP 本来就会混合坐标；AUC 也随正则而变化。

### 2.4 V4 的核心变化：比较两种数据条件，而不是比较两个训练时刻

保留完整源分类参考，另建立两套同坐标、同容量、同正则的统计估计器：

1. 使用全部源输入的条件估计器；
2. 使用等权源输入与目标输入的条件估计器。

两者都估计同一个可观测恢复目标，适配阶段不接收类别损失。它们的差值随后固定，在每张源图与目标图上生成图级关系响应。源标签只训练最终的低维读出。

这样，源监督不能再通过改变条件差异本身来完成分类；由源参考错设产生、能被两套估计器共同修正的成分也有机会在相减时抵消。有限基底与岭正则下，这种抵消并不保证完全。

这种分工也避免把历史 CELA 中“目标参数在补源模型的基础拟合缺口”重新包装成目标任务适配。它没有增加目标类别信息，不会自动解决此前 S7/S8 中暴露的类别方向与源支持问题。

### 2.5 方法定位与新颖性边界

闭式恢复和分阶段分类已有长期先例，例如 [mSDA，ICML 2012](https://icml.cc/2012/papers/416.pdf)；条件算子差异已用于域适配，例如 [COD，ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9729_ECCV_2024_paper.php)；监督与自监督任务干扰也被 [CTA，2025 preprint](https://arxiv.org/abs/2507.05221) 等工作讨论。上述任何单一部件都不应被宣称为本方法首创。

V4 需要验证的具体方法贡献是：**在图内中心–上下文关系的共同坐标中，先建立可比较的条件估计差分，再由源标签解释差分在整图上的判别响应，并保留完整源预测。**

它不最小化源目标条件差异，不给源样本施加目标诱导的损失权重，也不做分类梯度修正。它与 TILT 的作用位置不同：目标输入决定关系表示的估计，源监督损失仍按源图等权。

## 3. 算法设计

### 3.1 总体结构与符号

整个适配分为三个顺序阶段：

1. 固定完整源参考与中心–上下文坐标；
2. 从源与目标输入估计两套条件修正算子，随后固定差分；
3. 在固定图级差分上，用全部源标签拟合一个 64 维读出。

| 符号 | 定义 |
|---|---|
| $F_0$ | 已训练并冻结的两层 GINE(64) |
| $m_\mu(G)$ | 冻结的源 Mean 分类分数 |
| $p_{\mathrm{ref}}$ | V3 阶段 S 得到的源条件预测器 |
| $w_{\mathrm{ref}}\in\mathbb R^{64}$ | 源条件关系分类权重 |
| $m_{\mathrm{ref}}(G)$ | 完整冻结源分类分数 |
| $x_v,z_v\in\mathbb R^{64}$ | 完整中心表示、中心输入被替换后的上下文表示 |
| $V_G^+,k_G$ | 有入邻居的有效中心集合及其数量 |
| $\phi(z)\in\mathbb R^{113}$ | 冻结源隐藏特征经源坐标标准化并附加常数项 |
| $A_D\in\mathbb R^{113\times113}$ | 域 D 的上下文二阶矩 |
| $R_D\in\mathbb R^{113\times64}$ | 域 D 的上下文与恢复残差交叉矩 |
| $\Theta_S,\Theta_{ST}$ | 纯源、等权源目标的条件修正算子 |
| $d_{S,T}(G)\in\mathbb R^{64}$ | 同一对算子在图 G 上产生的关系差分 |
| $u\in\mathbb R^{64}$ | 唯一需要分类监督拟合的新增向量 |

### 3.2 固定完整源资产

主实现直接复用 V3 已规范化的阶段 S 资产：按 `(source, seed)` 建立一次的 $F_0$、源坐标、Mean 头、$p_{\mathrm{ref}}$ 与 $w_{\mathrm{ref}}$。不同 target 共用相同资产。

条件预测器仍为无偏置的

$$
p_{\mathrm{ref}}(z)
=z+W_{2,\mathrm{ref}}\operatorname{GELU}(W_{1,\mathrm{ref}}z),
$$

其中 $W_{1,\mathrm{ref}}\in\mathbb R^{112\times64}$，$W_{2,\mathrm{ref}}\in\mathbb R^{64\times112}$。

完整源分数为

$$
m_{\mathrm{ref}}(G)
=m_\mu(G)+w_{\mathrm{ref}}^\top
\mathcal C_G(x,p_{\mathrm{ref}}).
$$

$m_{\mathrm{ref}}(G)$ 必须在当前待预测的整图 G 上计算；它不是源域常数，也不能用 Mean 分数代替。

没有已有源资产时，沿用 V3 的固定源准备配方：源 GINE 训练 200 epochs；Mean logistic 使用 $C=1$、自由截距；冻结主干后，条件 MLP 与关系头按源 BCE 加 0.1 倍图均衡恢复损失训练 100 epochs，batch 64，AdamW，学习率 $10^{-3}$ 余弦下降至 $10^{-5}$，MLP weight decay $10^{-4}$、关系头 decay 为 0，固定末轮。该源准备只读取当前源数据，具体初始化与数据处理沿用既有代码。

源参考可以有判别性，它不必是纯条件均值估计器。**本版的职责分离发生在目标适配阶段；不声称整个源表示学习过程没有使用类别监督。**

主版本使用规范的阶段 S 参考，不从各 transfer 的 B 或 C 中按目标成绩挑选参考。历史该参考的宏 ACC 为 73.287716%，低于 V3-rho0 纯源续训的 73.564450%；这一差异必须保留在结果解释中，不能把历史续训收益算入 V4 起点。

### 3.3 固定图坐标和中心不可见上下文

完整节点表示为

$$
h_v=F_0(G)_v.
$$

沿用已有源图等权统计：节点输入编码的源均值 $\bar a_S$，完整表示的源均值 $\mu_S$，以及完整表示的单一源尺度 $s_S\ge10^{-6}$。

对于每个有效中心 v，只把 v 的节点输入编码替换为 $\bar a_S$，保留其他节点、原图边和边属性，冻结运行 $F_0$，取该中心最终表示 $h_v^-$。不同中心对应不同单中心视图。已有两层 GINE 的精确 cavity 缓存可以继续使用。

定义

$$
x_v=(h_v-\mu_S)/s_S,
\qquad
z_v=(h_v^- -\mu_S)/s_S.
$$

目标域不重估坐标。`noedge` 指条件模块不另加边词典或边关系模块，原 GINE 仍读取图边与已有边属性。

令 $V_G^+$ 是原实现中有入邻居的中心，$k_G=|V_G^+|$。无有效中心的图仍参与源分类和目标预测，只是不参与条件统计。

### 3.4 建立固定非线性条件基底

复用源 MLP 第一层：

$$
t_v=\operatorname{GELU}(W_{1,\mathrm{ref}}z_v)
\in\mathbb R^{112}.
$$

定义对域 D 的图均衡有效节点期望

$$
\mathbb E_D^+[f]
=\frac1{|\mathcal D^+|}
\sum_{G\in\mathcal D^+}
\frac1{k_G}\sum_{v\in V_G^+}f(G,v),
\quad
\mathcal D^+=\{G\in\mathcal D:k_G>0\}.
$$

仅使用源图计算

$$
\mu_t=\mathbb E_S^+[t],
\qquad
s_t=\max\left(10^{-6},
\sqrt{\frac1{112}\mathbb E_S^+[\|t-\mu_t\|_2^2]}
\right).
$$

然后固定

$$
\phi_v=
\begin{bmatrix}(t_v-\mu_t)/s_t\\1\end{bmatrix}
\in\mathbb R^{113}.
$$

采用一个全局源尺度，避免逐方向标准化把源域几乎没有方差的方向放大。源与目标共用 $\mu_t,s_t$。常数项用于吸收条件均值偏差；它在最终图内共变中直接抵消，但仍有助于条件回归。

### 3.5 估计源条件修正

冻结源参考的可观测恢复残差为

$$
e_v=x_v-p_{\mathrm{ref}}(z_v).
$$

先估计源矩：

$$
A_S=\mathbb E_S^+[\phi\phi^\top],
\qquad
R_S=\mathbb E_S^+[\phi e^\top].
$$

解岭回归

$$
\Theta_S
=\underset{\Theta}{\arg\min}\;
\frac1{2d}\mathbb E_S^+
\left[\|e-\Theta^\top\phi\|_2^2\right]
+\frac{\tau}{2d}\|\Theta\|_F^2,
\qquad d=64,
$$

其线性方程为

$$
(A_S+\tau I_{113})\Theta_S=R_S.
$$

首版固定 $\tau=10^{-3}$，包括常数项在内的所有系数都受同一岭惩罚。该值是经源尺度规范后的设计默认值，尚无 V4 实验验证，不称为最优值或零超参数。

统计参照预测器是

$$
p_S^c(z)=p_{\mathrm{ref}}(z)+\Theta_S^\top\phi(z).
$$

$p_S^c$ 只作为条件统计参照，不替换完整源分类分数 $m_{\mathrm{ref}}$。源判别参考与源统计参考承担不同职责。

### 3.6 估计目标数据参与后的条件修正

同样从全部目标输入计算

$$
A_T=\mathbb E_T^+[\phi\phi^\top],
\qquad
R_T=\mathbb E_T^+[\phi e^\top].
$$

域内按图等权，域间固定 1:1：

$$
A_{ST}=\tfrac12(A_S+A_T),
\qquad
R_{ST}=\tfrac12(R_S+R_T).
$$

解

$$
(A_{ST}+\tau I_{113})\Theta_{ST}=R_{ST},
$$

并定义

$$
p_{ST}^c(z)
=p_{\mathrm{ref}}(z)+\Theta_{ST}^\top\phi(z).
$$

这是等权源目标混合输入上的条件估计器，不是纯目标条件均值模型。采用 1:1 是为了保留源上下文的统计支撑，也避免目标图数或节点数直接决定混合权重。

两套估计器使用相同基底、相同目标、相同正则，均不接受适配阶段的类别损失。它们可以在不读取源标签的情况下完成估计；源标签已用于建立冻结基底这一历史事实仍然保留。

数值实现使用 float64 累积矩，对 A 做 $(A+A^\top)/2$ 对称化，用 Cholesky 解线性方程，不显式求逆。源矩和源解按 `(source, seed)` 缓存，各 target 只新增目标矩与混合解。

若某个域没有任何有效中心，条件差分规定为零，返回完整源参考；不从空统计中制造适配量。

### 3.7 用同一个条件算子差分表示所有图

令

$$
\Delta\Theta=\Theta_{ST}-\Theta_S,
$$

$$
\delta p_v
=p_{ST}^c(z_v)-p_S^c(z_v)
=\Delta\Theta^\top\phi_v.
$$

对于每一张源图或目标图，都使用同一个 $\Delta\Theta$。不对源图使用一套映射、目标图使用另一套坐标。

当 $k_G\ge2$ 时，定义图内共变

$$
\mathcal C_G(b,c)
=\frac1{k_G}\sum_{v\in V_G^+}
(b_v-\bar b_G)\odot(c_v-\bar c_G),
$$

其中 $\bar b_G,\bar c_G$ 都是有效中心的图内均值。使用总体型分母 $k_G$，与既有实现一致。$k_G<2$ 时定义共变为 0。

主模型的唯一新增图表示为

$$
\boxed{
d_{S,T}(G)=\mathcal C_G(x,\delta p)\in\mathbb R^{64}.
}
$$

不对 $d$ 再做单位长度归一化、逐维逆方差放大、方差方向硬投影或依赖目标评分的门控。其尺度保持在源坐标中，直接反映估计到的条件响应大小。

如果把第二个域池精确替换为完整源池，矩相同、正则相同，便有 $\Delta\Theta=0$、$d=0$。这是实现的确定性退化性质；仅仅假设源目标来自同一总体，有限样本下不保证差分严格为零。

### 3.8 固定表示后拟合源监督差分读出

计算并缓存所有源图的 $d_i=d_{S,T}(G_i^S)$ 与固定偏置分数 $m_{\mathrm{ref},i}$。冻结前述所有模块后，拟合

$$
\boxed{
m_u(G)=m_{\mathrm{ref}}(G)
+(w_{\mathrm{ref}}+u)^\top d_{S,T}(G).
}
$$

$w_{\mathrm{ref}}$ 作为既有关系坐标的判别参照；$u$ 允许源标签在固定差分上调整用途。它没有保证该参照在目标域一定正确。

训练目标为

$$
\boxed{
\min_{u\in\mathbb R^{64}}
\sum_{i=1}^{N_S}
\operatorname{BCEWithLogits}
\left(m_{\mathrm{ref},i}+
(w_{\mathrm{ref}}+u)^\top d_i,y_i^S\right)
+\frac12\|u\|_2^2.
}
$$

这里是 **BCE 求和加 $\tfrac12\|u\|^2$**，等价于固定 $C=1$ 的 offset logistic 估计。若实现用平均 BCE，则正则系数必须是 $1/(2N_S)$；不能误写成平均 BCE 加 $\tfrac12\|u\|^2$。

不新增自由截距。源 Mean 路径已保留截距，此阶段学习的是条件关系变化的读出。初始化 $u=0$，使用 float64 L-BFGS，最多 1000 次迭代，相对目标函数变化容差 $10^{-9}$、梯度无穷范数容差 $10^{-6}$。容差是数值停止规则，不用验证集或目标评分选择迭代数。

固定特征加正二次惩罚使该优化具有唯一最优解。这里的岭惩罚用于有限样本分类估计；它不能保证没有负迁移，也不能替代目标标签提供的语义信息。

适配阶段的参数学习由两个独立问题组成：条件矩估计与固定特征分类。不存在源 CE 更新 $\Theta$、更新隐藏基底或更新 GINE 的路径。

### 3.9 预测与计算成本

对目标图计算固定源分数、固定条件差分响应及最终分数：

$$
\widehat P(y=1\mid G)=\sigma(m_u(G)),
\qquad
\widehat y(G)=\mathbf1[m_u(G)\ge0].
$$

ACC 使用固定 0.5 概率阈值，AUC 使用连续分数，NLL 使用对应概率。目标标签仅由模型之外的评分过程读取。

在已有节点与上下文缓存之上，条件估计主要是两个 $113\times113$ 矩阵的求解，其中源解可跨目标复用；每个右端为 $113\times64$。类别阶段只有 64 个可训练参数。矩统计可以按图流式累积，不要求把所有节点一次放入内存。

该成本描述是算法结构说明，不是尚未测量的实际运行速度承诺。

### 3.10 完整伪代码

```python
# 已有 source-only 资产；全部冻结。
# encode(G) 返回完整源分数 m_ref、有效中心 x,z。
# p_ref(z)=z+W2_ref @ GELU(W1_ref @ z)。

source = encode_all(source_graphs)
target = encode_all(target_graphs)
if no_valid_centers(source) or no_valid_centers(target):
    return frozen_source_predictions(target)

# 只从源有效中心按图等权计算隐藏特征的均值与单一尺度。
mu_t, s_t = source_hidden_statistics(source, W1_ref, eps=1e-6)

def fixed_rows(graph):
    t = gelu(graph.z @ W1_ref.T)
    phi = concat([(t - mu_t) / s_t, ones_column(len(t))], axis=1)
    residual = graph.x - p_ref(graph.z)
    return phi.astype(float64), residual.astype(float64)

def moments(graphs):
    # k=0 图跳过；每个非空图贡献相同权重。
    A, R, n = zeros((113, 113)), zeros((113, 64)), 0
    for graph in graphs:
        phi, residual = fixed_rows(graph)
        k = len(phi)
        if k == 0:
            continue
        A += (phi.T @ phi) / k
        R += (phi.T @ residual) / k
        n += 1
    if n == 0:
        return None
    return symmetrize(A / n), R / n

S_stats, T_stats = moments(source), moments(target)
if S_stats is None or T_stats is None:
    return frozen_source_predictions(target)

A_s, R_s = S_stats
A_t, R_t = T_stats
tau = 1e-3
theta_s = cholesky_solve(A_s + tau * eye(113), R_s)
theta_st = cholesky_solve(
    0.5 * (A_s + A_t) + tau * eye(113),
    0.5 * (R_s + R_t),
)
delta_theta = theta_st - theta_s

def graph_delta(graph):
    if graph.k < 2:
        return zeros(64)
    phi, _ = fixed_rows(graph)
    delta_p = phi @ delta_theta
    x = graph.x.astype(float64)
    return mean(
        (x - mean(x, axis=0))
        * (delta_p - mean(delta_p, axis=0)), axis=0,
    )

D_s = stack([graph_delta(g) for g in source])
D_t = stack([graph_delta(g) for g in target])
offset_s = source.m_ref + D_s @ w_ref

# 唯一的类别监督拟合；不能反向更新 D_s 或 delta_theta。
def objective(u):
    return bce_with_logits(offset_s + D_s @ u, source_labels).sum() \
           + 0.5 * dot(u, u)

u = lbfgs_minimize(objective, initial=zeros(64), maxiter=1000,
                  ftol=1e-9, gtol=1e-6)
target_scores = target.m_ref + D_t @ (w_ref + u)
```

### 3.11 固定首版配置

| 项目 | 配置 |
|---|---|
| 源参考 | V3 规范阶段 S，按 source×seed 共享，固定末轮 |
| 主干与条件隐藏层 | 原冻结 GINE64；原冻结 64→112 隐藏层 |
| 条件基底 | 源均值中心化、源单一尺度、附加常数项，共 113 维 |
| 域内统计 | 每图等权，图内有效中心等权 |
| 域间统计 | S:T 固定 1:1 |
| 条件岭系数 | τ=10⁻³，含常数项 |
| 图级表示 | 64 维中心化共变差分 |
| 类别读出 | offset logistic，固定 C=1，新增 u 为 64 维，无自由截距 |
| 适配主干或隐藏层更新 | 无 |
| 额外阶段 A 学习率、epochs | 无；仅线性求解与凸读出收敛 |
| 分数软约束与 γ 搜索 | 无 |
| 验证集与跨域 CV | 无 |
| 目标标签预算 | K=0 |

τ、C、1:1 混合、已有源训练配方都是明确的设计选择。减少调参不等于没有超参数。

### 3.12 结果解释必须保持的参照

V4 中将目标池替换为同一完整源池时，$d=0$，模型严格返回 $m_{\mathrm{ref}}$。因此 C 相对该退化结果的提升，包含目标条件表示与新增读出的整体作用，不能直接沿用 V3 的“两个都有非零适配分支、只替换第二池”的净效应含义。

主实验中应保留一个同为 64 维、采用同一个 offset logistic 规则的非零纯源表示：

$$
d_{S,\mathrm{corr}}(G)
=\mathcal C_G\bigl(x,\Theta_S^\top\phi\bigr).
$$

该对照只用源统计，源标签训练同容量的 u；它回答“相同类别读出是否仅凭源条件修正已经足够”。它是结果归因所需的模型定义，不增加新的诊断损失或训练分支。它也不是完美匹配全部特征分布的因果对照，报告中应按实际含义命名。

已有 V3-rho0 的 B/C 与 V3-reg 分数继续作为历史性能参照，不用目标成绩从多个 V4 配方中挑出主模型。

### 3.13 已知适用边界

**条件估计变化不等于真实条件分布变化。** 固定有限基底、正则和有限样本下，单纯上下文频率变化也会改变最佳回归系数。本文使用“目标数据引起的条件估计变化”，不宣称识别了真实机制或因果因素。

**局部条件不变时，目标分支可能接近零。** 若 size shift 主要改变子结构出现频率、图级组合或绝对计数，而局部中心–上下文规律基本不变，本方法未必提供额外增益。完整源参考仍读取目标原图，但这不代表目标适配分支解决了计数或组合偏移。

**类别含义仍需要源支持。** 某个差分方向若在源图上几乎不变化、在目标图上却很大，源标签就不能可靠识别其类别作用。固定 $w_{\mathrm{ref}}$ 和岭惩罚只提供归纳偏好，不能补充缺失的目标类别信息。

**固定基底限制了新关系的表达。** V4 不学习源隐藏层未包含的目标非线性关系，因此不是当前冻结表示的上限模型。

**图内常量条件变化被共变中心化抵消。** 这一限制在 V4 中仍然存在。现有结果没有证明它是主瓶颈，首版不额外引入条件似然比、全协方差或图规模分支。完整源 Mean 路径仍然保留。

**概率损失与分类排序分开判断。** 固定特征学习消除了适配阶段的共同移动，并不保证 NLL、ACC、AUC 同时改善。不能用单个 NLL 门槛替代目标任务性能。

V4 的具体研究承诺是消除适配阶段“条件统计由类别损失同时改写”的路径，使目标输入的作用有固定定义。它是否提供足够有用的图级迁移信号，仍然是需要由实现结果回答的问题。
