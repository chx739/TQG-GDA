# CELA v4 研究设计：解耦强底座与交叉局部子结构的可识别偏移适配

**英文工作名：Decoupled Substructure-Level Identifiable Shift Adaptation (CELA v4)**

**版本日期：2026-12-06（v4.1，已纳入 S8c `ogbg-molhiv` 诊断修正）**

**研究状态：待验证的重构方法设计（本地研究稿，不入库）。本文中的历史结果来自已有实验 S1–S8c；CELA v4 尚无真实数据集训练结果，不将数学恒等式核对或设计判断当作有效性证据。正式立项前必须先通过第 11 节规定的低成本生杀门槛检验。**

---

## 0. 这次迭代的决定

CELA v4 保留 CELA 路线最具原创性的理论核心——**在无标签目标图上对结构偏移参数 $\eta$ 进行无类别依赖的凸可识别估计，并通过贝叶斯规则将其转化为闭式分类后验修正**——同时针对 CELA v3 在 S2–S6b 及机制解剖 S8b/S8c 中暴露出的全部结构性硬伤动三次底层手术：

> **将分类底座与结构偏移模型彻底解耦；用完整图上的“带属性化学基团 $k$ × 跨基团局部结构壳层 $j$”交叉因子替代随机边序前缀与 10 维无属性度对；以尺寸归一化的逐节点似然修正排序作为主方法（`cela_v4_struct`），并放弃在未适配判别概率上盲跑 SLD-EM（已被 S8c 在 `molhiv H3` 证伪），将先验校准改为基于 $\eta^\star$ 倾斜后子结构后验的可选门控模块。**

具体做法包含两个核心模块与一个可选门控校准模块：

1. **强完整图冻结底座**：沿用 S7/S8/S8c 核验过的强源完整图预测器——主对照包括固定 `GINE-meanmax + WL-SVM` 五五开秩融合、单主干冻结 `GINE-meanmax`（以及在 `ogbg-molhiv` 上作为强锚点的单模型 `WL-SVM`）——彻底消除 CELA v3 的前缀起点劣势与 S4a 联合训练竞争；同时支持**先用 CELA v4 修正冻结 GINE 排序、再与 WL-SVM 融合**（针对 S8c 显示 `molhiv H3` 上崩塌的 GINE 拖累直接融合的现象）。
2. **独立完整图交叉子结构偏移模型（主方法核心）**：在完整图每个节点 $v$ 上提取交叉因子对 $(k_v, j_v)$——$k_v$ 为带原子/键属性的 1-hop 化学功能团（携带强类别信号），$j_v$ 为跨化学基团共享的尺寸敏感局部结构壳层词元（环角色 × 邻居度数分布 × 2-hop 球壳密度，共 $J \le 27$ 维）。由独立轻量模块在源图上拟合 $P_S(k, j \mid z_v^{\text{ctx}}, Y)$；在无标签目标图上，组内条件分布 $P_T(j \mid z_v^{\text{ctx}}, k; \eta)$ 严格不依赖未知类别 $Y$，以凸优化唯一估计可识别结构偏移 $\eta^\star$，并通过按节点数 $|V(G)|$ 归一化的闭式对数配分差修正分类排序。
3. **基于 $\eta^\star$ 倾斜子结构后验的门控先验校准（可选，非默认强制）**：S8c 已在 `ogbg-molhiv H3` 实证表明，对未适配判别概率 $p_{\text{base}}$ 直接运行有界 SLD-EM 会因协变量/池化负偏移而反向撞向下界（真实阳性率 3.0%→5.8%，EM 却压到 0.62%）。因此 CELA v4 **彻底弃用未适配 $p_{\text{base}}$ 上的盲目 SLD-EM**，改用已完成结构偏移修正后的 $\eta^\star$-倾斜子结构后验运行正则化有界 EM，并强制受第 11 节先验方向门控约束——若方向检验不通过，则默认固定 $\nu \equiv 0$，仅交付排序修正 `cela_v4_struct`。

适配阶段在无标签目标图上仅学习至多 $J-1 \le 26$ 个结构偏移参数 $\eta$（受连通分量内和为零约束）与（可选）1 个有界先验偏置 $\nu$；另有 2 个在源验证/校准折上预先拟合的标量（底座温度 $\alpha$ 与结构修正缩放 $\beta$）。

本版要检验的唯一核心贡献是：**当结构词元升级为与化学功能团交叉耦合的完整图局部结构壳层，且与强分类底座解耦后，无标签目标图上可识别估计出的 $\eta^\star$ 能否提供方向正确、幅度有效且超出强底座（含 `fixed_fusion` 与 `WL-SVM`）与常规对照的跨规模排序增益（并在通过先验方向检验时改善自然分类）。** 强固定融合本身、独立 GINE/WL 本身以及常规 SLD-EM 先验校准本身，均不作为本文创新点。

---

## 1. 从已有十轮实验（S1–S8c）中保留哪些结论

### 1.1 已有证据与对应设计约束

| 已有实验 | 可以保留的实证结论 | 对 CELA v4 的硬约束 |
| --- | --- | --- |
| **S2**：Mutagenicity 五种子、双划域 [E1] | `CELA zero` 自然 Acc 为节点 69.82%、边 68.72%，落后 `GINE-meanmax`（73.63%/73.04%）约 4 pp；$\eta$ 仅改变 49/9,760 判决（26 纠/23 误，排序 Spearman > 0.997，单步类别信息仅 0.00013–0.00119 nat）；`fit_prior` 矩目标掉出 $[0,1]$（如 `-0.393`，$\gamma=-78.59$），准确率暴跌 6.0–8.4 pp。 | 必须更换弱前缀底座；必须换掉与类别几乎无协方差的 10 维无属性度对词元；必须废除弱结构矩先验反演。 |
| **S3**：Mutagenicity 监督共享 $\eta$ 与去联合损失 [E2] | 节点 P1→P0 开发集上，不限半径监督 $\eta$ 仅将 CELA 从 67.63% 提到 68.67%（+1.04 pp），仍落后源端 `GINE-meanmax`（71.89%）3.2 pp；去掉 $\lambda_g$ 立刻把源验证 Acc 提高 +4.15/+1.38 pp。 | 原版 10 维前缀空间连监督上界都不够高；不能再靠调 $\eta$ 半径或联合权重修补原版 CELA v3。 |
| **S4a / S5**：源损失权重与容量/前缀块消融 [E3][E4] | 降低 $\lambda_g$ 改善源分类但使组内词元 NLL 恶化 13%–54%；报告末尾明确提出“解耦分类与结构参数”的未测干预；减少前缀块可通过减少比较机会制造虚假的 NLL 下降。 | 分类底座与结构偏移模型**必须独立参数化、彻底解耦**；不再把代理词元 NLL 下降本身当成进展。 |
| **S6 / S6b**：`ogbg-molhiv` 规模迁移与排雷 [E5][E6] | H3 大图（$m\in[50,247]$，正类 5.8%，Q5 达 13.6%）上，`CELA zero` 因按 $m$ 累加边似然出现强负向尺寸偏置（Spearman −0.309），ROC-AUC 崩到 0.4503；放开半径监督 $\eta$ 可拉回 0.5899（范数为无标签解的 99 倍），仍低于源端 `全特征 GINE`（0.6111）与 `WL-SVM`（0.6303 / AP 0.2073），且无标签 $\eta$ 翻符号也只有 0.4535。 | 必须取消按边数 $m$ 线性累加（改尺寸归一化）；必须验证无标签 $\eta$ 的**方向**确实指向分类残差，而不是只看存在监督容量。 |
| **S7**：Mutagenicity 强源排序选择 [E7] | Track B 六方向上，固定 50/50 秩融合比 GINE/WL 的等量 Acc 高 1.60/1.87 pp、自然 Acc 高 1.34/1.50 pp；无标签选择器 80/80 回退，监督选择器也没超过固定中点。 | 保留固定 50/50 融合作为强起点参照；不再把动作空间锁在 3 个标量排序之间。 |
| **S8**：目标 WL 图对加权源残差 [E8] | Track B 六方向 `target_contrast`（Nat Acc 73.38% / AUROC 79.70%）在 0/6 对照上成立，与 `source_residual`、`uniform_pair`、`endpoint_brier`、置乱对照几乎重合（差值 $\le 0.05$ pp），$\cos(\Delta\theta, \Delta\theta_{\text{unif}})=0.95\text{–}0.99$，且 6/6 方向上 $\cos(\Delta\theta, \theta_{H^\star}-\theta_S)\in[-0.27,-0.13]$ 全负。 | 仅在窄规模源域 P1 内部做整图图对重加权无法暴露目标规模变化下的判别修正方向。 |
| **S8b**：Mutagenicity $\theta_{H^\star}$ 解剖与核锐度反事实 [E9] | ① P3 为最小图（~14 节点，正类 55%），P0 为最大图（~53 节点，正类 50%），P1 源为中大图（~31 节点，正类 34%）；② P3 上冻结 `L1_mean` 内部存在 **+4.6 至 +6.5 pp AUROC** 的高维线性旋转空间，而非偏置、`size_affine` 或 4 块标量失衡；③ 无标签 `zscore/CORAL` 因忽视 33%→55% 先验偏移导致 Nat Acc 暴跌 −4 至 −8 pp；④ 即使把 WL 核锐化到 TV=0.99，Spearman 仍≈0，且折外全知源图对加权 `w_oracle_cv` 在 5/6 方向 AUROC 仍低于固定融合。 | **彻底关闭** P1 整图图对重加权与无先验边缘对齐路线；任何新方法必须同时尊重**剧烈先验偏移**与**局部子结构跨规模重组**两个物理事实。 |
| **S8c**：`ogbg-molhiv` 线性上限解剖与跨规模退化诊断 [E10] | ① **H3 升规模（$V\in[29,213]$，正类 5.80%，Q5 达 13.78%）存在巨幅可恢复线性空间**：`full_gine`（0.6111）与 `strict_gine`（0.5280）表面暴跌 20–25 pp，但冻结 512 维表示上的折外线性上限分别达 **0.8162（AP 0.402）** 与 **0.7979（AP 0.383）**（追平/超越 `H1 val`），且在 Q5 内部同样暴涨 +22 至 +30 pp，全 $H$ 修正方向与原 GINE 呈强负相关（−0.31 至 −0.48）；② **H0 降规模（$V\in[2,18]$，仅 56 阳性）无明显线性残差空间**（−0.4 至 +0.3 pp），且 WL $h=3$ 未见能量达 **37.13%**（显著高于 H3 的 **23.39%**；H3 在 $h=2$ 上 94.5% 能量位于源支持内）；③ 边缘对齐（`center/zscore/CORAL/block_zscore`）全线无效（ΔAUC $\in[-0.019,+0.004]$）；④ **未适配 `p_base` / `gine_raw` 上的有界 SLD-EM 在 H3 反向崩塌至下界 0.00615**（因 `L0_max/L1_max` 负漂移拉低 $\mathbb{E}_A[p_S]$ 至 0.020–0.028，EM 把协变量负偏移误判为阳性率暴跌）；⑤ 换源池化 `q90` 仅救 `strict_gine/H3`（+8.8 pp 单模型）但在 `H0` 掉点，去浅层 `L0` 救 `full_gine/H3`（融合 0.6514 / AP 0.2189 超 WL）；⑥ `H0/H3` 上盲 50/50 融合因 GINE 崩塌未能超越单模型 `WL-SVM`（0.7225 / 0.6303）。 | ① 跨数据集确立“**最严重崩塌方向（P3 / H3）均由冻结表示内高维条件线性头方向错位引起，而非编码器表达力丢失**”；② H3 局部子结构支撑重合度高（$h=2$ 94.5%、$h=3$ 76.6%），支持在 H3 上检验局部子结构偏移适配，同时承认 H0 存在真实小图局部 OOD 上界；③ **正式废除在未适配判别概率 $p_{\text{base}}$ 上盲跑 SLD-EM 的方案**；④ 在 `molhiv` 上同时以 `WL-SVM` 与 `fixed_fusion` 为双锚点，并单测“先适配 GINE 再与 WL 融合”。 |

### 1.2 从 CELA v3 到 CELA v4 到底改变了什么学习关系？

CELA v3 失败并非因为“贝叶斯可识别倾斜”在逻辑上有错，而是因为**把该框架装在了一套与化学类别几乎解耦、且随边数爆炸的载体上**：

| 维度 | CELA v3（S1–S6b） | CELA v4（本设计，v4.1） |
| --- | --- | --- |
| 分类底座 | 4 块随机边序前缀模型（比强基线弱 4–18 pp） | **解耦冻结强完整图底座**（固定 50/50 融合 / 单主干 GINE / 先适配 GINE 再融 WL） |
| 联合训练冲突 | 共享主干同时优化 CE + 边生成 NLL（S4a 冲突） | **独立结构模块**，不反传任何结构损失到分类主干 |
| 观测单元与排列 | 随机边序前缀，需 4–8 次排列蒙特卡洛平均 | **完整图逐节点局部子结构**，严格排列不变、零排列方差 |
| 类别组 $k$ 与结构词元 $j$ | 粗 5 类点对 × **10 维无属性度对**（类别信号 0.0001 nat） | **带属性 1-hop 化学功能团 $k$** × **跨基团局部结构壳层 $j$**（强化学-结构耦合） |
| 尺度聚合 | 对全部 $m$ 条边直接求和（H3 大图爆炸） | **按节点数 $|V(G)|$ 归一化均值**，对图复制严格尺度不变 |
| 先验偏移 $\nu$ | 弱前缀结构矩反演（易越界发散至 −78.59） | **弃用未适配 $p_{\text{base}}$ 盲目 SLD-EM（S8c 证伪）**；主方法 $\nu\equiv 0$ 专攻排序，可选在 $\eta^\star$-倾斜子结构后验上运行门控有界 EM |

必须诚实说明：上述六项改造清除了 CELA v3 已知的工程与数学障碍，但**尚未证明**在真实分子数据集上，无标签目标壳层偏移 $\eta^\star$ 给出的方向一定与真实分类残差同向。因此第 11 节将先执行前置低成本生杀门槛检验（Gate 1 + Gate 2a，外加可选先验方向体检 Gate 2b）。

---

## 2. Research question 与 motivation

### 2.1 主研究问题

> **在图规模迁移同时引发局部结构组成偏移与类别先验偏移时，能否将强完整图分类器与可识别局部子结构偏移模型解耦，通过无标签目标图估计“化学功能团 × 局部结构壳层”交叉因子上的偏移 $\eta$ 与受限先验偏移 $\nu$，从而以闭式贝叶斯更新稳定改善目标排序与自然分类？**

英文表述：

> Under size-induced graph domain shift with concurrent structural and label-prior shifts, can a decoupled complete-graph substructure model—factorizing attributed chemical motifs and cross-group local structural shells—identifiably estimate target structural shift $\eta$ and bounded prior shift $\nu$ from unlabeled target graphs to yield reliable closed-form Bayesian improvements over strong source predictors?

这个问题对应三个刚性要求：

1. **严格可识别且不依赖目标标签**：$\eta$ 的估计目标必须在给定观测化学基团 $k$ 时严格消去未知类别 $Y$，形成凸优化问题，无需任何目标伪标签。
2. **非退化的强化学-结构耦合**：$k$ 与 $j$ 必须构成**交叉（非嵌套）因子**，既保证词元比较图连通，又使 $P_S(k\mid Y=1)-P_S(k\mid Y=0)$ 与 $P_S(j\mid k)$ 均具有非微弱差异，避免重演 CELA v3 的 0.0001 nat 信号塌缩。
3. **跨规模尺度安全与先验解耦**：结构修正项必须对图规模放大保持有界（不随边数 $m$ 爆炸），先验偏移项必须与排序更新解耦并严格有界（不重演 S2 的 −78.59 爆炸，也不重演 S8b 边缘对齐的先验破坏）。

### 2.2 核心数学洞察：为什么交叉因子 $(k, j)$ 缺一不可？

在指数族倾斜模型中，容易踩入两个相反的数学陷阱：

- **陷阱 1（全局无条件倾斜会完全抵消）**：若在整图统计量 $s(G)$ 上施加跨类共享的全局倾斜 $P_T(s\mid Y=c)\propto P_S(s\mid Y=c)\exp(\eta^\top s)$，其配分函数 $Z_c(\eta)$ 与具体图 $G$ 无关。代入贝叶斯公式后，$\exp(\eta^\top s(G))$ 在 $Y=1$ 与 $Y=0$ 之间**完全约掉**，只剩一个不改变任何排序的全局常数 $-\log(Z_1(\eta)/Z_0(\eta))$。
- **陷阱 2（严格嵌套细化也会退化为零）**：若直接令 $k_v$ 为 1-hop WL 颜色、$j_v$ 为 2-hop WL 颜色，由于每个 2-hop 颜色 $j$ 具有**唯一父颜色** $k=\operatorname{parent}(j)$，词元比较图会分裂为 $K$ 个互不相连的子分量 $\mathcal{J}(1),\dots,\mathcal{J}(K)$。在任一连通分量 $\mathcal{J}(k)$ 内，所有合法配对共享同一个 $k$，导致类别项 $a(z_v^{\text{ctx}},k,c)$ 从分量配分函数中提出并**严格抵消**，最终贝叶斯排序更新恒为零（$\delta_v(\eta)\equiv 0$）！

**结论（非退化交叉因子命题）**：要使跨类共享倾斜 $\eta$ 同时满足 **（a）无标签精确可识别** 与 **（b）产生非零且与具体图相关的排序更新 $\delta_v(\eta)$**，当且仅当：
1. 配分函数依赖于每张图/每个节点的局域上下文 $z_v^{\text{ctx}}$；
2. 类别承载因子 $k_v$ 与域偏移因子 $j_v$ 是**交叉（非嵌套）**的——同一个结构偏移词元 $j$ 必须能在多个不同化学基团 $k_1\neq k_2$ 之间共享出现。

在分子图上，这种交叉结构天然存在：不同的 1-hop 化学功能团 $k$（如芳碳、杂环氮、硝基连接位点、卤素端基、脂肪链碳）可以共同处于相同的局部拓扑/2-hop 壳层环境 $j$（如非环端基小壳层、单环中壳层、稠环大壳层），但不同功能团在各壳层环境下的出现比例 $P_S(j\mid k)$ 差异极大，而图规模从 31 原子变为 14 原子（P3）或 53 原子（P0）时，恰恰剧烈改变了这些局部壳层环境 $j$ 的相对频率。

### 2.3 核心工作假设与适用边界

CELA v4 依赖以下明确的经验假设：

> **结构偏移跨类共享与化学条件近似不变假设**：在给定节点 0-hop 外生上下文 $z_v^{\text{ctx}}$ 与化学基团 $k$ 时，目标域相对于源域的主要结构变化可由跨类共享的壳层词元倾斜 $\eta \in \mathbb{R}^J$ 近似描述（即 $P_T(j\mid z_v^{\text{ctx}},k,Y)/P_S(j\mid z_v^{\text{ctx}},k,Y) \propto \exp(\eta_j)$），而给定 $(z_v^{\text{ctx}}, j)$ 下化学功能团 $k$ 与类别 $Y$ 的条件关联具有可迁移部分。

本设计明确承认边界：
1. 若目标域发生了**纯条件化学机制翻转**（同一化学基团在相同壳层环境下活性/致突变性反转），或局部子结构大量落在源支持集之外（如 S8c 测得 `molhiv H0` 的 WL $h=3$ 未见能量达 37.13%），跨类共享的 $\eta$ 无法识别或覆盖不足。
2. **S8c 已实证否决“直接对未适配判别概率 $p_{\text{base}}$ 跑 SLD-EM”**：在同时存在协变量/池化负偏移与真实先验上升时（如 `molhiv H3` 正类从 3.00% 升至 5.80%，但源分类器平均预测概率跌至 0.020–0.028），基于 $p_{\text{base}}$ 的 SLD-EM 会把协变量偏移误判为先验暴跌并反向锁死在下界。因此先验校准必须在**完成 $\eta^\star$ 结构倾斜补偿后的子结构后验**上执行，且仅作为通过方向门控后的可选模块，绝不与排序主方法（$\nu\equiv 0$）混为一谈。

---

## 3. 方法总览与符号

### 3.1 信息流

~~~mermaid
flowchart TB
    S["源图及真实标签 S, C_S"] --> BASE["冻结强完整图底座 (GINE / WL / 50-50 融合)"]
    S --> STRUCT["独立完整图交叉子结构模型 P_S(k, j | z_ctx, Y)"]
    T["目标无标签图 T"] --> ETA["组内条件凸优化估计可识别 η* (零 Y 依赖)"]
    STRUCT -->|"固定源对数势能 u, a"| ETA
    STRUCT -->|"η* 倾斜后的子结构对数似然比"| NU["可选门控：倾斜子结构后验上的有界 EM 估计 ν*"]
    ETA -->|"η*"| NU
    T --> NU
    BASE -->|"s_base(G)"| BAYES["闭式贝叶斯后验修正"]
    STRUCT -->|"配分差 Δ_struct(G; η*)"| BAYES
    ETA -->|"η*"| BAYES
    NU -->|"可选 ν* (默认 0)"| BAYES
    BAYES --> PRED["主输出：排序分数 s_struct；可选：校准分数 s_full"]
~~~

关键信息隔离：
- 强底座与交叉子结构模型完全分离，各自只在源图训练、随后冻结，绝不反向传播目标损失；
- $\eta^\star$ 与 $\nu^\star$ 仅访问无标签目标适配池 $\mathcal{T}$（不读取任何目标标签）；
- 推理新图时，只需一次前向计算 $s_{\text{base}}(G)$ 与节点级配分差 $\Delta_{\text{struct}}(G;\eta^\star)$，无排列抽样、无图对搜索。

### 3.2 主要符号

| 符号 | 含义 |
| --- | --- |
| $\mathcal{S}=\{(G_i^s,y_i^s)\}_{i=1}^n$ | 源训练图及真实二分类标签 $y\in\{0,1\}$ |
| $\mathcal{C}_S$ | 独立源校准/验证折（拟合 $\alpha, \beta$ 与选结构模型早停） |
| $\mathcal{T}=\{G_a^t\}_{a=1}^m$ | 目标无标签适配图集合（Mutagenicity 中为完整 $A$） |
| $G=(V,E,X,B)$ | 完整图；$X_v$ 为原始离散原子属性，$B_{vu}$ 为原始离散键属性 |
| $s_{\text{base}}(G),\,p_{\text{base}}(G)$ | 冻结强完整图底座的源校准 logit 与概率 |
| $z_v^{\text{ctx}}$ | 节点 $v$ 的 0-hop 外生上下文（绝不泄露边与邻域 $(k_v, j_v)$） |
| $k_v\in\{1,\dots,K\}$ | 节点 $v$ 的带属性 1-hop 化学功能团组（源端 Top-$(K-1)$ 加 `OTHER`） |
| $j_v\in\{1,\dots,J\}$ | 节点 $v$ 的跨基团局部结构壳层词元（源支持词元，目标未见词元单列掩码） |
| $\Omega(X_v)\subseteq\{1,\dots,K\}\times\{1,\dots,J\}$ | 源端观测到的与原子类型 $X_v$ 兼容的合法 $(k,j)$ 支撑集 |
| $u(z_v^{\text{ctx}},k,j),\,a(z_v^{\text{ctx}},k,c)$ | 独立结构模块的组内结构势能与组-类别势能 |
| $\mathcal{G}_{\text{comp}},\,C_1,\dots,C_L$ | 目标组内共现诱导的词元比较图及其连通分量 |
| $\eta\in\mathbb{R}^J$ | 跨类共享的结构壳层偏移向量（每连通分量内均值固定为零） |
| $\delta_v(\eta),\,\Delta_{\text{struct}}(G;\eta)$ | 单节点闭式对数配分差与按 $|V(G)|$ 归一化的图级结构修正 |
| $\beta\ge 0$ | 仅在源校准折 $\mathcal{C}_S$ 上选定或固定的结构修正缩放系数 |
| $\pi_S,\,\pi_T^\star,\,\nu^\star$ | 源先验正类比例、基于 $\eta^\star$-倾斜子结构后验的有界 EM 目标先验估计与可选对数先验偏置 |

---

## 4. 解耦的强完整图分类底座

### 4.1 主底座、单主干对照与“先适配再融合”口径

吸取 S2–S8c 的教训，CELA v4 不再让结构生成模型兼任分类主干，直接复用经过严格验证的强完整图底座，并按数据集特点明确三种对照口径：

- **主底座（强融合起点，`fixed_fusion`）**：冻结 S7/S8/S8c 的 `gine_meanmax` 与 `wl_svm` 固定 50/50 经验中秩融合 $r_0(G)$（Mutagenicity 完整保留既有参考映射、边界截点 $t_0$ 与同分规则 $b_0(G)$；`molhiv` 沿用 S8c 以无标签目标池 $A$ 作经验秩参考池、以 `H1 val` 拟合 Platt 校准），得到基础 logit：
  $$s_{\text{base}}(G) = \alpha^\star\big[r_0(G) - t_0\big], \qquad p_{\text{base}}(G) = \sigma\big(s_{\text{base}}(G)\big).$$
- **单主干底座对照（`cela_v4_gine_only`）**：在冻结单模型 `gine_meanmax`（`molhiv` 同时覆盖 `full_gine` 与 `strict_gine`）上运行完全相同的 CELA v4 结构修正，检验不依赖 WL 融合时能否直接拉回 GINE 的跨规模崩塌（尤其 `molhiv H3` 上 0.528 / 0.611 → 0.80+ 的巨幅空间）。
- **先适配 GINE 再与 WL 融合（`cela_v4_gine_then_wl`）**：S8c 发现 `molhiv` 上单模型 `WL-SVM`（`H0` 0.7225、`H3` 0.6303）强于直接 50/50 融合（因为未适配 GINE 在 `H3` 崩塌拖累了融合），但二者在 $A$ 上秩相关仅 0.22–0.35（互补性极强）。因此新增先用 $\beta\Delta_{\text{struct}}(\cdot;\eta^\star)$ 修正 GINE、再用目标池 $A$ 经验秩与冻结 WL 做 50/50 融合的对照，并以 `WL-SVM` 与 `fixed_fusion` 同为硬标尺。

### 4.2 可选扩展：尺寸解耦的局部子结构 MIL 底座（作为消融，不混入主版本）

S8b 发现 Mutagenicity `P0`（53 原子）上计数敏感的 `sum` 池化可显著优于 `mean_max`（`edge/P0` AUROC +1.05 pp / Acc +3.76 pp），而 S6b 发现 `molhiv H3` 上活性比例随边数单调上升（3%→13.6%）。这指向分子毒效团/药效团的 **Noisy-OR 多示例（MIL）** 机制：
$$p_{\text{MIL}}(G) = 1 - (1 - \pi_0)\prod_{v\in V(G)}\big(1 - \sigma(g_\psi(u_v))\big),$$
其中 $u_v\in\mathbb{R}^{64}$ 为冻结 GINE 末层节点嵌入。为保证归因纯粹，**主版本 CELA v4 不替换强底座**；MIL 底座仅作为独立消融项单列，避免把“换源底座带来的域泛化增益”误算成“目标无标签适配增益”。

---

## 5. 完整图交叉局部子结构模型（替代前缀边序与 10 维度对）

### 5.1 严格无泄露且尺度有界的 0-hop 外生上下文 $z_v^{\text{ctx}}$

对完整图 $G=(V,E,X,B)$ 的每个节点 $v\in V(G)$，定义纯 0-hop 外生上下文：
$$z_v^{\text{ctx}} = \Big[\operatorname{onehot}(X_v)\;\Vert\;\bar{\phi}_0(G)\Big],$$
其中 $\bar{\phi}_0(G)_r = n_{0,r}(G)/|V(G)|$ 为整图的 0-hop 原子类型频率向量（基于源训练集原子词表外加 `OTHER_ATOM`）。
- **零泄露保证**：$z_v^{\text{ctx}}$ 仅依赖节点原子集合，**不读取任何边 $E$ 或键类型 $B$**，与 CELA v3 中 `prior_logits` 所用外生信息属于同一层级，严格不泄露 $(k_v, j_v)$。
- **有界性与严格图复制不变性**：刻意**不把 $\log(1+|V(G)|)$ 放入 MLP 输入**——在 `ogbg-molhiv` 中源域 `H1` 节点数窄集中在 $[18,23]$（$\operatorname{std}(\log(1+|V|))\approx 0.07$），若放入规模标量，到 `H3`（$|V|=213$）会外推 +33 个标准差导致势能爆炸；去掉规模标量后，$z_v^{\text{ctx}}\in[0,1]^d$ 严格有界，且对 $m$ 倍图复制严格端到端不变。
- **排列不变性**：$z_v^{\text{ctx}}$ 与节点/边存储顺序完全无关，彻底告别 CELA v3 的随机边序抽样与 4/8 次排列集成开销。

### 5.2 交叉因子对 $(k_v, j_v)$ 的确定性构造

所有离散词表均**仅在源训练集 $\mathcal{S}$ 上确定并冻结**：

1. **类别承载因子 $k_v\in\{1,\dots,K\}$（带属性 1-hop 化学功能团）**：
   - 对每个节点 $v$ 计算其确定性 1-hop 带边 WL 签名：
     $$\operatorname{sig}_1(v) = \Big(X_v,\;\operatorname{multiset}\{(B_{vu}, X_u): u\in\mathcal{N}(v)\}\Big).$$
   - 按在源训练集 $\mathcal{S}$ 中的总节点出现频次降序（同频按字典序破平），保留前 $K-1$ 个高频 1-hop 化学功能团，其余归入第 $K$ 类 `OTHER_K`（默认 $K=32$）。
   - 相比 CELA v3 只用 Top-4 原子粗类型的无键点对，1-hop 带边化学功能团直接区分硝基、芳香胺、芳香碳、卤素取代基、脂肪碳等真实毒效/药效基团，携带极强的类别区分度。

2. **域偏移因子 $j_v\in\{1,\dots,J\}$（跨基团局部结构壳层词元）**：
   - 为严格满足第 2.2 节的**交叉非嵌套命题**，$j_v$ 的定义**不显式包含 $X_v$ 或 1-hop 键类型**，而是刻画节点 $v$ 所处的尺寸敏感局部拓扑壳层环境：
     - **环角色 `ring_role(v)`**（3 类，严格排列不变）：对每条无向边 $e=(u,w)$，在删去 $e$ 后的图上做深度截断 $\le 7$ 的 BFS 求最短路 $d_{G\setminus e}(u,w)$；记满足 $d_{G\setminus e}(u,w)\le 7$ 的边构成环边子图 $G_{\text{ring}}$（精确等价于位于长度 $\le 8$ 简单环上的边）。节点在 $G_{\text{ring}}$ 中的度数 `d_ring(v)` 定义为：`0`（`d_ring == 0`，非环节点）、`1`（`d_ring == 2`，单环非交汇节点）、`2`（`d_ring >= 3`，稠环/桥环/螺环交汇节点）。该定义完全独立于生成树选法且严格多项式时间。
     - **邻域度数轮廓 `deg_bin(v)`**（3 类）：由 1-hop 邻居平均度数 $\bar{d}_{\mathcal{N}(v)}$（孤立点记 0）按源训练集 $\mathcal{S}$ 的 33% / 67% 分位点分箱为 `{low, mid, high}`。
     - **2-hop 球壳规模 `shell2_bin(v)`**（3 类）：由节点 $v$ 的 2-hop 邻域节点总数 $|\mathcal{N}_{\le 2}(v)|$ 按源训练集 $\mathcal{S}$ 的 33% / 67% 分位点分箱为 `{small, mid, large}`。
   - 三者笛卡尔积最多 $3\times 3\times 3 = 27$ 个离散壳层词元；保留在源训练集 $\mathcal{S}$ 中出现次数 $\ge 20$ 的词元作为源支持词表 $\{1,\dots,J\}$（默认 $J\le 27$）。
   - **目标未见/低支持壳层保护**：若目标图中某节点 $v$ 的壳层词元不在 $\{1,\dots,J\}$ 中，或 $(k_v, j_v)$ 不在源端该原子类型合法支撑集 $\Omega(X_v)$ 中，则该节点标记为 `out_of_support`——既不参与 $\eta$ 估计，也在推断时贡献 $\delta_v(\eta)=0$（拒绝外推到源端从未见过的结构支撑，遵循 S8 §5.2 原则）。

3. **合法支撑集 $\Omega(X_v)$**：
   - 记录源训练集 $\mathcal{S}$ 中与原始原子类型 $X_v$ 共同出现过的所有 $(k, j)$ 配对，记为 $\Omega(X_v)$；对每个 $(X_v, k)$，记合法壳层集合为 $\mathcal{J}(X_v, k) = \{j : (k, j) \in \Omega(X_v)\}$。

### 5.3 独立结构模型的精确参数化与源训练

在节点 $v$ 处，独立结构模型（一个两层 MLP，隐藏维度 64，完全不共享分类底座参数）输出两项势能：
- **组内结构势能** $u(z_v^{\text{ctx}}, k, j)\in\mathbb{R}$（对 $(k,j)\notin\Omega(X_v)$ 置 $-\infty$）；
- **组-类别势能** $a(z_v^{\text{ctx}}, k, c)\in\mathbb{R}$（**严格只依赖 $(z_v^{\text{ctx}}, k, c)$，不依赖 $j$**；对每组零均值中心化 $\sum_c a(z_v^{\text{ctx}}, k, c)=0$ 消去冗余平移）。

源域节点级联合条件分布为：
$$P_S\big(k_v=k,\; j_v=j \mid z_v^{\text{ctx}}, Y=c\big) = \frac{\exp\big(u(z_v^{\text{ctx}}, k, j) + a(z_v^{\text{ctx}}, k, c)\big)}{\sum_{(k',j')\in\Omega(X_v)}\exp\big(u(z_v^{\text{ctx}}, k', j') + a(z_v^{\text{ctx}}, k', c)\big)}.$$

**源训练目标（在 $\mathcal{S}$ 上优化，按 $\mathcal{C}_S$ 联合交叉熵早停，完全不影响冻结强底座）**：
$$\mathcal{L}_{\text{struct}}(\psi) = \frac{1}{|\mathcal{S}|}\sum_{(G,y)\in\mathcal{S}}\left[ \underbrace{-\frac{1}{|V(G)|}\sum_{v\in V(G)}\log P_S\big(k_v, j_v \mid z_v^{\text{ctx}}, Y=y\big)}_{\text{尺寸归一化节点条件 NLL}} + \mu_{\text{cls}}\,\underbrace{\operatorname{CE}\Big(\sigma\big(\bar{\ell}_S(G)\big),\, y\Big)}_{\text{保证 } a \text{ 携带强真实类别判别力}} \right]$$
其中 $\bar{\ell}_S(G) = \frac{1}{|V(G)|}\sum_{v\in V(G)}\log\frac{P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=1)}{P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=0)} + \operatorname{logit}(\pi_S)$，默认 $\mu_{\text{cls}} = 1.0$。

**为什么这里加 $\mu_{\text{cls}}$ 不会重演 S4a 的冲突？**
因为这个轻量 MLP **不充当分类底座**！它的唯一职责是学好两件事：（i）准确的组内结构分布 $P_S(j\mid z_v^{\text{ctx}},k)$ 供无标签估计 $\eta$；（ii）强且校准的组-类别势能 $a(z_v^{\text{ctx}},k,c)$ 使 $(k,j)$ 协方差足够强。强底座 `GINE + WL` 全程冻结，丝毫不受影响。

---

## 6. 无标签目标适配：可识别 $\eta^\star$ 与有界 $\nu^\star$ 的解耦估计

### 6.1 可识别结构偏移 $\eta^\star$ 的无标签凸估计

在目标域施加跨类共享壳层倾斜 $\eta\in\mathbb{R}^J$：
$$P_T\big(k, j \mid z_v^{\text{ctx}}, Y=c; \eta\big) = \frac{\exp\big(u(z_v^{\text{ctx}}, k, j) + a(z_v^{\text{ctx}}, k, c) + \eta_j\big)}{Z_c(z_v^{\text{ctx}}; \eta)}.$$

**精确类别消去恒等式**：给定节点 $v$ 的观测 $(z_v^{\text{ctx}}, k_v=k)$，$a(z_v^{\text{ctx}}, k, c)$ 在分子分母严格抵消：
$$P_T\big(j_v=j \mid z_v^{\text{ctx}}, k_v=k, Y=c; \eta\big) = P_T\big(j_v=j \mid z_v^{\text{ctx}}, k_v=k; \eta\big) = \frac{\exp\big(u(z_v^{\text{ctx}}, k, j) + \eta_j\big)}{\sum_{j'\in\mathcal{J}(X_v,k)}\exp\big(u(z_v^{\text{ctx}}, k, j') + \eta_{j'}\big)}.$$

**连通分量与 Helmert 规范固定**（继承 CELA v3 的精确可识别实现）：
1. 仅使用目标无标签图 $\mathcal{T}$ 中的有效支撑节点（满足 $(k_v,j_v)\in\Omega(X_v)$ 且 $|\mathcal{J}(X_v,k_v)|\ge 2$）。
2. 构建词元比较图 $\mathcal{G}_{\text{comp}}$：若某有效目标节点的合法集合 $\mathcal{J}(X_v,k_v)$ 同时包含词元 $j_1, j_2$，则在 $j_1, j_2$ 间连边。将其分解为连通分量 $C_1,\dots,C_L$；单点分量 $|C_\ell|=1$ 无可识别方向，直接固定 $\eta_j=0$。
3. 对每个 $|C_\ell|\ge 2$ 的分量构造正交 Helmert 基 $H_\ell \in \mathbb{R}^{|C_\ell|\times(|C_\ell|-1)}$（满足 $H_\ell^\top H_\ell = I$ 且 $\mathbf{1}^\top H_\ell = 0$），拼成块对角基 $H$，令 $\eta = H\zeta$，自动满足每个连通分量内 $\sum_{j\in C_\ell}\eta_j = 0$。

**图等权、尺寸归一化的严格凸目标**：
$$\zeta^\star = \arg\min_{\zeta} \frac{1}{|\mathcal{T}_{\text{eff}}|}\sum_{G\in\mathcal{T}_{\text{eff}}} \frac{1}{|V_{\text{eff}}(G)|}\sum_{v\in V_{\text{eff}}(G)} \Big[-\log P_T\big(j_v \mid z_v^{\text{ctx}}, k_v; H\zeta\big)\Big] + \frac{\rho_\eta}{2}\|\zeta\|_2^2.$$
- 每张目标图通过 $1/|V_{\text{eff}}(G)|$ 等权贡献，防止个别超大图垄断 $\eta$ 估计；
- 目标函数关于 $\zeta$ **严格凸**，采用 float64 解析梯度 + L-BFGS-B（`gtol=1e-8`, `ftol=0`, `maxiter=200`）求得唯一全局最优 $\eta^\star = H\zeta^\star$；
- 同时计算并记录目标 Fisher 信息矩阵 $I(\eta^\star)$ 在 Helmert 子空间中的最小正特征值与条件数，用于诊断可识别强度。默认岭正则 $\rho_\eta = 0.01$（绝不根据目标标签搜索）。

### 6.2 可选门控：基于 $\eta^\star$-倾斜子结构后验的有界先验估计 $\nu^\star$（v4.1 关键修正）

**为什么必须废弃 v4.0 的“在未适配 $p_{\text{base}}$ 上运行 SLD-EM”？**
S8c 在 `ogbg-molhiv` 上给出了决定性反例：在 `H1→H3` 上真实阳性率翻倍（3.00% → 5.80%），但源 GINE 的 `L0_max`/`L1_max` 块在升规模时发生负漂移，导致源校准概率均值 $\mathbb{E}_A[p_{\text{base}}]$ 反向跌至 `0.020–0.028 < 0.030`。在该未适配概率上运行有界 SLD-EM（Saerens et al., 2002 [P10]）时，三种变体（`gine_em_raw`、`gine_em_temp`、`fusion_em`）全部反向递归直至撞死在下界 `0.00615`（$\delta = -\ln 5$），反而使 NLL 从 `0.2496` 恶化到 `0.3193`。

**v4.1 的修正方案（结构倾斜补偿后再估先验 + 严格门控）**：
1. **将排序主方法与先验校准彻底解耦**：CELA v4 主方法为纯结构排序修正 `cela_v4_struct`（$\nu \equiv 0$），完全不依赖先验估计。
2. **仅在已完成 $\eta^\star$ 倾斜补偿的子结构模型后验上运行正则化有界 EM**：
   对每张无标签目标图 $G\in\mathcal{T}$，计算独立结构模块在 $\eta^\star$ 倾斜下的尺寸归一化校准对数似然比：
   $$\tilde{\ell}_{\text{tilted}}(G;\eta^\star) = \beta_{\text{cal}}\Big[\bar{\ell}_S^{\text{zero}}(G) + \Delta_{\text{struct}}(G;\eta^\star)\Big] + b_{\text{cal}}, \qquad p_{\text{tilted}}(G;\eta^\star) = \sigma\big(\tilde{\ell}_{\text{tilted}}(G;\eta^\star)\big),$$
   其中 $(\beta_{\text{cal}}, b_{\text{cal}})$ 为第 7.2 节在源校准/验证折上拟合的源端校准参数。与未适配的 $p_{\text{base}}$ 不同，$p_{\text{tilted}}(G;\eta^\star)$ 已经通过 $\Delta_{\text{struct}}(G;\eta^\star)$ 吸收了目标壳层结构偏移 $\eta^\star$；在结构模型近似正确的理想情形下，剩余分布偏移更接近纯标签偏移。
3. 在 log-odds 空间执行数值稳定的正则化有界 EM（避免 $0/0$ 下溢）：设 $\pi_S$ 为源正类比例、$l_S = \operatorname{logit}(\pi_S)$、最大先验赔率比截断 $M_\pi = 5$（即 $\nu \in [-\ln 5, +\ln 5]$，对应 $\pi\in[\pi_{\min}, \pi_{\max}]$），初始化 $\pi^{(0)} = \pi_S$，迭代更新：
   $$q^{(t)}(G) = \sigma\!\Big(\tilde{\ell}_{\text{tilted}}(G;\eta^\star) + \operatorname{logit}(\pi^{(t)}) - l_S\Big), \qquad \pi^{(t+1)} = \operatorname{clip}_{[\pi_{\min},\, \pi_{\max}]}\!\left(\frac{\frac{1}{|\mathcal{T}|}\sum_{G\in\mathcal{T}} q^{(t)}(G) + \kappa\,\pi_S}{1 + \kappa}\right).$$
   默认 $\kappa = 0.05$，收敛容差 $10^{-10}$、上限 500 步，得 $\nu^\star = \operatorname{logit}(\pi_T^\star) - l_S$。
4. **硬门控降级条款**：该可选先验模块必须在第 11.1 节 **Gate 2b（先验方向体检）** 中证明自己能正确分辨 `molhiv H0`（1.82%）< `H1`（3.00%）< `H3`（5.80%）及 Mutagenicity `P1`（34%）< `P0`（50%）/`P3`（55%）的真实先验方向；若仍发生反向偏置，则正式版本强制停用 $\nu^\star$（固定 $\nu \equiv 0$），绝不把错误的先验偏移写进论文主张。同时在消融中保留 `base_plus_em`（未适配 $p_{\text{base}}$ 的 SLD-EM）作为反面对照。

---

## 7. 闭式贝叶斯后验修正与推断

### 7.1 分量条件闭式配分差 $\delta_v(\eta^\star)$

对任意待测图 $G$ 中的有效节点 $v$（满足 $(k_v, j_v)\in\Omega(X_v)$ 且所在连通分量 $|C(j_v)|\ge 2$），在分量 $C(j_v)$ 内定义类条件配分函数：
$$Z_{c,\,C(j_v)}(z_v^{\text{ctx}}; \eta) = \sum_{\substack{(k',j')\in\Omega(X_v)\\ j'\in C(j_v)}} \exp\big(u(z_v^{\text{ctx}}, k', j') + a(z_v^{\text{ctx}}, k', c) + \eta_{j'}\big).$$

根据精确贝叶斯法则，倾斜后类别 1 相对类别 0 的对数似然比增量为（分子中 $\eta_{j_v}$ 严格抵消）：
$$\delta_v(\eta^\star) = \log\frac{Z_{0,\,C(j_v)}(z_v^{\text{ctx}}; \eta^\star)}{Z_{0,\,C(j_v)}(z_v^{\text{ctx}}; 0)} - \log\frac{Z_{1,\,C(j_v)}(z_v^{\text{ctx}}; \eta^\star)}{Z_{1,\,C(j_v)}(z_v^{\text{ctx}}; 0)}.$$
对 `out_of_support` 或单点分量节点，定义 $\delta_v(\eta^\star) = 0$。

**图级尺寸归一化聚合**：
$$\Delta_{\text{struct}}(G; \eta^\star) = \frac{1}{|V(G)|}\sum_{v\in V(G)} \delta_v(\eta^\star).$$

**三条已核验的关键数学性质**：
1. **规范不变性**：对任意连通分量 $C_\ell$ 施加独立常数平移 $\eta_j \leftarrow \eta_j + c_\ell$（$j\in C_\ell$），$\delta_v(\eta)$ 与 $\Delta_{\text{struct}}(G;\eta)$ **逐节点严格不变**。
2. **图复制尺度不变性**：将一张图所有节点及其局部上下文复制 $m$ 份（模拟规模等比放大），$\Delta_{\text{struct}}(G;\eta)$ **严格不变**，彻底根除 CELA v3 在 `molhiv H3` 上的按边数 $m$ 爆炸问题。
3. **一阶敏感度显式表达**：在 $\eta=0$ 处，
   $$\left.\frac{\partial \Delta_{\text{struct}}(G;\eta)}{\partial \eta_j}\right|_{\eta=0} = -\frac{1}{|V(G)|}\sum_{v\in V(G)} \Big(p_{S,v}(j\mid C(j_v), Y=1) - p_{S,v}(j\mid C(j_v), Y=0)\Big).$$
   只要化学基团 $k$ 与类别 $Y$ 关联强、且不同化学基团 $k$ 在壳层词元 $j$ 上的条件分布差异大，该导数就不再是 CELA v3 的 `0.0001 nat` 微弱噪声。

### 7.2 源校准缩放系数 $\beta$ 与最终推断

由于独立结构模块采用逐节点均值伪似然 $\Delta_{\text{struct}}$，其自然量纲与完整图强底座 $s_{\text{base}}(G)$ 的 logit 量纲可能相差一个常数因子。为此仅在源校准折 $\mathcal{C}_S$ 上检查结构模块的尺度校准：
- 令 $\bar{\ell}_S^{\text{zero}}(G) = \frac{1}{|V(G)|}\sum_{v\in V(G)}\big[\log P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=1) - \log P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=0)\big]$ 为独立结构模块在 $\eta=0$ 时的逐节点平均对数似然比；
- 在 $\mathcal{C}_S$ 上拟合标量温度 $\beta_{\text{cal}} = \arg\min_{\beta \ge 0}\frac{1}{|\mathcal{C}_S|}\sum_{(G,y)\in\mathcal{C}_S}\operatorname{CE}\big(\sigma(\beta\,\bar{\ell}_S^{\text{zero}}(G) + b), y\big) + 10^{-4}\beta^2$；
- 主版本固定以 $\beta = \beta_{\text{cal}}$（将逐节点平均伪似然精确缩放到源端单图 logit 校准量纲，**零目标标签参与**！），同时在诊断表中单列 $\beta=1$ 的无缩放版本作对照。

最终 CELA v4 的两种明确推断口径：
1. **主方法：纯结构适配口径（`cela_v4_struct`，专评排序与防先验错设，默认 $\nu \equiv 0$）**：
   $$s_{\text{struct}}(G) = s_{\text{base}}(G) + \beta\,\Delta_{\text{struct}}(G; \eta^\star).$$
2. **可选门控口径：结构 + 倾斜子结构先验联合口径（`cela_v4_full`，仅在通过第 11 节 Gate 2b 后启用）**：
   $$s_{\text{full}}(G) = s_{\text{base}}(G) + \beta\,\Delta_{\text{struct}}(G; \eta^\star) + \nu^\star.$$
自然判决规则严格沿用 S8 §8.3：$s > 0 \to 1$，$s < 0 \to 0$，精确数值 $s = 0$ 时回退至原强底座完整边界规则 $b_0(G)$；AUROC 与 AP 直接使用连续分数 $s$，不用图 ID 破平。

---

## 8. 完整算法与默认配置

### 8.1 流程伪代码

~~~text
输入：
  源训练图 S、独立源校准/验证折 C_S、目标无标签适配图 T
  冻结强完整图底座（固定 50/50 融合、单主干 GINE 及 WL-SVM 锚点）

[阶段 1：源端准备（零目标访问，除既有参考映射外）]
1. 在 C_S 上拟合底座温度 alpha*，冻结 s_base(G) = alpha*[r0(G) - t0] 与源先验 pi_S。
2. 仅用 S 确定 1-hop 化学功能团词表 (K=32)、局部结构壳层词表 (J<=27，含分位点)
   及原子兼容支撑集 Omega(X)。
3. 在 S 上训练独立轻量交叉子结构模型 (u, a)，按 C_S 联合验证损失早停后冻结。
4. 在 C_S 上拟合结构伪似然校准参数 (beta_cal, b_cal)，冻结 beta = beta_cal。

[阶段 2：无标签目标适配（严禁读取目标标签）]
5. 对 T 中每张图提取 (z_ctx, k_v, j_v)，过滤 out_of_support 节点。
6. 构造目标词元共现比较图 G_comp，分解连通分量 C_1..C_L 与 Helmert 基 H。
7. 若无大小 >= 2 的分量，置 eta* = 0；否则用 L-BFGS-B 求解严格凸组内条件 NLL，得 eta* = H zeta*。
8. （可选，仅 Gate 2b 通过后）计算倾斜子结构后验 p_tilted(T; eta*)，运行正则化有界 EM，得 pi_T* 与 nu*。
9. 保存冻结底座资产、词表/分位点、结构模型权重、eta*、beta、nu* 及 Fisher 诊断。

[阶段 3：单图前向推断（O(|V|)，零排列抽样）]
10. 对新图 G 计算 s_base(G) 与分量条件配分差均值 Delta_struct(G; eta*)。
11. 输出主排序分数 s_struct(G) = s_base(G) + beta * Delta_struct(G; eta*)
    （单主干版另输出 s_gine_struct 与其同 WL 的 50/50 秩融合）
    及可选校准分数 s_full(G) = s_struct(G) + nu*。
~~~

### 8.2 计算复杂度与开销

- **特征提取**：短环检测（长度 $\le 8$ 的简单环，分子图稀疏平均度 $\approx 2.1$）与 2-hop 球壳统计每图耗时 $< 0.2\text{ ms}$，全量 Mutagenicity（4,337 图）约 1 秒，`ogbg-molhiv`（41,127 图）约 10 秒。
- **结构模型训练**：独立 2 层 MLP（输入维 $\le 50$，隐藏维 64），无 GNN 消息传递，单种子训练 50 轮约 3–5 秒，比 CELA v3 的随机边序前缀训练快 **20–50 倍**。
- **目标适配**：$\eta^\star$ 优化维数 $\le 26$，严格凸 L-BFGS-B 约 0.1 秒收敛；SLD-EM 约 0.005 秒收敛。
- **推理**：严格 $O(|V|\cdot \bar{|\Omega|})$，无 8 次排列采样，无 $M\times M$ 图对距离矩阵。

### 8.3 主版本默认配置

| 项目 | 默认值或规则 | 是否由目标标签选择 |
| --- | --- | --- |
| 强完整图底座 | 冻结 GINE-meanmax + WL-SVM 50/50 融合（单主干对照：冻结 GINE） | 否 |
| 底座温度 $\alpha$ | $\mathcal{C}_S$ 拟合，$\alpha\ge 10^{-4}$，岭正则 $10^{-4}\alpha^2$ | 否 |
| 化学功能团数 $K$ | 32（源训练集 Top-31 1-hop 带边 WL 颜色 + `OTHER_K`） | 否 |
| 结构壳层词元 $J$ | $\le 27$（3 环角色 × 3 邻度三分位 × 3 二跳壳三分位，源频次 $\ge 20$） | 否 |
| 上下文 $z_v^{\text{ctx}}$ | 0-hop 原子 one-hot + 图级 0-hop 原子频率（不含 $\log(1+|V|)$，有界且复制不变） | 否 |
| 独立结构模块 | 2 层 MLP（hidden=64），$\mu_{\text{cls}}=1.0$，按 $\mathcal{C}_S$ 早停 | 否 |
| 结构偏移 $\eta$ 正则 $\rho_\eta$ | $10^{-2}$（Helmert 子空间内严格凸 L-BFGS-B） | 否 |
| 伪似然缩放 $\beta$ | $\mathcal{C}_S$ 校准的 $\beta_{\text{cal}}$（对照同时报告 $\beta=1$） | 否 |
| 可选倾斜子结构 EM 正则 $\kappa$ 与赔率比截断 $M_\pi$ | $\kappa=0.05$，$M_\pi=5$（$\nu\in[-\ln 5, +\ln 5]$，仅 Gate 2b 通过后启用；否则 $\nu\equiv 0$） | 否 |

---

## 9. 这版如何回应前几轮（S2–S8c）的问题

1. **回应 S2/S3 弱底座与 S4a 联合训练冲突**：彻底解耦底座与结构模型，强底座全程冻结，从 S7/S8c 验证过的强起点出发，不存在分类与结构 NLL 抢容量的问题。
2. **回应 S2 的 0.0001 nat 弱信号与 $\eta$ 几乎不动判决**：用 32 类带属性 1-hop 化学功能团替代粗 5 类无键点对，用 27 类局部拓扑/2-hop 壳层词元替代 10 维无属性度对，并通过第 2.2 节交叉因子设计保证 $(k,j)$ 强耦合。
3. **回应 S6b `molhiv H3` 随边数 $m$ 爆炸**：用逐节点均值 $1/|V(G)|$ 替代对全部 $m$ 条边求和，已验证对图复制严格不变。
4. **回应 S2 先验反演炸到 −78.59、S8b 边缘对齐毁掉自然准确率、以及 S8c `p_base` SLD-EM 在 H3 反向崩塌**：弃用弱结构矩求根与未适配 $p_{\text{base}}$ 盲目 SLD-EM；主方法固定 $\nu\equiv 0$ 专攻排序，可选先验估计改为在 $\eta^\star$-倾斜子结构后验上运行有界 EM 并受 Gate 2b 方向门控约束。
5. **回应 S8/S8b 源图对重加权的固有天花板与 S8c `molhiv H3` 巨幅旋转空间**：不再局限在窄规模源域 P1 内部重加权整图；目标无标签图 $\mathcal{T}$ 的全部局部壳层分布直接进入 $\eta^\star$ 估计，瞄准 Mutagenicity P3（+5–6.5 pp）与 `ogbg-molhiv H3`（+15–22 pp、且 $h=2$/$h=3$ 源支持重合度高达 94.5%/76.6%）的真实线性旋转空间。

**诚实留存的潜在失效风险**：
- 若目标域的真实误差主要来自**同壳层内的条件化学边界旋转**（即 $P_T(k\mid z_v^{\text{ctx}}, j, Y)$ 本身变了，而非壳层倾斜 $\eta_j$ 所能诱导），则即使 $\eta^\star$ 精准估计了目标壳层偏移，闭式贝叶斯修正 $\Delta_{\text{struct}}(G;\eta^\star)$ 仍可能方向错位或增益微弱。
- 若目标域发生严重局部子结构 OOD（如 S8c 显示 `molhiv H0` 的 WL $h=3$ 未见能量达 37.13%、线性探针本身几乎无额外空间），`out_of_support` 保护机制会使 CELA v4 在该方向接近保持底座不变（这是诚实的适用边界，而非缺陷）。
- 上下文 $z_v^{\text{ctx}}$ 仅含 0-hop 外生特征，表达能力弱于完整图 GNN；若 0-hop 上下文不足以区分源端同类异构分子的局部壳层先验，结构模型可能欠拟合。这些风险必须由第 11 节的前置生杀门槛直接检验，绝不靠口头假设绕过。

---

## 10. 与已有工作的关系及创新边界

| 相关方向与代表工作 | 已有工作做了什么 | CELA v4 的本质区别 |
| --- | --- | --- |
| **CELA v3**（本仓库 S1–S6）[E1][E5] | 共享主干 4 块随机边序前缀模型 + 10 维无属性度对 $\eta$ + 前缀结构矩反演 $\nu$。 | 解耦强底座 + 完整图排列不变 + 交叉化学基团/壳层因子 + 尺寸归一化 + 有界判别式先验校准。 |
| **CoCo**（ICML 2023）[P5] | GNN 与层次图核双分支，通过多视角对比学习拉近跨域图表示。 | CELA v4 不做表征空间对比对齐，不假设边缘特征同分布，而是估计显式低维可识别结构偏移 $\eta$ 做闭式贝叶斯修正。 |
| **SizeShiftReg**（NeurIPS 2022）[P11] / **DISGEN**（ICML 2024）[P6] | 源端图粗化正则或规模-任务表示解耦（偏重域泛化 DG）。 | CELA v4 显式利用目标无标签图 $\mathcal{T}$ 估计目标特定的结构壳层偏移 $\eta^\star$ 与先验偏移 $\nu^\star$。 |
| **Pairwise Alignment**（ICML 2024）[P7] | 节点分类 UDA，用节点伪标签估计类别条件边权与标签偏移。 | 面向独立完整图分类，且 $\eta^\star$ 估计**严格不依赖任何目标伪标签**。 |
| **Matcha**（ICLR 2025）[P12] / **ASSESS**（ICML 2025）[P13] / **PGNDS**（ICML 2025）[P14] | 图测试时适配：调整跳数聚合参数+聚类、子图互信息选样+原型、扩散投影测试图。 | CELA v4 不修改 GNN 主干、不构造原型伪标签、不训练生成式扩散器；核心在于可识别指数族交叉因子与闭式贝叶斯更新。 |
| **SLD-EM / BBSE / RLLS**（Label Shift）[P10][P15] | 在假定 $P_T(X\mid Y)=P_S(X\mid Y)$ 下估计目标先验偏移 $\nu$。 | 常规先验校准只改阈值不改排序，且 S8c 已证明其在混合协变量偏移的 `molhiv H3` 上会反向崩塌；CELA v4 核心排序贡献来自可识别结构偏移 $\eta^\star$，可选先验校准必须建立在 $\eta^\star$ 倾斜补偿后的子结构后验之上。 |

**最尖锐的审稿人质疑将是**：
> 1. 你的收益是不是主要来自强固定融合底座（GINE+WL）或普通的 SLD-EM 先验校准，而可识别结构偏移 $\eta^\star$ 本身几乎没有提供额外的排序增益？
> 2. 换用带属性 1-hop/壳层词元后，无标签结构 NLL 估计出来的 $\eta^\star$ 到底有没有指对分类修正方向，还是依然和 CELA v3 一样与真实分类残差正交？

这两个问题将由第 11 节的生杀门槛与剥离对照正面回答。

---

## 11. 前置低成本生杀门槛与核心归因实验设计

吸取 S2–S8“先造重框架、后做诊断”的教训，CELA v4 强制实行 **两阶段推进：先过极轻量的前置生杀门槛（排序生杀门槛 Gate 1 & Gate 2a，以及可选先验方向体检 Gate 2b），Gate 1 与 Gate 2a 全过再进入全量正式实验；任一排序门槛不过则果断终止 CELA 路线！**

### 11.1 阶段零：前置生杀门槛检验（双数据集同步体检：Mutagenicity Track B + `ogbg-molhiv` S6/S8c）

S8b 与 S8c 已经完成了双数据集基线与上限解剖（已明确 Mutagenicity `P3` 有 +5–6.5 pp、`molhiv H3` 有 +15–22 pp 冻结线性空间，而 `molhiv H0` 线性空间≈0 且局部 OOD 达 37.1%）。在投入全量工程前，直接在 **Mutagenicity Track B 六方向（复用 S8 资产）** 与 **`ogbg-molhiv` H1→H0/H3（复用 S6/S8c 资产，`full_gine`、`strict_gine` 与 `WL-SVM`）** 上用极简脚本跑三项硬检验（显式标注 `[PRE-GATE DIAGNOSTIC]`）：

| 门槛 | 检验内容 | 通过标准（缺一不可） | 未通过的决策 |
| --- | --- | --- | --- |
| **Gate 1：监督上界门槛** | 在独立结构模块上固定 $(u, a)$，允许用 5 折分层 CV 目标标签直接拟合 $\eta_{\text{oracle}}\in\mathbb{R}^{J}$（验证 $s_{\text{base}} + \beta\Delta_{\text{struct}}(\cdot;\eta_{\text{oracle}})$ 与单主干 `gine + Δ_struct` 的折外 AUROC / AP）。 | 在两个数据集存在明确线性空间的困难方向（Mutagenicity `P3`、`molhiv H3`）上，折外排序指标**明确超过强底座**（Mutagenicity 超 `fixed_fusion`，`molhiv H3` 在 `gine_only` 与 `gine_then_wl` 上显著拉回 GINE 并超过 `WL-SVM` 0.6303 / `fixed_fusion` 0.6291）。 | 若连全知 $\eta_{\text{oracle}}$ 都无法打开明显空间，说明当前交叉词元 $(k,j)$ 与 0-hop 上下文容量不足——可先诊断是否因 0-hop 上下文过弱，否则立刻止损。 |
| **Gate 2a：无标签排序方向门槛** | 严格用无标签目标图 $\mathcal{T}$ 求出 $\eta^\star$，计算逐图结构更新 $d(G)=\Delta_{\text{struct}}(G;\eta^\star)$，检验：① 与真实残差的一阶 NLL 下降内积 $\mathbb{E}_H[(y - p_{\text{base}})d]$ 是否**显著为正**并超过图间随机置乱 $d$ 的对照；② $\cos(\eta^\star, \eta_{\text{oracle}})$ 是否为正；③ `cela_v4_struct` 相对强底座的 AUROC / AP 增益方向是否为正。 | 在 Mutagenicity 困难方向 `P3` 与 `molhiv H3` 上，无标签方向与真实残差保持一致为正，且明确优于反向符号 $-\eta^\star$ 与置乱更新对照（同时 `molhiv H0` 不因 OOD 显著退化）。 | 若 Gate 1 通过但 Gate 2a 失败（无标签 $\eta^\star$ 与 $\eta_{\text{oracle}}$ 正交或反向），说明**“无标签结构壳层密度偏移 $\to$ 贝叶斯闭式分类更新”的物理假设在真实分子规模迁移中不成立**——彻底结案 CELA 路线，转向目标域判别式适配（如针对 H3 线性旋转空间的无标签跨视图自训练/子结构不变读出）。 |
| **Gate 2b：倾斜先验方向体检（可选模块门控）** | 用 $\eta^\star$-倾斜子结构后验 $p_{\text{tilted}}(\mathcal{T};\eta^\star)$ 运行第 6.2 节有界 EM，对比无标签估计 $\pi_T^\star$ 与真实目标阳性率（`molhiv H0` 1.82% / `H1` 3.00% / `H3` 5.80%；Mutagenicity `P1` 34% / `P0` 50% / `P3` 55%）。 | 至少准确捕捉跨方向先验升降符号（尤其 `molhiv H3` 必须为正偏移而非像 `base_plus_em` 那样撞死下界 0.00615），且改善 NLL / 自然指标。 | 仅关闭可选先验模块（强制 $\nu \equiv 0$，只保留通过 Gate 1 + 2a 的排序主方法 `cela_v4_struct`），不影响 CELA 排序主张的独立评估。 |

### 11.2 阶段一：全量正式归因对照（仅在 Gate 1 与 Gate 2a 通过后启动）

若门槛通过，在 Mutagenicity（Track B 主轨 + Track A 副轨）、`ogbg-molhiv`（扩展多随机种子）以及**严格未碰过的盲测确认集**（如 `PROTEINS` 及新增分子规模迁移基准）上执行先盲封存、后解封评分的完整归因矩阵：

| 对照键名 | 定义 | 回答的归因问题 |
| --- | --- | --- |
| `gine` / `wl` | 冻结源单模型 | 强外部基线（`molhiv` 上 `WL-SVM` 为硬锚点） |
| `fixed_fusion` | $s_{\text{base}}(G)$（$\eta=0, \nu=0$） | 强融合起点 |
| `base_plus_em` | $s_{\text{base}}(G) + \nu_{\text{base}}^\star$（未适配 $p_{\text{base}}$ SLD-EM，S8c 已证伪） | 剥离常规判别式先验校准的效果与 H3 反向崩塌对照 |
| `cela_v4_struct` | $s_{\text{base}}(G) + \beta\Delta_{\text{struct}}(G;\eta^\star)$（$\nu=0$） | **核心排序归因**：无标签可识别 $\eta^\star$ 本身是否提升 AUROC / AP / 等量 Acc？ |
| `cela_v4_gine_only` | 单主干冻结 `GINE` + $\beta\Delta_{\text{struct}}(G;\eta^\star)$ | 不依赖 WL 融合时，能否直接修复 GINE 在 H3/P3 的跨规模崩塌？ |
| `cela_v4_gine_then_wl` | 先用 CELA v4 适配 GINE，再与冻结 WL 做 50/50 秩融合 | 修复崩塌的 GINE 后，双视图融合能否在 `molhiv H3` 上显著超越 `WL-SVM`？ |
| `cela_v4_full` | `cela_v4_struct` + 倾斜子结构 EM $\nu^\star$（仅 Gate 2b 通过后启用） | **联合校准口径**：排序修正与倾斜先验校准的联合表现 |
| `cela_v4_shuffled_eta` | 对 $\eta^\star$ 在连通分量内随机置乱坐标 | 收益是否真的来自目标壳层对齐方向，而非任意扰动？ |
| `cela_v4_flipped_eta` | 取 $-\eta^\star$（反转无标签方向） | 方向符号检验：确认更新方向为正而非误打误撞 |
| 外部文献标尺 | `CoCo` 核心机制、`Matcha` / `TENT` 轻量 TTA、`ASSESS` 思路对照 | 建立真实文献横向标尺 |

### 11.3 必录机制诊断量与 §11.5 式客观判定表

除主指标（Mutagenicity：Natural Acc / BA / AUROC / 等量 Acc / NLL；`molhiv`：ROC-AUC / AP / NLL）及跨种子同步图簇配对 95% 区间外，必须记录：
1. 词元比较图连通分量数 $L$、有效目标节点覆盖率（非 `out_of_support` 比例）、最小正 Fisher 特征值与条件数；
2. 源校准折上独立结构模块的单独 AUROC 与平均每节点类别信息量（直接与 CELA v3 的 `0.00013–0.00119 nat` 对比！）；
3. $\|\eta^\star\|_2$、$\Delta_{\text{struct}}(G;\eta^\star)$ 的均值/标准差与 `log |V|` 相关性（确认无 $m$-爆炸）、以及 SLD-EM 估计的 $\pi_T^\star$ 与真实目标阳性率对照。

| 观察结果 | 应当得到的研究结论 |
| --- | --- |
| `base_plus_em` 解释了全部自然 Acc 增益，`cela_v4_struct` 无 AUROC / 等量 Acc 提升 | 先验校准有效，但可识别结构偏移 $\eta^\star$ 对排序无额外贡献，不构成 CELA 新主张。 |
| `cela_v4_struct` 与 `shuffled_eta` 或 `flipped_eta` 相当 | 无标签 $\eta^\star$ 未捕获正确分类方向，停止 CELA 路线。 |
| 有效目标节点覆盖率极低（大量 `out_of_support`）且 $\Delta_{\text{struct}}\approx 0$ | 跨规模壳层词表重叠不足，退化为强底座（诚实说明支持边界）。 |
| `cela_v4_struct` 稳定超过 `fixed_fusion`、`shuffled_eta` 与 `flipped_eta`，且在 `cela_v4_gine_only` 上复现，再结合 `cela_v4_full` 改善自然分类与校准，并在未碰过的确认集上成立 | 才足以支持 CELA v4“解耦强底座 + 交叉局部子结构可识别偏移适配”的核心论文主张。 |

---

## 12. 按 ICML 标准，当前设计具备什么、还缺什么

### 12.1 已具备的部分
- **承前启后、动机极硬**：每一处改动（解耦底座、完整图交叉因子、逐节点均值归一化、废弃未适配 `p_base` 盲目 SLD-EM、增设“先适配 GINE 再融 WL”）都精确对应 S2–S8c 的量化证据，没有任何拍脑袋堆砌的模块。
- **双数据集大空间已实证确认**：S8b（Mutagenicity P3 +5–6.5 pp）与 S8c（`ogbg-molhiv H3` **+15–22 pp**，重返 0.80–0.82，且 $h=2$/$h=3$ 源支持重合度达 94.5%/76.6%）共同证明瓶颈在于跨规模线性读出方向错位而非编码器信息丢失。
- **数学结构清晰、原创性突出**：交叉因子非退化命题 + 组内精确类别消去 + Helmert 分量规范不变 + 图复制尺度不变，与主流表征对齐/原型伪标签（CoCo / Matcha / ASSESS）形成清晰的方法论分界。
- **风险控制前置**：先立极低成本生杀门槛（Gate 1 + Gate 2a + Gate 2b），彻底避免再次陷入“先写完大框架跑正式实验才发现假设不成立”的沉没成本。

### 12.2 仍缺的关键证据
- **零 CELA v4 真实实验结果**：Gate 1（监督上界是否真能超过强底座与 `WL-SVM`）、Gate 2a（无标签 $\eta^\star$ 是否真与分类残差同向）与 Gate 2b（倾斜子结构 EM 能否修复 `p_base` SLD-EM 的 H3 反向崩塌）均尚未在真实数据上验证。
- **0-hop 上下文表达力尚待检验**：若 0-hop 上下文 $z_v^{\text{ctx}}$ 过粗，可能需要在不破坏 $(k,j)$ 无泄露边界的前提下评估“留中心掩码外围上下文”作为备选。
- **缺少外部未碰确认集结果**：Mutagenicity `H` 已使用 7 轮，最终论文主张必须在从未参与开发的确认集（如 `PROTEINS`、新增分子规模基准及 `molhiv` 多随机种子）上独立验证。

### 12.3 待检验的候选论文贡献表达（实验支持前仅作假设）
1. 系统剖析规模迁移下生成式前缀结构适配（CELA v3）与源图对重加权（S8）的双重失效机制，并给出交叉因子非退化条件。
2. 提出解耦强底座的完整图交叉子结构可识别偏移模型 CELA v4，在不访问目标标签与目标伪标签的前提下，同时实现尺度不变的闭式结构排序修正与有界类别先验校准。
3. 在多个分子与生物图规模迁移基准上，通过严格剥离底座、纯先验校准、方向置乱/反转对照及外部基线标尺，界定可识别结构偏移适配的有效条件与边界。

---

## 13. 可直接扩写的论文动机段落

Graph size shifts simultaneously alter local topological environments and class prior distributions, causing standard message-passing classifiers, marginal distribution alignment, and naive label-shift calibration to fail in complementary ways: our controlled linear-ceiling diagnostics on Mutagenicity and `ogbg-molhiv` show that frozen GNN encoders retain strong target-domain separability (up to +6.5 pp AUROC on Mutagenicity small graphs and +15–22 pp ROC-AUC on `ogbg-molhiv` large graphs), yet source linear readouts rotate severely under size shift, marginal alignment fails to correct conditional boundary rotation, and standard SLD-EM on unadapted discriminative probabilities even inverts the prior-shift direction when pooling drift depresses predicted probabilities. Prior generative structural-shift adaptation (CELA v3) offers an appealing alternative—estimating an identifiable domain tilt from unlabeled target graphs for closed-form Bayesian posterior correction—yet our diagnostics reveal three structural bottlenecks: (i) joint prefix-order generation degrades the base classifier and amplifies edge-count bias on large graphs, (ii) unattributed degree-pair tokens carry negligible class covariance, and (iii) inverting weak generative moments yields ill-conditioned prior estimates. To isolate whether identifiable structural-shift adaptation can succeed once these bottlenecks are removed, we decouple the structural shift model from a strong frozen complete-graph base predictor and formulate a permutation-invariant, size-normalized conditional model over *crossed* local graph factors—attributed 1-hop chemical motifs ($k$) and cross-group local structural shells ($j$). We show that this crossed factorization is both necessary and sufficient for label-free convex identifiability of the structural shift $\eta$ together with non-trivial, scale-invariant Bayesian ranking updates, while restricting optional bounded prior calibration $\nu$ to the structurally tilted substructure posterior under explicit direction-consistency gating.

---

## 附录 A：多分类与连续属性扩展接口

- **多分类（$C > 2$）**：将组-类别势能扩展为 $a(z_v^{\text{ctx}}, k, c)\in\mathbb{R}^C$（满足 $\sum_{c=1}^C a(z_v^{\text{ctx}}, k, c)=0$）。组内条件分布 $P_T(j\mid z_v^{\text{ctx}}, k; \eta)$ 依然严格不依赖 $Y$，$\eta^\star$ 估计程序完全不变；单节点对数配分修正变为 $C$ 维向量 $\delta_{v,c}(\eta^\star) = -\log\frac{Z_{c,C(j_v)}(z_v^{\text{ctx}};\eta^\star)}{Z_{c,C(j_v)}(z_v^{\text{ctx}};0)}$，逐节点平均后加到底座 $C$ 维 logit $s_{\text{base}}(G)$ 上，正则化 SLD-EM 直接按 $C$ 维概率单纯形更新 $\pi_T\in\Delta^{C-1}$。
- **连续节点/边属性**：对于 `PROTEINS` 或含连续物理化学特征的分子图，强完整图底座继续使用原始连续属性；仅独立结构模型在源训练集 $\mathcal{S}$ 上对连续属性拟合固定离散量化（如源拟合 $k$-means 离散码本）以构造 1-hop 化学功能团 $k_v$，壳层词元 $j_v$ 仍仅依赖拓扑环角色、邻度与 2-hop 球壳，不要求连续属性离散化。

---

## 附录 B：本轮已做的数学与实现约定核对

使用独立合成验证脚本在 float64 合成数组上实际核对了以下 8 项数学性质（全部通过）：

1. **条件类别消去**：对任意 $k$ 与合法支撑 $\mathcal{J}(k)$，$\max|P_T(j\mid k, Y=0;\eta) - P_T(j\mid k, Y=1;\eta)| < 10^{-13}$。
2. **单分量与多分量规范不变性**：对单分量整体平移 $\eta + 3.7$ 以及双不连通分量各自独立平移（$+2.5$ 与 $-4.1$），组内条件分布与 $\delta_v(\eta)$ 变化均 $< 10^{-13}$。
3. **贝叶斯对数似然比精确抵消**：直接计算完整联合对数似然比之差与分量配分差 $\delta_v(\eta)$ 误差 $< 10^{-13}$。
4. **一阶敏感度解析导数**：$\left.\nabla_\eta \Delta_{\text{struct}}\right|_{\eta=0} = -\frac{1}{N}\sum_v (p_{S,v}(j\mid Y=1)-p_{S,v}(j\mid Y=0))$ 与中心有限差分最大误差为 $6.27\times 10^{-11}$。
5. **图复制尺度不变性**：将节点集合整体复制 5 份后，$\Delta_{\text{struct}}$ 误差 $< 10^{-13}$。
6. **组内条件 NLL 解析梯度与精确总体可识别恢复**：Helmert 子空间解析梯度与中心有限差分最大误差 $1.10\times 10^{-10}$；无岭总体交叉熵 L-BFGS-B 精确恢复真值 $\eta_{\text{true}}$，最大绝对误差 $1.23\times 10^{-8}$。
7. **嵌套因子退化反例确认**：若 $j$ 严格嵌套于 $k$（唯一父组），每连通分量仅含单一 $k$，导致 $a(z_v^{\text{ctx}}, k, c)$ 约去且 $\delta_v(\eta)\equiv 0$，印证交叉因子设计的必要性。
8. **正则化有界 EM 先验恢复与严格有界性**：在纯标签偏移合成数据（$\pi_S=0.33 \to \pi_T=0.55$）上恢复 $\hat{\pi}_T=0.5404$；在全 0 与全 1 极端退化后验输入下，$\nu^\star$ 严格保持在有限区间内，不会出现数值发散。**注意**：该合成检验仅验证纯标签偏移极限；S8c 已在真实 `ogbg-molhiv H3` 证明协变量偏移存在时未适配 `p_base` 的 SLD-EM 会反向崩塌，因此正式版本改为在 $\eta^\star$-倾斜子结构后验上执行并须通过 Gate 2b 方向检验。

**上述检查仅验证公式一致性与数值性质，尚未在 Mutagenicity 或 `ogbg-molhiv` 上运行任何 CELA v4 真实训练或门槛检验。**

---

## 参考资料

### A. 本项目已有实验（S2–S8 固定到已推送提交 `f4ef183`，S8b/S8c 为本地归档）

- **E1.** S2：Mutagenicity 单源 P1 与强基线研究复核（`experiments/s2_Mutagenicity单源P1与强基线_20261128/review-p1-001.md`）。
- **E2.** S3：共享结构偏移与源损失诊断（`experiments/s3_共享结构偏移与源损失诊断_20261129/report.md`）。
- **E3.** S4a：源损失权重五种子复验研究解读（`experiments/s4a_Mutagenicity单源P1损失权重五种子复验_20261129/review-s4a-001.md`）。
- **E4.** S5：单源容量与前缀块消融（`experiments/s5_Mutagenicity单源容量与前缀块消融_20261129/report.md`）。
- **E5.** S6：`ogbg-molhiv` 节点规模迁移阶段 B 报告（`experiments/s6_ogbg-molhiv节点规模迁移_20261201/phase-b-report.md`）。
- **E6.** S6b：`ogbg-molhiv` 有标签机制排雷（`experiments/s6_ogbg-molhiv节点规模迁移_20261201/s6b_diagnostics/report-public.md`）。
- **E7.** S7：Mutagenicity 直接估计强源排序的净纠错报告（`experiments/s7_Mutagenicity直接估计强源排序的净纠错_20261202/REPORT.md`）。
- **E8.** S8：Mutagenicity 目标结构对比引导的源监督残差适配报告（`experiments/s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/REPORT.md`，提交 `f4ef183`）。
- **E9.** S8b：Mutagenicity 线性上限解剖与核锐度反事实诊断报告（本地：`experiments/s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/REPORT.md`）。
- **E10.** S8c：`ogbg-molhiv` 线性上限解剖与跨规模退化诊断报告（本地：`experiments/s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/REPORT.md`）。

### B. 相关论文与方法基础

- **P1.** Shervashidze et al. *Weisfeiler-Lehman Graph Kernels*. JMLR, 2011.
- **P2.** Belkin, Niyogi, Sindhwani. *Manifold Regularization: A Geometric Framework for Learning from Labeled and Unlabeled Examples*. JMLR, 2006.
- **P3.** Yehudai et al. *From Local Structures to Size Generalization in Graph Neural Networks*. ICML, 2021.
- **P4.** Huang et al. *Correcting Sample Selection Bias by Unlabeled Data*. NeurIPS, 2006.
- **P5.** Yin et al. *CoCo: A Coupled Contrastive Framework for Unsupervised Domain Adaptive Graph Classification*. ICML, 2023.
- **P6.** Huang et al. *Enhancing Size Generalization in Graph Neural Networks through Disentangled Representation Learning (DISGEN)*. ICML, 2024.
- **P7.** Liu et al. *Pairwise Alignment Improves Graph Domain Adaptation*. ICML, 2024.
- **P8.** Wei et al. *ToAlign: Task-Oriented Alignment for Unsupervised Domain Adaptation*. NeurIPS, 2021.
- **P9.** ICML 2026 Reviewer Instructions（方法质量与证据维度参考）。
- **P10.** Saerens, Latinne, Decaestecker. *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure (SLD-EM)*. Neural Computation, 2002.
- **P11.** Buffelli, Liò, Vandin. *SizeShiftReg: A Regularization Method for Improving Size-Generalization in GNNs*. NeurIPS, 2022.
- **P12.** Bao et al. *Matcha: Mitigating Graph Structure Shifts with Test-Time Adaptation*. ICLR, 2025.
- **P13.** Zhang et al. *Test-time Adaptation on Graphs via Adaptive Subgraph-based Selection and Regularized Prototypes (ASSESS)*. ICML, 2025.
- **P14.** *Test-Time Graph Neural Dataset Search with Generative Projection (PGNDS)*. ICML, 2025.
- **P15.** Lipton, Wang, Smola. *Detecting and Correcting for Label Shift with Black Box Predictors (BBSE)*. ICML, 2018; Azizzadenesheli et al. *Regularized Learning for Domain Adaptation under Label Shifts (RLLS)*. ICLR, 2019.
