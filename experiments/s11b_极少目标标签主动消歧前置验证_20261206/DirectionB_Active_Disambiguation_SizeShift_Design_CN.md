# 方向 B 研究设计：分子图规模偏移下的非可识别性理论与极少目标标签主动消歧适配

**英文工作名：Active Disambiguation and Target-Anchored Source Reweighting under Unidentifiable Molecular Graph Size Shift (AD-SizeShift)**

**版本日期：2026-12-06（v1.0，基于 S1–S10b 全量实证收敛）**

**研究状态：待验证的新范式方法设计（本地研究稿，不入库）。本文严格区分两类事实：① 已经由 S1–S10b 实证坐实的“动机与容量地基”（理论非可识别性、自家 CELA/路线 B 与外部顶会 `TENT/EATA/SAR` 在 0 目标标签下的全线失效，以及 S8c/S10a 有标签 `[DIAGNOSTIC-ORACLE]` 测出的巨额冻结表征与源重加权上限 `0.611 → 0.753 / 0.816`）；② 真正只消耗极少目标标签预算（$K \in \{5, 10, 20, 30, 50\}$，仅从无标签适配池 $A$ 查询、在隔离测试集 $H$ 上评测）的主动消歧与稳健更新算法，**目前尚无任何真实实验收益**，正式立项前必须先通过第 10 节的低成本 $K$-预算探针生杀门槛。**

---

## 0. 这次转向的决定

经过 S1–S10b 共十二轮严格盲测实验，我们在分子图规模偏移问题上拿到了两条看似矛盾、实则指向同一扇门的铁证：

1. **0 目标标签（纯 UDA / TTA）全面撞墙**：无论是生成式指数族倾斜（CELA v3/v4，S2–S9）、三套判别式路线 B 升级载体（化学暴露部分识别、交叉拟合双代理桥、目标 WL 拉普拉斯与节点密度比，S10a），还是外部顶会主流测试时适配（`TENT` / `EATA` / `SAR`，S10b），在强源基线（`GINE-meanmax` / `WL-SVM` / `fixed_fusion`）与精确同节点数 `AUC_{=V}` 口径下，**无一能在纯无标签目标图 $A$ 上产生跨数据集稳定的正向增益**。其数学根源已被我们的**图规模偏移非可识别反例定理**锁定：两个完全共享相同源分布 $P_S(G,Y)$、相同无标签目标分布 $P_T(G)$（且 2-hop 覆盖率达 96.8%、类别先验相同）的世界，在目标域同规模图对上的真实排序可以完全相反。
2. **冻结表征内却躺着巨额可恢复空间（且仅需调整线性读出或源样本权重）**：S8c 证明冻结 512 维 GINE 表征在最难的大分子上迁方向 `ogbg-molhiv H3` 上拥有 **0.611 → 0.816**（`strict_gine`: **0.528 → 0.798**，`Q5` +22 至 +30 pp）的折外线性可恢复上限；S10a 的 `[DIAGNOSTIC-ORACLE]` **`oracle_source_reweight`** 进一步证明，**甚至不需要把目标图标签放进线性分类器训练集，仅仅给源训练集小分子 $S$ 重新赋非负权重**，就能把 `molhiv full H3` 从 **0.631 拉到 0.753**（`Q5` **0.575 → 0.720**，`Q5 =V` **0.595 → 0.735**，AP **0.440**）！

由此引出方向 B 的核心转向决定：

> **正面承认并理论刻画分子图规模偏移下的“纯无标签非可识别性”，将问题正式升级为极低标注预算下的主动规模消歧适配（Active Disambiguation under Graph Size Shift，接轨 `DivDis` ICLR'23、`DFR` ICLR'23、`ATTA/SimATTA` ICLR'24 与 `Category-Aware ADA` ICML）：在绝不微调冻结 GNN 编码器、绝不触碰测试集 $H$ 的前提下，先在无标签目标池 $A$ 上构造“源域高分、目标同规模分歧最大”的低维假设集合（Rashomon / DivDis 集），再用面向极端类别不平衡的复合查询策略仅从 $A$ 中挑出极少量（$K \in \{5, 10, 20, 30, 50\}$，占比 $<0.5\%$）最具消歧价值的大分子查询真实标签，最终以极少标签作为罗盘完成假设集消歧与 KL 正则化源样本重加权 / 锚定线性收缩更新，并在弱漂移域（如 `Mutagenicity`）通过内置安全门控保证零负迁移。**

在真实药物发现与分子筛选场景中，目标大分子候选库往往包含数千至数万个化合物（如 `molhiv H3` 适配池即有 3,000+ 大分子），花费极低成本对其中 **10–30 个**最具结构歧义的代表分子做湿实验测定，来彻底解锁整个大分子库的精准排序，比“0 标签盲猜且数学上不可识别”既更严谨、也更贴合真实科学工作流。

---

## 1. 从已有十二轮实验（S1–S10b）中保留哪些结论

### 1.1 已有证据与对应设计约束

| 已有实验 | 可以保留的实证结论 | 对方向 B 的硬约束 |
| --- | --- | --- |
| **S2–S6b**：CELA v3 与 `ogbg-molhiv` 排雷 [E1–E6] | 前缀生成模型弱于强完整图底座；按边数 $m$ 累加在大图爆炸（`H3` 0.4503）；无标签结构偏移与监督方向正交/反向。 | 必须基于冻结强完整图底座（`GINE-meanmax` + `WL-SVM` + 50/50 融合），不在无标签条件下硬猜方向。 |
| **S7–S8b**：Mutagenicity 强源基线与上限解剖 [E7–E9] | ① 固定 50/50 融合（AUC **0.8007**、`=V` **0.7916**）极强；② 目标 WL 图对加权残差几乎零增量；③ 边缘对齐破坏先验；④ `P3` 冻结 `L1_mean` 线性上限仅温和（+4.6–6.5 pp），远低于 `molhiv H3`。 | 方向 B 在弱漂移/低余量域（如 `Mutagenicity P0/P2/P3`）**必须配备防过拟合与零负迁移安全收缩机制**，绝不能因极少标签噪声破坏强源基线。 |
| **S8c**：`ogbg-molhiv` 线性上限解剖与机制诊断 [E10] | ① **H3 升规模（$V\in[29,213]$，正类 5.80%，Q5 13.78%）冻结 512 维 GINE 线性上限高达 0.8162（full）/ 0.7979（strict）**（Q5 +22 至 +30 pp），修正方向与原 GINE 呈强负相关（−0.31 至 −0.48）；② **H0 降规模（56 阳性，WL $h=3$ 未见能量 37.13%）线性残差空间 ≈ 0**；③ `L0_max/L1_max` 负漂移拉低 $\mathbb{E}_A[p_S]$ 至 0.020–0.028，导致 `p_base` SLD-EM 反向塌缩至 0.00615。 | ① 坐实分子图版的 `DFR` 现象（骨干特征已足够好，只需极少目标信号纠偏线性读出/源权重）；② 在 `molhiv` 上必须应对 **3%–6% 极端类别不平衡 + `p_S` 系统性压低** 导致的“随机/熵选样全挑出阴性”陷阱！ |
| **S9**：CELA v4 前置生杀门槛 [E11] | 节点级信号放大 1,000 倍且 99% 支持覆盖，Gate 1 仍 0/3 失败，彻底关闭指数倾斜路线。 | 进一步坐实纯无标签结构倾斜无法解决条件决策边界旋转。 |
| **S10a**：路线 B 三载体无标签预检与同规模验证 [E12] | ① 三套判别式无标签适配（$s_A - s_S$）全部失败（`exposure` 增量为 0，`dual_proxy_bridge` 34/34 弱识别且置乱阴性对照反超，`target_wl_laplacian` 与 `node_dr` 跨数据集异号）；② **`[DIAGNOSTIC-ORACLE]` `oracle_source_reweight`** 证实：在 `molhiv H3` 仅调源图非负权重即可达 **0.7532**（+12.2 pp，Q5 **0.7201 / `=V` 0.7346 / AP 0.440**）；但在 `Mutagenicity P3` 上粗暴的一阶影响函数硬截断掉点（0.750 → 0.512）；③ 意外发现纯源 `source_wl_laplacian|S`（Q5 0.685）与 `exposure|S`（H3 0.680–0.685）天然构成极佳的**初始候选分歧锚点**！ | ① 将 S10a 发现的两个强纯源先验（`source_wl_laplacian|S`、`exposure|S`）直接纳入方向 B 的初始 Rashomon 候选头池；② 放弃一阶硬截断源重加权，改用**KL 锚定平滑源重加权**或**低维假设集消歧**，避免在 `Mutagenicity` 上掉点！ |
| **S10b**：外部顶会基线对照 [E13] | 顶会 `TENT`（阳性率塌至 0.38%）、`EATA`（滤掉 99% 样本，+0.00 pp）、`SAR`（`full H3` 重置 327 次，+0.00 pp）全灭；`SizeShiftReg` 图粗化在 `Mutagenicity` 上 $\lambda\ge 1$ 崩塌且在 `molhiv H3` 乏力（`full Q5` 0.566 / `strict H3` 0.547）。 | 为方向 B 提供无懈可击的顶会级立项动机——**并非不想做无标签 TTA，而是主流 TTA 与无标签图适配在理论和实证上均已被封死，必须引入极少目标标签打破不可识别性！** |

### 1.2 从现有 Active DA / ATTA / DivDis 到方向 B 到底改变了什么？

| 维度 | `DivDis` / `D-BAT`（ICLR'23） | `DFR`（ICLR'23） | `SimATTA`（ICLR'24） | 方向 B（本设计，`AD-SizeShift`） |
| --- | --- | --- | --- | --- |
| 研究对象 | 图像/表格伪相关（Waterbirds / CelebA） | 图像类别平衡组偏移 | 视觉流式图像损坏（ImageNet-C） | **分子图规模偏移**（极端不平衡 3%–6% 阳性 + 图拓扑尺度漂移） |
| 候选分歧集构造 | 无约束多头互斥互信息分歧 | 无（直接重训最后一层） | 无（单模型熵聚类） | **同规模分歧 Rashomon 集**：融合强源先验（`GINE`, `WL`, `WL-Laplacian`, `Exposure`）与源一致、目标**同节点数图对**分歧最大化的线性头 |
| 极少标签主动查询 | 简单最大分歧（平衡数据有效） | 随机/群体平衡子集（需组标签） | 高熵 + 增量 $K$-means（**极端不平衡下易全挑阴性！**） | **三元复合查询**：同规模假设分歧度 × 少数类发现保底（基于源暴露/WL 尾部覆盖）× 2-hop WL 结构去重 |
| $K=10\sim 50$ 标签的利用方式 | 离散挑选 1 个候选头（仅用少量标签选模，不利用源重加权） | 直接在 $K$ 张目标图上拟合 $d$ 维头（**$K=20 \ll d=512$ 极易过拟合！**） | 在线微调骨干参数（小样本易破坏源特征） | **三级低方差更新（对比评测）**：① 低维候选头单纯形消歧叠加；② KL 平滑目标锚定源图重加权；③ 带源 WL-拉普拉斯先验的锚定线性收缩（Anchored-DFR） |
| 弱漂移安全保障 | 无显式回退 | 无 | 靠样本平衡启发式 | 留一法/贝叶斯风险收缩至 `fixed_fusion`，在 `Mutagenicity` 与 `molhiv H0` 强制守住零负迁移 |

---

## 2. Research question 与 motivation

### 2.1 主研究问题

> **在分子图规模偏移因“无标签非可识别性”导致纯 UDA/TTA 普遍失效、但冻结 GNN 表征内仍保留高维线性可恢复空间的背景下，能否仅查询目标无标签池中极少量（$K \in \{5, 10, 20, 30, 50\}$，占目标库 $<1\%$）分子的真实标签，通过“同规模分歧假设集构建 $\to$ 不平衡感知主动查询 $\to$ 目标锚定源重加权/先验收缩”，以极低标注成本稳定解锁冻结表征的跨规模排序红利，同时在弱偏移域保证零负迁移？**

英文表述：

> Given that label-free adaptation under molecular graph size shift is fundamentally non-identifiable—causing both generative shifts and modern TTA (`TENT`, `EATA`, `SAR`) to fail—while frozen GNN embeddings retain substantial linear recoverability, can a tiny active labeling budget ($K \in \{5, 10, 20, 30, 50\}$ queried solely from the unlabeled target pool) reliably disambiguate same-size ranking via disagreement-driven, imbalance-aware querying coupled with target-anchored source reweighting and prior-regularized linear shrinkage?

### 2.2 核心理论与机制洞察

1. **为什么 0 标签必败（非可识别定理，已由跨模型交叉验证确立）**：
   - 存在两个满足合法图生成机理的世界 $P^{(1)}, P^{(2)}$，它们拥有**完全一致的源分布 $P_S(G,Y)$**、**完全一致的目标无标签边际分布 $P_T(G)$**（相同类别先验、高达 96.8% 的 2-hop 子结构覆盖率），但在目标域较大规模桶内的精确同节点数图对 $(G_1, G_2)$（$|V(G_1)|=|V(G_2)|$）上，条件后验排序 $P^{(1)}(Y=1\mid G)$ 与 $P^{(2)}(Y=1\mid G)$ **完全相反**。
   - **推论**：任何仅依赖 $(S, Y_S)$ 与无标签目标集 $A$ 的算法，在最坏（乃至真实分子）规模偏移下都无法唯一识别目标条件排序——**哪怕 1 个 bit 的目标域外部标签信息，其本质作用也不是“微调大模型”，而是“在源域等价假设族（Rashomon 集）中打破对称性、锁定正确线性子空间”！**
2. **为什么现有主动适配（`SimATTA` / `DivDis` / `DFR`）直接搬到分子图会踩三大坑**：
   - **坑 1（极端不平衡下的“全阴性查询”）**：在 `molhiv H3` 上阳性率仅 5.8%，且冻结 GINE 预测概率被压低至 `0.020`。随机抽 $K=20$ 张有 30% 概率只抽到 0–1 个阳性；按 GINE 预测熵排前 $K$ 虽然会偏高一点，但很容易扎堆在同一个误报高熵分子簇里。若查回来的 20 个标签里几乎没有阳性，任何判别式更新都无法估计正负类分离方向！
   - **坑 2（高维小样本过拟合：$K=20 \ll d=512$）**：直接做 `DFR` 在 20 张目标图的 512 维特征上拟合逻辑回归，自由度过高必然方差爆炸。必须把自由度压缩到：① 源域预构建的 $M \le 12$ 个强分歧候选头；或 ② 带有源端 $L_2$/WL-拉普拉斯先验锚定的凸收缩；或 ③ 带 KL 散度约束的源图重加权（用数千张源图提供稳定梯度骨架，仅用 $K$ 张目标图指明权重方向）。
   - **坑 3（无增益域的负迁移）**：如 `molhiv H0`（线性余量 ≈ 0）与 `Mutagenicity P0/P2/P3`（强融合已接近线性上限），盲目加大目标更新权重反而会被 $K=20$ 的抽样方差拉低成绩。

---

## 3. 方法总览与符号

### 3.1 信息流

~~~mermaid
flowchart TB
    S["源训练与验证图 (S, y_S, C_S)"] --> FROZEN["冻结强编码器 GINE + WL-SVM (零骨干重训)"]
    A["目标无标签适配池 A (严格与测试集 H 物理隔离)"] --> FROZEN
    FROZEN -->|"Z_S, Z_A, ψ_WL"| RASH["阶段一 (无标签): 构建同规模分歧假设集 H_M = {h_1, ..., h_M}"]
    RASH -->|"源高分 + 目标同规模分歧"| QUERY["阶段二 (预算 K ∈ {5..50}): 复合主动查询 (分歧度 × 少数类覆盖 × WL 去重)"]
    A --> QUERY
    QUERY -->|"仅从 A 挑出 K 张图"| ORACLE["查询 K 张真实标签 Q_K = {(G_q, y_q)} ⊂ A"]
    ORACLE --> UPDATE["阶段三 (低方差稳健更新 + 安全门控)"]
    S --> UPDATE
    RASH --> UPDATE
    UPDATE -->|"① 候选头单纯形消歧 / ② KL源重加权 / ③ WL先验锚定DFR"| GATE["LOO / 交叉验证安全收缩门控 (防弱偏移负迁移)"]
    GATE --> TEST["在完全未碰过的盲测集 H 上一次性评测 (AUC / Q5 / AUC_{=V})"]
~~~

**铁律（防数据泄露边界）**：
- **主动查询池严格限定为无标签适配池 $A$（Mutagenicity 的 $A$、`ogbg-molhiv` 的 `H0_A` / `H3_A`）！**
- **测试集 $H$（`H0_H` / `H3_H` 与 Mutagenicity `H`）的标签在任何情况下严禁参与查询、选参或更新，仅在盲封存之后用于最终一次性评分！**
- 注：因为以前 S1–S10b 中目标池 $A$ 的真实标签从未用于训练，需先在数据资产审计阶段确认 $A$ 的合法标签来源（Mutagenicity `A` 与 `molhiv H0_A/H3_A` 在原始数据集中均持有独立真值，且与 $H$ 图 ID 严格互斥，可 100% 无泄露模拟“从 $A$ 主动查询 $K$ 张图、在 $H$ 上盲测”！）。

### 3.2 主要符号

| 符号 | 含义 |
| --- | --- |
| $\mathcal{S}=\{(G_i, y_i)\}_{i=1}^n,\,\mathcal{C}_S$ | 源训练集与源验证/校准折 |
| $\mathcal{A},\,\mathcal{H}$ | 互斥的目标无标签适配查询池（仅允许从中查询 $K$ 个标签）与严格隔离的盲测集 |
| $K \in \{5, 10, 20, 30, 50\}$ | 主动目标标注预算（占 $|\mathcal{A}|$ 约 0.15%–1.5% 甚至更低） |
| $\mathcal{Q}_K = \{(G_q, y_q)\}_{q=1}^K \subset \mathcal{A}$ | 主动查询得到的极少目标标注子集 |
| $\mathcal{H}_M = \{h_1, \dots, h_M\}$ | 源域性能达标、目标池 $A$ 上同规模分歧最大的冻结候选假设集 |
| $Z_S, Z_A, Z_H \in \mathbb{R}^{\cdot\times d}$ | 冻结 GNN（及标准化/PCA 投影）表示 |
| $\alpha \in \Delta^{M-1}$ | 阶段三（方案 ①）消歧单纯形组合权重 |
| $\omega \in \Delta^{n-1}$ | 阶段三（方案 ②）KL 正则化源图非负重要性权重 |
| $\theta \in \mathbb{R}^{d+1}$ | 阶段三（方案 ③）带源 WL-拉普拉斯先验锚定的线性读出参数 |

---

## 4. 阶段一（无标签）：冻结表征上的同规模分歧假设集构建（`Size-Shift Rashomon Set`）

在查询任何目标标签之前，仅利用 $(S, y_S, \mathcal{C}_S)$ 与无标签目标池 $A$，在冻结特征上毫秒级构建一组 $M$ 个（默认 $M=8\text{–}12$）结构互补且具有显著目标分歧的候选打分器 $\mathcal{H}_M$：

1. **自然强结构锚点子集（4–5 个，直接复用 S8c/S10a 实证强机制）**：
   - $h_1$: `gine_raw`（冻结原始 GINE 头）；
   - $h_2$: `wl_raw`（冻结 2-hop/3-hop WL-SVM）；
   - $h_3$: `fixed_fusion`（冻结 50/50 秩融合）；
   - $h_4$: `source_wl_laplacian|S`（S10a 纯源 2-hop WL 拉普拉斯去噪线性头——在 `molhiv H3` 上已实测强力）；
   - $h_5$: `exposure_hazard|S`（S10a 纯源 1-hop 化学暴露风险头，覆盖累积药效团机制）；
   - 可选 $h_6$: `drop_L0_head`（S8c 发现去除浅层 `L0` 池化块在 `full_gine H3` 显著回血）。
2. **`DivDis`-式目标同规模分歧线性头（4–6 个，在冻结 $Z_S$ 上序列/联合拟合）**：
   - 借鉴 `DivDis`（ICLR'23）与 `D-BAT`（ICLR'23），在冻结表示 $Z_S$ 上拟合一组线性头 $\{w_1,\dots,w_r\}$，目标为**源域拟合误差接近最优 + 目标池 $A$ 同规模图对上的预测相关性最小化（最大化分歧）**：
     $$\min_{w_1,\dots,w_r}\; \frac{1}{r}\sum_{m=1}^r \Big[\mathcal{L}_{\text{CE}}^{\mathcal{S}}(w_m) + \frac{\rho}{2}\|w_m\|_2^2\Big] + \eta_{\text{div}} \sum_{1\le m < m'\le r} \operatorname{Corr}_{\text{same-}V}^{\mathcal{A}}\!\big(w_m^\top z,\, w_{m'}^\top z\big)^2$$
     （其中 $\operatorname{Corr}_{\text{same-}V}^{\mathcal{A}}$ 在 $A$ 内部先按节点数分桶去均值再算相关系数，专门强迫各候选头在**同规模大分子排序**上暴露出所有与源域兼容的潜在解释，而不是仅仅在规模偏置上互相扯皮！）。
   - 源准入门槛：仅保留在源验证折 $\mathcal{C}_S$ 上性能落在最优源模型 $\epsilon$-容差内的候选头（严格属于源域 $\epsilon$-Rashomon 集）。

---

## 5. 阶段二（极少预算主动选样）：面向极端不平衡大分子的复合消歧查询

给定预算 $K \in \{5, 10, 20, 30, 50\}$，目标是从无标签目标池 $\mathcal{A}$ 中一次性（Batch Active，贴合湿实验整板合成/测试流程）或小批多轮（如 $2\times K/2$ 或 $5\times K/5$）选出最具信息量的 $K$ 张目标分子 $\mathcal{Q}_K \subset \mathcal{A}$。

### 5.1 三项互补查询准则的统一设计

对 $\mathcal{A}$ 中每张候选图 $g$，先将每个候选头 $h_m(g)$ 在 $\mathcal{A}$ 内部做经验秩归一化 $r_m(g) \in [0, 1]$（消除不同头 logit 尺度差异与 `gine_raw` 的负漂移压缩！），计算三项无标签信号：

1. **假设集排序分歧度（Disagreement, $u_{\text{dis}}(g)$）**：
   $$u_{\text{dis}}(g) = \operatorname{Std}_{m=1}^M\big(r_m(g)\big)$$
   分歧越大的分子，一旦拿到真实标签，对淘汰错误候选头、锁定正确子空间的信息增益越大。
2. **少数类发现保底分（Positive-Discovery / Tail Coverage, $u_{\text{pos}}(g)$）**：
   - 专门解决 `molhiv` 3%–6% 极端不平衡下“纯不确定性/随机采样全挑阴性”的致命问题：
     $$u_{\text{pos}}(g) = \max_{m=1}^M r_m(g) \quad \text{（至少有一个源达标候选头认为它位于顶部高风险尾部！）}.$$
   - 直观意义：如果某个大分子所有 $M$ 个头都认为它排在后 50%（大概率真阴性），拿宝贵预算去标它信息量极低；而如果至少有一个强候选头把它排进前 10%（高 $u_{\text{pos}}$），同时其他头把它排得很低（高 $u_{\text{dis}}$），**它既极可能是珍贵的少数阳性样本，又是区分“谁对谁错”的最锋利试金石**！
   - 这直接给出极其优雅的联合效用得分：
     $$U(g) = u_{\text{dis}}(g)^\alpha \cdot u_{\text{pos}}(g)^{1-\alpha} \qquad (\text{默认 } \alpha = 0.5).$$
3. **2-hop WL 结构多样性与规模分层（Structural Diversity）**：
   - 在按 $U(g)$ 筛选出的候选池上，基于 2-hop Edge-WL 特征 $\psi_{\text{WL}}$ 执行确定性**效用加权贪心最远点 / $k$-Medoids 采样**（并在 `molhiv H3` 这类跨度极大池中可选按规模分位数均衡覆盖，保证 `Q5` 超大分子不被忽略），杜绝 $K=20$ 张预算浪费在彼此高度相似的同骨架衍生物上。

---

## 6. 阶段三（极少目标标签下的稳健更新与零负迁移安全门控）

拿到 $\mathcal{Q}_K = \{(G_q, y_q)\}_{q=1}^K \subset \mathcal{A}$ 之后，为彻底避免 $K \ll d$ 的高维过拟合，我们并列设计并系统对比**三种由简到深、方差递减的稳健更新机制**：

### 6.1 方案 ①：低维 Rashomon 消歧叠加（`AD-Disambig`，自由度仅 $M \le 12$）
- 在单纯形 $\alpha \in \Delta^{M-1}$ 上，以 $\mathcal{Q}_K$ 上的正则化排序/对数损失（配以向强源锚点 `fixed_fusion` 靠拢的狄利克雷/KL 先验 $\tau_{\text{prior}} \operatorname{KL}(\alpha \| \alpha_0)$）求解最优候选头组合：
  $$\hat{\alpha} = \arg\min_{\alpha\in\Delta^{M-1}}\; \mathcal{L}_{\text{rank/CE}}^{\mathcal{Q}_K}\!\Big(\sum_{m=1}^M \alpha_m r_m\Big) + \tau_{\text{prior}}\,\|\alpha - \alpha_0\|_2^2.$$
- **优点**：哪怕只有 **$K=5$ 或 $10$ 张目标图**，也几乎不可能过拟合，且能立刻自动在 `molhiv H3` 上重仓 `source_wl_laplacian` / `exposure` / 正确 `DivDis` 头，在 `Mutagenicity` 与 `H0` 上稳守 `fixed_fusion`！

### 6.2 方案 ②：KL 正则化目标锚定源样本重加权（`AD-SourceReweight`，把 S10a Oracle 落地！）
- S10a `oracle_source_reweight` 证明了源重加权在 `molhiv H3` 拥有 **+12~16 pp（`0.631 → 0.753`）** 的上限，但粗糙的一阶硬截断在 `Mutagenicity P3` 掉点。本方案将其升级为严格光滑的 **KL 熵锚定双层源重加权**：
  - 令源样本权重呈指数倾斜形式 $\omega_i(\beta) = \frac{\exp(\beta \cdot \tilde{I}_i)}{\sum_j \exp(\beta \cdot \tilde{I}_j)}$，其中 $\tilde{I}_i$ 是源图 $i$ 对 $\mathcal{Q}_K$（类别平衡加权！）平均梯度的标准化影响分数（或源-目标特征核匹配得分），温度 $\beta \ge 0$ 通过 $\mathcal{Q}_K$ 上的留一法（LOO）或 $\operatorname{KL}(\omega \| \mathbf{1}/n) \le \kappa$ 严格控界！
  - 当 $\beta = 0$ 时严格退化为均匀源训练（零负迁移保底）；当 $\mathcal{Q}_K$ 与源梯度存在显著对齐时，$\beta > 0$ 平滑提升对目标大分子有贡献的源图权重，并用完整 $n$ 张源图拟合线性头，彻底消除小 $K$ 高维过拟合！

### 6.3 方案 ③：源先验锚定线性收缩（`AD-AnchoredDFR`，方向 A + 方向 B 的终极合体！）
- 直接在冻结表示 $Z$ 上联合利用全部源图 $S$、$K$ 张目标锚点 $\mathcal{Q}_K$ 以及方向 A 的源 WL 拉普拉斯先验 $\hat{D}_{\text{WL}}$：
  $$\min_{w, b}\; \mathcal{L}_{\text{CE}}^{\mathcal{S}}(w, b) + \mu_K \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}(w, b) + \frac{\rho}{2}\|w - w_{\text{anchor}}\|_2^2 + \frac{\lambda_{\text{WL}}}{2} w^\top \hat{D}_{\text{WL}} w.$$
- 相比纯 `DFR`（仅在 $\mathcal{Q}_K$ 上拟合 512 维头），源损失 $\mathcal{L}_{\text{CE}}^{\mathcal{S}}$ 与 $w_{\text{anchor}}$ 锁定了绝大部分维度，而 $\mu_K \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}$ 允许决策边界沿着少数与目标直接相关的线性方向精准旋转——既能突破候选集 $\mathcal{H}_M$ 的张成上限（向 `0.75–0.81` 逼近），又受控于极低方差。

### 6.4 内置零负迁移安全门控
对以上三种方案，均利用 $\mathcal{Q}_K$ 上的分层折外验证（或留一法置信检验）评估更新后相对 `fixed_fusion` 的统计显著性；若 $\mathcal{Q}_K$ 中阳性数 $< 2$（极端预算下兜底）或折外无正向增益，自动提高锚定收缩系数回退至安全先验，确保在 `Mutagenicity` 和 `molhiv H0` 上绝不出现灾难性掉点。

---

## 7. 完整算法与默认配置

### 7.1 端到端流程伪代码（零骨干重训，纯 CPU 秒级/分钟级）

```text
输入: 冻结编码器提取的 (Z_S, y_S), (Z_cal, y_cal), 目标无标签池 Z_A, 隔离测试集 Z_H；预算 K
1. [阶段一 - 无标签] 仅用 (S, y_S, C_S) 与无标签 A 构建 M=10 个源达标候选头 H_M
   （含 gine_raw, wl_raw, fixed_fusion, source_wl_laplacian|S, exposure|S + 5 个同规模分歧 DivDis 头）。
2. [阶段二 - 主动选样] 仅在目标池 A 上对每个候选头做经验秩归一化 r_m(g)，计算
   u_dis(g) = std_m(r_m(g))，u_pos(g) = max_m(r_m(g))，U(g) = sqrt(u_dis(g) * u_pos(g))。
   结合 2-hop WL 特征贪心多样性选样，确定性选出 K 张图 Q_K ⊂ A，查询其真实标签 y_Q。
   （断言 Q_K ∩ H = ∅！）
3. [阶段三 - 稳健更新] 分别运行：
   (a) AD-Disambig：在 Q_K 上优化锚定单纯形权重 α ∈ Δ^{M-1}；
   (b) AD-SourceReweight：按 Q_K 平衡梯度计算源影响分并做 KL 受控平滑重加权；
   (c) AD-AnchoredDFR：结合源损失、Q_K 平衡损失与源 WL 拉普拉斯先验拟合锚定线性头；
   经安全门控锁定超参后封存对测试集 H 的盲预测。
4. [严格评测] 校验盲清单后仅一次解封 H 标签，计算全集 AUC、AP、Q5、AUC_{=V} 及多随机种子均值与配对 95% 区间。
```

### 7.2 默认配置与计算开销
- **全程零 GNN 重训**：复用 S6/S7/S8/S10a 冻结特征与节点/图缓存，单次全预算曲线（$K\in\{5,10,20,30,50\}$ × 10 次查询种子 × 34 单元）纯 CPU 耗时预计 **3–6 分钟**，迭代速度极快！

---

## 8. 这版如何回应前十二轮（S1–S10b）的问题

| 前期痛点 | 方向 B 的针对性解决 |
| --- | --- |
| S1–S10b 十二轮实验耗费巨大精力证明纯无标签 UDA/TTA 全部失败 | **变废为宝！** 全套 S1–S10b（理论非可识别性 + CELA/路线 B + `TENT/EATA/SAR` 全灭）直接构成论文第 2–3 节最具说服力的实证与理论动机，完美堵死“为什么不直接做无标签 UDA”的审稿拷问。 |
| S8c / S10a 测出冻结表征内有 +12~22 pp 巨额空间但无标签摸不到 | 引入极低预算（$K=10\text{–}30$，占比 $<1\%$）目标主动标签打破非可识别对称性，把 Oracle 空间转化为真正合规的算法收益。 |
| S10a `oracle_source_reweight` 一阶硬截断在 `Mutagenicity P3` 掉点 | 改为 KL 平滑温度控制源重加权 + 低维 Rashomon 消歧 + 安全门控收缩，彻底消除弱漂移域负迁移。 |
| 常规主动学习在 `molhiv` 3%–6% 不平衡下易全挑阴性 | 引入 $u_{\text{dis}} \times u_{\text{pos}}$ 尾部发现复合查询，保证即使 $K=10\text{–}20$ 也能稳定抓到高信息量的少数类阳性大分子。 |

---

## 9. 与已有工作的关系及创新边界

| 相关方向与代表工作 | 已有工作做了什么 | 方向 B 的本质区别 |
| --- | --- | --- |
| **`DivDis`**（Lee, Yao, Finn, ICLR 2023）[P19] / **`D-BAT`**（ICLR 2023）[P20] | 在图像/表格欠定数据上构造目标分歧头，并用少量目标标签消歧选头。 | ① 面向**图规模偏移**，专门在**同节点数图对**上最大化分歧（避开纯尺码偏置分歧）；② 针对 3%–6% 极端不平衡设计尾部少数类发现查询；③ 除选头外，进一步打通 KL 源样本重加权与 WL 先验锚定更新，突破有限候选头上限。 |
| **`DFR`**（Kirichenko et al., ICLR 2023）[P21] | 证明冻结骨干最后一层重训足以克服伪相关，但默认有足够多的平衡目标/验证集。 | 针对极少不平衡目标标注（$K=10\text{–}30 \ll d=512$），提出源锚定收缩与源重加权，避免纯 `DFR` 高维过拟合与缺阳性崩塌。 |
| **`ATTA / SimATTA`**（Gui, Li, Ji, ICLR 2024）[P22] | 提出主动测试时适配的理论框架与熵聚类选样算法（侧重视觉均衡流数据）。 | 聚焦分子图规模非可识别性、免骨干微调（冻结强表征安全高效）及极端不平衡大分子库的一次性/分批湿实验查询协议。 |
| **`Category-Aware ADA`**（ICML）[P23] / **`CLUE`**（ICCV'21）[P24] / **`EADA`**（AAAI'22）[P25] | 视觉领域主动域适配（利用影响函数或不确定性聚类挑样并联合微调 CNN）。 | 首次系统面向分子图规模偏移，证明冻结 GINE + WL 双视图与源重加权的协同机制，并强制按精确同节点数 `AUC_{=V}` 验收。 |
| **`TENT` / `EATA` / `SAR` / `SizeShiftReg`** [P11, P16–P18] | 纯无标签 TTA 或纯源图粗化 DG。 | 给出 0 标签基线全面对比，精确刻画“仅花 10–30 张目标标注换来 +8~15 pp 跃升”的极高性价比帕累托前沿。 |

**最尖锐的审稿人质疑将是**：
> 1. 你的方法用了目标标签（哪怕只有 10–30 张），拿去和 0 标签的 `TENT`/`SizeShiftReg` 比当然不公平——那和同预算的 **`Random + DFR`**、**开源 `DivDis`**、**开源 `SimATTA`**、**`CLUE` / `Uncertainty` 采样** 比，你到底赢在哪里？
> 2. 如果目标池阳性率只有 3%–5%，只挑 $K=10$ 或 $20$ 张，方法方差大不大？挑出来的阳性个数到底够不够稳？
> 3. 在 `Mutagenicity` 这种线性上限本来就很窄的数据集上，你的主动方法到底有没有正增益，还是只在 `molhiv` 一个数据集上好看？

这三个问题将全部作为第 10 节生杀门槛与《方向 B 研究计划》的核心正面答辩指标！

---

## 10. 前置低成本生杀门槛与归因实验设计

| 门槛 | 检验内容与预计成本 | 硬通过标准 | 未通过的止损/调整 |
| --- | --- | --- | --- |
| **Gate B1（$K$-预算核心探针生杀门）** | 复用 S8/S8c/S10a 冻结特征（纯 CPU **~5 分钟**），在 `molhiv H3/H0` 与 `Mutagenicity P0/P2/P3` 上严格从无标签池 $A$ 查询 $K\in\{5, 10, 20, 30, 50\}$ 张图（在隔离 $H$ 上盲测！），全面对比同预算基线：`Random-DFR`、`Entropy-DFR`、`DivDis-Select`、`SimATTA-style` vs 我们的 `AD-Disambig` / `AD-SourceReweight` / `AD-AnchoredDFR`（同时记录查到的阳性数）。 | ① **显著超越 0 标签强源基线**：在 `molhiv full/strict H3` 上，仅用 **$K=20$ 张**即可从 `0.611/0.528` 稳定拉升至 **$\ge 0.70\text{–}0.73$**（Q5 与 `AUC_{=V}` 同步显著提升）；② **显著超越同预算外部主动基线**：在 $K=10, 20, 30$ 上明确击败 `Random-DFR`、`Entropy-DFR` 与朴素 `DivDis`（尤其考察查到阳性数的效率与方差）；③ **零负迁移底线**：在 `Mutagenicity P0/P2/P3` 与 `molhiv H0` 上不低于 `fixed_fusion`，并在 `P3` 上力争正向增益。 | 若即使在 $K=30\text{–}50$ 下，我们的主动策略也打不过简单的 `Random-DFR` 或朴素 `Entropy`，或方差过大无法稳定超过 S10a 0 标签的 `source_wl_laplacian\|S`（0.669 / Q5 0.685），说明极少标签主动消歧的增量性价比不足——果断收缩或转向方向 A！ |
| **Gate B2（开源基线严格对齐 + 敏感性审计）** | 直接导入开源 `DivDis`、`SimATTA`、`DFR`、`CLUE` 核心实现，在相同 $K\in\{5,10,20,30,50\}$ 与多批查询协议下公平对决；审计不同预算、不平衡率、与 0 标签 `WL-Debias`（方向 A）组合时的边际增益。 | 确认在所有开源同预算基线对比中保持清晰、可解释的领先（尤其在极低预算 $K=10\text{–}20$ 与极端不平衡下）。 | 按实验事实收窄主张，仅保留被严格验证胜出的更新器（如淘汰表现弱的更新方案）。 |
| **Gate B3（多分子基准盲测确认集 + 完整理论证明）** | 扩展至 4–5 个全新分子规模偏移基准（如 `ogbg-molbace`、`ogbg-molbbbp`、`ogbg-moltox21`、`ogbg-molclintox`、`ogbg-molpcba` 子任务 / `PROTEINS`，多随机种子、多 GNN 骨干），严格按“$A$ 查询、$H$ 盲封存一次评测”执行。 | 在至少 4/5 个新基准上展示清晰单调的 $K$-效率曲线，持续击败 `Random-DFR`、`DivDis`、`SimATTA` 与 0 标签 `TENT/EATA/SAR/SizeShiftReg`。 | 诚实界定低预算主动适配的有效边界（如目标冻结表征线性余量下界）。 |

---

## 11. 按 ICML / ICLR / NeurIPS 标准，当前设计具备什么、还缺什么

### 11.1 已具备的部分
- **全顶会级稀缺动机闭环**：已有理论非可识别构造 + S1–S10b 十二轮极其严谨的“纯无标签全灭”证据（含 `TENT/EATA/SAR`）+ S8c/S10a 测出的巨大冻结表征与源重加权上限（`0.611 → 0.753 / 0.816`）。
- **清晰切入真实蓝海**：把 `DivDis`/`DFR`/`ATTA` 这一高热顶会赛道首次系统引入**分子图规模偏移**，并直击图像领域未充分解决的“极端不平衡 3%–6% 阳性 + 图规模非可识别 + $K \ll d$ 源重加权”三重真难点。
- **与方向 A 天然协同**：方向 A 挖出的 `source_wl_laplacian|S` 与 `exposure|S` 可直接作为方向 B 的 0 标签强锚点，使 $K=0$ 起点就高出一截、$K=10\text{–}30$ 再继续冲向 `0.73–0.78`！

### 11.2 仍缺的关键证据（当前最大风险！）
- **目前还没有跑过哪怕 1 轮真实 $K\in\{5,10,20,30,50\}$ 合法主动实验**！全部真实算法增益尚待 Gate B1 探针检验。
- **需要核实 `molhiv` `H0_A/H3_A` 与 `Mutagenicity A` 的合法独立标签通道**（确保严格互斥于 $H$，不破坏任何盲测纪律）。
- **缺少开源 `DivDis`/`SimATTA`/`DFR` 同预算基线对比与 4–5 个新分子确认集结果**。

### 11.3 待检验的候选论文贡献表达（实验支持前仅作假设）
1. **理论与诊断贡献**：证明分子图规模偏移下纯无标签同规模排序的非可识别性，并在统一强源融合与精确 `AUC_{=V}` 协议下，系统揭示生成式结构倾斜、判别式 UDA 及主流 TTA（`TENT/EATA/SAR`）的普遍失效，同时量化冻结 GNN 表征内隐藏的高维线性可恢复性与源样本重加权潜力。
2. **方法贡献**：提出面向极端不平衡分子图规模偏移的极低预算主动消歧框架 `AD-SizeShift`——在冻结表征上构建同规模分歧 Rashomon 集，结合“分歧 × 尾部阳性发现 × 2-hop WL 多样性”复合查询仅标注 $K=10\text{–}30$ 张目标图，并以 KL 平滑源重加权 / WL-先验锚定线性收缩安全解锁目标排序。
3. **实证贡献**：在多个真实分子与生物图规模迁移基准上，于极低标注预算下显著超越同预算开源主动基线（`Random-DFR`、`DivDis`、`SimATTA`、`CLUE`）以及全部无标签 TTA 与源端图粗化方法。

---

## 12. 可直接扩写的论文动机段落

Despite growing interest in out-of-distribution generalization for molecular graphs, unsupervised adaptation under severe graph size shift remains elusive. Across controlled benchmarks on Mutagenicity and `ogbg-molhiv` evaluated under strict exact-size ranking (`AUC_{=V}`), we show that label-free adaptation methods—including generative structural tilts, proxy moment bridges, and established test-time adaptation baselines (`TENT`, `EATA`, `SAR`)—consistently fail or collapse toward the majority class, reflecting a fundamental non-identifiability barrier: two target worlds sharing identical source distributions $P_S(G,Y)$ and unlabeled target graph distributions $P_T(G)$ can induce opposite rankings among equal-sized large molecules. Yet our linear-ceiling and source-reweighting audits uncover a striking paradox: frozen GNN encoders already retain high target-domain separability (up to +12–22 pp ROC-AUC on `ogbg-molhiv` large molecules), indicating that the failure lies in an unidentifiable readout rotation rather than representation loss. Motivated by real-world molecular screening—where assaying a tiny batch of 10–30 informative large compounds from a multi-thousand library is routine—we cast molecular size adaptation as *low-budget active disambiguation*. To overcome extreme class imbalance (3%–6% positives) and severe high-dimensional overfitting ($K \ll d$), we construct a same-size disagreement hypothesis set over frozen representations, query an imbalance-aware, structurally diverse micro-batch from the unlabeled target pool, and convert these few labels into low-variance target-anchored source reweighting and WL-prior-regularized linear shrinkage with built-in safe fallback.

---

## 参考资料

### A. 本项目已有实验
- **E1–E13.** 同 `DirectionA_Source_WL_Invariance_DG_Design_CN.md` 参考资料 A（S2–S10b 完整盲控档案，覆盖 CELA v3/v4、S8b/S8c 线性上限解剖、S10a 路线 B 三载体与 `oracle_source_reweight`、S10b 外部顶会 `TENT/EATA/SAR/SizeShiftReg` 对照）。

### B. 相关顶会论文与开源基线
- **P11.** Buffelli, Liò, Vandin. *SizeShiftReg: a Regularization Method for Improving Size-Generalization in GNNs*. NeurIPS, 2022.
- **P16.** Wang et al. *Tent: Fully Test-Time Adaptation by Entropy Minimization*. ICLR, 2021.
- **P17.** Niu et al. *Efficient Test-Time Model Adaptation without Forgetting (EATA)*. ICML, 2022.
- **P18.** Niu et al. *Towards Stable Test-Time Adaptation in Dynamic Wild World (SAR)*. ICLR, 2023 Oral.
- **P19.** Lee, Yao, Finn. *Diversify and Disambiguate: Learning From Underspecified Data (DivDis)*. ICLR, 2023.
- **P20.** Pagliardini, Jaggi, Fleuret, Karimireddy. *Agree to Disagree: Diversity through Disagreement for Better Transferability (D-BAT)*. ICLR, 2023.
- **P21.** Kirichenko, Izmailov, Wilson. *Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations (DFR)*. ICLR, 2023.
- **P22.** Gui, Li, Ji. *Active Test-Time Adaptation: Theoretical Analyses and An Algorithm (ATTA / SimATTA)*. ICLR, 2024.
- **P23.** *Category-Aware Active Domain Adaptation*. ICML.
- **P24.** Prabhu et al. *Active Domain Adaptation via Clustering Uncertainty-Weighted Embeddings (CLUE)*. ICCV, 2021.
- **P25.** Xie et al. *Active Domain Adaptation via Energy-Based Uncertainty (EADA)*. AAAI, 2022.
