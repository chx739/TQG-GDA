# 方向 A 研究设计：面向分子图规模泛化的源端局部结构不变正则与尺度自洽读出

**英文工作名：Size-Discordant Local-Structure Invariance and Scale-Consistent Readout for Molecular Graph Size Generalization (WL-Debias / Scale-Consistent DG)**

**版本日期：2026-12-06（v1.0，基于 S1–S10b 全量实证收敛）**

**研究状态：待验证的方法升级设计（本地研究稿，不入库）。本文明确区分两类事实：① S1–S10b 已通过严格两阶段盲测验证的实证收益（如 S10a 纯源端 2-hop WL 拉普拉斯正则与 1-hop 可加暴露风险头在 `ogbg-molhiv H3` 上的大幅增益，以及 S10b 外部顶会 TTA 全失效与图粗化正则的缺陷）；② 针对当前短板（`Mutagenicity` 掉点与 `molhiv H0` 未涨）新提出的“规模差加权局部结构不变正则”与“门控尺度自洽读出”，目前尚无真实实验结果，正式投入全量重训前必须先通过第 10 节的低成本前置生杀门槛。**

---

## 0. 这次转向的决定

经过 S1–S10b 共十二轮严格盲测实验，我们已经从理论与实证双线证实：**在强源基线（`GINE-meanmax` / `WL-SVM` / 50-50 固定融合）上，仅凭无标签目标图 $P_A(G)$ 进行盲目目标适配（UDA / TTA）——无论是 CELA 指数族倾斜（S2–S9）、路线 B 三类升级载体（S10a）、还是外部顶会 `TENT` / `EATA` / `SAR`（S10b）——均撞上了图规模偏移的非可识别硬墙，无法稳定产生跨数据集一致的同规模排序增益。**

然而，S10a 的同容量拆分对照（$s_A$ vs $s_S$）与 S10b 的 `SizeShiftReg` 对照意外揭示了**一条完全不需要目标图、也不需要破坏分子化学拓扑的纯源端域泛化（Domain Generalization, DG）突破口**：

> **放弃对分子图施加破坏性物理粗化的思路（`SizeShiftReg` 仅利下迁、在 `Mutagenicity` 上 $\lambda\ge 1$ 崩塌至随机、且对大图上迁乏力），改为在真实源分子集合 $\mathcal{S}$ 上直接构造“局部 2-hop Edge-WL 化学相似、但图规模 $|V|$ 显著不同”的真实跨规模分子对，以此界定并惩罚 GNN 读出表征中的伪规模漂移子空间（`Size-Discordant WL-Laplacian`），同时结合面向存在性药效团任务的尺度自洽读出机制，在不捏碎任何化学键的前提下实现同时兼顾升规模（`H3`）与降规模（`H0`）的分子图规模泛化。**

具体包含两个核心技术支柱：

1. **支柱一：规模差加权局部结构不变正则（`Size-Discordant WL-Laplacian`）**
   - S10a 已在严格盲测下发现：仅对冻结 GINE 的源线性读出头施加纯源 2-hop WL 图拉普拉斯惩罚 $w^\top (Z_S^\top P L_{\text{WL}} P Z_S / n) w$（零目标访问、零 GNN 重训），就将 `molhiv full_gine H3 Q5` 从 **0.5546**（普通源岭回归 **0.5752**）飙升至 **0.6846**（+WL 融合 **0.6970**，精确同节点数 `AUC_{=V}` 从 **0.5820 → 0.6812**），并将 `strict_gine H3 Q5` 从 **0.4733 → 0.6485**（+WL **0.6764**），全面碾压 S10b 重训 86 分钟的 `SizeShiftReg`（`0.5661 / 0.5131`）。
   - 但 S10a 也暴露出一个致命缺陷：**无差别的各向同性 $L_{\text{WL}}$ 在 `Mutagenicity` 上掉点**（如 `node/P3 +WL` 为 `0.6990`，低于 `fixed_fusion 0.7418` 与普通源岭 `0.7483`）。根因在于：无差别惩罚会同时压制**同规模分子对（$V_i \approx V_j$）之间因长程环系/功能团间距造成的真实化学差异**！
   - 方向 A 的核心数学手术：**将 WL 邻接边权乘以规模差核 $\phi(|V_i - V_j|)$（并可选减去同规模邻近对的判别方差项或投影至跨规模差分子空间）**，只惩罚“局部化学等价但尺码不同”的伪漂移方向，彻底放行“同规模长程化学差异”，并进一步扩展为**端到端 GNN 训练正则器**直接对决官方版 `DavideBuffelli/SizeShiftReg`（节点级 CMD + 官方谱粗化）。
2. **支柱二：尺度自洽读出与源门控暴露风险头（`Scale-Consistent / Exposure-Aware Readout`）**
   - S9（`struct_only_zero` 单模型 `0.6391` 超越 `full_gine` / `WL-SVM`）与 S10a（纯源 1-hop 可加暴露风险头 `exposure_partial_id|S` 在 `molhiv H3` 拿下 **0.6799 / 0.6847**、`Q5` **0.6866 / AP 0.336**、NLL **0.2102**，+WL **0.6923–0.7007**）证明：`mean+max` 池化在大分子上存在系统性负漂移，而可加风险律 $1-\exp(-\sum_v h(c_v))$ 精确匹配累积药效团机制。
   - 但该假设具有明确任务边界（在降规模 `H0` 跌至 `0.54–0.57`，在非单调的 `Mutagenicity P3` 亦弱于 GINE）。因此方向 A 不强行用固定暴露头替代 GINE，而是将其升级为**端到端可学习/源验证门控的尺度自洽读出组件**，在源验证折严格检验是否启用或与去噪读出融合，绝不牺牲非单调任务性能。

本设计要检验的唯一核心贡献是：**用真实源分子的“跨规模局部化学等价不变性”替代“破坏化学拓扑的图粗化”，能否在零目标数据访问的前提下，同时解决 `ogbg-molhiv` 升规模崩塌与 `Mutagenicity` 长程特征保留问题，并在多个真实分子图规模偏移基准上系统超越官方版 `SizeShiftReg` 及冻结强源融合基线。**

---

## 1. 从已有十二轮实验（S1–S10b）中保留哪些结论

### 1.1 已有证据与对应设计约束

| 已有实验 | 可以保留的实证结论 | 对方向 A 的硬约束 |
| --- | --- | --- |
| **S2–S6b**：CELA v3 与 `ogbg-molhiv` 排雷 [E1–E6] | 前缀生成底座弱于完整图强源模型；按边数 $m$ 线性累加在 `H3` 大图爆炸（AUC 0.4503）；联合训练产生分类/结构损失冲突。 | 必须基于完整图、排列不变、尺度有界表征；绝不破坏源分类主任务优化。 |
| **S7**：Mutagenicity 强源排序基线 [E7] | Track B 六方向上，固定 50/50 秩融合（`fixed_fusion`，AUC **0.8007**、`=V` **0.7916**）显著强于单模型 GINE（0.7832）与 WL（0.7877）。 | 任何新方法必须同时检验**单模型相对 `gine_raw`** 及 **+WL 融合相对 `fixed_fusion`** 两条硬标尺。 |
| **S8 / S8b**：Mutagenicity 目标对比与线性上限解剖 [E8–E9] | ① 目标全图 WL 对比权重相对纯源残差几乎零增量；② 边缘对齐（`center/zscore/CORAL`）因忽视先验偏移导致 Nat Acc 暴跌 −4 至 −8 pp；③ `P3`（小图，正类 55%）的冻结 `L1_mean` 仅有温和线性空间（+4.6–6.5 pp），远小于 `molhiv H3`；④ 源图 `P1`（~31 节点）到 `P3`（~14 节点）与 `P0`（~53 节点）双向均含显著长程化学判别信息。 | 方向 A 的正则项**严禁压制同规模分子间的真实长程化学差异**，必须守住 `Mutagenicity` 六方向不掉点底线。 |
| **S8c**：`ogbg-molhiv` 线性上限解剖与机制诊断 [E10] | ① `H3` 升规模（$V\in[29,213]$，正类 5.80%，Q5 13.78%）冻结 512 维表征线性上限高达 **0.8162（full） / 0.7979（strict）**（Q5 +22 至 +30 pp），证明编码器信息未丢，病根在于 `L0_max / L1_max` 在大图上产生剧烈负漂移导致源线性头方向错位；② `H0` 降规模（$V\in[2,18]$，56 阳性）WL $h=3$ 未见能量达 **37.13%**，线性残差空间 ≈ 0；③ 每原子阳性风险率跨 `H0/H1/H3` 近乎恒定（0.122%–0.145%/原子）。 | ① 针对冻结表征的线性读出方向纠偏本身就有极大上限；② `H3` 的恒定每原子风险率解释了可加暴露律为何暴涨；③ `H0` 需靠端到端编码器泛化（如避免依赖绝对度数/最大值池化），纯线性后处理难救 `H0`。 |
| **S9**：CELA v4 前置生杀门槛 [E11] | 节点级交叉因子虽将信号提高 1,000 倍且覆盖 99%，Gate 1 监督 $\eta_{\text{oracle}}$ 仍 0/3 失败（+0.04 / −0.02 / −0.05 pp），**正式退役 CELA 指数倾斜路线**；但意外测出零消息传递局部 1-hop 模型 `struct_only_zero` 在 `molhiv H3` 达 **0.6391（NLL 0.2314）**，反超 `full_gine`（0.6111）与 `WL-SVM`（0.6303）。 | 从反面证实：GNN 多层消息传递 + `mean/max` 池化在大分子上引入了严重伪规模漂移。 |
| **S10a**：路线 B 三载体无标签预检与同规模验证 [E12] | ① 三套无标签目标适配（$s_A - s_S$）全部无跨数据集一致胜者；② **重大正向发现 1**：纯源端 2-hop WL 拉普拉斯正则（`target_wl_laplacian/1|S`，零目标访问）将 `molhiv full H3` 拉至 **0.6689**（**Q5 0.6846 / `=V` 0.6812 / +WL 0.6970**），`strict H3` 拉至 **0.6290**（**Q5 0.6485 / +WL 0.6764**）；换成目标拉普拉斯 $L_A$ 反而掉回 0.6148/0.6394；③ **重大正向发现 2**：纯源 1-hop 暴露风险头 `exposure_partial_id|S` 在 `molhiv H3` 达 **0.6799 / 0.6847**（Q5 **0.6866 / AP 0.336**，+WL **0.6923–0.7007**）；④ **暴露短板**：各向同性 $L_{\text{WL}}$ 在 `Mutagenicity` 上掉点（`node/P3` 0.6990 vs 普通源岭 0.7483）；`exposure|S` 在 `H0`（0.54–0.57）与 `Mutagenicity P3` 偏弱。 | 方向 A 的直接立项基石：已握有 `molhiv H3` 合法盲测大胜证据，当前核心攻关目标明确聚焦于**消除 `Mutagenicity` 掉点、补齐 `H0` 与端到端训练**。 |
| **S10b**：外部顶会基线对照 [E13] | ① 顶会 TTA（`TENT`/`EATA`/`SAR`）双数据集全部 0 增益或塌缩（`TENT` 阳性率塌至 0.38%，`EATA` 滤掉 99% 样本，`SAR` 在 `full H3` 重置 327 次）；② 图粗化 MMD 版 `SizeShiftReg` 仅在降规模 `full H0` 暴涨（`0.616 → 0.706`，+WL **0.7434**），但在 `Mutagenicity` 与 `strict_gine` 上 $\lambda\ge 1$ 崩至随机（AUC 0.41–0.50），源选 $\lambda=0.1$ 后 `Mutagenicity` 仍略低于原 GINE（0.7783 vs 0.7832），且在 `molhiv H3`（`full` 0.6401 / Q5 0.5661；`strict` 0.5473）大幅落后于 S10a 纯源方法。 | ① 坐实“图粗化破坏分子化学语义、且只模拟缩小不模拟放大”的核心痛点；② 提醒我们：**S10b 用的是图级 RBF MMD + 重边收缩，发论文前必须拉取官方 `DavideBuffelli/SizeShiftReg`（节点级 CMD + 官方谱粗化）做终极公平对决。** |

### 1.2 从 `SizeShiftReg` 与 S10a 粗糙版到方向 A 到底改变了什么？

| 维度 | `SizeShiftReg`（NeurIPS'22） | S10a 粗糙版 `target_wl_laplacian/1\|S` | 方向 A（本设计，`WL-Debias`） |
| --- | --- | --- | --- |
| 不变性信号来源 | 人工物理粗化（把原子合并成超节点，**破坏键拓扑**） | 源端全部真实分子的 2-hop Edge-WL $k$-NN 相似对 | 源端真实分子的**局部 WL 等价 + 显著规模差**真实分子对（**零图破坏**） |
| 对分子规模方向的支持 | 仅向下缩图（$r\in\{0.5,0.7\}$，偏利 `H0` 降规模） | 双向利用源域内部自然规模梯度（利 `H3` 升规模） | 显式沿源域规模梯度抽取“规模伪漂移子空间”，双向压制外推漂移 |
| 对同规模长程特征的保护 | 无（强 $\lambda$ 直接压塌表示至 0.47 AUC） | **无**（同规模 WL 相似对也被惩罚，导致 `Mutagenicity` 掉点） | **核心改进**：同规模分子对权为零（甚至对比保留），只惩罚跨规模差异 |
| 作用阶段 | 仅端到端重训 GNN（开销大、对 $\lambda$ 极脆弱） | 仅冻结 GINE 上的后置线性头（毫秒级，但难改编码器内部 `H0` 退化） | **双模式**：Mode 1 零重训后置线性去噪（毫秒级、严格凸）+ Mode 2 端到端 GNN 规模不变训练（正面替代 `SizeShiftReg`） |
| 读出层机制 | 常规 `mean`/`sum`/`max` 池化 | 常规 `mean+max`（暴露风险头另行独立评估） | 可选**源验证门控的尺度自洽/神经风险读出头**，消除 `max` 池化单调漂移 |

---

## 2. Research question 与 motivation

### 2.1 主研究问题

> **在分子图规模偏移下，能否仅利用源训练集中的真实分子对——约束“局部化学结构（2-hop Edge-WL）等价但图规模显著不同”的分子在 GNN 表示空间中的差异，同时保护“同规模分子间”的长程化学判别信息——在不进行破坏性图粗化、也不访问任何目标图的前提下，构建同时优于图粗化正则（`SizeShiftReg`）与强源融合基线的分子图规模泛化方法？**

英文表述：

> Under molecular graph size shift, can we replace destructive graph coarsening with a *size-discordant local-isomorphism invariance* regularizer—penalizing GNN representation drift exclusively across real source molecule pairs that share local 2-hop chemical neighborhoods yet differ in graph size, while preserving same-size long-range discriminative variance—to achieve reliable zero-target-access size generalization across both up-scale and down-scale molecular shifts?

### 2.2 核心数学洞察：为什么 S10a 的 $L_{\text{WL}}$ 在 `molhiv H3` 暴涨 +13 pp，却在 `Mutagenicity` 上掉点？

设源图集 $\mathcal{S}=\{(G_i, y_i)\}_{i=1}^n$，其标准化冻结图嵌入为 $Z_S\in\mathbb{R}^{n\times d}$，图节点数为 $v_i = |V(G_i)|$。2-hop Edge-WL 局部结构归一化直方图 $\psi_{\text{WL}}(G_i)$ 诱导对称近邻权矩阵 $W^{\text{WL}}\in\mathbb{R}_{\ge 0}^{n\times n}$。

考虑源线性头 $f(z) = w^\top z + b$ 上施加的图拉普拉斯二次惩罚：
$$w^\top \Big(\frac{1}{n} Z_S^\top L_{\text{WL}} Z_S\Big) w = \frac{1}{2n}\sum_{i,j} W_{ij}^{\text{WL}} \big(w^\top (z_i - z_j)\big)^2.$$

将其按分子对的**图规模差** $\Delta_{ij} = |v_i - v_j|$（或对数规模差 $|\log v_i - \log v_j|$）拆为两项：
$$\underbrace{\frac{1}{2n}\sum_{\Delta_{ij} \ge \delta} W_{ij}^{\text{WL}} \big(w^\top (z_i - z_j)\big)^2}_{\text{跨规模局部等价方差 } w^\top D_{\text{size}} w} \;+\; \underbrace{\frac{1}{2n}\sum_{\Delta_{ij} < \delta} W_{ij}^{\text{WL}} \big(w^\top (z_i - z_j)\big)^2}_{\text{同规模长程结构方差 } w^\top D_{\text{same}} w}.$$

- **第一项 $D_{\text{size}}$（我们真正要杀的伪规模噪音）**：两个源分子 $G_i, G_j$ 具有高度一致的 2-hop 局部化学环境（例如重复的脂肪链/芳香环单元），仅仅因为分子大小不同（如 $v_i = 18$ vs $v_j = 23$），`mean+max` 池化 GINE 就在某些嵌入方向上产生了系统性偏移 $z_i - z_j$。由于源域规模区间窄（如 `molhiv H1` 仅 $v\in[18,23]$），该偏移在源域内与标签 $Y$ 呈弱伪相关或噪声，普通岭回归会给该方向赋予非零权重；一旦外推到 $v\in[29,213]$ 的 `H3` 大图，该方向被放大 10–30 倍，直接冲垮决策边界！
- **第二项 $D_{\text{same}}$（误杀元凶！）**：两个源分子**节点数几乎相同**（$\Delta_{ij} \approx 0$），2-hop 局部直方图相似，但因为 3-hop 以上的长程环连接/取代基相对位置（如邻位 vs 对位）不同而导致 GINE 嵌入存在差异 $z_i - z_j$。在 `Mutagenicity` 中，这种同规模长程拓扑差异恰恰携带决定致突变性的核心化学信号！S10a 用各向同性 $W_{ij}^{\text{WL}}$ 把第一项和第二项混在一起惩罚，结果在 `molhiv` 上第一项占主导所以暴涨 +13 pp，而在 `Mutagenicity` 上第二项占比大，硬压 $D_{\text{same}}$ 等于把真实化学判别力给阉割了！

**推论（规模差分解原理）**：
1. 仅仅把边权改为**规模差加权** $W_{ij}^{\text{size}} = W_{ij}^{\text{WL}} \cdot \phi(|v_i - v_j|)$（令 $\phi(0)=0$），就能严格消除第二项的直接误杀；
2. 更进一步，在表示空间中，$D_{\text{size}}$ 的高能量方向若同时在 $D_{\text{same}}$ 中能量很低，则是**纯粹的规模伪漂移方向**；通过**广义瑞利商 / 对比截断算子**
   $$D_{\text{debias}} = \big(D_{\text{size}} - \gamma D_{\text{same}}\big)_+ \quad \text{或} \quad D_{\text{proj}} = P_{S_{\text{size}}} D_{\text{size}} P_{S_{\text{size}}}$$
   （其中 $(\cdot)_+$ 为对称特征值截断保 PSD，$S_{\text{size}}$ 为 $D_{\text{size}}$ 相对 $D_{\text{same}} + \epsilon I$ 的前 $r$ 个广义特征向量张成的伪规模子空间），可以在数学上精准锁定“只随规模变化、不随同规模长程化学变化”的纯伪漂移子空间！

### 2.3 核心工作假设与适用边界

1. **源域内部存在非退化的自然规模跨度**：虽然源域规模范围远小于目标域（如 `molhiv H1` 仅 $V\in[18,23]$，`Mutagenicity P1` 约 $V\in[24,38]$），但源域内部不同大小分子对的局部等价差向量 $z_i - z_j$ 已经暴露出 `mean/max` 池化漂移的主方向（S10a 在窄区间 `H1` 上已拿到 +13 pp 实证支持该假设！）。
2. **明确边界**：
   - 若源训练集**所有图的节点数严格相等**（例如全部恰为 20 个节点），则 $\Delta_{ij}\equiv 0$，纯源跨规模分子对不存在（此时需结合小幅度化学保真子图裁剪/拼接，而非盲目节点合并粗化）；
   - 若目标域发生大量源未见化学基团（如 S8c 测得 `molhiv H0` 的 WL $h=3$ 未见能量达 37.13%），仅调整冻结线性头（Mode 1）上限有限，必须依靠 Mode 2 端到端 GNN 规模不变训练。

---

## 3. 方法总览与符号

### 3.1 信息流

~~~mermaid
flowchart TB
    S["真实源训练图集 S = {(G_i, y_i)}, 节点数 v_i = |V(G_i)|"] --> WL["2-hop Edge-WL 归一化局部化学直方图 ψ_WL(G_i)"]
    WL --> KNN["构造局部化学相似近邻图 W^WL (无任何图破坏/粗化)"]
    KNN --> SPLIT["按图规模差 Δ_ij = |v_i - v_j| 拆分双算子"]
    SPLIT -->|"Δ_ij 大 (跨规模等价对)"| DSIZE["伪规模漂移算子 D_size"]
    SPLIT -->|"Δ_ij ≈ 0 (同规模相似对)"| DSAME["长程化学保留算子 D_same"]
    DSIZE --> DEBIAS["规模投影去噪算子 D_debias = (D_size - γ D_same)_+ (PSD)"]
    DSAME --> DEBIAS
    S --> MODE1["Mode 1 (零重训): 冻结 GINE 线性头凸优化 + λ w^T D_debias w"]
    DEBIAS --> MODE1
    S --> MODE2["Mode 2 (端到端 DG): 真实源分子跨规模对表征不变损失 L_CE + λ L_SD-WL"]
    SPLIT --> MODE2
    S --> EXP["可选组件: 源验证门控尺度自洽/神经暴露风险读出"]
    MODE1 --> CAL["源验证折 C_S 严格选参 (λ, γ, 门控权重) — 零目标访问"]
    MODE2 --> CAL
    EXP --> CAL
    CAL --> EVAL["目标测试图 H 直接前向推理 (升规模 H3 / 降规模 H0 / P0-P3)"]
~~~

### 3.2 主要符号

| 符号 | 含义 |
| --- | --- |
| $\mathcal{S}=\{(G_i, y_i)\}_{i=1}^n,\,\mathcal{C}_S$ | 源训练集与独立源验证/选参折（零目标数据访问） |
| $v_i = |V(G_i)|$ | 图 $G_i$ 的节点数 |
| $\psi_{\text{WL}}(G_i)$ | 源词表投影下的 2-hop Edge-WL $L_2$-归一化局部化学直方图 |
| $W^{\text{WL}}$ | 基于 $\psi_{\text{WL}}$ 余弦相似度的对称 $k$-NN 亲和矩阵 |
| $W^{\text{size}},\,W^{\text{same}}$ | 规模差加权（跨规模等价对）与同规模加权（长程对比对）亲和矩阵 |
| $L(W)$ | 对称归一化图拉普拉斯 $I - D_W^{-1/2} W D_W^{-1/2}$ |
| $D_{\text{size}},\,D_{\text{same}},\,D_{\text{debias}}$ | 中心化嵌入上的跨规模算子、同规模算子及 PSD 截断去噪算子 |
| $Z_S \in \mathbb{R}^{n\times d}$ | 源图在冻结或训练中 GNN 的读出头前图表示 |
| $\lambda \ge 0,\,\gamma \ge 0,\,\rho > 0$ | 局部结构不变正则强度、同规模保护系数、各向同性 $L_2$ 岭系数（均仅在 $\mathcal{C}_S$ 选取） |
| $h_\theta(c_v) \ge 0$ | 可选尺度自洽读出中的逐节点非负风险率函数 |

---

## 4. 冻结强底座与源端局部化学等价图

1. **强对照与复现底座（完全复用 S6/S7/S8/S10a/S10b 冻结资产）**：
   - Mutagenicity Track B：10 组源模型（`node`/`edge` × 5 种子 `3405..3409`），30 目标单元（`P0`/`P2`/`P3`），锚点 `gine_raw`、`wl_raw`、`fixed_fusion`。
   - `ogbg-molhiv` S6：2 组源模型（`full_gine` 与 `strict_gine`，种子 `3405`；正式阶段扩展 5 种子），4 目标单元（`H0`/`H3` + `H3 Q5`），锚点 `gine_raw`、`wl_raw`、`fixed_fusion`。
   - **所有方法均报告单模型性能以及按源/盲参考池与冻结 WL 做 50/50 秩融合的性能，并强制报告精确同节点数 `AUC_{=V}` 与 `AUC_{|ΔV|≤2}`**，杜绝靠纯规模单调性刷高整体 AUC 的假象。
2. **源端 2-hop Edge-WL 亲和图构造**：
   - 仅用 $\mathcal{S}$ 拟合深度 $h=2$ 的带边属性 WL 词表，计算 $L_2$-归一化稀疏特征 $\psi_{\text{WL}}(G_i)$；
   - 注意：$\psi_{\text{WL}}$ 天然具有**精确图复制不变性**（把一个分子复制 2 份拼成大图，归一化直方图完全不变！），因此两个节点数相差很大、但局部化学组成一致的分子天然具有极高余弦相似度。
   - 对每张源图检索局部余弦 Top-$k$（默认 $k=15$）构成对称 $W^{\text{WL}}$（与 S10a 口径完全对齐，便于直接做消融归因）。

---

## 5. 核心模块一：规模差加权局部结构不变正则（`Size-Discordant WL-Laplacian`）

### 5.1 规模差核与双算子精确构造

给定源图集上的 2-hop WL 亲和矩阵 $W^{\text{WL}}$，引入按源域规模标准差 $\sigma_v = \operatorname{std}_{\mathcal{S}}(\log(1+v_i))$ 归一化的无量纲规模差：
$$d_{ij}^v = \frac{|\log(1+v_i) - \log(1+v_j)|}{\sigma_v + 10^{-8}}.$$

定义两条互补的边权：
- **跨规模局部等价边权（惩罚项）**：
  $$W_{ij}^{\text{size}} = W_{ij}^{\text{WL}} \cdot \big(d_{ij}^v\big)^2 \quad \text{（消融对比硬阈值版本 } W_{ij}^{\text{WL}}\mathbf{1}[|v_i-v_j|\ge \delta]\text{）}.$$
  当 $v_i = v_j$ 时，$W_{ij}^{\text{size}} \equiv 0$，**严格不惩罚任何同规模分子对**！
- **同规模局部相似边权（保护对照项）**：
  $$W_{ij}^{\text{same}} = W_{ij}^{\text{WL}} \cdot \exp\Big(-\frac{(d_{ij}^v)^2}{2\tau_v^2}\Big), \qquad \tau_v = 0.5.$$
  集中捕捉“规模几乎相同、2-hop 相同、但长程结构不同”的分子对。

在去均值嵌入 $\tilde{Z}_S = P Z_S$（$P = I - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$，沿用 S10a 验证通过的 `pool_centered_normalized` 以保证平移不变与半正定）上计算两者的归一化图拉普拉斯算子：
$$D_{\text{size}} = \frac{1}{n} \tilde{Z}_S^\top L(W^{\text{size}}) \tilde{Z}_S, \qquad D_{\text{same}} = \frac{1}{n} \tilde{Z}_S^\top L(W^{\text{same}}) \tilde{Z}_S.$$
按迹归一化至统一尺度 $\hat{D}_{\bullet} = D_{\bullet} / \max(\operatorname{tr}(D_{\bullet})/d, 10^{-8})$，并构造**对比去噪 PSD 算子**：
$$\hat{D}_{\text{debias}}(\gamma) = \operatorname{PSD}\big(\hat{D}_{\text{size}} - \gamma \hat{D}_{\text{same}}\big), \qquad \gamma \in \{0, 0.5, 1.0\}.$$
- 当 $\gamma = 0$ 时，退化为纯跨规模 WL 拉普拉斯（已自动令同规模对权为 0）；
- 当 $\gamma > 0$ 时，任何同时在“同规模长程化学差异”中能量高的方向其惩罚特征值被削减乃至清零，**只保留纯粹随图规模变化的伪漂移子空间**！

### 5.2 Mode 1（零重训、毫秒级严格凸读出去噪）

在冻结 GNN 编码器输出 $Z_S$ 上，求解严格凸的正则化逻辑回归：
$$\min_{w\in\mathbb{R}^d,\, b\in\mathbb{R}}\; \frac{1}{n}\sum_{i=1}^n \ell_{\text{CE}}\big(y_i,\, w^\top z_i + b\big) + \frac{\rho}{2}\|w\|_2^2 + \frac{\lambda}{2}\, w^\top \hat{D}_{\text{debias}}(\gamma)\, w.$$
- **选参协议（严格零目标访问）**：仅在源验证/校准折 $\mathcal{C}_S$ 上按源验证准则（Mutagenicity：`cal` CE；`molhiv`：`H1 val` ROC-AUC；外加可选源内跨规模分桶验证，即将源域内部按规模切分小→大做源内规模验证 `Source-Internal Size-CV`！）选择 $(\rho, \lambda, \gamma)$。
- **关键诊断**：注意**源内规模切分验证（Source-Internal Size-CV）**！普通 i.i.d. 源验证（如随机划分的 `H1 val` / `cal`）与源训练集同分布，往往看不出“洗掉规模噪音”的好处（这正是 S10b 里 `H1 val` 无法从 $\lambda\in\{0.1,1,10\}$ 中挑出最优 `SizeShiftReg` 的根本原因！）。仅用源训练集内部按 $|V|$ 切出较小子集训练、较大子集验证（仍严格零目标访问！），直接构成选 $\lambda$ 的黄金无泄露标尺！

### 5.3 Mode 2（端到端 GNN 规模不变训练——正面替代 `SizeShiftReg`）

当问题不仅在读出层、还涉及编码器浅层特征（如 `molhiv H0` 降规模或新分子基准）时，将上述跨规模等价不变性直接嵌入 GNN 端到端训练：
- 对每个源训练 mini-batch $\mathcal{B}$，从源端预计算的 $W^{\text{size}}$ 中为每张图 $G_i \in \mathcal{B}$ 确定性采配对的跨规模局部等价真实源分子 $G_{j(i)} \in \mathcal{S}$（满足 $|v_i - v_{j(i)}| \ge \delta$ 且 $\cos(\psi_{\text{WL}}(G_i), \psi_{\text{WL}}(G_{j(i)}))$ 排前 $k$）；
- 前向同时编码原批与真实跨规模配对批，计算读出头前图表示 $Z(G_i), Z(G_{j(i)})$，最小化：
  $$\mathcal{L}_{\text{DG}}(\theta) = \mathcal{L}_{\text{CE}}(\mathcal{B}) + \lambda \cdot \frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}} \tilde{w}_{i,j(i)} \Big\|\frac{Z_\theta(G_i)}{\|Z_\theta(G_i)\|_2} - \frac{Z_\theta(G_{j(i)})}{\|Z_\theta(G_{j(i)})\|_2}\Big\|_2^2 \quad \text{（或同批次 CMD / 对比拉普拉斯）}.$$
- **相对 `SizeShiftReg` 的三大本质优势**：
  1. **零图破坏**：配对双方 $G_i, G_{j(i)}$ 均为合法真实化学分子，不合并原子、不撕裂芳香环与官能团；
  2. **双向尺度覆盖**：对小源图配较大真实等价分子、对大源图配较小真实等价分子，同时覆盖升规模与降规模梯度；
  3. **可与同规模对比保护联动**：加入同规模 WL 近邻且不同标签的排斥/不收缩项，彻底杜绝 `SizeShiftReg` 在 $\lambda \ge 1$ 时的表示崩塌（AUC 0.47）。

---

## 6. 核心模块二：尺度自洽读出与源门控暴露风险头（可选联合组件）

S10a 实证显示，在 `molhiv H3` 这种**累积药效团存在性任务**上，1-hop 化学暴露风险头
$$p_{\text{exp}}(G) = 1 - \exp\!\Big(-\sum_{v\in V(G)} h(c_v)\Big)$$
单模型即可拿到 `0.680 / 0.685`（NLL `0.210`、`Q5 AP 0.336`），但在非单调任务（`Mutagenicity`）与极小图（`H0`）上弱于 GINE。因此本模块采用严格的**源端条件适用性门控与神经网络泛化**：

1. **神经可加风险读出（Neural Hazard Readout）**：将离散 1-hop 词表 $h(c_v)$ 替换为 GNN 节点隐状态上的有界非负逐节点风险率 $h_\theta(u_v) = \operatorname{softplus}(a^\top u_v + b_0) / \tau_0$，对应图级对数几率 $s_{\text{haz}}(G) = \operatorname{logit}(1 - \exp(-\sum_{v\in V} h_\theta(u_v)))$；
2. **源内跨规模门控融合**：仅在**源内跨规模验证（Source-Internal Size-CV）**上检验“加入 $s_{\text{haz}}$ 后，源内较大分子子集的 NLL 与 AUC 是否同时严格改善”——若源内即呈负单调或无增益（如 `Mutagenicity`），自动门控关闭暴露分支，仅输出支柱一 `WL-Debias`，确保全数据集安全无负迁移。

---

## 7. 完整算法与默认配置

### 7.1 Mode 1（零重训凸去噪）流程伪代码

```text
输入: 冻结 GNN 编码器输出 Z_S, Z_val, Z_test；源标签 y_S, y_val；源图结构与节点数 v_S
1. 仅在 S 上拟合 2-hop Edge-WL 词表与 L2 归一化特征 ψ_WL，构造对称 k-NN 亲和矩阵 W^WL (k=15)。
2. 计算归一化规模差 d_ij^v = |log(1+v_i) - log(1+v_j)| / (std_S + 1e-8)。
3. 构造 W^size = W^WL * (d^v)^2 与 W^same = W^WL * exp(-(d^v)^2 / (2*0.5^2))。
4. 在源标准化去均值嵌入 Z̃_S 上计算迹归一化拉普拉斯算子 D̂_size, D̂_same。
5. 网格遍历 γ ∈ {0, 0.5, 1.0}、λ ∈ {0.03, 0.1, 0.3, 1.0, 3.0, 10.0}、ρ ∈ {1e-3, 1e-2, 1e-1, 1.0}：
   - 构造 D̂_debias(γ) = PSD(D̂_size - γ D̂_same)；
   - 在源内规模切分折（Source-Internal Size-CV）与源验证折上评估严格凸逻辑回归，按预注册源准则锁定 (ρ*, λ*, γ*)。
6. 用 (ρ*, λ*, γ*) 在完整源集 S 上拟合最终凸读出头 (w*, b*)，对目标图 H 一次性前向预测（同时输出单模型与 +WL 50/50 秩融合）。
```

### 7.2 默认配置与开销
- **Mode 1（冻结特征凸去噪）**：纯 CPU 求解，34 单元全量耗时 **< 30 秒**，严格凸、唯一全局解、零随机方差。
- **Mode 2（端到端 GNN 训练）**：与 S10b `SizeShiftReg` 同硬件/同轮次协议；单模型无需每批重做粗化（跨规模真实分子对在源端一次性查表预计算），显存与训练耗时低于 `SizeShiftReg`。

---

## 8. 这版如何回应前十二轮（S1–S10b）的问题

| 前期痛点 | 方向 A 的针对性解决 |
| --- | --- |
| S2–S9 CELA 与 S10a/b UDA/TTA 全线撞上非可识别硬墙 | 彻底退出纯无标签目标适配，不依赖目标分布猜测 $P_T(Y\mid G)$，转攻确定性的源端结构不变性（DG）。 |
| S10a 各向同性 $L_{\text{WL}}$ 在 `Mutagenicity` 上掉点 | 用规模差核 $W^{\text{size}}$ + 对比保护算子 $(D_{\text{size}} - \gamma D_{\text{same}})_+$ 精准切除同规模长程特征误杀。 |
| S10b `SizeShiftReg` 图粗化捏碎分子、$\lambda\ge 1$ 崩塌且对 `H3` 乏力 | 用真实跨规模 WL 等价分子对替代破坏性粗化，不毁化学键、同时覆盖升/降规模、且在 `molhiv H3` 已实测领先 +10 pp 以上。 |
| S10b `H1 val` 同分布验证无法选出规模泛化最优 $\lambda$ | 引入严格零目标访问的**源内跨规模切分验证（Source-Internal Size-CV）**，专门评价跨规模外推能力。 |

---

## 9. 与已有工作的关系及创新边界

| 相关方向与代表工作 | 已有工作做了什么 | 方向 A 的本质区别 |
| --- | --- | --- |
| **`SizeShiftReg`**（Buffelli et al., NeurIPS 2022）[P11] | 对训练图施加谱/重边粗化，用节点嵌入 CMD 拉近原图与缩小图分布。 | **不破坏分子拓扑**、无需构造人造缩小图；利用源域真实跨规模 2-hop WL 等价分子对，显式保护同规模长程判别方差，兼具毫秒级凸后置去噪与端到端形式。 |
| **`DISGEN`**（Huang et al., ICML 2024）[P6] | 通过解耦表示学习分离图规模因子与任务因子。 | 不需要复杂对抗/变分隐变量解耦，直接借助确定性 2-hop 化学等价几何显式定义伪规模子空间，数学性质透明、凸优化可审计。 |
| **局部结构与规模泛化理论**（Yehudai et al., ICML 2021）[P3] | 指出 $d$-pattern（局部树结构）分布偏移导致 GNN 无法规模泛化。 | 从诊断走向可计算正则：直接把“相同局部 $d$-pattern（2-hop WL）但不同图规模”的嵌入漂移显式构造成半正定拉普拉斯算子并投影消除。 |
| **`TENT` / `EATA` / `SAR`**（ICLR'21 / ICML'22 / ICLR'23）[P16–P18] | 测试时利用目标无标签熵最小化更新归一化层。 | 零目标访问、零测试时崩塌风险（不依赖类别平衡），且 S10b 已证实三者在分子规模偏移上全部失效。 |

**最尖锐的审稿人质疑将是**：
> 1. 你们在 `molhiv` 上拿的提升，对比的 `SizeShiftReg` 是不是你们自己改写的 MMD 版，换用官方开源 `DavideBuffelli/SizeShiftReg`（节点级 CMD + 官方谱粗化）还能赢吗？
> 2. 只靠 `molhiv` 和 `Mutagenicity` 两个数据集够吗？在更多分子图规模偏移基准（且包含非单调任务、降规模任务、多骨干 GIN/GCN/GraphSAGE）上是否都成立？
> 3. 源端 WL 拉普拉斯如果只在冻结线性头上加正则，会不会被嫌“太简单、只是线性探针技巧”？端到端训练是否比冻结后置更强（尤其在 `H0` 上）？

这三个问题将直接作为第 10 节与《方向 A 研究计划》的核心通关任务。

---

## 10. 前置低成本生杀门槛与归因实验设计

沿用 CELA v4/S9 验证成功的“**先过低成本生杀门槛，再扩全量重训与多数据集**”铁律：

| 门槛 | 检验内容与预计成本 | 硬通过标准 | 未通过的止损/调整 |
| --- | --- | --- | --- |
| **Gate A1（核心消融生杀门）** | 复用 S10a 冻结特征（纯 CPU **~3 分钟**），在 Mutagenicity 30 单元 + `molhiv` 4 单元上对比：① 各向同性 $L_{\text{WL}}$（S10a 基线）；② 规模差加权 $D_{\text{size}}$（$\gamma=0$）；③ 对比保护算子 $(D_{\text{size}}-\gamma D_{\text{same}})_+$；④ `Source-Internal Size-CV` 自动选参。 | ① **保住 `molhiv H3` 优势**：`full H3 Q5` 维持 $\ge 0.675$（`=V` $\ge 0.665$），`strict H3` 维持 $\ge 0.625$；② **治好 `Mutagenicity` 掉点**：`mut/all`、尤其是 `node/P3` 与 `edge/P3` **不再低于普通源岭回归与 `fixed_fusion`**（相对 S10a 各向同性版提升 $\ge +2.5\text{ pp}$），且不破坏 `molhiv H0`。 | 若即使令同规模权为 0 且 $\gamma > 0$，仍无法在 `Mutagenicity` 止血同时保住 `molhiv H3`，说明 2-hop WL 局部等价与规模伪漂移不可线性分离——立即降低方向 A 优先级、重心转投方向 B。 |
| **Gate A2（官方源码基线对齐）** | 拉取官方开源 `DavideBuffelli/SizeShiftReg`（节点级 CMD + 官方谱粗化），严格接入我们的 S6/S7 GINE 与同划分，在 `molhiv H0/H3` + `Mutagenicity P3` 上跑出官方客观标尺。 | 明确记录官方 `SizeShiftReg` 真实成绩，并验证方向 A（Mode 1 + Mode 2）在升规模 `H3` 与 `Mutagenicity` 综合表现上**明确压过官方 `SizeShiftReg`**。 | 若官方 CMD 版 `SizeShiftReg` 在 `H3` 与 `Mutagenicity` 上已大幅强于我们且无崩塌，重新评估创新边界。 |
| **Gate A3（端到端与多数据集普适性）** | 将 Mode 2 端到端训练扩展至 **4–5 个全新未碰过的分子规模偏移基准**（如 `ogbg-molbace`、`ogbg-molbbbp`、`ogbg-moltox21`、`ogbg-molsider`、`PROTEINS` 按节点数分桶迁移，多随机种子、跨 GIN/GINE/GCN 骨干），执行严格两阶段盲封存。 | 在至少 **4/5** 个真实分子/生物图规模偏移基准的升规模方向上稳定超越 `ERM`、官方 `SizeShiftReg`、`DISGEN`、`TENT/SAR`，且在降规模与 `AUC_{=V}` 同规模口径下无显著负迁移。 | 按实际通过边界诚实界定适用条件（例如明确标定仅适用于局部子结构覆盖率高于阈值 $\tau$ 的分子域）。 |

---

## 11. 按 ICML / NeurIPS 标准，当前设计具备什么、还缺什么

### 11.1 已具备的部分
- **已有真实的零标签合规盲测收益**：S10a 已经证明纯源端 2-hop WL 拉普拉斯（`0.669 / Q5 0.685 / =V 0.681`）与 1-hop 暴露风险头（`0.680–0.701`）在最难的 `molhiv H3` 上大幅超越冻结基线和 S10b 外部基线。
- **反面批判证据极硬**：S1–S10b 提供了完整、严格盲控的“主流 TTA 全灭 + 非可识别性 + 图粗化毁化学语义”实证靶子。
- **数学机制透明**：把各向同性 $L_{\text{WL}}$ 按规模差拆为 $D_{\text{size}}$ 与 $D_{\text{same}}$ 直接解释了 S10a 跨数据集异号的根因。

### 11.2 仍缺的关键证据
- **Gate A1 尚未实测**：`Size-Discordant WL-Laplacian` 能否真的在保住 `molhiv H3` 的同时治好 `Mutagenicity` 掉点，目前仍是未验证假设。
- **缺少官方源码版 `SizeShiftReg`（CMD）与 `DISGEN` 对照**：S10b 的 `SizeShiftReg` 是图级 MMD 改写版，审稿人必问官方 CMD 版表现。
- **缺少 Mode 2 端到端训练与多数据集独立验证**：目前仅在 `Mutagenicity` 和 `molhiv`（单种子）两个开发集上跑过，必须扩展多随机种子与 4–5 个新 OGB/TU 分子基准。

### 11.3 待检验的候选论文贡献表达（实验支持前仅作假设）
1. 系统揭示分子图规模偏移下现有无标签 TTA（`TENT`/`EATA`/`SAR`）失效与图粗化规模正则（`SizeShiftReg`）破坏化学语义且偏重降规模的双重机理，并确立精确同节点数 `AUC_{=V}` 评测标尺。
2. 提出无需图粗化的**规模差局部化学不变正则（`Size-Discordant WL-Laplacian`）**，通过显式分离跨规模局部等价漂移（$D_{\text{size}}$）与同规模长程化学方差（$D_{\text{same}}$），兼顾毫秒级冻结读出纠偏与端到端 GNN 规模泛化训练，并辅以源内跨规模验证与尺度自洽读出机制。
3. 在多个真实分子与生物图规模迁移基准上，全面超越官方 `SizeShiftReg`、`DISGEN`、主流 TTA 及强源融合基线。

---

## 12. 可直接扩写的论文动机段落

Size generalization on molecular graphs remains notoriously fragile: message-passing GNNs trained on medium-sized molecules suffer dramatic ranking degradation when deployed on much larger compounds, yet our controlled empirical audit across Mutagenicity and `ogbg-molhiv` demonstrates that both modern test-time adaptation methods (`TENT`, `EATA`, `SAR`) and generative structural-shift tilts fail to recover target ranking due to severe class imbalance and fundamental label-free non-identifiability. Existing source-only size-generalization regularizers such as `SizeShiftReg` attempt to induce scale invariance via graph coarsening, but contracting atoms into supernodes distorts chemically decisive motifs (such as aromatic rings and mutagenic functional groups), causes representation collapse under moderate regularization, and inherently simulates only *down-scale* contraction rather than *up-scale* growth. We show that destructive coarsening is unnecessary: real source training sets already contain pairs of chemically valid molecules that share near-identical 2-hop local Weisfeiler–Lehman neighborhoods while differing naturally in graph size. Crucially, however, naive isotropic WL-manifold regularization penalizes *same-size* locally similar pairs as well, erasing long-range topological signals on tasks like Mutagenicity. By decomposing the source local-equivalence Laplacian into a *size-discordant drift operator* ($D_{\text{size}}$) and a *same-size long-range operator* ($D_{\text{same}}$), we isolate and suppress the spurious pooling-drift subspace without fabricating corrupted graphs or touching target data—delivering both a closed-form convex readout debiaser and an end-to-end GNN size-generalization regularizer.

---

## 参考资料

### A. 本项目已有实验（S2–S8 固定于提交 `f4ef183`，S8b–S10b 为本地完整盲控归档）
- **E1–E8.** S2–S8（见 `CELA_v4_Substructure_Shift_Adaptation_Design_CN.md` 参考资料 A）。
- **E9.** S8b：Mutagenicity 线性上限解剖与核锐度反事实诊断（`experiments/s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/REPORT.md`，盲封存 `252a0554...`）。
- **E10.** S8c：`ogbg-molhiv` 线性上限解剖与机制诊断（`experiments/s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/REPORT.md`，盲封存 `74b80a8b...`）。
- **E11.** S9：CELA v4 前置生杀门槛检验（`experiments/s9_CELAv4前置生杀门槛检验_20261206/REPORT.md`，盲封存 `dd0d51dc...`）。
- **E12.** S10a：路线 B 三载体无标签预检与同规模验证（`experiments/s10a_路线B三载体无标签预检与同规模验证_20261206/REPORT.md`，盲封存 `e8e90611...`）。
- **E13.** S10b：外部顶会基线对照（TENT / EATA / SAR / SizeShiftReg）（`experiments/s10b_外部顶会基线对照_TENT_EATA_SizeShiftReg_20261206/REPORT.md`，盲封存 `8e80a276...`）。

### B. 相关论文与开源基线
- **P1.** Shervashidze et al. *Weisfeiler-Lehman Graph Kernels*. JMLR, 2011.
- **P2.** Belkin, Niyogi, Sindhwani. *Manifold Regularization*. JMLR, 2006.
- **P3.** Yehudai et al. *From Local Structures to Size Generalization in Graph Neural Networks*. ICML, 2021.
- **P6.** Huang et al. *Enhancing Size Generalization in GNNs through Disentangled Representation Learning (DISGEN)*. ICML, 2024.
- **P11.** Buffelli, Liò, Vandin. *SizeShiftReg: a Regularization Method for Improving Size-Generalization in GNNs*. NeurIPS, 2022（官方仓库：`DavideBuffelli/SizeShiftReg`）.
- **P16.** Wang et al. *Tent: Fully Test-Time Adaptation by Entropy Minimization*. ICLR, 2021（官方仓库：`DequanWang/tent`）.
- **P17.** Niu et al. *Efficient Test-Time Model Adaptation without Forgetting (EATA)*. ICML, 2022（官方仓库：`mr-eggplant/EATA`）.
- **P18.** Niu et al. *Towards Stable Test-Time Adaptation in Dynamic Wild World (SAR)*. ICLR, 2023 Oral（官方仓库：`mr-eggplant/SAR`）.
