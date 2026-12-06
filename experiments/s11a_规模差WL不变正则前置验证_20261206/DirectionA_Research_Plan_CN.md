# 方向 A 研究计划：源端局部结构不变正则与尺度自洽读出（按优先级排序）

**对应设计文档**：`DirectionA_Source_WL_Invariance_DG_Design_CN.md`  
**制定日期**：2026-12-06  
**核心原则**：**严格执行“先低成本排雷、后重资产扩张”**；所有开发集与新增确认集均保持严格两阶段盲门控（`BLIND FREEZE` + 独立重评分 `INDEPENDENT VERIFY`），严禁修改 S1–S10b 或 `cela/` 历史冻结资产。

---

## 优先级总览与里程碑门控

| 优先级 | 阶段代号 | 核心任务 | 预计耗时与算力 | 生杀判定标准（Go / No-Go） |
| :---: | :--- | :--- | :---: | :--- |
| **P0** | **S11A-Gate1** | 规模差加权 WL 拉普拉斯（$D_{\text{size}}, D_{\text{same}}$）+ 源内跨规模选参快速验证（冻结特征） | **~5 分钟（纯 CPU）** | **必须通过**：保住 `molhiv H3 Q5 ≥ 0.675`（`=V ≥ 0.665`）的同时，彻底消除 `Mutagenicity P0/P2/P3` 掉点（不低于普通源岭回归与 `fixed_fusion`）。 |
| **P1** | **S11A-Official** | 拉取官方开源 `DavideBuffelli/SizeShiftReg`（节点级 CMD + 官方谱粗化）及 `DISGEN` 做公平基线标尺核验 | **~1–2 小时（4× 3090）** | 拿到审稿人零质疑的官方外部标尺，确认方向 A Mode 1 在 `molhiv H3` 与 `Mutagenicity` 综合表现上仍明确领先。 |
| **P2** | **S12A-E2E** | Mode 2 端到端 GNN 跨规模等价不变训练 + 源门控尺度自洽/神经暴露风险读出 | **~2–3 小时（4× 3090）** | 在 `molhiv`（扩展 5 种子，同时看 `H3` 升规模与 `H0` 降规模）与 `Mutagenicity` 上验证端到端优于官方 `SizeShiftReg` 且无 $\lambda$ 崩塌。 |
| **P3** | **S13A-Confirm** | 新增 4–5 个从未触碰过的真实分子/生物图规模迁移盲测确认集 + 多 GNN 骨干（GIN/GINE/GCN）+ 论文制图写作 | **~半天–1 天（4× 3090）** | 至少 4/5 个新数据集升规模方向稳定胜出（含 `AUC_{=V}`），且官方 `TENT/EATA/SAR`（含二分类超参扫格）对齐复核完毕。 |

---

## 详细执行清单（按优先级严格排序）

### 【P0 — 最高优先级，决定方向 A 生死】S11A-Gate1：规模差分解 WL 拉普拉斯快速验证

- **为什么要立刻排第一**：方向 A 在 `molhiv H3` 上已有 S10a 的现成暴涨证据（`0.555 → 0.685`），唯一致命悬念是**“去掉同规模误杀后，能不能在不损失 `molhiv H3` 的前提下治好 `Mutagenicity` 掉点？”**。且只需复用 S10a 已冻结特征，纯 CPU 几分钟即出铁板结论。
- **具体事项**：
  1. **实验设计与零泄露校验**：在新建目录 `experiments/s11a_规模差WL不变正则前置验证_20261206/` 编写轻量实验脚本，复用 S8/S8b/S8c/S10a 冻结摘要，严格执行两阶段盲封存。
  2. **四组核心消融对照（34 单元全跑）**：
     - `iso_wl_lap`：复现 S10a 各向同性 $L_{\text{WL}}$ 基线；
     - `size_weighted_wl`：规模差加权 $W_{ij}^{\text{size}} = W_{ij}^{\text{WL}}\cdot (d_{ij}^v)^2$（同规模对权严格为 0）；
     - `contrastive_wl_debias`：对比保护算子 $\hat{D}_{\text{debias}}(\gamma) = \operatorname{PSD}(\hat{D}_{\text{size}} - \gamma \hat{D}_{\text{same}})$，$\gamma\in\{0.5, 1.0\}$；
     - `hard_gap_wl`：硬规模差阈值对照 $W_{ij}^{\text{WL}}\mathbf{1}[|v_i - v_j| \ge \delta]$（$\delta \in \{3, 5\}$）。
  3. **选参机制验证（严格零目标访问）**：对比普通源验证（`H1 val` / `cal`）与**源内跨规模切分验证（Source-Internal Size-CV：源域按节点数升序切 70% 较小图训练、30% 较大图验证选 $\lambda,\gamma$）**。
  4. **可加暴露风险头的源内门控体检**：检验仅凭 Source-Internal Size-CV 能否自动在 `molhiv` 开启暴露风险分支、在 `Mutagenicity` 自动关闭（防止非单调任务误用）。
  5. **机制诊断输出**：对比 `D_size` 与 `D_same` 的主特征空间夹角，以及学得权重 $w^\star$ 在 `D_size` vs `D_same` 上的瑞利商比值。
- **分叉决策**：
  - **Pass**：立刻进入 P1；
  - **Fail（若 Mutagenicity 仍显著掉点或 `molhiv H3` 优势消失）**：诊断是否因 2-hop WL 粒度过粗/过细（快测 1-hop 与 3-hop），若仍无效则果断冻结方向 A、全力投入方向 B！

---

### 【P1 — 审稿人级防质疑标尺】S11A-Official：官方开源基线源码对齐

- **目标**：彻底消除“自己实现的基线是否有偏差”的隐患，把对比标尺升级为**直接调用作者开源源码**。
- **具体事项**：
  1. **官方 `SizeShiftReg` 对齐**：拉取 `DavideBuffelli/SizeShiftReg` 官方仓库，完整保留其**节点级嵌入 CMD（Central Moment Discrepancy）损失**与**官方 `graph_coarsening` 谱粗化（SGC / MLGC）**，严格接入我们的 S6/S7 GINE 与同源划分、同随机种子，先在 `molhiv H0/H3` 与 `Mutagenicity P3` 核验其真实成绩（对比 S10b 的图级 MMD 版）。
  2. **官方 `TENT` / `EATA` / `SAR` 二分类公平扫格**：直接导入 `DequanWang/tent`、`mr-eggplant/EATA`、`mr-eggplant/SAR` 核心类，针对二分类不平衡补跑宽容超参档（如把 `SAR` 重置阈值从 `0.05` 降至 `0.01` 与关闭重置、给 `EATA` 测不含余弦过滤的 `ETA`），确认“主流 TTA 失效”结论在任何合理超参下均不可推翻。
  3. **补充强规模泛化对比对手**：视代码可用性接入 `DISGEN`（ICML 2024）或 `Yehudai et al.`（ICML 2021）标准局部结构基线。

---

### 【P2 — 从后置去噪升级为完整顶会方法】S12A-E2E：端到端 GNN 训练与统一读出

- **目标**：回应“仅做冻结线性探针略显单薄”的潜在审稿意见，并检验端到端训练能否**同时修复降规模 `H0` 退化**。
- **具体事项**：
  1. **实现 Mode 2 端到端跨规模等价正则**：基于预计算的真实源跨规模 2-hop WL 近邻对，在 GINE 训练中联合优化 $\mathcal{L}_{\text{CE}} + \lambda \mathcal{L}_{\text{SD-WL}}$（对比余弦距离、对齐 CMD 与同规模保护项）。
  2. **实现神经尺度自洽读出消融**：对比标准 `mean+max`、无浅层 `L0` 池化、与门控神经风险读出（`Neural Hazard Readout`）。
  3. **`ogbg-molhiv` 扩展 5 随机种子（`3405..3409`）**：消除目前 `molhiv` 仅单种子 `3405` 的方差风险，输出 5 种子均值 ± 标准差与同步图簇配对 95% 区间。
  4. **全面消融**：对比 `Mode 1（冻结零重训）` vs `Mode 2（端到端）` vs `Mode 2 + Mode 1 联合` 在 `H0`、`H3`、`H3 Q5`、`AUC_{=V}` 及 `Mutagenicity` 6 方向上的精度与耗时权衡。

---

### 【P3 — 独立盲测确认集与论文完稿】S13A-Confirm：多分子基准泛化与论文资产沉淀

- **目标**：彻底跳出反复使用的两个开发集（`Mutagenicity` 与 `molhiv`），在从未触碰过的独立确认集上证明普适性。
- **具体事项**：
  1. **构建 4–5 个新分子/生物图规模偏移盲测确认集**：
     - `ogbg-molbace`、`ogbg-molbbbp`、`ogbg-moltox21`（多任务挑典型子任务）、`ogbg-molsider` 或 `ogbg-molclintox`，加非化学生物图 `PROTEINS`（或 `DD` / `NCI1`）；
     - 统一采用严格按节点数分位数划分的升规模（中→大）与降规模（中→小）协议，**严格锁定一次性盲封存评测**，绝不在确认集上调参。
  2. **多 GNN 骨干普适性验证**：除 `GINE` 外，补充 `GCN` 与 `GraphSAGE`（或 `GAT`）验证 `Size-Discordant WL-Laplacian` 不依赖特定 GNN 架构。
  3. **理论完善**：补充简明命题/定理——在线性或局部 Lipschitz GNN 池化模型下，证明当伪规模偏移位于跨规模局部等价子空间时，最小化 $w^\top \hat{D}_{\text{debias}} w$ 可严格收紧目标升规模域上的同规模排序风险上界。
  4. **论文图表与可复现包整理**：汇总全量盲测表、同规模 `AUC_{=V}` 拆解图、伪规模子空间频谱诊断图、与官方 `SizeShiftReg`/`TENT`/`EATA`/`SAR` 对比图，整理独立匿名代码仓库。

---

## 风险清单与应对预案

1. **风险 1（源内规模跨度过窄）**：若某些新数据集源训练集节点数方差极小导致跨规模真实对稀少，应对方案为在源内允许温和跨度配对（Top-$k$ 化学相似且 $|v_i - v_j| \ge 2$）加连续权重 $(d_{ij}^v)^2$，避免硬阈值断边。
2. **风险 2（`H0` 降规模 WL 未见能量高）**：若 Mode 2 在 `H0` 上仍无法追平 `SizeShiftReg` 的缩图优势，诚实将其定位为互补机制（并测试“轻量 WL-保真子图裁剪 + `WL-Debias`”是否兼顾 `H0` 与 `H3`）。
3. **风险 3（源内跨规模选参噪声）**：若小数据集（如 `molbace` ~1,500 图）源内按规模切分后验证折阳性样本过少，应对方案为采用**分层 5 折源内规模加权验证**，或将 $\lambda$ 固定为迹归一化后的单一默认值（检验超参鲁棒性，直接反衬 `SizeShiftReg` 对 $\lambda$ 极脆弱的缺陷！）。
