# S11A 实验设计规范（方向 A P0 生杀门槛）：规模差 WL 不变正则前置验证

**实验目录**：`experiments/s11a_规模差WL不变正则前置验证_20261206/`  
**实验性质**：方向 A（纯源端图规模泛化 DG，零目标标签、零目标拟合、零 GNN 重训）的 **P0 前置低成本生杀门槛检验（`[PRE-GATE DIAGNOSTIC]`）**。  
**核心检验目标**：S10a 实测发现纯源端各向同性 2-hop WL 拉普拉斯正则（`target_wl_laplacian/1|S`）在 `ogbg-molhiv H3` 暴涨（`Q5 0.555 → 0.685`，`=V 0.681`），但在 `Mutagenicity` 上掉点（`node/P3 +WL 0.699` < `fixed_fusion 0.742`）。本实验检验：将其升级为**规模差加权与同规模保护的 `Size-Discordant WL-Laplacian`**（并配套**源内跨规模验证 `Source-Internal Size-CV`** 与**源门控暴露风险头**）后，能否在**保住 `molhiv H3` 大幅领先的同时，彻底治好 `Mutagenicity` 掉点**。

**严格两阶段盲门控**：Phase 1 全程仅访问源集 $(S, y_S, \mathcal{C}_S)$ 及无标签目标图特征（目标池 $A$ 仅作为 `+WL` 50/50 经验秩融合的固定参考池，**不参与任何模型参数拟合或选参**！）；全部盲预测写入 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`）后，Phase 2 方可按白名单读取真实 `H` 标签评分，最后独立子进程执行 `bash run.sh verify`。严禁修改 S1–S10b 或 `cela/` 任何文件。

---

## 1. 上游冻结资产复用与评测范围

1. **评测范围（34 单元，与 S9/S10a/S10b 100% 对齐）**：
   - Mutagenicity Track B：30 单元（`node`/`edge` × `P0`/`P2`/`P3` × `3405..3409`，复用 10 组源模型）；
   - `ogbg-molhiv` S6：4 单元（`full_gine`/`strict_gine` × `H0`/`H3`，种子 `3405`，`H3` 同步评测 `Q5`）。
2. **上游 SHA-256 绑定**：复用 S10a 全部上游冻结清单（`s8_sha256`、`s8b_blind_sha256`、`s8c_blind_sha256`、`s6 a/b`），并复用 S10a 的 `s10_assets.py`、`s10_linear.py`、`s10_laplacian.py`、`s10_exposure.py`、`s10_stats.py` 核心模块（只读导入并校验其 SHA-256，不重复做 PyTorch 节点回放，纯 CPU 全量预计 **~2–4 分钟**）。

---

## 2. 纯源端算子家族与消融设计（零目标访问拟合）

在每组源模型的源训练集 $S$ 上，复用 S10a 的 `Scaler.fit(s.mean_max)` 标准化冻结 GINE 图嵌入 $Z_S$，先按 S10a 口径在源验证折 $\mathcal{C}_S$ 选出基础 $L_2$ 岭系数 $\rho^\star$（对应 `plain_source_ridge` 基线）。基于源图 2-hop Edge-WL 归一化特征 $\psi_{\text{WL}}$ 的对称 $k=15$ 近邻亲和矩阵 $W^{\text{WL}}$ 与节点数 $v_i = |V(G_i)|$，定义归一化规模差：
$$d_{ij}^v = \frac{|\log(1+v_i) - \log(1+v_j)|}{\operatorname{std}_S(\log(1+v)) + 10^{-8}}.$$

构造以下 **5 类纯源端正则算子**（均采用 S10a 验证通过的 `pool_centered_normalized` $D(W) = \operatorname{PSD}(\tilde{Z}_S^\top L(W) \tilde{Z}_S / n)$，且在组合前按迹归一化 $\hat{D} = D / \max(\operatorname{tr}(D)/d, 10^{-8})$）：

1. **`plain_source_ridge`（$\lambda = 0$ 对照）**：普通源 $L_2$ 逻辑回归（基准锚点，校验与 S10a `excess_covariance|S` 一致）。
2. **`iso_wl_lap`（S10a 复现基线）**：各向同性 $W^{\text{WL}}$，$\lambda \in \{0.1, 1.0, 10.0\}$（验证 $\lambda=1$ 与 S10a `target_wl_laplacian/1|S` 数值一致）。
3. **`size_weighted_wl`（规模差加权核心方法）**：
   $$W_{ij}^{\text{size}} = W_{ij}^{\text{WL}} \cdot (d_{ij}^v)^2,$$
   当 $v_i = v_j$ 时权重严格为 0，零误杀同规模长程化学差异！扫描 $\lambda \in \{0.1, 0.3, 1.0, 3.0, 10.0\}$。
4. **`contrastive_wl_debias`（对比同规模保护核心方法）**：
   令 $W_{ij}^{\text{same}} = W_{ij}^{\text{WL}} \cdot \exp\!\big(-(d_{ij}^v)^2 / (2 \cdot 0.5^2)\big)$，构造迹归一化后的 PSD 截断对比算子：
   $$\hat{D}_{\text{debias}}(\gamma) = \operatorname{PSD}\big(\hat{D}_{\text{size}} - \gamma \hat{D}_{\text{same}}\big), \qquad \gamma \in \{0.5, 1.0\},$$
   扫描 $\lambda \in \{0.1, 0.3, 1.0, 3.0, 10.0\}$（若 $\operatorname{tr}(\hat{D}_{\text{debias}}(\gamma)) < 10^{-8}$ 则安全退化为 $\lambda=0$ 岭回归并记录日志）。
5. **`hard_gap_wl`（硬规模差消融）**：
   $$W_{ij}^{\text{gap}} = W_{ij}^{\text{WL}} \cdot \mathbf{1}[|v_i - v_j| \ge \delta],$$
   默认 $\delta = 3$（若保留边数不足 $W^{\text{WL}}$ 的 10%，自动确定性放宽至 $\delta = 2$ 再至 $\delta = 1$ 并记录实际 $\delta$），扫描 $\lambda \in \{0.1, 1.0, 10.0\}$。
6. **WL 深度敏感性附加消融（固定 $\lambda = 1.0$）**：`size_weighted_wl_h1`（1-hop Edge-WL）与 `size_weighted_wl_h3`（3-hop Edge-WL），检验 2-hop 粒度是否最优。

---

## 3. 严格零目标访问的源端选参协议（对比 i.i.d. 验证 vs 源内跨规模验证）

对 `iso_wl_lap`、`size_weighted_wl`、`contrastive_wl_debias`（联合选 $\gamma \in \{0.5, 1.0\}$ 与 $\lambda$）与 `hard_gap_wl`，同时评估三种**严格零目标访问**的自动选参方式（所有选参完成后，再用选中超参在完整源训练集 $S$ 上重拟合最终凸头）：

1. **`iid_val`（传统同分布源验证）**：Mutagenicity 按 `cal` CE 最小选参，`molhiv` 按 `H1 val` ROC-AUC 最大选参（并列取更小 $\lambda$、更小 $\gamma$）。
2. **`size_cv_up`（源内升规模切分验证）**：仅在源训练集 $S$ 内部，按 `(v_i, gid)` 稳定升序切出较小 70% 训练、较大 30% 验证（`molhiv` 按验证折 ROC-AUC 最大，Mutagenicity 按验证折 CE 最小；若切分验证折单类则安全回退 `iid_val`），专门挑选具有跨规模外推能力的 $(\lambda, \gamma)$。
3. **`size_cv_bi`（源内双向规模验证）**：取 `小70%→大30%` 与 `大70%→小30%` 两个方向源内验证准则的均值，同时兼顾升规模与降规模泛化！

---

## 4. 可加化学暴露风险头的源内自动门控检验（`gated_exposure`）

为验证能否不靠人工指定数据集、**纯靠源内信号自动决定是否启用 1-hop 化学暴露风险头**：
- 复用 S10a 的 `exposure_partial_id|S`（纯源 1-hop 暴露风险模型），在 `size_cv_up` 的较小 70% 源图上分别拟合 `contrastive_wl_debias` 与 `exposure|S`；
- 在较大 30% 源验证折上，比较“单用 `contrastive_wl_debias`”与“二者 50/50 源秩融合”的 ROC-AUC 与 NLL：当且仅当融合在大 30% 源验证折上 **AUC 严格提升 $\ge +0.005$ 且 NLL 不恶化** 时，门控开启 `gated_exposure_on=True`（否则关闭，退回纯 `contrastive_wl_debias`）；
- 记录每组源模型的门控开关状态与源内检验差值（直接观察能否自动在 `molhiv` 开启、在 `Mutagenicity` 关闭！）。

---

## 5. 统一评分、配对自助法与 P0 生杀判定标准

1. **所有方法均报告两套读出**：单模型（`single`）与按冻结参考池（Mutagenicity `A_r`、`molhiv` `A`）和冻结 WL-SVM 做 50/50 经验中秩融合（`wl`）。
2. **指标与配对比较**：完整对齐 S10a 口径（`auc`, `ap`, `same_v`, `near_v`, `nll`, `brier`, `natural_acc`, `equal_acc`，`molhiv H3` 单列 `Q5`），并用 200 次同步图簇配对自助法输出每项新方法相对三个关键参照的 95% 置信区间：
   - 相对 `iso_wl_lap/1`（验证是否治好 Mutagenicity 掉点并保住 `molhiv H3`）；
   - 相对 `plain_source_ridge`（验证规模差正则相对普通源岭的纯增量）；
   - 相对 `fixed_fusion`（验证融合后是否超过强源固定融合）。
3. **必录机制诊断量**：每个源模型的 $\operatorname{tr}(D_{\text{size}})$、$\operatorname{tr}(D_{\text{same}})$、$\hat{D}_{\text{size}}$ 与 $\hat{D}_{\text{same}}$ 前 16 维主子空间平均主夹角余弦、$W^{\text{size}}$ 非零边比例、最终权重 $w^\star$ 的瑞利商比值 $\frac{w^\top \hat{D}_{\text{size}} w}{w^\top \hat{D}_{\text{same}} w + 10^{-12}}$，以及 `size_cv` 选中的 $(\lambda, \gamma)$ 与门控状态。
4. **P0 硬生杀标准（报告顶部显式汇总 PASS / FAIL 判定表）**：
   - **条件 1（保住 `molhiv H3` 优势）**：`size_weighted_wl` 或 `contrastive_wl_debias`（按 `size_cv` 或默认 $\lambda=1$）在 `mol/full_gine/H3 Q5` 上维持 `AUC ≥ 0.675`（`same_v ≥ 0.665`），且 `mol/strict_gine/H3` 维持 `AUC ≥ 0.625`；
   - **条件 2（治好 `Mutagenicity` 掉点）**：同一方法在 Mutagenicity `mut/node/P3` 与 `mut/edge/P3`（+WL 融合口径）均不再显著低于 `fixed_fusion`（容差 $\ge -0.005$）且相对 `iso_wl_lap/1` 显著回升（$\ge +0.020$）；
   - **条件 3（不破坏 `molhiv H0`）**：在 `mol/full_gine/H0` 与 `mol/strict_gine/H0` 上相对 `gine_raw` / `fixed_fusion` 无显著负迁移（$\ge -0.010$）。

---

## 6. 单元测试与验证门槛（禁止在交付前跑正式全量实验）

- 临时目录 `pytest`（零真实 `H` 标签读取）必须覆盖：
  1. $v_i = v_j$ 时 $W^{\text{size}}_{ij} \equiv 0$、$D_{\text{size}}$ 与 $\hat{D}_{\text{debias}}(\gamma)$ 严格对称半正定与平移不变；
  2. $\gamma = 0$ 时 $\hat{D}_{\text{debias}}(0) = \hat{D}_{\text{size}}$；极端高 $\gamma$ 导致全负特征值时安全退化为 $\lambda=0$ 不产生 NaN；
  3. `size_cv_up` / `size_cv_bi` 严格仅使用源训练集 $S$（与 $A, H$ 物理隔离）；
  4. 盲门控在未封存或篡改盲产物时拒绝读 `H` 标签（`PermissionError`），端到端合成测试通过 `BLIND FREEZE` → 评分 → `REPORT.md` → 独立 `verify`。
