# S11B 实验设计规范（方向 B P0 生杀门槛）：极少目标标签主动消歧前置验证

**实验目录**：`experiments/s11b_极少目标标签主动消歧前置验证_20261206/`  
**实验性质**：方向 B（非可识别性下的极少目标标签主动消歧与目标锚定源重加权）的 **P0 前置低成本生杀门槛检验（`[PRE-GATE DIAGNOSTIC]`）**。  
**核心检验目标**：S1–S10b 已证实 0 目标标签的纯 UDA/TTA 全面撞墙，而 S8c/S10a `[DIAGNOSTIC-ORACLE]` 证实冻结 512 维 GINE 内藏有巨大空间（`molhiv H3` 源重加权上限 `0.753`、线性上限 `0.816`）。本实验在**严格隔离测试集 $H$** 的前提下，仅允许从互斥的目标无标签适配池 $A$ 中按极低预算 $K \in \{5, 10, 20, 30, 50\}$ 查询真实标签，实测 `AD-Disambig` / `AD-SourceReweight` / `AD-AnchoredDFR` 的真实 $K$-效率曲线，并与同预算主动基线（`Random-DFR`、`Entropy-DFR`、`SimATTA-style`、`Naive DivDis`）及 0 标签强锚点公平对决。

**严格双隔离盲门控（绝不泄露任何 $H$ 标签！）**：
1. **阶段一（主动查询 + 盲预测封存）**：
   - 目标池 $A$ 在构建候选假设集与选样阶段严格无标签；选出 $K$ 张图 ID 后，**仅允许通过受审计的 `ActiveOracle` 读取该 $K$ 张位于 $A$ 内的图标签**（物理断言 `queried ⊆ A`, `queried ∩ H == ∅`, `queried ∩ S == ∅`, `len(queried) == K`）；
   - **全程严禁读取任何一张 $H$ 图的真实标签！** 所有预算、所有方法、所有查询种子在盲测集 $H$ 上的预测全部写入 `blind_predictions.npz`、`blind_artifacts.json` 并封存 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`）。
2. **阶段二（授权解封 $H$ 评分 + 独立复现核验）**：校验盲清单后按白名单一次性读取真实 `H` 标签，统一评分生成 `results_summary.json`、`results_aggregate.json`、`REPORT.md`、`diagnostic_manifest.json`，最后独立子进程执行 `bash run.sh verify` 打印 `INDEPENDENT VERIFY {...}`。严禁修改 S1–S10b 或 `cela/` 任何文件。

---

## 1. 上游冻结资产与合法 $A$-查询标签通道

1. **评测范围（34 单元，与 S10a/S10b 100% 对齐，纯 CPU 预计 ~4–8 分钟）**：
   - Mutagenicity Track B：30 单元（`node`/`edge` × `P0`/`P2`/`P3` × `3405..3409`，每单元 $|A|=759, |H|=325\text{–}326$）；
   - `ogbg-molhiv` S6：4 单元（`full_gine`/`strict_gine` × `H0`/`H3`，种子 `3405`，`H0`: $|A|=7197, |H|=3084$；`H3`: $|A|=7199, |H|=3085$，同步评测 `H3 Q5`）。
2. **上游 SHA-256 绑定与 $A$-标签白名单**：
   - 复用 S10a 全部上游 SHA-256 绑定（`s8_sha256`、`s8b_blind_sha256`、`s8c_blind_sha256`、`s6 a/b` 及 `s10_assets.py`/`s10_linear.py`/`s10_laplacian.py`/`s10_exposure.py`/`s10_stats.py`）；
   - `ActiveOracle` 在启动时校验原始标签文件 SHA-256（Mutagenicity 原始标签与 `molhiv` `raw_label_sha`），但**仅将当前单元 $A$ 的图 ID 注册为可查询白名单**，对任何不在 $A$ 中（尤其在 $H$ 中）的 ID 抛出 `PermissionError`，且对每次查询调用强制硬限额 `len(ids) == K` 并把实际查询到的图 ID 列表与命中阳性数写入盲清单审计日志。

---

## 2. 预算、查询种子与零标签锚点

- **预算网格**：$K \in \{5, 10, 20, 30, 50\}$（对 `molhiv H3` 分别仅占 $|A|=7199$ 的 `0.07%, 0.14%, 0.28%, 0.42%, 0.69%`！）。
- **查询种子与重复次数**：
  - 带随机性的策略（`random` 查询、`simatta_style` 聚类初始化等）跑 **10 个确定性查询种子**（`0..9`）；
  - 确定性查询策略（`entropy`、`naive_divdis`、`ad_composite`）跑确定性主结果（1 组确定性查询，同时对 `ad_composite` 附带 5 组轻微随机扰动/不同 `DivDis` 初始化种子以审计稳定性）；
  - 汇总时统一报告**种子均值、标准差与最差 10% 分位（p10）**。
- **0 标签锚点（$K=0$ 起点）**：`gine_raw`、`wl_raw`、`fixed_fusion`、以及 S10a 纯源 `source_wl_laplacian|S`（$\lambda=1$）与 `exposure_hazard|S`。

---

## 3. 阶段一（无标签）：冻结表征上的同规模分歧假设集 $\mathcal{H}_M$

仅利用 $(S, y_S, \mathcal{C}_S)$ 与无标签目标池 $A$，构造 $M = 10$ 个候选打分器：

1. **5 个自然强结构锚点**：
   - $h_1$: `gine_raw`
   - $h_2$: `wl_raw`
   - $h_3$: `fixed_fusion`
   - $h_4$: `source_wl_laplacian|S`（S10a $\lambda=1$ 纯源 2-hop WL 拉普拉斯线性头）
   - $h_5$: `exposure_hazard|S`（S10a 纯源 1-hop 化学暴露风险头）
2. **5 个同规模分歧线性头（`same_v_divdis_1..5`）**：
   - 在源端拟合标准化 + PCA-64（保留源方差主体且保证纯 CPU 秒级求解；若原始维度 $\le 64$ 则直接用标准化原维）表示 $\tilde{Z}_S, \tilde{Z}_A$；
   - 按精确节点数（若某节点数在 $A$ 中不足 5 张图，则合并至相邻规模分位数桶，保证每桶 $\ge 10$ 张）对 $\tilde{Z}_A$ 构造同规模去均值投影矩阵 $\bar{Z}_A^{\text{same-}V}$；
   - 依次序列拟合 $m = 1,\dots,5$ 个线性头 $w_m$，目标为：
     $$\min_{w_m, b_m}\; \mathcal{L}_{\text{CE}}^{\mathcal{S}}(w_m, b_m) + \frac{\rho^\star}{2}\|w_m\|_2^2 + \eta_{\text{div}}\sum_{j < m} \left(\frac{\langle \bar{Z}_A^{\text{same-}V} w_m,\, \bar{Z}_A^{\text{same-}V} w_j\rangle}{\|\bar{Z}_A^{\text{same-}V} w_m\|_2 \|\bar{Z}_A^{\text{same-}V} w_j\|_2 + 10^{-8}}\right)^2,$$
     （L-BFGS 求解，默认 $\eta_{\text{div}} = 0.5$，每个头校验源验证折 $\mathcal{C}_S$ 性能不低于源岭回归 `0.03` AUC / `0.05` CE 容差，若超差自动减半 $\eta_{\text{div}}$ 重拟合一次）；
   - 记录 10 个候选头在 $A$ 上两两同规模秩相关矩阵的平均绝对相关，审计假设集分歧充分性。

---

## 4. 阶段二：主动查询策略对照（严格仅从 $A$ 选 $K$ 张）

### 4.1 四个外部/常规同预算查询基线
1. **`random`**：在 $A$ 中均匀无放回随机抽取 $K$ 张（10 种子）。
2. **`entropy`**：按冻结 `gine_raw` 在 $A$ 上的二分类预测熵 $H(\sigma(s_{\text{gine}}))$ 从高到低取前 $K$ 张。
3. **`simatta_style`**：复刻 `SimATTA`（ICLR'24）高熵 + 嵌入聚类思想——在 $A$ 上取熵排前 50% 的候选，以熵值加权做 $K$-Medoids / 加权 $K$-means 聚类（在标准化 $Z_A$ 上，10 种子）取最接近各质心的 $K$ 张真实图。
4. **`naive_divdis`**：对 $\mathcal{H}_M$ 全部 10 个头在 $A$ 上做经验秩归一化 $r_m(g) \in [0, 1]$，直接取秩标准差 $u_{\text{dis}}(g) = \operatorname{Std}_m(r_m(g))$ 排前 $K$ 张（**不含**尾部少数类发现项与 WL 去重，作直接消融对照）。

### 4.2 方向 B 复合主动查询（`ad_composite`）
针对分子图 **3%–6% 极端不平衡 + 同骨架扎堆** 双重痛点：
1. 对 $M=10$ 个候选头在 $A$ 上计算经验秩 $r_m(g) \in [0,1]$，计算：
   - **假设集排序分歧度**：$u_{\text{dis}}(g) = \operatorname{Std}_m(r_m(g))$；
   - **尾部阳性发现保底分**：$u_{\text{pos}}(g) = \max_m r_m(g)$（至少有一个源达标候选头将其排入高风险顶部！）；
   - **联合效用**：$U(g) = \sqrt{u_{\text{dis}}(g) \cdot u_{\text{pos}}(g)}$。
2. **2-hop Edge-WL 结构多样性贪心选样**：
   - 先取 $U(g)$ 排前 $\min(|A|, \max(10 K, 200))$ 的高价值候选池；
   - 确定性贪心迭代选满 $K$ 张：第 1 张选 $U(g)$ 最大者，第 $t$ 张选最大化 $U(g) \cdot \big(1 - \max_{q \in \mathcal{Q}_{t-1}} \cos(\psi_{\text{WL}}(g), \psi_{\text{WL}}(q))\big)$ 的图（确保所选分子在化学骨架上互不重复，且天然覆盖多尺度大分子）。
3. **额外消融（在 $K=20$ 上）**：单测去 $u_{\text{pos}}$（`ad_no_tail`）、去 WL 多样性（`ad_no_div`）以及 **2 轮分批查询**（`ad_2round`：先查 $K/2$ 更新候选头权重后再查后 $K/2$）。

---

## 5. 阶段三：极少标签稳健更新机制对照（附安全回退门控）

对所有外部查询与 `ad_composite` 查询得到的 $\mathcal{Q}_K = \{(G_q, y_q)\}_{q=1}^K \subset A$，并列评测以下更新器（均输出单模型及 `+WL` 50/50 秩融合）：

### 5.1 同预算外部更新基线
- **`random_dfr` / `entropy_dfr` / `simatta_dfr`**：经典 `DFR`（ICLR'23）思路——仅在 $\mathcal{Q}_K$ 的冻结标准化表示 $Z_A[\mathcal{Q}_K]$ 上拟合类别平衡加权的 $L_2$ 逻辑回归（$\rho=1.0$；若 $\mathcal{Q}_K$ 仅含单一类别则安全退回 `fixed_fusion`）。
- **`naive_divdis_select`**：经典 `DivDis` 离散选头——在 $\mathcal{Q}_K$ 上按类别平衡逻辑损失（校准至 $A$ 秩 logit）选出单个最优候选头 $h_{m^\star} \in \mathcal{H}_M$（若 $\mathcal{Q}_K$ 无阳性，仍可按预测概率对硬负样本的假阳惩罚淘汰误报头）。

### 5.2 方向 B 三种低方差更新机制（全配安全门控）
1. **`ad_disambig`（低维 Rashomon 单纯形消歧叠加）**：
   - 在单纯形 $\alpha \in \Delta^{M-1}$ 上优化候选头经验秩 $r_m \in [0,1]$（先用源锚点尺度线性映射至 logit $s_m$）的平衡加权逻辑损失 + 锚定向 `fixed_fusion` 的二次正则：
     $$\min_{\alpha \in \Delta^{M-1},\, c\in\mathbb{R}}\; \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}\!\Big(\sum_{m=1}^M \alpha_m s_m + c\Big) + \tau_{\text{prior}}\|\alpha - \alpha_{\text{fixed}}\|_2^2, \qquad \tau_{\text{prior}} = 0.5$$
     （即使 $\mathcal{Q}_K$ 仅含 0 个阳性，只要至少有硬负样本，仍以普通 CE 压低误报高分头权重；仅 $M=10$ 维，几乎零过拟合！）。
2. **`ad_source_reweight`（KL 温度受控平滑源样本重加权——S10a Oracle 的合法化升级！）**：
   - 在标准化源特征 $Z_S$ 与源基准头 $w_0$（$\rho^\star$）上计算源 Hessian $H_S$ 与每个源图 $i$ 的梯度 $g_i^S$；
   - 计算 $\mathcal{Q}_K$ 上的类别平衡平均梯度 $g^{\mathcal{Q}_K}$（若 $\mathcal{Q}_K$ 单类则按普通平均梯度），得每张源图对降低 $\mathcal{Q}_K$ 损失的一阶影响分 $I_i = (g_i^S)^\top H_S^{-1} g^{\mathcal{Q}_K}$，标准化为 $\tilde{I}_i = (I_i - \bar{I}) / (\operatorname{std}(I) + 10^{-8})$；
   - 设平滑非负源权重 $\omega_i(\beta) = \operatorname{softmax}(\beta \tilde{I}_i)$，在网格 $\beta \in \{0.0, 0.25, 0.5, 1.0, 2.0\}$ 中过滤满足 $\operatorname{KL}(\omega(\beta)\|\mathbf{1}/n) \le 0.5$ 的合法候选，并用 **$\mathcal{Q}_K$ 上的分层留一 / 3 折交叉验证平衡 CE** 自动选出 $\beta^\star$（无显著改善时安全选 $\beta^\star = 0$，彻底根治 S10a 硬截断在 `Mutagenicity` 掉点的缺陷！），再用 $\omega(\beta^\star)$ 重拟合完整源训练集 $S$ 上的线性头！
3. **`ad_anchored_dfr`（方向 A + B 协同：源 WL 拉普拉斯先验锚定线性收缩）**：
   - 以纯源 `source_wl_laplacian|S`（$\lambda=1$）的参数 $w_{\text{anchor}}$ 为锚点，联合优化完整源集 $S$ 与 $\mathcal{Q}_K$：
     $$\min_{w, b}\; \mathcal{L}_{\text{CE}}^{\mathcal{S}}(w, b) + \mu \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}(w, b) + \frac{\rho^\star}{2}\|w - w_{\text{anchor}}\|_2^2 + \frac{1}{2} w^\top \hat{D}_{\text{WL}}^S w,$$
     在网格 $\mu \in \{0.0, 0.25, 1.0, 4.0\}$ 上通过 **$\mathcal{Q}_K$ 折外验证**（若阳性数 $< 2$ 则强制 $\mu \le 0.25$ 保守锚定）选择 $\mu^\star$，在保留完整源结构先验的同时允许沿目标方向精准旋转！

---

## 6. 统一评分、诊断与 P0 生杀判定标准

1. **核心评分指标**：对齐 S10a/S10b 全口径（`auc`, `ap`, `same_v`, `near_v`, `nll`, `brier`，`molhiv H3` 单列 `Q5`），对每组 $(K, \text{方法})$ 报告种子均值、标准差与 p10；对关键对比（vs `fixed_fusion`、vs `source_wl_laplacian|S`、vs `random_dfr`）在 $K=20$ 上做 200 次同步图簇配对自助法 95% 区间。
2. **必录主动查询效率诊断**：
   - 每个查询策略在 $K \in \{5, 10, 20, 30, 50\}$ 下**实际命中目标阳性分子个数**（`queried_positives`）及占 $K$ 比例（直接与目标池真实基线阳性率对比，展示富集倍数！）；
   - 各更新器触发安全回退（$\beta^\star=0$ 或 $\mu^\star=0$）的比例、选中的源重加权 $\operatorname{KL}$ 值、以及 `ad_disambig` 学得的 10 个候选头权重分布。
3. **P0 硬生杀标准（报告顶部显式汇总 PASS / FAIL 判定表）**：
   - **条件 1（极低预算大幅突破 0 标签基线）**：在 `mol/full_gine/H3` 与 `mol/strict_gine/H3` 上，仅用 **$K = 20$ 张 $A$ 标签（占比 0.28%）**，方向 B 任一主方法即达到 `full H3 ≥ 0.700`（`Q5 ≥ 0.700`）与 `strict H3 ≥ 0.675`，且明确超过 S10a 0 标签强源基线（`0.669 / 0.629`）；
   - **条件 2（显著击败同预算外部主动基线）**：在 `molhiv H3` 的 $K \in \{10, 20, 30\}$ 上，明确胜过同预算 `random_dfr`、`entropy_dfr`、`simatta_dfr` 与 `naive_divdis_select`（且阳性发现数显著高于 `random`）；
   - **条件 3（弱偏移域零负迁移）**：在 `Mutagenicity` 6 方向（尤其 `node/P3`、`edge/P3`）与 `molhiv H0` 上，在 $K=20$ 下相对 `fixed_fusion` 无显著负迁移（$\ge -0.005$）。

---

## 7. 单元测试与验证门槛（禁止在交付前跑正式全量实验）

- 临时目录 `pytest`（零真实 `H` 标签读取）必须覆盖：
  1. `ActiveOracle` 物理权限防线：请求任何不在 $A$ 中（尤其在 $H$ 中）的 ID 立即抛出 `PermissionError`，超预算请求（$> K$）或重复越界调用立即拒绝；
  2. `same_v_divdis` 确实降低同规模相关性且保持有限梯度；`ad_composite` 选出的 $K$ 张图严格互异、全部属于 $A$、且确实比纯 `random` 更偏好高分歧高尾部候选；
  3. 极端边界条件安全测试：当 $\mathcal{Q}_K$ 全部为 0（0 阳性）或全部为 1（全阳性）时，所有更新器（`random_dfr`, `ad_disambig`, `ad_source_reweight`, `ad_anchored_dfr`）均不崩溃、无 NaN、且安全回退；
  4. `ad_source_reweight` 的 $\operatorname{KL}(\omega(\beta)\|\mathbf{1}/n)$ 单调递增且严格受限于 $\kappa$，平滑权重之和为 1；
  5. 两阶段盲门控测试：未封存或篡改盲产物（或篡改已查询的 $A$ ID 记录）时拒绝读 `H` 标签（`PermissionError`），合成端到端通过 `BLIND FREEZE` → 评分 → `REPORT.md` → 独立 `verify`。
