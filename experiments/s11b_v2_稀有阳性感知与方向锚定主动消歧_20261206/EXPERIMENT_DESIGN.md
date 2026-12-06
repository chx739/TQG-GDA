# S11B-v2 实验设计规范（方向 B P1 统一突破验证）：稀有阳性感知与方向锚定主动消歧

**实验目录**：`experiments/s11b_v2_稀有阳性感知与方向锚定主动消歧_20261206/`  
**实验性质**：方向 B（极少目标标签主动消歧）的 **P1 统一突破验证（`[PRE-GATE DIAGNOSTIC]`，纯 CPU，预估 4 进程约 5–8 分钟）**。  
**前置实证动机（来自 S11A 与 S11B 全轴审计）**：
1. **S11A 已证实**：源端规模差 WL 不变正则（`size_weighted_wl`）在全部 **4/4 个小→大（Up-Scale）方向**（`mut/node/P0`, `mut/edge/P0`, `mol/full/H3`, `mol/strict/H3`）单模型 95% 配对区间下限全部严格 `> 0`，但在 `Mutagenicity` 大→小（`P2/P3`）缩图方向系统性掉点。
2. **S11B 已证实**：极少目标标签（$K = 10\text{–}50$，占 `molhiv` 目标域仅 `0.14%–0.69%`）能够彻底打穿所有零标签方法天花板（`simatta_dfr` 在 `mol/full/H3` 达 `0.694 → 0.715`、Q5 AP `0.400`；`ad_anchored_dfr@K20` 在 `mol/strict/H3 Q5` 达 `0.740`、AP `0.399`；`naive_divdis@K10` 在 `mol/strict/H3` 仅 10 标签达 `0.691 / Q5 0.727`；`ad_disambig` 与 `ad_source_reweight` 在 Mutagenicity 全 6 向与 `molhiv H0` 零退化并首次攻克 `Mutagenicity P3`，达 `0.759 / 0.716`）。
3. **S11B 精准暴露了导致 `ad_*` 未能单方法通杀全 10 方向的 3 个明确机理缺陷**：
   - **缺陷 1（DivDis 多样性塌缩）**：在源基准较尖锐的 `mol/full_gine/H3` 上，固定步长 $\eta \in \{0.5, 0.25\}$ 导致 4/5 个 DivDis 头超出源验证容差并回退为完全相同的 `plain_source_ridge` 副本（有效异质头数 = 0）。
   - **缺陷 2（秩方差查询在稀有阳性域失明）**：在阳性率仅 3%–6% 的 `molhiv` 上，两个头对“真阳性候选”的分歧（如 `p=0.50` vs `0.05`，秩差仅 `0.07`）远小于对“显式阴性”的分歧（`p=0.03` vs `0.005`，秩差高达 `0.70`！），导致基于经验秩标准差 `Std(r_m)` 的 `ad_composite` 在 `mol/full/H3` 前 30 次查询命中 **`0/30` 个阳性**，迫使更新器 100% 回退；相反，概率空间熵（`entropy`）在 $K=20$ 命中 `10/20` 阳性（`7.1×` 富集），聚类+熵（`simatta`）兼顾阳性发现与簇覆盖。
   - **缺陷 3（固定锚点与更新器分裂）**：`ad_anchored_dfr` 无论扩图还是缩图都硬锚在 `source_wl_laplacian|S`（继承了它在 Mutagenicity 缩图 P3 的 `-11 pp` 劣势），且最大步长 $\mu \le 4$ 不足以在 `mol/full/H3` 强偏移下充分移动；同时 `ad_disambig` 仅组合静态候选头，未将动态更新头通过折外预测纳入统一消歧池。

**S11B-v2 的唯一目标**：在不增加任何目标标签预算、完全保持严格零泄漏双阶段封存的前提下，通过 **3 处正交、可独立消融的机制升级**，验证**同一个统一方法（`ad_v2_unified` / `ad_v2_dir_anchored`）**能否同时做到：
- 在 `mol/full_gine/H3` 与 `mol/strict_gine/H3` 仅用 $K=20\text{–}30$ 标签打穿 **`0.70–0.74`**；
- 在全部 6 个 Mutagenicity 方向（含最难 `P3`）与 2 个 `molhiv H0` 方向 **零退化且在 `P3` 取得正增益**；
- 全面超越所有同预算外部主动基线（`random_dfr`、`entropy_dfr`、`simatta_dfr`、`naive_divdis`）与零标签源端基线。

---

## 1. 严格双隔离零泄漏与上游冻结资产协议

1. **完全继承 S11B 经审计验证的物理安全边界**：
   - 评测范围严格对齐 S10a/S10b/S11A/S11B 全部 **34 个单元**（Mutagenicity 30 单元 + `ogbg-molhiv` 4 单元 + 2 个 `H3 Q5` 极尾池）；
   - 复用 S10a 全部冻结上游 SHA-256 绑定（`s10a_blind_sha256 = e8e90611ec4acbd95ca8009adaa45616ad474e52a441845144d1f41fe3a0058a`）与 S11A 规模差 WL 算子构建公式（`s11_operators.py` 冻结核验，严禁修改 S1–S11B 任何已有文件）；
   - 进程隔离的事务型 `OracleClient` + `LabelFile`（2 字节 `os.pread` 单条点读）+ `0600` 排他持久化审计日志 `oracle_receipts.jsonl` + 全局跨切分 `H`/`S`/`cal` 否决白名单（`Grant.allowed = A - all_H - all_S_cal`）；
   - **阶段一盲封存**：全程禁止读取任何真实 `H` 标签；所有预算、所有方法、所有种子的盲预测与查询审计写入 `blind_predictions.npz` / `blind_artifacts.json` 并生成 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`）；
   - **阶段二授权评分与独立重评分**：外部传入 `--blind-sha256 <sha256>` 后一次性校验并解封真实 `H` 标签，统一评分生成 `results_summary.json`、`results_aggregate.json`、`REPORT.md`、`diagnostic_manifest.json`，再经独立进程运行 `bash run.sh verify --blind-sha256 <sha256> --jobs 4` 打印 `INDEPENDENT VERIFY {...}`。
2. **新汇报分工规范**：
   - `REPORT.md` 与 `results_aggregate.json` 由确定性脚本自动生成客观完整数据账本；
   - 实验完成后由主控对全 10 方向按物理轴（小→大 vs 大→小、node vs edge、single vs `+WL`）开展无截断审计并独立撰写 `ANALYSIS.md`。

---

## 2. 预算、查询种子与零标签锚点

- **预算网格**：$K \in \{5, 10, 20, 30, 50\}$（与 S11B 100% 对齐）。
- **查询与初始化种子**：
  - 随机策略（`random`、`simatta_style`）：10 个确定性查询种子（`0..9`），汇总报告 `mean / sd / p10`；
  - 确定性策略（`entropy`、`naive_divdis`、`ad_v1_composite`、`ad_v2_query`）：确定性主种子 `0`；对 `ad_v2_query` 额外附带 5 个 DivDis 初始化种子（`1..5`）审计稳定性。
- **零标签锚点（$K=0$）**：
  1. `gine_raw`
  2. `wl_raw`
  3. `fixed_fusion`
  4. `plain_source_ridge`
  5. `size_weighted_wl/1|S`（S11A 源端规模差 WL 正则头，$\lambda = 1$，$h = 2$，孤立点零对角）
  6. `dir_source_anchor|S`（**无标签方向门控源锚点**：若 $\operatorname{median}_{A}(|V|) > \operatorname{median}_{S}(|V|)$ 则选 `size_weighted_wl/1|S`，否则选 `plain_source_ridge`）
  7. `exposure_hazard|S`（S10a 纯源化学暴露头）

---

## 3. 核心升级一：自适应退火同规模分歧假设集（`divdis_v2`）

仅使用 $(S, y_S, \mathcal{C}_S)$ 与无标签目标池 $A$，构造 $M = 10$ 个候选打分器 $\mathcal{H}_M$：

1. **5 个结构先验头**：
   - $h_1$: `gine_raw`
   - $h_2$: `wl_raw`
   - $h_3$: `fixed_fusion`
   - $h_4$: `dir_source_anchor|S`（扩图时为 S11A `size_weighted_wl/1|S`，缩图时为 `plain_source_ridge`）
   - $h_5$: `exposure_hazard|S`
2. **5 个自适应退火同规模分歧头（`divdis_v2_1..5`）**：
   - 在标准化 PCA-64 表示 $\tilde{Z}_S, \tilde{Z}_A$ 与同规模去均值投影矩阵 $\bar{Z}_A^{\text{same-}V}$ 上拟合（与 S11B 相同）；
   - **关键改进 1（非退化正交基初始化）**：将源基准头 $w_0$（`plain_source_ridge` 在 PCA-64 上的拟合）作为已有基向量 $j = 0$ 放入正交排斥集合，避免 `div_1` 退化为 `base` 自身；
   - **关键改进 2（Rashomon 前沿回溯步长退火）**：对每个序列头 $m = 1,\dots,5$，依次扫描退火网格：
     $$\eta \in \{0.5,\; 0.2,\; 0.08,\; 0.03,\; 0.01\},$$
     最小化 S11B 的同规模余弦去相关正则目标 $\mathcal{L}_{\text{CE}}^{\mathcal{S}}(w_m, b_m) + \frac{\rho^\star}{2}\|w_m\|_2^2 + \eta \sum_{j=0}^{m-1} \cos^2(\bar{Z}_A^{\text{same-}V} w_m, \bar{Z}_A^{\text{same-}V} w_j)$；
   - 接收满足以下全部条件的**最大 $\eta$**：
     1. 源验证集 $\mathcal{C}_S$ 满足 $\text{CE}(w_m) \le \text{CE}_{\text{base}} + 0.05$ 且 $\text{AUC}(w_m) \ge \text{AUC}_{\text{base}} - 0.03$；
     2. 在 $A$ 上的同规模预测与所有已接收头 $j < m$ 的最大绝对相关 $\max_{j < m} |\rho_{\text{same-}V}(w_m, w_j)| < 0.98$；
   - 若整个网格无一满足则回退为 `base` 并记录 `fallback = True`。
3. **原生概率空间校准（零额外依赖、零目标标签泄漏）**：
   - S11B 将全部非 `fixed_fusion` 头的输出强行压缩为均匀经验秩线性映射 $\alpha r_m + \beta$，在 3%–6% 稀有阳性域严重扭曲尾部概率间隔（压扁顶部真阳性、抬高底部显式阴性）。
   - S11B-v2 全面保留各候选头在源端原生的**概率空间对数几率（calibrated logits）** $\ell_m(g)$（安全裁剪至 $[-12, 12]$）与对应概率 $p_m(g) = \sigma(\ell_m(g))$：
     - $h_1$（`gine_raw`）：冻结原生 GINE logit `z.gine`；
     - $h_2$（`wl_raw`）：沿用冻结源校准折拟合的 `anchor.alpha * r_wl + anchor.intercept`（唯一非逻辑回归头）；
     - $h_3$（`fixed_fusion`）：冻结源校准融合 logit `z.fusion`；
     - $h_4$（`dir_source_anchor|S`）：原生逻辑回归头 logit $w_{\text{anchor}}^\top x + b_{\text{anchor}}$；
     - $h_5$（`exposure_hazard|S`）：S10a 冻结原生校准 logit `exposure_partial_id|S|single__*_logit`；
     - $h_6,\dots,h_{10}$（`divdis_v2_1..5`）：各 DivDis 逻辑回归头的原生 logit $w_m^\top \tilde{x} + b_m$。
   - **去重委员会视图**：在计算委员会均值与分歧时，按在 $A$ 上的 logit 预测皮尔逊相关度 $> 0.995$ 做等价类平均加权（使任何回退副本不占多余票权，彻底消除 S11B 中 4 个副本垄断 50% 票权的畸变！）。

---

## 4. 核心升级二：稀有阳性感知“概率熵 × BALD 分歧 × 嵌入聚类”主动查询（`ad_v2_query`）

### 4.1 概率空间信息论效用（根治秩方差对稀有阳性的数学失明）
对每张可查询目标图 $g \in A_{\text{eligible}}$：
1. 利用去重加权后的源校准委员会概率 $\{p_m(g)\}_{m=1}^M$（等价类权重 $\pi_m$ 满足 $\sum_m \pi_m = 1$），计算：
   - **委员会均值概率**：$\bar{p}(g) = \sum_{m=1}^M \pi_m p_m(g)$；
   - **源校准预测熵（决策边界与稀有阳性候选定位）**：
     $$H(\bar{p}(g)) = -\bar{p}(g)\log \bar{p}(g) - \big(1 - \bar{p}(g)\big)\log\big(1 - \bar{p}(g)\big);$$
   - **概率空间委员会分歧（BALD / Jensen–Shannon 互信息）**：
     $$\mathrm{JSD}(g) = H(\bar{p}(g)) - \sum_{m=1}^M \pi_m H(p_m(g)) \ge 0.$$
2. **主联合效用函数**：
   $$U_{\text{v2}}(g) = H(\bar{p}(g)) + \gamma_{\text{jsd}} \cdot \mathrm{JSD}(g), \qquad \gamma_{\text{jsd}} = 1.0.$$
   - *机理优势*：在稀疏阳性域（如 `molhiv H3` 6% 阳性），显式阴性（$p_m \in [0.005, 0.03]$）无论秩差多大，其 $H(\bar{p})$ 与 $\mathrm{JSD}$ 都接近 0，被自动过滤；真正处于决策边界且头间有分歧的阳性候选同时具有高 $H(\bar{p})$ 与高 $\mathrm{JSD}$！在类平衡域（`Mutagenicity` ~50% 阳性），$U_{\text{v2}}$ 同样自然聚焦于高不确定性且异质假设分歧最大的边界分子。

### 4.2 效用加权表示聚类选样（兼得 `entropy` 高阳性富集与 `simatta` 全局簇覆盖）
1. **高价值候选池筛选**：从 $A_{\text{eligible}}$ 中取 $U_{\text{v2}}(g)$ 排前 $N_{\text{cand}} = \min\big(|A_{\text{eligible}}|,\; \max(10 K,\; \lceil 0.25\,|A_{\text{eligible}}|\rceil,\; 200)\big)$ 的图作为候选池 $\mathcal{C}_{\text{cand}}$。
2. **确定性效用加权 $K$-Means 聚类**：
   - 在标准化 PCA-64 表示 $\tilde{Z}_A[\mathcal{C}_{\text{cand}}]$ 上，以**确定性最远点初始化**（第 1 个中心取 $\arg\max_{g \in \mathcal{C}_{\text{cand}}} U_{\text{v2}}(g)$，第 $t$ 个中心取 $\arg\max_{g} U_{\text{v2}}(g) \cdot \min_{c < t} \|\tilde{z}_g - \mu_c\|_2^2$）启动，执行最多 60 轮 $U_{\text{v2}}(g)$-加权 Lloyd 迭代，将高价值候选池划分为 $K$ 个覆盖全流形的簇 $\{C_1, \dots, C_K\}$（空簇按最大残差 $U_{\text{v2}}(g)\cdot d^2$ 确定性重分裂）。
3. **簇内高价值核心选样（Medoid-Utility Tradeoff）**：
   - 在每个簇 $C_c$ 中，定义到质心的归一化距离 $\tilde{d}_c(g) = \|\tilde{z}_g - \mu_c\|_2 / \big(\operatorname{median}_{g' \in C_c}\|\tilde{z}_{g'} - \mu_c\|_2 + 10^{-8}\big)$，确定性选出最大化
     $$g_c^\star = \arg\max_{g \in C_c}\; \frac{U_{\text{v2}}(g)}{1 + 0.5\,\tilde{d}_c(g)}$$
     的真实图作为第 $c$ 个查询样本（互异、严格属于 $A_{\text{eligible}}$、既避免纯 `entropy` 扎堆近重复图，又避免纯质心选到低不确定性阴性图！）。

---

## 5. 核心升级三：方向感知宽范围源锚定 + 折外统一消歧更新器

对查询得到的 $\mathcal{Q}_K = \{(G_q, y_q)\}_{q=1}^K \subset A_{\text{eligible}}$，统一构造 **4 个 S11B-v2 主更新器**（均输出单模型 `single` 与 `+WL` 50/50 秩融合）：

### 5.1 `ad_v2_dir_anchored`（方向感知宽范围源锚定微调）
- **无标签方向检测**：计算 $\Delta_{\text{size}} = \operatorname{median}_{A}(|V|) - \operatorname{median}_{S}(|V|)$：
  - 若 $\Delta_{\text{size}} > 0$（扩图 `小→大`）：锚定圆心 $w_{\text{anchor}} = w_{\text{sw-wl/1}}^S$，WL 罚项矩阵 $\hat{D}_{\text{dir}} = \hat{D}_{\text{size-WL}}^S$，$\lambda_{\text{dir}} = 1.0$；
  - 若 $\Delta_{\text{size}} \le 0$（缩图 `大→小`）：锚定圆心 $w_{\text{anchor}} = w_{\text{ridge}}^S$，$\hat{D}_{\text{dir}} = 0$，$\lambda_{\text{dir}} = 0$。
- **联合优化目标**：
  $$\min_{w, b}\; \mathcal{L}_{\text{CE}}^{\mathcal{S}}(w, b) + \mu \cdot \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}(w, b) + \frac{\rho^\star}{2}\|w - w_{\text{anchor}}\|_2^2 + \frac{\lambda_{\text{dir}}}{2} w^\top \hat{D}_{\text{dir}} w.$$
- **宽范围 $\mu$ 网格 + 阳性数分级安全门控**：
  - 候选网格扩展为 $\mu \in \{0,\; 0.25,\; 1,\; 4,\; 16,\; 64\}$（当强漂移需要大幅转向目标域时，允许像 `simatta_dfr` 一样充分适配，同时始终保留源圆心防高维崩溃！）；
  - **严格阳性数分级护栏**（记 $n_{\min} = \min(n_+, n_-)$ 为 $\mathcal{Q}_K$ 中少数类样本数）：
    - $n_{\min} = 0$：强制回退 $\mu^\star = 0$；
    - $n_{\min} = 1$：仅允许 $\mu \in \{0, 0.25\}$；
    - $n_{\min} = 2$：仅允许 $\mu \in \{0, 0.25, 1\}$；
    - $n_{\min} \ge 3$：解锁全网格 $\{0, 0.25, 1, 4, 16, 64\}$；
  - 在允许网格上用 **$\mathcal{Q}_K$ 上的 3 折分层交叉验证平衡 CE（1-SE 保护门槛：净降幅须 $> 1\,\text{SE}$ 方可选非零 $\mu$，否则选更小 $\mu$ 或 $\mu^\star = 0$）** 自动选出 $\mu^\star$。

### 5.2 `ad_v2_reweight`（KL 受控平滑源重加权）
- 沿用 S11B 的 Cholesky 精确源 Hessian 一阶影响函数 $I_i = (g_i^S)^\top H_S^{-1} g^{\mathcal{Q}_K}$ 与平滑权重 $\omega_i(\beta) = \operatorname{softmax}(\beta \tilde{I}_i)$；
- 温度网格扩展为 $\beta \in \{0,\; 0.25,\; 0.5,\; 1,\; 2,\; 4\}$，严格过滤 $\operatorname{KL}(\omega(\beta)\|\mathbf{1}/n) \le 0.5$，在 $n_{\min} \ge 2$ 时经 3 折分层 CV + 1-SE 保护选出 $\beta^\star$（否则回退 $\beta^\star = 0$）。

### 5.3 `ad_v2_disambig`（概率空间校准单纯形消歧）
- 在 $M = 10$ 个源校准 logit $\{\ell_m\}_{m=1}^M$ 上，沿用单纯形优化 $\min_{\alpha \in \Delta^{M-1}, c}\; \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}(\sum_m \alpha_m \ell_m + c) + \tau \|\alpha - \alpha_{\text{fixed}}\|_2^2$（$\tau = 0.5$；单类时固定 $c = 0$ 以淘汰误报高分头）。

### 5.4 `ad_v2_unified`（旗舰统一方法：折外动态头 + 静态假设集的统一单纯形消歧！）
- **核心设计（零过拟合动态集成）**：
  1. 候选集成池共 $M' = M + 2 = 12$ 个成员：10 个静态源校准头（$\mathcal{H}_M$）+ **2 个动态适应头**（$h_{11} = \text{ad\_v2\_dir\_anchored}$、$h_{12} = \text{ad\_v2\_reweight}$）；
  2. 为杜绝动态头在 $\mathcal{Q}_K$ 上“既当运动员又当裁判”的过拟合，在优化单纯形权重 $\alpha \in \Delta^{M'-1}$ 时：
     - $h_1,\dots,h_{10}$ 使用其源校准 logit $\ell_m(\mathcal{Q}_K)$；
     - $h_{11}, h_{12}$ **严格使用 3 折分层折外预测（Out-of-Fold logits）** $\ell_{11}^{\text{oof}}(\mathcal{Q}_K)$ 与 $\ell_{12}^{\text{oof}}(\mathcal{Q}_K)$（在每个训练折拟合 $\mu^\star / \beta^\star$ 及参数，仅预测留出折！若 $n_{\min} < 2$ 无法做折外分层，则 $h_{11}, h_{12}$ 退回其零点锚定头）；
     - 全部 12 个头均处于相同的原生二分类对数几率（log-odds，安全裁剪至 $[-12, 12]$）空间，无需额外目标统计缩放；在 $\mathcal{Q}_K$ 上最小化：
       $$\min_{\alpha \in \Delta^{M'-1},\; c \in \mathbb{R}}\; \mathcal{L}_{\text{bal-CE}}^{\mathcal{Q}_K}\!\Big(\sum_{m=1}^{12} \alpha_m \ell_m + c\Big) + \tau_{\text{uni}}\|\alpha - \alpha_{\text{base}}\|_2^2, \qquad \tau_{\text{uni}} = 0.25,$$
       其中先验锚 $\alpha_{\text{base}}$ 在扩图时均分给 `fixed_fusion` 与 `dir_source_anchor|S`（0.5 / 0.5），在缩图时指向 `fixed_fusion`（1.0）；
  3. **盲测集 $H$ 预测**：使用全量 $\mathcal{Q}_K$ 重拟合后的 $h_{11}, h_{12}$ 与静态 $h_1,\dots,h_{10}$，按学得的 $(\alpha^\star, c^\star)$ 线性组合输出最终预测！

---

## 6. 完整对照基线与 $K=20$ 外科手术消融矩阵

### 6.1 全预算对比方法（$K \in \{5, 10, 20, 30, 50\}$，均评测 `single` 与 `+WL`）
- **外部主动基线（与 S11B 100% 同口径）**：`random_dfr`（10 种子）、`entropy_dfr`、`simatta_dfr`（10 种子）、`naive_divdis_select`（使用升级后的 `divdis_v2` 假设集）；
- **S11B v1 历史直对**：`v1_disambig`（原 S11B `ad_composite` 秩方差查询 + `ad_disambig`）；
- **S11B-v2 四个主方法**：`ad_v2_disambig`、`ad_v2_reweight`、`ad_v2_dir_anchored`、`ad_v2_unified`（旗舰）。

### 6.2 $K = 20$ 外科手术消融（验证每处升级的独立贡献）
1. **`v2_no_jsd`**：查询效用去掉 $\mathrm{JSD}(g)$，仅用 $H(\bar{p}(g))$ + 聚类，接 `ad_v2_dir_anchored` 与 `ad_v2_unified`；
2. **`v2_no_cluster`**：去掉 $K$-means 聚类，直接取 $U_{\text{v2}}(g)$ Top-$K$，接 `ad_v2_dir_anchored` 与 `ad_v2_unified`；
3. **`v2_no_divdis`**：从 $\mathcal{H}_M$ 移除 5 个 `divdis_v2` 头（仅留 5 个先验头），重跑查询与 `ad_v2_unified`；
4. **`v2_no_dir_anchor`**：关闭方向门控，所有方向均硬锚在 `size_weighted_wl/1|S`（直接验证方向门控对 `Mutagenicity P2/P3` 的挽救效应）；
5. **`v2_simatta_query`**：直接把 `simatta_style`（种子 0）查到的样本喂给 `ad_v2_dir_anchored` 与 `ad_v2_unified`（把“查询增益”与“更新器增益”彻底解耦！）。

---

## 7. 预登记 P1 正式通过门槛（执行前冻结）

以下条件须由**同一个预登记主方法与视图**（在 `ad_v2_unified`、`ad_v2_dir_anchored`、`ad_v2_reweight`、`ad_v2_disambig` × `{single, wl}` 中逐一核验）同时通过：

1. **条件 1（$K=20$ 极低预算突破零标签天花板）**：
   - `mol/full_gine/H3`：全集 AUC $\ge 0.700$ 且 Q5 AUC $\ge 0.690$，且相对 `fixed_fusion` 95% 配对区间下限 $> 0$；
   - `mol/strict_gine/H3`：全集 AUC $\ge 0.680$ 且 Q5 AUC $\ge 0.680$，且相对 `fixed_fusion` 95% 配对区间下限 $> 0$；
   - 两者均高于零标签强基线（`source_wl_laplacian|S` `0.669 / 0.629`）。
2. **条件 2（全面超越同预算主动基线与稀有阳性命中检验）**：
   - 在 `mol/full_gine/H3` 与 `mol/strict_gine/H3` 上，$K=20$ 命中目标阳性数均严格大于同预算 `random` 均值且**富集倍数 $\ge 2.5\times$**（彻底终结 S11B 的 0 阳性失明）；
   - 在 **全 10 方向宏平均 AUC**（$K = 20$ 与 $K = 30$）上，严格超越 `random_dfr`、`entropy_dfr`、`simatta_dfr`、`naive_divdis_select` 与 `v1_disambig`；且在 `molhiv H3`（`full` + `strict` 均值）上不弱于 `simatta_dfr`（差值 $\ge -0.005$）。
3. **条件 3（跨数据集与缩图零负迁移 + 攻克 Mutagenicity P3）**：
   - 在全部 6 个 Mutagenicity 方向（`node/edge × P0/P2/P3`）与 2 个 `molhiv H0` 方向上（$K=20$）：相对 `fixed_fusion` 的点估计差值**全部 $\ge -0.005$**（在 Mutagenicity 6 个方向上 95% 配对区间下限均 $\ge -0.015$）；
   - 且在最难的缩图方向 `mut/node/P3` 与 `mut/edge/P3` 上**双双取得正点增益**（$\Delta \text{AUC} > 0$ vs `fixed_fusion`）。

---

## 8. 单元测试与交付门槛（实现阶段严禁运行正式全量实验）

`tests/test_s11b_v2.py` 必须在临时目录（零真实 `A`/`H` 标签读取）覆盖至少 10 项测试：
1. `ActiveOracle` 物理白名单、`0600` 排他锁、崩溃恢复与防重放（继承 S11B 全部安全测试）；
2. `divdis_v2` 退火回溯测试：在尖锐源模型上能自动退火到小 $\eta$ 产出有效异质头，不再 4/5 回退为同一副本；等价类去重权重之和为 1；
3. `ad_v2_query` 数学性质测试：在 5% 稀疏阳性合成分布上，验证概率空间 `U_v2` 明显优于 S11B 秩方差查询的阳性富集率；且聚类选出的 $K$ 张图严格互异、全部属于 $A_{\text{eligible}}$；
4. 方向感知锚点测试：扩图（$\Delta_{\text{size}} > 0$）自动启用 `size_weighted_wl/1`，缩图（$\Delta_{\text{size}} \le 0$）自动切换 `plain_source_ridge`；
5. 阳性数分级护栏测试：$n_{\min}=0, 1, 2, 3$ 分别严格遵守 $\mu$ 上限约束，单类输入绝不产生 NaN；
6. `ad_v2_unified` 折外零泄漏测试：验证动态头 $h_{11}, h_{12}$ 传入单纯形优化的是严格 3 折折外预测，而非折内拟合预测；
7. 双阶段封存与外部 `--blind-sha256` 独立重评分端到端测试（合成标签走通 `BLIND FREEZE` → 评分 → `REPORT.md` → `INDEPENDENT VERIFY`）；
8. 上游冻结绑定校验测试 + 真实锚点 0 误差回放冒烟测试（使用合成标签，严禁读任何真实 `A`/`H` 标签）。
