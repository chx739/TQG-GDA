# S8b 机制诊断设计规范：Mutagenicity $\theta_{H^\star}$ 解剖与核锐度反事实诊断

**实验目录**：`experiments/s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/`  
**实验性质**：**机制诊断实验（Mechanism Diagnostic）**。包含（A）严格不接触 $H$ 标签的无监督特征/池化/锐度探针，以及（B）显式标注 `[DIAGNOSTIC-ORACLE]` 的有标签上限解剖（5 折 CV 线性子空间分解与源图对梯度对齐上界）。所有 `[DIAGNOSTIC-ORACLE]` 结果**严禁**作为无监督域适配（UDA）方法结果引用。  
**资产复用**：完全只读复用 S7/S8 已冻结核验的 Track B 模型、原始 TU 图数据与 S8 缓存（`node`/`edge` 两套划域、P1 → P0/P2/P3 六方向、五种子 `3405–3409`，共 30 个 Track B 单元），**不重训任何 GINE 或 WL-SVM**，不修改任何已有 S1–S8 文件。

---

## 1. 核心诊断问题

S8 揭示了一个极为关键的矛盾：
- 在 Mutagenicity Track B 上，冻结 128 维末层表示 `last_layer_128` 在目标 $H$ 上的 5 折交叉验证线性残差上限可比 `fixed_fusion` 提升 **+4.8 至 +6.0 pp AUROC（P3）** 与 **+2.8 至 +3.4 pp Nat Acc（P0）**；
- 但 S8 的 `target_contrast` 在 6/6 方向上不仅未获益，且 $\cos(\Delta\theta, \theta_{H^\star}-\theta_S) \in [-0.27, -0.13]$ 全负，同时单目标图对核列有效样本数高达 81%–84%（TV=0.095，导致 $\cos(\Delta\theta_{\text{tgt}}, \Delta\theta_{\text{unif}}) \in [0.95, 0.99]$）。

S8b 用四个互不混淆的模块，在极低计算开销下彻底拆清 **+6 pp 空间的真实来源** 与 **S8 失败是“核太扁”还是“源图对重加权原则上不可达”**：

1. **模块 1（$\theta_{H^\star}$ 子空间解剖 + 无标签特征对齐探针）**：+6 pp 来自（i）纯阈值/偏置漂移、（ii）纯图规模相关性、（iii）`mean` vs `max` 四个冻结池化块标量失衡、（iv）目标协变量/池化分布偏移（无标签 z-score / CORAL 可直接修好），还是（v）无法靠边缘特征对齐消除的条件语义旋转？
2. **模块 2（冻结节点嵌入上的跨规模池化函数诊断）**：在完全相同的冻结 2 层 GINE 节点嵌入上，换用不同源训练读出池化（`mean`、`max`、`sum`、`logsumexp`、尺度不变的 `q90`/`mean+q90`/`mean+std`），检验 P3 退化是否主要由 `max` 极值上漂与 `mean` 的 $1/N$ 稀释驱动。
3. **模块 3（核锐度反事实 + 源图对梯度对齐上界）**：把 WL 图对核从平坦（TV=0.095）一路锐化到硬近邻 `hard_top1`（TV > 0.5），并直接计算每个源图对在 $\theta_S$ 处梯度对目标理想修正方向 $v^\star = \theta_{H^\star}-\theta_S$ 的贡献 $a_e = -g_e^\top v^\star$ 与全知源图对重加权上限 `w_oracle`，一次性区分：
   - 情形 A（不可达）：即使 `w_oracle` 在 $\mathcal{P}_S$ 上也几乎无法逼近 $\theta_{H^\star}$；
   - 情形 B（描述符失配）：`w_oracle` 有效，但 WL 权重即使锐化也与 $a_e$ 不相关；
   - 情形 C（仅核太扁）：锐化 WL 核后 $\operatorname{corr}(w_e, a_e) > 0$ 且目标指标转正。
4. **模块 4（跨规模物理统计与基线退化审计）**：汇总 P0/P1/P2/P3 的节点数、边数、真实阳性率、域内 $\operatorname{corr}(\log|V|, Y)$、以及 `gine` / `wl` / `fixed_fusion` 在各方向的表现与互补性。

---

## 2. 四大模块精确技术规范

所有模块统一覆盖 **Track B 六方向 × 五种子 = 30 单元**（`split in {node, edge}`, `case in {P0, P2, P3}`, `seed in 3405..3409`）。

### 模块 1：$\theta_{H^\star}$ 子空间解剖与无标签协变量对齐探针

#### 1A. 冻结 GINE 四个池化块精确分解（必经恒等式验证）
对每个冻结 `gine_meanmax` 模型（`SourceClassifier`），其 `head` 权重 $W \in \mathbb{R}^{2\times 256}$、偏置 $b_{\text{head}} \in \mathbb{R}^2$，二分类 log-odds 差向量为 $w_{\text{head}} = W_1 - W_0 \in \mathbb{R}^{256}$、$b_0^{\text{head}} = b_{\text{head},1} - b_{\text{head},0}$。
按 `SourceClassifier.forward` 精确切片为 4 个 64 维块：
- `L0_mean = full[:, 0:64]`、`L0_max = full[:, 64:128]`、`L1_mean = full[:, 128:192]`、`L1_max = full[:, 192:256]`。
- 定义各块对 GINE log-odds 的标量贡献：$s_m(G) = w_{\text{head}, m}^\top h_m(G)$（$m \in \{\text{L0\_mean}, \text{L0\_max}, \text{L1\_mean}, \text{L1\_max}\}$）。
- **断言恒等式**：$\max_G \big| b_0^{\text{head}} + \sum_{m=1}^4 s_m(G) - s_G(G) \big| < 10^{-5}$。
- **分布漂移测量（纯无标签，对比源 $\mathcal{S}$ 与目标 $A$）**：对 4 个块分别记录：
  - 源-目标标准化均值漂移 $\|\mu_{T,m} - \mu_{S,m}\|_2 / \sqrt{64}$（按 $\sigma_{S,m}$ 标准化后）；
  - 源-目标标准差比 $\operatorname{median}_k(\sigma_{T,m,k}/\sigma_{S,m,k})$；
  - 块标量贡献均值偏移 $\mathbb{E}_T[s_m] - \mathbb{E}_S[s_m]$ 与标准差比 $\operatorname{std}_T(s_m)/\operatorname{std}_S(s_m)$。

#### 1B. `[DIAGNOSTIC-ORACLE]` 目标 $H$ 上 5 折分层 CV 子空间上限解剖
沿用 S8 的基础分数 $s_0(G) = \alpha[r_0(G) - t_0]$（固定五五开融合校准 logit）与源标准化 128 维特征 $z(G) = [z_{\text{mean}}(G), z_{\text{max}}(G)]$（注意保持 `kept` 掩码记录，分别保留对应 `L1_mean` 和 `L1_max` 的有效列索引！）。
在每个单元的评价集 $H$ 上，用固定种子的 5 折分层交叉验证（`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`），以带 $L_2$ 正则的二分类交叉熵（**偏置项 $b$ 不加 $L_2$ 正则**；$\rho \in \{0.01, 0.1, 1.0\}$，报告每个 $\rho$ 并标出每方向最佳 $\rho$）在每折训练集拟合并在折外预测，评估下列 10 个子空间（报告 `natural_acc`, `natural_ba`, `auc`, `equal_acc`, `brier`, `nll`）：

| 子空间键名 | 参数形式 | 参数数 | 检验的问题 |
|---|---|---:|---|
| `base_only` | $s_0(G)$ | 0 | 固定融合基线 |
| `bias_only` | $s_0(G) + b$ | 1 | 纯阈值/类别先验偏移贡献多少 Acc？ |
| `size_affine` | $s_0(G) + b + c_1 \tilde{\ell}_V(G) + c_2 \tilde{\ell}_E(G)$（$\tilde{\ell}_V, \tilde{\ell}_E$ 为按 $\mathcal{S}$ 标准化的 $\log|V|, \log(|E|+1)$） | 3 | 仅靠图规模本身贡献多少 Acc / AUROC？ |
| `pool_4scalars` | $s_0(G) + b + \sum_{m=1}^4 c_m \tilde{s}_m(G)$（$\tilde{s}_m$ 为按 $\mathcal{S}$ 标准化的 4 个冻结块标量） | 5 | 仅重新平衡 4 个冻结池化块的标量权重能拿回多少 +6 pp？ |
| `mean_only_64_nobias` | $s_0(G) + \theta_{\text{mean}}^\top z_{\text{mean}}(G)$ | $\le 64$ | 末层 `mean` 子空间贡献 |
| `mean_only_64_bias` | $s_0(G) + b + \theta_{\text{mean}}^\top z_{\text{mean}}(G)$ | $\le 65$ | 含偏置末层 `mean` 子空间 |
| `max_only_64_nobias` | $s_0(G) + \theta_{\text{max}}^\top z_{\text{max}}(G)$ | $\le 64$ | 末层 `max` 子空间贡献 |
| `max_only_64_bias` | $s_0(G) + b + \theta_{\text{max}}^\top z_{\text{max}}(G)$ | $\le 65$ | 含偏置末层 `max` 子空间 |
| `full_128_nobias` | $s_0(G) + \theta^\top z(G)$ | $\le 128$ | 与 S8 完全同参数空间的目标上限 |
| `full_128_bias` | $s_0(G) + b + \theta^\top z(G)$ | $\le 129$ | 加自由偏置后的 128 维目标上限 |
| `full_128_from_zero` | $b + \theta^\top z(G)$（去掉 $s_0$，纯 128 维线性探针） | $\le 129$ | 纯冻结 GINE 128 维表示本身在目标 $H$ 上的上限 |

同时在全 $H$ 拟合 $\theta_{H^\star}$（$\rho=0.1$，无偏置，与 S8 对齐）并记录：
- `mean_norm_share` = $\|\theta_{H^\star,\text{mean}}\|_2^2 / \|\theta_{H^\star}\|_2^2$ 与 `max_norm_share`；
- $\operatorname{corr}(\theta_{H^\star}^\top z(H), \log|V(H)|)$ 与 $\operatorname{corr}(\theta_{H^\star}^\top z(H), s_G(H))$、$\operatorname{corr}(\theta_{H^\star}^\top z(H), s_W(H))$。

#### 1C. 严格无标签特征对齐探针（仅用源 $\mathcal{S}$ 与无标签目标 $A$ 统计量，零 $H$ 标签）
在冻结 256 维表示 $h_{\text{full}}(G)$ 上，仅利用源训练集 $\mathcal{S}$ 和无标签目标 $A$ 计算仿射对齐，送入冻结 `model.head` 得到对齐后的 GINE log-odds $s_G^{\text{align}}(G)$（同时评估单模型以及按目标参考池 $A_r$ 与冻结 WL-SVM 做 50/50 秩融合后的表现）：
1. `gine_raw`（未对齐基线）；
2. `gine_center`：目标均值对齐 $h' = h - \mu_A + \mu_S$（消除纯特征平移导致的偏置漂移）；
3. `gine_zscore`：目标逐维均值+方差对齐 $h'_k = \mu_{S,k} + \frac{\sigma_{S,k}}{\max(\sigma_{A,k}, 10^{-6})}(h_k - \mu_{A,k})$（对源常量维 $\sigma_{S,k} < 10^{-8}$ 保持原值或置为 $\mu_{S,k}$）；
4. `gine_coral`：经典 CORAL 协方差对齐（按 $\Sigma_S + \epsilon I$ 与 $\Sigma_A + \epsilon I$，$\epsilon = 10^{-3}$，白化再着色：$h' = (h - \mu_A)(\Sigma_A+\epsilon I)^{-1/2}(\Sigma_S+\epsilon I)^{1/2} + \mu_S$）；
5. `gine_block_zscore`：按 4 个 64 维块分别做标量均值/方差对齐后直接重算块标量之和。
- 对以上 5 种均报告单独评分和与冻结 WL 做 50/50 秩融合（参考池 $A_r$ 按 S7 规则重建）后的 `natural_acc`, `natural_ba`, `auc`, `equal_acc`。

---

### 模块 2：冻结 GINE 节点嵌入上的跨规模池化函数诊断

直接复用冻结 `gine_meanmax` 的 2 层编码器，在 `bfn4jet` 环境下提取每张图的第 2 层（末层）节点嵌入矩阵 $U(G) \in \mathbb{R}^{|V(G)|\times 64}$，计算 7 种图级池化表示（全部 float64）：
1. `mean`（64 维）：$\operatorname{mean}_v U_v$
2. `max`（64 维）：$\max_v U_v$
3. `sum`（64 维）：$\sum_v U_v$
4. `logsumexp`（64 维）：$\log \sum_v \exp(U_v)$（平滑 max）
5. `q90`（64 维）：节点维度按坐标取 0.90 分位数（`np.quantile(U, 0.90, axis=0)`，**对 i.i.d. 节点分布严格规模不变**）
6. `mean_max`（128 维）：`[mean, max]`（与 S8 `last_layer_128` 逐元素一致，须断言误差 $< 10^{-6}$）
7. `mean_q90`（128 维）：`[mean, q90]`（规模不变双池化）
8. `mean_std`（128 维）：`[mean, std]`（规模不变一/二阶矩）

对这 8 种池化表示分别做两项测试：
- **2A（严格源监督迁移 — 零目标标签）**：在源 $\mathcal{S}$ 上标准化后拟合带偏置的 $L_2$ 逻辑回归（$\rho \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$，在源校准折 $\mathcal{C}_S$ 按 CE 选 $\rho^\star$），评估在 $H$ 上的单独 `natural_acc`/`auc` 以及与冻结 WL 50/50 秩融合后的 `natural_acc`/`auc`；
- **2B（`[DIAGNOSTIC-ORACLE]` 目标 5 折 CV 上限）**：在目标 $H$ 上做 5 折 CV 线性探针（同 $\rho \in \{0.01, 0.1, 1.0\}$），观察不同池化本身携带的可分信息上限，并额外记录每种池化的源-目标标准化均值漂移与方差比。

---

### 模块 3：核锐度反事实与源图对梯度对齐上界

直接复用 S8 的 Track B 原始图 WL 特征 $\phi$、源/目标近邻图对 $\mathcal{P}_S, \mathcal{P}_T$、源局部带宽 $\tau^2$ 以及已拟合的 $\alpha, \rho^\star, \theta_S, z$（每单元逐一断言与 S8 存档 $\tau^2, \bar{q}, \alpha, \rho^\star, \theta_S$ 误差 $< 10^{-10}$）。

#### 3A. 核锐度反事实扫描（严格零 $H$ 标签）
在以下 7 种核锐度配置下构造源图对权重 $w_e$：
- 软核温度缩放：$\gamma \in \{1.0,\; 0.3,\; 0.1,\; 0.03,\; 0.01\}$，即 $\ell_{et} = -D^2(e,t)/(2\gamma\tau^2)$；
- 硬近邻分配：`hard_top8` 与 `hard_top1`（每个目标图对 $t$ 仅将 $q_t = \exp(-\min_e D^2(e,t)/(2\tau^2))$ 均匀分配给距离最近的 8 个或 1 个源图对，同分按源图对索引均匀平分）。
- **两种质量口径**（避免 $\gamma$ 极小时 $\bar{q}(\gamma) \to 0$ 把梯度淹没）：
  - `raw_mass`：不重归一化，总质量 $\sum w_e = \bar{q}(\gamma)$（与 S8 原公式一致）；
  - `matched_mass`：保持锐化后的相对分布 $w_e / \sum_u w_u$，但将总质量精确缩放到 S8 原值 $\bar{q}(1.0)$（纯检验“权重分布变尖锐”本身的效应！）。
- 对每种配置（共 7 锐度 × 2 质量口径，其中 $\gamma=1.0$ 两者重合），在 $\theta_S$ 出发运行与 S8 完全一致的强 Wolfe L-BFGS（$\lambda=1$，共享 $\rho^\star$），并同步运行对应的 `endpoint_brier` 与 `permuted_weight_pair` 对照，记录：
  - 几何锐度：`qbar`、单目标图对中位 `col_ESS / |Ps|`、聚合 `TV`、`ESS%`、`top_10_mass`、`pair_diff_weight_fraction`；
  - 参数方向：`||dt||`、`cos(dt, du)`；
  - 目标 $H$ 指标：`natural_acc`, `natural_ba`, `auc`, `equal_acc`（及相对 `source_residual` 和 `uniform_pair` 的差值）。

#### 3B. `[DIAGNOSTIC-ORACLE]` 源图对梯度对齐与全知源图对重加权上界
以模块 1 在全 $H$ 拟合的无偏置目标方向 $\theta_{H^\star}$（$\rho=0.1$）定义目标理想修正向量 $v^\star = \theta_{H^\star} - \theta_S \in \mathbb{R}^{d_{\text{eff}}}$：
1. 对每条源图对 $e=(i,j) \in \mathcal{P}_S$，计算单条图对损失在 $\theta_S$ 处的解析梯度：
   $$g_e = \nabla_\theta \Big[\big((p_\theta(G_i^s) - p_\theta(G_j^s)) - (y_i^s - y_j^s)\big)^2\Big]\Big|_{\theta=\theta_S} \in \mathbb{R}^{d_{\text{eff}}}.$$
   定义该源图对的“目标有益度”：$a_e = -g_e^\top v^\star$（$a_e > 0$ 表示加大该源图对权重会把参数推向 $\theta_{H^\star}$）。
2. 对模块 3A 的全部 7 种 WL 核锐度权重 $w_e$，计算：
   - $\cos(\Delta\theta, v^\star)$（锐化后更新方向是否从负转正？）；
   - $\operatorname{Pearson}(w_e, a_e)$ 与 $\operatorname{Spearman}(w_e, a_e)$（锐化后的 WL 权重是否真的挑中了 $a_e > 0$ 的有益源图对？）；
   - $a_e > 0$ 的源图对占比，以及 WL 权重落在 $a_e > 0$ 上的质量占比 $\sum_{a_e>0} w_e / \sum_e w_e$。
3. **全知源图对重加权上界（`w_oracle_matched` 与 `w_oracle_strong`）**：
   - 构造仅赋权有益源图对的全知非负权重：$w_e^{\text{oracle}} = \frac{\max(0, a_e)}{\sum_u \max(0, a_u)} \cdot M$，分别取 $M = \bar{q}(1.0)$（同总质量）与 $M = 5 \cdot \bar{q}(1.0)$（强推力，检验是否有潜在容量）；
   - 从 $\theta_S$ 出发用同样 L-BFGS 优化 $\mathcal{L}_{\mathrm{cls}} + \mathcal{L}_{\mathrm{pair}}(\cdot; w^{\text{oracle}}) + \frac{\rho^\star}{2}\|\theta\|_2^2$，在 $H$ 上评估 `natural_acc`, `natural_ba`, `auc`, `equal_acc` 及 $\cos(\Delta\theta_{\text{oracle}}, v^\star)$！
   - **同时用 5 折交叉验证防过拟合版 `w_oracle_cv`**：在 $H$ 的 4 折上求 $\theta_{H,\text{tr}}^\star$ 和 $w^{\text{oracle}}$，训练出 $\theta_{\text{oracle}}$ 后在留出的第 1 折 $H_{\text{te}}$ 上评估（完全排除“在同批 $H$ 上看标签选 $w$ 造成虚假乐观”的可能！）。

---

### 模块 4：跨规模物理统计与基线退化审计

汇总 P0、P1（Track B `train` / `cal`）、P2、P3（`A` 与 `H`）的：
- 节点数 $|V|$、边数 $|E|$ 均值与中位数；
- 真实阳性率 $P(Y=1)$（注：仅对带标签的 P1 源集与评价集 $H$ 计算，不读 $A$ 标签）；
- 域内 $\operatorname{corr}(\log|V|, Y)$ 与 $\operatorname{corr}(\log(|E|+1), Y)$；
- 逐方向 `gine`、`wl`、`fixed_fusion` 的 `natural_acc`, `auc`, `n_positive / n` 对照表，并对比 `fixed_fusion` 相对 `gine` 和 `wl` 在 P0/P2/P3 的互补收益。

---

## 3. 工程与验证约束

1. **目录自包含**：所有文件放在 `experiments/s8b_Mutagenicity线性上限解剖与核锐度反事实诊断_20261205/` 内，含 `configs/plan.json`、`README.md`、`.gitignore`、`run.sh`、`scripts/`、`tests/`。
2. **严禁修改已有资产**：不得修改 `cela/` 或 S1–S8 任何文件；只读加载 S7/S8 冻结资产并校验 SHA-256（含 S8 `manifest_frozen.json` 摘要 `6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7`）。
3. **口径严格隔离**：
   - 无监督探针（1C、2A、3A）必须在独立函数/阶段运行，函数签名**不得接收** $H$ 标签；
   - 有标签诊断（1B、2B、3B）显式命名并标注 `[DIAGNOSTIC-ORACLE]`，报告中与无监督探针严格分节呈现；
   - 使用 `s8` 的 `access.py` 方式按备案 H 名单读取标签（验证 `S2/S3/S7/S8` 冻结摘要）。
4. **运行与复核入口**：
   - `bash run.sh all --jobs 4`：先跑 `pytest`（写入 `unit_tests.log`）→ 提取节点嵌入与块分解 → 跑无监督探针 → 跑有标签机制诊断 → 生成 `results_aggregate.json`、`results_summary.json`、`REPORT.md` → 内建自检；
   - `bash run.sh verify`：独立进程核对输出完整性、S8 锚点一致性和 `REPORT.md` 确定性重渲染一致。
5. **单元测试（必须全部通过，且在临时目录中不读取真实 $H$ 标签）**：
   - 池化 4 块标量求和精确还原 `SourceClassifier` log-odds（误差 $< 10^{-5}$）；
   - `mean_max` 与 S8 `last_layer_128` 逐元素一致；`q90` / `mean_std` 在重复图拷贝（所有节点复制 $m$ 份、模拟规模放大）下严格不变，而 `sum`/`logsumexp` 随规模增长；
   - 无监督对齐（`center`, `zscore`, `coral`）在修改 $H$ 特征时不改变拟合的变换参数，且对齐后目标 $A$ 均值/方差/协方差精确匹配源 $\mathcal{S}$；
   - 核锐度扫描中 `col_ESS` 随 $\gamma$ 减小单调下降、`hard_top1` 的 `col_ESS` 等于 1（无同分时）、`matched_mass` 精确保持 $\sum w_e = \bar{q}(1.0)$；
   - 单图对梯度 $g_e$ 与有限差分误差 $< 10^{-7}$，且 $\sum_e w_e g_e$ 精确等于 `Objective` 的辅助损失梯度（误差 $< 10^{-11}$）；
   - 合成端到端冒烟测试覆盖全部 4 个模块、报告渲染与 `verify`。
