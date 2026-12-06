# S8c 机制诊断设计规范：ogbg-molhiv 线性上限解剖与跨规模退化诊断

**实验目录**：`experiments/s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/`  
**实验性质**：**机制诊断实验（Mechanism Diagnostic）**。包含（A）严格不接触目标留出集 $H$ 标签的无监督探针与源监督迁移基线，以及（B）显式标注 `[DIAGNOSTIC-ORACLE]` 的有标签上限解剖（5 折分层 CV 线性子空间与池化上限分解）。所有 `[DIAGNOSTIC-ORACLE]` 结果**严禁**作为无监督域适配（UDA）方法结果引用。  
**资产复用**：完全只读复用 S6 阶段 A/B 已冻结核验的 `ogbg-molhiv` 资产（`results/a-3405-native/` 与 `results/b-3405-native/`，种子 `3405`，域划分 `H1` 源域 → `H0` 降规模 / `H3` 升规模），涵盖两套冻结 GINE 骨干：
- `full_gine`：阶段 A `a-3405-native/models/gine/selected.pt`（9 原子字段 + `log1p(degree)` + 3 键字段，2 层 128 维 + LayerNorm，4 块 512 维 mean/max 读出）；
- `strict_gine`：阶段 B `b-3405-native/models/gine_same_exact/selected.pt`（仅原子序数 + 键类型、无 degree 输入，2 层 128 维 + LayerNorm，4 块 512 维 mean/max 读出）；
- `wl`：阶段 A 同源训练的键感知 WL-SVM（冻结选中超参 `height=3, C=1.0, normalization="l2"`）。

**不重训任何 GINE 骨干，不修改任何已有 S1–S8b 或 `cela/` 文件。**

---

## 1. 核心诊断问题（与 S8b Mutagenicity 形成跨数据集对照）

S6 在 `ogbg-molhiv`（41,127 张分子图，极端类别不平衡：H0 1.82% / H1 3.02% / H3 5.80%）上留下了与 Mutagenicity 互补的关键谜题：
- `full_gine` 在源域 `H1 val` 上 ROC-AUC 高达 **0.8152**，但在降规模 `H1→H0` 骤降至 **0.6161**（−19.9 pp）、在升规模 `H1→H3` 骤降至 **0.6111**（−20.4 pp）；
- `strict_gine` 在 `H1 val` 上 ROC-AUC 为 **0.7808**（AP 0.3922），在 `H1→H0` 保持 **0.6828**（AP 0.1544，AP 高于 WL-SVM），但在升规模 `H1→H3` 崩塌至 **0.5280**（−25.3 pp，几乎接近随机）；
- `wl`（WL-SVM）在两方向均最稳健（`H0` 0.7225 / AP 0.0979；`H3` 0.6303 / AP 0.2073），但 S6 **从未测过** `GINE + WL` 的无标签秩融合 `fixed_fusion`。

S8c 用四个结构清晰、计算极轻（单机 CPU 约 1–2 分钟）的模块回答：
1. **模块 0（强融合基线与互补性审计）**：在严格零 $H$ 标签下，用无标签目标池 $A$ 作秩参考池，首次评测 `full_gine + wl` 与 `strict_gine + wl` 的 50/50 秩融合 `fixed_fusion` 能否在 `H0`/`H3` 上明显超越单模型，并测量 GINE 与 WL 的秩相关和按规模五分位（Q1–Q5）的表现。
2. **模块 1（4 块精确解剖 + `[DIAGNOSTIC-ORACLE]` 线性子空间上限 + 无标签特征对齐 & 有界先验校准）**：
   - `full_gine` 与 `strict_gine` 在 H0/H3 上的 −10 至 −25 pp 崩塌，有多少是**冻结表示内部仍保留但线性头方向错位**（类比 Mutagenicity P3 的高维边界旋转），有多少是**表示本身的信息丢失**？
   - `L0_mean / L0_max / L1_mean / L1_max` 四个 128 维池化块在降规模（H0）与升规模（H3）下各自偏移多大？纯重平衡 4 个块标量（`pool_4scalars`）或纯规模项（`size_affine`）能恢复多少 ROC-AUC / AP？
   - 无标签边缘特征对齐（`center`, `zscore`, `coral`, `block_zscore`）在极端不平衡 + 1.8%↔5.8% 先验偏移下是改善还是破坏排序/概率？有界 SLD-EM 先验校准（仅在无标签 $A$ 上拟合）能否准确追踪 3.02% → 1.82% / 5.80% 的真实先验变化？
3. **模块 2（冻结末层节点嵌入上的 8 种跨规模池化函数诊断）**：在完全相同的冻结 2 层 GINE 末层 128 维节点嵌入上，同时在**降规模 H0** 与**升规模 H3** 对比 `mean`、`max`、`sum`、`logsumexp`、`q90`、`mean_max`、`mean_q90`、`mean_std` 的源监督迁移表现（2A，零目标标签）与 `[DIAGNOSTIC-ORACLE]` 5 折 CV 上限（2B），直接检验 `strict_gine` 在 H3 崩塌到 0.528 是否由升规模时的 `max` 极值上漂驱动。
4. **模块 3（WL 子结构 OOD 覆盖率 + 物理规模/先验/五分位审计 + 跨数据集 S8c vs S8b 诊断表）**：
   - 无标签测量 `H0_A` 与 `H3_A` 在 WL 高度 $h \in \{0, 1, 2, 3\}$ 下的未见子结构颜色占比与未见 $L_2$ 能量占比（直接为后续子结构偏移适配提供实证数据）；
   - 汇总 H1（`train`/`val`）、H0（`A`/`H`）、H3（`A`/`H`）的节点数 $|V|$、边数 $|E|$、真实阳性率、域内 $\operatorname{corr}(\log|V|, Y)$ 与按 $|V|$ 五分位（Q1–Q5）的阳性率与模型表现；
   - 自动产出 S8c 结论摘要与 S8b（Mutagenicity）并列对照表。

---

## 2. 资产校验与回放一致性约束（必须逐项断言）

1. **只读输入路径**：
   - S6 阶段 A 冻结目录：`experiments/s6_ogbg-molhiv节点规模迁移_20261201/results/a-3405-native/`
   - S6 阶段 B 冻结目录：`experiments/s6_ogbg-molhiv节点规模迁移_20261201/results/b-3405-native/`
   - S6 配置文件：`configs/phase_a.json`、`configs/phase_b.json`
   - 原始 OGB 标签文件：按 `phase_a.json['raw_dir']/graph-label.csv.gz` 读取（**仅在盲封存校验通过后的 Phase 2 读取 `H0_H` 与 `H3_H` 备案 ID**）。
2. **强制 SHA-256 校验**：
   - `a-3405-native/FROZEN.json` == `835231362fa926ba5b63fbee3d56d00eded8196863e42f2c1590ce804700f873`
   - `b-3405-native/FROZEN.json` == `cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5`
   - 逐项校验 `a-3405-native/INPUTS.json` 中 `audit.json`、`data/graphs.npz`、`data/roles.json`、`data/source_labels.json`；
   - 逐项校验 `b-3405-native/FROZEN.json` 中的 `gine`、`gine_same`、`wl` 预测文件及 `strict_gine_checkpoint`（`b-3405-native/models/gine_same_exact/selected.pt`）、`a-3405-native/FROZEN.json` 中的 `neural_checkpoints.gine`（`a-3405-native/models/gine/selected.pt`）；
   - 校验 `roles.json` 六个角色（`train=8225`, `val=2056`, `H0_A=7197`, `H0_H=3084`, `H3_A=7199`, `H3_H=3085`）两两互斥且无越界；`source_labels.json` 键集合恰好等于 `train ∪ val`。
3. **神经网络与 WL 精确回放断言**：
   - 使用 `/home/hxchen/anaconda3/envs/bfn4jet/bin/python` 在 `cpu` 确定性模式（`torch.use_deterministic_algorithms(True)`）回放 `full_gine`（`neural.Classifier('gine')`）与 `strict_gine`（`b_gine.GINE()`），对全部 6 个角色提取：
     - 4 块 128 维池化特征 `L0_mean`, `L0_max`, `L1_mean`, `L1_max`（拼接为 512 维 `h_full`）；
     - 末层（第 2 层 ReLU 后）节点嵌入上的 8 种图级池化矩阵（float64）；
     - 原始 log-odds `s_G = logits[:, 1] - logits[:, 0]` 及冻结 `head` 的 $w_{\text{head}} = W_1 - W_0 \in \mathbb{R}^{512}$、$b_0^{\text{head}} = b_1 - b_0$。
   - **断言 1（S6 预测一致）**：对 `full_gine` 与 `strict_gine`，在 `val`, `H0_H`, `H3_H` 上回放的 `s_G` 与 S6 存档 `predictions.json` 最大绝对误差 $< 10^{-5}$；
   - **断言 2（4 块恒等式）**：在全部 6 个角色上，$\max_G |b_0^{\text{head}} + \sum_{m=1}^4 w_{\text{head},m}^\top h_m(G) - s_G(G)| < 10^{-5}$；
   - **断言 3（`mean_max` 恒等式）**：由末层节点嵌入直接计算的 `mean_max` 与模型前向提取的 `[L1_mean, L1_max]` 最大绝对误差 $< 10^{-5}$；
   - **断言 4（WL-SVM 精确复现）**：在 `train` 上以 S6 冻结选中参数（`height=3, C=1.0, normalization="l2"`，复用 `wl.py` 相同 `LinearSVC(C=1.0, penalty="l2", loss="squared_hinge", dual=False, class_weight=None, tol=1e-4, max_iter=10000, random_state=3405)` 与 `threadpool_limits(1)`）重构 WL 词表与线性 SVM，计算全部 6 个角色的 `s_W` 决策分数及每图按高度 $h \in \{0,1,2,3\}$ 的已见/未见颜色统计；断言 `val`, `H0_H`, `H3_H` 上的 `s_W` 与 S6 存档 `a-3405-native/models/wl/predictions.json` 最大绝对误差 $< 10^{-10}$。

---

## 3. 四大模块精确技术规范

共覆盖 **2 骨干（`full_gine`, `strict_gine`）× 2 方向（`H0`, `H3`）= 4 个主诊断单元**（加共享 `H1 val` 源锚点与共享 `wl` 审计）。

### 统一口径与指标定义

- **中位经验秩函数**（参考池 $R$ 严格取源 `train` 对应 `val`，取无标签目标池 `H0_A` / `H3_A` 对应 `H0_H` / `H3_H`，**严禁用 $H$ 自身作参考池**）：
  $$r(x; R) = \frac{\#\{u \in R : u < x\} + \frac{1}{2}\#\{u \in R : u = x\}}{|R|} \in [0, 1].$$
- **50/50 秩融合基础分与源校准基础 logit**：
  - $r_0(G) = \frac{1}{2} r(s_G(G); R_G) + \frac{1}{2} r(s_W(G); R_W)$；
  - 在 `H1 val` 上拟合一维无正则逻辑回归 $s_0(G) = \alpha r_0(G) + \beta$（强制 $\alpha > 0$，若退化则报错；因 S6 仅有 `train`/`val` 两折而无独立第三校准折，报告须显式注明 `H1 val` 兼作 S6 选模折与基础融合校准折）。
- **统一度量函数**（完全对齐 S6 `phase_a.py` 与 `b_score.py`）：
  - 排序指标（极端不平衡主指标）：`roc_auc`（`roc_auc_score`）、`average_precision`（`average_precision_score`）、`pr_auc_trapezoid`（`auc(recall, precision)`）；
  - 概率与阈值指标（仅对 log-odds 连续预测计算，对纯 SVM 间隔或未校准秩记 `null`）：
    - `nll` = $\frac{1}{n}\sum_i \operatorname{logaddexp}(0, \text{where}(y_i=1, -s_i, s_i))$；
    - `brier` = $\frac{1}{n}\sum_i (\sigma(s_i) - y_i)^2$；
    - `pred_pos_rate_mean_p` = $\frac{1}{n}\sum_i \sigma(s_i)$；
    - `natural_acc`（以 $s \ge 0$ 判正）、`natural_ba`（以 $s \ge 0$ 的平衡准确率）；
    - `equal_rate_ba` / `top_source_rate_recall`（按参考池 $R$ 的 $1-\pi_S$ 分位阈值判正时的平衡准确率与阳性召回，方便对所有排序分数跨模型对比）。

---

### 模块 0：强融合基线与 GINE/WL 互补性审计（盲阶段生成预测，授权后统一评分）

对每个单元（`backbone in {full_gine, strict_gine}`, `target in {H0, H3}`）及 `H1 val`：
1. 生成 `gine_raw`（$s_G$）、`wl_raw`（$s_W$）、`fixed_fusion_rank`（$r_0$）与 `fixed_fusion_cal`（$s_0 = \alpha r_0 + \beta$）；
2. 记录无标签互补性统计（在 `A` 上，以及评分阶段在 `H` 上）：$\operatorname{Spearman}(s_G, s_W)$、$\operatorname{Pearson}(r_G, r_W)$、top-5% 高分图 Jaccard 重叠率；
3. 评分阶段给出 `fixed_fusion_cal` 相对 `gine_raw` 和 `wl_raw` 的 $\Delta\text{ROC-AUC}$、$\Delta\text{AP}$、$\Delta\text{PR-AUC}$ 及正负对净改变计数（复用 `b_score.pair_change` 逻辑）。

---

### 模块 1：4 块分解、无标签对齐/先验校准探针 与 `[DIAGNOSTIC-ORACLE]` 子空间解剖

#### 1A. 4 块分布漂移测量（纯无标签：`H1 train` → `A`）
按冻结 `head` 将 512 维 $h_{\text{full}}$ 精确切为 `L0_mean`, `L0_max`, `L1_mean`, `L1_max` 四个 128 维块，块标量贡献 $s_m(G) = w_{\text{head},m}^\top h_m(G)$。对每块记录：
- 源-目标标准化均值漂移 $\|\mu_{A,m} - \mu_{S,m}\|_2 / \sqrt{128}$（按 $\sigma_{S,m}$ 标准化，对源常量维 $\sigma_{S,m,k} < 10^{-8}$ 跳过并记录有效维数）；
- 源-目标标准差比 $\operatorname{median}_k(\sigma_{A,m,k} / \sigma_{S,m,k})$（有效维上）；
- 块标量偏移 $\mathbb{E}_A[s_m] - \mathbb{E}_S[s_m]$ 与标准差比 $\operatorname{std}_A(s_m)/\operatorname{std}_S(s_m)$；
- 块标量与图规模的相关性 $\operatorname{corr}_A(s_m, \log|V|)$ 与 $\operatorname{corr}_S(s_m, \log|V|)$（直接暴露升规模/降规模下哪个块被 $|V|$ 拉偏！）。

#### 1B. `[DIAGNOSTIC-ORACLE]` 目标 $H$ 上 5 折分层 CV 子空间上限解剖
在每个单元的评价集 $H$ 上，使用固定 5 折分层交叉验证（`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`；注：`H0_H` 有 56 阳性 ≈ 11/折，`H3_H` 有 179 阳性 ≈ 36/折，每折均稳健含正负两类）。
- 特征标准化完全沿用源训练集 `H1 train` 统计量（仅保留 $\sigma_{S,k} \ge 10^{-8}$ 的有效列，分别记录 `L0_mean`, `L0_max`, `L1_mean`, `L1_max` 的有效列索引）；
- 正则化网格扩大以适配 1.8%–5.8% 极端不平衡：$\rho \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$（平均二分类交叉熵 $+\frac{\rho}{2}\|\theta\|_2^2$，**偏置项 $b$ 不加 $L_2$ 正则**；L-BFGS 强 Wolfe 求解）。
- 报告每个 $\rho$ 的折外完整指标（`roc_auc`, `average_precision`, `pr_auc_trapezoid`, `nll`, `brier`, `natural_ba`, `pred_pos_rate_mean_p`），并以折外 `roc_auc` 标出各子空间最佳 $\rho$（同时记录按 `average_precision` 和按 `nll` 选出的最佳 $\rho$ 以防单一指标偏倚）。
- 覆盖以下 **14 个子空间**（同时解剖相对 `gine_raw` 和相对 `fixed_fusion_cal` 的空间）：

| 子空间键名 | 参数形式 | 参数数 | 检验的问题 |
|---|---|---:|---|
| `gine_only` | $s_G(G)$ | 0 | 冻结 GINE 单模型基线 |
| `wl_only` | $s_W(G)$ | 0 | 冻结 WL-SVM 单模型基线 |
| `base_only` | $s_0(G)$ | 0 | 50/50 校准融合基线 |
| `bias_only` | $s_0(G) + b$ | 1 | 纯类别先验偏移对 NLL/Brier 的贡献（不改 ROC-AUC/AP） |
| `size_affine_gine` | $s_G(G) + b + c_1 \tilde{\ell}_V + c_2 \tilde{\ell}_E$ | 3 | 仅靠图规模修正 GINE 能拿回多少 AUC/AP？ |
| `size_affine_base` | $s_0(G) + b + c_1 \tilde{\ell}_V + c_2 \tilde{\ell}_E$ | 3 | 仅靠图规模修正融合能拿回多少 AUC/AP？ |
| `pool_4scalars_gine` | $b + \sum_{m=1}^4 c_m \tilde{s}_m(G)$ | 5 | 仅重新加权 4 个冻结块标量能把 GINE 救回多少？ |
| `pool_4scalars_base` | $s_0(G) + b + \sum_{m=1}^4 c_m \tilde{s}_m(G)$ | 5 | 4 块标量残差相对融合的增益 |
| `mean_only_128_bias` | $s_0(G) + b + \theta_{\text{L1m}}^\top z_{\text{L1m}}(G)$ | $\le 129$ | 末层 `mean` 128 维子空间相对融合的增益 |
| `max_only_128_bias` | $s_0(G) + b + \theta_{\text{L1x}}^\top z_{\text{L1x}}(G)$ | $\le 129$ | 末层 `max` 128 维子空间相对融合的增益 |
| `full_256_nobias` | $s_0(G) + \theta_{256}^\top z_{256}(G)$ | $\le 256$ | 与 S8/S8b 严格同构的末层 256 维无偏置残差上限 |
| `full_256_bias` | $s_0(G) + b + \theta_{256}^\top z_{256}(G)$ | $\le 257$ | 含自由偏置的末层 256 维残差上限 |
| `full_256_from_zero` | $b + \theta_{256}^\top z_{256}(G)$ | $\le 257$ | 去掉融合基线，纯冻结末层 256 维表示本身的目标上限 |
| `full_512_from_zero` | $b + \theta_{512}^\top z_{512}(G)$ | $\le 513$ | 全部 4 块 512 维表示（含第 1 层 `L0`）的目标上限 |

- **全 $H$ 理想方向向量解剖**：在全 $H$ 上以 $\rho=0.01$（及 $\rho=0.1$）拟合 `full_256_nobias` 得到 $\theta_{H^\star}$，记录：
  - `mean_norm_share` = $\|\theta_{H^\star,\text{L1m}}\|_2^2 / \|\theta_{H^\star}\|_2^2$ 与 `max_norm_share`；
  - $\operatorname{corr}(\theta_{H^\star}^\top z_{256}(H), \log|V(H)|)$、$\operatorname{corr}(\theta_{H^\star}^\top z_{256}(H), s_G(H))$、$\operatorname{corr}(\theta_{H^\star}^\top z_{256}(H), s_W(H))$；
  - 以及全 $H$ 拟合 `full_512_from_zero`（$\rho=0.01$）时 4 个块各自的权重范数占比（`L0_mean`, `L0_max`, `L1_mean`, `L1_max`），检验哪一层/哪类池化携带了目标域有效判别信息。

#### 1C. 严格无标签特征对齐与有界先验校准探针（仅用 `H1 train`/`val` 与无标签 $A$，零 $H$ 标签）
1. **边缘特征对齐探针**（在冻结 512 维 $h_{\text{full}}$ 上计算，仅用 `H1 train` 与目标 $A$ 统计量，送入冻结 `model.head`，同时报告单模型与按 $A$ 参考池与冻结 WL 50/50 秩融合的结果）：
   - `gine_raw`（未对齐基线）；
   - `gine_center`：$h' = h - \mu_A + \mu_S$；
   - `gine_zscore`：对有效维（$\sigma_{S,k} \ge 10^{-8}$）$h'_k = \mu_{S,k} + \frac{\sigma_{S,k}}{\max(\sigma_{A,k}, 10^{-6})}(h_k - \mu_{A,k})$，源常量维保持 $\mu_{S,k}$；
   - `gine_coral`：协方差白化再着色（$\Sigma_S + \epsilon I$ 与 $\Sigma_A + \epsilon I$，$\epsilon=10^{-3}$，分母无偏 `ddof=1` 并对对称矩阵做特征分解取正半定平方根/逆平方根）；
   - `gine_block_zscore`：对 4 个块标量 $s_m(G)$ 各自做 `A → train` 均值/标准差对齐后再求和加 $b_0^{\text{head}}$。
2. **有界 SLD-EM 无标签先验校准探针**（Saerens et al. 2002，完全在无标签目标池 $A$ 上估计 $\hat{\pi}_T$，源先验 $\pi_S$ 取自 `H1 train` 真实阳性率）：
   - 迭代公式：初始化 $\pi^{(0)} = \pi_S$，对 $i \in A$ 计算后验 $q_i^{(t)} = \frac{(\pi^{(t)}/\pi_S)p_i}{(\pi^{(t)}/\pi_S)p_i + ((1-\pi^{(t)})/(1-\pi_S))(1-p_i)}$，更新 $\pi^{(t+1)} = \operatorname{clip}(\frac{1}{|A|}\sum_{i\in A} q_i^{(t)},\; \pi_{\min},\; \pi_{\max})$，其中先验赔率比严格截断在 $[1/5, 5]$（即 $\delta = \operatorname{logit}(\hat{\pi}_T) - \operatorname{logit}(\pi_S) \in [-\ln 5, +\ln 5]$），直至 $|\pi^{(t+1)}-\pi^{(t)}| < 10^{-10}$ 或满 500 步；
   - 对 3 种输入概率分别运行并记录估计值 $\hat{\pi}_T$、位移 $\delta$、迭代步数及在 $H$ 上的 NLL / Brier / `pred_pos_rate_mean_p`：
     - `gine_em_raw`：直接用 `gine_raw` 概率 $\sigma(s_G)$；
     - `gine_em_temp`：先在 `H1 val` 上拟合 Platt 标量校准 $s_G^{\text{cal}} = a s_G + c$（$a > 0$，最小化 BCE），再用 $\sigma(s_G^{\text{cal}})$ 在 $A$ 上跑 EM；
     - `fusion_em`：用 `fixed_fusion_cal` 概率 $\sigma(s_0)$ 在 $A$ 上跑 EM。

---

### 模块 2：冻结 GINE 末层节点嵌入上的跨规模池化函数诊断

对 `full_gine` 与 `strict_gine` 各自提取末层（第 2 层 ReLU 后）节点嵌入矩阵 $U(G) \in \mathbb{R}^{|V(G)|\times 128}$，计算以下 **8 种图级池化表示**（全部 float64）：
1. `mean`（128 维）：$\operatorname{mean}_v U_v$
2. `max`（128 维）：$\max_v U_v$
3. `sum`（128 维）：$\sum_v U_v$
4. `logsumexp`（128 维）：$\log\sum_v \exp(U_v)$（数值稳定 log-sum-exp）
5. `q90`（128 维）：`np.quantile(U, 0.90, axis=0)`（线性插值；对节点重复复制严格规模不变）
6. `mean_max`（256 维）：`[mean, max]`（须断言与冻结模型提取的 `[L1_mean, L1_max]` 最大误差 $< 10^{-5}$）
7. `mean_q90`（256 维）：`[mean, q90]`（规模不变双池化）
8. `mean_std`（256 维）：`[mean, std]`（`ddof=0`，对节点重复复制严格规模不变）

对这 8 种池化分别执行：
- **2A（严格源监督迁移 — 零目标标签）**：用 `H1 train` 标准化，拟合带无正则偏置的 $L_2$ 逻辑回归（$\rho \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$），在 `H1 val` 上按 **ROC-AUC 最大（同分取较大 $\rho$）** 选出 $\rho_{\text{auc}}^\star$（同时记录按 `H1 val` NLL 最小选出的 $\rho_{\text{nll}}^\star$ 作为敏感性对照），在 `H0_H` / `H3_H` 上报告单独评分以及与冻结 WL 50/50 秩融合（参考池 $A$）后的全套指标；
- **2B（`[DIAGNOSTIC-ORACLE]` 目标 5 折 CV 上限）**：在 `H0_H` / `H3_H` 上做 5 折分层 CV 线性探针（同 $\rho \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$），同时记录每种池化的无标签 `H1 train → A` 标准化均值漂移、标准差比以及首主分量/范数与 $\log|V|$ 的相关性。

---

### 模块 3：WL 子结构 OOD 覆盖率、物理规模/五分位审计与跨数据集诊断表

#### 3A. WL 子结构支持度与 OOD 覆盖率审计（纯无标签，基于 `H1 train` 词表）
在冻结 WL-SVM 回放过程中，对 `val`, `H0_A`, `H3_A`（以及评分后的 `H0_H`, `H3_H`），按高度 $h \in \{0, 1, 2, 3\}$ 记录：
- `unseen_token_fraction`：该角色所有图的全部节点中，未在 `H1 train` 出现过的 WL 颜色实例占比；
- `unseen_l2_energy_fraction`：每张图全颜色计数向量平方 $L_2$ 范数中来自未见颜色的占比均值与中位数（直接度量 `wl.py` L2 归一化分母中被投影丢弃的能量！）；
- `seen_unique_colors_per_graph` 与 `unseen_unique_colors_per_graph` 均值；
- `node_embedding_drift`（末层节点嵌入 $U$ 的节点级均值漂移与协方差迹比：`H1 train` 节点集合 vs `H0_A` / `H3_A` 节点集合，区分“节点级局部特征漂移”与“图级池化聚合漂移”！）。

#### 3B. 跨规模物理统计、五分位拆解与 S8c 自动诊断决策表
1. 汇总 `H1 train`, `H1 val`, `H0_A`, `H0_H`, `H3_A`, `H3_H` 的节点数 $|V|$、无向边数 $|E|/2$（均值/中位数/最小/最大）；
2. 仅对授权标签角色（`H1 train`, `H1 val`, `H0_H`, `H3_H`，**严禁读取 $A$ 标签**）计算真实阳性率、域内 $\operatorname{corr}(\log|V|, Y)$、$\operatorname{corr}(\log(|E|/2 + 1), Y)$，以及各基线分数与 $\log|V|$ 的相关性 $\operatorname{corr}(s, \log|V|)$；
3. **域内按节点数 $|V|$ 五分位（Q1–Q5）拆解**：在 `H0_H` 与 `H3_H` 内按 `(|V|, graph_id)` 升序等分为 5 组（`np.array_split`），对每组报告 `n`, `positives`, `pos_rate`, `|V|` 范围，以及 `full_gine`、`strict_gine`、`wl`、`fixed_fusion(full)`、`fixed_fusion(strict)` 与 `[DIAGNOSTIC-ORACLE] full_256_bias` 的 `roc_auc` 与 `average_precision`（若某五分位不含两类则记 `null` 不报错）；
4. **S8c 结论与 S8b 对照表**：在 `REPORT.md` 末尾自动汇总 S8c 核心机制判断（区分：线性边界旋转空间 vs 表示信息损失 vs 池化漂移 vs 先验偏移 vs 子结构 OOD），并与 S8b Mutagenicity 的实测结论并列对照。

---

## 4. 工程、盲门控与验证约束

1. **目录自包含**：全部代码与配置位于 `experiments/s8c_ogbg-molhiv线性上限解剖与机制诊断_20261205/`，含 `configs/plan.json`、`README.md`、`.gitignore`、`run.sh`、`scripts/`、`tests/`。
2. **两阶段严格盲门控（与 S8b 一致）**：
   - **盲阶段（Phase 1）**：运行特征提取、WL 回放、模块 0/1A/1C/2A/3A 无标签探针，产出 `blind_predictions.npz` / `blind_artifacts.json` 并写 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`）。**此阶段严禁打开 `graph-label.csv.gz`**（所有盲函数签名不得接收 $H$ 标签）；
   - **授权评分与诊断阶段（Phase 2）**：先验证 `blind_manifest.json` 及其记录的全部文件 SHA-256（含 S6 `a-3405-native/FROZEN.json`、`b-3405-native/FROZEN.json`、`raw_label_sha256`）完全一致，再按 `roles['H0_H'] + roles['H3_H']` 授权白名单读取真实 $H$ 标签，完成盲探针评分与 `[DIAGNOSTIC-ORACLE]` 模块 1B/2B/3B，生成 `results_summary.json`、`results_aggregate.json`、`REPORT.md` 与 `diagnostic_manifest.json`；
   - **报告分节强约束**：`REPORT.md` 必须将“严格无标签探针与源监督迁移”与“`[DIAGNOSTIC-ORACLE]` 有标签上限解剖”严格分章隔离，任何 `[DIAGNOSTIC-ORACLE]` 章节标题与表格均须携带 `[DIAGNOSTIC-ORACLE]` 前缀。
3. **运行与复核入口**：
   - `bash run.sh all --jobs 4`：先运行 `pytest`（写入 `unit_tests.log`）→ Phase 1 盲提取/探针与封存 → Phase 2 授权评分与诊断 → 渲染 `REPORT.md` → 内建核验；
   - `bash run.sh verify`：独立进程重新校验 S6 资产摘要、`blind_manifest.json`、所有产物完整性、以及 `REPORT.md` 确定性重渲染逐字节一致，打印 `INDEPENDENT VERIFY {...}`。
4. **单元测试要求（全部通过，且在临时目录中零真实 $H$ 标签访问）**：
   - 4 块标量求和精确还原 `full_gine` / `strict_gine` log-odds（误差 $< 10^{-5}$）；
   - 8 池化实现检验：`mean_max` 与两层前向提取精确一致；`q90`、`mean_q90`、`mean_std` 在节点整倍复制（所有节点复制 $m=3$ 份）下严格不变，而 `sum`/`logsumexp` 随规模增大；
   - 无标签对齐检验：`center`/`zscore`/`coral`/`block_zscore` 仅依赖 `(S, A)`，篡改 `H` 特征不改变变换参数，且对齐后 `A` 的均值/方差/正则化协方差精确匹配 `S`；
   - 有界 SLD-EM 检验：纯先验偏移合成数据上收敛到真实 $\pi_T$（误差 $< 10^{-4}$），极端偏移下精确遵守 $[1/5, 5]$ 赔率比截断且不改变 ROC-AUC；
   - 指标与五分位检验：`roc_auc`、`average_precision`、`pr_auc_trapezoid`、`nll` 与 `S6 phase_a.ranking_metrics`/`b_score.nll` 误差 $< 10^{-12}$；单类五分位返回 `None` 不崩溃；
   - 盲门控与全知隔离检验：未完成盲封存或篡改盲产物时拒绝读取 $H$ 标签（抛 `PermissionError`）；5 折 CV 中留出折标签与特征严格不进入折内拟合；
   - 合成端到端冒烟测试：在临时目录走通 Phase 1 → 盲封存 → Phase 2 → 报告渲染 → `verify` 完整链路。
