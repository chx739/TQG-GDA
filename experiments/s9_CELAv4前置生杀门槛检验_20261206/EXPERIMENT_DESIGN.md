# S9 前置生杀门槛设计规范：CELA v4 交叉局部子结构可识别偏移适配（Gate 1 + Gate 2a + Gate 2b）

**实验目录**：`experiments/s9_CELAv4前置生杀门槛检验_20261206/`  
**实验性质**：**前置生杀门槛诊断实验（`[PRE-GATE DIAGNOSTIC]`）**。在投入全量论文工程之前，以最低成本（全量 CPU 约 2–3 分钟，零 GNN 重训）在 **Mutagenicity Track B（30 单元）** 与 **`ogbg-molhiv` S6/S8c（4 单元）** 双数据集上同步检验 CELA v4 v4.1 设计的三道核心门槛：
- **Gate 1（`[DIAGNOSTIC-ORACLE]` 监督上界门槛）**：固定独立交叉子结构模型 $(u, a)$，用 5 折分层 CV 目标标签直接优化可识别子空间内的 $\eta_{\text{oracle}} = H\zeta$，检验交叉子结构空间本身的排序上限能否显著超越强底座；
- **Gate 2a（严格无标签排序方向门槛）**：仅用无标签目标池 $A$ 凸估计 $\eta^\star$，检验闭式贝叶斯修正 $\Delta_{\text{struct}}(G;\eta^\star)$ 是否与真实残差方向一致为正，且超越 `fixed_fusion` / `WL-SVM`、符号反转对照 `-\eta^\star` 与分量内置乱对照；
- **Gate 2b（严格无标签倾斜先验方向体检）**：检验基于 $\eta^\star$-倾斜子结构后验 $p_{\text{tilted}}(G;\eta^\star)$ 的有界正则化 EM 能否正确分辨跨方向先验升降符号（尤其纠正 S8c 中未适配 `p_base` SLD-EM 在 `molhiv H3` 反向崩塌的缺陷）。

所有 `[DIAGNOSTIC-ORACLE]` 结果（Gate 1 监督 $\eta_{\text{oracle}}$ 与方向余弦统计）**严禁**作为无监督域适配（UDA）方法结果引用。**不修改任何已有 S1–S8c 或 `cela/` 文件。**

---

## 1. 复用的冻结资产与覆盖范围（强制 SHA-256 核验）

1. **数据集 1：Mutagenicity Track B（30 单元）**
   - 范围：`split in {node, edge}` × `case in {P0, P2, P3}` × `seed in 3405..3409`（10 组源模型，每组共享 `P1` 源 `train`/`cal`，分别适配 `P0`/`P2`/`P3`）；
   - 冻结资产：严格校验 S8 `manifest_frozen.json`（SHA-256 `6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7`）及全部上游只读引脚；
   - 原始图：通过 S8 `access.Archive.open()` 读取节点原子类型 `atoms`、无向边 `edges`、键类型 `bonds`（仅源 `train`/`cal` 读源标签；`H` 标签仅在 Phase 2 通过盲封存后按 S8 字节白名单读取）；
   - 冻结强底座：直接读取 S8 存档的 `fixed_fusion` 校准 logit $s_0(G) = \alpha[r_0(G) - t_0]$、原始 `gine` log-odds $s_G(G)$、原始 `wl` 分数 $s_W(G)$ 及参考池 $A_r$ 与完整边界规则 $b_0(G)$（逐单元断言回放误差 $< 10^{-12}$）。
2. **数据集 2：`ogbg-molhiv` S6/S8c（4 单元）**
   - 范围：`backbone in {full_gine, strict_gine}` × `target in {H0, H3}`，种子 `3405`（共享 1 组 `H1` 源 `train`/`val` 模型）；
   - 冻结资产：严格校验 S6 `a-3405-native/FROZEN.json`（`835231362fa926ba5b63fbee3d56d00eded8196863e42f2c1590ce804700f873`）、`b-3405-native/FROZEN.json`（`cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5`）以及 S8c `blind_manifest.json`（`74b80a8b6d7798b7831a4d0a250ed3504aad92a667643d84145df6160d068389`）；
   - 原始图：读取 `a-3405-native/data/graphs.npz` 的原子序数 `x[:, 0]`、键类型 `edge_attr[:, 0]`、边表 `edge_index` 与指针（注意 `graphs.npz` 存双向边，转无向去重边时须断言无向边数等于 `edge_count // 2`）；
   - 冻结强底座：直接复用 S8c `results/blind_predictions.npz` 中已核验的 `gine_raw`、`wl_raw`、`fixed_fusion_rank`、`fixed_fusion_cal`（含参考池 $A$ 分数与 `H1 val` 拟合的 Platt 校准参数 `gine_calibration`、`base_calibration`；`H` 标签仅在 Phase 2 通过盲封存后按 `raw_label_sha256` + `H0_H/H3_H` 白名单读取）。

---

## 2. 确定性完整图交叉子结构特征与词表（严格源拟合、排列不变、零泄露）

对每组源训练集 $\mathcal{S}$（Mutagenicity 每 `(split, seed)` 独立构建；`molhiv` 用 `H1 train` 构建），按以下完全确定性规则构造节点级 $(z_v^{\text{ctx}}, k_v, j_v)$ 与原子兼容支撑集 $\Omega(X_v)$：

1. **0-hop 原子词表与有界外生上下文 $z_v^{\text{ctx}}$（零边泄露、严格图复制不变）**：
   - 收集 $\mathcal{S}$ 中出现过的原始离散原子类型，按整数值升序编号为 `0 .. A-1`，另设索引 `A` 为 `OTHER_ATOM`（目标未见原子类型映射至 `A`）。
   - 对图 $G=(V,E,X,B)$ 的每个节点 $v\in V$，定义 $z_v^{\text{ctx}} = [\operatorname{onehot}(X_v) \Vert \bar{\phi}_0(G)] \in [0, 1]^{2(A+1)}$，其中 $\bar{\phi}_0(G)$ 为整图各原子类别频率向量。
   - **严禁将 $\log(1+|V|)$ 放入 $z_v^{\text{ctx}}$**（防止 `molhiv H1` 窄规模 $[18,23]$ 到 `H3` $|V|=213$ 的 +33σ 外推爆炸，并确保端到端严格图复制不变）。

2. **类别承载因子 $k_v \in \{0,\dots,K-1\}$（带属性 1-hop 化学功能团）**：
   - 对每个节点 $v$ 计算 1-hop 带边签名：$\operatorname{sig}_1(v) = (X_v^{\text{mapped}},\; \operatorname{tuple}(\operatorname{sorted}((B_{vu}, X_u^{\text{mapped}}) \text{ for } u\in\mathcal{N}(v))))$。
   - 仅统计 $\mathcal{S}$ 上全部节点的出现频次，按 `(−count, sig)` 排序，取前 `K - 1` 个高频签名（默认 `K = 32`；若源签名总数 $\le K$ 则全保留无 `OTHER_K`，否则其余归入索引 `K - 1` 即 `OTHER_K`）。

3. **域偏移因子 $j_v \in \{0,\dots,J-1\}$（跨基团局部结构壳层词元，不显式包含原子/键属性）**：
   - **环角色 `ring_role(v)` $\in \{0, 1, 2\}$（严格排列不变、多项式时间）**：
     - 对每条无向边 $e=(u,w)\in E$，在 $G\setminus\{e\}$ 上运行深度上限为 7 的 BFS 检查 $u$ 到 $w$ 最短路长度 $d_{G\setminus e}(u,w)$；若 $d_{G\setminus e}(u,w) \le 7$，则 $e$ 为短环边（精确等价于位于长度 $\le 8$ 简单环上）。
     - 统计节点 $v$ 关联的短环边数目 `d_ring(v)`：`d_ring == 0` 记 `0`（非环）；`d_ring <= 2`（即 `2`）记 `1`（单环非交汇）；`d_ring >= 3` 记 `2`（稠环/桥环/螺环交汇）。
   - **邻域度数轮廓 `deg_bin(v)` $\in \{0, 1, 2\}$**：节点 1-hop 邻居平均度数 $\bar{d}_{\mathcal{N}(v)}$（孤立点记 `0.0`），按 $\mathcal{S}$ 所有节点的 `(1/3, 2/3)` 分位点 `(q33, q67)`（`np.quantile(..., method='linear')`）分箱：`val <= q33 -> 0`，`q33 < val <= q67 -> 1`，`val > q67 -> 2`。
   - **2-hop 球壳规模 `shell2_bin(v)` $\in \{0, 1, 2\}$**：距节点 $v$ 最短路距离 $\le 2$ 的节点总数 $|\mathcal{N}_{\le 2}(v)|$（含 $v$ 自身），同样按 $\mathcal{S}$ 的 `(1/3, 2/3)` 分位点分箱为 `{0, 1, 2}`。
   - 三者组合为原始壳层码 `raw_j = 9 * ring_role + 3 * deg_bin + shell2_bin` $\in \{0,\dots,26\}$。
   - 仅保留在 $\mathcal{S}$ 中总出现频次 $\ge 20$ 的原始壳层码作为源支持词表（按 `raw_j` 升序映射为 `0 .. J-1`，默认 `J <= 27`）；未入选或目标未见的 `raw_j` 记为 `-1`（`out_of_support`）。

4. **原子兼容支撑集 $\Omega(a)$**：
   - 对每个源观测原子类别 $a \in \{0,\dots,A-1\}$，记录在 $\mathcal{S}$ 中与之共同出现过且 $j \ge 0$ 的全部唯一配对 $(k, j)$，组成 $\Omega(a)$；同时记录每个 $(a, k)$ 的合法壳层集合 $\mathcal{J}(a, k) = \{j : (k, j) \in \Omega(a)\}$。
   - 目标图中任意节点 $v$ 若 $X_v^{\text{mapped}} = A$（未见原子）或 $j_v < 0$ 或 $(k_v, j_v) \notin \Omega(X_v^{\text{mapped}})$，则标记 `in_support = False`，既不进入 $\eta$ 估计也不产生配分更新（$\delta_v = 0$）。

---

## 3. 独立轻量交叉子结构模型 `(u, a)` 与源端训练

- **网络结构（在 `bfn4jet` CPU 确定性模式下训练，完全独立于冻结强底座）**：
  - 2 层 MLP：`Linear(d_ctx, 64) -> LayerNorm(64) -> ReLU -> Linear(64, 64) -> LayerNorm(64) -> ReLU`；
  - 输出双头：
    - `u_head = Linear(64, K * J)`，reshape 为 `(N_nodes, K, J)`，在 $(k,j) \notin \Omega(X_v)$ 位置掩码为 $-\infty$；
    - `a_head = Linear(64, K)`，输出标量组-类别势能 $a(z_v^{\text{ctx}}, k)$，令 $a(\cdot, k, 1) = +\frac{1}{2}a(\cdot, k)$、$a(\cdot, k, 0) = -\frac{1}{2}a(\cdot, k)$（自动零均值中心化）。
- **节点联合条件对数概率**：
  $$\log P_S(k_v, j_v \mid z_v^{\text{ctx}}, Y=c) = u(z_v^{\text{ctx}}, k_v, j_v) + a(z_v^{\text{ctx}}, k_v, c) - \log\sum_{(k',j')\in\Omega(X_v)}\exp\big(u(z_v^{\text{ctx}}, k', j') + a(z_v^{\text{ctx}}, k', c)\big).$$
- **源端损失与早停**：
  - 仅在 `in_support` 节点上按图取均值计算节点条件 NLL（若极端小图无有效节点则该图节点 NLL 记 0，对数似然比 $\bar{\ell}_S^{\text{zero}}(G)=0$），加上 $\mu_{\text{cls}} \operatorname{CE}(\sigma(\bar{\ell}_S^{\text{zero}}(G) + \operatorname{logit}(\pi_S)), y)$（默认 $\mu_{\text{cls}} = 1.0$，其中 $\bar{\ell}_S^{\text{zero}}(G) = \frac{1}{|V(G)|}\sum_{v\in V(G)} [\log P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=1) - \log P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=0)]$，非支撑节点贡献 0）；
  - 优化器：Adam（`lr=3e-3, weight_decay=1e-4`），`batch_size=64`，最多 `80` 轮，`patience=15`，按源验证折 $\mathcal{C}_S$（Mutagenicity 为 Track B `cal`；`molhiv` 为 `H1 val`）上的验证总损失最小选最佳检查点并冻结。
- **导出供 float64 NumPy 精确适配/推断的紧凑节点缓存（精确代数分解，低内存高速度）**：
  - 注意 $\eta_{j'}$ 仅依赖 $j'$ 而不依赖 $k'$，因此对每个节点 $v$ 可精确预计算三个仅 $(N_{\text{nodes}}, J)$ 维（$J \le 27$，比 $(N_{\text{nodes}}, K, J)$ 小 10× 以上）的 float64 紧凑数组（按批分块计算，绝不一次性物化全图稠密 $(N, K, J)$）：
    - `U_obs[v, j']` = $u(z_v^{\text{ctx}}, k_v, j')$（对 $j'\notin\mathcal{J}(X_v, k_v)$ 置 $-\infty$），直接用于 Phase 1 凸优化 $\eta^\star$；
    - `M0[v, j']` = $\operatorname{logsumexp}_{k':(k',j')\in\Omega(X_v)} (u(z_v^{\text{ctx}},k',j') + a(z_v^{\text{ctx}},k',0))$ 与 `M1[v, j']` = $\operatorname{logsumexp}_{k':(k',j')\in\Omega(X_v)} (u(z_v^{\text{ctx}},k',j') + a(z_v^{\text{ctx}},k',1))$（对无合法 $k'$ 的 $j'$ 置 $-\infty$）；
    - 代数恒等式：$\log Z_{c,C(j_v)}(z_v^{\text{ctx}};\eta) \equiv \operatorname{logsumexp}_{j'\in C(j_v)}(M_c[v,j'] + \eta_{j'})$，且单节点梯度 $\frac{\partial \delta_v}{\partial \eta_{j'}} \equiv \operatorname{softmax}_{C(j_v)}(M_0[v]+\eta)_{j'} - \operatorname{softmax}_{C(j_v)}(M_1[v]+\eta)_{j'}$（须单测断言与全 $(K,J)$ 展开误差 $< 10^{-13}$）。
  - 同时记录源验证折 $\mathcal{C}_S$ 上独立结构模型的：
    - 单独 AUROC（`molhiv` 另记 AP）；
    - 平均单节点类别信息量 $\frac{1}{N_{\text{val}}}\sum_v \big|\log P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=1) - \log P_S(k_v,j_v\mid z_v^{\text{ctx}},Y=0)\big|$（与 CELA v3 的 `0.00013–0.00119 nat` 直接对比！）；
    - 源校准缩放系数 $(\beta_{\text{cal}}, b_{\text{cal}})$：在 $\mathcal{C}_S$ 上最小化 $\operatorname{CE}(\sigma(\beta\bar{\ell}_S^{\text{zero}}(G)+b), y) + 10^{-4}\beta^2$（有界 $\beta \ge 0$，L-BFGS-B）。

---

## 4. 无标签目标适配（Phase 1 盲阶段，零 $H$ 标签）

### 4.1 词元比较图、Helmert 规范基与可识别 $\eta^\star$ 凸优化
对目标无标签适配池 $A$（Mutagenicity 为完整 `A`；`molhiv` 为 `H0_A` / `H3_A`）：
1. 筛出有效比较节点 $V_{\text{eff}}(G) = \{v\in V(G) : \text{in\_support}(v) \text{ 且 } |\mathcal{J}(X_v, k_v)| \ge 2\}$；
2. 构建词元比较图 $\mathcal{G}_{\text{comp}}$（对所有 $v\in V_{\text{eff}}(G)$，在 $\mathcal{J}(X_v, k_v)$ 内词元两两连边），分解连通分量 $C_1,\dots,C_L$；对每个 $|C_\ell|\ge 2$ 构造正交 Helmert 基 $H_\ell\in\mathbb{R}^{|C_\ell|\times(|C_\ell|-1)}$（$H_\ell^\top H_\ell=I, \mathbf{1}^\top H_\ell=0$），拼成块对角基 $H\in\mathbb{R}^{J\times d_{\text{eff}}}$；
3. 若 $d_{\text{eff}} = 0$，置 $\eta^\star = 0$；否则用 float64 解析梯度 + L-BFGS-B（`gtol=1e-8, ftol=0, maxiter=200`）求解严格凸目标：
   $$\zeta^\star = \arg\min_{\zeta\in\mathbb{R}^{d_{\text{eff}}}} \frac{1}{|\mathcal{T}_{\text{eff}}|}\sum_{G\in\mathcal{T}_{\text{eff}}}\frac{1}{|V_{\text{eff}}(G)|}\sum_{v\in V_{\text{eff}}(G)}\Big[-\log P_T(j_v \mid z_v^{\text{ctx}}, k_v; H\zeta)\Big] + \frac{\rho_\eta}{2}\|\zeta\|_2^2,$$
   默认 $\rho_\eta = 0.01$，得 $\eta^\star = H\zeta^\star$；
4. 计算并记录目标 Fisher 信息矩阵 $I_H(\zeta^\star) = H^\top \big[\text{平均节点条件协方差}\big] H$ 的最小正特征值、最大特征值与条件数，以及 $\|\eta^\star\|_2$、目标有效节点覆盖率、组内 NLL 降幅。

### 4.2 闭式分量条件配分差 $\Delta_{\text{struct}}(G;\eta)$ 与盲预测矩阵
对任意 $\eta \in \mathbb{R}^J$ 和图 $G$：
- 对每个满足 `in_support(v)` 且 $|C(j_v)|\ge 2$ 的节点 $v$：
  $$\delta_v(\eta) = \log\frac{Z_{0,C(j_v)}(z_v^{\text{ctx}};\eta)}{Z_{0,C(j_v)}(z_v^{\text{ctx}};0)} - \log\frac{Z_{1,C(j_v)}(z_v^{\text{ctx}};\eta)}{Z_{1,C(j_v)}(z_v^{\text{ctx}};0)}, \qquad \Delta_{\text{struct}}(G;\eta) = \frac{1}{|V(G)|}\sum_{v\in V(G)} \delta_v(\eta)$$
  （其余节点 $\delta_v(\eta) = 0$；其中 $Z_{c,C}(z_v^{\text{ctx}};\eta) = \sum_{(k',j')\in\Omega(X_v),\,j'\in C}\exp(u(z_v^{\text{ctx}},k',j') + a(z_v^{\text{ctx}},k',c) + \eta_{j'})$）。
- **Gate 2b（倾斜子结构后验有界 EM，完全在 $A$ 上估计）**：
  - 构造倾斜子结构校准 logit $\tilde{\ell}_{\text{tilted}}(G;\eta^\star) = \beta_{\text{cal}}[\bar{\ell}_S^{\text{zero}}(G) + \Delta_{\text{struct}}(G;\eta^\star)] + b_{\text{cal}}$；
  - 用 log-odds 空间正则化有界 EM（$\kappa=0.05$，赔率比截断 $M_\pi=5$，$\nu\in[-\ln 5, +\ln 5]$，容差 $10^{-10}$，上限 500 步）分别在 $\tilde{\ell}_{\text{tilted}}(A;\eta^\star)$ 上估得 $(\pi_T^{\text{tilted}}, \nu_{\text{tilted}}^\star)$，并在未适配底座 $s_{\text{base}}(A)$ 上估得对照 $(\pi_T^{\text{base}}, \nu_{\text{base}}^\star)$。
- **全套盲预测（在 Phase 1 全部落盘并写入 `blind_manifest.json`）**：
  1. `fixed_fusion`（$s_{\text{base}}$，锚定 S8 / S8c）
  2. `gine_raw` / `wl_raw`（锚定 S8 / S8c）
  3. `cela_v4_struct`（主方法：$s_{\text{base}} + \beta_{\text{cal}}\Delta_{\text{struct}}(\cdot;\eta^\star)$）
  4. `cela_v4_struct_beta1`（无缩放对照：$s_{\text{base}} + \Delta_{\text{struct}}(\cdot;\eta^\star)$）
  5. `cela_v4_gine_only`（单主干：$s_G^{\text{cal}} + \beta_{\text{cal}}\Delta_{\text{struct}}(\cdot;\eta^\star)$）
  6. `cela_v4_gine_then_wl`（先适配 GINE 再用参考池 $A_r$/$A$ 与冻结 WL 做 50/50 秩融合）
  7. `cela_v4_flipped_eta`（符号反转对照：$s_{\text{base}} + \beta_{\text{cal}}\Delta_{\text{struct}}(\cdot;-\eta^\star)$）
  8. `cela_v4_shuffled_eta`（20 次固定种子分量内随机置乱 $\eta^\star$ 坐标的独立预测集合，评分时报告 20 次指标均值与标准差）
  9. `struct_only_zero`（$\beta_{\text{cal}}\bar{\ell}_S^{\text{zero}} + b_{\text{cal}}$）与 `struct_only_tilted`（$\tilde{\ell}_{\text{tilted}}(\cdot;\eta^\star)$）
  10. `base_plus_em`（$s_{\text{base}} + \nu_{\text{base}}^\star$）与 `cela_v4_full`（$s_{\text{struct}} + \nu_{\text{tilted}}^\star$）

---

## 5. Phase 2 授权评分与 Gate 1 / 2a / 2b 判定（必须先校验 `blind_manifest.json`）

### 5.1 盲预测统一评分
- **Mutagenicity**：报告 `natural_acc`, `natural_ba`, `auc`, `equal_acc`, `nll`, `brier`（按 S8 口径汇总 6 方向与每方向 5 种子均值）；
- **`ogbg-molhiv`**：报告 `roc_auc`, `average_precision`, `pr_auc_trapezoid`, `nll`, `brier`, `equal_rate_ba`, `pred_pos_rate_mean_p` 及相对 `fixed_fusion`、`gine_raw`、`wl_raw` 的 `pair_change`。

### 5.2 `[DIAGNOSTIC-ORACLE]` Gate 1（5 折分层 CV 监督 $\eta_{\text{oracle}}$ 上界）与 Gate 2a 方向审计
对每个单元的评价集 $H$，用固定 5 折分层交叉验证（`StratifiedKFold(5, shuffle=True, random_state=42)`），保持 $(u, a)$ 与 Helmert 基 $H$ 冻结，直接优化 $\zeta \in \mathbb{R}^{d_{\text{eff}}}$ 最小化折内平均二分类交叉熵 $+\frac{\rho}{2}\|\zeta\|_2^2$（$\rho \in \{10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$，使用精确解析梯度 + L-BFGS-B；注：单节点梯度 $\frac{\partial \delta_v}{\partial \eta_j} = p_{T,v}(j\mid C(j_v), Y=0; \eta) - p_{T,v}(j\mid C(j_v), Y=1; \eta)$，须单测验证有限差分误差 $< 10^{-8}$）：
1. `oracle_eta_fusion`：$s_{\text{base}}(G) + \beta_{\text{cal}}\Delta_{\text{struct}}(G; H\zeta)$；
2. `oracle_eta_gine`：$s_G^{\text{cal}}(G) + \beta_{\text{cal}}\Delta_{\text{struct}}(G; H\zeta)$；
3. `oracle_eta_struct_only`：$\beta_{\text{cal}}[\bar{\ell}_S^{\text{zero}}(G) + \Delta_{\text{struct}}(G; H\zeta)] + b_{\text{cal}}$；
4. 同时在全 $H$ 上拟合 $\eta_{\text{oracle}}$（$\rho=0.01$，对应 `oracle_eta_fusion` 与 `oracle_eta_gine`），记录 **Gate 2a 方向审计量**：
   - $\cos(\eta^\star, \eta_{\text{oracle}})$ 与 $\cos(\Delta_{\text{struct}}(H;\eta^\star), \Delta_{\text{struct}}(H;\eta_{\text{oracle}}))$；
   - 一阶 NLL 下降内积 $\mathcal{I} = \frac{1}{|H|}\sum_{G\in H}(y_G - p_{\text{base}}(G))\,\Delta_{\text{struct}}(G;\eta^\star)$ 及其相对 200 次图间随机置乱 $\Delta_{\text{struct}}$ 的 $z$-score 与单侧置换 $p$ 值（同时对 `gine` 底座算一份）。

### 5.3 自动生杀判决表（`REPORT.md` 末尾强制汇总）
按以下透明量化阈值自动给出三关状态（`PASS` / `FAIL` / `MIXED`）：
- **Gate 1（监督上界）**：在 Mutagenicity `P3`（`node/P3` 与 `edge/P3` 均值）与 `molhiv H3`（`full_gine` 与 `strict_gine`）上，检验 `oracle_eta_fusion` / `oracle_eta_gine` 折外 AUROC 增益是否明确为正（阈值设定：Mutagenicity `P3` $\Delta\text{AUROC} \ge +0.005$，且 `molhiv H3` `oracle_eta_gine` $\Delta\text{AUROC} \ge +0.030$ 或 `oracle_eta_fusion` $\Delta\text{AUROC} \ge +0.010$）。
- **Gate 2a（无标签排序方向）**：在 Mutagenicity `P3` 与 `molhiv H3` 上，检验 `cela_v4_struct` / `cela_v4_gine_only` 是否同时满足：① $\Delta\text{AUROC} > 0$；② 优于 `cela_v4_flipped_eta` 与 `cela_v4_shuffled_eta` 均值；③ $\mathcal{I} > 0$ 且 $\cos(\eta^\star, \eta_{\text{oracle}}) > 0$。
- **Gate 2b（倾斜先验方向）**：在 `molhiv H0`（真实 1.82% < 源 3.00%）与 `H3`（真实 5.80% > 源 3.00%），以及 Mutagenicity `P0/P2/P3`（均高于源 `P1` 34%）上，检验 $\nu_{\text{tilted}}^\star$ 的符号是否与真实先验偏移方向一致（特别检查 `molhiv H3` 必须 $\nu_{\text{tilted}}^\star > 0$ 且不撞死下界）并降低 NLL。

---

## 6. 工程、盲门控与单元测试要求

1. **目录自包含**：全部文件放在 `experiments/s9_CELAv4前置生杀门槛检验_20261206/` 内，含 `configs/plan.json`、`README.md`、`.gitignore`、`run.sh`、`scripts/`、`tests/`。
2. **双阶段严格盲门控与独立核验**：
   - `bash run.sh all --jobs 4`：先在临时目录跑 `pytest`（写 `unit_tests.log`）→ Phase 1 特征提取、独立结构模型训练、无标签 $\eta^\star$ 与倾斜 EM、生成全套盲预测并写 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`，全程零 $H$ 标签访问）→ Phase 2 校验盲清单后按白名单读 $H$ 标签、评分并跑 Gate 1/2a/2b、生成 `results_summary.json`、`results_aggregate.json`、`REPORT.md`、`diagnostic_manifest.json` → 独立进程自检；
   - `bash run.sh verify`：独立进程重新核对全部上游资产（S6/S8/S8c）、`blind_manifest.json`、`diagnostic_manifest.json` 与 `REPORT.md` 逐字节重渲染一致，打印 `INDEPENDENT VERIFY {...}`。
3. **单元测试（全部在临时目录执行，零真实 $H$ 标签访问）**：
   - **环角色与交叉特征测试**：验证苯环（全 `1`）、甲苯（环 `1` + 甲基 `0`）、萘（桥头 `2` + 外围 `1`）、联苯（全 `1`，桥单键非环边）、螺环（螺碳 `2`）的 `ring_role` 精确正确，且节点编号任意随机置换下 `(z_ctx, k, j)` 严格排列不变；
   - **图复制尺度不变性测试**：将合成图完整复制 $m=5$ 份后，验证 $z_v^{\text{ctx}}$、$(k_v, j_v)$、$\Delta_{\text{struct}}(G;\eta)$ 误差均 $< 10^{-13}$；
   - **可识别核心数学恒等式测试**：验证组内条件类别精确消去（`<1e-13`）、单/多连通分量 Helmert 规范平移不变性（`<1e-13`）、嵌套因子退化为零（`<1e-13`）、组内凸 NLL 解析梯度 vs 中心有限差分（`<1e-8`）、无岭合成总体精确恢复真值 $\eta_{\text{true}}$（`<1e-6`）；
   - **Gate 1 解析梯度测试**：验证 $\nabla_\zeta \Delta_{\text{struct}}(G; H\zeta)$ 及 BCE 损失梯度与中心有限差分误差 `< 1e-8`；
   - **倾斜 EM 有界性测试**：纯标签偏移合成恢复（`<1e-4`）+ 极端输入严格截断在 $[-\ln 5, +\ln 5]$；
   - **盲门控、零泄漏与端到端合成冒烟测试**：未封存或篡改盲产物时拒绝读 $H$ 标签（`PermissionError`）；篡改 $H$ 图特征不改变 Phase 1 拟合的词表、模型权重、$\eta^\star$ 与 $\nu^\star$；合成双数据集端到端走通 Phase 1 → 盲封存 → Phase 2 → `REPORT.md`（验证 `[DIAGNOSTIC-ORACLE]` 严格分章）→ 独立子进程 `verify`。
