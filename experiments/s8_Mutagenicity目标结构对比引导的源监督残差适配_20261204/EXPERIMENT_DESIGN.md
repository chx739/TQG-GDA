# S8 实验设计规范：Mutagenicity 目标结构对比引导的源监督残差适配

**对应方法设计文档**：`GDA_Target_Structural_Contrast_Adaptation_Design_CN.md`（Target-Guided Source Comparison for Graph Domain Adaptation，2026-12-03）  
**实验目录**：`experiments/s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/`  
**数据与范围**：Mutagenicity（节点数 `node` 与边数 `edge` 两套划域、源域 `P1` → 目标域 `P0/P2/P3` 六个方向 + 节点 `S3` 开发单元、五种子 `3405–3409`、Track B 主轨 + Track A 副轨）  
**性质声明**：历史 `S2 H` 与 `S3 eval` 均属于方法开发评价集，不宣称作为全新独立外部测试集；本实验采用先全量盲封存（`manifest_frozen.json`）、后通过受控标签门禁解码评价的严格流程。

---

## 1. 核心科学目标与要检验的假设

本实验完整检验方法文档提出的单一核心主张：

> 在图规模变化引发局部结构组成偏移时，基于目标无标签图构造的局部结构比较权重 $w_e$，能否有效重新分配源图真实标签的成对比较监督，使冻结强图表示上的小型线性残差头（$d \le 128$）获得**超出**（1）强固定融合、（2）同容量纯源监督残差、（3）同总质量均匀成对正则、（4）同端点质量样本加权 Brier、以及（5）单图核重加权与置乱权重对照的额外目标泛化收益？

同时，本实验显式量化并检验方法文档中指出的四大潜在机制瓶颈：
1. **跨域局部支持重叠（§2.4, §6.3）**：在节点数/边数严格划域下，归一化 2 层带边 WL 特征是否存在足够源-目标支持（$\bar{q}$ 与 $q_t$ 分布、目标独有 WL 颜色占比）。
2. **权重非均匀性与靶向性（§6.2, §11.4）**：局部核带宽 $\tau^2$ 是否给出有区分度的权重（TV 距离、ESS），且权重指向目标结构而非任意高方差分布（置乱权重对照）。
3. **源残差饱和假设（§7.3）**：若冻结 GINE 在源训练集上已拟合得过满（$p_i \approx y_i$），$\mathcal{L}_{\mathrm{pair}} = \sum w_{ij}(\varepsilon_i - \varepsilon_j)^2$ 是否失去有效梯度？通过直接记录源残差幅度及增加 `B_unseen_source`（用 GINE 梯度未见过的源图拟合残差头）敏感性实验进行诊断。
4. **表征维度与参考集合敏感性（§4.2, §4.4）**：实查仓库 `cela/warmup.py` 发现，`gine_meanmax` 的 `SourceClassifier` 实际将两层隐藏特征的 mean+max 全部拼接送入分类头（`4 * 64 = 256` 维），而最后一层（layer 2）的 mean+max 拼接恰好为 `2 * 64 = 128` 维。因此：
   - **主版本**严格遵守设计文档 §0 与 §4.4 的 `d <= 128` 约束，采用冻结 GINE 第 2 层（末层）节点表示的 `[mean(layer1), max(layer1)]`（128 维）；
   - **副敏感性实验**同步测试完整的分类头前 256 维表示 `[mean(layer0), max(layer0), mean(layer1), max(layer1)]`（256 维），以及以全量目标 $A$（759 图）重建参考秩映射的 `full_A_ref` 模式。

---

## 2. 轨道、划域、数据角色与资产复用

直接复用并 SHA-256 核验 `S2 p1-001`、`S3 dev-001` 和 `S7 run-001` 的已冻结模型与清单，**不重新训练 GINE 或 WL-SVM**。

### 2.1 两条评估轨道（与 S7 完全对齐）
1. **Track B（主轨道 — 独立源校准，严格剔除全局 1,932 张评价图重叠）**
   - 复用 `experiments/s7_Mutagenicity直接估计强源排序的净纠错_20261202/results/run-001/models/<split>/<seed>/B-models/` 下的冻结 `gine_meanmax/source.pt` 和 `wl/wl_model.json`（先按 S7 `manifest_frozen.json` 校验 SHA-256）。
   - 源角色划分（与 S7 Track B 完全一致，同划域五种子共享）：
     - `train`：node 623 图 / edge 622 图 → 对应方法文档的源适配训练集 $\mathcal{S}$。
     - `val`：node 156 图 / edge 156 图 → 冻结基模型早停/选模折。
     - `cal`：node 260 图 / edge 260 图 → **独立带标签源校准/验证折 $\mathcal{C}_S$**（未参与 GINE/WL 训练），用于拟合温度 $\alpha$ 与选择 $\rho$。
   - 目标角色：
     - 六方向（`node`/`edge` × `P0/P2/P3`）：每方向无标签适配池 $A$（759 图），评价池 $H$（325/325/326 图）。
     - `S3` 开发单元（仅 `node` P1→P0）：$A = \text{S3 fit}$（249 图），$H = \text{S3 eval}$（249 图）。
2. **Track A（副轨道 — 复用 S2 历史冻结模型，标明“源选模折非独立参考”）**
   - 复用 `S2 p1-001` 的冻结 `gine_meanmax/source.pt` 与 `wl/wl_model.json`。
   - S2 的 `train`/`val` 按种子划分；严格通过 `access.read_source` 剔除 1,932 张全局评价图中的重叠成员后，保留各种子各自的冻结源折：
     - $\mathcal{S} = \text{S2 train}_{\text{seed}} \setminus \text{all\_held}$；
     - $\mathcal{C}_S = \text{S2 val}_{\text{seed}} \setminus \text{all\_held}$（node 依次为 210/208/209/208/209 图，edge 为 205/207/206/205/210 图，标注为源选模折非独立参考）。
   - 覆盖同样 6 个迁移方向 + 节点 `S3` 开发单元 × 5 种子 = 35 单元。

### 2.2 总单元覆盖
- **主轨 Track B**：6 方向 × 5 种子 = 30 主单元 + 5 个 S3 开发单元 = 35 单元。
- **副轨 Track A**：6 方向 × 5 种子 = 30 副单元 + 5 个 S3 开发单元 = 35 单元。
- **合计**：70 个基础实验单元（与 S7 非 alt 单元一一对应）。

---

## 3. 方法精确数学规范（严格对应设计文档 §4–§8）

### 3.1 冻结基础分数与参考中秩资产（§4.1–§4.2）
- 冻结预测器：对任意图 $G$，计算 `gine_meanmax` 与 `wl_svm` 的二分类 log-odds：$s_G(G) = \log p_G(1|G) - \log p_G(0|G)$，$s_W(G) = \log p_W(1|G) - \log p_W(0|G)$。
- **回放校验**：对每个单元验证重新计算的 $s_G, s_W$ 与 S7 保存的 `models/<split>/<seed>/<track>.json` 中分数的最大绝对差 $< 5 \times 10^{-5}$，且自然判决符号完全一致；随后直接使用规范分数（与 S7 一致）。
- **参考集合 $\mathcal{R}_T$（主模式 `s7_ref`）**：
  - 按 §4.2“优先完整复用已核验的固定中间排序资产”，直接复用 S7 `decisions/<split>-<seed>-<track>-<case>.json` 中冻结的 `reference` 对象（$A_r$：P0/P2/P3 为 379 图，S3 为 124 图），包含 `s_sorted`、`t_sorted`、`k_r`、`numeric_ids` 和 `cuts["0.5"]` 完整边界键与同分规则。
  - 目标结构对比适配池 $\mathcal{T}$ 使用完整无标签目标适配集 $A$（P0/P2/P3 为 759 图，S3 为 249 图），不读取任何目标标签。
- **固定五五开中间排序分数与边界截点**：
  - 经验中秩与融合分数完全复用 S7 `ranking._score(ref, s_G, s_W, 0.5)`：
    $$r_0(G) = \frac{1}{2} R_G(s_G(G)) + \frac{1}{2} R_W(s_W(G)) \in [0, 1].$$
  - 边界截点 $t_0$ 从 `ref["cuts"]["0.5"]` 严格提取：
    - 若 `rule == "ascending_key_inclusive"`：`key = [-t0, -s_gine_cut, id_cut]`，故 $t_0 = -\text{key}[0]$；
    - 若 `rule == "none"`（全负）：$t_0 = 2.0$；
    - 若 `rule == "all"`（全正）：$t_0 = -1.0$。
  - 原固定融合自然分类函数 $b_0(G)$ 严格定义为 `ranking.predict(ref, ids, s_G, s_W, 0.5)[1]`（保留完整 `(-r0, -s_G, id)` 边界键与同分规则）。

### 3.2 固定边界温度缩放 $\alpha$（§4.3）
- 定义基础 logit：$s_0(G) = \alpha [r_0(G) - t_0]$。
- 仅在源校准折 $\mathcal{C}_S$ 上以 float64 求解一维有界优化：
  $$\alpha^\star = \arg\min_{\alpha \ge 10^{-4}} \frac{1}{|\mathcal{C}_S|} \sum_{(G,y)\in\mathcal{C}_S} \operatorname{BCEWithLogits}\big(\alpha[r_0(G)-t_0], y\big) + 10^{-4}\alpha^2.$$
- 使用 `scipy.optimize.minimize(..., method="L-BFGS-B", bounds=[(1e-4, None)], jac=True, options={"gtol": 1e-10, "ftol": 0.0, "maxiter": 200})` 从 $\alpha_0 = 1.0$ 求解（该目标在 $\alpha \ge 10^{-4}$ 上严格凸，有唯一全局最优）。保存 $\alpha^\star$、收敛状态与最终目标值。

### 3.3 冻结图表示 $h(G)$ 与源标准化 $z(G)$（§4.4）
- 对冻结 `gine_meanmax` 模型，运行 `layers = model.encoder.layer_nodes(x, degree, edges, batch.edge_type)`，得到 2 层节点嵌入 `[layer0 (N,64), layer1 (N,64)]`。
  - **主表示 `last_layer_128`**（严格满足 $d \le 128$）：$h(G) = [\operatorname{mean}(\text{layer1}), \operatorname{max}(\text{layer1})] \in \mathbb{R}^{128}$。
  - **副敏感性表示 `full_prehead_256`**：$h_{\text{full}}(G) = [\operatorname{mean}(\text{layer0}), \operatorname{max}(\text{layer0}), \operatorname{mean}(\text{layer1}), \operatorname{max}(\text{layer1})] \in \mathbb{R}^{256}$（验证 `model.head(h_full)` 与 `model(graphs)` 完全一致）。
- 仅在 $\mathcal{S}$ 上以 float64 计算每维均值 $\mu_{S,k}$ 和总体标准差 $\sigma_{S,k}$（`ddof=0`）；剔除 $\sigma_{S,k} < 10^{-8}$ 的常量维度，其余维度做 $z_k(G) = (h_k(G) - \mu_{S,k}) / \sigma_{S,k}$。同一 $(\mu_S, \sigma_S, \text{kept\_mask})$ 应用于 $\mathcal{C}_S, A, H$，严禁使用目标统计量。
- 最终残差分类器（无偏置）：
  $$s_\theta(G) = s_0(G) + \theta^\top z(G), \qquad p_\theta(G) = \sigma(s_\theta(G)), \qquad \theta \in \mathbb{R}^{d_{\text{eff}}},\ d_{\text{eff}} \le 128.$$

### 3.4 共享 2 层带边属性 WL 局部结构特征 $\phi(G)$（§5.1–§5.2）
- 仅使用 $\mathcal{S} \cup \mathcal{T}$ 的原始无标签图结构（**绝不加载 $H$，绝不读取任何标签**）：
  - 通过 `cela.data._raw_graphs` 读取原始离散节点属性 $X_v$（Mutagenicity 原始 14 种原子类型，**不得使用 Top-4+OTHER 粗类型**）与原始离散边属性 $B_{vu}$（3 种键类型），边集合为无向简单边。
- 跨域共享确定性 WL 颜色编号：
  - $\ell = 0$：$c_v^{(0)} = X_v$；
  - $\ell = 1, 2$：$c_v^{(\ell)} = \operatorname{ID}\big(c_v^{(\ell-1)}, \text{sorted tuple of } (B_{vu}, c_u^{(\ell-1)}) \text{ for } u \in \mathcal{N}(v)\big)$；
  - 所有出现的颜色按元组字典序确定性分配全局整数 ID（与输入图顺序无关）；
  - **源中未出现、仅在目标中出现的 WL 颜色必须保留独立坐标**（源特征该坐标为 0），严禁合并为 `OTHER` 或删除。
- 平方根频率归一化与三层等权拼接：
  $$\phi_\ell(G)_k = \sqrt{\frac{n_{\ell,k}(G)}{|V(G)|}}\quad (\ell=0,1,2), \qquad \phi(G) = \frac{1}{\sqrt{3}}[\phi_0(G) \Vert \phi_1(G) \Vert \phi_2(G)].$$
  以稀疏 float64 矩阵存储，保证每张非空图 $\|\phi(G)\|_2 = 1$。
- 图级平方距离：$\delta^2(G, G') = \max\big(0.0, \|\phi(G)\|_2^2 + \|\phi(G')\|_2^2 - 2\langle \phi(G), \phi(G')\rangle\big)$（float64，微小负值截断为 0）。

### 3.5 域内局部图对构造 $\mathcal{P}_S, \mathcal{P}_T$（§5.3）
- 在 $\mathcal{S}$ 内部、$\mathcal{T}$ 内部各自独立构造：
  - 若域图数 $N < 2$，图对集为空；
  - 否则对每张图找 $k = \min(8, N - 1)$ 个最近邻（按 $\delta^2$ 升序，距离精确相等时按整数图 ID 升序破平，排除自身）；
  - 有向近邻取并集并去重，规范为无向有序对 `(u, v)`（按域内索引 `u < v`），按 `(gid_u, gid_v)` 升序排序；
  - 不读取标签、不按 GINE/WL 分歧筛选；
  - 若无向图对数 $> 4096$，用由 `(track, split, case, domain_role)` 确定的 SHA-256 派生固定种子无放回均匀抽取 4,096 对，训练过程不再重采样。
- **结构不变性缓存**：在主轨 Track B 的同一 `(B, split, case)` 下，$\mathcal{S}$ 和 $\mathcal{T}$ 在五个种子 `3405–3409` 之间完全相同，因此 $\phi, \mathcal{P}_S, \mathcal{P}_T, \tau^2, w_e$ 仅需计算一次并在五种子间共享（实现中需断言五种子的 $\mathcal{S}, \mathcal{T}$ ID 列表完全一致）；副轨 Track A 因 S2 `train`/`val` 按种子划分，按 `(A, split, case, seed)` 独立构建几何与权重。

### 3.6 源带宽 $\tau^2$ 与目标相似度衰减权重 $w_e$（§6.1–§6.4）
- 端点等价无序图对平方距离（float64，负值截断为 0）：
  $$D^2(e, t) = \frac{1}{2}\min\big\{\delta^2(G_i^s, G_a^t) + \delta^2(G_j^s, G_b^t),\; \delta^2(G_i^s, G_b^t) + \delta^2(G_j^s, G_a^t)\big\}.$$
- 源带宽 $\tau^2$（仅从 $\mathcal{P}_S$ 确定）：
  - 对每个 $e \in \mathcal{P}_S$，计算到所有其他 $e' \in \mathcal{P}_S \setminus \{e\}$ 的 $D^2(e, e')$（分块计算以控制内存）；
  - 剔除 $\le 10^{-12}$ 的数值零距离，从剩余正距离中按图对索引计数取第 8 小值（不足 8 个时取最大正距离）作为 $b_e$；
  - $\tau^2 = \operatorname{median}_{e:\, b_e \text{ 存在}} b_e$；若无任何正邻距，则置比较损失为零并返回 $\theta_S$。
- 稳定权重计算（分块遍历 $t \in \mathcal{P}_T$，float64）：
  $$\ell_{et} = -\frac{D^2(e,t)}{2\tau^2}, \qquad A_{et} = \operatorname{softmax}_e(\ell_{et}), \qquad q_t = \exp(\max_e \ell_{et}), \qquad w_e = \frac{1}{|\mathcal{P}_T|}\sum_{t\in\mathcal{P}_T} q_t A_{et}.$$
- **严禁将 $w_e$ 重新归一化到和为 1**；验证 $\sum_e w_e = \bar{q} \le 1$（误差 $< 10^{-12}$）。

### 3.7 两步训练与数值优化（§7.1–§7.4, §8.2）
- 源分类主损失：$\mathcal{L}_{\mathrm{cls}}(\theta) = \frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}} \operatorname{BCEWithLogits}(s_\theta(G_i^s), y_i^s)$。
- 目标加权源比较损失：
  $$\mathcal{L}_{\mathrm{pair}}(\theta) = \sum_{e=(i,j)\in\mathcal{P}_S} w_e \Big[\big(p_\theta(G_i^s)-p_\theta(G_j^s)\big) - \big(y_i^s-y_j^s\big)\Big]^2.$$
- **第一步（仅源监督与 $\rho$ 选择）**：
  - 对每个 $\rho \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$，从 $\theta = 0$ 出发最小化 $\mathcal{L}_{\mathrm{cls}}(\theta) + \frac{\rho}{2}\|\theta\|_2^2$；
  - 按源校准折 $\mathcal{C}_S$ 的交叉熵最小选择 $\rho^\star$（若完全相等，优先选更大的 $\rho$）；记对应解为 $\theta_S$。
- **第二步（带辅助项训练）**：
  - 从 $\theta_S$ 初始化，共享 $\rho^\star$，主版本固定 $\lambda = 1.0$，最小化 $\mathcal{L}_{\mathrm{cls}}(\theta) + \lambda \mathcal{L}_{\text{aux}}(\theta) + \frac{\rho^\star}{2}\|\theta\|_2^2$。
- **优化器配置（全量 float64 解析梯度）**：
  - 采用全批量 L-BFGS + strong-Wolfe 线搜索（如 `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True, options={"maxiter": 100, "gtol": 1e-6, "ftol": 0.0})` 或带 exact strong-Wolfe 的 L-BFGS，须在单测中验证精确解析梯度与有限差分误差 $< 10^{-7}$ 及 strong-Wolfe 收敛条件）；
  - 最大外层迭代 100 次，梯度无穷范数 $\|\nabla\|_\infty < 10^{-6}$ 停止；
  - 对每个单元、每个方法均记录 `converged`, `nit`, `nfev`, `grad_inf_norm`, `obj_start`, `obj_end`, `aux_start`, `aux_end`。

### 3.8 推断规则（§8.3）
- 连续分数：$s_{\theta^\star}(G) = \alpha[r_0(G) - t_0] + {\theta^\star}^\top z(G)$，$p_{\theta^\star}(G) = \sigma(s_{\theta^\star}(G))$。
- 自然分类：
  $$\widehat{y}(G) = \begin{cases} 1, & s_{\theta^\star}(G) > 0, \\ 0, & s_{\theta^\star}(G) < 0, \\ b_0(G), & s_{\theta^\star}(G) = 0 \text{（仅精确数值相等）}. \end{cases}$$
- 离散排序（用于等预算诊断）：按 `(-s_theta, -r0, -s_G, id)` 破平；AUROC 直接使用连续分数 $s_{\theta^\star}$（同分自然计半，不用图 ID 破平）。

---

## 4. 全量实验矩阵：主对照 + 机制拆解 + 敏感性分析

### 4.1 主表 7 个核心方法（对应设计文档 §11.1，全在主轨 Track B 与副轨 Track A 上运行）
所有残差方法共享完全相同的冻结基模型、$R_G, R_W, t_0, b_0$、$\alpha$、$z$ 标准化统计量、$\rho^\star$、$\lambda=1$ 与优化预算：

| 方法键名 | 定义 | 检验的科学问题 |
|---|---|---|
| `gine` | 冻结 `gine_meanmax` | 强神经基线 |
| `wl` | 冻结 `wl_svm` | 强图核基线 |
| `fixed_fusion` | 固定 50/50 秩融合（$\theta = 0$，含完整同分规则） | S7 强融合起点；验证是否超过起点 |
| `source_residual` | 同残差头，仅 $\mathcal{L}_{\mathrm{cls}} + \frac{\rho^\star}{2}\|\theta\|_2^2$（$\theta = \theta_S$） | 收益是否仅来自新增 128 维线性读出？ |
| `uniform_pair` | 同残差头，同 $\mathcal{P}_S$，均匀权重 $w_e^{\text{unif}} = \bar{q} / |\mathcal{P}_S|$ | 收益是否仅来自普通源成对正则（与目标结构无关）？ |
| `endpoint_brier` | 同残差头，端点质量 $d_i^{\text{end}} = \sum_{e\ni i} w_e$ 的 Brier 辅助项 $\sum_i d_i^{\text{end}}(p_i - y_i)^2$ | 收益是否仅来自源样本曝光度重加权（无需成对残差耦合）？ |
| `target_contrast` | **主方法**：同残差头，目标结构对比权重 $w_e$ 的 $\mathcal{L}_{\mathrm{pair}}(\theta)$ | 目标结构比较与成对残差耦合是否共同提供独立收益？ |

### 4.2 机制归因附加对照（同主轨配置、同 $\rho^\star, \lambda=1$，统一盲封存后评分）
为彻底堵住审稿人质疑（§10–§11），在同一主实验流程中增加 4 个高区分度机制对照：

| 方法键名 | 定义 | 回答的审稿/机制问题 |
|---|---|---|
| `permuted_weight_pair` | 将 $\{w_e\}_{e\in\mathcal{P}_S}$ 按固定种子随机置乱后代入 $\mathcal{L}_{\mathrm{pair}}$（保持权重分布、$\bar{q}$、TV 距离与图对集合全同，仅破坏目标结构对齐） | 收益是否真的来自“与目标匹配的具体源图对”，而不是权重方差本身？ |
| `graph_kernel_brier` | 单图级 WL 核样本重加权（用源图自身第 8 正近邻中位数 $\tau_{\text{node}}^2$，算单图 $A_{ia}, q_a$ 与 $v_i$，并缩放到总质量 $\sum v_i = 2\bar{q}$ 以匹配 `endpoint_brier` 的二次项总质量），代入 $\sum_i v_i (p_i - y_i)^2$ | 收益能否被最直接的单图核密度比/KMM 风格源样本加权替代？ |
| `same_class_pair` | 仅保留 $y_i^s = y_j^s$ 的源图对项 $\sum_{e:y_i=y_j} w_e (p_i - p_j)^2$（不重归一化权重） | 贡献来自同类残差平滑，还是异类概率拉开？ |
| `diff_class_pair` | 仅保留 $y_i^s \ne y_j^s$ 的源图对项 $\sum_{e:y_i\ne y_j} w_e [(p_i - p_j) - (y_i - y_j)]^2$（不重归一化权重） | 同上，与 `same_class_pair` 构成精确加性分解（$\mathcal{L}_{\mathrm{pair}} = \mathcal{L}_{\text{same}} + \mathcal{L}_{\text{diff}}$） |

### 4.3 预登记敏感性与诊断套件（仅在 Track B 六方向 30 单元上运行，单列表格呈现，严禁反选主方法）
1. **敏感性 A — 256 维完整读出表示（`rep_256`）**：
   - 将 $h(G)$ 改为 `SourceClassifier` 头前完整 256 维 `[mean(L0), max(L0), mean(L1), max(L1)]`，运行 5 个核心方法（`fixed_fusion`, `source_residual`, `uniform_pair`, `endpoint_brier`, `target_contrast`）。
2. **敏感性 B — 全量 $A$ 参考秩重建（`full_A_ref`）**：
   - 使用 $\mathcal{R}_T = \mathcal{T} = A$（759 图）按 §4.2 规则完整重建并冻结 $R_G, R_W, t_0, b_0$，运行 5 个核心方法（128 维）。
3. **敏感性 C — 未被 GINE 梯度拟合过的源图适配（`B_unseen_source`，直接检验 §7.3 残差饱和假设）**：
   - 将 Track B 的 `cal`（260 图）按固定 SHA-256 哈希分层/确定性拆分为 `cal_fit`（156 图，60%）与 `cal_val`（104 图，40%）；
   - 令 $\mathcal{S}_{\text{unseen}} = \text{val}(156) \cup \text{cal\_fit}(156)$（312 张 GINE 从未反向传播拟合过的源图），$\mathcal{C}_{S,\text{unseen}} = \text{cal\_val}(104)$；
   - 严格只用源标签，不碰 $H$，运行 5 个核心方法（128 维），并对比源残差均值 $|\varepsilon_i|$ 与目标效果变化。
4. **敏感性 D — 辅助损失强度扫描（`lambda_sweep`，描述性诊断）**：
   - 在 Track B 主配置上同步记录 $\lambda \in \{0.25, 1.0, 4.0, 10.0\}$ 下 `uniform_pair`, `endpoint_brier`, `target_contrast` 的表现，用于判断当 $\bar{q}$ 较小时是否属于有效步长偏弱问题。

---

## 5. 评价指标、配对统计区间与机制诊断清单

### 5.1 评价指标（评价集 $H$）
- **主指标（§11.4）**：`natural_acc`（自然 Accuracy）、`natural_ba`（Balanced Accuracy）、`auc`（AUROC）。
- **辅助与排序诊断指标**：`equal_acc`（等 GINE 自然阳性预算 Accuracy）、`delta_tp_vs_gine`、`delta_tp_vs_mid`、`n_positive`（预测阳性数）、`brier`（Brier Score）、`nll`（交叉熵）。
- **统计不确定性（完全沿用 S7 的跨种子同步图簇配对 Bootstrap）**：
  - 按唯一图 ID 在六方向间的重叠成员模式分层，2,000 次重抽样同步覆盖所有 5 个种子和所有方法；
  - 报告 **95% 配对置信区间**（涵盖 `natural_acc`, `natural_ba`, `auc`, `equal_acc` 四项指标），重点覆盖以下配对差值：
    - `target_contrast - fixed_fusion`
    - `target_contrast - source_residual`
    - `target_contrast - uniform_pair`
    - `target_contrast - endpoint_brier`
    - `target_contrast - permuted_weight_pair`
    - `target_contrast - graph_kernel_brier`
    - `source_residual - fixed_fusion`
    - `uniform_pair - source_residual`
    - `endpoint_brier - source_residual`
    - `fixed_fusion - gine`、`fixed_fusion - wl`

### 5.2 必录机制诊断量（§11.4 + 深度排错）
每个 `(track, split, case, seed)` 均记录并在报告中按方向与汇总呈现：
1. **结构支持质量**：$\bar{q}$；$q_t$ 的 min / p10 / p50 / p90 / max；$q_t > 0.1$ 比例、下溢为 0 比例；源带宽 $\tau^2$；源内与跨域中位 $D^2$。
2. **WL 词表重叠**：$\ell=0,1,2$ 各层的源颜色数、目标颜色数、目标独有颜色数、目标图中落在目标独有颜色上的节点质量占比。
3. **权重集中度与类别结构**：TV 距离 $\frac{1}{2}\sum_e |w_e/\bar{q} - 1/|\mathcal{P}_S||$；有效图对数 $\text{ESS}(w) = (\sum w_e)^2 / \sum w_e^2$ 及 $\text{ESS}/|\mathcal{P}_S|$；Top-10% 图对权重占比；源图对异类比例 vs 加权异类比例 $\sum_{y_i\ne y_j} w_e / \bar{q}$。
4. **优化与源残差健康度**：$\alpha^\star$、选定 $\rho^\star$、有效特征维数 $d_{\text{eff}}$、源训练集平均残差 $|\varepsilon_i|$（$\theta=0$ 与 $\theta_S$ 处）、$\mathcal{L}_{\mathrm{pair}}(\theta_S)$ 与 $\mathcal{L}_{\mathrm{pair}}(\theta^\star)$、$\|\theta_S\|_2$、$\|\theta^\star\|_2$、$\|\theta^\star - \theta_S\|_2$、L-BFGS 收敛状态与最大梯度无穷范数。
5. **预测翻转审计（解封评分后）**：相对 `fixed_fusion` 与相对 `source_residual` 发生自然预测翻转的图数、其中纠正数（错→对）、误改数（对→错）、净纠正数。

### 5.3 自动映射至设计文档 §11.5 的研究判定表
报告末尾必须基于 Track B 六方向汇总指标及 95% 配对区间，逐条对照设计文档 §11.5 的六条判据给出客观、克制的结论（绝不夸大、绝不把开发评价说成独立外部测试）。

---

## 6. 工程与信息边界硬约束（强制审查项）

1. **目录自包含**：所有新增代码、配置、测试、报告和运行产物必须全部位于 `experiments/s8_Mutagenicity目标结构对比引导的源监督残差适配_20261204/` 内，**禁止修改任何已有仓库代码或 S2/S3/S7 文件**。
2. **严格标签门禁与先封存后评分**：
   - 继承 S7 的 `access.py` 字节级标签读取与 H-veto 机制：任何适配、选参、权重计算、预测生成阶段严禁访问 `read_evaluation`；
   - 先完整写出全部 70 单元（主方法 + 机制对照 + 敏感性）的无标签几何统计、适配参数、所有 $H$ 预测分数与自然判决，并生成 `manifest_frozen.json`（覆盖全部代码、配置、测试日志、输入校验摘要与预测文件的 SHA-256）；
   - 仅在 `manifest_frozen.json` 完整核验通过后，才允许调用 `read_evaluation` 解码评价标签、计算指标/区间/翻转审计、生成 `results_summary.json`、`results_aggregate.json`（不含逐图预测，便于入库归档）和 `REPORT.md`。
3. **双环境与单线程确定性**：
   - 复用 `/home/hxchen/anaconda3/envs/bfn4jet/bin/python` 提取冻结 GINE 嵌入与校验模型（PyTorch + PyG）；
   - 复用 `/home/hxchen/anaconda3/bin/python`（或统一用 `bfn4jet` 若其含 `scipy/sklearn/pytest`——实现前先核实环境包，保持与 S7 一致的无字节码 `-B` 和单线程 BLAS 环境变量 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`）。
4. **独立复核入口**：
   - `bash run.sh all --jobs 4` 执行全流程：`pytest` 单元与合成端到端测试 → 冻结嵌入与 S7 资产核验 → 几何匹配与全量适配 → 全局封存 → 解封评分与报告生成 → 自检；
   - `bash run.sh verify` 在独立进程重新校验 `manifest_frozen.json`、S7 基线逐图回放一致性、`results_summary.json`、`results_aggregate.json` 和 `REPORT.md` 的完全一致。
5. **`.gitignore` 规范**：
   - 参照 S7，添加实验目录内 `.gitignore`，将大体积逐图产物/缓存目录（`results/`、`results_summary.json`）留在本地，保留代码、配置、测试、`unit_tests.log`、`manifest_frozen.json`、`results_aggregate.json`、`EXPERIMENT_DESIGN.md`、`README.md` 和 `REPORT.md` 便于后续干净推送 GitHub。

---

## 7. 必须通过的单元测试清单（先于正式运行）

1. **WL 特征测试**：共享词表确定性（打乱输入顺序结果不变）、$\|\phi(G)\|_2 = 1$、目标独有节点/边/邻域颜色拥有独立坐标且源坐标为 0（不合并为 OTHER）、稀疏 $\delta^2$ 与稠密欧氏平方距离误差 $< 10^{-12}$、确认使用 Mutagenicity 原始离散原子/键属性而非 Top-4+OTHER。
2. **图对与距离等价测试**：$k$-NN 排除自身、距离同分按整数 ID 升序破平、无向去重、上限 4,096 确定性抽样；端点交换不变性；中点-差分距离公式与无序端点最小匹配公式误差 $< 10^{-12}$。
3. **带宽与权重测试**：$\tau^2$ 剔除 $\le 10^{-12}$ 后取第 8 正近邻中位数；不足 8 个正近邻时取最大正距离；全部特征相同时安全回退返回 $\theta_S$；$\sum_e w_e = \bar{q} \le 1$；目标远离源支持时 $\bar{q}$ 平滑衰减趋零（不被重归一化放大）；分块稳定 log-sum-exp 实现与稠密公式一致且极端大距离不下溢除零。
4. **损失、代数恒等式与解析梯度测试**：
   - $\mathcal{L}_{\mathrm{pair}} = \sum w_{ij}(\varepsilon_i - \varepsilon_j)^2 = \sum_i d_i^{\text{end}}\varepsilon_i^2 - 2\sum w_{ij}\varepsilon_i\varepsilon_j$（误差 $< 10^{-12}$）；
   - $\mathcal{L}_{\mathrm{pair}} = \mathcal{L}_{\text{same}} + \mathcal{L}_{\text{diff}}$（误差 $< 10^{-12}$）；
   - `uniform_pair` 总质量精确等于 $\bar{q}$，`endpoint_brier` 总质量精确等于 $2\bar{q}$；
   - $\alpha$ 目标、$\mathcal{L}_{\mathrm{cls}}$、$\mathcal{L}_{\mathrm{pair}}$、$\mathcal{L}_{\mathrm{end}}$ 的解析梯度与中心有限差分误差 $< 10^{-7}$。
5. **初始化与边界同分保真测试**：
   - $\theta = 0$ 时连续排序与自然分类（含精确落在边界 $s_0 = 0$ 的图、全正 $t_0=-1$、全负 $t_0=2$）与 S7 `ranking.predict` 100% 逐图一致；
   - 正尺度 $\alpha > 0$ 保持精确排序不变；
   - `z` 标准化仅用源统计量，剔除 $\sigma < 10^{-8}$ 维度，修改目标特征不影响 `z` 参数。
6. **标签门禁与封存防篡改测试**：
   - 未封存时调用 `read_evaluation` 必须抛 `PermissionError`；
   - 封存后修改任意预测或脚本，独立 `verify_seal` 必须失败。
7. **合成数据端到端冒烟测试**：
   - 构造小型合成带属性图集，在临时目录完整跑通“嵌入 → WL → 图对 → 权重 → 主方法及全部对照 → 封存 → 评分 → 报告 → 验真”，验证所有输出结构和口径正确。
