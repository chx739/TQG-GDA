# GraphCPF-v2 预注册实验设计

> 本文档为 `experiments/GraphCPF-v2/` 的预注册实验协议，严格遵循方法设计文档 [`docs/GraphCPF_v2_Design_CN.md`](docs/GraphCPF_v2_Design_CN.md)、仓库 [`docs/experiment_sop.md`](../../../docs/experiment_sop.md) 以及本轮对照体系（$A_0 / A_\mu / B_{\mathrm{var}} / B_2 / C_2 / B_{\mathrm{no\text{-}edge}}$）的严格对齐要求。所有超参、对照、指标、隔离边界与验收条件在正式运行前锁定。

---

## 1. 研究目标与核心问题

本实验在 **Mutagenicity Edge Shift** 四域图级域适配基准（12 个有向迁移任务 $\times$ 3 个随机种子 = 36 个迁移单元，目标标签预算 `K=0`）上，首轮验证 **GraphCPF v2（由条件组合构造图级关系表示）**，重点回答四个定量问题：

1. **真实目标输入是否带来额外收益（主判据）**：
   $$\Delta_{\mathrm{target}} = \operatorname{Score}(C_2) - \operatorname{Score}(B_2)$$
2. **条件关系读出是否超过强源 Mean 底座与普通二阶方差读出**：
   $$\Delta_{\mathrm{overall},\mu} = \operatorname{Score}(C_2) - \operatorname{Score}(A_\mu), \qquad \Delta_{\mathrm{cond\text{-}vs\text{-}var}} = \operatorname{Score}(B_2) - \operatorname{Score}(B_{\mathrm{var}})$$
3. **第一层原语路由与真实边消息是否提供超出纯 $x_v^-$ 预测器的结构净收益**：
   $$\Delta_{\mathrm{edge}} = \operatorname{Score}(B_2) - \operatorname{Score}(B_{\mathrm{no\text{-}edge}})$$
4. **相对历史 MeanMax 底座的完整变化（明确剥离源读出改善 $A_\mu - A_0$）**：
   $$\Delta_{\mathrm{overall},0} = \operatorname{Score}(C_2) - \operatorname{Score}(A_0)$$

---

## 2. 数据集、资产锚点与外部社区标尺

- **数据集**：Mutagenicity Edge Shift（无向简单图、14 类离散节点属性、3 类离散边属性、2 分类图标签；`graph_count = 4337`）。
- **四域划分**：固定域索引 `data/idx_Mutagenicity_{0,1,2,3}.npy`，覆盖全部 12 个有向任务（`M0->M1` … `M3->M2`），其中：
  - `upscale`：源域编号 $>$ 目标域编号（6 个方向）；
  - `downscale`：源域编号 $<$ 目标域编号（6 个方向）；
  - 4 个预注册代表方向（用于无边路由对照的首轮检验）：`M3->M0`、`M3->M1`、`M1->M0`、`M0->M3`。
- **无标签资产 SHA-256 锚点**（运行前由代码强制核验，不打开原始图标签文件）：
  - `data/idx_Mutagenicity_0.npy`: `3851c87429bccf05241cefe1599350f0e39fa9903b35966915f6388a2dc764c9`
  - `data/idx_Mutagenicity_1.npy`: `4539b47175179d94a03ac03b3499e5f259150585cce8715ca690f2f61ae8806b`
  - `data/idx_Mutagenicity_2.npy`: `0cc8c27db27cd8133de90591e37f2b152460182858c65c8f66c3b1e351b3c15b`
  - `data/idx_Mutagenicity_3.npy`: `dd20a9dbbcd7d083a37cf8ecf25e1313bdca88b5b24e58236841d2ae83809d48`
  - `Mutagenicity_A.txt`: `ae85e22b4b898ebd819d2ed3adc8f06a7bf1cda746b333086472d19b36711145`
  - `Mutagenicity_edge_labels.txt`: `bf8e783386ac22e6033bbce56d765c0a4336649bd590a6f1e467b27b549f2114`
  - `Mutagenicity_graph_indicator.txt`: `88b2d83ff10fad75b3280654061e965976f74e75620058c371ed23567236b4bc`
  - `Mutagenicity_node_labels.txt`: `b429ec418c831d02dc3088b2fe08d11214627850d2bbdacfa9797c0510e70ae7`
- **复用源检查点锚点**（只读加载，严禁修改 `experiments/GraphCPF-v1/` 与 `experiments/GraphCPF-v1-diag/` 下任何文件）：
  - 直接复用 `experiments/GraphCPF-v1/results/blind/` 中 12 个已封存的两层 GINE 源检查点（`seeds = [0, 1, 2]` $\times$ `sources = [M0, M1, M2, M3]`）；
  - 启动前必须校验其 SHA-256 与 `experiments/GraphCPF-v1/reports/blind_manifest.json`（`BLIND FREEZE 94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`）逐项一致。
- **外部社区标尺**：DisRFM Table 22（见 `docs/disrfm_baseline.md` 及论文 v2 PDF 第 42 页），Mutagenicity Edge Shift 12 方向等权宏 ACC：`DisRFM-E 72.9167%`、`DisRFM-H 74.3167%`、`DisRFM-S 74.6833%`（明确标注为非同主干的公开均值参照）。

---

## 3. 模型与算法规格（严格对齐 `GraphCPF_v2_Design_CN.md` §3）

### 3.1 冻结源 GINE 与源 Mean 头 $A_\mu$（§3.2）

- **冻结主干**：复用 12 个两层 GINE 源检查点（$d = 64$，逐节点 `LayerNorm`，$\epsilon = 0$），全部参数与运行统计冻结并设为 `eval()`。原始 MeanMax 分类头及其封存结果保留为历史基线 $A_0$。
- **源 Mean 头 $A_\mu$**：在原始、未标准化的完整节点表示 $h_v^0$ 上计算 $\mu_G^h = \frac{1}{n_G}\sum_{v\in V} h_v^0$，仅用全部源标签拟合固定正则的 logistic regression（`C = 1`，自由截距，L-BFGS，最多 1000 步；或直接复用 D3c 对应权重）：
  $$(w_0, b_0) = \arg\min_{w, b} \sum_{(G, y)\in \mathcal{S}} \operatorname{BCEWithLogits}(w^\top \mu_G^h + b, y) + \frac{1}{2}\|w\|_2^2.$$
  拟合后冻结 $(w_0, b_0)$，记 $m_\mu(G) = w_0^\top \mu_G^h + b_0$。**禁止**改用标准化特征重新拟合；验收时须与 `GraphCPF-v1-diag` D3c 的 `mean` 探针结果逐单元对齐（误差 $< 10^{-6}$）。

### 3.2 确定性单中心遮蔽上下文与双层固定坐标（§3.3 & §3.4）

- **冻结 GINE 实际映射**：每层聚合后映射 $T_\ell = \operatorname{ReLU}\circ\operatorname{LayerNorm}\circ\operatorname{Linear}\circ\operatorname{ReLU}\circ\operatorname{Linear}$，消息 $\operatorname{msg}(r, \beta) = \operatorname{ReLU}(r + \beta)$；使用真实无向边双向展开 $\vec E$（不含 self-loop）。
- **图均衡源遮蔽值**：$\bar{r}_S = \frac{1}{N_S}\sum_{G\in\mathcal{S}}\frac{1}{n_G}\sum_{v\in V_G} r_v$。
- **精确单中心条件状态**：先计算完整第一层预激活聚合 $a_u = r_u + \sum_{w\in\mathcal{N}(u)} \operatorname{msg}(r_w, \beta_{wu})$；对每个有边中心 $v \in V_G^+ = \{v : d_v > 0\}$ 及其邻居 $u \in \mathcal{N}(v)$，在预激活聚合上做替换并完整经过 $T_1, T_2$：
  $$h_{v\mid -v}^{(1)} = T_1(a_v - r_v + \bar{r}_S), \qquad h_{u\mid -v}^{(1)} = T_1\!\left(a_u - \operatorname{msg}(r_v, \beta_{vu}) + \operatorname{msg}(\bar{r}_S, \beta_{vu})\right),$$
  $$h_v^- = T_2\!\left(h_{v\mid -v}^{(1)} + \sum_{u\in\mathcal{N}(v)} \operatorname{msg}(h_{u\mid -v}^{(1)}, \beta_{uv})\right).$$
  **严禁**在 $T_1$ 输出后直接相减，**严禁**将全图所有节点同时替换为 $\bar{r}_S$。
- **第二层完整坐标（$\mu_2, \sigma_2$）**：在源完整第二层表示 $h_v^0$ 上按图均衡计算（$\sigma_2$ 下限 $10^{-6}$），同步标准化 $x_v = (h_v^0 - \mu_2)/\sigma_2$ 与 $x_v^- = (h_v^- - \mu_2)/\sigma_2$。
- **第一层条件坐标（$\mu_1, \sigma_1, P, \tau$）**：在源有边图第一层条件分布 $\nu_S$（每图中心状态权重 $\frac{1}{2n_G^+}$、有向边状态权重 $\frac{1}{2|\vec E_G|}$，图间等权）上计算 $\mu_1, \sigma_1$，记 $\xi_{u\mid -v} = (h_{u\mid -v}^{(1)} - \mu_1)/\sigma_1$；在标准化后的 $\nu_S$ 上以图均衡权重拟合固定 K-means++ 原语字典 $P \in \mathbb{R}^{K\times d}$（默认 $K = 32$，最多 50 次 Lloyd 迭代），构造 top-2 稀疏原语代码 $q_{u\mid -v}, q_{v\mid -v}$，温度 $\tau$ 取第二近与最近距离差的加权中位数（下限 $10^{-3}$）。
- **缓存**：一次性为全部源图与目标图预计算并缓存 $x_v, x_v^-, \xi_{v\mid -v}, \xi_{u\mid -v}$、top-2 原语索引与权重、边属性及节点分组，训练期间不再重跑冻结 GINE。

### 3.3 原语路由连续消息、条件预测器与图级关系读出（§3.5–§3.8）

- **真实边条件消息（默认无 wedge）**：
  - $A_p = \operatorname{sigmoid}(U), B_p = \operatorname{sigmoid}(V_p) \in (0,1)^{K\times R}$（$R = 32$）；
  - $g_{uv} = \operatorname{sigmoid}(\chi(B_{uv})) \in (0,1)^R$（保留全部离散边属性列）；
  - $z_{u\mid -v} = W_{\mathrm{val}}\xi_{u\mid -v}$（$W_{\mathrm{val}} \in \mathbb{R}^{R\times d}$ 无偏置）；
  - $m_{u\to v} = (q_{u\mid -v}^\top A_p) \odot g_{uv} \odot z_{u\mid -v}$，$e_v = (q_{v\mid -v}^\top B_p) \odot \frac{1}{d_v}\sum_{u\in\mathcal{N}(v)} m_{u\to v}$。
- **条件预测器**：$\delta_v = W_2 \operatorname{GELU}(W_1[x_v^-; e_v])$（无偏置 $(d+R)\to d\to d$，$W_2 = 0$ 初始化），输出 $\widehat x_v = x_v^- + \delta_v$。**严禁**将 $x_v$ 或 $h_v^0$ 输入预测器，也不计算 $x_v + \delta_v$。
- **图级条件关系读出**：对 $V_G^+$ 计算图内中心化对角交叉共变：
  $$r_\psi(G) = \frac{1}{n_G^+}\sum_{v\in V_G^+} (x_v - \bar{x}_G^+) \odot (\widehat x_v - \overline{\widehat x}_G^+),$$
  若 $n_G^+ < 2$ 则定义 $r_\psi(G) = 0$（原 Mean 路径 $m_\mu(G)$ 仍对全部节点计算）。最终二分类 logit：
  $$m_{\psi, w_R}(G) = m_\mu(G) + w_R^\top r_\psi(G),$$
  其中 $w_R \in \mathbb{R}^d$ **全零初始化**，无新增截距，保证初始化时精确等于 $A_\mu$。
- **总目标与优化器**：
  $$\mathcal{L} = \mathcal{L}_{\mathrm{cls}}^S + \lambda \mathcal{L}_{\mathrm{cond}}^{S, T}, \qquad \mathcal{L}_{\mathrm{cond}}(G) = \frac{1}{n_G^+ d}\sum_{v\in V_G^+} \|\widehat x_v - \operatorname{sg}(x_v)\|_2^2,$$
  每图先平均、再在域内按图平均、源目标 $\frac{1}{2} + \frac{1}{2}$ 等权。固定 $\lambda = 0.5$，`AdamW(lr = 1e-3, weight_decay = 1e-4)`，固定 **100 epochs**，余弦退火至 `1e-5`，每域有效 `batch_size = 64`，使用末轮参数。

---

## 4. 本轮对照体系与严格对齐协议

本轮实验固定六组模型，其中主实验全 36 单元运行 $A_0, A_\mu, B_{\mathrm{var}}, B_2, C_2$，4 代表方向（12 单元）同步运行 $B_{\mathrm{no\text{-}edge}}$（并按门控决定是否补跑 $C_{\mathrm{no\text{-}edge}}$）：

| 组别 | 定义 | 训练数据 | 运行范围 |
| --- | --- | --- | --- |
| **$A_0$** | 历史冻结 GINE + 原 MeanMax 头 | 仅源（只读引用 v1 封存） | 全 36 单元 |
| **$A_\mu$** | 同一冻结 GINE + 源 Mean 线性头 | 仅源 | 全 36 单元 |
| **$B_{\mathrm{var}}$** | 固定 $\widehat x_v \equiv x_v$，仅源拟合相同关系权重 $w_R$（冻结 $A_\mu$） | 仅源 | 全 36 单元 |
| **$B_2$** | v2 完整结构；源 CE + 两路条件预测损失均用源图 | 仅源 | 全 36 单元 |
| **$C_2$** | v2 完整结构；源 CE + 第一路源条件预测 + 第二路目标条件预测 | 源 + 无标签目标 | 全 36 单元 |
| **$B_{\mathrm{no\text{-}edge}}$（及按需 $C_{\mathrm{no\text{-}edge}}$）** | 令 $e_v \equiv 0$，改用等参数量无偏置两层 MLP $W_2^{\mathrm{ne}}\operatorname{GELU}(W_1^{\mathrm{ne}} x_v^-)$（隐藏宽度 `112`，精确对齐不含 $\chi$ 的 `14,336` 参数，$W_2^{\mathrm{ne}} = 0$ 初始化） | $B_{\mathrm{no\text{-}edge}}$ 仅源；$C_{\mathrm{no\text{-}edge}}$ 源 + 目标 | 4 代表方向 $\times$ 3 种子（12 单元）；仅当 $C_2 - B_2$ 出现明确正向增益时配对补跑 $C_{\mathrm{no\text{-}edge}}$ |

### 配对对齐实现规则（$B_2$ vs. $C_2$）

在每个迁移单元 `(seed, source, target)` 中，$B_2$ 与 $C_2$ 必须逐项对齐：

1. **完全相同的起点**：共用同一冻结源检查点、同一冻结 $A_\mu$、同一源统计 $(\bar{r}_S, \mu_1, \sigma_1, \mu_2, \sigma_2)$、同一第一层词典 $(P, \tau)$ 及完全相同的初始参数 $(\psi_0, w_{R,0}=0)$。
2. **完全相同的优化步数与源端更新**：
   - 在 $C_2$ 中，每个 epoch 内将源图与目标图分别随机打乱并分批（`batch_size = 64`），步数为 $S_{\mathrm{epoch}} = \max(\lceil N_S / 64 \rceil, \lceil N_T / 64 \rceil)$，较短一侧按 epoch 内新打乱顺序循环；第 $t$ 步得到源批次 $B_S^{(t)}$（含 $n_S^{(t)}$ 张图）与目标批次 $B_T^{(t)}$（含 $n_T^{(t)}$ 张图）。
   - 在 $B_2$ 中，执行**完全相同的总步数** $100 \times S_{\mathrm{epoch}}$ 与相同的余弦学习率表：第 $t$ 步使用与 $C_2$ **完全相同的源分类/第一路条件批次** $B_S^{(t)}$，同时将 $C_2$ 中的目标批次 $B_T^{(t)}$ **替换为等量（恰好 $n_T^{(t)}$ 张）的独立采样源图批次** $B_{S'}^{(t)}$，计算第二路源条件损失 $\mathcal{L}_{\mathrm{cond}}(B_{S'}^{(t)})$，再与第一路按同样 $\frac{1}{2} + \frac{1}{2}$ 等权合并、乘以相同的 $\lambda = 0.5$。
3. **$B_{\mathrm{var}}$ 与 $B_{\mathrm{no\text{-}edge}}$ 对齐**：使用与 $B_2$ 相同的源分类批次序列、总步数、优化器与余弦学习率表。

---

## 5. 操作系统级零泄漏隔离、双阶段封存与单测门禁

### 5.1 零泄漏与双阶段封存（遵循 `docs/experiment_sop.md`）

1. **源标签分片**：`prepare-source --source s` 在独立进程中仅按 `idx_Mutagenicity_s.npy` 读取对应源域标签，写入 `results/source_labels/Ms.json`（权限 `0600`）。
2. **Linux Landlock 白名单**：
   - `blind` 盲协调进程禁止读取原始 `Mutagenicity_graph_labels.txt` 及全部 `source_labels/M*.json`；
   - 每个 `blind-source` 子进程禁止读取原始图标签及其他源分片，仅允许读取本源分片、只读 v1 源检查点与本源暂存目录；
   - 同目录原子写（禁止跨目录 `replace()` 触发 Linux 6.2 Landlock `EXDEV`）。
3. **双阶段封存与独立复算**：
   - 盲阶段对全部 36 单元产出 $A_\mu, B_{\mathrm{var}}, B_2, C_2$（及 12 单元 $B_{\mathrm{no\text{-}edge}}$）的完整目标域预测 logits 及三组无标签诊断，封存至 `results/blind/` 并发布 `reports/blind_manifest.json`，输出 `BLIND FREEZE <sha256>`；
   - 独立 `score --blind-sha256 <sha256>` 核验全部代码、配置、资产锚点、v1 源检查点与预测张量哈希后，按单元读取目标标签评分，输出 `reports/results_aggregate.json`、`reports/diagnostic_summary.json` 与 `reports/REPORT.md`；
   - 独立 `verify --blind-sha256 <sha256>` 从头重新评分并逐字节比对产物，输出 `INDEPENDENT VERIFY <sha256> units=36 rescored=True`。

### 5.2 必选单元测试门禁（`tests/test_graphcpf_v2.py`，全部通过方可开跑）

1. **快速单中心公式 vs. 暴力逐中心重跑等价性**：在含孤立节点、度为 1、环结构及多列离散边属性的合成图与真实 Mutagenicity 子集上，验证 §3.2 快速预计算与“逐节点替换 $r_v \to \bar{r}_S$ 后完整重跑冻结两层 GINE”得到的 $h_{v\mid -v}^{(1)}, h_{u\mid -v}^{(1)}, h_v^-$ 最大绝对误差 $< 10^{-5}$。
2. **零中心信息泄漏**：大幅随机扰动任意有边节点 $v$ 的原始输入 $r_v$（其余节点与边属性不变），断言 $h_{v\mid -v}^{(1)}$、所有邻居 $h_{u\mid -v}^{(1)}$、$x_v^-$、$e_v$ 及 $\widehat x_v$ 变化量 $< 10^{-6}$。
3. **零初始化与边界条件**：
   - 初始化时 $B_2, C_2, B_{\mathrm{var}}, B_{\mathrm{no\text{-}edge}}$ 输出与 $A_\mu$ 最大绝对误差 $< 10^{-6}$；
   - 单节点图、全图无边、仅 1 个有边节点时 $r_\psi(G) = 0$ 且无 NaN/Inf；
   - 常量预测 $\widehat x_v \equiv c$ 时 $r_\psi(G) = 0$；$\widehat x_v \equiv x_v$ 时 $r_\psi(G)$ 与逐节点方差公式误差 $< 10^{-6}$。
4. **参数对齐、$A_\mu$ 复现与配对一致**：
   - 断言 $B_{\mathrm{no\text{-}edge}}$ 预测器参数量严格等于 `14,336`（对齐不含 $\chi$ 的完整预测器）；
   - 断言 $A_\mu$ 与 `GraphCPF-v1-diag` D3c `mean` 探针指标误差 $< 10^{-6}$；
   - 断言配对 $B_2$ 与 $C_2$ 的初始权重、源 CE 批次序列、第一路源条件批次序列逐比特一致。
5. **只读与 Landlock 隔离校验**：验证盲跑脚本在拒绝目标标签读取权限下退出码为 0，且运行前后 `experiments/GraphCPF-v1/` 与 `experiments/GraphCPF-v1-diag/` 文件哈希零变更。

---

## 6. 评价指标、统计口径与无标签机制诊断

- **主指标**：Mutagenicity Edge Shift 全 12 方向等权宏 **ACC (%)**；同步报告 **ROC-AUC (%)** 与 **NLL (nat)**。
- **核心配对差值**（全部报告 12 方向宏平均、`upscale`/`downscale` 分层、`source_M*` 分层、单方向均值、胜／平／负计数，以及 2,000 次**源检查点聚类 bootstrap** 的 95% 置信区间）：
  - $\Delta_{\mathrm{target}} = \operatorname{Score}(C_2) - \operatorname{Score}(B_2)$；
  - $\Delta_{\mathrm{overall},\mu} = \operatorname{Score}(C_2) - \operatorname{Score}(A_\mu)$ 与 $\Delta_{\mathrm{overall},0} = \operatorname{Score}(C_2) - \operatorname{Score}(A_0)$；
  - $\Delta_{\mathrm{var}} = \operatorname{Score}(B_{\mathrm{var}}) - \operatorname{Score}(A_\mu)$ 与 $\Delta_{\mathrm{cond\text{-}vs\text{-}var}} = \operatorname{Score}(B_2) - \operatorname{Score}(B_{\mathrm{var}})$；
  - 4 代表方向上的 $\Delta_{\mathrm{edge}} = \operatorname{Score}(B_2) - \operatorname{Score}(B_{\mathrm{no\text{-}edge}})$。
- **外部标尺对照**：报告 $A_0, A_\mu, B_2, C_2$ 相对 DisRFM Table 22（`DisRFM-E`、`DisRFM-H`、`DisRFM-S`）的逐方向及 12 方向宏 ACC 差值（pp）。
- **无标签机制诊断**（盲推理封存时同步落盘至 `diagnostic_summary.json`，严格不接触目标标签）：
  1. **方差塌缩度**：对 $n_G^+ \ge 2$ 的源图与目标图，计算 $r_\psi(G)$ 与节点方差 $\frac{1}{n_G^+}\sum_{v\in V_G^+}(x_v - \bar{x}_G^+)^{\odot 2}$ 的逐图余弦相似度（均值、中位数、P10、P90），以及配对 $B_2/C_2$ 关系向量的余弦相似度与相对 L2 差。
  2. **同口径目标条件 MSE**：在全部目标有边图 $\mathcal{T}^+$ 上，用相同 $\mathcal{L}_{\mathrm{cond}}$ 口径同步记录 $A_\mu$（即 $\widehat x_v = x_v^-$）、$B_2$、$C_2$（及 $B_{\mathrm{no\text{-}edge}}$）的均值、$C_2 - B_2$ 差值（含 95% 聚类 bootstrap CI）与目标边际降幅占比。
  3. **关系权重与 margin 传递**：记录起点等价误差 $\max |m_{\psi_0, w_{R,0}}(G) - m_\mu(G)|$（须 $< 10^{-6}$）、末轮 $\|w_R\|_2$、$\cos(w_R^{B_2}, w_R^{C_2})$，以及目标图上 $|w_R^\top r_\psi(G)|$、$|m_{C_2}(G) - m_{B_2}(G)|$ 和常量源均值偏置 $w_R^\top \bar{r}_S$ 的分布统计。