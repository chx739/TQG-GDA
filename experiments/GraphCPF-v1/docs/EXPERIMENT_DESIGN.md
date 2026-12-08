# GraphCPF-v1 预注册实验设计

> 本文档为 `experiments/GraphCPF-v1/` 的预注册实验协议，严格遵循方法设计文档 [`docs/GraphCPF_v1_Design_CN_Condensed.md`](../../../docs/GraphCPF_v1_Design_CN_Condensed.md)、仓库 [`docs/experiment_sop.md`](../../../docs/experiment_sop.md) 以及本轮主实验三组对照（A / B / C）对齐要求。所有超参、对照、指标、隔离边界与验收条件在正式运行前锁定。

---

## 1. 研究目标与核心问题

本实验在 **Mutagenicity Edge Shift** 四域图级域适配基准（12 个有向迁移任务 × 3 个随机种子 = 36 个迁移单元，目标标签预算 `K=0`）上，首轮验证 **GraphCPF v1（保留出现实例的图组合适配）**，重点回答两个定量问题：

1. **真实目标输入是否带来额外收益**：
   $$\Delta_{\mathrm{target}} = \operatorname{Score}(C) - \operatorname{Score}(B)$$
2. **完整方法是否真正超过原强源起点**：
   $$\Delta_{\mathrm{overall}} = \operatorname{Score}(C) - \operatorname{Score}(A)$$

---

## 2. 数据集、资产锚点与外部社区标尺

- **数据集**：Mutagenicity Edge Shift（无向图、14 类离散节点属性、3 类离散边属性、2 分类图标签；`graph_count = 4337`）。
- **四域划分**：固定域索引 `data/idx_Mutagenicity_{0,1,2,3}.npy`，覆盖全部 12 个有向任务（`M0->M1` … `M3->M2`），其中：
  - `upscale`：源域编号 > 目标域编号（6 个方向）；
  - `downscale`：源域编号 < 目标域编号（6 个方向）。
- **无标签资产 SHA-256 锚点**（运行前由代码强制核验，不打开原始图标签文件）：
  - `data/idx_Mutagenicity_0.npy`: `3851c87429bccf05241cefe1599350f0e39fa9903b35966915f6388a2dc764c9`
  - `data/idx_Mutagenicity_1.npy`: `4539b47175179d94a03ac03b3499e5f259150585cce8715ca690f2f61ae8806b`
  - `data/idx_Mutagenicity_2.npy`: `0cc8c27db27cd8133de90591e37f2b152460182858c65c8f66c3b1e351b3c15b`
  - `data/idx_Mutagenicity_3.npy`: `dd20a9dbbcd7d083a37cf8ecf25e1313bdca88b5b24e58236841d2ae83809d48`
  - `Mutagenicity_A.txt`: `ae85e22b4b898ebd819d2ed3adc8f06a7bf1cda746b333086472d19b36711145`
  - `Mutagenicity_edge_labels.txt`: `bf8e783386ac22e6033bbce56d765c0a4336649bd590a6f1e467b27b549f2114`
  - `Mutagenicity_graph_indicator.txt`: `88b2d83ff10fad75b3280654061e965976f74e75620058c371ed23567236b4bc`
  - `Mutagenicity_node_labels.txt`: `b429ec418c831d02dc3088b2fe08d11214627850d2bbdacfa9797c0510e70ae7`
- **随机种子**：`seeds = [0, 1, 2]`；每个 `(seed, source)` 共 12 个独立源检查点，复用于该源的 3 个目标方向（共 36 个迁移单元）。
- **外部社区标尺**：DisRFM Table 22（见 `docs/disrfm_baseline.md`），Mutagenicity Edge Shift 12 方向等权宏 ACC：`DisRFM-E 72.92%`、`DisRFM-H 74.32%`、`DisRFM-S 74.68%`。

---

## 3. 模型与算法规格（严格对齐 `GraphCPF_v1_Design_CN_Condensed.md` §3）

### 3.1 模块一：源模型 $F_{\theta_0}, C_0$ 与固定源任务坐标

- **主干**：2 层 GINE，节点隐维 $d = 64$，逐节点 `LayerNorm`，图读出为 `mean+max` 拼接（$2d = 128$），线性/MLP 图分类头 $C_0$（遵循当前强源配置，输出 2 类 logits）。
- **源训练**（§3.3.1 & §3.9.1）：在**完整源域 $\mathcal{S}$** 上仅使用源分类交叉熵训练固定 **200 epochs**，AdamW（`lr = 1e-3`，`weight_decay = 1e-4`），`batch_size = 64`，不额外抽出验证集，使用末轮参数。训练后全部参数与运行统计冻结并设为 `eval()`。
  - 注意（§3.8.2）：适配阶段 $C_0$ 参数冻结（`requires_grad=False`），但前向**不能**用 `torch.no_grad()` 包住，必须允许源 CE 经 $C_0$ 对节点表示 $h'_v$ 反传以更新 $\psi$。
- **图均衡源标准化**（§3.3.2）：
  - $\mu_S = \frac{1}{N_S}\sum_{G\in\mathcal{S}}\frac{1}{|V_G|}\sum_{v\in V_G} h_v^0$
  - $\sigma_S = \max\left\{10^{-6}, \sqrt{\frac{1}{N_S}\sum_{G\in\mathcal{S}}\frac{1}{|V_G|d}\sum_{v\in V_G}\|h_v^0 - \mu_S\|_2^2}\right\}$
  - $\bar{h}_v^0 = (h_v^0 - \mu_S)/\sigma_S$；固定停止梯度，不按目标域重算。
- **固定源输入 embedding 均值**（§3.6.2）：$\bar{r}_S = \frac{1}{N_S}\sum_{G\in\mathcal{S}}\frac{1}{|V_G|}\sum_{v\in V_G} r_v$（图均衡计算）。
- **公共原语中心 $P \in \mathbb{R}^{K \times d}$**（§3.3.3 & §3.9.1）：在全部源节点 $\bar{h}_v^0$ 上以图均衡权重（每节点权重 $\frac{1}{N_S |V_G|}$）运行确定性加权 K-means++（默认 $K=32$，固定随机种子，最多 50 次 Lloyd 迭代；若唯一源表示数 $< K$ 则降为实际可用中心数）。
- **稀疏 top-2 原语编码 $q_v$ 与固定温度 $\tau$**（§3.3.4）：
  - $D_{vk} = \|\bar{h}_v - p_k\|_2^2$，距离并列按固定原语索引打破；仅保留最近两个原语 $\mathcal{K}_2(v)$ 做数值稳定 softmax（减去 $D_{v(1)}$）；若仅 1 个中心则硬分配 `[1.0]`。
  - $\tau = \max\{\operatorname{WeightedMedian}_S(D_{v(2)} - D_{v(1)}), 10^{-3}\}$。

### 3.2 模块二与模块三：真实实例组合与零初始化写回

- **真实无向边与完整边属性**（§3.4.1）：不含自环，无向边展开为双向并对同方向重复边去重；边属性门 $c_{uv} = \operatorname{sigmoid}(\chi(B_{uv})) \in (0,1)^R$（多列离散边属性各自独立 embedding 后求和；无边属性时为全 1）。
- **端点/中心因子与组合算子**（§3.4.2–3.4.4）：
  - $A_p = \operatorname{sigmoid}(U), B_p = \operatorname{sigmoid}(V) \in (0,1)^{K \times R}$，默认 $R = 32$。
  - $a_{u\to v} = (q_u^\top A_p)\odot c_{uv}$，$b_v = q_v^\top B_p$。
  - $m_v = \sum_{u\in\mathcal{N}(v)} a_{u\to v}$，$s_v = \sum_{u\in\mathcal{N}(v)} a_{u\to v}^{\odot 2}$（`float32` 及以上精度累加）。
  - 一条真实边组合：$e_v = b_v \odot m_v / d_v$（$d_v > 0$），否则 $0$。
  - 同中心二步 wedge 组合：$t_v = b_v \odot \frac{\max(m_v^{\odot 2} - s_v, 0)}{d_v(d_v - 1)}$（$d_v \ge 2$），否则 $0$（先分支再除，不先除零再乘 mask）。
- **组合残差写回**（§3.5）：
  - $\delta_v = \rho_\psi([e_v, t_v]) = W_2 \operatorname{GELU}(W_1 [e_v, t_v])$，无偏置，$W_1 \in \mathbb{R}^{d \times 2R}$ 常规初始化，$W_2 \in \mathbb{R}^{d \times d}$ **全零初始化**，保证起点精确满足 $f_\psi(G) = f_0(G)$。
  - $h'_v = h_v^0 + \sigma_S \delta_v$，经冻结 `mean+max` 读出与冻结 $C_0$ 输出 logits。

### 3.3 条件恢复辅助任务（§3.6 & §3.7）

- **输入前遮蔽**：在第一次消息传播之前，从每张图 $d_v > 0$ 的节点中均匀采样 $p = 0.15$ 的遮蔽集 $M_G$（合格节点存在时至少遮蔽 1 个，且整图至少保留 1 个未遮蔽节点；不满足条件或无实际边则跳过该图辅助项），将 $v \in M_G$ 的节点输入 embedding 替换为固定源均值 $\bar{r}_S$，保持拓扑与边属性可见，随后重跑冻结 GNN 得到 $H^M, Q^M, e^M, t^M, \delta^M$。
- **恢复目标与损失**：
  $$r_v^{\mathrm{rec}} = \operatorname{sg}\left(\frac{h_v^0 - h_v^M}{\sigma_S}\right), \qquad \mathcal{L}_{\mathrm{rec}}(G) = \frac{1}{|M_G| d}\sum_{v\in M_G}\|\delta_v^M - r_v^{\mathrm{rec}}\|_2^2.$$
- **总目标**：$\mathcal{L}(\psi) = \mathcal{L}_{\mathrm{cls}}^S + \lambda \mathcal{L}_{\mathrm{rec}}$，默认 $\lambda = 0.1$，AdamW（`lr = 1e-3`，`weight_decay = 1e-4`），固定 **100 epochs**，余弦退火至 `1e-5`，使用末轮参数。每域批次大小 `64`。

---

## 4. 本轮主实验三组对照（A / B / C）严格对齐协议

本轮主实验严格保留三项：

| 版本 | 训练方式 | 回答的问题 |
| --- | --- | --- |
| **A：原强源模型** | 冻结源 GNN $F_{\theta_0}$ 与源头 $C_0$ 直接预测 | 完整方法是否超过原始性能起点？ |
| **B：仅源数据训练的 V1** | 同一组合架构 $\psi$，源 CE + 仅源图恢复 | 新增组合设计及源恢复本身带来多少收益？ |
| **C：完整 V1** | 同一组合架构 $\psi$，源 CE + 源、目标图恢复 | 真实目标输入是否带来额外收益？ |

### B 与 C 的严格对齐实现规则

为消除优化步数、恢复图数量或初始化差异导致的归因混杂，每个迁移单元 `(seed, source, target)` 中，**B 与 C 必须逐项对齐**：

1. **完全相同的起点**：共用同一个冻结源检查点 $(F_{\theta_0}, C_0)$、同一套源统计 $(\mu_S, \sigma_S, \bar{r}_S)$、同一个原语字典 $P$、同一个温度 $\tau$，以及完全相同的初始参数 $\psi_0 = (U_0, V_0, \chi_0, W_{1,0}, W_{2,0}=0)$。
2. **完全相同的优化步数与源分类更新次数**：
   - 在 C 中，每个 epoch 内将源图与目标图分别随机打乱并分批（`batch_size = 64`），步数为 $S_{\mathrm{epoch}} = \max(\lceil N_S / 64 \rceil, \lceil N_T / 64 \rceil)$，较短一侧按 epoch 内新打乱顺序循环；第 $t$ 步得到源批次 $B_S^{(t)}$（含 $n_S^{(t)}$ 张图）与目标批次 $B_T^{(t)}$（含 $n_T^{(t)}$ 张图）。
   - 在 B 中，执行**完全相同的总步数** $100 \times S_{\mathrm{epoch}}$ 与完全相同的余弦学习率表：第 $t$ 步使用与 C **完全相同的源分类/第一路恢复批次** $B_S^{(t)}$（及完全相同的第一路遮蔽采样），同时把 C 中的目标恢复批次 $B_T^{(t)}$ **替换为等量（恰好 $n_T^{(t)}$ 张）的独立采样源图批次** $B_{S'}^{(t)}$，并对 $B_{S'}^{(t)}$ **独立采样遮蔽**，计算第二路源恢复损失 $\mathcal{L}_{\mathrm{rec}}(B_{S'}^{(t)})$，再与第一路按同样 $\frac{1}{2} + \frac{1}{2}$ 等权合并、乘以相同的 $\lambda = 0.1$。
3. **严格一致的汇总**：两组保持完全相同的可训练参数量、优化器超参、辅助损失总权重与每步恢复图数量；唯一变量是第二路恢复输入为“真实目标图 $B_T^{(t)}$”还是“等量源图 $B_{S'}^{(t)}$”。

---

## 5. 操作系统级零泄漏隔离与双阶段封存

严格遵循 `docs/experiment_sop.md`：

1. **源标签分片**：`prepare-source --source s` 在独立进程中仅按 `idx_Mutagenicity_s.npy` 读取对应源域标签，写入 `results/source_labels/Ms.json`（权限 `0600`）。
2. **Linux Landlock 白名单**：
   - `blind` 盲协调进程禁止读取原始 `Mutagenicity_graph_labels.txt` 及全部 `source_labels/M*.json`；
   - 每个 `train-source` / `blind-source` 子进程禁止读取原始图标签及其他源分片，仅允许读取本源分片与本源暂存目录；
   - 同目录原子写（禁止跨目录 `replace()` 触发 Linux 6.2 Landlock `EXDEV`）。
3. **双阶段封存与独立复算**：
   - 盲阶段对全部 36 单元产出 A、B、C 的完整目标域预测 logits（及无标签诊断轨迹：训练损失、$\|\sigma_S \delta_v\|$ 范数统计、遮蔽恢复 MSE、原语占用统计等），封存至 `results/blind/` 并发布 `reports/blind_manifest.json`，输出 `BLIND FREEZE <sha256>`；
   - 独立 `score --blind-sha256 <sha256>` 核验全部代码、配置、资产锚点、检查点与预测张量哈希后，按单元打开目标标签评分，输出 `reports/results_aggregate.json`、`reports/REPORT.md` 与 `reports/diagnostic_manifest.json`；
   - 独立 `verify --blind-sha256 <sha256>` 从头重新评分并逐字节比对产物，输出 `INDEPENDENT VERIFY <sha256> units=36 rescored=True`。

---

## 6. 评价指标与统计口径

- **主指标**：Mutagenicity Edge Shift 全 12 方向等权宏 **ACC (%)**；同时报告 **ROC-AUC (%)** 与 **NLL (nat)**。
- **核心配对差值**：
  - $\Delta_{\mathrm{target}} = \operatorname{Score}(C) - \operatorname{Score}(B)$（含 ACC / AUC / NLL 的 12 方向均值、`upscale`/`downscale` 分层均值、按源域分组均值、方向胜/平/负计数、以及按源检查点分层重采样的 95% 聚类 bootstrap 区间）；
  - $\Delta_{\mathrm{overall}} = \operatorname{Score}(C) - \operatorname{Score}(A)$（同上）；
  - $\Delta_{\mathrm{source\_v1}} = \operatorname{Score}(B) - \operatorname{Score}(A)$（衡量仅源组合设计及源恢复的净效应）。
- **外部标尺对照**：报告 A、B、C 相对 DisRFM Table 22（`DisRFM-E`、`DisRFM-H`、`DisRFM-S`）的逐方向及 12 方向宏 ACC 差值（pp）。
- **无标签机制诊断**（盲阶段记录，不接触目标标签）：
  - 起点等价误差 $\max |f_{\psi_0}(G) - f_0(G)|$（须 $< 10^{-6}$）；
  - 源分类 CE、第一路/第二路恢复 MSE 轨迹；
  - 推理期完整源图与目标图上 $\|\sigma_S \delta_v\|_2 / \|h_v^0\|_2$ 相对残差幅度、原语激活覆盖数与 $\tau$ 值。
