# GraphCPF-v1 验证与机制归因实验计划（Agent 执行规范）

## 0. 任务目标与不可逾越的红线

### 0.1 背景基线（提交 `c4585cc99191c3310ecfaac79b80b2b3ba2d5726`）

修复 `mean_max` 中 `segment_reduce("max")` 反向传播 Bug 并切换为 `amax(dim=0)` 后，`GraphCPF-v1` 在 Mutagenicity Edge Shift（4 域 $\times$ 12 方向 $\times$ 3 种子 = 36 单元）上完成了首次无发散封存运行（`BLIND FREEZE 94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`）：

| 组别 / 对比 | 宏 ACC (%) | 宏 AUC (%) | 宏 NLL (nat) | 核心现象 |
| --- | --- | --- | --- | --- |
| A（冻结强源 GINE） | 70.8383 | 77.0957 | 1.0943 | 强源基线 |
| B（仅源 V1） | 71.0740 | 77.0482 | 1.0751 | 占 $C-A$ 净增量的 94.9% |
| C（完整 V1） | 71.0868 | 77.0545 | 1.0742 | 相对 B 几乎零效应 |
| $C - B$ | +0.0128 `[-0.0410, +0.0615]` | +0.0063 | -0.0009 | 39,033 次预测仅翻转 179 张（0.46%） |
| $C - A$ | +0.2485 `[+0.0025, +0.4894]` | -0.0412 | -0.0201 | `downscale` 6/6 全胜（+0.40 pp ACC / +0.25 pp AUC）；`source_M3` 3/3 全败（-0.28 pp ACC / -0.85 pp AUC / -0.042 NLL） |

已观测到一组核心矛盾：**完整图节点相对残差 $\|\sigma_S \delta_v\|_2 / \|h_v^0\|_2$ 均值高达 24.0%–24.5%，原语覆盖率 32/32 满覆盖，两路恢复 MSE 下降 27%，但分类增量极小且目标分支几乎无净收益。**

**本轮不迭代到 v2**。本计划的唯一目标是完成**机制验证、成分归因与边界确认**，产出可直接指导下一步科研决策的定量证据。

### 0.2 工程与科研红线（必须严格遵守）

1. **禁止触碰已封存资产**：严禁修改、覆盖或删除 `experiments/GraphCPF-v1/` 下的任何源码、配置、`results/blind/` 和 `reports/` 文件。所有新代码、日志、结果必须独立存放在新建目录 `experiments/GraphCPF-v1-diag/` 下（参照 `experiments/_template/` 结构）。
2. **复用已封存源检查点**：Phase 1 与 Phase 2 必须直接以**只读方式**加载 `experiments/GraphCPF-v1/results/blind/` 中已通过 SHA-256 核验的 12 个源检查点（3 seeds $\times$ 4 domains）和 36 个 B/C 适配器，确保与主实验 A/B/C 严格配对。启动任何脚本前，必须先校验所读取封存文件的 SHA-256 与 `experiments/GraphCPF-v1/reports/blind_manifest.json` 一致。
3. **严格隔离目标标签**：
   - Phase 1 的 D1、D2 与 D3a 为**纯无标签诊断**，严禁读取目标域标签。
   - Phase 1 的 D3b、D3c 与 Phase 2 的所有评测必须沿用 `GraphCPF-v1` 的盲跑 + 独立评分隔离协议（Landlock 或等价进程级隔离，训练与推理阶段零目标标签访问，仅在最终独立评分阶段读取目标标签）。
4. **保持确定性与单测门禁**：沿用 `torch.use_deterministic_algorithms(True)`；所有新增诊断函数与变体模型必须配备单元测试并通过后方可运行正式实验。

---

## 1. 待检验的 4 个核心科学假设

| 编号 | 核心假设 | 对应实验 |
| --- | --- | --- |
| **H1（零空间吸收）** | 冻结分类头 `C0`（`Linear(128, 2)`）在 64 维节点表示空间中最多只敏感于 2 个决策方向，导致 64 维各向同性恢复 MSE 学到的 24% 节点残差绝大部分被吸收进与 `C0` 正交的 62 维零空间（充当了隐式自由解码器），未能传递到 logits。 | D1、E3 |
| **H2（局部恢复同构）** | 在冻结 2-layer GINE 上做单节点输入遮蔽恢复，源域与目标域的条件分布高度同构，导致从未见过目标图的 B 与见过目标图的 C 在同一目标图恢复基准上表现几乎无异，且参数收敛到几乎同一点。 | D2、E2 |
| **H3（池化尺度漂移）** | `source_M3`（小图 $\to$ 大图）的 AUC 暴跌（-0.85 pp）与 NLL 下降（-0.042 nat），以及源基线 A 在 `M3->M0/M1` 落后外部基准 10–12 pp，主要由大图引起的 `Mean` 稀释、`Max` 极值上漂及类别偏置漂移导致。 | D3a、D3b、D3c |
| **H4（B−A 收益归因）** | $B - A = +0.2357\text{ pp}$（以及 `downscale` 6/6 全胜 +0.40 pp）混合了三项因素：① 仅源 CE 续训残差、② 真实边与同中心二步 wedge 组合结构、③ 源域恢复正则；需要通过正交消融剥离各自净贡献，并确认 `source_M3` 退化是由哪一项触发。 | E1 |

---

## 2. Phase 1：零重训只读机制诊断（最高优先级，全 36 单元）

**要求**：不进行任何 GNN 或适配器重训，直接读取封存的 12 个源检查点 A 与 36 个配对适配器 B/C，在全部 36 单元上计算并落盘完整统计量。

### D1：冻结 $C_0$ 决策子空间 vs. 62 维零空间能量分解（无标签）

1. **决策子空间构造**：
   - 从冻结的 `model.C0.weight`（形状 `[2, 128]`）提取分类判别向量：
     $$w_{\mathrm{diff}} = W_{C_0}[1] - W_{C_0}[0] = [u_{\mathrm{mean}}, u_{\mathrm{max}}] \in \mathbb{R}^{128}, \quad u_{\mathrm{mean}}, u_{\mathrm{max}} \in \mathbb{R}^{64}$$
   - 对矩阵 $[u_{\mathrm{mean}}, u_{\mathrm{max}}] \in \mathbb{R}^{64 \times 2}$ 做 QR 正交化得到标准正交基 $Q_{\mathrm{dec}} \in \mathbb{R}^{64 \times r}$（$r \in \{1, 2\}$，并记录 $\cos(u_{\mathrm{mean}}, u_{\mathrm{max}})$）。
2. **节点级能量分解**（在完整源图与完整目标图上分别统计 B 与 C）：
   - 对每个节点的写回残差 $\Delta_v = \sigma_S \delta_v \in \mathbb{R}^{64}$ 计算：
     - 决策子空间投影：$\Delta_v^{\parallel} = Q_{\mathrm{dec}}(Q_{\mathrm{dec}}^\top \Delta_v)$
     - 正交零空间分量：$\Delta_v^{\perp} = \Delta_v - \Delta_v^{\parallel}$
     - 能量占比：$\eta_{\mathrm{dec}}(v) = \|\Delta_v^{\parallel}\|_2^2 / \|\Delta_v\|_2^2$（同时与随机 $r$ 维子空间期望 $r/64 \approx 3.125\%$ 比较）。
   - 同步计算原始特征 $h_v^0$ 在同一 $Q_{\mathrm{dec}}$ 上的能量占比，作为参照基准。
3. **图级读出传递与 Margin 位移**：
   - 对每张完整目标图 $G$，分解 logit margin $m(G) = z_1(G) - z_0(G)$：
     - $m_A(G) = u_{\mathrm{mean}}^\top \operatorname{Mean}(H^0) + u_{\mathrm{max}}^\top \operatorname{Max}(H^0) + b_{\mathrm{diff}}$
     - $\Delta m_{\mathrm{mean}}(G) = u_{\mathrm{mean}}^\top \big(\operatorname{Mean}(H^0 + \Delta) - \operatorname{Mean}(H^0)\big)$
     - $\Delta m_{\mathrm{max}}(G) = u_{\mathrm{max}}^\top \big(\operatorname{Max}(H^0 + \Delta) - \operatorname{Max}(H^0)\big)$
   - 记录 $|\Delta m_B(G)|$、$|\Delta m_C(G)|$、$|m_C(G) - m_B(G)|$ 的均值、中位数、P90、P99，以及 `Max` 分支中最大值节点索引发生切换（argmax flip）的通道比例。
4. **B 与 C 的参数空间距离**：
   - 按子模块（`U`、`V`、`chi`、`W1`、`W2` 及拼接总向量）分别计算：
     - 相对 L2 差：$\|\theta_C - \theta_B\|_2 / (\|\theta_B\|_2 + 10^{-12})$
     - 余弦相似度：$\cos(\theta_B, \theta_C)$

### D2：同口径固定遮蔽下的 B vs. C 目标图恢复评测（无标签）

1. **统一评测基准**：
   - 对每个目标域 $T \in \{M0, M1, M2, M3\}$，使用固定随机种子（如 `seed_eval = 202601`）按原始 `sample_masks(ratio=0.15)` 规则预先生成 $M = 5$ 份独立固定遮蔽。
   - 在完全相同的目标图和相同的 5 份遮蔽上，同时前向评测已封存的：
     - **A（零残差基线 $\delta = 0$）**：给出该目标域遮蔽导致的原始表示缺失幅值；
     - **B（从未见过目标图）**；
     - **C（在目标图上训练过第二路恢复）**。
2. **输出指标**（按全 36 单元、12 方向、`upscale/downscale`、`source_M*` 分层汇总）：
   - 固定目标掩码恢复 MSE：`MSE_A`、`MSE_B`、`MSE_C`、净差 `MSE_C - MSE_B` 及其 95% 源检查点聚类 bootstrap CI；
   - 被遮蔽节点上 B 与 C 预测残差的逐节点余弦相似度 $\cos(\delta_B^M, \delta_C^M)$ 与相对 L2 差 $\|\delta_C^M - \delta_B^M\|_2 / \|\delta_B^M\|_2$；
   - **完整态 vs. 遮蔽态分布错配指标**：在同一组被遮蔽节点位置上，对比完整图编码得到的 $\delta_v^{\mathrm{full}}$ 与遮蔽图编码得到的 $\delta_v^{M}$ 的余弦相似度、范数比，以及中心因子 $b_v = q_v^\top B_p$ 与 $b_v^M = (q_v^M)^\top B_p$ 的余弦相似度。

### D3：`Mean` / `Max` 尺度漂移、`source_M3` 错误剖析与池化线性探针

1. **D3a（无标签统计，全 36 单元）**：
   - 对每个方向的目标图集，计算每张图的规模特征（$|V|$、$|E|$、平均度 $2|E|/|V|$）与以下量之间的 Spearman 和 Pearson 相关系数：
     - A/B/C 的 `mean_logit`（$u_{\mathrm{mean}}^\top \operatorname{Mean}(H)$）、`max_logit`（$u_{\mathrm{max}}^\top \operatorname{Max}(H)$）、总 margin $m(G)$、预测正类概率 $P(y=1|G)$；
     - 残差带来的 margin 改变量 $\Delta m_{\mathrm{mean}}(G)$、$\Delta m_{\mathrm{max}}(G)$。
   - 统计每个源模型在源域 vs. 三个目标域上的预测正类比例 $\hat\pi(G)$、`mean_logit` 均值/标准差、`max_logit` 均值/标准差。
2. **D3b（独立评分通道，重点解析 `source_M3` 及全 12 方向汇总）**：
   - 将每个目标域按图节点数 $|V|$ 分为 4 个等频分位桶（Q1–Q4），分桶报告 A/B/C 的 ACC、AUC、NLL、正类预测比例 vs. 真实正类比例、TPR / FPR。
   - **置信度与校准拆解**：解释 `source_M3` 上“AUC 暴跌 -0.85 pp 但 NLL 反而改善 -0.042 nat”的成因——分别报告正确样本与错误样本的平均 $|m(G)|$ 与 NLL，以及对 A/B/C 做事后单参数温度缩放（仅用于诊断，不作为算法改进）后的最优 NLL。
   - **翻转样本审计**：统计 B/C 相对 A 发生类别翻转的样本集合，列出净赢/净输张数及其图大小分布。
3. **D3c（极低成本冻结表征池化探针，不重训 GNN）**：
   - 直接读取已封存源模型 A 的冻结节点表示 $H^0$，在源域上用固定 L2 正则逻辑回归（如 `C=1.0`，`max_iter=1000`）分别拟合五种读出：`mean`、`max`、`mean+max`、`add`、`add / sqrt(|V|)`，在独立评分通道评测 12 方向目标 ACC / AUC / NLL。
   - 目的：在不重训源 GNN、不污染主线归因的前提下，快速确认“绝对计数信息（`add`）”在 Edge Shift 上究竟是正向潜力还是放大尺度漂移。

---

## 3. Phase 2：最小受控消融训练（全部复用封存源检查点 A）

### 3.1 运行范围与两阶段门控（节省算力）

- **Stage 2-Pilot（快速探针档，默认先跑）**：仅在 **4 个预注册代表方向 $\times$ 3 种子 = 12 单元**上执行：
  - `M3->M0`（最大小图 $\to$ 大图退化方向，$C-A = -0.71\text{ pp}$ ACC / $-1.19\text{ pp}$ AUC）
  - `M3->M1`（另一 `source_M3` 压力方向，$C-A = -0.90\text{ pp}$ AUC）
  - `M1->M0`（最大正向收益方向，$C-A = +1.17\text{ pp}$ ACC）
  - `M0->M3`（最大大图 $\to$ 小图极限跨度且 $C-B$ 最大正差方向，$C-B = +0.18\text{ pp}$ ACC）
- **Stage 2-Full（全量确认档，条件触发）**：仅当某个消融变体在 Stage 2-Pilot 中呈现明确且值得写入主分析的结构性效应（例如 $|C - B| \ge 0.40\text{ pp}$ 且方向一致，或需要全 12 方向配对 CI 定案 `B0` vs `B`）时，再扩展至全 12 方向 $\times$ 3 种子。

### 3.2 实验组 E1：拆解 $B - A = +0.2357\text{ pp}$ 与 `source_M3` 退化的真实来源

所有变体与原 `B` 共享完全相同的源检查点 A、固定坐标系（$\mu_S, \sigma_S, P, \tau$）、源 CE 批次序列、优化器（`AdamW`, `lr=1e-3`, `wd=1e-4`, cosine 至 `1e-5`, 100 epochs）与初始化种子：

| 变体名 | 结构改动 | 损失设置 | 回答的问题 |
| --- | --- | --- | --- |
| **`B0_ce_only`** | 与 `Composition` 完全一致 | $\lambda_{\mathrm{rec}} = 0$（仅完整源图 CE） | 剥离“源恢复正则” vs. “新增残差结构 + 源 CE 续训”的各自贡献；验证 `source_M3` 掉点是否源于纯源 CE 过拟合。 |
| **`B_edge_only`** | 屏蔽二步 wedge $t_v$（恒置 0，仅保留一阶边 $e_v$；另设一个 `R=64` 通道对齐子变体以排除宽度混杂） | 与原 B 相同（$\lambda_{\mathrm{rec}} = 0.1$） | 检验同中心二步 wedge 组合是否提供了超出常规一阶边的净增益。 |
| **`B_node_mlp`** | 同容量纯节点无偏置 MLP 残差 $\delta_v = W_2 \operatorname{GELU}(W_1 \bar h_v^0)$（$W_2$ 零初始化，不经过真实边与原语组合） | 分别跑 $\lambda_{\mathrm{rec}}=0$ 与 $\lambda_{\mathrm{rec}}=0.1$ | 检验 `downscale` 的 $+0.40\text{ pp}$ 到底来自“真实边关系组合”，还是仅来自对冻结特征加了一个可训练残差层。 |

### 3.3 实验组 E2：目标恢复信号“音量与梯度冲突”压力测试

保持 `Composition` 架构不变，在配对 `B` vs `C` 协议下运行以下 4 组扫描：

| 变体名 | $\lambda_{\mathrm{rec}}$ | 第一路恢复 | 第二路恢复 | 目的 |
| --- | --- | --- | --- | --- |
| `scan_lam05` | 0.5 | 源图（权重 $0.5\lambda$） | B: 源图 / C: 目标图（权重 $0.5\lambda$） | 恢复权重放大 5$\times$ |
| `scan_lam20` | 2.0 | 源图（权重 $0.5\lambda$） | B: 源图 / C: 目标图（权重 $0.5\lambda$） | 恢复权重放大 20$\times$ |
| `scan_lam100` | 10.0 | 源图（权重 $0.5\lambda$） | B: 源图 / C: 目标图（权重 $0.5\lambda$） | 极限强恢复压测（检查是否逼出 $C-B$ 差异或破坏 CE） |
| `target_only_rec` | 0.1 与 1.0 | **关闭** | B: 源图 / C: 目标图（权重 $1.0\lambda$） | 消除第一路源恢复对目标梯度的 50% 稀释 |

**必选训练过程探针（记录在 epoch 1, 5, 10, 25, 50, 100 的首个 step 上，不改变优化轨迹）**：
1. 分别反向传播计算三项梯度向量：$g_{\mathrm{cls}} = \nabla_\psi \mathcal L_{\mathrm{cls}}^S$、$g_{\mathrm{rec1}} = \nabla_\psi \mathcal L_{\mathrm{rec}}^{(1)}$、$g_{\mathrm{rec2}} = \nabla_\psi \mathcal L_{\mathrm{rec}}^{(2)}$（仅采样测量，测完后按真实组合损失正常更新）。
2. 记录：
   - 梯度范数比：$\|\lambda_{\mathrm{eff}} g_{\mathrm{rec2}}\|_2 / \|g_{\mathrm{cls}}\|_2$（总向量 + 分模块 `U, V, chi, W1, W2`）；
   - 梯度方向余弦相似度：$\cos(g_{\mathrm{cls}}, g_{\mathrm{rec1}})$、$\cos(g_{\mathrm{cls}}, g_{\mathrm{rec2}})$、$\cos(g_{\mathrm{rec1}}, g_{\mathrm{rec2}})$（重点看 B 与 C 的 $\cos(g_{\mathrm{rec1}}, g_{\mathrm{rec2}})$ 是否高度接近 1，若是则直接从梯度层面坐实 H2）；
   - 输出端 $\delta_v$ 在决策子空间 $Q_{\mathrm{dec}}$ 上的梯度范数占比。

### 3.4 实验组 E3（条件触发：仅当 D1 证实 H1，即 $\eta_{\mathrm{dec}} < 10\%$ 时执行）

**目标**：做一次极简的因果反事实测试——**强迫恢复损失不能躲进 62 维零空间**，验证 RQ-B 失效是因为“零空间逃逸”，还是因为“局部表示恢复方向本身与分类目标不一致”。

- **改动（仅修改 `recovery` 损失函数，模型结构与推理完全不变）**：
  将节点 MSE 投影到决策子空间：
  $$\mathcal L_{\mathrm{rec}}^{\mathrm{proj}}(v) = \frac{1}{r} \left\| Q_{\mathrm{dec}}^\top (\delta_v^M - r_v^{\mathrm{rec}}) \right\|_2^2$$
  跑两组配对 B vs C：
  1. **`E3_dec_only`**：仅使用 $\mathcal L_{\mathrm{rec}}^{\mathrm{proj}}$（$\lambda = 0.1$，完全去掉 62 维零空间 MSE）；
  2. **`E3_dec_weighted`**：$10 \cdot \mathcal L_{\mathrm{rec}}^{\mathrm{proj}} + \mathcal L_{\mathrm{rec}}^{\mathrm{full}}$（$\lambda = 0.1$）。
- **科学含义**：若堵死零空间后 $C - B$ 显著变正，说明局部恢复在决策方向上确实有跨域信息，只是被 62 维零空间稀释了；若堵死零空间后 B 和 C 的 ACC/AUC 同步显著恶化（或 $C - B$ 仍为零），则实锤“局部输入遮蔽恢复与图级分类目标在决策方向上不对齐”。

---

## 4. 目录布局、代码规范与验收单测

### 4.1 推荐目录结构

```text
experiments/GraphCPF-v1-diag/
├── README.md
├── configs/
│   └── diag_plan.json             # 固定引用 v1 的 blind_manifest.json 路径与期望 SHA-256
├── docs/
│   └── DIAGNOSTIC_PLAN.md         # 本计划文档
├── src/
│   ├── diag_verify_seal.py        # 校验封存源检查点与适配器 SHA-256
│   ├── diag_phase1_readonly.py    # 运行 D1、D2、D3a（严格零目标标签访问）
│   ├── diag_phase1_score.py       # 独立评分进程：运行 D3b、D3c（读取目标标签并分桶审计）
│   ├── diag_phase2_train.py       # 运行 E1、E2、E3 与梯度探针（复用封存源检查点）
│   └── diag_phase2_score.py       # 独立评分进程：汇总配对差与聚类 bootstrap CI
├── scripts/
│   ├── run_phase1.sh
│   └── run_phase2_pilot.sh
├── tests/
│   └── test_diag.py               # 覆盖以下必选单测
├── logs/
└── reports/
    ├── phase1_summary.json
    ├── phase2_pilot_summary.json
    └── DIAGNOSTIC_REPORT.md       # 最终归因结论报告
```

### 4.2 必选单元测试（`tests/test_diag.py`，全部通过后才允许开跑）

1. **正交投影恒等式校验**：验证 D1 中 $\|\Delta_v^{\parallel}\|_2^2 + \|\Delta_v^{\perp}\|_2^2 = \|\Delta_v\|_2^2$（误差 $< 10^{-5}$），且 $\Delta_v^{\perp}$ 满足 $u_{\mathrm{mean}}^\top \Delta_v^{\perp} = 0$ 与 $u_{\mathrm{max}}^\top \Delta_v^{\perp} = 0$；同时验证 $m_A(G) + \Delta m_{\mathrm{mean}}(G) + \Delta m_{\mathrm{max}}(G)$ 与 `model.classify(H0 + Delta)` 输出的 logit 差逐样本误差 $< 10^{-5}$。
2. **D2 遮蔽对齐与防泄漏校验**：验证 B 与 C 在 D2 中使用了完全一致的 `positions` 与 `masked_hidden`，且替换单节点输入后不会使用缓存的完整图邻居表示。
3. **E1/E2/E3 零初始化等价与梯度探针无副作用校验**：验证所有新增变体初始化时 $\max |f_{\psi_0}(G) - f_0(G)| < 10^{-6}$；验证开启梯度探针与关闭梯度探针执行 3 步更新后，参数逐比特一致（探针绝不污染 `optimizer` 状态或累积残留梯度）。
4. **资产只读与标签隔离校验**：验证 `experiments/GraphCPF-v1/` 目录树在脚本运行前后所有文件哈希零变更；验证 Phase 1 的 `diag_phase1_readonly.py` 与 Phase 2 训练脚本在移除目标标签权限（Landlock）下可正常退出码 0 完成。

---

## 5. 最终交付物与“证据 $\to$ 结论 $\to$ 下一步决策”判定矩阵

Agent 跑完 Phase 1 与 Phase 2-Pilot 后，必须在 `experiments/GraphCPF-v1-diag/reports/DIAGNOSTIC_REPORT.md` 中先给出**精确到小数的定量表格**，再严格对照以下判定矩阵输出归因结论，**禁止过度解读跨零结果**：

| 诊断项 | 实测观测模式 | 实锤结论 | 对后续设计（是否/如何做 v2）的直接指导 |
| --- | --- | --- | --- |
| **D1（零空间）** | $\eta_{\mathrm{dec}} < 8\%$（接近随机 $3.1\%$），且 $\|m_C - m_B\|$ 中位数极小（$< 0.05$） | **H1 证实**：62D 零空间充当了隐式自由解码器 | 必须放弃在 64D 全空间无约束写回 $\delta_v$，改为直接作用于读出权重或低维决策相关接口 |
| **D2（同口径恢复）** | 目标图上 $|\text{MSE}_C - \text{MSE}_B| < 0.01$ 且 $\cos(\delta_B^M, \delta_C^M) > 0.98$；E2 梯度 $\cos(g_{\mathrm{rec1}}, g_{\mathrm{rec2}}) > 0.90$ | **H2 证实**：冻结 2-layer GINE 局部遮蔽恢复跨域同构 | **立即止损**局部单节点遮蔽恢复，不再调 $\lambda$ 或 mask ratio；改用对图规模/全局组合分布敏感的目标自监督 |
| **D3（尺度漂移）** | `M3->M0` 上 `max_logit` 随 $|V|$ 显著漂移或 `mean_logit` 被稀释，导致大图单类预测失衡；错误样本高置信度 | **H3 证实**：`MeanMax + 冻结 C0` 是小图 $\to$ 大图主瓶颈 | 下一版必须引入尺度自适应的实例门控读出（抑制大图无关背景）及/或读出后域统计校准 |
| **E1（B−A 归因）** | `B0` $\approx$ `B` 且 `B` $>$ `B_node_mlp` | `downscale` 增益确实来自真实边/wedge 结构，源恢复贡献微弱 | 保留实例级边/wedge 组合字段 $[e_v, t_v]$ 作为核心特征提取骨架 |
| **E1（B−A 归因）** | `B0` 在 `source_M3` 掉点比 `B` 更狠，或 `B_node_mlp` 与 `B` 持平 | 增益主要来自残差容量/正则，小图域续训源 CE 导致过拟合 | 在小图源域必须限制源 CE 自由度或加强结构化约束，重新评估 wedge 字段的有效性 |
| **E2（大 $\lambda$ 压测）** | $\lambda \in \{0.5, 2.0, 10.0\}$ 或 `target_only_rec` 使 $C - B$ 稳定升至 $\ge +0.5\text{ pp}$ 且不损 AUC | 目标恢复有效，仅因原 $\lambda=0.1$ 梯度被源 CE 淹没 | 可在 v1 框架内先做全 12 方向验证，再决定是否大改 |
| **E3（决策子空间恢复）** | 仅在决策子空间做恢复后 $C - B$ 显著转正 vs. 两者同步暴跌 | 前者说明只需堵死零空间；后者说明局部恢复与分类方向本质冲突 | 决定下一版是“保留局部恢复并投影到决策空间”还是“彻底更换目标自监督任务” |