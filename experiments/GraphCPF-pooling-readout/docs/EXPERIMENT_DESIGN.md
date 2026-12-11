# GraphCPF-pooling-readout 预注册实验设计

> 版本：2026-12-11。本实验在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上保持 **2 层 `d=64` 逐节点 LayerNorm GINE** 与精确 2 层 cavity 接口不变，采用「上游 4 臂 × 下游 5 种基础读出全交叉 + 适配层十字正交解耦」的两阶段架构，系统检验抬高源端表示与抗稀释基础读出能否在保留 GraphCPF 适配净增量的同时逼近或超越 **DisRFM-H（74.32%）**。

## 1. 范围、核心假说与历史只读锚点

- **核心研究问题**：在冻结 2 层 `d=64` GINE 与既有 `GraphCPF-v3-reg / v4` 共变适配接口不变的前提下：
  1. 将上游源端预训练池化从 `mean+max` 升级为带规模缩放的计数池化（`sum/√n + max`、`sum/√n`、`sum`），能否显著抬高冻结节点表示 $h_v$ 的跨规模排序与基础底座上限，同时保持 `V3-reg`（`C − B`）和 `V4 / V4_u0` 的目标适配净增益？
  2. 将下游冻结基础头从 `mean(h)` 替换为源中心化缩放计数读出 $\frac{1}{\sqrt{n}}\sum_v (h_v - \mu_S)$，能否在不破坏 `M3→M0/M1` 阈值与 NLL 的前提下与强主干、二阶共变适配形成三层叠加？
  3. 仅用源折拟合标量正温度 $T^* > 0$，能否在不改变 `V3-reg γ=0.01` 任何二分类决策（ACC/AUC 逐图不变）的前提下大幅压低目标 NLL？
- **严格隔离的非本轮变量**：本轮**不升 3 层深度**、**不扩宽 `d=128`**、**不改共变算子 $\mathcal{C}_G(x,p)$ 尺度**、**不加一阶均值差分 $u_1^\top \overline{\delta p}_G$**、**不再扫 `lr_A` 或 V4 的 `C / τ`**，确保池化与读出的归因完全干净。
- **历史目录严格只读**：严禁修改 `GraphCPF-v1`、`GraphCPF-v1-diag`、`GraphCPF-v2`、`GraphCPF-v2-noedge`、`GraphCPF-v2-scale-tune`、`GraphCPF-v3`、`GraphCPF-v3-reg`、`GraphCPF-v4` 下任何文件。
- **启动前 `preflight` 强制核验的 12 份历史报告与 8 项数据 SHA-256 锚点**（全部存在且哈希精确匹配，缺档直接报错中止，不设历史参考重建回退）：
  - `GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（只读复用 `U0_mean_max` 12 个检查点）
  - `GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（只读核验 `U0 × R1` 的源坐标与 `A_mu`）
  - `GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`
  - `GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`
  - `GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`
  - `GraphCPF-v3/reports/blind_manifest.json`：`52c65d30c8d275d14a925bc3bd54bb1c19f87f3bdfea6ad98a7bb5e4fc86827f`（只读复用 `U0 × R1` 的 12 个共享 `M_ref` 与 `A_0 / A_mu / B3_rho0 / C3_rho0`）
  - `GraphCPF-v3/reports/diagnostic_manifest.json`：`7c64be4fc14f10031b6734b34220e2646c6b0e7518f27c33f7a637686b1d5007`
  - `GraphCPF-v3-reg/reports/stage1a/cv_lock.json`：`fa478b4f557db8d6cf77c8b2643ba52d3229fbe478b0f72fca95d46adcc16e0f`
  - `GraphCPF-v3-reg/reports/stage1b/blind_manifest.json`：`41d282e45b30f162e16fd069b11c57f4c19af1e3f7ffcac9d77000f3135ff848`（只读核验 `U0 × R1` 历史 `locked_B/C` 与 `gamma_0.01_B/C`）
  - `GraphCPF-v3-reg/reports/stage1b/diagnostic_manifest.json`：`16279fa2e4bddb81b26e89875e0e74eb900862f2cb7532889eb6dc13312cc31d`
  - `GraphCPF-v4/reports/blind_manifest.json`：`c068fe6a0e86a8496c9c46f20ecf76ed378eb99a84ff9045b5128d30c5c94053`（只读核验 `U0 × R1` 历史 `V4 / V4_u0 / V4_S_corr`）
  - `GraphCPF-v4/reports/diagnostic_manifest.json`：`42f0511f6a21418715fe2fdee5fe47ec890b7c0be53693618b239411f493f8e9`
  - Mutagenicity 8 项无标签原始数据与域索引文件 SHA-256（复用 `GraphCPF-v4/configs/plan.json`）。

## 2. 上游池化、下游基础读出与标准化适配接口规格

### 2.1 上游 4 臂源端预训练池化（2 层 `d=64` 逐节点 LayerNorm GINE）
严格复刻 `GraphCPF-v1` 的源训练配方：2 层 GINE（`hidden_dim=64`, `LayerNorm`, `ReLU`, `eps=0`），`AdamW(lr=1e-3, weight_decay=1e-4)`，无 scheduler，`batch_size=64`，`epochs=200`，固定末轮，单源全量训练，种子 `0, 1, 2`（按 `(source, seed)` 共 12 个检查点/臂）。编码器与卷积层定义顺序保持与 `SourceGINE` 完全一致，仅修改池化函数与最后一层线性头 `C0` 输入维度：

| 上游臂标识 | 池化公式（图 $G$ 节点数 $n = |V_G| \ge 1$） | `C0` 维度 | 资产来源 |
| --- | --- | :---: | --- |
| **`U0_mean_max`** | $\big[\frac{1}{n}\sum_v h_v,\; \max_v h_v\big]$ | `128 → 2` | 只读复用 `GraphCPF-v1`（12 检查点） |
| **`U1_sum_sqrt_max`** | $\big[\frac{1}{\sqrt{n}}\sum_v h_v,\; \max_v h_v\big]$ | `128 → 2` | 本轮新训（12 检查点） |
| **`U2_sum_sqrt`** | $\frac{1}{\sqrt{n}}\sum_v h_v$ | `64 → 2` | 本轮新训（12 检查点） |
| **`U3_sum`** | $\sum_v h_v$ | `64 → 2` | 本轮新训（12 检查点） |

- **关键防 Bug 规范**：含 `max` 池化的实现（`U1`）**必须使用 `torch.stack([chunk.amax(dim=0) for chunk in node_repr.split(sizes, dim=0)], dim=0)`**，严禁使用存在 PyTorch 反向传播 Bug 的 `segment_reduce("max")`；`sum` 聚合使用 `segment_reduce("sum")` 或精确 `index_add` 并在 `float32` 下保持确定性；训完后立即冻结主干，按当前主干和当前源域按图等权计算统一坐标 $(\bar q_S, \mu_S, s_S)$（$s_S \ge 10^{-6}$）并构建精确 2 层 cavity 缓存 $(x_v, z_v)$。

### 2.2 下游 5 种冻结基础读出 $m_{\text{base}}(G)$（零成本全交叉）
对任意冻结主干，计算以下 5 种基础读出，其中 `R1..R4` 均在纯源域上用 `float64` 解析梯度 L-BFGS 拟合带自由截距的逻辑回归（BCE 求和 + $\frac{1}{2}\|w\|_2^2$，即固定 $C=1$，不惩罚截距，与历史 `A_mu` 完全同口径）：

| 下游臂标识 | 特征向量 $g(G) \in \mathbb R^{64}$ 或分数定义 | 归因目的 |
| --- | --- | --- |
| **`R0_A0`** | 原生端到端 `C0` 输出差值 `logit_1 - logit_0` | 主干不换头的跨尺度基线 |
| **`R1_mean`** | $\frac{1}{n}\sum_{v\in V_G} h_v$（历史 `A_mu` 口径） | 严格控制下游不变，纯验上游池化 |
| **`R2_centered_sum_sqrt`** | $\frac{1}{\sqrt{n}}\sum_{v\in V_G} (h_v - \mu_S)$ | 核心候选：去线性背景漂移 + 抗稀释缩放计数 |
| **`R3_raw_sum_sqrt`** | $\frac{1}{\sqrt{n}}\sum_{v\in V_G} h_v$ | 与 `R2` 配对，剥离「减 $\mu_S$」独立收益 |
| **`R4_centered_sum`** | $\sum_{v\in V_G} (h_v - \mu_S)$ | 中心化纯计数上限对照 |

- **零目标泄漏**：$\mu_S$ 严格按图等权仅在当前源域计算（图内均值再跨图等权平均），绝不使用目标图统计。`U0 × R0`、`U0 × R1` 必须通过历史 `A_0`、`A_mu` 36 单元回放误差 `< 1e-6` 验收。

### 2.3 标准化 GraphCPF 适配接口（共变算子 $\mathcal{C}_G$ 保持 100% 原样）
对每个进入轨道 B 或轨道 C 的 `(U, R)` 底座组合（使用该组合的冻结主干 $F_0^U$、源坐标与冻结基础头 $m_{\text{base}}^{U,R}(G)$），统一运行以下 4 个零调参标准化接口（`U0 × R1` 直接只读复用历史归档并验回放误差 `< 1e-6`）：
1. **`M_ref`**：按 `(source, seed)` 独立训 12 个共享源条件参考（`64→112→64` 无偏置 GELU 残差 MLP，100 epochs，`batch_size=64`，`AdamW`，`lr: 1e-3 → 1e-5`，$\lambda = 0.1$，以 $m_{\text{base}}^{U,R}(G)$ 为冻结底分），产出完整源参考分 $m_{\mathrm{ref}}(G) = m_{\text{base}}(G) + w_S^\top \mathcal{C}_G(x, p_S)$；
2. **`V3-reg (γ=0.5)`**：无软约束（$\rho=0$）、$\lambda=0.1$、$\mathrm{lr}_A = 10^{-3} \to 10^{-5}$、显式 $\frac{0.5}{2}\|u\|_2^2$，严格配对同预算 `B`（纯源第二流）与 `C`（只读目标池）；
3. **`V3-reg (γ=0.01)`** + **源折标量温度校准版 `_T`**：同预算 `B / C`（显式 $\frac{0.01}{2}\|u\|_2^2$）；对 Stage 1A 选定组合及基线 `U0 × R1`，应用在纯源 5 折上拟合的全局/单源正标量温度 $T^* > 0$（$m_T(G) = m(G) / T^*$），保证零阈值 ACC 与 ROC-AUC 与原版逐图完全一致，单独检验 NLL 压缩效果；
4. **`V4` 闭式最小归因包**：复用本组合 `M_ref`，严格遵循 `GraphCPF-v4` 预注册双路径精度、精确 `erf` GELU、先 Cholesky 分解后求解与无标签标定门槛，计算 `V4`（$\tau=10^{-3}, C=1$）、`V4_u0`（固定 $u \equiv 0$）与 `V4_S_corr`（纯源修正）。

## 3. 两阶段零泄漏流水线与三轨正交矩阵

### 3.1 Stage 1A：纯源端预训练、零泄漏选型锁与温度标定（`stage1a/lock.json`）
在 4 张 RTX 3090 上按源隔离执行（Landlock 严禁读取目标图与目标标签）：
1. **新主干源预训练**：每源 3 种子完成 `U1`、`U2`、`U3` 的 200 轮源训练（共 36 个新检查点），冻结后离线建立源坐标与精确 2 层 cavity 缓存；
2. **源内双视角验证（零目标泄漏）**：在每个 `(source, seed)` 上对 4 上游 × 4 线性基础头（`R1..R4`）运行两套折内重拟合评估（每折独立重算 $\mu_S^{\text{fold}}$ 与基础头）：
   - **视角 A（源内按边数切分双向尺度留出，Scale-Split）**：将单源图按无向边数升序排列（同边数按图 ID 升序打破平局）等分为小半 $S_{\text{small}}$ 与大半 $S_{\text{large}}$，分别执行 $S_{\text{small}} \to S_{\text{large}}$ 与 $S_{\text{large}} \to S_{\text{small}}$ 双向评估并等权汇总 4 源 × 3 种子 × 2 方向 = 24 条记录的宏 ACC 与宏 NLL；
   - **视角 B（源内随机分层 5 折 CV，种子 `81011`）**：汇总 4 源 × 3 种子 × 5 折 = 60 条记录的宏 ACC 与宏 NLL（作为辅助诊断对照）。
3. **预注册无歧义两步锁参规则（以 Scale-Split 为唯一选型依据，防同分布过拟合）**：
   - **Pass A1（锁定最优上游 `U*`）**：固定下游基础头为 `R1_mean`，在 `U ∈ {U0, U1, U2, U3}` 中取 Scale-Split 最高宏 ACC 减 `0.15 pp` 容差内 NLL 最低者锁定为 **`U*`**（若精确并列按 `U1 > U2 > U0 > U3` 优先）。同时记录新主干 `{U1, U2, U3}` 中按同一规则排名第一者 **`U_new*`**（当 `U* == U0` 时轨道 C 自动纳入 `U_new*` 以确保新主干与新基础头的交叉归因完整）。
   - **Pass A2（锁定最优基础头 `R*`）**：固定上游为 `U*`，在 `R ∈ {R1, R2, R3, R4}` 中按同一规则（Scale-Split 最高 ACC 减 `0.15 pp` 容差内取最低 NLL，精确并列按 `R2 > R1 > R3 > R4`）锁定 **`R*`**。
   - **Pass A3（纯源 5 折标量温度标定 $T^*$）**：仅对 `(U0, R1)`（历史基线）以及轨道 C 的锁定主组合 `(U*, R*)`（若 `R* != R2` 亦涵盖 `(U*, R2)`），在纯源分层 5 折上对折内训练的 `V3-reg B (γ=0.01)` 留出 logits，使用 1D 凸优化（`L-BFGS-B`，搜索 $\log T \in [-2, 3]$，最小化留出源 BCE 求和）按源域拟合正标量温度 $T_s^* > 0$（同时记录全局合并温度 $T_{\text{global}}^*$ 供诊断），将全部锁参结果与 SHA-256 写入 `reports/stage1a/lock.json` 及仓库外摘要文件 `STAGE1A LOCK <sha256>`。

### 3.2 Stage 1B：三轨正交盲封存（全 36 单元，严格绑定 `STAGE1A LOCK`）

| 轨道 | 包含组合 | 评测接口 | 定位与预计规模 |
| --- | --- | --- | --- |
| **轨道 A（20 格基础热力图）** | `U0..U3` × `R0..R4`（全部 20 格） | 纯基础读出（无阶段 S/A 适配） | 完整拆解上游池化与下游基础头的排序、阈值与 NLL 特性 |
| **轨道 B（上游单变量主账）** | `U0, U1, U2, U3` × 固定 **`R1_mean`** | `M_ref`、`V3-reg (γ=0.5, 0.01) B/C`、`V4 / V4_u0 / V4_S_corr` | 最纯净的上游单变量归因（`U0 × R1` 直接只读复用历史归档） |
| **轨道 C（下游读出叠加账）** | `U0` 与 `U*`（若 `U*=U0` 追加 `U_new*`）× **`R2_centered_sum_sqrt`**（若 `R* ∉ {R1, R2}` 追加 `R*`） | 同上全套标准化 GraphCPF 接口 + `V3-reg γ=0.01` 源折温度版 `_T` | 验证强主干 + 抗稀释基础头 + GraphCPF 适配的三层叠加效应 |

- **唯一预注册主模型声明**：**`(U*, R*) + V3-reg (γ=0.01, T*)`** 为本轮唯一预注册追分主模型（`ACC / AUC` 与无温度版逐图完全等价，`NLL` 经源折正温度校准），同步锁定 **`(U*, R*) + V3-reg (γ=0.5)`** 为无温度稳健主对照，**`U1_sum_sqrt_max + R1_mean + V3-reg (γ=0.01)`** 为最严格上游单变量预注册对照。绝不以目标成绩事后从轨道 A/B/C 挑模型替换主模型。

## 4. 无标签机理诊断、可执行双门槛与必报对比账

### 4.1 无标签与按边数分桶诊断（`reports/stage1b/diagnostic_summary.json`）
1. **零漂移与数值门禁**：`U0 × R0`、`U0 × R1`、`U0 × R1` 的 `M_ref / V3-reg / V4` 历史回放误差 `< 1e-6`；所有新主干 V4 路径的 Cholesky 恒等式与归一化残差须通过审批前无标签矩标定冻结门槛；全部 L-BFGS（基础头与 V4）执行与 `GraphCPF-v4` 相同的硬异常中止规则（`success=False`、`nit >= maxiter` 或 `NaN/Inf` 立即中止）。
2. **表示与读出几何诊断**：各上游主干在源/目标图上的节点范数 $\|h_v\|_2$ 分布、源尺度 $s_S$、各基础读出权重范数 $\|w_{\text{base}}\|_2$ 与目标 logit 幅度分布；`V3-reg` 的 $\|u\|_2$、$\psi$ 相对漂移与目标恢复 MSE；`V4` 的条件数、$p_S^c / p_{ST}^c$ 恢复 MSE 与未中心化 $D_s$ 有效秩（零能量记 `0.0 / null` 防 `NaN`）。
3. **排序 vs. 阈值分桶解剖（评分阶段输出，含 `U0` 与新主干）**：按各目标域无向边数三分位分桶，对全部核心模型（尤其针对三大缺口 `M3→M1`、`M2→M3`、`M3→M0`）统计桶内 ACC、ROC-AUC、预测正类率、FP/FN 计数及边数相关偏移，直接区分提分或残留缺口来自“排序改善”还是“阈值平移”。

### 4.2 独立评分、可执行双门槛与必报 7 笔对比账（`reports/stage1b/results_aggregate.json` & `REPORT.md`）
沿用 2,000 次源检查点聚类配对 bootstrap（种子 `81011`）、19 分层、ACC (%) / AUC (%) / NLL (nat)、95% CI 与方向/单元 W/T/L（容差 `1e-12`）。

- **可执行双门槛（唯一主裁决指标：全 12 方向宏 ACC；95% CI 跨零一律表述为“未观察到统计确定增益（区间跨零）”）**：
  - **门槛 1（上下游升级与适配叠加门槛）**：
    - 上游单变量主对比：`(U_k, R1) − (U0, R1)` 在 `R1` 基础头、`M_ref`、`V3-reg (γ=0.01 / 0.5) C`、`V4` 各层的配对宏 ACC；
    - 下游基础头叠加主对比：同主干下 `(U, R2) − (U, R1)` 及 `(U*, R*) − (U0, R1)` 的配对宏 ACC；
    - 适配兼容性确认：新主干上 `V3-reg (C − B)` 与 `V4 − M_ref / V4 − V4_S_corr` 的配对宏 ACC（确认抬高源表示后目标适配依然产生正向净增量而非被底座吞噬）。
  - **门槛 2（外部追分门槛）**：主模型 `(U*, R*) + V3-reg (γ=0.01, T*)` 相对历史 `U0 × R1` 最优 `V3-reg γ=0.01 (73.759%)` 的配对宏 ACC/AUC/NLL 差，以及相对 **DisRFM-H（`74.317%`）** 的跨协议宏 ACC 差距与三大缺口（`M3→M1`、`M2→M3`、`M3→M0`）压缩幅度。
- **必报 7 笔核心对比账**：
  1. **账 1（20 格基础热力图与池化单变量账）**：`U1 − U0`（换 `sum/√n`）、`U1 − U2`（预训练留 `max` 效应）、`U3 − U1`（纯 `sum` 效应）及 `R2 − R1`、`R2 − R3`（减 $\mu_S$ 去漂移效应）、`R4 − R2`；
  2. **账 2（轨道 B 上游单变量适配账）**：固定 `R1_mean`，`U1 / U2 / U3` 相对 `U0` 在 `M_ref`、`V3-reg γ=0.5 C`、`V3-reg γ=0.01 C`、`V4`、`V4_u0` 上的配对差；
  3. **账 3（轨道 C 下游叠加与主模型总账）**：锁参主模型 `(U*, R*)` 及 `R2` 叠加组合相对 `(U0, R1)` 历史最优 `V3-reg`、`V4` 与自身 `R1` 的配对差；
  4. **账 4（适配层净增量兼容账）**：各新底座上的 `V3-reg (C − B)`（含与旧主干 `C − B` 的差中差）以及 `V4 − M_ref`、`V4 − V4_S_corr`、`V4 − V4_u0`；
  5. **账 5（源折温度校准账）**：`V3-reg γ=0.01 + T*` 相对无温度 `γ=0.01`（断言 ACC/AUC 差精确为 `0.0`，验证 NLL 降幅）及相对 `V3-reg γ=0.5` 的 ACC/NLL 权衡；
  6. **账 6（按边数分桶诊断账）**：`M3→M1`、`M2→M3`、`M3→M0` 的排序 AUC 与预测正类率/FP/FN 改善对照；
  7. **账 7（外部社区标尺账）**：全部关键组合相对 DisRFM Table 22（`E 72.9167%` / `H 74.3167%` / `S 74.6833%`）在 19 分层上的跨协议 ACC 差距。

## 5. 四卡隔离执行、盲封存与审批前必经门禁

1. **四卡 Landlock 隔离与确定性**：物理卡按源一对一绑定（`M0→GPU 0, M1→GPU 1, M2→GPU 2, M3→GPU 3`，无 DDP），协调器禁读标签/源图/历史档，worker 仅读本源 `0600` 私有标签分片与只读图，同目录原子写防 `EXDEV`。全程强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、单线程 OMP/BLAS、`allow_tf32 = False`、`torch.use_deterministic_algorithms(True)`。`STAGE1A LOCK` 与 `BLIND FREEZE` 双摘要写入仓库外绝对路径；独立新进程执行 `score` 与 `verify`，确认 `INDEPENDENT VERIFY stage1b <sha256> units=36 rescored=True`。
2. **审批前必经两道门禁（均须通过并汇报后，方可申请正式运行审批）**：
   - **门禁 A（无标签预检与历史回放校验）**：`preflight` 通过 8 项数据 + 12 份历史报告 + 全部引用资产 SHA-256 校验；`U0 × R0 / R1` 的历史 `A_0 / A_mu / M_ref / V3-reg / V4` 36 单元回放误差 `< 1e-6`；
   - **门禁 B（必选单元测试 `tests/test_pooling_readout.py`，归档 `logs/unit_tests.log`）**：
     - **池化与 `amax` 反向传播单测**：逐图数值校验 `mean+max`、`sum/√n + max`、`sum/√n`、`sum` 前向与反向梯度（与逐图循环参考 `< 1e-6`，显式防 `segment_reduce max` bug），以及与 v1 同种子卷积层初始化逐比特一致；
     - **基础读出与零泄漏 Scale-Split 单测**：验证 `R2 / R3 / R4` 严格使用折内/源内等权 $\mu_S$、L-BFGS 解析梯度与硬异常中止，验证 Scale-Split 切分确定性与两步锁参规则边界；
     - **标量温度缩放不变性单测**：断言任意 $T > 0$ 下零阈值 ACC 与 ROC-AUC 差精确为 `0.0`，验证 1D 凸优化正确收敛；
     - **V3-reg 与 V4 标准化接口单测**：验证任意底座传入 `M_ref / V3-reg / V4` 时 `C_G` 保持原样、Cholesky 恒等式 `< 1e-12`、同源替换退化与 `u=0` 分离；
     - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端两阶段（Stage 1A → Stage 1B）Landlock 隔离、篡改拒绝与逐字节独立复算冒烟测试**。
