# GraphCPF-pool-readout 预注册实验设计（交叉核验定稿版）

> 版本：2026-12-11。本实验在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，严格逐任务 `K=0`）上保持 **2 层 `d=64` 逐节点 LayerNorm GINE** 与精确 2 层 cavity 算子不变，采用「**上游 4 臂 × 下游 5 基础读出全交叉（20 格） + 适配层十字正交解耦（`M_ref`、`V3-reg`、`V4`）**」架构，系统拆解预训练池化、冻结基础读出与目标条件适配各自对逼近 **DisRFM-H（74.3167%）** 的贡献。

## 1. 严格逐任务 `K=0` 口径、范围与历史只读锚点

- **严格逐任务 `K=0` 边界声明**：
  - 汇总 `M0–M3` 四域有标签验证结果来选全局 `(U*, R*)` 会让目标域作为其他源域时的标签间接参与模型选择，因此**绝不将跨源汇总选出的组合作为逐任务 `K=0` 主模型**；
  - 本实验将**固定先验组合 `U1_sum_sqrt_max + R2_centered_sum_sqrt + V3_g0p01_C`** 锁定为**严格逐任务 `K=0` 唯一主模型**，直接对照基线 `U0_mean_max + R1_mean + V3_g0p01_C`（同步附 `V3_g0p5_C` 稳健对照）；
  - 数据驱动选型轨采用**按单源独立锁定 `(U_s^*, R_s^*)`**：每个源域 $s \in \{\text{M0, M1, M2, M3}\}$ 仅用本源私有标签完成 Stage 1A 选型，同一源域的 3 个目标共享 `(U_s^*, R_s^*)`，严格保持逐任务 `K=0`。四域汇总的全局参考 `(U_global^*, R_global^*)` 仅作为开发附注记账，不作为主模型。
- **本轮严格隔离的非考察变量**：不升 3 层深度、不扩宽 `d=128`、不改图内共变算子 $\mathcal C_G(x,p)$ 分母与定义、不加一阶均值差分 $u_1^\top \overline{\delta p}_G$、不重扫 `lr_A` 或 V4 的 `C / τ`。
- **历史目录严格只读**：严禁修改 `GraphCPF-v1`、`GraphCPF-v1-diag`、`GraphCPF-v2`、`GraphCPF-v2-noedge`、`GraphCPF-v2-scale-tune`、`GraphCPF-v3`、`GraphCPF-v3-reg`、`GraphCPF-v4` 下任何文件。
- **启动前 `preflight` 强制核验的 12 份历史报告与 8 项无标签数据 SHA-256 锚点**（全部存在且文件 SHA-256 严格一致，缺档直接报错中止，不设缺失重建分支）：
  - `GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（只读复用 `U0_mean_max` 12 个检查点与 `source_ce` 轨迹）
  - `GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（只读核验历史 `A_mu` 与源坐标）
  - `GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`
  - `GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`
  - `GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`
  - `GraphCPF-v3/reports/blind_manifest.json`：`52c65d30c8d275d14a925bc3bd54bb1c19f87f3bdfea6ad98a7bb5e4fc86827f`（历史 `M_ref` 与 `B3_rho0 / C3_rho0`）
  - `GraphCPF-v3/reports/diagnostic_manifest.json`：`7c64be4fc14f10031b6734b34220e2646c6b0e7518f27c33f7a637686b1d5007`
  - `GraphCPF-v3-reg/reports/stage1a/cv_lock.json`：`fa478b4f557db8d6cf77c8b2643ba52d3229fbe478b0f72fca95d46adcc16e0f`
  - `GraphCPF-v3-reg/reports/stage1b/blind_manifest.json`：`41d282e45b30f162e16fd069b11c57f4c19af1e3f7ffcac9d77000f3135ff848`（历史 `locked_B/C` 与 `gamma_0.01_B/C`，`plan.json` 中显式锁定键名 `hist_v3_reg_gamma_0p01_B/C` 映射 `"gamma_0.01_B/C"`，严禁混淆 `"gamma_0.001_C"`）
  - `GraphCPF-v3-reg/reports/stage1b/diagnostic_manifest.json`：`16279fa2e4bddb81b26e89875e0e74eb900862f2cb7532889eb6dc13312cc31d`
  - `GraphCPF-v4/reports/blind_manifest.json`：`c068fe6a0e86a8496c9c46f20ecf76ed378eb99a84ff9045b5128d30c5c94053`（历史 `V4 / V4_u0 / V4_S_corr / V4_ST_corr`）
  - `GraphCPF-v4/reports/diagnostic_manifest.json`：`42f0511f6a21418715fe2fdee5fe47ec890b7c0be53693618b239411f493f8e9`
  - Mutagenicity 8 项无标签原始数据与域索引文件 SHA-256（复用 `GraphCPF-v4/configs/plan.json`）。

## 2. 上游 4 臂、下游 5 基础读出与双路径精度规范

### 2.1 上游 4 臂源端预训练池化（2 层 `d=64` 逐节点 LayerNorm GINE）

严格复刻 `GraphCPF-v1` 的 2 层 `d=64` GINE 结构与源训练配方（`LayerNorm`, `ReLU`, `eps=0`, `AdamW(lr=1e-3, weight_decay=1e-4)`, 无 scheduler, `batch_size=64`, `epochs=200`, CE 损失, 固定末轮, 种子 `0, 1, 2`）。**强制锁定同形状参数（节点/边嵌入层与两层 GINE MLP）在同 `(source, seed)` 下的初始化顺序及 200 轮训练批次顺序与 `v1` 完全一致**，仅修改池化函数与原生线性头 `C0` 输入维度：

| 上游臂标识 | 池化公式（图节点数 $n = |V_G| \ge 1$） | `C0` 维度 | 资产来源与归因口径 |
| --- | --- | :---: | --- |
| **`U0_mean_max`** | $\big[\frac{1}{n}\sum_v h_v,\; \max_v h_v\big]$ | `128 → 2` | 只读复用 `GraphCPF-v1` 12 个检查点与 `source_ce`（不重训） |
| **`U1_sum_sqrt_max`** | $\big[\frac{1}{\sqrt{n}}\sum_v h_v,\; \max_v h_v\big]$ | `128 → 2` | 本轮新训（12 检查点）；与 `U0` 维度相同，`U1 − U0` 为最干净池化单变量对照 |
| **`U2_sum_sqrt`** | $\frac{1}{\sqrt{n}}\sum_v h_v$ | `64 → 2` | 本轮新训（12 检查点）；`U1 − U2` 同时移除 Max 并改变 `C0` 维度，统一记为**「移除 Max 分支的训练总效应」** |
| **`U3_sum`** | $\sum_v h_v$ | `64 → 2` | 本轮新训（12 检查点）；纯计数上限臂，保持 `lr=1e-3` 不暗调超参，若出现 `NaN/Inf` 立即中止报错并记账 |

- **防 `segment_reduce max` 反向传播 Bug**：`U1` 的 `max` 池化**必须使用 `torch.stack([chunk.amax(dim=0) for chunk in node_repr.split(sizes, dim=0)], dim=0)`**，严禁调用 `torch.segment_reduce(..., "max")`。主干训完冻结后，按该主干与当前源域按图等权计算统一源坐标 $(\bar q_S, \mu_S, s_S)$（$s_S \ge 10^{-6}$）与精确 2 层 cavity 缓存 $(x_v, z_v)$。

### 2.2 拆开「历史回放路径」与「本轮新拟合对照路径」（下游 5 基础读出）

历史 `GraphCPF-v2` 拟合 `A_mu` 时使用了 `ftol=1e-12` 且未显式指定 `gtol`，与本轮统一求解器可能在不同数值位置停机，因此强制分离两条路径：
1. **历史回放验收路径（`hist_replay_*`）**：只读加载 `v1` 检查点、`v2` 归档 Mean 头与坐标、`v3` 归档 `M_ref` 权重与历史预测实际前向，验收 `U0+R0`（比对 `logit_1 − logit_0`）、`U0+R1`（`A_mu`）、`M_ref`、`V3-reg`、`V4` 36 单元误差 `< 1e-6`。
2. **本轮新拟合公平对照路径（20 格全统一）**：全部 4 上游 × 5 基础读出（**包含新拟合一份 `U0_mean_max + R1_mean`**）均使用本轮同一 `float64` 解析梯度 L-BFGS（`C=1`，求和 BCE + $\frac{1}{2}\|w\|_2^2$，自由截距不惩罚，`maxiter=1000, ftol=1e-12, gtol=1e-6`，`success=False` / `nit >= maxiter` / `NaN/Inf` 硬中止），并将新拟合 `U0+R1` 相对历史 `A_mu` 的数值差异单列报告。

| 下游臂标识 | 图级特征 $\phi(G)$ 或分数定义 | 尺度对齐与归因命名 |
| --- | --- | --- |
| **`R0_A0`** | 原生端到端 `C0` 输出 `logit_1 − logit_0` | 无额外拟合 |
| **`R1_mean`** | $\phi_{\mathrm{R1}}(G) = \frac{1}{n}\sum_{v\in V_G} h_v$ | 原生尺度拟合；轨道 B 固定参照 |
| **`R2_centered_sum_sqrt`** | $\phi_{\mathrm{R2}}(G) = \frac{1}{\sqrt{n}}\sum_{v\in V_G} (h_v - \mu_S)$ | 仅在当前单源计算 RMS 标量 $s_{\phi,S} = \max(10^{-6}, \sqrt{\frac{1}{64|\mathcal S|}\sum_{G\in\mathcal S}\|\phi(G)\|_2^2})$，乘以常数 $s_{\mathrm{R1},S}/s_{\phi,S}$ 对齐总体能量（保留完整 $\sqrt{n}$ 跨图比例）；`R2 − R1` 称**「基础读出配方总效应」** |
| **`R3_raw_sum_sqrt`** | $\phi_{\mathrm{R3}}(G) = \frac{1}{\sqrt{n}}\sum_{v\in V_G} h_v$ | 各自 RMS 对齐；`R2 − R3` 称**「中心化配方总效应」**。在轨道 A 另附零成本辅助对照 **`R3_shared_scale`**（复用 `R2` 的同一缩放常数 $s_{\mathrm{R1},S}/s_{\mathrm{R2},S}$）以进一步隔离中心化本身 |
| **`R4_centered_sum`** | $\phi_{\mathrm{R4}}(G) = \sum_{v\in V_G} (h_v - \mu_S)$ | 同 `R2` 口径源 RMS 能量对齐至 `R1` |

### 2.3 标准化 GraphCPF 适配接口（共变 $\mathcal C_G$ 保持原样）

对任意进入轨道 B 或轨道 C 的 `(U, R)` 底座组合，**所有源参考资产均严格按 `(U, R, source, seed)` 独立索引并训练**（换上游或换基础头均重新建立 `M_ref`，同一源参考跨 3 个目标复用），共变算子 $\mathcal C_G(x,p)$ 保持两步平移中心化与总体分母 $k_G$（$k_G < 2$ 置零）不变：
1. **`M_ref`**：按 `(U, R, source, seed)` 独立训练 100 轮共享源参考（`64→112→64` 无偏置 GELU 残差 MLP，$\lambda=0.1$，`AdamW(1e-3 → 1e-5)`），得 $m_{\mathrm{ref}}^{(U,R)}(G) = m_{\mathrm{base}}^{(U,R)}(G) + w_S^\top \mathcal C_G(x, p_S)$；
2. **`V3_g0p5_B / V3_g0p5_C`**：`V3-reg` 稳健配方（$\rho=0, \lambda=0.1, \mathrm{lr}_A = 10^{-3} \to 10^{-5}, \gamma_u = 0.5$，100 轮同预算对称 B/C）；
3. **`V3_g0p01_B / V3_g0p01_C`**：`V3-reg` 轻正则主配方（同上，$\gamma_u = 0.01$，命名统一使用 `g0p01` 防与历史 `0.001` 混淆）；
4. **`V4` 闭式完整三角归因包**：复用本组合 `M_ref`，**保留本轮基础头 + `M_ref` 的自然 `float64` 精度**（不为了迁就历史 FP32 回放把新拟合的 `float64` 基础头降回 `float32`），统计路径全程 `float64` + 精确 `erf` GELU + 先 Cholesky 分解后求解（$\tau=10^{-3}, C=1$，并按审批前无标签矩标定冻结恒等式/归一化残差门槛），同步产出 **`V4`、`V4_u0`、`V4_S_corr`、`V4_ST_corr`**（严格区分 `V4 − M_ref` 为增量分支总效应、`V4_ST_corr − V4_S_corr` 为同修正接口目标输入效应，绝不与 `V3 C−B` 混称）。
5. **源折标量温度校准 NLL 附账（`V3_g0p01_C_T`，仅挂主组合与基线）**：仅对严格 `K=0` 主组合 **`U1 + R2`** 与历史基线 **`U0 + R1`** 拟合正标量温度 $T_s^* \in [0.1, 10.0]$，输出 $m_{\mathrm{target}} / T_s^*$。**宏 ACC 主裁决一律使用未缩放的 `V3_g0p01_C`**，温度版仅作 NLL 附账，并单测校验预测类别（处理精确零并列）与排序（AUC）一致。

## 3. 两阶段流水线、算力预算与三轨正交矩阵

### 3.1 显式算力预算（4 张 RTX 3090 按源并行，审批前须汇报实测微基准耗时）

| 阶段 | 训练/计算规模 | 单卡负载（4 卡按源并行） |
| --- | --- | --- |
| **Stage 1A（单源跨尺度 CV）** | 4 上游 × 4 源 × 3 种子 × 2 边数半折 = **96 个半源 2 层 GINE**（每折 ~542 图 × 200 轮）+ 折内基础头 L-BFGS | 每卡 24 个半源 GINE + 折内 L-BFGS |
| **Stage 1A（温度 OOF，仅 2 组合）** | 仅对 **`U1+R2`** 与 **`U0+R1`** 在冻结全源主干上跑单源分层 5 折 OOF（折内重拟合基础头、`M_ref` 与 `V3_g0p01_B`）= 2 × 4 × 3 × 5 = **120 次轻量适配** | 每卡 30 次 100 轮轻量适配（避免全组合 240–480 次爆炸） |
| **Stage 1B（全源主干 + 三轨封存）** | 3 新上游（`U1/U2/U3`）× 4 源 × 3 种子 = **36 个全源 2 层 GINE**（`U0` 复用 `v1`）+ 轨道 A（20 格+`R3_shared_scale`）+ 轨道 B（4 组）+ 轨道 C（`U0+R2`、`U1+R2` + 单源锁定去重，每源至多 1–2 个额外组合） | 每卡 9 个全源 GINE + 6–8 组标准化 `M_ref / V3-reg / V4` 适配 |

### 3.2 Stage 1A：按单源独立锁参（严格逐任务 `K=0`）与温度标定（`stage1a/cv_lock.json`）

在 4 张 RTX 3090 上按源隔离执行（Landlock 禁读目标图与目标标签）：
1. **单源两半边数切分端到端 CV**：对每个源域 $s \in \{\text{M0..M3}\}$，按无向边数升序排列（同边数按 graph ID 升序破平），均分为小半 `Low` 与大半 `High`。在 `(s, seed) × {Low→High, High→Low}` 上，于训练半区**从头重训** 4 个上游 2 层 GINE（200 轮同配方），冻结后在训练半区计算 $\mu_s^{\mathrm{fold}}$、RMS 标量与全部基础头 `R1..R4`，在留出半区评估 ACC 与 NLL（每源 3 种子 × 2 折 = 6 折等权汇总）。
2. **单步 16 格独立锁参规则**：在每个源域 $s$ 内，直接在全部 16 格 `(U ∈ {U0..U3}, R ∈ {R1..R4})` 中取 6 折最高 ACC 减 `0.15 pp` 容差生成**一次**候选集，在候选集内取最低 NLL（精确并列按固定键序 `U1 > U2 > U0 > U3` 优先，再 `R2 > R1 > R3 > R4` 破平），唯一锁定本源配方 **`(U_s^*, R_s^*)`**（同一源域 3 个目标共享，100% 满足逐任务 `K=0`）。同时按相同单步规则在报告附注中记录四域汇总参考 `(U_global^*, R_global^*)`（不作主模型）。
3. **主组合与基线温度标定**：仅在冻结全源主干下的 `U1+R2`（主组合）与 `U0+R1`（基线）上，按单源分层 5 折（种子 `81011`）折内重拟合基础头、`M_ref` 与 `V3_g0p01_B`，对 5 折合并的留出源 `B` logits 经 1D 凸优化（`L-BFGS-B`，$T \in [0.1, 10.0]$，即 $\log T \in [\ln 0.1, \ln 10.0]$，最小化留出源 BCE 求和）按 `(s, seed)` 拟合正标量温度 $T_{s,\mathrm{seed}}^* \in [0.1, 10.0]$（同步记录单源合并温度 $T_s^*$）。输出 `reports/stage1a/cv_lock.json` 及仓库外摘要 `STAGE1A LOCK <sha256>`。

### 3.3 Stage 1B：三轨正交全 36 单元盲封存（绑定 `STAGE1A LOCK`）

| 轨道 | 覆盖组合 | 评测内容 |
| --- | --- | --- |
| **轨道 A（基础全交叉）** | 4 上游 (`U0..U3`) × 5 基础头 (`R0..R4`) + 4 上游 × `R3_shared_scale`（共 24 格，另附 `U0` 历史回放校验） | 纯基础读出（无阶段 S/A），拆清池化、中心化与 RMS 缩放 |
| **轨道 B（上游单变量适配）** | `U0, U1, U2, U3` × 固定 **`R1_mean`**（全部用本轮统一基础头，并保留 `U0` 历史回放对照） | 完整 `M_ref`、`V3_g0p5_B/C`、`V3_g0p01_B/C`、`V4 / V4_u0 / V4_S_corr / V4_ST_corr` |
| **轨道 C（主组合 + 下游叠加 + 单源选型）** | **`U1+R2`**（唯一严格 `K=0` 主模型）、**`U0+R2`**（旧主干换新头），以及各源独立锁定的 **`(U_s^*, R_s^*)`**（与轨道 B/C 已有组合按 `(U, R, source)` 自动去重） | 全套适配接口 + 仅对 `U1+R2` 与 `U0+R1` 附 `V3_g0p01_C_T` 温度校准 NLL 附账 |

## 4. 独立评分、可执行三道门槛、必报 6 笔对比账与 `score` 进程分桶规则

沿用 2,000 次按源检查点聚类配对 bootstrap（种子 `81011`）、19 分层、ACC (%) / AUC (%) / NLL (nat)、95% CI 与方向/单元 W/T/L（容差 `1e-12`）。

### 4.1 可执行三道门槛（每道指定唯一主比较；跨零一律称“未观察到统计确定增益”）
- **唯一主裁决指标**：全 12 方向等权宏 ACC；配对 95% CI **下界严格大于 0** 方可宣布增益，触零或跨零一律表述为**「未观察到统计确定增益（区间跨零）」**，严禁事后改用 AUC 或 NLL 替代宣布通过。
- **门槛 1（上游单变量池化抬升）**：
  - **唯一主比较**：轨道 B 固定 `R1_mean` 下的 **`(U1, R1, V3_g0p01_C) − (U0, R1, V3_g0p01_C)`**；
  - *解释性对照*：`U2 / U3` 相对 `U0`、`U1 − U2`（移除 Max 分支的训练总效应）、`U3 − U2`，以及在 `R1 / M_ref / V3_g0p5_C / V4` 各层的配对差。
- **门槛 2（严格 `K=0` 主组合总升级与目标适配兼容性）**：
  - **唯一主比较**：**`(U1, R2, V3_g0p01_C) − (U0, R1, V3_g0p01_C)`**（均用本轮未缩放输出，100% 严格逐任务 `K=0`）；
  - *解释性对照*：同主干 `R2 − R1`、`R2 − R3`、单源锁定 `(U_s^*, R_s^*)`、完整四级链 `R_j → M_ref − R_j → C − M_ref → C − B`、差中差 `(C−B)_new − (C−B)_old`，以及 `V4` 的 `V4 − M_ref / V4 − V4_S_corr / V4_ST_corr − V4_S_corr`。
- **门槛 3（外部社区标尺位置）**：
  - 将严格 `K=0` 主模型 **`U1 + R2 + V3_g0p01_C`** 的 12 方向宏 ACC 点估计与公开均值 **`DisRFM-H (74.3167%)`** 直接比较（点估计 $\ge 74.3167\%$ 报告**「达到公开标尺」**，不构造跨协议伪配对 CI），同步列出 `V3_g0p5_C`、单源锁定 `(U_s^*, R_s^*)` 与 `V4 / V4_u0` 的跨协议距离。

### 4.2 必报 6 笔核心对比账（`reports/stage1b/results_aggregate.json` & `REPORT.md`）
1. **账 1（20 格基础读出全交叉账）**：`U1/U2/U3 − U0`（固定 `R1`）、`U1 − U2`（移除 Max 分支的训练总效应）、`U3 − U2`、`R2 − R1`（基础读出配方总效应）、`R2 − R3`（中心化配方总效应）、`R2 − R3_shared_scale`（共用缩放常数的纯中心化效应）、`R4 − R2`，并单列本轮新拟合 `U0+R1` 相对历史归档 `A_mu` 的差异；
2. **账 2（轨道 B 上游单变量适配账）**：固定 `R1_mean`，`U1 / U2 / U3` 相对 `U0` 在 `R1`、`M_ref`、`V3_g0p5_C`、`V3_g0p01_C`、`V4`、`V4_u0` 上的配对差；
3. **账 3（轨道 C 严格 `K=0` 主模型与单源选型叠加账）**：`U1+R2`、`U0+R2` 与单源独立锁定 `(U_s^*, R_s^*)` 相对 `U0+R1` 及各自 `R1` 的全链条配对差（附注四域汇总参考 `(U_global^*, R_global^*)`）；
4. **账 4（四级递进拆解与目标适配差中差账）**：每个适配组合完整报告 `R_j`、`M_ref − R_j`、`C − M_ref`、`C − B`、`V4 − M_ref`（总增量效应）、`V4 − V4_S_corr`、`V4_ST_corr − V4_S_corr`（同修正接口目标输入效应）、`V4 − V4_ST_corr`、`V4 − V4_u0`，并重点报告新组合相对 `U0+R1` 的 **`(C−B)_new − (C−B)_old`** 差中差；
5. **账 5（主组合与基线温度校准 NLL 附账）**：`U1+R2` 与 `U0+R1` 的 `V3_g0p01_C_T` 相对未缩放 `V3_g0p01_C`（验证预测类别与排序一致，评估 NLL 降幅）及相对 `V3_g0p5_C` 的 ACC/NLL 权衡；
6. **账 6（DisRFM Table 22 外部标尺与独立 `score` 进程边数分桶账）**：全部关键模型相对 `DisRFM-E (72.9167%) / H (74.3167%) / S (74.6833%)` 的 19 分层 ACC 差距，以及三大缺口方向（`M3→M1`、`M2→M3`、`M3→M0`）的分桶解剖。

### 4.3 目标边数分桶与翻转率硬规则（严格仅在盲封存后的独立 `score` 进程中计算）
- **标签边界**：目标桶内 AUC、真实正类率、FP/FN 与正确翻转统计**仅允许在 `BLIND FREEZE` 完成后的独立 `score` 进程中读取目标标签计算**，盲阶段严禁触碰目标标签；
- **确定性三分桶与并列破平**：对目标域全图按无向边数升序排列，**边数相同按 graph ID 升序破平**，使用 `np.array_split(ordered_ids, 3)` 确定性切分为低/中/高 3 个边数桶；
- **单类别桶防 `NaN`**：若某桶内目标真实标签仅含单一类别，该桶 `ROC-AUC` 严格记录为 `null`（严禁输出 `NaN` 破坏 JSON 复算）；
- **共同近阈值翻转集合**：对任意对比 `New vs Old`（如 `U1+R2 vs U0+R1`、`R2 vs R1`），固定定义共同近阈值集合为旧模型满足 $|m_{\mathrm{old}}(G)| \le 0.5$ 的图集合，在该共同集合内报告样本数、预测类别翻转率、错转对数、对转错数及净正确翻转数。

## 5. 四卡隔离执行、盲封存与审批前必经门禁

1. **硬件与 Landlock 隔离**：4 张 RTX 3090 一对一按源绑定（`M0→GPU 0, M1→GPU 1, M2→GPU 2, M3→GPU 3`，无 DDP），Linux Landlock ABI ≥ 3 隔离（协调器禁读标签/源图/历史档，单源 worker 仅读本源 `0600` 私有标签分片与只读无标签目标图，同目录原子写防 `EXDEV`）。全程强制 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、单线程 OMP/BLAS、`allow_tf32 = False`、`torch.use_deterministic_algorithms(True)`。`STAGE1A LOCK` 与 `BLIND FREEZE` 双摘要写入仓库外绝对路径；独立新进程执行 `score` 与 `verify` 确认 `INDEPENDENT VERIFY stage1b <sha256> units=36 rescored=True`。
2. **审批前必经两道门禁（均须通过并向用户汇报实测耗时估算后，方可申请正式运行审批）**：
   - **门禁 A（无标签预检、历史回放与微基准耗时估算）**：`preflight` 核验 8 项数据 + 12 份历史报告 + 全部引用资产文件 SHA-256（缺档报错）；历史回放路径验收 `U0` 的 `A_0 / A_mu / M_ref / V3-reg / V4` 36 单元误差 `< 1e-6`；在 1 个源域实测单 GINE（200 轮）与单单元适配墙钟耗时，换算汇报 Stage 1A（96 半源 GINE + 120 折内温度适配）与 Stage 1B（36 全源 GINE + 轨道 A/B/C）的总预计墙钟时间；
   - **门禁 B（必选单元测试 `tests/test_graphcpf_pool_readout.py`，归档 `logs/unit_tests.log`）**：
     - **池化、`amax` 反向传播与同初始化单测**：验证 `U1` 并列最大值梯度均匀拆分（防 `segment_reduce("max")` bug），核验 `U1/U2/U3` 前向/反向与逐图参考误差 `< 1e-6`，验证 `U0/U1/U2/U3` 同形状卷积层参数初始化与批次顺序逐比特一致；
     - **双路径精度、基础读出与 RMS 对齐单测**：验证 $\mu_S$ 与 RMS 标量仅依赖源图、解析梯度有限差分误差 `< 1e-7`、L-BFGS 失败/超步/非有限值硬中止、对齐后源 RMS 严格等于 `R1`、`R3_shared_scale` 与 `R2` 共享缩放常数，以及历史回放路径与新拟合路径清晰分离；
     - **单源独立 `K=0` 锁参与温度保序单测**：验证 Stage 1A 边数切分折内重训零泄漏（修改其他源或目标不改变本源 `(U_s^*, R_s^*)`）与一步 16 格容差锁参边界；验证任意 $T > 0$ 下 `V3_g0p01_C_T` 预测类别（含精确零边界）与 ROC-AUC 与未缩放版严格一致；
     - **V4 双路径、Cholesky 恒等式与 `score` 分桶防 `NaN` 单测**：验证新底座下 `M_ref` 按 `(U, R, source, seed)` 独立索引、V4 保留基础头 `float64` 精度与精确 `erf` GELU、Cholesky 恒等式 `< 1e-12`、目标分桶并列破平、单类别桶 AUC 记 `null`（零 `NaN`）与共同近阈值集合定义；
     - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端两阶段（Stage 1A → Stage 1B）Landlock 隔离、篡改拒绝与逐字节独立复算冒烟测试**。
