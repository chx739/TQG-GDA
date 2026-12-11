# GraphCPF-v4 预注册实验设计

> 版本：2026-12-11（审批前定稿版）。严格依据原样归档的 [`GraphCPF_v4_Design_CN.md`](GraphCPF_v4_Design_CN.md) 制定，补齐「目标输入 / 差分相减 / 学习 $u$ / $w_{\mathrm{ref}}$ 偏置」闭环归因对照、双路径精度规范、无标签矩预跑标定门槛、L-BFGS 异常裁决、源支持诊断与全链路零泄漏四卡盲封存门禁。

## 1. 范围、历史只读锚点与共享源参考复用

- **核心检验边界**：本轮聚焦验证**在固定源坐标与固定源隐藏基底上，闭式估计的目标条件算子差分能否通过源监督低维读出产生有效的图级目标信号**，并同时以独立门槛评估其相对历史 `V3-rho0`、`V3-reg` 与公开 `DisRFM-H` 的位置；因历史 V3 同时更新了隐藏层 $W_1$ 并采用不同的优化过程，本轮不把与历史 V3 的直接比较过度解读为“同基底下分阶段优于联合训练”的因果证明。所有配对对比（例如 `V4 − V4_no_wref`）均按**各自规则重新拟合后的总效应**解释。
- **基准与单元**：Mutagenicity Edge Shift 固定四域（4,337 张图：`M0–M2` 各 1,084 张，`M3` 为 1,085 张），全 12 个有向方向 × 3 种子（0、1、2）= **36 个配对单元**，目标训练标签预算 `K=0`，不新增验证集，不做目标域选参。
- **历史目录与设计原稿严格只读**：严禁修改 `GraphCPF-v1`、`GraphCPF-v1-diag`、`GraphCPF-v2`、`GraphCPF-v2-noedge`、`GraphCPF-v2-scale-tune`、`GraphCPF-v3`、`GraphCPF-v3-reg` 下任何文件，且严禁修改本目录 `docs/GraphCPF_v4_Design_CN.md`。
- **启动前 `preflight` 强制核验的 SHA-256 锚点**：
  - `GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（12 个冻结 2 层 `d=64` GINE 主干）
  - `GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（源 Mean 头与源统计坐标）
  - `GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`
  - `GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`
  - `GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`
  - `GraphCPF-v3/reports/blind_manifest.json`：`52c65d30c8d275d14a925bc3bd54bb1c19f87f3bdfea6ad98a7bb5e4fc86827f`（**只读锚定并复用 12 个共享源参考 $M_{\mathrm{ref}} = (p_{\mathrm{ref}}, w_{\mathrm{ref}})$ 及历史 `M_ref / B3_rho0 / C3_rho0` logits**）
  - `GraphCPF-v3/reports/diagnostic_manifest.json`：`7c64be4fc14f10031b6734b34220e2646c6b0e7518f27c33f7a637686b1d5007`
  - `GraphCPF-v3-reg/reports/stage1a/cv_lock.json`：`fa478b4f557db8d6cf77c8b2643ba52d3229fbe478b0f72fca95d46adcc16e0f`
  - `GraphCPF-v3-reg/reports/stage1b/blind_manifest.json`：`41d282e45b30f162e16fd069b11c57f4c19af1e3f7ffcac9d77000f3135ff848`（**只读核验历史 `locked_B / locked_C`（`γ=0.5`）与 `gamma_0.01_C` 参照 logits**）
  - `GraphCPF-v3-reg/reports/stage1b/diagnostic_manifest.json`：`16279fa2e4bddb81b26e89875e0e74eb900862f2cb7532889eb6dc13312cc31d`
  - Mutagenicity 8 项无标签原始数据与域索引文件的 SHA-256 锚点（复用 `GraphCPF-v3/configs/plan.json`）。
- **共享源参考与历史预测的严格存在要求**：本轮在已有归档资产上运行，**不设本地缺失时重建 Stage S 的回退分支**（不影响设计稿 §3.2 面向无历史资产时的通用准备条款）。`preflight` 强制校验 12 个共享源参考文件、36 单元历史盲预测与全部清单均存在且**文件 SHA-256 与历史清单精确一致**；任意缺档或哈希不匹配立即报错中止。同一源参考面向 3 个目标域共享，源矩 $(A_S, R_S)$ 与源解 $\Theta_S$ 亦按 `(source, seed)` 仅计算一次。
- **历史参照键名无歧义映射**（须在 `configs/plan.json` 中显式固定来源清单与来源键）：
  - `A_0`、`A_mu`、`M_ref`、`hist_v3_B3_rho0`（源键 `B3_rho0`）、`hist_v3_C3_rho0`（源键 `C3_rho0`）来自 `GraphCPF-v3`；
  - `hist_v3_reg_locked_B`（源键 `locked_B`）、`hist_v3_reg_locked_C`（源键 `locked_C`）、**`hist_v3_reg_gamma_0p01_C`（源键 `"gamma_0.01_C"`，73.759142%，严禁与 `"gamma_0.001_C"` 73.771917% 混淆）** 来自 `GraphCPF-v3-reg`。

## 2. 双路径精度规范与数值验收规则

严格遵循 `GraphCPF_v4_Design_CN.md` §3.4–3.10，并明确固化以下数值与异常裁决规则：

1. **严格分离「历史 `M_ref` 回放路径」与「V4 `float64` 统计路径」**：
   - **历史分类回放路径**：分类偏置 $m_{\mathrm{ref}}(G)$（以及空域、单图 $k_G < 2$ 精确回退分数）严格沿用 `GraphCPF-v3` 历史 `float32` 推理路径复算，并验收 36 单元目标回放相对历史 `M_ref` logits 的最大绝对误差 `< 1e-6`；验收通过后再提升至 `float64` 作为 L-BFGS 偏置与最终分数基准，避免将统计精度变更混入基线。
   - **V4 `float64` 统计路径**：仅在进入 V4 统计阶段后，将冻结节点表示 $(x_v, z_v)$ 与 `M_ref` 权重 $(W_{1,\mathrm{ref}}, W_{2,\mathrm{ref}}, w_{\mathrm{ref}})$ 提升至 `float64`，显式使用**精确 GELU（`approximate="none"`，即 `erf` 精确定义，严禁 `tanh` 近似）** 计算 $t_v = \operatorname{GELU}(W_{1,\mathrm{ref}} z_v)$、$(\mu_t, s_t)$、$\phi_v \in \mathbb R^{113}$、$e_v = x_v - (z_v + W_{2,\mathrm{ref}} t_v)$、图均衡矩 $(A_S, R_S, A_T, R_T)$、对称化 $A \leftarrow \frac{1}{2}(A + A^\top)$、Cholesky 线性求解、图内共变（沿用「先减首节点再减均值」两步平移中心化，$k_G < 2$ 严格置零）以及 64 维 L-BFGS 优化。
2. **显式先 Cholesky 分解再求解**：对对称正定矩阵 $M = A + \tau I_{113}$ 先计算下三角 Cholesky 因子 $L = \operatorname{cholesky}(M)$，再解 $L L^\top \Theta = R$（严禁把原矩阵 $M$ 直接传入要求三角因子的 `cholesky_solve` 接口）；若分解失败直接抛错中止，不静默降级。
3. **正规方程残差恒等式——审批前无标签矩预跑标定正式门槛**：
   - 对每个单元、每个 $\tau \in \{10^{-3}, 10^{-2}, 10^{-1}\}$，独立计算正规方程残差形式：
     $$\Delta\Theta_{\mathrm{id}} = \frac{1}{2}(A_{ST} + \tau I_{113})^{-1}\big[R_T - (A_T + \tau I_{113})\Theta_S\big]$$
     同时计算最大绝对差 $\max|\Delta\Theta - \Delta\Theta_{\mathrm{id}}|$ 与归一化正规方程残差 $\|M\Theta - R\|_F / (\|M\|_F\|\Theta\|_F + \|R\|_F)$。
   - 因浮点误差受真实矩条件数与解量级影响，**正式运行审批前必须先在 36 单元 × 3 个 $\tau$ 的无标签图池上执行一次无标签矩预跑**，记录实测条件数、最大绝对差与归一化残差，据此在 `configs/plan.json` 中冻结正式验收门槛（例如不劣于实测上界的合理安全余量，且归一化残差须 `< 1e-12`）；合成良态单测中仍执行严格 `< 1e-12` 校验。
4. **解析梯度 L-BFGS 与明确异常裁决**：
   - 64 维强凸目标 $\sum_{i=1}^{N_S}\operatorname{BCEWithLogits}(\text{offset}_i + d_i^\top u, y_i^S) + \frac{1}{2C}\|u\|_2^2$（默认 $C=1$，**按样本求和 BCE**，不加自由截距，$u_0=0$）必须使用稳定 `logaddexp(0, m) - y * m` 与**手写精确解析梯度**（`D_s.T @ (sigmoid(m) - y) + u / C`），配置 `maxiter=1000`、`ftol=1e-9`、`gtol=1e-6`，严禁数值有限差分。
   - **硬裁决规则（零临场自由裁量）**：
     - `success == True`（含因 `gtol` 或 `ftol` 正常收敛停机）且 $u$ 与末步梯度全部有限 → **通过**，并在诊断中完整记录 `success / status / message / nit / grad_inf_norm / obj_value`；
     - `success == False`、达到迭代上限 `nit >= maxiter`，或解 / 目标值 / 梯度出现任意 `NaN/Inf` → **立即报错中止**，严禁继续写入盲预测或生成盲清单。
5. **精确退化边界**：若源域或目标域无任何有效中心（$|\mathcal D^+| = 0$），直接返回历史推理路径的冻结源预测 $m_{\mathrm{ref}}$；单图 $k_G = 1$ 参与矩累积、$k_G = 0$ 跳过矩累积，但所有 $k_G < 2$ 的图在图级共变中严格置零。

## 3. 预注册实验矩阵（全 36 单元严格配对）

> **防选择偏差纪律**：本实验唯一锁定的主模型是严格遵循设计稿 §3.11 默认配置的 **`V4`**（$\tau = 10^{-3},\; C = 1.0$，1:1 混合，含 $w_{\mathrm{ref}}$ 偏置）。其余核心归因对照用于拆解机制因果；$C$ 与 $\tau$ 灵敏度面板仅用于排查特征平方缩放效应与小图源域病态条件数，**绝不以目标成绩事后改写主模型**。

### 3.1 主模型与 4 组核心归因对照（均 $\tau = 10^{-3},\; C = 1.0$）

| 组别 | 模型标识 | 图级表示 $d(G)$ | 分类读出 $m(G)$ | 回答的核心归因问题 |
| --- | --- | --- | --- | --- |
| **唯一主模型** | **`V4`** | $d_{S,T}(G) = \mathcal C_G(x, \Delta\Theta^\top \phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}} + u)^\top d_{S,T}$ | 固定首版配置的完整表现 |
| **归因 1（纯源修正）** | **`V4_S_corr`** | $d_{S,\mathrm{corr}}(G) = \mathcal C_G(x, \Theta_S^\top \phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}} + u)^\top d_{S,\mathrm{corr}}$ | 同容量纯源统计修正（源判别–统计纠偏项）是否已足够（设计稿 §3.12 必报参照） |
| **归因 2（源目标直接修正）** | **`V4_ST_corr`** | $d_{ST,\mathrm{corr}}(G) = \mathcal C_G(x, \Theta_{ST}^\top \phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}} + u)^\top d_{ST,\mathrm{corr}}$ | 形成三角对照：与 `V4_S_corr` 拆清**引入目标输入**的净效应；与 `V4` 拆清**减去 $\Theta_S$** 的净效应 |
| **归因 3（冻结 $u=0$）** | **`V4_u0`** | $d_{S,T}(G)$ | $m_{\mathrm{ref}} + w_{\mathrm{ref}}^\top d_{S,T}$ | 固定同一 $d_{S,T}$，拆出学习新读出 $u$ 的净贡献（`V4 − V4_u0`） |
| **归因 4（无 $w_{\mathrm{ref}}$ 偏置）** | **`V4_no_wref`** | $d_{S,T}(G)$ | $m_{\mathrm{ref}} + u^\top d_{S,T}$ | 检验去掉 $w_{\mathrm{ref}}^\top d_{S,T}$ 偏置并重拟合 $u$ 后的总效应 |

### 3.2 轻量灵敏度面板（不修改主模型，仅作机制诊断）
- **双向 $C$ 正则谱（固定 $\tau = 10^{-3}$，沿用同一 $d_{S,T}$）**：`V4_C0.01`（$C=0.01$）、`V4_C0.1`（$C=0.1$）、`V4_C10`（$C=10.0$），与主模型 `V4`（$C=1.0$）及 `V4_u0`（$C\to 0$）构成双向谱，排查 $|u^{*\top} d| \propto C N_S \sigma_d^2$ 导致的过强压死或过弱过拟合。
- **岭系数 $\tau$ 敏感性（固定 $C = 1.0$）**：`V4_tau1e-2`（$\tau = 10^{-2}$）、`V4_tau1e-1`（$\tau = 10^{-1}$），与主模型 `V4`（$\tau = 10^{-3}$）对照，检查小图源域（尤其 `M3`）是否存在协方差矩阵病态放大；同步记录对应 `V4_tau*_u0` 与 `V4_tau*_S_corr`。
- **同步只读归档的历史静态参照**：`A_0`、`A_mu`、`M_ref`、`hist_v3_B3_rho0`、`hist_v3_C3_rho0`、`hist_v3_reg_locked_B`、`hist_v3_reg_locked_C`、`hist_v3_reg_gamma_0p01_C`。

## 4. 无标签机理诊断、评分对比账与可执行双门槛

### 4.1 无标签机理诊断（`reports/diagnostic_summary.json`）
除核验 `A_mu`、`M_ref` 历史回放误差（`< 1e-6`）与无标签预跑冻结的恒等式/归一化残差门槛外，逐单元记录：
1. **矩几何与算子范数**：$A_S$、$A_S+\tau I$、$A_{ST}$、$A_{ST}+\tau I$ 的条件数与最小特征值；$\|\Theta_S\|_F$、$\|\Theta_{ST}\|_F$、$\|\Delta\Theta\|_F$ 及比值 $\|\Delta\Theta\|_F / (\|\Theta_S\|_F + 10^{-12})$（重点核查 `V4_S_corr` 与 `V4` 的特征尺度差异）；
2. **源支持与低奇异值方向诊断（核心性能风险排查，含零能量防 `NaN` 约定）**：
   - 源池与目标池上 $\|d_{S,T}\|_2$、$\|d_{S,\mathrm{corr}}\|_2$、$\|d_{ST,\mathrm{corr}}\|_2$ 的均值/中位数/P90 及相对 $\|r_{\mathrm{ref}}\|_2$ 的比值；
   - 对**未中心化**的源差分设计矩阵 $D_s \in \mathbb R^{N_S \times 64}$ 做 SVD，记录奇异值谱、参与率有效秩 $(\sum s_i^2)^2 / \sum s_i^4$ 与香农熵有效秩 $\exp(H(s^2 / \sum s^2))$；
   - 统计目标差分矩阵 $D_t$ 在 $D_s$ 右奇异基上的投影能量分布：报告目标能量落在「$D_s$ 末尾 50% 奇异方向」以及「奇异值低于 $10^{-2} s_{\max}(D_s)$ 的**源低奇异值方向**」中的占比（报告统一称**低奇异值方向**；若另行分析“源低方差”，须显式区分并基于列中心化矩阵计算）；
   - **零能量退化约定（严禁产生 `NaN`/`Inf`）**：当 $\|D_s\|_F = 0$ 时，奇异值记为全 `0.0`，两项有效秩记为 `0.0`，目标能量占比记为 `null`；当 $\|D_t\|_F = 0$ 时，目标能量占比记为 `null`。
3. **读出幅度与优化收敛**：主模型及全部变体的 $\|u\|_2$、$\|u\|_2 / \|w_{\mathrm{ref}}\|_2$、$\cos(w_{\mathrm{ref}}, w_{\mathrm{ref}}+u)$、L-BFGS `success / status / message / nit / grad_inf_norm / obj_value`；源/目标全图上的 $|w_{\mathrm{ref}}^\top d|$、$|u^\top d|$、$|(w_{\mathrm{ref}}+u)^\top d|$ 均值/中位数/P90（检验弱差分下是否由一阶项 $w_{\mathrm{ref}}^\top d$ 主导而非二阶项 $u^\top d$）；
4. **同口径恢复 MSE**：同一批源/目标有边图上 $p_{\mathrm{ref}}$、$p_S^c$、$p_{ST}^c$ 的条件恢复 MSE 及其差值（$p_{ST}^c - p_S^c$、$p_{ST}^c - p_{\mathrm{ref}}$、$p_S^c - p_{\mathrm{ref}}$）。

### 4.2 独立评分、可执行双门槛与必报 6 笔对比账（`reports/results_aggregate.json` & `reports/REPORT.md`）
- 口径：ACC (%)、ROC-AUC (%)、NLL (nat)，2,000 次按源检查点聚类配对 bootstrap（种子 `81011`）计算 95% CI 与方向/单元 W/T/L（平局容差 `1e-12`），覆盖 `macro`、`upscale`、`downscale`、`source_M0..M3` 及 12 逐方向共 19 分层。
- **可执行双门槛与跨零表述纪律**：
  - **门槛 1（机制跑通门槛——唯一主裁决指标为全 12 方向宏 ACC）**：
    - **机制主对比**：**`V4 − V4_S_corr`**（主模型相对同容量纯源修正）与 **`V4 − M_ref`**（主模型相对冻结源起点）；仅当宏 ACC 95% 配对 bootstrap CI 严格大于零时，方可宣称对应机制主对比通过。凡宏 ACC 区间跨零，一律明确表述为**“未观察到统计确定增益（区间跨零）”**，严禁事后改以 AUC 或 NLL 替代宣布机制门槛通过；
    - **成分拆解解释臂**：`V4_ST_corr − V4_S_corr`（同接口引入目标输入）、`V4 − V4_ST_corr`（同含目标输入减去 $\Theta_S$）、`V4 − V4_u0`（固定 $d_{S,T}$ 学习 $u$）、`V4 − V4_no_wref`（去偏置并重拟合总效应），同步报告三指标及 95% CI 用于归因定位。
  - **门槛 2（性能推进门槛——独立报告）**：单独评估 `V4` 相对历史 `V3-rho0 C (73.764%)`、`V3-reg locked_C (73.611%)`、`V3-reg gamma_0.01_C (73.759%)` 的配对差，以及相对公开均值 `DisRFM-H (74.317%)` 的跨协议 ACC 差距（不混同于机制门槛）。
- **必报 6 笔核心对比账**：
  1. **主模型总账**：`V4 − M_ref`、`V4 − A_mu`、`V4 − hist_v3_C3_rho0`、`V4 − hist_v3_reg_locked_C`、`V4 − hist_v3_reg_gamma_0p01_C`；
  2. **核心三角归因账**：`V4 − V4_S_corr`、`V4_ST_corr − V4_S_corr`、`V4 − V4_ST_corr`、`V4_S_corr − M_ref`、`V4_ST_corr − M_ref`；
  3. **读出与偏置拆解账**：`V4 − V4_u0`、`V4_u0 − M_ref`、`V4 − V4_no_wref`、`V4_no_wref − M_ref`；
  4. **双向 $C$ 灵敏度账**：`V4_C0.01 / C0.1 / C10` 各自相对 `V4 (C=1)` 与 `M_ref` 的 ACC/AUC/NLL 及 $\|u\|_2$、$|u^\top d|$ 变化曲线；
  5. **$\tau$ 岭敏感性账**：`V4_tau1e-2 / tau1e-1` 相对 `V4 (τ=1e-3)`、`M_ref` 与各自 `S_corr / u0` 的对比；
  6. **外部标尺参照**：`M_ref`、`V4`、`V4_S_corr`、`V4_ST_corr`、`V4_u0` 及双向 $C$ 谱相对 DisRFM Table 22（`E 72.9167%` / `H 74.3167%` / `S 74.6833%`）在 19 分层上的跨协议 ACC 差距。

## 5. 四卡隔离执行、盲封存与必选单测门禁

1. **硬件与 Landlock 隔离**：沿用 4 张 RTX 3090 一对一按源绑定（`M0→GPU 0, M1→GPU 1, M2→GPU 2, M3→GPU 3`，无 DDP）与 Linux Landlock ABI ≥ 3 进程隔离：协调器禁读标签/源图/历史档；4 次 `prepare-graphs --source N` 实测拒读标签，4 次 `prepare-source --source N` 生成 `0600` 权限单源私有标签分片；4 个隔离 worker 仅读本源标签分片、只读无标签目标图与只读封存源参考，向独占目录执行**同目录原子替换**防 `EXDEV`。协调器汇总输出 `reports/blind_manifest.json` 并将 `BLIND FREEZE <sha256>` 写入仓库外绝对路径；随后由两个独立新进程依次执行 `score` 与 `verify`，确认 `INDEPENDENT VERIFY ... units=36 rescored=True`。全程启用确定性标志与单线程 BLAS/OMP。
2. **审批前必经两道门禁（均须通过并向用户汇报后，方可申请正式盲跑审批）**：
   - **门禁 A：36 单元 × 3 个 $\tau$ 无标签矩预跑**：仅读取无标签图分片、冻结主干与 12 个共享源参考（零标签访问），测量全部 36 单元 × 3 个 $\tau$ 上的矩阵条件数、正规方程残差恒等式最大绝对差与归一化残差，据此在 `configs/plan.json` 冻结正式数值验收门槛；
   - **门禁 B：必选单元测试（`tests/test_graphcpf_v4.py`，归档 `logs/unit_tests.log`）**：
     - **Cholesky 防错与恒等式单测**：验证 Cholesky 先分解再求解在良态合成矩阵上满足正规方程归一化残差 `< 1e-12` 与 $\Delta\Theta$ 恒等式误差 `< 1e-12`，且显式测试直接向三角求解器误传原矩阵会被拦截/不通过；
     - **双路径精度与精确 GELU 单测**：验证历史 `M_ref` 回放沿用历史推理路径误差 `< 1e-6`，且统计路径显式锁定精确 GELU（非 `tanh` 近似）；
     - **精确退化、零能量防 `NaN` 与 `u=0` 分离单测**：分别验证 ① 第二池等于源池时 $\Delta\Theta \equiv 0, d_{S,T} \equiv 0$、预测严格等于历史 `m_ref`、SVD 有效秩为 `0.0` 且能量占比为 `null`（零 `NaN`）；② 空有效中心域回退 `m_ref`；③ 单图 $k_G=1$ 参与矩累积、$k_G=0$ 跳过，两者图级共变均严格置零；④ 真实不同目标池下 `V4_u0`（$u=0$）保留非零 $w_{\mathrm{ref}}^\top d_{S,T}$；
     - **解析梯度、强凸 L-BFGS 与异常中止单测**：有限差分校验目标函数（求和 BCE + $\frac{1}{2C}\|u\|_2^2$）解析梯度误差 `< 1e-7`，验证不误写为平均 BCE + $\frac{1}{2}\|u\|^2$，验证 `V4_no_wref` 零偏置与不同初值唯一解收敛，并测试 `nit >= maxiter` / `success=False` / 非有限值时触发硬中止；
     - **历史零漂移与缺档报错单测**：36 单元无标签回放 `A_mu`、`M_ref` 误差 `< 1e-6`，验证 `hist_v3_reg_gamma_0p01_C` 精确映射 `"gamma_0.01_C"`，并测试缺失源参考或历史预测时 `preflight` 明确报错；
     - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端 Landlock 盲封存、摘要篡改拒绝与四项报告逐字节复算冒烟测试**。
