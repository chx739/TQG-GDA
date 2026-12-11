# GraphCPF-v4 预注册实验设计

> 版本：2026-12-11（审校定稿）。严格依据原样归档的 [`GraphCPF_v4_Design_CN.md`](GraphCPF_v4_Design_CN.md) 制定，补齐「目标输入 / 差分相减 / 学习 $u$ / $w_{\mathrm{ref}}$ 偏置」闭环归因对照、历史回放与统计精度双路径规范、无标签预跑数值门槛标定、明确的历史键映射与源低奇异值支持诊断，以及全链路零泄漏四卡盲封存验收门禁。

## 1. 范围、历史只读锚点与共享源参考复用

- **核心检验边界**：本轮聚焦验证**在固定源坐标与固定源隐藏基底上，闭式估计的目标条件算子差分能否通过源监督低维读出产生有效的图级目标信号**，并同时以独立性能门槛评估其相对历史 `V3-rho0`、`V3-reg` 与公开 `DisRFM-H` 的位置；因历史 V3 同时更新了隐藏层 $W_1$ 并采用不同的优化过程，本轮不把与历史 V3 的直接比较过度解读为“同基底下分阶段优于联合训练”的因果证明。
- **基准与单元**：Mutagenicity Edge Shift 固定四域（4,337 张图：`M0–M2` 各 1,084 张，`M3` 为 1,085 张），全 12 个有向方向 × 3 种子（0、1、2）= **36 个配对单元**，目标训练标签预算 `K=0`，不新增验证集，不做目标域选参。
- **历史目录与原设计文档严格只读**：严禁修改 `GraphCPF-v1`、`GraphCPF-v1-diag`、`GraphCPF-v2`、`GraphCPF-v2-noedge`、`GraphCPF-v2-scale-tune`、`GraphCPF-v3`、`GraphCPF-v3-reg` 下任何文件，且不得修改 `GraphCPF-v4/docs/GraphCPF_v4_Design_CN.md`。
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
- **历史资产严格存在与零重建纪律**：本轮正式实验直接复用 `GraphCPF-v3` 归档的 12 个共享源参考 $M_{\mathrm{ref}}$ 及上述历史清单引用的全部预测与检查点文件，**取消本地缺档时重建 Stage S 的回退分支**。`preflight` 必须逐项核验所需 12 个源参考、历史清单、历史预测单元与数据文件全部存在且**文件 SHA-256 精确匹配**，任何缺档或哈希不符立即报错中止（该运行纪律不影响原稿 §3.2 面向无历史资产时的通用源准备条款）。同一源参考面向 3 个目标域共享，源矩 $(A_S, R_S)$ 与源解 $\Theta_S$ 按 `(source, seed)` 仅计算一次。
- **无歧义历史模型键映射（固定写入 `configs/plan.json`）**：

| 本轮归档键名 | 来源实验与原始预测键 | 说明 |
| --- | --- | --- |
| `A_0`, `A_mu` | `GraphCPF-v3` 盲单元 `A_0`, `A_mu` | 冻结主干初始头与源 Mean 头 |
| `M_ref` | `GraphCPF-v3` 盲单元 `M_ref` | 共享规范源参考（`73.287716%`） |
| `hist_v3_B3_rho0` | `GraphCPF-v3` 盲单元 `B3_rho0` | V3 无软约束纯源对照（`73.564450%`） |
| `hist_v3_C3_rho0` | `GraphCPF-v3` 盲单元 `C3_rho0` | V3 无软约束目标模型（`73.764220%`） |
| `hist_v3_reg_locked_B` | `GraphCPF-v3-reg` 盲单元 `locked_B` | V3-reg 锁参（`γ=0.5`）纯源对照（`73.518293%`） |
| `hist_v3_reg_locked_C` | `GraphCPF-v3-reg` 盲单元 `locked_C` | V3-reg 锁参（`γ=0.5`）目标模型（`73.610528%`） |
| `hist_v3_reg_gamma_0p01_C` | `GraphCPF-v3-reg` 盲单元 `gamma_0.01_C` | V3-reg 轻正则甜点（`73.759142%`，**非** `gamma_0.001_C`） |

## 2. 数值实现、双路径精度规范与预跑标定门槛

严格遵循 `GraphCPF_v4_Design_CN.md` §3.4–3.10，并在实现中锁定以下数值纪律：

1. **历史 `M_ref` 回放路径与 V4 `float64` 统计路径严格分离**：
   - **历史回放与分类偏置路径**：分类偏置 $m_{\mathrm{ref}}(G)$（含空有效中心域或单图 $k_G < 2$ 精确回退时返回的源预测分）严格沿用 `GraphCPF-v3` 历史推理精度与前向路径复算，并验收对历史封存 `M_ref` logits 的最大绝对误差 `< 1e-6`（以及 `A_mu` 回放误差 `< 1e-6`）；验收通过后再将 $m_{\mathrm{ref}}$ 与 $w_{\mathrm{ref}}$ 转为 `float64` 送入 L-BFGS 偏置与读出计算。
   - **V4 `float64` 统计路径**：仅在统计估计路径中将冻结节点表示 $(x_v, z_v)$ 与冻结源参考参数 $(W_{1,\mathrm{ref}}, W_{2,\mathrm{ref}})$ 提升至 `float64`，计算 $t_v = \operatorname{GELU}(W_{1,\mathrm{ref}} z_v)$、源统计 $(\mu_t, s_t)$、113 维基底 $\phi_v = [(t_v - \mu_t)/s_t,\, 1]^\top$、恢复残差 $e_v = x_v - (z_v + W_{2,\mathrm{ref}} t_v)$、图均衡矩 $(A_S, R_S, A_T, R_T)$、对称化 $A \leftarrow \frac{1}{2}(A + A^\top)$、Cholesky 求解、图内共变（沿用「先减首节点再减均值」两步平移中心化，$k_G < 2$ 严格置零）以及 64 维 L-BFGS 优化。
   - **显式锁定精确 GELU**：$t_v = \operatorname{GELU}(W_{1,\mathrm{ref}} z_v)$ 必须采用精确 `erf` 定义（即 `torch.nn.functional.gelu(..., approximate="none")` 或等价 `0.5 * u * (1 + erf(u / sqrt(2)))`），严禁误用 `tanh` 近似。
2. **显式先 Cholesky 分解再求解**：对对称正定矩阵 $M = A + \tau I_{113}$ 先计算下三角 Cholesky 因子 $L = \operatorname{cholesky}(M)$，再解 $L L^\top \Theta = R$（严禁把原矩阵 $M$ 直接传入要求三角因子的 `cholesky_solve` 接口）；若分解失败直接抛错中止，绝不静默降级。
3. **无标签预跑标定正规方程残差恒等式门槛**：
   - 对每个单元、每个 $\tau \in \{10^{-3}, 10^{-2}, 10^{-1}\}$，独立计算正规方程残差形式：
     $$\Delta\Theta_{\mathrm{id}} = \frac{1}{2}(A_{ST} + \tau I_{113})^{-1}\big[R_T - (A_T + \tau I_{113})\Theta_S\big]$$
     并计算两项指标：① 绝对差 $e_{\mathrm{id}} = \max|\Delta\Theta - \Delta\Theta_{\mathrm{id}}|$；② 归一化正规方程残差 $e_{\mathrm{res}}(M, \Theta, R) = \|M\Theta - R\|_F / (\|M\|_F\|\Theta\|_F + \|R\|_F + 10^{-30})$。
   - **审批前无标签预跑标定**：在正式审批前，先对 **36 单元 × 3 个 $\tau$** 执行纯无标签矩预跑（不读取任何标签），汇总实测的最大 $e_{\mathrm{id}}$、最大 $e_{\mathrm{res}}$ 与矩阵条件数；据此将正式门槛（以实测最大值留出合理数值安全余量，且须验证处于 `float64` 正常舍入量级内）冻结写入 `configs/plan.json` 并在正式盲运行与复算中强制执行，避免未经实测直接写死绝对 `1e-12` 导致高条件数单元误杀。
4. **解析梯度 L-BFGS 与显式异常裁决规则**：
   - 64 维强凸目标 $\sum_{i=1}^{N_S}\big[\operatorname{logaddexp}(0, o_i + d_i^\top u) - y_i^S(o_i + d_i^\top u)\big] + \frac{1}{2C}\|u\|_2^2$（默认 $C=1$，**按样本求和 BCE**，不加自由截距，$u_0=0$）必须使用稳定 `logaddexp` 与**手写精确解析梯度**（`D_s.T @ (sigmoid(m) - y) + u / C`），`maxiter=1000`、`ftol=1e-9`、`gtol=1e-6`，严禁数值有限差分。
   - **明确裁决规则**（与原稿 §3.8 停止规则一致）：
     - `success == True`（因 `gtol` 或 `ftol` 正常收敛）且 $u$、目标值与终点梯度全部有限 → **通过**，在诊断中完整记录 `success`、停止原因消息、`nit`、`fun` 与 $\|\nabla\|_\infty$；
     - `success == False`、`nit >= maxiter`、或参数/目标/梯度出现任何 `NaN / Inf` → **立即中止并报错**，严禁静默放行或切回初值。
5. **精确退化边界**：若源域或目标域无任何有效中心（$|\mathcal D^+| = 0$），直接返回按历史推理路径复算的冻结源预测 $m_{\mathrm{ref}}$；单图 $k_G = 1$ 参与 $(A, R)$ 矩累积，但在图内共变 $\mathcal C_G$ 中与 $k_G = 0$ 同样严格置零。

## 3. 预注册实验矩阵（全 36 单元严格配对）

> **防选择偏差纪律**：本实验唯一锁定的主模型是严格遵循设计稿 §3.11 默认配置的 **`V4`**（$\tau = 10^{-3},\; C = 1.0$，1:1 混合，含 $w_{\mathrm{ref}}$ 偏置）。所有配对差均解释为**各自规则重新拟合后的总效应**（例如 `V4 − V4_no_wref` 包含去掉偏置后 $u$ 重新拟合的总变化）。其余核心归因对照用于拆解机制因果；$C$ 与 $\tau$ 灵敏度面板仅用于排查特征平方缩放效应与小图源域病态条件数，**绝不以目标成绩事后改写主模型**。

### 3.1 主模型与 4 组核心归因对照（均 $\tau = 10^{-3},\; C = 1.0$）

| 组别 | 模型标识 | 图级表示 $d(G)$ | 分类读出 $m(G)$ | 回答的核心归因问题 |
| --- | --- | --- | --- | --- |
| **唯一主模型** | **`V4`** | $d_{S,T}(G) = \mathcal C_G(x, \Delta\Theta^\top \phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}} + u)^\top d_{S,T}$ | 固定首版配置的完整表现 |
| **归因 1（纯源修正）** | **`V4_S_corr`** | $d_{S,\mathrm{corr}}(G) = \mathcal C_G(x, \Theta_S^\top \phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}} + u)^\top d_{S,\mathrm{corr}}$ | 同容量纯源统计修正（源判别–统计纠偏项）是否已足够（设计稿 §3.12 必报参照） |
| **归因 2（源目标直接修正）** | **`V4_ST_corr`** | $d_{ST,\mathrm{corr}}(G) = \mathcal C_G(x, \Theta_{ST}^\top \phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}} + u)^\top d_{ST,\mathrm{corr}}$ | 形成三角对照：与 `V4_S_corr` 拆清**引入目标输入**的净效应；与 `V4` 拆清**减去 $\Theta_S$** 的净效应 |
| **归因 3（冻结 $u=0$）** | **`V4_u0`** | $d_{S,T}(G)$ | $m_{\mathrm{ref}} + w_{\mathrm{ref}}^\top d_{S,T}$ | 固定同一 $d_{S,T}$，拆出学习新读出 $u$ 的净贡献（`V4 − V4_u0`） |
| **归因 4（无 $w_{\mathrm{ref}}$ 偏置）** | **`V4_no_wref`** | $d_{S,T}(G)$ | $m_{\mathrm{ref}} + u^\top d_{S,T}$ | 检验把 $w_{\mathrm{ref}}^\top d_{S,T}$ 放进偏置并重拟合 $u$ 的总效应 |

### 3.2 轻量灵敏度面板（不修改主模型，仅作机制诊断）
- **双向 $C$ 正则谱（固定 $\tau = 10^{-3}$，沿用同一 $d_{S,T}$）**：`V4_C0.01`（$C=0.01$）、`V4_C0.1`（$C=0.1$）、`V4_C10`（$C=10.0$），与主模型 `V4`（$C=1.0$）及 `V4_u0`（$C\to 0$）构成双向谱，排查 $|u^{*\top} d| \propto C N_S \sigma_d^2$ 导致的过强压死或过弱过拟合。
- **岭系数 $\tau$ 敏感性（固定 $C = 1.0$）**：`V4_tau1e-2`（$\tau = 10^{-2}$）、`V4_tau1e-1`（$\tau = 10^{-1}$），与主模型 `V4`（$\tau = 10^{-3}$）对照，检查小图源域（尤其 `M3`）是否存在协方差矩阵病态放大；同步记录对应 `V4_tau1e-2_u0`、`V4_tau1e-1_u0`、`V4_tau1e-2_S_corr`、`V4_tau1e-1_S_corr`。
- **同步只读归档的历史静态参照**：`A_0`、`A_mu`、`M_ref`、`hist_v3_B3_rho0`、`hist_v3_C3_rho0`、`hist_v3_reg_locked_B`、`hist_v3_reg_locked_C`、`hist_v3_reg_gamma_0p01_C`。

## 4. 无标签机理诊断、评分对比账与双门槛裁决规则

### 4.1 无标签机理诊断（`reports/diagnostic_summary.json`）
除核验 `A_mu`、`M_ref` 历史回放误差（`< 1e-6`）及经预跑冻结的正规方程残差/恒等式门槛外，逐单元记录（并严格遵守零分母/零能量防 `NaN` 约定）：
1. **矩几何与算子范数**：$A_S$、$A_S+\tau I$、$A_{ST}$、$A_{ST}+\tau I$ 的条件数与最小特征值；$\|\Theta_S\|_F$、$\|\Theta_{ST}\|_F$、$\|\Delta\Theta\|_F$ 及比值 $\|\Delta\Theta\|_F / \|\Theta_S\|_F$（分母为 `0` 时记 `null`）；归一化正规方程残差与恒等式绝对差。
2. **源支持与低奇异值方向诊断（核心性能风险排查）**：
   - 源池与目标池上 $\|d_{S,T}\|_2$、$\|d_{S,\mathrm{corr}}\|_2$、$\|d_{ST,\mathrm{corr}}\|_2$ 的均值/中位数/P90 及相对 $\|r_{\mathrm{ref}}\|_2$ 的比值（分母为 `0` 记 `null`）；
   - 在**未中心化**源差分设计矩阵 $D_s \in \mathbb R^{N_S \times 64}$（与无截距读出 $D_s u$ 几何一致）上执行 SVD，记录最大/最小奇异值、参与率有效秩 $(\sum s_i^2)^2 / \sum s_i^4$ 与香农熵有效秩 $\exp(H(s^2 / \sum s^2))$；
   - 计算未中心化目标差分矩阵 $D_t$ 在 $D_s$ 右奇异基上的投影能量分布：统计目标能量落在「$D_s$ 末尾 50% 奇异值方向」以及「奇异值低于 $10^{-2} s_{\max}(D_s)$ 的**源低奇异值方向**」中的占比（报告统一称“源低奇异值方向”，不混称“源低方差”）；
   - **零能量防 `NaN` 约定**：当 $\|D_s\|_F = 0$ 时，最大/最小奇异值与两项有效秩均记 `0.0`，目标投影能量占比记 `null`；当 $\|D_t\|_F = 0$ 时，目标投影能量占比记 `null`。
3. **读出幅度与优化收敛**：主模型及全部变体的 $\|u\|_2$、$\|u\|_2 / \|w_{\mathrm{ref}}\|_2$、$\cos(w_{\mathrm{ref}}, w_{\mathrm{ref}}+u)$（分母为 `0` 记 `null`）、L-BFGS 收敛标志、停止消息、迭代步数、`fun` 与终点梯度无穷范数；源/目标全图上的 $|w_{\mathrm{ref}}^\top d|$、$|u^\top d|$、$|(w_{\mathrm{ref}}+u)^\top d|$ 均值/中位数/P90。
4. **同口径恢复 MSE**：同一批源/目标有边图上 $p_{\mathrm{ref}}$、$p_S^c$、$p_{ST}^c$ 的条件恢复 MSE 及其差值（$p_{ST}^c - p_S^c$、$p_{ST}^c - p_{\mathrm{ref}}$、$p_S^c - p_{\mathrm{ref}}$）。

### 4.2 独立评分、双门槛主裁决口径与必报 6 笔账（`reports/results_aggregate.json` & `reports/REPORT.md`）
- 口径：ACC (%)、ROC-AUC (%)、NLL (nat)，2,000 次按源检查点聚类配对 bootstrap（种子 `81011`）计算 95% CI 与方向/单元 W/T/L（平局容差 `1e-12`），覆盖 `macro`、`upscale`、`downscale`、`source_M0..M3` 及 12 逐方向共 19 分层。
- **两道独立门槛的明确主裁决规则（以宏 ACC 为唯一主裁决指标；AUC / NLL 同步报告但不得替代宣布 ACC 门槛通过）**：
  - **门槛 1（机制跑通门槛）**：
    - **主模型机制主对比**：`V4 − V4_S_corr`（相对同容量纯源修正）与 `V4 − M_ref`（相对冻结源起点）的宏 ACC 及 95% CI；
    - **成分拆解解释臂**：`V4_ST_corr − V4_S_corr`（同修正接口下引入目标输入）、`V4 − V4_ST_corr`（同含目标输入下减去 $\Theta_S$）、`V4 − V4_u0`（固定 $d_{S,T}$ 下拟合 $u$）及 `V4 − V4_no_wref`（去掉偏置后重拟合 $u$ 的总效应）；
    - **跨零表述纪律**：凡 95% CI 跨零，一律表述为「**未观察到统计确定增益（区间跨零）**」，不得以点估计符号或 AUC/NLL 替代宣布机制门槛通过。
  - **门槛 2（性能推进门槛）**：报告 `V4` 相对历史 `hist_v3_C3_rho0 (73.764%)`、`hist_v3_reg_locked_C (73.611%)`、`hist_v3_reg_gamma_0p01_C (73.759%)` 的配对宏 ACC/AUC/NLL 差与 95% CI，以及相对 DisRFM Table 22（`E 72.917% / H 74.317% / S 74.683%`）在 19 分层上的跨协议 ACC 差距。
- **必报 6 笔核心对比账**：
  1. **主模型总账**：`V4 − M_ref`、`V4 − A_mu`、`V4 − hist_v3_C3_rho0`、`V4 − hist_v3_reg_locked_C`、`V4 − hist_v3_reg_gamma_0p01_C`；
  2. **核心三角归因账**：`V4 − V4_S_corr`、`V4_ST_corr − V4_S_corr`、`V4 − V4_ST_corr`、`V4_S_corr − M_ref`、`V4_ST_corr − M_ref`；
  3. **读出与偏置拆解账**：`V4 − V4_u0`、`V4_u0 − M_ref`、`V4 − V4_no_wref`、`V4_no_wref − M_ref`；
  4. **双向 $C$ 灵敏度账**：`V4_C0.01 / C0.1 / C10` 各自相对 `V4 (C=1)` 与 `M_ref` 的 ACC/AUC/NLL 及 $\|u\|_2$、$|u^\top d|$ 变化曲线；
  5. **$\tau$ 岭敏感性账**：`V4_tau1e-2 / tau1e-1` 相对 `V4 (τ=1e-3)`、`M_ref` 与各自 `S_corr / u0` 的对比；
  6. **外部标尺参照**：`M_ref`、`V4`、`V4_S_corr`、`V4_ST_corr`、`V4_u0` 及双向 $C$ 谱相对 DisRFM Table 22（`E / H / S`）在 19 分层上的跨协议 ACC 差距。

## 5. 四卡隔离执行、盲封存与必选单测门禁

1. **硬件与 Landlock 隔离**：沿用 4 张 RTX 3090 一对一按源绑定（`M0→GPU 0, M1→GPU 1, M2→GPU 2, M3→GPU 3`，无 DDP）与 Linux Landlock ABI ≥ 3 进程隔离：协调器禁读标签/源图/历史档；4 次 `prepare-graphs --source N` 实测拒读标签，4 次 `prepare-source --source N` 生成 `0600` 权限单源私有标签分片；4 个隔离 worker 仅读本源标签分片、只读无标签目标图与只读封存源参考，向独占目录执行**同目录原子替换**防 `EXDEV`。协调器汇总输出 `reports/blind_manifest.json` 并将 `BLIND FREEZE <sha256>` 写入仓库外绝对路径；随后由两个独立新进程依次执行 `score` 与 `verify`，确认 `INDEPENDENT VERIFY ... units=36 rescored=True`。全程启用确定性标志与单线程 BLAS/OMP。
2. **必选单元测试与审批前无标签预跑门禁（`tests/test_graphcpf_v4.py`，全部通过并归档 `logs/unit_tests.log` 后方可申请正式审批）**：
   - **Cholesky 防错与正规方程残差恒等式单测**：验证先分解再求解与 `np.linalg.solve` 一致、满足正规方程归一化残差与残差恒等式，且显式测试把原矩阵直接传错给三角求解器会被拦截/结果不等；
   - **精确 GELU 与双路径精度单测**：验证统计路径使用精确 `erf` GELU（非 `tanh` 近似），历史 `M_ref` 回放路径与历史封存误差 `< 1e-6`，两者严格分离；
   - **精确退化、零能量防 `NaN` 与 `u=0` 分离单测**：分别验证 ① 第二池精确等于源池时 $\Delta\Theta \equiv 0, d_{S,T} \equiv 0$、预测严格等于 $m_{\mathrm{ref}}$ 且 SVD 诊断返回 `0.0 / null`（零 `NaN`）；② 某域无有效中心（$k_G=0$）时严格返回历史 $m_{\mathrm{ref}}$；③ 单图 $k_G=1$ 参与矩累积但图级共变严格置零；④ 真实非零目标差分下 `V4_u0`（$u=0$）包含非零 $w_{\mathrm{ref}}^\top d_{S,T}$，与精确回退严格区分；
   - **解析梯度、强凸 L-BFGS 与异常中止单测**：有限差分校验目标函数（求和 BCE + $\frac{1}{2C}\|u\|_2^2$）解析梯度误差 `< 1e-7`，校验不随“误除以 $N_S$”失真，校验 `V4_no_wref` 零偏置、不同初值收敛至唯一解、以及模拟 `success=False / nit>=maxiter / NaN` 时强制中止报错；
   - **36 单元 × 3 $\tau$ 无标签矩预跑标定**：在不读取任何标签的情况下跑完真实无标签图与 12 个共享 `M_ref` 的矩估计与恒等式残差，记录最大绝对差、最大归一化残差与条件数分布，据此冻结正式门槛写入 `configs/plan.json`，同时校验 36 单元 `A_mu / M_ref` 无标签回放误差 `< 1e-6`；
   - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端 Landlock 盲封存、摘要篡改拒绝与四项报告逐字节复算冒烟测试**。
