# GraphCPF-v4 预注册实验设计

> 版本：2026-12-11。严格依据原样归档的 [`GraphCPF_v4_Design_CN.md`](GraphCPF_v4_Design_CN.md) 制定，补齐三角归因对照、双向正则/岭系数灵敏度面板与源支持诊断，不修改任何历史实验目录，不以目标成绩事后重选主模型。

## 1. 实验定位与两道独立验收门槛

本实验在 **Mutagenicity Edge Shift** 固定四域（4,337 张图：`M0–M2` 各 1,084 张，`M3` 为 1,085 张）、全 12 个有向方向 × 3 种子（0、1、2）= **36 个配对单元**、目标训练标签预算 `K=0` 上，直接检验首版 **GraphCPF v4**（闭式条件算子差分 + 64 维强凸 offset logistic 读出）是否能提供纯粹且有效的目标图迁移信号。

为避免将“机制成立”与“追分达标”混为一谈，预先明确两道独立门槛：
1. **机制跑通门槛（内部归因）**：锁定主模型 `V4` 相对冻结源起点 `M_ref`（`73.288%`）以及同容量非零纯源修正对照 `V4_S_corr`、同条件混合非差分对照 `V4_ST_corr` 的配对 ACC/AUC/NLL 表现，同时核查学习 $u$ 相对固定 `V4_u0` 的净贡献。
2. **性能推进门槛（外部与历史位置）**：将 `V4` 置于完整历史标尺下评估，包括 `V3-rho0`（`73.764% ACC / 0.7655 NLL`）、`V3-reg` 锁参（`73.611% ACC / 0.7033 NLL`）、`V3-reg γ=0.01`（`73.759% ACC / 79.877% AUC`）以及跨协议公开标尺 DisRFM Table 22（`DisRFM-E 72.92%`、`DisRFM-H 74.32%`、`DisRFM-S 74.68%`）。
   - *注：因历史 V3 更新了第一层 $W_1$ 且采用联合 SGD 优化，本轮将历史 V3 作为性能标尺；首轮研究结论聚焦于“固定基底上的闭式条件差分能否有效提取目标迁移信号”，不以跨架构比较直接宣称“分阶段全面优于联合训练”。*

## 2. 历史只读锚点与共享源参考 $M_{\mathrm{ref}}$ 复用

- **历史目录严格只读**：严禁修改 `GraphCPF-v1`、`GraphCPF-v1-diag`、`GraphCPF-v2`、`GraphCPF-v2-noedge`、`GraphCPF-v2-scale-tune`、`GraphCPF-v3`、`GraphCPF-v3-reg` 下任何文件。
- **启动前 `preflight` 强制核验的 SHA-256 锚点**：
  - `GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（12 个冻结 2 层 `d=64` GINE 主干）
  - `GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（冻结源 Mean 头与源坐标）
  - `GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`
  - `GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`
  - `GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`
  - `GraphCPF-v3/reports/blind_manifest.json`：`52c65d30c8d275d14a925bc3bd54bb1c19f87f3bdfea6ad98a7bb5e4fc86827f`（**只读核验并复用 12 个共享规范源参考 $M_{\mathrm{ref}}$，以及历史 `B3_rho0 / C3_rho0` 封存 logits**）
  - `GraphCPF-v3/reports/diagnostic_manifest.json`：`7c64be4fc14f10031b6734b34220e2646c6b0e7518f27c33f7a637686b1d5007`
  - `GraphCPF-v3-reg/reports/stage1a/cv_lock.json`：`fa478b4f557db8d6cf77c8b2643ba52d3229fbe478b0f72fca95d46adcc16e0f`
  - `GraphCPF-v3-reg/reports/stage1b/blind_manifest.json`：`41d282e45b30f162e16fd069b11c57f4c19af1e3f7ffcac9d77000f3135ff848`（**只读核验历史 `locked_B/C (γ=0.5)` 与 `gamma_0.01_B/C` 封存 logits**）
  - `GraphCPF-v3-reg/reports/stage1b/diagnostic_manifest.json`：`16279fa2e4bddb81b26e89875e0e74eb900862f2cb7532889eb6dc13312cc31d`
  - Mutagenicity 8 项无标签原始数据与域索引文件的 SHA-256 锚点（沿用 `GraphCPF-v3/configs/plan.json`）。
- **源参考复用与静态参照**：只读加载 `GraphCPF-v3` 封存的 12 个共享源参考 $M_{\mathrm{ref}} = (\psi_{\mathrm{ref}}, w_{\mathrm{ref}})$（若本地缓存缺失则按原 Stage S 配方重建并断言 SHA-256 一致）。每单元同步归档静态历史参照：`A_0`、`A_mu`、`M_ref`、`hist_v3_B3_rho0`、`hist_v3_C3_rho0`、`hist_v3reg_locked_B`、`hist_v3reg_locked_C`、`hist_v3reg_g001_B`、`hist_v3reg_g001_C`（断言 `A_mu`、`M_ref` 回放误差 `< 1e-6`）。

## 3. 精确数值规格与算法实现边界

严格遵循 [`GraphCPF_v4_Design_CN.md`](GraphCPF_v4_Design_CN.md) §3.3–3.10，并固化以下数值要求：
1. **全程 `float64` 统计与推理精度**：从冻结主干与精确 2 层 cavity 缓存提取 $(x_v, z_v)$ 后，将 $x_v, z_v, W_{1,\mathrm{ref}}, W_{2,\mathrm{ref}}, w_{\mathrm{ref}}, m_{\mathrm{ref}}$ 全部提升至 `float64`，在 `float64` 中完成 $t_v = \operatorname{GELU}(W_{1,\mathrm{ref}} z_v)$、源统计 $(\mu_t, s_t)$、113 维基底 $\phi_v = [(t_v-\mu_t)/s_t,\, 1]^\top$、恢复残差 $e_v = x_v - (z_v + W_{2,\mathrm{ref}} t_v)$、图均衡矩 $(A_S, R_S, A_T, R_T)$、Cholesky 线性求解、图内共变与 L-BFGS 拟合。
2. **Cholesky 求解规范与正规方程残差恒等式**：
   - 先对 $A_S, A_T$ 做 $(A + A^\top)/2$ 对称化，按 1:1 计算 $A_{ST} = \tfrac{1}{2}(A_S + A_T)$、$R_{ST} = \tfrac{1}{2}(R_S + R_T)$；
   - **严禁将 $A + \tau I$ 直接传入需要三角因子的 `cholesky_solve` 接口**：必须先执行 Cholesky 分解 $L = \operatorname{cholesky}(A + \tau I)$（分解失败直接抛错，不静默降级），再用 $L$ 解 $(A+\tau I)\Theta = R$；
   - 每单元强制校验正规方程残差恒等式：
     $$\Delta\Theta = \Theta_{ST} - \Theta_S \equiv \frac{1}{2}(A_{ST} + \tau I_{113})^{-1}\big[R_T - (A_T + \tau I_{113})\Theta_S\big]$$
     要求最大绝对元素误差 `< 1e-11`（单元与单测双门禁）。
3. **图内共变与解析梯度 L-BFGS**：
   - 图内共变 $\mathcal{C}_G(b, c)$ 使用“先减首节点再减均值”的两步平移中心化以保证数值稳定，$k_G < 2$ 严格置零（$k_G = 1$ 的图参与 $(A, R)$ 矩累积，但在 $\mathcal{C}_G$ 返回零向量；任意域无有效中心时严格回退至 $m_{\mathrm{ref}}$）；
   - Offset logistic 目标函数（对通用正则参数 $C > 0$，首版主模型固定 $C = 1$）：
     $$\min_{u \in \mathbb{R}^{64}} \sum_{i=1}^{N_S}\Big[\operatorname{logaddexp}(0, o_i + d_i^\top u) - y_i^S(o_i + d_i^\top u)\Big] + \frac{1}{2C}\|u\|_2^2$$
     不新增自由截距，初始化 $u = 0$，使用 `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` 或等效 `float64` 解析梯度 L-BFGS（`maxiter=1000`, `ftol=1e-9`, `gtol=1e-6`），**严禁使用有限差分近似梯度**；记录收敛标志、迭代步数与终点梯度无穷范数。

## 4. 预注册模型矩阵（唯一主模型 + 核心归因对照 + 轻量灵敏度面板）

> **防选择偏差纪律**：**`V4`（$\tau = 10^{-3}, C = 1.0$，1:1 混合，含 $w_{\mathrm{ref}}$ 偏置）是本实验唯一预注册主模型**；所有归因对照与灵敏度面板仅用于机制拆解，绝不以目标成绩事后替换主模型。

### 4.1 唯一主模型与 4 组核心归因对照（均固定 $\tau = 10^{-3}$）

| 模型名称 | 图级特征 $d(G)$ | 读出公式 $m(G)$ | 偏置 $o_i$ 与正则 $C$ | 拆解的因果变量 |
| --- | --- | --- | :---: | --- |
| **`V4`（唯一主模型）** | $d_{S,T}(G) = \mathcal{C}_G(x, \Delta\Theta^\top \phi)$ | $m_{\mathrm{ref}}(G) + (w_{\mathrm{ref}} + u)^\top d_{S,T}(G)$ | $o_i = m_{\mathrm{ref},i} + w_{\mathrm{ref}}^\top d_i,\; C=1$ | 完整首版 V4 主模型 |
| **`V4_S_corr`**（§3.12 必报纯源） | $d_{S,\mathrm{corr}}(G) = \mathcal{C}_G(x, \Theta_S^\top \phi)$ | $m_{\mathrm{ref}}(G) + (w_{\mathrm{ref}} + u)^\top d_{S,\mathrm{corr}}(G)$ | $o_i = m_{\mathrm{ref},i} + w_{\mathrm{ref}}^\top d_i,\; C=1$ | 仅源统计修正 + 同容量凸读出（注意按「源判别–统计纠偏」解释） |
| **`V4_ST_corr`**（混合不减源） | $d_{ST,\mathrm{corr}}(G) = \mathcal{C}_G(x, \Theta_{ST}^\top \phi)$ | $m_{\mathrm{ref}}(G) + (w_{\mathrm{ref}} + u)^\top d_{ST,\mathrm{corr}}(G)$ | $o_i = m_{\mathrm{ref},i} + w_{\mathrm{ref}}^\top d_i,\; C=1$ | 与 `V4_S_corr` 比纯看「加入目标输入」；与 `V4` 比纯看「减去 $\Theta_S$」 |
| **`V4_u0`**（零重训固定权重） | $d_{S,T}(G)$ | $m_{\mathrm{ref}}(G) + w_{\mathrm{ref}}^\top d_{S,T}(G)$ | $u \equiv 0$ | 固定同一 $d_{S,T}$，拆离「拟合 $u$」与「沿用 $w_{\mathrm{ref}}$」的净贡献 |
| **`V4_no_wref`**（去源权重偏置） | $d_{S,T}(G)$ | $m_{\mathrm{ref}}(G) + u^\top d_{S,T}(G)$ | $o_i = m_{\mathrm{ref},i},\; C=1$ | 检验将 $w_{\mathrm{ref}}^\top d_{S,T}$ 写进偏置是先验助力还是方向阻力 |

### 4.2 轻量灵敏度面板（同 36 单元，仅用于排查尺度与条件数盲区）
1. **双向正则参数 $C$ 谱**（固定 $\tau = 10^{-3}$，沿用主模型读出）：`V4_C_0.01`、`V4_C_0.1`、（主模型 `V4` 即 `C=1.0`）、`V4_C_10`；同步保留同 $C$ 谱下的纯源对照 `V4_S_corr_C_0.01` / `0.1` / `10` 与混合对照 `V4_ST_corr_C_0.01` / `0.1` / `10`，避免因特征尺度 $\sigma_d$ 不同造成固定 $C=1$ 下的有效正则强度错位。
2. **岭系数 $\tau$ 灵敏度**（固定 $C = 1.0$）：（主模型 `V4` 即 `τ=1e-3`）、`V4_tau_1e-2`、`V4_tau_1e-1`（以及对应 `u0` 无拟合对照 `V4_tau_1e-2_u0`、`V4_tau_1e-1_u0`），检验小图源域（尤其 `M3`）条件数对 $\Delta\Theta$ 稳定性的影响。
3. **增量方差投影辅助反事实（零重训）**：对主模型 `V4` 封存 $d_{S,T}(G)$ 沿图内节点方差轴的平行/正交分解（`V4_d_parallel`、`V4_d_orthogonal`），与 V3 形成横向机制对比。

## 5. 无标签机制诊断与预注册评分对比账

### 5.1 无标签诊断（`reports/diagnostic_summary.json`）
每单元必须完整记录（并汇总 36 单元均值/分位数）：
- **数值与退化门禁**：`A_mu`、`M_ref` 历史回放最大误差（`< 1e-6`）；正规方程残差恒等式最大误差（`< 1e-11`）；L-BFGS 收敛状态、迭代步数与终点梯度无穷范数（`< 1e-6`）。
- **算子几何与条件数**：$A_S + \tau I$ 与 $A_{ST} + \tau I$ 的条件数（跨 $\tau \in \{10^{-3}, 10^{-2}, 10^{-1}\}$）；$\|\Theta_S\|_F$、$\|\Theta_{ST}\|_F$、$\|\Delta\Theta\|_F$ 及比值 $\|\Delta\Theta\|_F / (\|\Theta_S\|_F + 10^{-12})$；`V4_S_corr` 与 `V4` 特征范数比 $\|d_{S,\mathrm{corr}}\|_2 / (\|d_{S,T}\|_2 + 10^{-12})$。
- **源支持与增量幅度诊断（核心排障指标）**：
  - 源/目标全图 $\|d_{S,T}\|_2$、$\|d_{S,T}\|_2 / (\|r_{\mathrm{ref}}\|_2 + 10^{-12})$ 分布（均值/中位数/P90）；
  - 源差分设计矩阵 $D_s \in \mathbb{R}^{N_S \times 64}$ 的奇异值谱摘要：最大/最小奇异值、参加有效秩 $\exp(-\sum p_j \log p_j)$（$p_j = \sigma_j^2 / \sum \sigma_k^2$），以及**目标设计矩阵 $D_t$ 落在源 $D_s$ 低方差子空间（累计解释 < 1% 源方差的尾部右奇异向量）上的能量占比**；
  - 全部模型的 $\|u\|_2$、$\|u\|_2 / \|w_{\mathrm{ref}}\|_2$、$\cos(w_{\mathrm{ref}}, w_{\mathrm{ref}}+u)$，以及源/目标全图上 $|(w_{\mathrm{ref}}+u)^\top d|$、$|w_{\mathrm{ref}}^\top d|$、$|u^\top d|$ 的均值/中位数/P90；
  - 同一批源/目标有效图上的条件恢复 MSE：$p_{\mathrm{ref}}$（冻结参考）、$p_S^c$（纯源统计修正）、$p_{ST}^c$（混合统计修正）及其差值 $p_{ST}^c - p_S^c$、$p_{ST}^c - p_{\mathrm{ref}}$（正面验证解耦是否真正修复了 V3 联合训练导致的恢复退化）。

### 5.2 独立评分与必报 6 笔核心对比账（`reports/results_aggregate.json` & `reports/REPORT.md`）
沿用前序统一统计口径：ACC (%)、ROC-AUC (%)、NLL (nat)，2,000 次按源检查点聚类配对 bootstrap 95% CI（`seed=81011`），方向/单元 W/T/L（容差 `1e-12`），覆盖 `macro`、`upscale`、`downscale`、`source_M0..M3` 与 12 逐方向共 19 分层。

1. **主模型基准账**：`V4 − M_ref`、`V4 − A_mu`；
2. **核心三角归因账**：
   - `V4 − V4_S_corr`（相对文档必报纯源对照的整体差距）；
   - `V4_ST_corr − V4_S_corr`（同修正接口下，加入目标输入的纯效应）；
   - `V4 − V4_ST_corr`（同含目标输入下，减去 $\Theta_S$ 的纯效应）；
   - `V4 − V4_u0`（固定 $d_{S,T}$，拟合 $u$ 相对沿用 $w_{\mathrm{ref}}$ 的纯效应）；
   - `V4 − V4_no_wref` 与 `V4_no_wref − M_ref`（$w_{\mathrm{ref}}$ 偏置先验的独立效应）；
3. **双向 $C$ 谱与同尺度对照账**：在 $C \in \{0.01, 0.1, 1.0, 10.0\}$ 下比较 `V4_C_* − M_ref`、`V4_C_* − V4_S_corr_C_*` 与 `V4_C_* − V4_ST_corr_C_*`；
4. **$\tau$ 灵敏度与方差投影账**：`V4_tau_1e-2 − V4`、`V4_tau_1e-1 − V4`、`V4_d_parallel − V4`、`V4_d_orthogonal − V4`；
5. **历史 V3 标尺对照账**：`V4 − hist_v3_C3_rho0`、`V4 − hist_v3reg_locked_C`、`V4 − hist_v3reg_g001_C`（以及最优 $C$ 敏感性点仅作诊断标注）；
6. **外部社区标尺账**：`M_ref`、`V4`、`V4_S_corr`、`V4_ST_corr`、`V4_u0` 及敏感性面板关键点相对 DisRFM Table 22（`DisRFM-E 72.9167%`、`DisRFM-H 74.3167%`、`DisRFM-S 74.6833%`）在 19 分层上的跨协议 ACC 差距。

## 6. 隔离执行、盲封存与必选单测门禁

1. **隔离与确定性**：沿用 4 张 RTX 3090 一对一按源映射（`M0→GPU 0, M1→GPU 1, M2→GPU 2, M3→GPU 3`，无 DDP）完成冻结图特征/cavity 提取与单源独立闭式求解；全程强制单线程 BLAS/OMP、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`allow_tf32 = False`、`torch.use_deterministic_algorithms(True)`。Linux Landlock ABI ≥ 3 隔离规则与前序完全一致：协调器禁读标签/源图/历史档，每个单源 worker 仅读本源 `0600` 私有标签分片与只读无标签目标图，向独占子目录执行同目录原子写防 `EXDEV`。外部路径保存 `BLIND FREEZE <sha256>`，独立新进程执行 `score` 与 `verify` 并确认 `INDEPENDENT VERIFY ... units=36 rescored=True`。
2. **必选单元测试门禁（`tests/test_graphcpf_v4.py`，全部通过并归档 `logs/unit_tests.log` 后方可申请正式运行）**：
   - **正规方程残差恒等式与 Cholesky 正确性单测**：断言 Cholesky 先分解再求解与 `np.linalg.solve` 一致（`< 1e-12`），且 $\Theta_{ST}-\Theta_S$ 精确满足 $\frac{1}{2}(A_{ST}+\tau I)^{-1}[R_T - (A_T+\tau I)\Theta_S]$（`< 1e-11`）；
   - **解析梯度与强凸唯一解单测**：有限差分核验 L-BFGS 目标值与梯度误差 `< 1e-7`，验证目标函数严格凸、不同初值收敛至同一 $u^*$（`< 1e-6`），并显式测试求和 BCE + $\frac{1}{2C}\|u\|^2$ 口径不误写为平均 BCE + $\frac{1}{2}\|u\|^2$；
   - **精确回退与 `u=0` 分离单测**：
     - 分别断言：① 第二池精确等于完整源池时 $\Delta\Theta \equiv 0, d_{S,T} \equiv 0$ 且预测严格等于 $m_{\mathrm{ref}}$；② 源域或目标域无有效中心时严格回退 $m_{\mathrm{ref}}$；③ 单图 $k_G=0$ 与 $k_G=1$ 时 $d_{S,T}(G) = 0$（同时验证 $k_G=1$ 参与矩累积、$k_G=0$ 跳过）；
     - 单独断言：真实不同目标池下 `V4_u0`（$u=0$）保留 $w_{\mathrm{ref}}^\top d_{S,T}$ 而非退回 $m_{\mathrm{ref}}$；
   - **历史零标签回放单测**：36 单元 `A_mu`、`M_ref` 及历史 `V3 / V3-reg` 锚点回放误差 `< 1e-6`；
   - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端 Landlock 盲封存、摘要篡改拒绝与逐字节独立复算冒烟测试**。
