# GraphCPF-v3-reg 预注册实验设计

> 版本：2026-12-11。承接 [`GraphCPF-v3` 独立分析](../../GraphCPF-v3/reports/ANALYSIS.md)，保持 Mutagenicity Edge Shift 固定四域、冻结 2 层 `d=64` GINE 与零目标训练标签（`K=0`）不变，移除 $\mathcal L_{\mathrm{step}}$ 软约束，通过**源内零泄漏 5 折 CV + 固定轴敏感性盲封存**系统验证增量权重显式 L2 正则 $\gamma_u$、无约束冻结对照 `u0_rho0` 与 Stage A 学习率 $\mathrm{lr}_A$。

## 1. 科学动机与问题聚焦

`GraphCPF-v3` 已用同预算配对实验确立两项关键事实：
1. **差分读出结构有效**：去掉 $u^\top r_S$ 后，`C3_rho0` 相对同预算 `V2_cont_C` 取得三指标显著占优（`+0.325 pp ACC / +0.298 pp AUC / -0.0337 nat NLL`），将全 12 方向宏 ACC 推至全系列最高 **`73.764%`**（AUC **`79.853%`**，`C−B = +0.200 pp`，9/0/3，距 `DisRFM-H` 仅 `-0.55 pp`）。
2. **两项残余病灶精准定位**：
   - 预注册的 $\mathcal L_{\mathrm{step}}$（$\rho=0.1$）仅约束 C 的目标池而不约束 B 的目标池，将 `C3` 在 `M3→M0/M1` 的目标分数增量压低 67%–90%，导致这两个方向暴跌 `-2.65 / -2.71 pp`、整模 `C3 − B3 = -0.341 pp`；
   - `C3_rho0` 的 NLL 升至 `0.7655 nat` 主要源于 $u$ 无正则自由膨胀（$\|u\|_2 = 2.844 = 1.72\|w_S\|_2$）：仅做推理期事后置零 `C3_rho0_drop_u` 即可在 **36/36 单元全降 NLL**（`-0.0551 nat`，直降至 `0.7104`），同时仍保留 `73.598%` ACC。

本轮 `GraphCPF-v3-reg` 的核心检验问题是：
- **彻底关闭 $\mathcal L_{\mathrm{step}}$（$\rho \equiv 0$）** 后，直接对增量权重 $u$ 施加 batch 均值同尺度的显式 L2 正则 $\frac{\gamma_u}{2}\|u\|_2^2$（含 $u \equiv 0$ 冻结端点），并检验更温和的 Stage A 学习率 $\mathrm{lr}_A$，能否在**保住 `C3_rho0` 上迁与全方向目标净增益（ACC `~73.7%–73.9%`）的同时，把 NLL 压回 `~0.69–0.70 nat`**？

## 2. 范围、历史只读锚点与共享源参考复用

- **基准与单元**：Mutagenicity Edge Shift 固定四域（4,337 张图：`M0–M2` 各 1,084 张，`M3` 为 1,085 张），12 个有向迁移方向 × 3 种子（0、1、2）= **36 个配对单元**，目标训练标签预算 `K=0`。
- **历史目录严格只读**：严禁修改 `experiments/GraphCPF-v1/`、`GraphCPF-v1-diag/`、`GraphCPF-v2/`、`GraphCPF-v2-noedge/`、`GraphCPF-v2-scale-tune/`、`GraphCPF-v3/` 下任何文件。
- **启动前 `preflight` 强制核验的 SHA-256 锚点**：
  - `GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（只读复用 12 个冻结 2 层 `d=64` GINE 主干）
  - `GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（只读核验源 Mean 头与源统计坐标）
  - `GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`
  - `GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`（历史锁定 $\lambda=0.1$ 依据）
  - `GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`
  - `GraphCPF-v3/reports/blind_manifest.json`：`52c65d30c8d275d14a925bc3bd54bb1c19f87f3bdfea6ad98a7bb5e4fc86827f`（**只读核验并复用 12 个规范源参考 `M_ref` 的 SHA-256，以及历史 `B3_rho0 / C3_rho0` 基线 `73.564% / 73.764%`**）
  - `GraphCPF-v3/reports/diagnostic_manifest.json`：`7c64be4fc14f10031b6734b34220e2646c6b0e7518f27c33f7a637686b1d5007`
  - Mutagenicity 8 项无标签原始输入与域索引文件 SHA-256 与前序实验完全一致。

## 3. 精确算法与正则定义（$\rho \equiv 0$）

沿用 `GraphCPF-v3` 完整差分读出框架：冻结 2 层 `d=64` GINE、冻结源 Mean 头 $m_\mu(G)$（回放最大误差 `< 1e-6`）、源统计 $(\bar q_S, \mu_S, s_S)$、精确单中心 cavity 缓存 $(x_v, z_v)$、无偏置两层 MLP $f_\psi(z) = W_2\operatorname{GELU}(W_1 z)$（`64→112→64`）与图内差分共变 $d_\psi(G) = \mathcal C_G(x, f_\psi(z) - f_{\psi_S}(z))$（$k_G<2$ 严格置零）。

阶段 A 从对应 `(source, seed)` 的共享源参考 $M_{\mathrm{ref}} = (\psi_S, w_S)$ 克隆 $\psi_0 = \psi_S$（显式 `requires_grad_(True)`，不将 $W_2$ 清零）、$u_0 = 0$，重建全新 `AdamW`（`psi` 的 `weight_decay = 1e-4`，`u` 的 `weight_decay = 0.0`），跑满 `100 epochs`、余弦退火 `lr_A → 1e-5`（若 `lr_A = 1e-4`，终点仍为 `1e-5`）、`batch_size = 64`、$\lambda = 0.1$、$\rho \equiv 0$。

**总损失（显式 batch 同尺度 L2 惩罚，不再除以 $N_S$）**：
$$\mathcal L = \mathcal L_{\mathrm{cls}} + 0.1\,\mathcal L_{\mathrm{cond}}^{S,D} + \frac{\gamma_u}{2}\|u\|_2^2$$
- 当 $\gamma_u \in \{0,\; 10^{-3},\; 10^{-2},\; 5\times 10^{-2},\; 10^{-1},\; 5\times 10^{-1}\}$ 时，$u \in \mathbb R^{64}$ 为可训练参数（AdamW `weight_decay=0.0`，全部收缩严格来自显式项 $\frac{\gamma_u}{2}\|u\|_2^2$，精确梯度为 $\gamma_u u$）；
- 当 $\gamma_u = \text{"inf"}$（即冻结端点 `u0`）时，固定 $u \equiv 0$（不可训练 buffer，无惩罚项，仅优化 $\psi$），读出为 $m_S(G) + w_S^\top d_\psi(G)$。

## 4. 两阶段预注册实验方案

### 4.1 Stage 1A：源内零泄漏 5 折 CV 锁参（仅用源图与源标签）
- **隔离边界**：与 `GraphCPF-v2-scale-tune` Stage 1A 完全同级别隔离——4 个按源 worker 禁止访问任何目标图与其他源域标签，仅在各自源域内按固定随机种子 `81011` 做分层 5 折（4 源 × 3 种子 × 5 折 = 60 折）。
- **折内零泄漏重拟合**：每折仅使用该折训练子集重新计算源坐标 $(\bar q_{\mathrm{fold}}, \mu_{\mathrm{fold}}, s_{\mathrm{fold}})$、拟合 raw Mean 头（$C=1$，L-BFGS 最多 1000 步）并按 Stage S 规则（`100 epochs`, `λ=0.1`, `lr: 1e-3 → 1e-5`）拟合折内源参考 $M_{\mathrm{ref}}^{\mathrm{fold}}$；随后在该折训练子集上运行阶段 A 纯源 `B` 适配（两路独立折内源流，验证折不进入任何拟合或调度），仅在留出折上评估 ACC 与 NLL。
  > *注：冻结 v1 主干曾用完整源域训练，此 CV 衡量冻结表征上的适配器与正则/学习率选择，验证折标签不进入任何折内头、坐标或适配器拟合。*
- **两步全局网格与锁定规则**（先等权汇总折、种子、源域；在最高 CV ACC 减 `0.15 pp` 容差内选 CV NLL 最低；精确并列优先更大 $\gamma_u$，再优先更小 $\mathrm{lr}_A$）：
  - **Pass A1（固定 `lr_A = 1e-3`，选 $\gamma_u^*$）**：7 个点 `gamma_u ∈ [0, 0.001, 0.01, 0.05, 0.1, 0.5, "inf"]`；
  - **Pass A2（固定 Pass A1 全局胜者 $\gamma_u^*$，选 $\mathrm{lr}_A^*$）**：3 个点 `lr_A ∈ [1e-3, 3e-4, 1e-4]`（复用 A1 中 `lr_A = 1e-3` 的折明细，仅新增 2 个候选；共 9 个唯一候选）。
- 完整 60 折明细与锁定主配方 $(\gamma_u^*, \mathrm{lr}_A^*)$ 封存为 `reports/stage1a/cv_lock.json`，输出 `CV LOCK stage1a <sha256>` 并将摘要写到仓库外绝对路径。

### 4.2 Stage 1B：全 36 单元盲封存（主模型 + 完整敏感性与机制对照）
- **共享源参考与零漂移校验**：只读校验并复用 `GraphCPF-v3` 封存的 12 个共享源参考 $M_{\mathrm{ref}}$（若因本地清理缺失，则按完全一致的 Stage S 配方重建并断言 12 个参考权重与 `GraphCPF-v3/reports/blind_manifest.json` 哈希一致，或 `A_mu / M_ref` logits 回放误差 `< 1e-6`）。
- **主模型与必报配对模型（全 36 单元严格共享配对批序列与随机流）**：
  1. **静态与历史参照**：`A_0`、`A_mu`、`M_ref`、`hist_C3`（`73.295%`）、`hist_C3_rho0`（`73.764%`）、`hist_tuned_C`（`73.516%`）、`hist_tuned_w_B_r_C`（`73.603%`）；
  2. **CV 锁参主模型**：`locked_B / locked_C`（严格使用 Stage 1A 锁定的 $(\gamma_u^*, \mathrm{lr}_A^*)$）；
  3. **固定 `lr_A = 1e-3` 下的完整 $\gamma_u$ 曲线（7 组 B/C，若与主模型重合则直接复用）**：
     - `gamma_0_B / C`（$\gamma_u=0$，须断言与 `GraphCPF-v3` 封存的 `B3_rho0 / C3_rho0` 最大 logit 误差 `< 1e-6`）；
     - `gamma_0.001_B / C`、`gamma_0.01_B / C`、`gamma_0.05_B / C`、`gamma_0.1_B / C`、`gamma_0.5_B / C`；
     - `gamma_inf_B / C`（即无软约束冻结黑马 `u0_rho0_B / C`，固定 $u \equiv 0, \rho=0$）；
  4. **Stage A 学习率对照（固定 $\gamma_u^*$ 与关键锚点上的 `lr_A` 交叉校验，重合配方直接复用）**：
     - 固定 $\gamma_u^*$：`lr_1e-3_B / C`、`lr_3e-4_B / C`、`lr_1e-4_B / C`；
     - 两个无参锚点上的温和学习率对照：`rho0_lr3e4_B / C`（$\gamma_u=0, \mathrm{lr}_A=3\times 10^{-4}$）与 `u0_rho0_lr3e4_B / C`（$\gamma_u=\infty, \mathrm{lr}_A=3\times 10^{-4}$）；
  5. **零重训诊断反事实（一并盲封存）**：
     - 对 `locked_B / C` 与 `gamma_0_B / C` 封存事后置零 $u$ 反事实（`*_drop_u`），检验正 $\gamma_u$ 是否成功抹平了训练期 $u$ 的 NLL 过拟合债；
     - 对 `locked_B / C` 封存 $d_\psi(G)$ 沿图内节点方差轴分解的平行/正交反事实（`locked_B_d_parallel / orthogonal`、`locked_C_d_parallel / orthogonal`）。
- **敏感性纪律**：主模型严格且唯一由 Stage 1A `cv_lock.json` 决定，Stage 1B 敏感性面板仅用于机制归因与帕累托前沿分析，无权修改主模型。

## 5. 无标签机理诊断与预注册评分统计

1. **无标签诊断（`reports/stage1b/diagnostic_summary.json`）**：
   - 核验 `A_mu`、`M_ref`、`gamma_0` 相对历史封存的最大绝对误差（均须 `< 1e-6`）、Stage A 第 0 步初始 logits 与 `M_ref` 最大误差（`< 1e-6`）、float64 独立参考下的差分共变恒等式误差（`< 1e-5`）；
   - 记录全部配对 B/C 模型的参数漂移 $\|\psi - \psi_S\|_2 / (\|\psi_S\|_2 + 10^{-12})$、$\|u\|_2$、$\|u\|_2 / \|w_S\|_2$、$\cos(w_S, w_S+u)$、$\cos(a^B, a^C)$、目标恢复 MSE 及 `C − B`；
   - 记录源/目标全图上的 $|\Delta m(G)| = |a^\top d_\psi(G)|$、$|w_S^\top d_\psi(G)|$、$|u^\top d_\psi(G)|$ 均值/中位数/P90，以及显式正则项末轮值 $\frac{\gamma_u}{2}\|u\|_2^2$ 与目标 $d_\psi$ 平行能量比例。
2. **独立评分与必报对比账（`reports/stage1b/results_aggregate.json` 与 `reports/stage1b/REPORT.md`）**：
   - 2,000 次按源检查点聚类配对 bootstrap（种子 `81011`），报告 ACC (%)、ROC-AUC (%)、NLL (nat)、95% CI 与方向/单元 W/T/L（平局容差 `1e-12`），覆盖 `macro`、`upscale`、`downscale`、`source_M0..M3` 及 12 个逐方向（共 19 分层）。
   - **必报 6 笔核心对比账**：
     1. **锁参主模型账**：`locked_C − locked_B`（目标净增量）、`locked_B − M_ref`、`locked_C − M_ref`、`locked_C − hist_C3`、`locked_C − hist_C3_rho0`、`locked_C − hist_tuned_C`、`locked_C − hist_tuned_w_B_r_C`；
     2. **$\gamma_u$ 帕累托曲线账**：固定 `lr_A = 1e-3`，各正 $\gamma_u$ 与 `gamma_inf (u0_rho0)` 相对 `gamma_0 (C3_rho0)` 的 B/C 差值及目标净增量差中差 `Δ(C − B)`，量化 ACC 保留率与 NLL 压降幅度；
     3. **`u0_rho0` 黑马专题账**：`gamma_inf_C − gamma_inf_B`、`gamma_inf_C − hist_C3_rho0`、`gamma_inf_C − hist_C3_u0`（直接展示去掉 `L_step` 对冻结 $u$ 分支的解放效应）与 `gamma_inf_C − hist_tuned_C`；
     4. **学习率重启账**：固定 $\gamma_u^*$ 下的 `lr_3e-4 − lr_1e-3`、`lr_1e-4 − lr_1e-3`，以及 `rho0_lr3e4 − gamma_0`、`u0_rho0_lr3e4 − gamma_inf`（分别看 B 路、C 路与 `C − B`）；
     5. **事后置零与方差投影账**：`locked_C − locked_C_drop_u` vs. `gamma_0_C − gamma_0_C_drop_u`（验证 $\gamma_u$ 是否显著消除了 $u$ 的过拟合 NLL 债），以及 `locked_C_d_parallel / orthogonal − locked_C`；
     6. **外部标尺参照**：`locked_C`、`gamma_inf_C (u0_rho0)` 及关键 $\gamma_u$ 点相对 DisRFM Table 22（`DisRFM-E 72.9167%`、`DisRFM-H 74.3167%`、`DisRFM-S 74.6833%`）在 19 分层上的跨协议 ACC 差距（重点检查 `M3→M0`、`M3→M1` 与 `source_M0`）。

## 6. 四卡隔离执行、盲封存与必选单测门禁

1. **硬件与隔离**：4 张 RTX 3090 严格按源映射 `M0→GPU 0, M1→GPU 1, M2→GPU 2, M3→GPU 3`（无 DDP），强制确定性（`CUBLAS_WORKSPACE_CONFIG=:4096:8`、单线程 OMP/BLAS、`torch.use_deterministic_algorithms(True)`、`allow_tf32=False`）。Linux Landlock ABI ≥ 3 隔离与前序完全一致：协调器禁读标签/源图/历史档，Stage 1A worker 禁读目标图与他源标签，Stage 1B worker 仅读本源私有 `0600` 标签分片与只读无标签目标图；向独占目录执行**同目录原子替换**防 `EXDEV`。
2. **外部摘要链**：`stage1a-cv` 输出 `CV LOCK stage1a <cv_sha256>` 写至仓库外路径；`stage1b` 校验 `<cv_sha256>` 后输出 `BLIND FREEZE stage1b <blind_sha256>` 写至仓库外路径；独立新进程依次执行 `score` 与 `verify`，确认 `INDEPENDENT VERIFY stage1b <blind_sha256> units=36 rescored=True`。
3. **必选单元测试门禁（`tests/test_graphcpf_v3_reg.py`，全部通过并归档 `logs/unit_tests.log` 后方可申请正式审批）**：
   - **显式 $\gamma_u$ 解析梯度与优化器参数组单测**：验证 `u` 的 AdamW `weight_decay == 0.0`、显式损失项对 $u$ 的梯度与 $\gamma_u u$ 最大误差 `< 1e-6`、不随 $N_S$ 缩放；验证 $\gamma_u = \text{"inf"}$ 时 $u$ 为零 buffer 且无梯度；
   - **Stage 1A 折内零泄漏与两步选参单测**：验证折内重拟合坐标/Mean/源参考均只读训练折、留出折标签与任意目标图完全隔离、Pass A2 严格复用 Pass A1 重复候选折明细、并列打破规则精确符合预注册；
   - **历史零漂移单测**：验证 36 单元 `A_mu`、`M_ref` 零标签回放误差 `< 1e-6`，以及合成/真实无标签路径上 `gamma_0` 实现与 `GraphCPF-v3` `B3_rho0 / C3_rho0` 精确对齐；
   - **float64 参考差分恒等式（`< 1e-5`）与零初始化单测**；
   - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端 Landlock（1A → 1B → score → verify）篡改拒绝与逐字节复算冒烟测试**。
