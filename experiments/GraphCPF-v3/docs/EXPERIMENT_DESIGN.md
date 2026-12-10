# GraphCPF-v3 预注册实验设计（主模型 + 3 项核心消融）

## 1. 研究范围、历史锚点与硬性边界

在 **Mutagenicity Edge Shift** 固定四域（M0–M2 各 1,084 图，M3 共 1,085 图，总计 4,337 图）全部 12 个有向迁移方向 × 3 个随机种子（0, 1, 2）= **36 个配对单元**上评测 `GraphCPF-v3`，目标训练标签预算严格为 **$K=0$**。

所有历史实验目录严格只读（`GraphCPF-v1`、`GraphCPF-v1-diag`、`GraphCPF-v2`、`GraphCPF-v2-noedge`、`GraphCPF-v2-scale-tune`）。预检与盲封存必须校验以下历史资产及 8 项 Mutagenicity 无标签原始数据文件的 SHA-256：

- `experiments/GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（只读复用 12 个冻结 2 层 `d=64` GINE 源检查点）；
- `experiments/GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（只读复用 `A_mu` 冻结源 Mean 头与源坐标，回放误差要求 `< 1e-6`）；
- `experiments/GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`（只读参照历史默认无边结果）；
- `experiments/GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`（固定 `λ=0.1` 的研发历史来源，本轮不再重新执行跨域 CV）；
- `experiments/GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`（只读参照 `d=64, λ=0.1` 单阶段耦合模型 `tuned_B / tuned_C / tuned_w_B_r_C`）。

所有 36 单元统一复用历史 `A_0`、`A_mu`、`B_var` 及 `scale-tune` Stage 1B `tuned_B / tuned_C / tuned_w_B_r_C` 的封存目标 logits 作为只读参照（逐数组校验与归档完全一致，不重训历史模型）。

---

## 2. 阶段 S：规范共享源条件参考 $M_{\mathrm{ref}}$

严格遵循 [`GraphCPF_v3_Design_CN.md`](GraphCPF_v3_Design_CN.md) §3.4，**不复用**按 `(seed, source, target)` 分别调度的旧 `tuned_B`，而是按 **`(source, seed)`** 独立训练 **12 个规范源条件参考 $M_{\mathrm{ref}}$**（4 源 × 3 种子），同一 `(source, seed)` 面向其全部 3 个目标域共享完全相同的 $M_{\mathrm{ref}}$ 参数与缓存：

- **冻结前置资产**：复算并校验冻结 2 层 `d=64` GINE、`A_mu` 源 Mean 头、图均衡源遮蔽值 $\bar q_S$ 及标准化统计 $(\mu_S, s_S)$，构造精确单中心遮蔽上下文 $(x_v, z_v)$。
- **结构与初始化**：无偏置两层 MLP $f_{\psi_S}(z) = W_{2,S}\operatorname{GELU}(W_{1,S}z)$（`64→112→64`，14,336 参数），$p_S(z) = z + f_{\psi_S}(z)$，$W_{2,S}=0$、$w_S=0$ 初始化；沿用历史 `no-edge` 初始化随机数流顺序以保证可追溯性。
- **训练配方**：仅使用本源全部有标签图，每轮步数 $\lceil N_S/64\rceil$，两条独立打乱源流 $(\mathcal S_1, \mathcal S_2)$，100 epochs，AdamW（$\psi_S$ `wd=1e-4`、$w_S$ `wd=0.0`），余弦学习率 `1e-3 → 1e-5`，$\lambda=0.1$，无分数变化约束，取固定末轮快照 $(\psi_S, w_S)$ 并封存至阶段 S 资产。
- **阶段 S 冻结缓存**：对全部源图与目标图预先计算并缓存冻结残差 $f_{\psi_S}(z_v)$、源关系向量 $r_S(G) = \mathcal C_G(x, p_S)$ 与完整源参考分数 $m_S(G) = m_\mu(G) + w_S^\top r_S(G)$；所有源参考输出严格 `detach`。

---

## 3. 阶段 A：主模型与 3 项核心消融（全 36 单元严格配对）

在全部 36 个 `(seed, source, target)` 单元上，所有 4 组模型均从**同一个冻结 $M_{\mathrm{ref}}$ 快照**（克隆 $\psi_0 = \psi_S$ 且显式 `requires_grad_(True)`，与源参数不共享存储）出发，使用**完全相同的每步批次序列、步数 $J=\max\{\lceil N_S/64\rceil, \lceil N_T/64\rceil\}$、100 epochs、新建 AdamW（重置动量，MLP `wd=1e-4`、读出权重 `wd=0.0`）及余弦学习率 `1e-3 → 1e-5`**。每组均包含严格配对的 `B`（第二池 $\mathcal D$ 为独立等量源图采样流）与 `C`（第二池 $\mathcal D$ 为当前无标签目标图 $\mathcal T$）：

| 组别 | 模型名（B / C） | 分类分数 $m(G)$ | 可训练读出 | 总损失 $\mathcal L$ | 归因问题 |
| --- | --- | --- | --- | --- | --- |
| **组 1：主模型** | `v3_B` / `v3_C` | $m_S(G) + (w_S + u)^\top d_\psi(G)$ | $u$（零初始化） | $\mathcal L_{\mathrm{cls}} + 0.1\,\mathcal L_{\mathrm{cond}}^{S,D} + 0.1\,\mathcal L_{\mathrm{step}}^{S,D}$ | 完整 V3 的总体性能与目标净增量 $C_3 - B_3$ |
| **组 2：消融 1（冻结读出）** | `u0_B` / `u0_C` | $m_S(G) + w_S^\top d_\psi(G)$ | **无**（$u\equiv 0$ 冻结） | $\mathcal L_{\mathrm{cls}} + 0.1\,\mathcal L_{\mathrm{cond}}^{S,D} + 0.1\,\mathcal L_{\mathrm{step}}^{S,D}$ | 放开可学习增量权重 $u$ 是净增益还是权重反噬？ |
| **组 3：消融 2（无步长约束）** | `rho0_B` / `rho0_C` | $m_S(G) + (w_S + u)^\top d_\psi(G)$ | $u$（零初始化） | $\mathcal L_{\mathrm{cls}} + 0.1\,\mathcal L_{\mathrm{cond}}^{S,D}$（$\rho=0$） | 拆分「移除 $u^\top r_S$ 的差分结构」与「$\mathcal L_{\mathrm{step}}$ 软约束」的独立作用 |
| **组 4：消融 3（同预算 V2 续训）** | `v2_cont_B` / `v2_cont_C` | $m_\mu(G) + (w_S + u)^\top r_\psi(G)$ | $u$（零初始化，等价于自 $w_S$ 续训 $w_R$） | $\mathcal L_{\mathrm{cls}} + 0.1\,\mathcal L_{\mathrm{cond}}^{S,D}$（$\rho=0$） | 排除额外 100 轮计算预算混杂，直接因果隔离移除 $u^\top r_S$ 的净效果 |

关键实现硬约束：
1. **差分实现**：$d_\psi(G) = \mathcal C_G(x, f_\psi(z) - f_{\psi_S}(z))$，无有效中心或 $k_G < 2$ 的图保留零向量；条件恢复损失 $\ell_{\mathrm{cond}}(G; p_\psi)$ 始终监督完整预测 $p_\psi(z) = z + f_\psi(z)$ 对 $x$ 的 MSE（$k_G > 0$ 的图等权平均）。
2. **$\mathcal L_{\mathrm{step}}$ 停梯度规则**：$\tilde a = \operatorname{sg}(w_S + u)$，
   $$\mathcal L_{\mathrm{step}}^{S,D} = \frac{1}{4}\left[\mathbb E_{G\sim\mathcal S}\big(\tilde a^\top d_\psi(G)\big)^2 + \mathbb E_{G\sim\mathcal D}\big(\tilde a^\top d_\psi(G)\big)^2\right]$$
   对 `u0` 组 $\tilde a = w_S$（本已冻结）；对 `v3` 组严禁让 $\mathcal L_{\mathrm{step}}$ 向 $u$ 反传梯度。
3. **初始化一致性门禁**：4 组模型在阶段 A 第 0 步（$\psi=\psi_S, u=0$）于目标图上的预测 logits 必须与 $M_{\mathrm{ref}}$ 的 $m_S(G)$ 逐图一致（最大绝对误差 `< 1e-6`）；`v2_cont` 在 $u=0, \psi=\psi_S$ 时同样精确等于 $m_S(G)$。
4. **反事实交叉替换诊断（零重训）**：对 `v3` 与 `rho0` 两组在末轮封存双向权重交叉替换（`(u_B, d_C)` 与 `(u_C, d_B)`）以及目标图上 $d_\psi(G)$ 沿节点方差轴 $v(G)$ 的平行/正交分解 logits（仅作为机制诊断，不修改主模型）。

---

## 4. 四卡并行、Landlock 隔离与独立复算协议

- **四卡按源域映射（无 DDP）**：`M0 → GPU 0`、`M1 → GPU 1`、`M2 → GPU 2`、`M3 → GPU 3`。运行前用 `nvidia-smi` 记录 4 卡空闲状态。全部 worker 启用 `torch.use_deterministic_algorithms(True)`、`allow_tf32 = False`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` 及单线程 CPU BLAS 环境变量。
- **标签与文件隔离**：沿用 `GraphCPF-v2-scale-tune` 已验证的 Landlock 沙箱：
  - `prepare-graphs --source N`（对原始图级标签执行拒读探测）输出无标签图分片；
  - `prepare-source --source N` 仅按固定域索引读取本源标签，写入 `0600` 权限私有源分片；
  - 盲协调器无权读取任何图级标签或私有源分片；每个源 worker 仅读本源私有标签、只读无标签图与历史锚点，仅向各自独占子目录执行**同目录原子写**（规避 Linux 6.2 Landlock `EXDEV`）。
- **单盲封存与独立复算**：全部 4 个源 worker（各自完成 3 个种子的阶段 S + 9 个单元的阶段 A）退出码均为 0 后，协调器单线程汇总封存 `reports/blind_manifest.json`（绑定源码、配置、历史锚点、12 个 $M_{\mathrm{ref}}$ 快照与全部 36 单元盲载荷），输出 `BLIND FREEZE <sha256>` 并将摘要写入仓库外绝对路径；随后由两个全新独立进程依次执行 `score` 与 `verify`，必须通过 `INDEPENDENT VERIFY units=36 rescored=True` 逐字节校验。

---

## 5. 无标签机理诊断与预注册评分对比账

### 5.1 必录无标签诊断（`reports/diagnostic_summary.json`）
1. **阶段 S 源参考统计**：12 个 $M_{\mathrm{ref}}$ 的 $\|w_S\|_2$、目标/源条件 MSE、源/目标关系向量方差余弦与平行能量比例、完整关系绝对 margin。
2. **阶段 A 漂移与量纲审计**（覆盖 `v3 / u0 / rho0 / v2_cont` 全部 `B / C`）：
   - 预测器偏离度 $\|\psi_{\mathrm{end}} - \psi_S\|_2 / (\|\psi_S\|_2 + 10^{-12})$；
   - 增量读出变化 $\|u\|_2$、$\|u\|_2 / (\|w_S\|_2 + 10^{-12})$、$\cos(w_S, w_S + u)$、配对 $\cos(u_B, u_C)$ 与 $\cos(a_B, a_C)$（`u0` 组须精确满足 $\|u\|_\infty = 0$）；
   - 目标与源图上的差分向量范数 $\|d_\psi(G)\|_2$、$d_\psi(G)$ 与节点方差 $v(G)$ 的余弦及平行能量占比；
   - 分数增量幅度 $|\Delta m(G)| = |a^\top d_\psi(G)|$（均值 / 中位数 / P90）与末轮 $\mathcal L_{\mathrm{step}}$ 源/目标分量实际数值（直接审计 $\rho=0.1$ 的有效作用量级）；
   - 同口径目标有边图条件 MSE（`A_mu`、`M_ref` 与全部 4 组 `B / C`）及配对 `C − B` 差值。

### 5.2 预注册统计与必报对比账（`results_aggregate.json` & `REPORT.md`）
所有配对差采用 **2,000 次按源检查点（种子 × 源域）聚类 bootstrap** 计算 95% CI，同步报告 ACC (%)、ROC-AUC (%)、NLL (nat) 及方向 / 单元 W/T/L（平局容差 $10^{-12}$，NLL 降低计为胜），覆盖 **macro（12 方向）、upscale、downscale、`source_M0..M3`、逐 12 方向，以及事后描述分层「剔除 `M3→M0/M1` 后的其余 10 方向」**（不生成重复的 `pilot_M*` 别名表）：

1. **源参考核对账**：`M_ref − A_mu`、`M_ref − historical tuned_B`（检验按源共享参考与按目标调度旧 `B` 的差异）；
2. **目标净增量账（4 组并行）**：`v3_C − v3_B`、`u0_C − u0_B`、`rho0_C − rho0_B`、`v2_cont_C − v2_cont_B`；
3. **相对源参考总变化账**：4 组 `B − M_ref`（审计阶段 A `lr=1e-3` 重启续训是否震荡或过拟合）与 `C − M_ref`；
4. **核心刀口归因账（组间对比 & 差中差）**：
   - **移除 $u^\top r_S$ 净效应**：`rho0_C − v2_cont_C`、`v3_C − v2_cont_C` 及两者 `C − B` 差中差；
   - **可学习增量权重 $u$ 净效应**：`v3_C − u0_C` 及 `(v3_C − v3_B) − (u0_C − u0_B)`；
   - **步长软约束 $\mathcal L_{\mathrm{step}}$ 净效应**：`v3_C − rho0_C` 及两者 `C − B` 差中差（重点检查 NLL 与 ACC 权衡）；
   - **相对历史最佳单阶段基线**：`v3_C / u0_C / rho0_C` 相对 `scale-tune` Stage 1B `tuned_C`（`73.516% / 0.69529`）与 `tuned_w_B_r_C`（`73.603% / 0.69419`）的配对差；
5. **外部标尺参照**：`M_ref` 及 4 组 `C` 相对 DisRFM Table 22（`DisRFM-E 72.92%`、`DisRFM-H 74.32%`、`DisRFM-S 74.68%`）的全 12 方向、分层及逐方向 ACC 距离（注明跨协议口径，仅作外部参照）。

---

## 6. 必选验收与测试门禁

正式运行前须完成全部代码实现、独立复核并通过全套单元测试（记录于 `logs/unit_tests.log`）：
1. **差分共变恒等式与边界单测**：验证 $d_\psi(G) = \mathcal C_G(x, f_\psi - f_{\psi_S}) \equiv r_\psi(G) - r_S(G)$（误差 `< 1e-6`），且 $k_G=0, 1$ 的图严格输出零向量、不影响无有效中心图的分类主路径；
2. **$\mathcal L_{\mathrm{step}}$ 停梯度与职责隔离单测**：构造单步反传，分别求导验证仅优化 $\mathcal L_{\mathrm{step}}$ 时 `u.grad is None`（或严格为 0）而 `predictor` 梯度非零，且仅优化 $\mathcal L_{\mathrm{cls}}$ 时 `u` 与 `predictor` 均有正确梯度；
3. **4 组模型行为区分单测**：验证第 0 步初始化 4 组 logits 均精确等于 $M_{\mathrm{ref}}$（误差 `< 1e-6`）；验证 `u0` 训练全程 `u` 恒为 0；验证 `v2_cont` 前向与原 V2 读出 $m_\mu + (w_S + u)^\top r_\psi$ 严格等价；验证阶段 S 源参考 `M_ref` 冻结参数在阶段 A 全程逐比特不变；
4. **历史零漂移回放单测**：验证全部 36 单元的 `A_mu` 回放最大误差 `< 1e-6`，且引用的历史 `A_0 / B_var / tuned_B / tuned_C` logits 与封存文件逐数组精确一致；
5. **4 卡并行 vs. 单卡串行逐比特等价单测 + CPU/CUDA Landlock 端到端冒烟测试**：验证 4 卡并行与单卡串行 `logits=exact, weights=exact`，且摘要篡改、越权标签读取均被正确拦截。

正式运行须等待用户审批，严格禁止运行后二次调参或选择性汇报。
