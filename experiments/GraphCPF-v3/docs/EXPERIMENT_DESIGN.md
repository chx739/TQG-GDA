# GraphCPF-v3 预注册实验设计

> 版本：2026-12-11。严格依据 [`GraphCPF_v3_Design_CN.md`](GraphCPF_v3_Design_CN.md) 制定，补充 3 组核心机制消融与全链路零泄漏四卡执行规范。

## 1. 范围、数据与历史只读锚点

- **基准与单元**：Mutagenicity Edge Shift 固定四域（4,337 张图：`M0–M2` 各 1,084 张，`M3` 为 1,085 张），12 个有向迁移方向 × 3 种子（0、1、2）= **36 个配对单元**，目标训练标签预算 `K=0`。
- **历史目录只读**：严禁修改 `experiments/GraphCPF-v1/`、`GraphCPF-v1-diag/`、`GraphCPF-v2/`、`GraphCPF-v2-noedge/`、`GraphCPF-v2-scale-tune/` 下的任何文件。
- **启动前强制核验的 SHA-256 锚点**：
  - `GraphCPF-v1/reports/blind_manifest.json`：`94488ff199d01c40eb52797c756665c9bed2128baa5119cb30204590bf8a2b84`（只读复用 12 个冻结 2 层 `d=64` GINE 源检查点）
  - `GraphCPF-v2/reports/blind_manifest.json`：`a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（只读核验源 Mean 头与坐标）
  - `GraphCPF-v2-noedge/reports/blind_manifest.json`：`d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`
  - `GraphCPF-v2-scale-tune/reports/stage1a/cv_lock.json`：`926bdbfbfa0d2199041ba92dfbf43e00309f17cb7b963b938d1777759eda96cc`（历史固定配方 $\lambda=0.1$ 依据）
  - `GraphCPF-v2-scale-tune/reports/stage1b/blind_manifest.json`：`5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`（只读核验 64 维历史耦合基线 `tuned_B 73.290%` / `tuned_C 73.516%` / `tuned_w_B_r_C 73.603%`）
  - 8 项 Mutagenicity 无标签原始输入与域索引文件的 SHA-256 与前序实验完全一致。

## 2. 阶段 S：按 `(source, seed)` 规范构建共享源参考 $M_{\mathrm{ref}}$

- **不复用按 transfer 分开训练的旧 `B`**：因为历史 `scale-tune` 的 `tuned_B` 步数与随机流耦合了目标池长度 `max(ceil(N_S/64), ceil(N_T/64))`。本实验按设计稿 §3.4.2，仅以 `(source, seed)` 为键在源域内规范训练 **12 个共享源条件参考** $M_{\mathrm{ref}} = (\psi_S, w_S)$，同一源检查点面向 3 个目标域复用同一份 $M_{\mathrm{ref}}$。
- **主干与坐标**：复用 `GraphCPF-v1` 12 个冻结 2 层 `d=64` GINE 与 `GraphCPF-v2` 封存的源 Mean 头 $m_\mu(G)$（回放最大绝对误差 `< 1e-6`）及源统计 $(\bar q_S, \mu_S, s_S)$；沿用精确单中心 cavity 缓存得到 $(x_v, z_v)$。
- **结构与训练配方**：无偏置两层 MLP $f_{\psi_S}(z) = W_{2,S}\operatorname{GELU}(W_{1,S}z)$（`64→112→64`，14,336 参数），$W_{2,S}=0, w_S=0$ 初始化；两条独立源流 $\mathcal S_1, \mathcal S_2$，每轮步数 $\lceil N_S/64 \rceil$，共 `100 epochs`，`batch_size=64`，`AdamW`（`psi` 的 `weight_decay=1e-4`，`w_S` 的 `weight_decay=0.0`），余弦学习率 `1e-3 → 1e-5`，$\lambda=0.1$，取末轮并彻底冻结 $F_0, m_\mu, \psi_S, w_S$。
- **静态参照同步封存**：每单元同步封存历史 `A_0`、`A_mu`、`stage1b/tuned_B`、`stage1b/tuned_C`、`stage1b/tuned_w_B_r_C` 以及本轮规范参考 `M_ref` 的目标 logits（`A_0 / A_mu` 与历史封存精确相等）。

## 3. 阶段 A：主模型与 3 组核心机制消融（36 单元严格配对）

所有阶段 A 模型均从对应 `(source, seed)` 的同一份冻结源参考 $M_{\mathrm{ref}} = (\psi_S, w_S)$ 独立深拷贝 $\psi_0 = \psi_S$（显式恢复 `requires_grad=True`，不将 $W_2$ 再次清零），$u_0 = 0$，**重建全新 `AdamW`**（`psi` 的 `weight_decay=1e-4`、`u` 的 `weight_decay=0.0`），执行完全相同的 `100 epochs`、每轮 $J = \max\{\lceil N_S/64 \rceil, \lceil N_T/64 \rceil\}$ 步、余弦学习率 `1e-3 → 1e-5`、$\lambda=0.1$ 与配对批序列（`B` 路第二池取等量独立源流 $\mathcal S_2$，`C` 路第二池取无标签目标池 $\mathcal T$）。

| 组别 | 模型对（B / C） | 读出公式 $m(G)$ | 增量权重 $u$ | 分数变化约束 $\rho$ | 回答的因果归因问题 |
| --- | --- | --- | :---: | :---: | --- |
| **主模型（V3）** | `B3` / `C3` | $m_S(G) + (w_S + u)^\top d_\psi(G)$ | 可学习 | `0.1`（`sg(w_S+u)`） | V3 完整差分读出 + 软约束的目标净增量 `C3 − B3` 与总表现 `C3 − M_ref` |
| **消融 1（冻结 $u$）** | `B3_u0` / `C3_u0` | $m_S(G) + w_S^\top d_\psi(G)$ | **固定 `0`** | `0.1`（`sg(w_S)`） | 控制 $\rho=0.1$ 不变，单变量检验可学习 $u$ 相对硬冻结源权重 $w_S$ 是增益还是反噬 |
| **消融 2（无软约束）** | `B3_rho0` / `C3_rho0` | $m_S(G) + (w_S + u)^\top d_\psi(G)$ | 可学习 | **`0.0`** | 控制差分读出结构不变，单变量拆离 $\mathcal L_{\mathrm{step}}$ 软约束对 ACC/AUC/NLL 的净贡献 |
| **消融 3（同预算 V2 续训）** | `V2_cont_B` / `V2_cont_C` | $m_\mu(G) + (w_S + u)^\top r_\psi(G)$ | 可学习（含 $u^\top r_S$） | **`0.0`** | 控制同一 $M_{\mathrm{ref}}$ 起点与额外 100 轮预算，与 `B3_rho0 / C3_rho0` 单挑验证**砍掉 $u^\top r_S$** 的纯粹因果收益 |

**核心实现细则**：
1. 差分共变实现严格遵循设计稿 §3.5：先计算 $\delta p_v = f_\psi(z_v) - f_{\psi_S}(z_v)$，再经图内共变算子 $\mathcal C_G(x, \delta p)$ 得到 $d_\psi(G)$，并在单元测试中验证与 $r_\psi(G) - r_S(G)$ 的数值等价性（误差 `< 1e-5`）；$k_G < 2$ 的图严格置 $d_\psi(G) = 0$。
2. $\mathcal L_{\mathrm{step}}^{S,D} = \frac{1}{4}\big[\mathbb E_{\mathcal S}((\tilde a^\top d_\psi(G))^2) + \mathbb E_{\mathcal D}((\tilde a^\top d_\psi(G))^2)\big]$ 中 $\tilde a = \operatorname{sg}(w_S + u)$，严格只对 $\mathcal L_{\mathrm{step}}$ 中的 $a$ 停梯度，绝不对 $\mathcal L_{\mathrm{cls}}$ 中的 $a$ 或 $\mathcal L_{\mathrm{step}}$ 中的 $d_\psi$ 停梯度。
3. **零重训辅助诊断反事实（一并盲封存）**：
   - 对 `B3 / C3` 与 `B3_rho0 / C3_rho0` 额外封存**事后置零 $u$ 反事实**（$m_S(G) + w_S^\top d_\psi(G)$，记作 `*_drop_u`），量化训练出的 $u$ 在测试推理时贡献了多少实际分数变化；
   - 对 `V2_cont_B / C` 额外封存**双向权重交叉替换**（`V2_cont_w_B_r_C` 与 `V2_cont_w_C_r_B`），直接核验同预算直接续训 V2 是否复现了权重反噬；
   - 对 `C3 / B3` 同步记录目标域上 $d_\psi(G)$ 沿节点方差轴 $v(G)$ 的平行/正交投影能量与分量反事实（`C3_d_parallel` / `C3_d_orthogonal` 及对应 `B3` 版本），在不强行硬投影的前提下看清增量 $d_\psi$ 的几何去向。

## 4. 无标签机理诊断与预注册评分统计

### 4.1 无标签诊断（`reports/diagnostic_summary.json`）
- **起点与恒等性**：`A_mu` 历史回放误差（须 `< 1e-6`）；阶段 A 初始化第 0 步所有模型与 $M_{\mathrm{ref}}$ 的最大绝对 logit 误差（须 `< 1e-6`）；$d_\psi$ 差分法与 $r_\psi - r_S$ 直接作差的最大数值残差。
- **参数与增量幅度诊断（直击重启震荡与 $\rho=0.1$ 灵敏度）**：
  - 全部 4 组阶段 A 模型（`B / C`）末轮相对源参考的相对参数漂移 $\|\psi - \psi_S\|_2 / (\|\psi_S\|_2 + 10^{-12})$、增量权重范数 $\|u\|_2$、$\|u\|_2 / \|w_S\|_2$、$\cos(w_S, w_S + u)$、$\cos(a^B, a^C)$；
  - 源域与目标域全图上 $|\Delta m(G)| = |a^\top d_\psi(G)|$ 与 $|w_S^\top d_\psi(G)|$、$|u^\top d_\psi(G)|$ 的均值 / 中位数 / P90，以及对应的 $\mathcal L_{\mathrm{step}}$ 末轮实际量级（源/目标分别记录）；
  - 目标有边图上的同口径条件恢复 MSE（`A_mu`、`M_ref` 及全部 4 组 `B / C` 的均值及 `C − B` 差值），以及 $d_\psi(G)$ 在源/目标有效图上的方差平行能量占比与与 $r_S(G)$ 的相对 L2 比值。

### 4.2 独立评分与必报对比账（`reports/results_aggregate.json` 与 `reports/REPORT.md`）
- 指标：ACC (%)、ROC-AUC (%)、NLL (nat，越低越优)。
- 分层：全 12 方向等权宏平均（`macro`）、`upscale`（6 方向）、`downscale`（6 方向）、`source_M0..M3`（各 3 方向）及 12 个逐方向（共 19 分层，不生成重复的 `pilot_*` 别名表；`REPORT.md` 使用固定小数位格式并同时输出 `macro`、分层及 12 方向核心对照表）。
- 推断：2,000 次按源检查点（源域内重抽样 3 种子并保留全部 3 个配对目标）聚类配对 bootstrap 95% CI，同步报告方向 W/T/L 与单元 W/T/L（平局容差 `1e-12`）。
- **核心必报对比账**：
  1. **源参考核对账**：`M_ref − A_mu`、`M_ref − historical tuned_B`（核验按源规范训练的 $M_{\mathrm{ref}}$ 与历史 `scale-tune` 64 维源端表现的一致性）；
  2. **V3 主模型账**：`C3 − B3`（目标净增量）、`B3 − M_ref`（纯源续训与新读出漂移）、`C3 − M_ref`（总变化）、`C3 − historical tuned_C`、`C3 − historical tuned_w_B_r_C`；
  3. **消融 1（$u$ 的净贡献）**：`C3 − C3_u0`、`B3 − B3_u0`、目标净增量差中差 `(C3 − B3) − (C3_u0 − B3_u0)`，以及 `C3 − C3_drop_u`；
  4. **消融 2（$\mathcal L_{\mathrm{step}}$ 的净贡献）**：`C3 − C3_rho0`、`B3 − B3_rho0`、目标净增量差中差 `(C3 − B3) − (C3_rho0 − B3_rho0)`；
  5. **消融 3（砍掉 $u^\top r_S$ 的同预算因果账）**：`C3_rho0 − V2_cont_C`、`B3_rho0 − V2_cont_B`、`(C3_rho0 − B3_rho0) − (V2_cont_C − V2_cont_B)`，以及完整主模型 `C3 − V2_cont_C` 与 `V2_cont` 双向交叉替换主效应；
  6. **外部标尺参照**：`M_ref`、`C3`、`C3_u0`、`C3_rho0`、`V2_cont_C` 相对 DisRFM Table 22（`DisRFM-E 72.9167%`、`DisRFM-H 74.3167%`、`DisRFM-S 74.6833%`）在宏平均、分层与逐 12 方向上的 ACC 差距（明确标注为跨协议公开均值参照）。

## 5. 四卡隔离执行、盲封存与验收门禁

1. **硬件并行与确定性**：本机 4 张 RTX 3090 严格按源域一对一绑定（`M0→GPU 0`、`M1→GPU 1`、`M2→GPU 2`、`M3→GPU 3`，无 DDP）。强制启用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`PYTHONDONTWRITEBYTECODE=1`、单线程 BLAS/OMP、`torch.use_deterministic_algorithms(True)`、`allow_tf32 = False`。
2. **Linux Landlock 进程级隔离**：
   - `prepare-graphs --source N` 切分无标签图并实测拒绝读取图标签；`prepare-source --source N` 按域索引生成权限 `0600` 的单源标签分片。
   - Stage S 与 Stage A 均由无标签权限的协调器拉起 4 个按源隔离的 worker 子进程：Stage S worker 禁止访问任何目标图与他源标签；Stage A worker 仅允许读本源标签分片与只读无标签目标图；所有输出向独占目录执行**同目录原子替换**（防 Linux 6.2 `EXDEV`）。
   - 全部 4 worker 退出码为 0 后，协调器汇总写出 `reports/blind_manifest.json` 并打印 `BLIND FREEZE <sha256>`，同时将摘要写入仓库外新路径。随后由两个独立新进程依次执行 `score` 与 `verify`（逐字节核验 `results_aggregate.json`、`diagnostic_summary.json`、`REPORT.md`、`diagnostic_manifest.json`，确认输出 `INDEPENDENT VERIFY ... units=36 rescored=True`）。
3. **必选单元测试门禁（全部通过并记录 `logs/unit_tests.log` 后方可申请正式运行）**：
   - **差分共变与零初始化单测**：验证 $d_\psi(G) = \mathcal C_G(x, f_\psi - f_{\psi_S})$ 与 $r_\psi(G) - r_S(G)$ 逐图一致（`< 1e-5`）、$k_G < 2$ 严格置零、初始化时 $m_{\psi_S, 0}(G) \equiv m_S(G)$（`< 1e-6`）、$p_\psi = p_S$ 时任意非零 $u$ 不改变预测；
   - **停止梯度与职责边界单测**：解析校验 $\mathcal L_{\mathrm{step}}$ 对 $u$ 梯度严格为 `0` 而对 $\psi$ 梯度非零；$\mathcal L_{\mathrm{cls}}$ 同时对 $\psi$ 和 $u$ 产生非零梯度（第 1 步先更新 $\psi$ 使 $d_\psi \neq 0$，第 2 步起 $u$ 梯度非零）；验证源参考 $\psi_S, w_S$ 全程冻结且与克隆体不共享内存；
   - **3 组消融结构单测**：验证 `u0` 全程 $u \equiv 0$ 且无梯度、`rho0` 无 $\mathcal L_{\mathrm{step}}$ 贡献、`V2_cont` 精确保留 $u^\top r_S(G)$ 且初始 logits 等于 $M_{\mathrm{ref}}$；
   - **历史锚点与 `A_mu` 36 单元零误差回放单测**（无标签路径）；
   - **4 卡并行 vs. 单卡串行逐比特等价单测** + **CPU/CUDA 端到端 Landlock 盲封存、篡改拒绝与独立复算冒烟测试**。
