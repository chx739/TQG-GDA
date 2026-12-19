# GraphCPF 冲击 SOTA 潜力前三方案（主控 × 远端 Codex 双边盲审交叉验证）

> **日期**：2026-12-19  
> **适用口径**：严格 $K=0$（无目标标签训练、无目标标签调参/选轮次），TU Edge Shift 12 方向等权宏 Accuracy（%），对照 [DisRFM 公开标尺](../disrfm_baseline.md) Tables 22 / 20 / 18（DisRFM-S 与 DisRFM-H）。  
> **配套原始档案**：[远端 Codex 独立 7 分支盲审 Top 3 报告](codex_top3_sota_analysis.md)（`ctx_f17eccac1f72`） · [3×128 底座选拔赛实测台账与脚本](backbone_3x128/SUMMARY.md)

---

## 一、锁定基座与 SOTA 距离基线

按项目最新约定（`layers=3, hidden=128, batch=128, wd=1e-4`），经三集 9 配置选拔赛锁定两套纯源底座，并**强制将源端冻结特征 RMS-缩放 L2 FP64 逻辑回归重拟合（Source LR）作为统一基座读出**（双边 100% 共识：单步可从原生 AdamW 头回收 `+0.9 ~ +15.0 pp`）：

- **底座 A**：`LN_GINE_JK_SumSqrt`（3 层带边 GINE + Per-Node LayerNorm + 3 层 `Sum/√n` JK 拼接，384 维）
- **底座 B**：`LN_GINE_MeanSumSqrtMax`（3 层带边 GINE + Per-Node LayerNorm + 末层 `Mean + Sum/√n + Max` 拼接，384 维）

| 数据集 | 锁定快照参考 | A（原生 → 源 LR） | B（原生 → 源 LR） | DisRFM-S / H | 当前最优距 S / H 缺口 | 主要失分方向 |
|---|---|---:|---:|---:|---:|---|
| **Mutagenicity** | ep=200 | `70.79% → 71.73%` | `70.59% → 69.95%` | `74.68% / 74.32%` | `-2.95 / -2.59 pp` | `M3→M0`（`-6.9`）、`M3→M1`（`-7.8`）、`M1→M3`（`-6.5`） |
| **NCI1** | ep=200 | `57.85% → 67.30%` | `65.74% → 68.27%` | `68.99% / 69.70%` | **`-0.72 / -1.43 pp`** | B 已在 **7/12** 方向反超 H，缺口集中在 `N0→N3`（`-12.2`）与 `N1→N2`（`-7.9`） |
| **PROTEINS** | ep=60 | `56.37% → 71.33%` | `65.10% → 68.31%` | `73.73% / 75.38%` | `-2.40 / -4.05 pp` | 单向 `P1→P3` 差 `-21.56 pp`，叠加 `P3→P0`（`-5.5`）与 `P0→P3`（`-4.8`） |

> 注：以上里程碑仅用于诊断机会与缺口，正式评测严禁按目标结果跨数据集回选轮次或底座，须事先锁定统一策略（如统一 `ep=100` 或按源图数预注册规则：$N_S \ge 500$ 用 `ep=200`、$N_S < 500$ 用 `ep=60`）。

---

## 二、双边交叉验证核心结论与关键纠偏

1. **指标陷阱纠偏（Codex 关键发现）**：`cela-v3` 中 2-WL `fixed_fusion` 的 `+3.48 pp` 优势属于无阈值 **ROC-AUC**，而在正式 `GraphCPF-v12` Edge Shift 12 方向 **ACC** 上，`WL_Fusion` 三集均落后于 `Strong`（`-0.54 / -0.59 / -0.69 pp`）。因此**正式剔除朴素 `WL_Fusion`**，将其结构互补席位替换为在 V12/V13 三集 ACC 全线正增益的 **`AnswerDirect`**。
2. **纯源 vs 无标签目标利用的互补（主控关键补全）**：
   - Codex 严格按“三集正式 ACC 证据”筛选出的纯源三件套（`Frozen LR` + `E4` + `AnswerDirect`）稳健度最高，但**完全不使用目标图 $X_T$**，无法根治剧烈类别先验/截距反转（如 `P1→P3`、 `N0→N3`）与共性小→大错判（`M3→M0/M1`）。
   - 全仓库历史上唯二真正在 Mutagenicity 冲到 **`73.61%–74.09%`** 且从未在 3×128 或 NCI1/PROTEINS 测试过的 $K=0$ 目标利用组件是 **`OOF 半阻尼 Soft-BBSE`**（先验/截距校准）与 **`GraphCPF-v2/v4` 图内交叉共变闭式差分**。
3. **V15.1 定位**：双边一致判定原样 V15.1（`60+140`、无 LR 重拟合）三集均难以打过 DisRFM-S/H；若需验证 V15.1，只测 Codex 提出的**外科手术版**（Stage A 结束用 LR 解初始化头 + Stage B 源 margin 锚定 + 短预算 `200/20` 或 `60/10`）作为对照候选。

---

## 三、最终 Top 3 冲击 SOTA 方案（均严格 $K=0$，彼此正交可叠加）

以下三项均建立在 **“锁定 3×128 底座（A 与 B 分别独立）+ 冻结特征源端 RMS-缩放 L2 FP64 LR（`C=1`，含自由截距）”** 之上。

### 🥇 Top 1：`E4(LR) + AnswerDirect`（4 种子源概率平均 + 12 族单图结构规则残差）
- **历史硬证据**：
  - `E4`（独立 4 种子概率平均）：V13 三集相对 `E1` 依次提升 **`+0.87 / +0.85 / +1.26 pp`**（M/N/P）；V12 `Ensemble - Strong` 交叉印证 **`+0.78 / +0.68 / +0.19 pp`**。
  - `AnswerDirect`（单图 12 族二元拓扑规则答案残差 $p + (A - \mu_S) w_S$，纯源岭回归拟合，零目标训练）：V12 强宿主上相对 `Strong` 分别变化 **`-0.01 / +0.66 / +0.37 pp`**（N/P 95% CI 严格 > 0）；V13 `E4Answer` 相对 `E4` 再涨 **`+0.59 / +1.84 / +1.42 pp`**，三集均击败单个组件。
- **实现规格**：
  1. 在 **A 内部**与 **B 内部**分别训练 4 个独立随机种子源模型，严禁盲目混平均 A 与 B（避免稀释 A 在 `M3→0/1`、`P1→3` 以及 B 在 `N3→0` 的优势）。
  2. 每个种子在冻结特征上做 `s = max(RMS(X_S), 1e-6)` 缩放的 FP64 逻辑回归（`L2 C=1`），四种子等权平均预测概率得 `E4(LR)`。
  3. 复用 `GraphCPF-v12/v13` 的 12 族结构规则库，严格仅在源域去重、计算源阳性均值 $\mu_S$ 与归一化岭回归权重 $w_S$，将 $(A(G) - \mu_S) w_S$ 一次性加到 `E4(LR)` 概率上，保留阈值 `0.5`。
- **SOTA 预期与风险**：**NCI1（B）最有望率先打穿 DisRFM-S（`68.99%`）并逼近 H（`69.70%`）**；风险在于 `AnswerDirect` 输出可越界 `[0,1]` 并略降 AUC/升 NLL，且无法解决类别先验反转。

### 🥈 Top 2：`OOF 半阻尼 Soft-BBSE` 无标签先验/截距校准（叠于 `E4(LR)` 与 `E4Answer` 之上）
- **历史硬证据**：
  - [GraphCPF-prior](../../experiments/GraphCPF-prior/reports/ANALYSIS.md) 在旧 2×64 底座上将 Mutagenicity 从 `73.76%` 拉升至 **`74.07%`（全源半阻尼 SD，同步降 NLL 至 `0.6782`） / `74.09%`（近邻 NS）**，创全仓库 7 分支 Mutagenicity 单集最高 ACC，**12/12 方向全部判断对先验漂移符号**，先验 MAE 从 `11.11 pp → 3.34 pp`，单 `M3→M1` 拉升 `+1.38 ~ +2.71 pp`。
  - `cela-v3 S8c/S12/S13b` 跨 5 数据集独立证实规模偏移与类别先验强耦合。
- **实现规格**：
  1. 严格仅使用源域折外预测（5-fold OOF，避免样本内混淆矩阵偏乐观）构造软混淆矩阵 $\hat{C}_S \in \mathbb{R}^{2\times 2}$ 与源先验 $\hat{\pi}_S$。
  2. 对无标签目标池计算平均预测概率向量 $\bar{p}_T$，求解带正则/非负截断的 Soft-BBSE 权重 $\hat{w} = \hat{C}_S^{-1} \bar{p}_T$，估计目标先验 $\hat{\pi}_T$。
  3. 采用**半阻尼先验平移（`alpha = 0.5`，logit 平移量 $\Delta b = 0.5 \cdot \mathrm{clip}(\log \frac{\hat{\pi}_{T,1}/\hat{\pi}_{T,0}}{\hat{\pi}_{S,1}/\hat{\pi}_{S,0}}, -\log 5, \log 5)$）**，防止 `M3→M0` 类极端过冲。
  4. 同步评测两条分支：① **`E4(LR) + OOF Soft-BBSE`**（概率校准最干净）；② **`E4(LR) + AnswerDirect + OOF Soft-BBSE`**（先验校准与结构规则串联）。
- **SOTA 预期与风险**：直接瞄准 **PROTEINS `P1→P3`（`-21.56 pp`）**、**NCI1 `N0→N3`（`-12.24 pp`）** 与 **Mutagenicity `M3→M1`** 等最大失分黑洞；若混淆矩阵条件数差或 `E4` 在目标域系统性塌缩，反演可能带偏，故必须加 OOF + 半阻尼保护。

### 🥉 Top 3：`GraphCPF-v2 / v4` 图内交叉共变读出 + 闭式目标算子差分（升维移植至 3×128）
- **历史硬证据**：
  - `GraphCPF-v2`（图内对角交叉共变 $C_G(x,p)$）：2×64 底座 Mutagenicity 较均值底座 **`+1.21 pp`（12/0/0 全胜）**，`M3→M0/M1` 暴涨 `+1.72 / +1.38 pp`；`v2-noedge` 达 **`72.95%`**（超 DisRFM-E）。
  - `GraphCPF-v3-reg`：创全仓库正式复算最高 **`73.61%`**（超 GAA `73.00%`、RieGrace `72.72%`）。
  - [GraphCPF-v4](../../experiments/GraphCPF-v4/reports/ANALYSIS.md)（闭式岭矩差分 + 源监督凸读出）：**唯一通过全部预注册机制门槛**（相对强参考 `M_ref` **`+0.18 pp` CI > 0**，相对纯源修正 **`+0.40 pp` CI > 0**，`M3→M0 +0.80 pp`，全量耗时仅 95 秒）。
- **实现规格**：
  1. 直接复用锁定 3×128 底座冻结后的节点表征，按 `GraphCPF-v4` 闭式岭矩公式分别计算源算子 $\Theta_S$ 与域等权混合算子 $\Theta_{ST}$，提取图内对角交叉共变差分特征 $d_G$。
  2. 在源域以强 `LR` 预测为 offset 拟合凸增量读出 $u$（`C=1`，无自由截距），并在 4 种子上做 `E4` 集成；可进一步叠加 Top 2 的 `OOF 半阻尼 Soft-BBSE`。
- **SOTA 预期与风险**：专攻 **Mutagenicity `M3→M0/M1`**，且首次在 3×128 与 NCI1 / PROTEINS 上验证；风险在于 128 维节点基座上的岭矩条件数与正则 $\tau$ 需做源内稳定性检查（不碰目标标签）。

---

## 四、历史已证伪路线排雷清单（不再投入算力）

- `GraphCPF-v14`：属性排列线性标签矩估计（Mutagenicity 0/0/12 全负迁移 `-4.06 pp`）。
- `GraphCPF-v12/v13`：辅助任务错误拟合目标调整器（三集全低于单图 `AnswerDirect` 或错域对照）。
- `GraphCPF-v6~v11`、`SCDA-v1`、`TSBA R1–R19`、`TQG`：所有目标条件/谱目标/密度 score/MLLS/尺度对抗/掩码恢复在主检验中均未过关或与置乱无差。
- `cela-v3` 朴素 `WL_Fusion`（ACC 掉点）、`S10b` 纯神经 TTA（`TENT/EATA/SAR` 零增益或熵塌缩）与无门控 `SizeShiftReg`。
- 带 `BatchNorm` 的 3×128 骨干（PROTEINS 崩至 `53.9%–63.8%`）。

---

## 五、最小三卡快筛与正式晋级流程

1. **阶段 1 — 探索性快筛（3× RTX 4080 SUPER，预计 ~3–8 分钟）**：
   - `2 * 4080s` GPU 0 跑 Mutagenicity、GPU 1 跑 NCI1，`1 * 4080` 跑 PROTEINS。
   - 共训练 `3 数据集 × 4 源 × 2 底座 × 4 独立种子 = 96` 个基础源模型，缓存源/目标节点与图特征及 5 折 OOF 源概率。
   - 在完全相同的 96 个冻结模型上，CPU 侧先落盘封存再统一打分，同表对比：
     `Native` → `LR` → `E4(LR)` → `E4(LR)+AnswerDirect` → `E4(LR)+Soft-BBSE` → `E4(LR)+AnswerDirect+Soft-BBSE`（可选追加 `V4` 闭式交叉共变与外科手术版 V15.1）。
   - 统一报告 `ep=100`（主口径）与 `ep=60 / 200`（敏感性参考），A 与 B 严格分开报告，不做目标挑优。
2. **阶段 2 — 正式归档与机制验证（仅对快筛中真实逼近或打穿 DisRFM 的胜出方案启动）**：
   - 依据 [experiment_sop.md](../experiment_sop.md) 与 `experiments/_template` 新建正式实验目录，走独立 Codex Tier-1 代码复核 → Linux Landlock 物理隔离 → `BLIND FREEZE` → 独立评分与 `INDEPENDENT VERIFY rescored=True` → 补齐机制消融与 `ANALYSIS.md`。
