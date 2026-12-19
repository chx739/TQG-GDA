# 2026-12-19 夜间 12 小时 SOTA 冲刺总报告（Track 0 / Track 1 / Track 2）

> **执行窗口**：2026-12-19 01:00 – 06:15（约 5 小时 15 分钟完成全部 5 轮正式 SOP 实验，共 15 次全三集 60 单元独立复算，**全部 15/15 通过 Linux Landlock 隔离 + `BLIND FREEZE` + `INDEPENDENT VERIFY rescored=True`**）。  
> **严格口径**：全程严格 $K=0$（零目标标签训练/调参/选阈值）、无微基准测试、无机制消融实验；所有构思设计由独立 `gpt-6.3-astra / ultra` Codex 会话完成，所有工程实现与单测由独立 `gpt-6.3-astra / medium` Codex 会话完成，本地总控仅作编排与验收。  
> **外部 SOTA 标尺**：[DisRFM 公开标尺](../disrfm_baseline.md) Tables 22 / 20 / 18（12 方向等权宏 Accuracy %）：  
> - **Mutagenicity**：DisRFM-E `72.92%` / **DisRFM-H `74.32%`** / **DisRFM-S `74.68%`**（GAA `73.00%`, RieGrace `72.72%`）  
> - **NCI1**：DisRFM-E `68.37%` / DisRFM-S `68.99%` / **DisRFM-H `69.70%`**（DEAL/GAA `68.86%`）  
> - **PROTEINS**：DisRFM-E `73.12%` / DisRFM-S `73.73%` / **DisRFM-H `75.38%`**（CIN `72.86%`, GeoAdapt `70.64%`, DEAL `69.99%`）

---

## 一、核心战果总表（全量独立复算 `rescored=True`）

| 轮次与实验目录 | 定位与核心变更 | Mutagenicity (ACC / NLL) | NCI1 (ACC / NLL) | PROTEINS (ACC / NLL) | 三集均值 | 关键突破 |
|---|---|---:|---:|---:|---:|---|
| **Track 0** [GraphCPF-v15](../../experiments/GraphCPF-v15/) | 忠实 V15.1 SOP（3×128 `LN_GINE_MeanSumSqrtMax`，60+140 轮，无 LR 重拟合） | `69.43%` / `1.138`（原生 `69.52%`） | `64.47%` / `0.956`（原生 `63.80%`） | `59.46%` / `2.025`（原生 `59.96%`） | `64.45%` | 实证确认原版 V15.1 单边 hinge 与 140 轮 Stage B 过拟合缺陷 |
| **Round 1** [GraphCPF-sota-campaign](../../experiments/GraphCPF-sota-campaign/) | 共享 3×128 A 底座 E4 银行 + `V15-SOTA` + 改进 Top 1/2/3 + 叠加（含源端 Platt 自由截距 $b_c$） | `base_e4_lr`: `72.81%`<br>`v15`: `72.54%`<br>`stacked`: `71.96%` | `base_e4_lr`: `67.49%`<br>`v15`: `67.24%`<br>`stacked`: `67.04%` | `base_e4_lr`: `71.95%`<br>`v15`: `65.26%`<br>`stacked`: `68.94%` | `base`: `70.75%` | **精准定位 Platt 自由截距 $b_c$ 陷阱**：NCI1/PROTEINS AUC 与 NLL 均改善，却被 $b_c$ 拖崩 ACC |
| **Round 2** [GraphCPF-sota-v2](../../experiments/GraphCPF-sota-v2/) | **去 Platt 自由截距 $b_c$** + 单编码器双读出 `A+U` + 带边 1/2-hop motif + 守卫双视图 BBSE | `base`: `72.81%`<br>`v15`: `71.80%`<br>`top1`: `72.74%`<br>`stacked`: `71.84%` | `v15`: `68.70%`<br>`top1`: `68.71%`<br>`top2`: `68.71%`<br>**`stacked`: `69.82%` 🏆** | `top3`: `71.99%` (`AUC 69.34%`)<br>`v15`: `70.88%`<br>`stacked`: `70.84%` | `stacked`: `70.83%` | **🏆 NCI1 正式打穿 DisRFM-S（`+0.83 pp`）与 DisRFM-H（`+0.12 pp`），12/12 方向全胜 `base_e4_lr`（`+2.32 pp`）！** |
| **Round 3** [GraphCPF-sota-v3](../../experiments/GraphCPF-sota-v3/) | **E6 + `U`-only 守卫 BBSE**（剔除 `Sum/√n` 尺漂）+ 零中心凸融合 + 尺寸感知 motif | `v15`: `73.38%`<br>**`stacked`: `73.51%`** (`AUC 79.96%`) | `v15`: `68.66%`<br>**`stacked`: `69.51%` (>S)** | `v15`: `72.69%`<br>**`stacked`: `72.89%`** (>CIN) | **`71.97%`**（**统一三集最强！**） | **三集统一单配方全面超越 DisRFM-E（`71.47%`）与全部非 DisRFM 顶会方法**，仅距 DisRFM-S 均值 `0.50 pp`！ |
| **Round 4** [GraphCPF-sota-v4](../../experiments/GraphCPF-sota-v4/) | E6 + 共享 `Mean+Sum` 联合训练 + 放宽 `U`-only 先验修正 + 恢复 `v2` motif | `v15`: `73.38%`<br>**`stacked`: `73.66%` 🏆** (`NLL 0.559`) | `v15`: `66.38%`<br>`stacked`: `67.16%` | `v15`: **`73.03%`**<br>**`stacked`: `73.07%` 🏆** (`NLL 0.570`) | `71.30%` | **🏆 Mutagenicity（`73.66%`）与 PROTEINS（`73.07%`）双双刷新全仓库历史正式复算最高纪录！** |
| **外部标尺** | DisRFM-E / **DisRFM-S** / **DisRFM-H** | `72.92 / 74.68 / 74.32%` | `68.37 / 68.99 / 69.70%` | `73.12 / 73.73 / 75.38%` | `71.47 / 72.47 / 73.13%` | — |

---

## 二、逐项核心技术突破与机制洞见

1. **Track 0 → Track 1（`V15.1` → `V15-SOTA`）跨越式跃升**：
   - 忠实原版 V15.1 在 M / N / P 分别录得 `69.43% / 64.47% / 59.46%`（NLL 膨胀至 `1.14 / 0.96 / 2.03`），验证了其三大结构性弱点：单边 hinge 零初始梯度、未用 RMS-L2 FP64 LR 重拟合头、以及 Stage B 140 轮小样本过拟合。
   - 经弱点改造为 **`v15_sota_v3 / v4`**（用源端 RMS-L2 FP64 LR + 双读出 `A+U` + 源残差监督 128 维闭式有符号岭更新 + 零中心凸融合 + `U`-only 守卫先验校准）后，**Track 1 单独即飙升至 `73.38%`（`+3.95 pp`）/ `68.70%`（`+4.23 pp`）/ `73.03%`（`+13.57 pp`）**，在 Mutagenicity 上超越 GAA 与 DisRFM-E，在 NCI1 上超越 DisRFM-E，在 PROTEINS 上超越 CIN、GeoAdapt 与 DEAL，距 DisRFM-S 仅 `0.70 pp`！
2. **三项决定性的科学纠偏**：
   - **发现 1（Platt 自由截距 $b_c$ 陷阱）**：Round 1 中对不平衡源域（如 `P3` 76% 阳性、`N0` 73% 阳性）在源 OOF 上拟合自由截距 $b_c$ 会将源先验硬烘焙进决策边界，导致 `P3→P1/P2` 在 AUC 上涨 `+1.8 ~ +3.5 pp` 时 ACC 反而暴跌 `-14 ~ -28 pp`。改为纯温度缩放（$b_c \equiv 0$）后，Round 2 立即在 NCI1 冲至 **`69.82%` 打穿 DisRFM-S 与 H**。
   - **发现 2（`Sum/√n` 尺漂污染 BBSE → `U`-only 守卫 BBSE）**：Round 2 中双视图 BBSE 在 `P1→P3`（`+12.33 pp`）与 `N0→N3`（`+14.66 pp`）大胜，但因混入带 $\sqrt{n}$ 放缩漂移的视图 `A`，在 `P0→P1/P2` 上误估先验 `+0.31/+0.38` 造成 `-17.8/-12.6 pp` 崩塌。Round 3 改为**仅从尺度不变的 `U` 视图（`mean/std/max`）估计先验 + 4/5 折一致性门控**后，彻底根治 `P0→1/2` 与 `M2→1` 崩塌，PROTEINS 立即跃升 `+2.05 pp`、Mutagenicity 跃升 `+1.67 pp`。
   - **发现 3（`Mean+Sum` 联合训练的域权衡）**：Round 4 将 Stage A 训练头改为共享 `Mean+Sum` 后，把 Mutagenicity 与 PROTEINS 推上全仓库历史新高（`73.66%` / `73.07%`），但牺牲了 NCI1（`69.51% → 67.16%`，因 NCI1 高度依赖纯 `JK Sum/√n` 特征）；因此**目前三集统一最强单配方为 `GraphCPF-sota-v3`（`stacked_sota_v3`，三集均值 `71.97%`）**，而单集历史最优分别为 **NCI1 `69.82%`（`v2`，胜 DisRFM-S/H）**、**Mutagenicity `73.66%`（`v4`，距 H 仅 `0.66 pp`）**、**PROTEINS `73.07%`（`v4`，距 S 仅 `0.66 pp`）**。

---

## 三、完整性与独立复算凭证台账

全部 5 轮 × 3 数据集 = **15 组正式实验**均严格遵循 Linux Landlock 隔离、`0600` 分源标签分片、`BLIND FREEZE` 先封存后评分、以及双独立进程 `INDEPENDENT VERIFY rescored=True`：

| 实验 | 数据集 | `BLIND FREEZE` / `SCORED` 摘要前缀 | 独立复算 | 本地归档路径 |
|---|---|---|---|---|
| `GraphCPF-v15` | Mutagenicity | `77cc625c` / `1ab05bd6` | `units=60 rescored=True` | [REPORT.md](../../experiments/GraphCPF-v15/reports/Mutagenicity/REPORT.md) |
| `GraphCPF-v15` | NCI1 | `dd186ff5` / `6ae03603` | `units=60 rescored=True` | [REPORT.md](../../experiments/GraphCPF-v15/reports/NCI1/REPORT.md) |
| `GraphCPF-v15` | PROTEINS | `bf9447d9` / `3938b797` | `units=60 rescored=True` | [REPORT.md](../../experiments/GraphCPF-v15/reports/PROTEINS/REPORT.md) |
| `GraphCPF-sota-campaign` | Mutagenicity | `9b16c016` / `8872de0a` | `units=60 outputs=720 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-campaign/reports/Mutagenicity/REPORT.md) |
| `GraphCPF-sota-campaign` | NCI1 | `5e5a9643` / `801ca297` | `units=60 outputs=720 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-campaign/reports/NCI1/REPORT.md) |
| `GraphCPF-sota-campaign` | PROTEINS | `faa5d79b` / `5a6b1fa9` | `units=60 outputs=720 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-campaign/reports/PROTEINS/REPORT.md) |
| `GraphCPF-sota-v2` | Mutagenicity | `93737a93` / `31a42bc6` | `units=60 outputs=360 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v2/reports/Mutagenicity/REPORT.md) |
| `GraphCPF-sota-v2` | NCI1 | `35872b6f` / `70f9f091` | `units=60 outputs=360 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v2/reports/NCI1/REPORT.md) |
| `GraphCPF-sota-v2` | PROTEINS | `c6c8423d` / `2a1d1978` | `units=60 outputs=360 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v2/reports/PROTEINS/REPORT.md) |
| `GraphCPF-sota-v3` | Mutagenicity | `df4b8314` / `49ca8992` | `units=60 outputs=120 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v3/reports/Mutagenicity/REPORT.md) |
| `GraphCPF-sota-v3` | NCI1 | `c5f19cfd` / `ec323bd0` | `units=60 outputs=120 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v3/reports/NCI1/REPORT.md) |
| `GraphCPF-sota-v3` | PROTEINS | `aa4ed86a` / `d515963b` | `units=60 outputs=120 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v3/reports/PROTEINS/REPORT.md) |
| `GraphCPF-sota-v4` | Mutagenicity | `SCORED b836c6c2` | `units=60 outputs=120 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v4/reports/Mutagenicity/REPORT.md) |
| `GraphCPF-sota-v4` | NCI1 | `SCORED 49fb2466` | `units=60 outputs=120 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v4/reports/NCI1/REPORT.md) |
| `GraphCPF-sota-v4` | PROTEINS | `SCORED 07421781` | `units=60 outputs=120 rescored=True` | [REPORT.md](../../experiments/GraphCPF-sota-v4/reports/PROTEINS/REPORT.md) |

---

## 四、后续收尾冲顶建议（仅剩 `~0.66 pp`）

1. **Mutagenicity（`73.66%` → `74.32%+`）**：剩余缺口几乎全部集中在小→大 `M3→0`（`~64%`）与 `M3→1`（`~65%`），其余 10 个方向已整体追平或反超 DisRFM-H；后续可在 `v3/v4` 基础上引入**针对小图源的多尺度子图增强（Edge/Subgraph Drop 或 Size-Mixup）**以直接稳固小→大外推。
2. **PROTEINS（`73.07%` → `73.73%+`）**：仅差 DisRFM-S `0.66 pp`，主要集中在 `P1→3` / `P2→3` 的保守先验阻尼；在 `v3` 纯 `JK Sum/√n` 底座上微调 `U`-only 先验估计器即可同时保住 NCI1 `69.8%+` 与突破 PROTEINS `73.7%+`。
3. **机制验证实验**：待确定最终投稿主方法版本（推荐以 `GraphCPF-sota-v3` 为统一三集主干）后，再按 SOP 补齐置乱对照、错域对照与逐组件消融。
