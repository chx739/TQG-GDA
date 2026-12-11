# GraphCPF-v3-reg: 无软约束差分读出 + 增量权重显式 L2 正则与学习率对照

本目录是 **GraphCPF v3-reg** 的自包含实验仓库，承接 [`GraphCPF-v3`](../GraphCPF-v3/README.md) 的封存机制诊断，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上验证以下核心假设：

1. **移除不对称目标软约束（$\rho \equiv 0$）**：保留 `GraphCPF-v3` 已被证实有效的差分读出骨架 $m_S(G) + (w_S + u)^\top d_\psi(G)$，彻底消除 $\mathcal L_{\mathrm{step}}$ 对 `M3→M0/M1` 上迁目标位移的窒息效应；
2. **直接约束膨胀的增量权重 $u$**：以 batch 均值同尺度的显式 L2 惩罚 $\frac{\gamma_u}{2}\|u\|_2^2$（含极端冻结端点 $u \equiv 0$ 即 `u0_rho0`）压制 $\|u\|_2$ 过拟合膨胀，在不伤 `C3_rho0`（`73.76% ACC / 79.85% AUC`）上迁收益的前提下把 NLL 从 `0.7655` 拉回 `~0.69–0.70`；
3. **检验 Stage A 学习率重启幅度**：在同一套源内零泄漏 5 折 CV 流程下对比 `lr_A ∈ {1e-3, 3e-4, 1e-4}`，核查阶段 A 克隆 $\psi_S$ 后高学习率冷重启的稳定性与校准代价。

> 当前状态：**已完成目录脚手架初始化与预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)**，待代码实现、必选单元测试门禁通过及用户审批后正式运行。

## 两阶段流水线概览

| 阶段 | 目标与输入 | 核心产出 |
| --- | --- | --- |
| **Stage 1A（源内 5 折 CV）** | 仅用各源域私有标签与无标签图（4 源 × 3 种子 × 5 折 = 60 折），折内重拟合 Mean 头与源参考 $M_{\mathrm{ref}}^{\mathrm{fold}}$ | Pass A1 选 $\gamma_u^*$（7 点，含 `0` 与 `∞/u0`）、Pass A2 选 $\mathrm{lr}_A^*$（3 点），锁定唯一全局主配方并输出 `CV LOCK` |
| **Stage 1B（全 36 单元盲封存）** | 只读复用并核验 `GraphCPF-v3` 封存的 12 个共享源参考 $M_{\mathrm{ref}}$，绑定 Stage 1A 外部锁摘要 | 封存唯一锁参主模型 `locked_B / locked_C`、`rho0` 零漂移复现、`u0_rho0` 黑马对照、固定轴 $\gamma_u$ 与 $\mathrm{lr}_A$ 敏感性面板及零重训反事实 |

## 目录结构

```text
GraphCPF-v3-reg/
├── README.md
├── .gitignore
├── docs/
│   └── EXPERIMENT_DESIGN.md         # 预注册实验设计（Stage 1A 源内 CV + Stage 1B 盲封存与验收门禁）
├── configs/                         # plan.json（历史哈希锚点、数据锚点与正则/学习率网格）
├── src/                             # 核心实现（折内 CV、显式 u-L2 差分适配、Landlock 盲封存、评分复算）
├── scripts/                         # run.sh / formal.sh（四卡按源并行流水线）
├── tests/                           # 必选单元测试与 CPU/CUDA 端到端 Landlock 冒烟测试
├── logs/                            # unit_tests.log、run.log
├── reports/                         # stage1a/cv_lock.json、stage1b/blind_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、盲预测与适配器检查点
```
