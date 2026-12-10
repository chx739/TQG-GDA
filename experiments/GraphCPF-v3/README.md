# GraphCPF-v3: 以源条件预测为参照的图级增量适配

本目录是 **GraphCPF v3** 的自包含实验仓库，严格遵循 [`docs/GraphCPF_v3_Design_CN.md`](docs/GraphCPF_v3_Design_CN.md) 与预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上只读复用 `GraphCPF-v1` 已封存的 12 个冻结 2 层 `d=64` GINE 主干与 `GraphCPF-v2` 封存源 Mean 头，使用 **4 张 RTX 3090 按源域并行（1 GPU 绑定 1 源域，无 DDP）** 执行完整两阶段实验与 3 组核心机制消融。

> 当前状态：**已完成目录脚手架初始化与预注册实验设计**，待代码实现、单测门禁通过及用户审批后正式运行。

## 实验主线与 3 组核心消融

所有阶段 A 模型共享同一批按 `(source, seed)` 规范训练并冻结的 12 个源条件参考模型 $M_{\mathrm{ref}} = (\psi_S, w_S)$（`d=64` 无边 `64→112→64` MLP，`λ=0.1`，100 epochs），构成闭合因果对照链：

| 组别 | 模型（纯源 B / 目标 C） | 读出结构 | 增量权重 $u$ | 软约束 $\rho$ | 核心归因问题 |
| --- | --- | --- | :---: | :---: | --- |
| 源参考起点 | $M_{\mathrm{ref}}$（12 单元，按源×种子共享） | $m_S(G) = m_\mu(G) + w_S^\top r_S(G)$ | — | — | 保留 64 维无边源条件基准（不按 target 重复训） |
| **V3 主模型** | **`B3` / `C3`** | $m_S(G) + (w_S + u)^\top d_\psi(G)$ | 可学习 | `0.1` | 差分读出 + $\mathcal L_{\mathrm{step}}$ 软约束的完整目标净增量与校准表现 |
| **消融 1（冻结 $u$）** | **`B3_u0` / `C3_u0`** | $m_S(G) + w_S^\top d_\psi(G)$ | 固定 `0` | `0.1` | 固定源权重 $w_S$ vs. 允许增量权重 $u$ 学习的净贡献与权重反噬检验 |
| **消融 2（去掉 $\mathcal L_{\mathrm{step}}$）** | **`B3_rho0` / `C3_rho0`** | $m_S(G) + (w_S + u)^\top d_\psi(G)$ | 可学习 | `0.0` | 分离「砍掉 $u^\top r_S$ 的差分结构」与「$\mathcal L_{\mathrm{step}}$ 软约束」的独立收益 |
| **消融 3（同预算 V2 续训）** | **`V2_cont_B` / `V2_cont_C`** | $m_\mu(G) + (w_S + u)^\top r_\psi(G)$ | 可学习（含 $u^\top r_S$） | `0.0` | 控制额外 100 轮计算预算，直接检验砍掉 $u^\top r_S$ 一刀的因果效应 |

## 目录结构

```text
GraphCPF-v3/
├── README.md
├── .gitignore
├── docs/
│   ├── GraphCPF_v3_Design_CN.md     # 方法设计文档（原样归档）
│   └── EXPERIMENT_DESIGN.md         # 预注册实验设计（含 3 组核心消融与验收门禁）
├── configs/                         # plan.json（历史哈希锚点、数据锚点与训练配方）
├── src/                             # 核心实现（Stage S 参考、Stage A 差分适配、Landlock 盲封存、评分复算）
├── scripts/                         # run.sh / formal.sh（四卡并行流水线）
├── tests/                           # 必选单元测试与端到端 Landlock 冒烟测试
├── logs/                            # unit_tests.log、run.log
├── reports/                         # blind_manifest.json、diagnostic_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、盲预测与适配器检查点
```
