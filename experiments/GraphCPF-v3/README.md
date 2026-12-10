# GraphCPF-v3: 以源条件预测为参照的图级增量适配

> 状态：**预注册就绪（待代码实现、单测审核与正式 4 卡运行）**

本目录是 **GraphCPF v3** 的自包含实验仓库，严格遵循 [`docs/GraphCPF_v3_Design_CN.md`](docs/GraphCPF_v3_Design_CN.md) 与预注册方案 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（固定 4 域 12 方向 × 3 种子 = 36 单元，$K=0$）上只读锚定 `GraphCPF-v1` 的 12 个冻结 2 层 `d=64` GINE 源检查点，系统验证「预测差分读出（移除 $u^\top r_S$ 直接改写路径）+ 分数变化软约束 $\mathcal L_{\mathrm{step}}$」的净贡献。

## 实验主线与 3 项核心消融

所有模型共享按 `(source, seed)` 独立训练并冻结的 12 个规范源条件参考 **$M_{\mathrm{ref}}$**（`d=64` 无边 MLP `64→112→64`、`λ=0.1`、`100 epochs`），在阶段 A（全 36 单元，4 卡按源域并行）上严格配对评测 4 组 `B / C` 模型：

| 组别 | 标识 | 读出形式 | 增量权重 $u$ | 步长约束 $\rho$ | 归因目的 |
| --- | --- | --- | :---: | :---: | --- |
| **主模型** | `v3`（$B_3 / C_3$） | $m_S + (w_S + u)^\top d_\psi$ | 可训练 | `0.1`（`sg(a)`） | 完整 V3 差分参考 + 分数变化软约束 |
| **消融 1** | `u0`（$B_{3,u0} / C_{3,u0}$） | $m_S + w_S^\top d_\psi$ | **固定为 0** | `0.1`（`sg(w_S)`） | 隔离可学习增量权重 $u$ 的净收益/反噬 |
| **消融 2** | `rho0`（$B_{3,\rho 0} / C_{3,\rho 0}$） | $m_S + (w_S + u)^\top d_\psi$ | 可训练 | **`0.0`** | 拆分差分读出结构与 $\mathcal L_{\mathrm{step}}$ 的各自贡献 |
| **消融 3** | `v2_cont`（$B_{\mathrm{v2c}} / C_{\mathrm{v2c}}$） | $m_\mu + (w_S + u)^\top r_\psi$ | 可训练（全量） | **`0.0`** | 同起点同预算 V2 直接续训，隔离移除 $u^\top r_S$ 的净效果 |

## 目录结构

```text
GraphCPF-v3/
├── README.md
├── .gitignore
├── docs/
│   ├── GraphCPF_v3_Design_CN.md     # 方法设计文档（原样归档）
│   └── EXPERIMENT_DESIGN.md         # 预注册实验设计（主模型 + 3 项核心消融与验收门禁）
├── configs/                         # plan.json（待实现）
├── src/                             # 核心实现（阶段 S、阶段 A、Landlock 隔离、盲封存、独立评分与复算）
├── scripts/                         # run.sh、formal.sh（待实现）
├── tests/                           # 必选单元测试与 4 卡等价性/隔离测试（待实现）
├── logs/                            # unit_tests.log、run.log
├── reports/                         # blind_manifest.json、diagnostic_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、源参考快照、盲预测与适配器检查点
```
