# GraphCPF-pool-readout: 上游源端预训练池化与下游冻结基础读出对照

本目录是 **GraphCPF-pool-readout** 的自包含实验仓库，严格遵循预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，严格逐任务目标训练标签预算 `K=0`）上保持 2 层 `d=64` 逐节点 `LayerNorm` GINE 深度与精确 2 层 cavity 算子不变，通过 **4 张 RTX 3090 按源域并行（1 GPU 绑定 1 源域，无 DDP）** 执行：

1. **轨道 A（4 × 5 = 20 格基础读出全交叉）**：上游 4 臂（`U0: mean+max` 复用、`U1: sum/√n + max`、`U2: sum/√n`、`U3: sum`）× 下游 5 种冻结基础读出（`R0: A_0`、`R1: mean`、`R2: centered_sum_sqrt_n`、`R3: raw_sum_sqrt_n`、`R4: centered_sum`），统一走本轮 `float64` 解析梯度 L-BFGS，并与历史 `U0` 回放路径严格分离核验；
2. **轨道 B（上游单变量适配主账）**：全部 4 上游 × 固定 `R1 (mean)` 接入标准化适配探针（`M_ref`、`V3_g0p01_B/C`、`V3_g0p5_B/C`、`V4 / V4_u0 / V4_S_corr / V4_ST_corr`）；
3. **轨道 C（下游基础读出叠加与逐任务 `K=0` 单源选型账）**：覆盖严格 `K=0` 唯一固定主模型 **`U1 + R2 + V3_g0p01_C`**、旧主干抗稀释对照 **`U0 + R2`**，以及按单源 2 折边数切分 CV 独立锁定的 **`(U_s^*, R_s^*)`**（去重后接入全部适配探针），并对 **`U1 + R2`** 与 **`U0 + R1`** 附加源内 5 折温度校准 NLL 附账。

> 当前状态：**已完成目录脚手架初始化与交叉审阅定稿版 `EXPERIMENT_DESIGN.md`**，待代码实现、无标签标定、必选单元测试门禁通过及用户审批后正式运行。

## 核心矩阵与归因定位

| 模块 | 预注册配置 | 核心归因职责 |
| --- | --- | --- |
| **唯一严格 `K=0` 主模型** | **`U1 (sum/√n + max) + R2 (centered sum/√n) + V3_g0p01_C`** | 零跨源选参，直接对决历史基线配置 `U0 + R1 + V3_g0p01_C` |
| **单源独立选型轨（严格 `K=0`）** | 按单源 $s$ 独立 2 折边数切分 CV（16 格一步锁定 **`(U_s^*, R_s^*)`**） | 同一源域 3 个目标共享配方，完全避免四域汇总跨源泄漏 |
| **上游 4 臂（2 层 `d=64` GINE）** | `U0`（复用 `v1`）、`U1`、`U2`、`U3`（全量 Stage 1A 96 个 + Stage 1B 36 个新主干） | `U1 − U0` 为同维池化单变量；`U1 − U2` 为移除 Max 分支训练总效应；`U3 − U2` 为纯计数效应 |
| **下游 5 基础头（全交叉 20 格）** | `R0 (A_0)`、`R1 (mean)`、`R2`、`R3`、`R4`（源 RMS 标量对齐 + `float64` L-BFGS） | `R2 − R1` 为基础读出配方总效应；`R2 − R3` 为中心化配方总效应 |
| **适配探针（保持 $\mathcal C_G$ 原样）** | `M_ref (U,R,s,seed)`、`V3_g0p01 B/C`、`V3_g0p5 B/C`、`V4 / V4_u0 / V4_S_corr / V4_ST_corr` | 完整报齐 `R_j → M_ref−R_j → C−M_ref → C−B` 四级拆解与差中差 `(C−B)_new − (C−B)_old` |
| **温度校准（NLL 附账）** | 仅挂 `U1 + R2` 与 `U0 + R1`（冻结全源主干下源内 5 折重拟合 `R_j + M_ref + B`） | 仅评估 NLL 压降，宏 ACC 主裁决一律使用未缩放 `C` |

## 目录结构

```text
GraphCPF-pool-readout/
├── README.md
├── .gitignore
├── docs/
│   └── EXPERIMENT_DESIGN.md         # 交叉审阅定稿版预注册实验设计
├── configs/                         # plan.json（历史 SHA-256 锚点、4×5 矩阵、单源选型与适配配置）
├── src/                             # 上游 GINE 训练、基础读出拟合、Stage 1A 尺度 CV、V3/V4 适配、Landlock 封存与复算
├── scripts/                         # run.sh / formal.sh（四卡按源并行流水线）
├── tests/                           # 必选单元测试（含 amax 梯度、基础头零泄漏、双路径回放、Landlock 冒烟）
├── logs/                            # unit_tests.log、run.log
├── reports/                         # stage1a/cv_lock.json、stage1b/blind_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、新主干、盲预测与适配器检查点
```
