# GraphCPF-pool-readout: 2 层 GINE 上游源端池化 × 下游冻结基础读出与适配层十字正交评测

本目录是 **GraphCPF 上下游池化与基础读出系统评测** 的自包含实验仓库，严格遵循预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算严格逐任务 `K=0`）上保持 2 层 `d=64` 逐节点 LayerNorm GINE 深度与精确 2 层 cavity 接口不变，采用 **4 张 RTX 3090 按源域并行（1 GPU 绑定 1 源域，无 DDP）** 执行以下两阶段三轨评测：

- **严格逐任务 `K=0` 唯一主模型**：**`U1_sum_sqrt_max + R2_centered_sum_sqrt + V3_g0p01_C`**，直接对决旧基线 **`U0_mean_max + R1_mean + V3_g0p01_C`**（并附 `V3_g0p5_C` 稳健对照与 `U1+R2` / `U0+R1` 源内 5 折温度校准 NLL 附账）；
- **单源独立零泄漏选型轨**：Stage 1A 仅在各单源内部执行按边数切分的 2 折端到端尺度留出 CV（共 96 个半源 2 层 GINE），单步从 16 格 `(U, R1..R4)` 中为每个源域独立锁定 **`(U_s*, R_s*)`**（同源三目标共享，严格保持逐任务 `K=0`）；
- **三轨正交盲封存（Stage 1B）**：
  1. **轨道 A（4 × 5 = 20 格基础读出全交叉）**：4 上游（`U0–U3`，含 36 个新训全源主干）× 5 基础读出（`R0–R4`，统一本轮 `float64` 解析梯度 L-BFGS，另单独保留历史 `U0` 回放路径验 `< 1e-6`）；
  2. **轨道 B（上游单变量适配主账）**：全部 4 上游固定 `R1_mean`，接入 `M_ref`、`V3_g0p5_B/C`、`V3_g0p01_B/C`、`V4 / V4_u0 / V4_S_corr / V4_ST_corr`；
  3. **轨道 C（下游基础读出叠加与单源选型账）**：`U0+R2`、`U1+R2` 与单源锁定 `(U_s*, R_s*)`（去重）接入全套适配接口，完整报齐 `R_j → M_ref−R_j → C−M_ref → C−B` 四级拆解及差中差 `(C−B)_new − (C−B)_old`。

> 当前状态：**已完成目录脚手架初始化与交叉核验定稿版 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)**，待代码实现、审批前门禁与用户明确批准后正式运行。

## 上下游评测矩阵速览

| 维度 | 臂标识 | 定义 / 公式 | 角色与归因边界 |
| --- | --- | --- | --- |
| **上游池化** | `U0_mean_max` | `cat(mean, amax)` | 只读复用 `GraphCPF-v1` 12 个检查点与 `source_ce`（零重训基线） |
| **上游池化** | `U1_sum_sqrt_max` | `cat(sum / √n, amax)` | 最干净单变量对照（维度与 `U0` 一致，仅 `mean → sum/√n`，严禁 `segment_reduce("max")`） |
| **上游池化** | `U2_sum_sqrt` | `sum / √n` | `U1 − U2` 记为「移除 Max 分支的训练总效应」（含 `C0` 维度变化） |
| **上游池化** | `U3_sum` | `sum` | 纯计数上限臂（检验节点表示排序上限与上迁 NLL 代价） |
| **下游基础头** | `R0_A0` | 原生端到端头 `logit_1 − logit_0` | 主干不换头的原生基准 |
| **下游基础头** | `R1_mean` | $\frac{1}{n}\sum_v h_v$ | 轨道 B 固定参照；本轮新拟合一份用于 20 格公平对照，历史 `A_mu` 单独回放验 `< 1e-6` |
| **下游基础头** | `R2_centered_sum_sqrt` | $\frac{1}{\sqrt{n}}\sum_v (h_v - \mu_S)$ | 源 RMS 能量对齐至 `R1`；`R2 − R1` 记为「基础读出配方总效应」 |
| **下游基础头** | `R3_raw_sum_sqrt` | $\frac{1}{\sqrt{n}}\sum_v h_v$ | `R2 − R3` 记为「中心化配方总效应」（另附共用 `R2` 缩放常数的 `R3_shared_scale` 辅助对照） |
| **下游基础头** | `R4_centered_sum` | $\sum_v (h_v - \mu_S)$ | 源 RMS 对齐的中心化纯计数对照 |
| **适配接口** | `M_ref` / `V3-reg` / `V4` | 原样共变 $\mathcal C_G(x,p)$ | `M_ref` 按 `(U, R, source, seed)` 索引；`V3_g0p01 / V3_g0p5` 同预算 `B/C`；`V4` 含 `V4 / V4_u0 / V4_S_corr / V4_ST_corr` |

## 目录结构

```text
GraphCPF-pool-readout/
├── README.md
├── .gitignore
├── docs/
│   └── EXPERIMENT_DESIGN.md         # 交叉核验定稿版预注册实验设计
├── configs/                         # plan.json（12 份历史锚点、8 项数据锚点、算力预算与配方配置）
├── src/                             # 核心实现（上游 4 池化源训、20 格基础头、Stage 1A 单源尺度 CV、V3-reg/V4 适配、Landlock 封存、score 分桶）
├── scripts/                         # run.sh / formal.sh（四卡按源并行流水线）
├── tests/                           # 必选单元测试（amax 梯度、双路径精度、单源 K=0 锁参、温度保序、Landlock 冒烟）
├── logs/                            # unit_tests.log、run.log
├── reports/                         # stage1a/cv_lock.json、stage1b/blind_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、新主干检查点、盲预测与适配器
```
