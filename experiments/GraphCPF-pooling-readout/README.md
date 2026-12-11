# GraphCPF-pooling-readout: 2 层 GINE 上游池化 × 下游基础读出与适配层十字正交评测

本目录是 **GraphCPF 上下游池化与读出系统评测** 的自包含实验仓库，严格遵循预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上保持 2 层 `d=64` 逐节点 LayerNorm GINE 深度与精确 2 层 cavity 机制不变，以 **4 张 RTX 3090 按源域并行（1 GPU 绑定 1 源域，无 DDP）** 执行以下三轨正交评测：

1. **轨道 A（4 × 5 = 20 格基础读出全交叉）**：上游 4 种源端预训练池化（`U0: mean+max`、`U1: sum/√n + max`、`U2: sum/√n`、`U3: sum`）× 下游 5 种冻结基础读出（`R0: A_0`、`R1: mean`、`R2: centered sum/√n`、`R3: raw sum/√n`、`R4: centered sum`），同步产出按边数分桶的排序 vs. 阈值解剖诊断；
2. **轨道 B（上游单变量适配主账）**：4 种上游主干均固定下游基础头为 `R1: mean`，统一接入标准化 GraphCPF 适配接口（`M_ref`、`V3-reg γ=0.5 & 0.01` 同预算 `B/C`、`V4 / V4_u0 / V4_S_corr`），纯粹评估上游表示升级的独立收益与适配兼容性；
3. **轨道 C（下游抗稀释读出叠加账）**：在基线 `U0` 与 Stage 1A 零泄漏源内尺度留出验证锁定的最优上游 `U*`（若 `U*=U0` 则同步包含最优新上游 `U_new*`）上，将基础头替换为 `R2: centered sum/√n`（及若锁定的 `R* ∉ {R1, R2}` 则额外包含 `R*`），完整接入相同 GraphCPF 接口并附带 `V3-reg γ=0.01` 的源折标量温度校准 $T^*$。

> 当前状态：**已完成目录脚手架初始化与预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)**，待代码实现、审批前无标签标定与必选单元测试门禁通过及用户审批后正式运行。

## 上下游评测矩阵速览

| 维度 | 臂标识 | 定义 / 公式 | 角色与归因职责 |
| --- | --- | --- | --- |
| **上游池化** | `U0_mean_max` | `cat(mean, amax)` | 只读复用 `GraphCPF-v1` 12 个检查点（零重训基线） |
| **上游池化** | `U1_sum_sqrt_max` | `cat(sum / √n, amax)` | 最严格单变量对照（仅将 `mean` 改为 `sum/√n`） |
| **上游池化** | `U2_sum_sqrt` | `sum / √n` | 与 `U1` 配对拆离预训练阶段 `max` 的独立功过 |
| **上游池化** | `U3_sum` | `sum` | 纯计数上限臂（检验节点表示排序上限与 NLL 代价） |
| **下游基础头** | `R0_A0` | 原生端到端头 `C0` | 主干不换头时的原生跨尺度基准 |
| **下游基础头** | `R1_mean` | $\frac{1}{n}\sum_v h_v$ | 历史 `A_mu` 口径，轨道 B 固定下游参照 |
| **下游基础头** | `R2_centered_sum_sqrt` | $\frac{1}{\sqrt{n}}\sum_v (h_v - \mu_S)$ | 抗稀释 + 消背景线性漂移核心候选 |
| **下游基础头** | `R3_raw_sum_sqrt` | $\frac{1}{\sqrt{n}}\sum_v h_v$ | 与 `R2` 配对拆离「减 $\mu_S$ 去漂移」效应 |
| **下游基础头** | `R4_centered_sum` | $\sum_v (h_v - \mu_S)$ | 中心化纯计数上限对照 |
| **适配接口** | `M_ref` / `V3-reg` / `V4` | 原样共变 $\mathcal C_G(x,p)$ | `M_ref`、`V3-reg (γ=0.5, 0.01+T*)`、`V4 / V4_u0 / V4_S_corr` |

## 目录结构

```text
GraphCPF-pooling-readout/
├── README.md
├── .gitignore
├── docs/
│   └── EXPERIMENT_DESIGN.md         # 预注册实验设计（Stage 1A 源内选型与温度标定 + Stage 1B 三轨盲封存）
├── configs/                         # plan.json（12 份历史锚点、8 项数据锚点、源训练与适配配方）
├── src/                             # 核心实现（上游 4 池化源训、20 格基础头、V3-reg/V4 标准化接入、Landlock 封存）
├── scripts/                         # run.sh / formal.sh（四卡按源并行流水线）
├── tests/                           # 必选单元测试、amax 梯度防 bug 单测与端到端 Landlock 冒烟测试
├── logs/                            # unit_tests.log、run.log
├── reports/                         # stage1a/lock.json、stage1b/blind_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、新主干检查点、盲预测与适配器
```
