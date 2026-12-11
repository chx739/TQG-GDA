# GraphCPF-v4: 独立条件估计与图级差分判别

本目录是 **GraphCPF v4** 的自包含实验仓库，严格遵循原样归档的方法设计 [`docs/GraphCPF_v4_Design_CN.md`](docs/GraphCPF_v4_Design_CN.md) 与预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上只读复用 `GraphCPF-v3` 已封存的 12 个共享源参考 $M_{\mathrm{ref}}$ 与冻结 2 层 `d=64` GINE 坐标，使用 **4 张 RTX 3090 按源域并行（1 GPU 绑定 1 源域，无 DDP）** 执行闭式条件算子差分、凸读出拟合、核心机制归因对照与独立逐字节复算。

> 当前状态：**已完成目录脚手架初始化、原样方法文档归档与预注册 `EXPERIMENT_DESIGN.md`**，待代码实现、必选单元测试门禁通过及用户审批后正式运行。

## 核心设计、归因三角对照与灵敏度面板

阶段 A 彻底解耦「无标签条件统计估计」与「固定表示上的 64 维强凸读出拟合」，无需阶段 A 迭代学习率、动量重启或目标软约束：

| 组别与角色 | 模型标识 | 固定图级表示 | 64 维读出规则 | 核心归因问题 |
| --- | --- | --- | --- | --- |
| 冻结源起点 | `M_ref` | — | $m_{\mathrm{ref}}(G)$ | 共享源参考基准（`73.288% ACC`） |
| **唯一锁定主模型** | **`V4`** | $d_{S,T}(G) = \mathcal C_G(x, (\Theta_{ST}-\Theta_S)^\top\phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}}+u)^\top d_{S,T}$（$\tau=10^{-3}, C=1$） | 首版固定配置下的完整目标差分判别表现 |
| **归因对照 1（纯源修正）** | **`V4_S_corr`** | $d_{S,\mathrm{corr}}(G) = \mathcal C_G(x, \Theta_S^\top\phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}}+u)^\top d_{S,\mathrm{corr}}$（$C=1$） | 同容量纯源统计修正是否已足够 |
| **归因对照 2（源目标直接修正）** | **`V4_ST_corr`** | $d_{ST,\mathrm{corr}}(G) = \mathcal C_G(x, \Theta_{ST}^\top\phi)$ | $m_{\mathrm{ref}} + (w_{\mathrm{ref}}+u)^\top d_{ST,\mathrm{corr}}$（$C=1$） | 拆分「引入目标输入（`ST_corr − S_corr`）」与「减去 $\Theta_S$（`V4 − ST_corr`）」的独立效应 |
| **归因对照 3（冻结 $u=0$）** | **`V4_u0`** | $d_{S,T}(G)$ | $m_{\mathrm{ref}} + w_{\mathrm{ref}}^\top d_{S,T}$ | 固定同一差分 $d_{S,T}$，拆出学习 $u$ 的净贡献（`V4 − V4_u0`） |
| **归因对照 4（去掉 $w_{\mathrm{ref}}$ 偏置）** | **`V4_no_wref`** | $d_{S,T}(G)$ | $m_{\mathrm{ref}} + u^\top d_{S,T}$（$C=1$） | 检验偏置项 $w_{\mathrm{ref}}^\top d_{S,T}$ 是正向先验还是方向冲突 |
| 灵敏度面板（不改主模型） | `V4_C{0.01,0.1,10}`、`V4_tau{1e-2,1e-1}` | 对应 $\tau$ 下的 $d_{S,T}(G)$ | 对应 $C$ 下的 offset logistic | 排查 $C=1$ 平方特征尺度盲区与小图源域岭条件数敏感性 |

## 目录结构

```text
GraphCPF-v4/
├── README.md
├── .gitignore
├── docs/
│   ├── GraphCPF_v4_Design_CN.md     # 方法设计文档（原样归档）
│   └── EXPERIMENT_DESIGN.md         # 预注册实验设计（主模型、归因三角对照、源支持诊断与验收门禁）
├── configs/                         # plan.json（历史哈希锚点、数据锚点与闭式求解配置）
├── src/                             # 核心实现（float64 矩累积与 Cholesky、解析梯度 L-BFGS、Landlock 封存、复算）
├── scripts/                         # run.sh / formal.sh（四卡按源并行流水线）
├── tests/                           # 必选单元测试、正规方程残差恒等式与端到端 Landlock 冒烟测试
├── logs/                            # unit_tests.log、run.log
├── reports/                         # blind_manifest.json、diagnostic_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、盲预测与闭式算子/读出检查点
```
