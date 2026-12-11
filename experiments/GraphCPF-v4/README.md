# GraphCPF-v4: 独立条件估计与图级差分判别

本目录是 **GraphCPF v4** 的自包含实验仓库，严格遵循原样归档的 [`docs/GraphCPF_v4_Design_CN.md`](docs/GraphCPF_v4_Design_CN.md) 与预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上只读复用 `GraphCPF-v1` 的 12 个冻结 2 层 `d=64` GINE 主干、`GraphCPF-v2` 的冻结源 Mean 头与坐标、以及 `GraphCPF-v3` 规范封存的 12 个共享源参考 $M_{\mathrm{ref}}$，采用 **4 张 RTX 3090（或隔离单源进程）按源域并行（无 DDP）** 执行闭式条件算子差分估计、强凸 64 维读出拟合、核心归因三角对照与机制诊断。

> 当前状态：**已完成目录脚手架初始化、原样方法设计归档与预注册 `EXPERIMENT_DESIGN.md`**，待代码实现、必选单元测试门禁通过及用户审批后正式运行。

## 主模型与核心归因对照总览

所有模型均严格基于同一份按 `(source, seed)` 冻结的共享源参考 $M_{\mathrm{ref}} = (F_0, m_\mu, p_{\mathrm{ref}}, w_{\mathrm{ref}})$ 与同一固定 113 维非线性基底 $\phi_v = [(t_v - \mu_t)/s_t,\, 1]^\top$，全程在 **float64** 精度下完成矩累积、Cholesky 线性求解（先分解后求解）与解析梯度 L-BFGS：

| 组别 | 模型名称 | 算子 / 读出定义 | 默认超参 | 归因问题 |
| --- | --- | --- | :---: | --- |
| 冻结源起点 | `M_ref` | $m_{\mathrm{ref}}(G) = m_\mu(G) + w_{\mathrm{ref}}^\top \mathcal{C}_G(x, p_{\mathrm{ref}})$ | — | 保留 V3 规范源参考基准（`73.288% ACC`） |
| **V4 主模型（唯一锁定）** | **`V4`** | $m_{\mathrm{ref}}(G) + (w_{\mathrm{ref}} + u)^\top \mathcal{C}_G(x, (\Theta_{ST}-\Theta_S)^\top \phi)$ | $\tau=10^{-3},\, C=1$ | 独立估计的目标条件差分能否在固定基底下提供有效迁移增益 |
| **归因对照 1（纯源修正）** | **`V4_S_corr`** | $m_{\mathrm{ref}}(G) + (w_{\mathrm{ref}} + u)^\top \mathcal{C}_G(x, \Theta_S^\top \phi)$ | $\tau=10^{-3},\, C=1$ | 同容量纯源条件修正 + 同一 offset logistic 规则是否已经足够 |
| **归因对照 2（混合不减源）** | **`V4_ST_corr`** | $m_{\mathrm{ref}}(G) + (w_{\mathrm{ref}} + u)^\top \mathcal{C}_G(x, \Theta_{ST}^\top \phi)$ | $\tau=10^{-3},\, C=1$ | 与 `V4_S_corr` 拆离「加入目标输入」收益；与 `V4` 拆离「减去 $\Theta_S$」收益 |
| **归因对照 3（冻结 $u=0$）** | **`V4_u0`** | $m_{\mathrm{ref}}(G) + w_{\mathrm{ref}}^\top d_{S,T}(G)$ | $\tau=10^{-3},\, u \equiv 0$ | 固定同一 $d_{S,T}$，直接量化源权重 $w_{\mathrm{ref}}$ 够不够、拟合 $u$ 贡献多少 |
| **归因对照 4（去 $w_{\mathrm{ref}}$ 偏置）** | **`V4_no_wref`** | $m_{\mathrm{ref}}(G) + u^\top d_{S,T}(G)$ | $\tau=10^{-3},\, C=1$ | 检验固定 $w_{\mathrm{ref}}^\top d_{S,T}$ 作为偏置是否与纯统计差分方向冲突 |
| 灵敏度面板（不改主模型） | `V4_C_*` / `V4_tau_*` | 双向 $C \in \{0.01, 0.1, 1.0, 10.0\}$ 与 $\tau \in \{10^{-3}, 10^{-2}, 10^{-1}\}$ | 单轴扫描 | 排查 $\sigma_d^2$ 平方正则缩放盲区与小图源域协方差病态条件数 |

## 目录结构

```text
GraphCPF-v4/
├── README.md
├── .gitignore
├── docs/
│   ├── GraphCPF_v4_Design_CN.md     # 方法设计文档（原样归档）
│   └── EXPERIMENT_DESIGN.md         # 预注册实验设计（含三角归因对照、灵敏度面板与源支持诊断）
├── configs/                         # plan.json（历史哈希锚点、数据锚点与闭式/凸求解配置）
├── src/                             # 核心实现（float64 矩估计、Cholesky、解析梯度 L-BFGS、Landlock 盲封存、评分复算）
├── scripts/                         # run.sh / formal.sh（4 卡按源并行流水线）
├── tests/                           # 必选单元测试（含正规方程残差恒等式、精确回退与 Landlock 端到端冒烟）
├── logs/                            # unit_tests.log、run.log
├── reports/                         # blind_manifest.json、diagnostic_manifest.json、REPORT.md、ANALYSIS.md
└── results/                         # .gitignore 忽略：私有源分片、盲预测与拟合参数
```
