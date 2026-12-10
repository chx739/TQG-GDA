# GraphCPF-v2-noedge: 全 12 方向无边路由配对与封存模型机理分解

本目录是 `GraphCPF-v2` 的门控追加实验仓库，严格遵循 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md) 与门控记录 [`reports/gate_record.json`](reports/gate_record.json)，在 **Mutagenicity Edge Shift** 全部 12 个有向迁移方向 × 3 种子（36 个配对单元，`K=0`）上以只读方式复用 `GraphCPF-v1` 的冻结两层 GINE 检查点与 `GraphCPF-v2` 的封存产物，完成两项任务：

- **Part A（无边路由目标配对）**：移除条件预测器中的 1-hop 原语边路由（$e_v \equiv 0$），采用等容量无偏置两层 MLP（`64→112→64`，`14,336` 参数）直接从冻结 GINE 提供的 2-hop 单中心遮蔽上下文 $x_v^-$ 进行预测，严格配对评测 `B_no_edge`（仅源）与 `C_no_edge`（目标无标签适配）。
- **Part B（零重训机理分解）**：在 `GraphCPF-v2` 封存检查点（及本轮无边模型）上执行全 36 单元权重交叉替换（Weight Cross-Swap）与关系向量沿节点方差轴的平行 / 正交投影分解（Variance Projection Decomposition）。

## 核心结论摘要

- **封存与复算**：`BLIND FREEZE d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`（`INDEPENDENT VERIFY units=36 rescored=True`，13 项单测通过，全流程墙钟 1,457 s）。历史 `A_mu / B_2 / C_2` 全 36 单元回放误差与 4 试点 12 单元重训 `B_no_edge` 复现误差均为 **`0`**。详尽分析见 [`reports/ANALYSIS.md`](reports/ANALYSIS.md)，完整机器台账见 [`reports/REPORT.md`](reports/REPORT.md)。
- **Q1（去边路由净收益明确）**：`C_no_edge` 在全 12 方向达到 **72.9520% ACC / 79.1631% AUC / 0.6727 NLL**，相对有边 `C_2` 提升 **+0.2024 pp ACC**（95% CI `[+0.0897, +0.3100]`，11/0/1）与 **+0.1594 pp AUC**（11/0/1）；源端 `B_no_edge`（72.82%）亦在全部 12 方向 AUC 胜过 `B_2`（+0.2022 pp，12/0/0）。无边目标净增量 $C_{\mathrm{no\text{-}edge}} - B_{\mathrm{no\text{-}edge}}$ 为 **+0.1333 pp ACC**（`[+0.0257, +0.2255]`，5/0/7）、**+0.1062 pp AUC**（3/0/9）、NLL `+0.00216 nat`；边路由对目标增量的差中差三指标 95% CI 均跨零。
- **Q2（交叉替换证实目标增益来自表示，联合训练拉偏权重）**：在主增益方向 `M3→M0` 与 `M3→M1` 上，固定纯源权重 $w_B$ 仅替换目标关系向量 $r_C$（`w_B_r_C`），ACC 均暴涨 **+1.8143 pp**（超过完整端点增量的 105%）；反过来仅将权重从 $w_B$ 换为 $w_C$，反而使 ACC 分别下降 **-0.3383 pp** 与 **-0.6458 pp**（且 `M3→M1` NLL 恶化 +0.0089 nat）。
- **Q3（平行方差毒化 NLL，正交残差承载纯正目标信号）**：关系向量约 **95%** 的能量落在节点方差平行轴 $r_\parallel$ 上，其目标变化在 **12/12 方向**均导致 NLL 恶化（有边 +0.00280 / 无边 +0.00351 nat）；仅占 ~5% 能量的正交残差 $r_\perp$ 在全 12 方向带来 **+0.4945 pp ACC**（有边，9/0/3）与 **+0.3383 pp ACC**（无边，7/2/3），并显著降低 NLL（-0.00381 / -0.00399 nat，绝对 NLL 降至 `0.6315–0.6319`，低于源 Mean 底座 $A_\mu$ 的 `0.6354`）。

### 全 12 方向模型总览（36 单元等权宏平均）

| 模型 | Macro ACC (%) | Macro ROC-AUC (%) | Macro NLL (nat) | `upscale` ACC | `downscale` ACC | `source_M3` ACC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $A_0$（历史 MeanMax） | 70.84 | 77.10 | 1.0943 | 70.37 | 71.31 | 65.50 |
| $A_\mu$（冻结源 Mean） | 71.54 | 78.23 | **0.6354** | 71.27 | 71.81 | 65.86 |
| $B_{\mathrm{var}}$（仅源节点方差） | 72.03 | 78.58 | 0.7078 | 71.86 | 72.19 | 67.05 |
| $B_2$（v2 源端有边） | 72.58 | 78.85 | 0.6712 | 72.65 | 72.51 | 67.80 |
| $C_2$（v2 目标有边） | 72.75 | 79.00 | 0.6724 | 73.11 | 72.39 | 68.82 |
| $B_{\mathrm{no\text{-}edge}}$（v2 源端无边） | 72.82 | 79.06 | 0.6706 | 72.99 | **72.65** | 68.19 |
| **$C_{\mathrm{no\text{-}edge}}$（v2 目标无边）** | **72.95** | **79.16** | 0.6727 | **73.34** | 72.56 | **69.04** |

### 与 DisRFM-H 对比（Mutagenicity Edge Shift，ACC %）

> 注：公开参照 [DisRFM Table 22](../../docs/disrfm_baseline.md) 使用 3 层 128 维端到端 HGCN（5 次运行均值）；本实验使用 2 层 64 维冻结 GINE（3 种子均值），跨协议差值仅作公开均值参照。

| 分层 | $C_{\mathrm{no\text{-}edge}}$ | DisRFM-E | DisRFM-H | $C_{\mathrm{no\text{-}edge}} - \text{DisRFM-H}$ (pp) |
| --- | ---: | ---: | ---: | ---: |
| **全 12 方向宏平均** | **72.95** | 72.92 | **74.32** | **-1.36** |
| 大 → 小（`downscale`，6 方向） | 72.56 | 71.77 | 72.98 | -0.42 |
| 小 → 大（`upscale`，6 方向） | 73.34 | 74.07 | 75.65 | -2.31 |
| `source_M0`（3 方向） | **73.47** | 71.30 | 72.43 | **+1.04** |
| `source_M1`（3 方向） | 73.18 | 73.47 | 74.53 | -1.36 |
| `source_M2`（3 方向） | 76.12 | 76.53 | 77.57 | -1.45 |
| `source_M3`（3 方向） | 69.04 | 70.37 | 72.73 | -3.69 |

- 全 12 方向上 $C_{\mathrm{no\text{-}edge}}$ 微幅反超 `DisRFM-E`（+0.04 pp，6/0/6）；对 `DisRFM-H` 取得 3 胜 9 负（领先 `M0→M2` +2.56 pp、`M0→M3` +1.21 pp、`M2→M0` +0.01 pp），主要缺口仍集中在 `M3→M1`（-6.64 pp）、`M3→M0`（-3.12 pp）与 `M2→M3`（-2.95 pp）。

## 目录结构

```text
GraphCPF-v2-noedge/
├── README.md
├── .gitignore
├── docs/EXPERIMENT_DESIGN.md          # 预注册设计（Part A + Part B）
├── configs/plan.json                  # 历史封存锚点与超参配置
├── src/                               # 无边适配、历史回放、交叉替换与投影诊断、Landlock 盲封存与评分
├── scripts/
│   ├── run.sh                         # 分阶段统一入口
│   └── formal.sh                      # 正式四阶段闭环脚本
├── tests/                             # 13 项单元与历史回放测试
├── logs/                              # unit_tests.log、run.log
├── reports/                           # gate_record.json、blind/diagnostic manifests、ANALYSIS.md、REPORT.md、聚合 JSON
└── results/                           # .gitignore 忽略：源标签分片、盲预测与适配器检查点
```

## Stage 3 复核

从本目录运行。正式数据仅用于原 CUDA 批形、源坐标和无标签 logits 的只读复算。合成测试会在临时目录创建自己的标签、旧封存、Landlock 子进程和评分产物。

```bash
./scripts/run.sh preflight
./scripts/run.sh formal --dry-run
nvidia-smi -i 0
set -o pipefail
env CUDA_VISIBLE_DEVICES=0 GRAPHCPF_TEST_CUDA=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -B -m pytest -v -s -p no:cacheprovider tests \
  | tee logs/unit_tests.log
```

若运行环境缺少 pytest，可将同版本 Python 的 pytest 安装路径加入 `PYTHONPATH`。本机测试在 bfn4jet Python 中用 `PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 加载 pytest。CUDA 测试须等 GPU 0 空闲后运行。仅审计 CPU 合成路径时可省略 `GRAPHCPF_TEST_CUDA`。

## 正式入口

取得用户审核通过后，使用 GPU 0 与原 v2 的 CUDA 数值路径。指定一个仓库外且尚未创建的文件保存盲封存摘要。脚本记录环境与退出码、发布盲封存、独立评分并启动独立复算。

```bash
./scripts/run.sh formal --approved --blind-sha256-file /absolute/external/graphcpf-v2-noedge.sha256
```

各阶段也可用 `scripts/run.sh` 单独执行：先调用 `preflight` 核验历史盲封存、评分报告与精确门控值，再为每个源域调用 `prepare-source --source N`，最后调用 `blind --device cuda`。在目录外记录输出中的 `BLIND FREEZE` SHA-256，再分别调用 `score --blind-sha256 SHA256` 与 `verify --blind-sha256 SHA256`。独立验证以 `INDEPENDENT VERIFY … rescored=True` 为准。

## 盲载荷和评分产物

- `results/blind/unit-*.json`：目标图 ID、历史与新预测、反事实 logits、配对诊断和回放误差。
- `results/blind/adapter-*.pt`：新 B/C 适配器、冻结 Mean 头与源坐标、两域图 ID 和图级分量分布（旧 `B_2 / C_2` 权重通过 v2 外部摘要和单文件哈希绑定）。
- `reports/blind_manifest.json`：绑定新代码、注册配置、无标签输入、历史参考与全部新盲载荷。
- `reports/results_aggregate.json`、`reports/diagnostic_summary.json`、`reports/REPORT.md`：由独立评分产出，`reports/diagnostic_manifest.json` 绑定可逐字节复算的评分产物。
