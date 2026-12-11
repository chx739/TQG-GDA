# GraphCPF-v3: 以源条件预测为参照的图级增量适配

本目录是 **GraphCPF v3** 的自包含实验仓库，严格遵循 [`docs/GraphCPF_v3_Design_CN.md`](docs/GraphCPF_v3_Design_CN.md) 与预注册实验设计 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上只读复用 `GraphCPF-v1` 已封存的 12 个冻结 2 层 `d=64` GINE 主干与 `GraphCPF-v2` 封存源 Mean 头，使用 **4 张 RTX 3090 按源域并行（1 GPU 绑定 1 源域，无 DDP）** 执行完整两阶段实验与 3 组核心机制消融。

## 正式结果

四卡正式重跑完成，36 单元独立评分与逐字节复算通过（`rescored=True`），总耗时 20 分 12 秒。8 项测试通过。

| 对照 | 宏 ACC | 宏 AUC | 宏 NLL |
| --- | ---: | ---: | ---: |
| C3 | 73.295316% | 79.624178% | 0.704048 |
| C3 − B3 | −0.340811 pp | −0.172760 pp | −0.009839 nat |
| C3_rho0 − V2_cont_C | +0.325337 pp | +0.297674 pp | −0.033679 nat |
| C3 − C3_rho0 | −0.468904 pp | −0.228995 pp | −0.061489 nat |

[独立分析](reports/ANALYSIS.md) · [完整评分](reports/REPORT.md) · [运行日志](logs/run.log)

### 与 DisRFM-H 对比（ACC %）

> 注：DisRFM-H 为公开 Table 22 均值（3 层 `d=128` 端到端 HGCN，5 次运行）；本实验为 2 层 `d=64` 冻结 GINE（3 种子均值）。

| 方向 / 分层 | `C3`（主模型） | `C3_rho0`（无软约束） | DisRFM-H |
| --- | ---: | ---: | ---: |
| M0→M1 | 78.20 | **78.38（胜）** | 78.30 |
| M0→M2 | **72.51（胜）** | **71.89（胜）** | 71.30 |
| M0→M3 | **68.48（胜）** | **68.60（胜）** | 67.70 |
| M1→M0 | 75.49 | 75.71 | 76.30 |
| M1→M2 | 77.83 | 77.74 | 79.00 |
| M1→M3 | 68.17 | 68.20 | 68.30 |
| M2→M0 | 75.95 | 75.80 | 76.10 |
| M2→M1 | 82.53 | 82.93 | 83.30 |
| M2→M3 | 71.21 | 71.55 | 73.30 |
| M3→M0 | 65.74 | 68.39 | 69.20 |
| M3→M1 | 67.34 | 70.05 | 73.00 |
| M3→M2 | **76.08（胜）** | 75.92 | 76.00 |
| **大 → 小（`downscale`）** | 72.73 | 72.73 | 72.98 |
| **小 → 大（`upscale`）** | 73.86 | 74.80 | 75.65 |
| **全 12 方向宏平均** | **73.30** | **73.76** | **74.32** |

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

## 运行与复算

以下命令在本实验目录下执行。默认 Python 位于 `/home/hxchen/anaconda3/envs/bfn4jet/bin/python`，也可通过 `GRAPHCPF_PYTHON` 指定具有 PyTorch、NumPy 和 SciPy 的环境。CUDA 作业使用 Linux Landlock ABI ≥ 3 和四张空闲 RTX 3090。

```bash
scripts/run.sh preflight
```

预检核验八个无标签数据文件、历史清单及其引用文件、36 个历史单元、12 份固定 Mean 头与坐标，以及历史调参配方和三项宏平均 ACC。其后可使用 pytest 执行门禁。正式场景的 GPU 检查和历史回放测试也使用 `nvidia-smi`。

```bash
nvidia-smi
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
set -o pipefail
/home/hxchen/anaconda3/envs/bfn4jet/bin/python -B -c \
  'import runpy, sys; sys.path.append("/home/hxchen/anaconda3/lib/python3.12/site-packages"); runpy.run_module("pytest", run_name="__main__")' \
  -v -s -p no:cacheprovider tests/test_graphcpf_v3.py 2>&1 | tee logs/unit_tests.log
```

测试在临时目录生成合成标签与图。CPU 和四卡 CUDA 分别运行 36 单元的隔离闭环，核验各阶段拒绝访问、外部摘要、篡改拒绝和四项报告逐字节重放。四卡运行与单卡按源串行执行逐比特比较 12 个源参考和全部阶段 A 模型权重、全部 logits。历史回放测试只读取固定无标签输入和历史归档。

用户批准后，使用仓库外一个尚未存在的绝对路径保存盲封存摘要。

```bash
scripts/run.sh formal --approved --digest-dir /absolute/external/new-directory
```

正式脚本依次运行预检、四个 `prepare-graphs --source N`、四个 `prepare-source --source N`、`blind`、`score` 与 `verify`。带标签的准备阶段按授权图 ID 读取单源记录，分片权限为 `0600`。每个盲阶段由独立的四个源 worker 执行。阶段 S 只读取本源图与标签及冻结源资产，按源和种子生成参考。阶段 A 增加只读目标图输入并复用同一参考。摘要在经核验的两组 worker 全部退出后输出。以下为独立复算入口。

```bash
read -r digest < /absolute/external/new-directory/blind.sha256
scripts/run.sh verify --blind-sha256 "$digest"
```

## 产物

- `reports/blind_manifest.json` 封存实现、设计、数据及历史锚点、图分片摘要、规范参考和 36 个盲单元。
- `reports/results_aggregate.json` 与 `reports/REPORT.md` 包含 ACC、ROC-AUC、NLL、19 个预注册分层、效应对照、源检查点聚类配对区间及跨协议 DisRFM 差距。
- `reports/diagnostic_summary.json` 记录逐单元初始化与回放差异、恢复 MSE、读出与参数漂移、增量分数及方差投影统计。`reports/diagnostic_manifest.json` 记录可复算报告摘要。
- `logs/unit_tests.log` 记录门禁测试明细。`logs/run.log` 记录经批准运行的环境、耗时与里程碑。私有分片、逐单元 logits 和模型张量存放在忽略的 `results/` 目录。
