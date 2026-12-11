# GraphCPF-v3-reg: 无软约束差分读出 + 增量权重显式 L2 正则与学习率对照

本目录是 **GraphCPF v3-reg** 的自包含实验仓库，承接 [`GraphCPF-v3`](../GraphCPF-v3/README.md) 的封存机制诊断，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 个配对单元，目标训练标签预算 `K=0`）上验证以下核心假设：

1. **移除不对称目标软约束（$\rho \equiv 0$）**：保留 `GraphCPF-v3` 已被证实有效的差分读出骨架 $m_S(G) + (w_S + u)^\top d_\psi(G)$，彻底消除 $\mathcal L_{\mathrm{step}}$ 对 `M3→M0/M1` 上迁目标位移的窒息效应；
2. **直接约束膨胀的增量权重 $u$**：以 batch 均值同尺度的显式 L2 惩罚 $\frac{\gamma_u}{2}\|u\|_2^2$（含极端冻结端点 $u \equiv 0$ 即 `u0_rho0`）压制 $\|u\|_2$ 过拟合膨胀，在不伤 `C3_rho0`（`73.76% ACC / 79.85% AUC`）上迁收益的前提下把 NLL 从 `0.7655` 拉回 `~0.69–0.70`；
3. **检验 Stage A 学习率重启幅度**：在同一套源内零泄漏 5 折 CV 流程下对比 `lr_A ∈ {1e-3, 3e-4, 1e-4}`，核查阶段 A 克隆 $\psi_S$ 后高学习率冷重启的稳定性与校准代价。

## 正式结果

四卡正式运行耗时 76 分 43 秒，36 单元均通过独立逐字节复算。源 CV 锁定 γ=0.5 和 Stage A 学习率 1e−3。

锁参 C 的宏 ACC / AUC / NLL 为 **73.610528% / 79.791509% / 0.703310 nat**。相对锁参 B，ACC +0.092234 pp（95% CI 跨零），NLL −0.004727 nat。相对历史无正则 C，NLL 下降 0.062227 nat，ACC 点估计下降 0.153692 pp。

[独立分析](reports/ANALYSIS.md) · [正式评分](reports/stage1b/REPORT.md) · [源 CV 锁参](reports/stage1a/cv_lock.json) · [运行日志](logs/run.log)

### 与 DisRFM-H 对比（ACC %）

> 注：DisRFM-H 为公开 Table 22 均值（3 层 `d=128` 端到端 HGCN，5 次运行）；本实验为 2 层 `d=64` 冻结 GINE（3 种子均值）。

| 方向 / 分层 | `locked_C`（`γ=0.5`） | `γ=0.01`（甜点） | DisRFM-H |
| --- | ---: | ---: | ---: |
| M0→M1 | **78.35（胜）** | 78.23 | 78.30 |
| M0→M2 | **73.74（胜）** | **72.79（胜）** | 71.30 |
| M0→M3 | **68.51（胜）** | **68.33（胜）** | 67.70 |
| M1→M0 | 75.52 | 75.83 | 76.30 |
| M1→M2 | 77.71 | 77.77 | 79.00 |
| M1→M3 | 67.74 | 67.93 | 68.30 |
| M2→M0 | 75.80 | 75.95 | 76.10 |
| M2→M1 | 82.69 | 82.66 | 83.30 |
| M2→M3 | 71.34 | 71.49 | 73.30 |
| M3→M0 | 67.19 | 68.20 | 69.20 |
| M3→M1 | 68.67 | 69.83 | 73.00 |
| M3→M2 | **76.08（胜）** | **76.11（胜）** | 76.00 |
| **大 → 小（`downscale`）** | 72.90 | 72.75 | 72.98 |
| **小 → 大（`upscale`）** | 74.32 | 74.76 | 75.65 |
| **全 12 方向宏平均** | **73.61** | **73.76** | **74.32** |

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

## 无标签预检与测试

以下命令在本目录运行。入口默认使用本机 `bfn4jet` Python，可通过 `GRAPHCPF_PYTHON` 指定环境。GPU 测试使用四张空闲 RTX 3090 和 Linux Landlock ABI ≥ 3。

```bash
scripts/run.sh preflight
scripts/run.sh formal --dry-run
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 1
set -o pipefail
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -B -c \
  'import runpy, sys, tempfile; sys.path.append("/home/hxchen/anaconda3/lib/python3.12/site-packages"); tmp = tempfile.TemporaryDirectory(); sys.argv += ["--basetemp", tmp.name + "/pytest"]; runpy.run_module("pytest", run_name="__main__")' \
  -v -s -p no:cacheprovider tests/test_graphcpf_v3_reg.py |& tee logs/unit_tests.log
```

预检通过 8 个数据锚点、7 个历史报告锚点及 176 个纳入清单的历史对象核验，12 个源参考均在。36 个真实无标签单元重放的 `A_mu`、`M_ref` 和加载历史适配器权重的 `B3_rho0/C3_rho0` logits 最大绝对差均为 0。历史适配器目标图的差分共变对独立 float64 参考的最大误差为 `2.63299315e-6`。CV 的冻结 v1 主干曾用完整源域训练，每折重新拟合坐标、Mean 头及源参考。

`pytest -v` 门禁为 **11 项通过（336.40 秒）**。合成 CPU 与四卡 CUDA 均完成 36 单元封存、评分和逐字节复算，并在隐藏合成标签文件时拒绝篡改。单卡串行与四卡并行的 CV 折记录、盲单元 JSON 及模型张量逐比特一致。CPU 合成测试覆盖了单个确实缺失的历史参考按原哈希重建。完整输出见 [`logs/unit_tests.log`](logs/unit_tests.log)。

## 正式运行入口

获得用户批准后运行以下命令。摘要目录须是仓库外尚未创建的绝对路径，父目录须存在。

```bash
scripts/run.sh formal --approved --digest-dir /absolute/external/graphcpf-v3-reg
```

运行脚本将 `CV LOCK stage1a` 与 `BLIND FREEZE stage1b` 的摘要各写入仓库外文件。独立进程根据两份摘要评分和复算，完成标志为 `INDEPENDENT VERIFY stage1b <sha256> units=36 rescored=True`。各阶段、设备、首批拟合和耗时记录在 `logs/run.log`。

正式 Stage 1B 在全部 36 个单元重新训练 `gamma_0_B/C`，并在封存及评分前通过历史 logits 最大误差门禁 `< 1e-6`。
