# GraphCPF-v2: 由条件组合构造图级关系表示

本目录是 **GraphCPF v2** 的自包含实验仓库，严格遵循 [`docs/GraphCPF_v2_Design_CN.md`](docs/GraphCPF_v2_Design_CN.md) 与 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md)，在 **Mutagenicity Edge Shift**（4 域 12 方向 × 3 种子 = 36 单元，`K=0`）上以只读方式复用 `experiments/GraphCPF-v1/results/blind/` 已封存的 12 个两层 GINE 源检查点，系统评测六组严格对齐的对照：

- **$A_0$**：历史冻结 GINE + 原 MeanMax 头（只读引用 v1 封存）
- **$A_\mu$**：同一冻结 GINE + 源 raw Mean 线性头（`C=1`，与 D3c `mean` 探针误差 `< 1e-6`）
- **$B_{\mathrm{var}}$**：固定 $\widehat x_v \equiv x_v$，仅源拟合相同关系权重 $w_R$（冻结 $A_\mu$）
- **$B_2$**：v2 完整结构，源 CE + 两路条件预测损失均用源图
- **$C_2$**：v2 完整结构，源 CE + 第一路源条件预测 + 第二路目标条件预测（与 $B_2$ 逐项对齐）
- **$B_{\mathrm{no\text{-}edge}}$**：令 $e_v \equiv 0$、隐藏宽度 `112`（严格对齐不含 $\chi$ 的 `14,336` 参数）的无边路由对照（4 代表方向 × 3 种子 = 12 单元）

## 核心结论摘要

- **封存与复算**：`BLIND FREEZE a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`（`INDEPENDENT VERIFY units=36 rescored=True`），完整分析见 [reports/ANALYSIS.md](reports/ANALYSIS.md) 与 [reports/REPORT.md](reports/REPORT.md)；后续全 12 方向无边配对与机理分解见 [../GraphCPF-v2-noedge/README.md](../GraphCPF-v2-noedge/README.md)。
- **12 方向等权宏均值**：$A_0$ **70.84%** → $A_\mu$ **71.54%** → $B_{\mathrm{var}}$ **72.03%** → $B_2$ **72.58%** → **$C_2$ 72.75%**（AUC **79.00%** / NLL **0.6724**，距 DisRFM-E / H / S 分别 −0.17 / −1.57 / −1.93 pp）。
- **核心差值**：$\Delta_{\mathrm{overall},\mu} = C_2 - A_\mu = +1.2069\text{ pp}$（12/0/0 全胜）；$\Delta_{\mathrm{cond\text{-}vs\text{-}var}} = B_2 - B_{\mathrm{var}} = +0.5535\text{ pp}$（11/0/1）；$\Delta_{\mathrm{target}} = C_2 - B_2 = +0.1692\text{ pp}$（95% CI `[+0.0667, +0.2793]`，4/0/8，`M3→M0/M1` 分别 `+1.72 / +1.38 pp`）；4 方向 $\Delta_{\mathrm{edge}} = B_2 - B_{\mathrm{no\text{-}edge}} = -0.4228\text{ pp}$（0/0/4）。

### 与 DisRFM-H 对比（Mutagenicity Edge Shift，ACC %）

> 注：公开参照 [DisRFM Table 22](../../docs/disrfm_baseline.md) 使用 3 层 128 维端到端 HGCN（5 次运行均值）；本实验使用 2 层 64 维冻结 GINE（3 种子均值），跨协议差值仅作公开均值参照。

| 分层 | $C_2$ | DisRFM-H | $C_2 - \text{DisRFM-H}$ (pp) |
| --- | ---: | ---: | ---: |
| **全 12 方向宏平均** | **72.75** | **74.32** | **-1.57** |
| 大 → 小（`downscale`，6 方向） | 72.39 | 72.98 | -0.59 |
| 小 → 大（`upscale`，6 方向） | 73.11 | 75.65 | -2.54 |
| `source_M0`（3 方向） | **73.32** | 72.43 | **+0.89** |
| `source_M1`（3 方向） | 72.90 | 74.53 | -1.63 |
| `source_M2`（3 方向） | 75.96 | 77.57 | -1.60 |
| `source_M3`（3 方向） | 68.82 | 72.73 | -3.91 |

- 逐方向 2 胜 10 负：领先 `M0→M2`（+2.32 pp）与 `M0→M3`（+0.96 pp），`M2→M0` 近乎持平（-0.12 pp）；主要缺口集中在 `M3→M1`（-6.89 pp）、`M3→M0`（-3.43 pp）与 `M2→M3`（-3.10 pp），三项合计占总净缺口的 71.3%。

## 目录结构

```text
GraphCPF-v2/
├── README.md
├── .gitignore
├── docs/
│   ├── EXPERIMENT_DESIGN.md         # 预注册实验设计
│   └── GraphCPF_v2_Design_CN.md     # 方法设计文档（原样归档）
├── configs/plan.json                # 数据锚点、v1 封存引用与超参配置
├── src/                             # 核心 Python 实现（条件上下文、原语路由、关系读出、盲训、评分、Landlock）
├── scripts/run.sh                   # 统一启动脚本
├── tests/test_graphcpf_v2.py        # 5 组必选单元测试门禁
├── logs/                            # unit_tests.log、run.log
├── reports/                         # 盲封存、评分封存、汇总指标与诊断
└── results/                         # .gitignore 忽略：源标签分片、盲预测与缓存
```

## 测试与运行

在 `experiments/GraphCPF-v2/` 目录下执行。先用 `nvidia-smi` 选择空闲 GPU。正式运行需等待独立复核和用户批准。

```bash
set -o pipefail
# 1. 运行全部必选单元测试（零目标标签访问）
CUDA_VISIBLE_DEVICES=0 GRAPHCPF_TEST_CUDA=1 PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -m pytest -p no:cacheprovider -v tests/test_graphcpf_v2.py | tee logs/unit_tests.log

# 2. 四阶段正式闭环（确认 results/ 为空并指定空闲 GPU）
for s in 0 1 2 3; do bash scripts/run.sh prepare-source --source "$s" 2>&1 | tee -a logs/run.log; done
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh blind --device cuda 2>&1 | tee -a logs/run.log
# 在实验目录以外记录 BLIND FREEZE 行的 64 位摘要，令 BLIND_SHA256 为该值。
bash scripts/run.sh score --blind-sha256 "$BLIND_SHA256" 2>&1 | tee -a logs/run.log
bash scripts/run.sh verify --blind-sha256 "$BLIND_SHA256" 2>&1 | tee -a logs/run.log
```

盲阶段将逐单元预测、末轮适配器和无标签诊断封存在 `results/blind/`。评分发布 `results_aggregate.json`、`diagnostic_summary.json`、`REPORT.md` 和 `diagnostic_manifest.json`。独立复算逐字节检查以上产物。
