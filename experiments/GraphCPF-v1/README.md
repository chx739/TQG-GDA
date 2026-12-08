# GraphCPF-v1: 保留出现实例的图组合适配（主实验 A / B / C）

本目录是 **GraphCPF v1** 的自包含实验仓库，在 **Mutagenicity Edge Shift**（4 域 12 个有向任务 × 3 种子 = 36 个迁移单元，`K=0`）上，严格按 [`docs/GraphCPF_v1_Design_CN_Condensed.md`](../../docs/GraphCPF_v1_Design_CN_Condensed.md) 与 [`docs/EXPERIMENT_DESIGN.md`](docs/EXPERIMENT_DESIGN.md) 评估三组对齐对照：

- **A（原强源模型）**：冻结 2 层 GINE（`d=64`，逐节点 `LayerNorm`，`mean+max` 读出）+ 源分类头直接预测；
- **B（仅源数据训练的 V1）**：与 C 完全对齐初始化、原语字典、步数、辅助总权重与每步恢复图数，仅将 C 的目标恢复批次替换为等量独立采样源图并独立遮蔽；
- **C（完整 V1）**：同一组合架构，源 CE + 源/目标条件表示恢复。

核心关注两个差值：$\Delta_{\mathrm{target}} = \operatorname{Score}(C) - \operatorname{Score}(B)$ 与 $\Delta_{\mathrm{overall}} = \operatorname{Score}(C) - \operatorname{Score}(A)$，并以 DisRFM Table 22 作为外部社区标尺。

## 核心结论摘要

- **封存与复算**：`BLIND FREEZE 98be9c747b88bc0b49c81ebcb563e7e72767dd3523a9c516768dc8f39dff3acf`（`INDEPENDENT VERIFY units=36 rescored=True`），完整分析见 [reports/ANALYSIS.md](reports/ANALYSIS.md) 与 [reports/REPORT.md](reports/REPORT.md)。
- **12 方向等权宏均值**：
  - **A（原强源模型）**：ACC **69.2344%** / AUC **75.9199%** / NLL **1.2353**（距 DisRFM-S `74.68%` −5.4456 pp）
  - **B（仅源 V1）**：ACC **55.9081%** / AUC **54.8528%** / NLL **135.8775**（相对 A −13.3263 pp ACC）
  - **C（完整 V1）**：ACC **56.1181%** / AUC **55.0827%** / NLL **134.9970**（相对 A −13.1163 pp ACC）
- **核心差值**：$\Delta_{\mathrm{target}} = C - B = +0.2100\text{ pp}$ ACC（95% CI `[-0.0001, +0.4279]` 跨零）、$+0.2299\text{ pp}$ AUC（跨零）；$\Delta_{\mathrm{overall}} = C - A = -13.1163\text{ pp}$ ACC（1/0/11）。B/C 末轮恢复 MSE 飙升至约 `2.95–2.98×10^4`，存在严重训练失稳与残差爆炸。

## 目录结构

```text
GraphCPF-v1/
├── README.md          # 实验入口与复现说明
├── .gitignore         # 忽略 results/ 等大产物
├── docs/              # 预注册实验设计（EXPERIMENT_DESIGN.md）
├── src/               # 核心 Python 实现（模型、原语与实例组合、数据、盲训、评分、Landlock 隔离）
├── scripts/           # 运行脚本（run.sh）
├── configs/           # 实验配置与资产锚点（plan.json）
├── tests/             # 合成数据、A/B/C 对齐与 Landlock 隔离测试
├── logs/              # 单元测试明细日志（pytest -v -> unit_tests.log）与正式运行日志（run.log）
├── reports/           # 封存清单、聚合台账、REPORT.md 与 Codex 独立 ANALYSIS.md
└── results/           # .gitignore 忽略：检查点、源标签分片、盲预测张量
```

## 测试与运行

在 `experiments/GraphCPF-v1/` 目录下执行：

```bash
set -o pipefail

# 1. 运行合成回归与 Landlock 隔离测试（禁止打开真实目标标签）
PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -m pytest -p no:cacheprovider -v tests/ | tee logs/unit_tests.log

# 2. 四阶段正式闭环（用户审核通过后，确认 results/ 为空并选空闲 GPU）
for s in 0 1 2 3; do bash scripts/run.sh prepare-source --source "$s" 2>&1 | tee -a logs/run.log; done
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh blind --device cuda 2>&1 | tee -a logs/run.log
bash scripts/run.sh score --blind-sha256 <sha256> 2>&1 | tee -a logs/run.log
bash scripts/run.sh verify --blind-sha256 <sha256> 2>&1 | tee -a logs/run.log
```
