# SCDA-v1: 源约束规模条件决策适配（SCDA S1）

本目录是 **SCDA S1** 的自包含实验仓库，在 **Mutagenicity Edge Shift**（4 个规模域、12 个有向迁移任务 × 3 个随机种子 = 36 个迁移单元）上，以零目标标签预算（`K=0`）评估冻结 3 层 **`global_add_pool` GINE** 主干上的 SCDA v1 适配算法（E0–E3），并与归档的 **`global_mean_pool`** 封存结果及外部基准 **DisRFM（Table 22）** 对照。

## 核心结论摘要

- **总体判定**：通过 E0-a（36/36，0 回退）与 E0-b（表示可达性），但 **未通过 E1 特异性、E2 同 RMS 纠错与 E3 推进门槛，不启动 E4**。
- **跨池化双向证伪**：在 `global_add_pool` 与归档 `global_mean_pool` 下，完整方法 `B7` 均未能胜过规模置乱对照 `B4`（分别为 `−0.0384 pp` 与 `−0.0128 pp`），说明 SCDA v1 的 `D_T` 目标存在与池化无关的机制失效。
- **表示上限发现**：`global_add_pool` 冻结表示的 E0-b 自由范数线性上限达到 **75.33%**（超过 DisRFM-S 的 `74.68%` `+0.65 pp`，高于 `mean_pool` 的 `73.63%`），证明瓶颈在决策适配与升规模校准，而非骨干表示。

| 组别 | 盲封存核验 | B0 宏 ACC | B1 宏 ACC | B4 置乱 ACC | **B7 完整 ACC** | B7 − B4 | E0-b 自由范数上限 | 距 DisRFM-S (74.68%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_add_pool`（主线） | `rescored=True` | 67.26% | 67.81% | 67.97% | **67.93%** | −0.04 pp | **75.33%** | −6.75 pp |
| `global_mean_pool`（归档） | `rescored=True` | 66.70% | 66.90% | 66.91% | **66.90%** | −0.01 pp | 73.63% | −7.78 pp |

> **封存溯源说明**：`reports/blind_manifest.json`（SHA-256 `90051807ab5198494bbe8532c549cf84927e7b51bd5842bd6e40db0a59fb1c93`）记录的是目录规范化重构前（commit `fe76ed6`）的原始封存哈希；本次重构仅将文件整理至标准目录结构并更新运行入口/测试路径，**未修改任何模型与核心算法代码**（`scda_model.py`、`scda_core.py`、`scda_data.py`、`scda_blind.py`、`scda_score.py`、`scda_label_io.py`）。

## 目录结构

```text
SCDA-v1/
├── README.md                  # 本说明文档
├── docs/                      # 研究构想与预注册设计（IDEA.md、EXPERIMENT_DESIGN.md）
├── src/                       # 核心 Python 实现（模型、算法、数据、盲训、评分、Landlock 隔离）
├── scripts/                   # 运行入口脚本（run.sh）
├── configs/                   # 实验配置与资产锚点（plan.json）
├── tests/                     # 合成数据与 Landlock 回归测试（test_scda.py）
├── logs/                      # 单元测试与运行日志（unit_tests.log）
├── reports/                   # 追踪入库的报告、封存清单与聚合台账
│   ├── ANALYSIS.md            # Codex 独立分析报告（含 add_pool vs mean_pool 对比）
│   ├── REPORT.md              # 自动生成的 E0–E3 客观台账
│   ├── blind_manifest.json    # 盲封存清单
│   ├── diagnostic_manifest.json
│   ├── results_aggregate.json # 完整 36 单元聚合指标
│   └── mean_pool_archive/     # 旧 mean_pool 只读封存归档
└── results/                   # .gitignore 忽略：检查点、源分片、预测张量等大产物
```

## 快速运行与测试

在 `experiments/SCDA-v1/` 目录下执行：

```bash
# 1. 运行合成回归与 Landlock 隔离测试
PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -m pytest -p no:cacheprovider tests/test_scda.py

# 2. 四阶段正式闭环（需先确认 results/ 为空并指定空闲 GPU）
for s in 0 1 2 3; do bash scripts/run.sh prepare-source --source "$s"; done
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh blind --device cuda
# 记录输出的 BLIND FREEZE <sha256> 后执行独立评分与复算：
bash scripts/run.sh score --blind-sha256 <sha256>
bash scripts/run.sh verify --blind-sha256 <sha256>
```

## 关键文档链接

- [研究构想 (IDEA.md)](docs/IDEA.md) · [预注册实验设计 (EXPERIMENT_DESIGN.md)](docs/EXPERIMENT_DESIGN.md)
- [独立分析报告 (ANALYSIS.md)](reports/ANALYSIS.md) · [客观台账 (REPORT.md)](reports/REPORT.md)
- [归档 mean_pool 分析报告](reports/mean_pool_archive/ANALYSIS.md)
