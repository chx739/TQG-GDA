# GraphCPF V20 · PROTEINS · 源内选轮 δ = 0.5 pp

**已完成主实验和 full 搜索。Tier-1 独立前审 PASS，两轴独立复算均为 `rescored=True`。** 本轮主方法的 ACC 在两种划分上均略低于同批纯源基线。已有同划分看分历史，仅作为开发探索。

[交互图表](reports/explore.html) · [独立分析](reports/ANALYSIS.md) · [全量搜索](reports/HYPERPARAMETER_SEARCH.md) · [215 项双轴参数表](reports/full_grid.csv) · [预算与证据](reports/SUMMARY.md) · [复核与批准](reports/REVIEW.md)

| PROTEINS | 主方法 ACC % | 纯源 B % | Δ B pp | 主方法 AUROC % | 稳定候选 | DisRFM-H % |
|---|---:|---:|---:|---:|---:|---:|
| [Edge](reports/PROTEINS_edge/REPORT.md) | 66.9356 | 66.9596 | −0.0239 | 66.6624 | 9/215 | 75.38 |
| [Node](reports/PROTEINS_node/REPORT.md) | 62.2870 | 62.3411 | −0.0541 | 66.4832 | 2/215 | 75.68 |

26 个候选在两种划分都高于 B，没有一个在两轴都满足稳定条件。最高候选的 ACC 分别为 67.0495% 和 62.3950%。全部 632 个报告项中，最高值来自纯源续训对照，分别为 67.1933% 和 62.8918%。研究结论仍以预注册主方法为准。

与[历史 V19 固定 90 轮基线](reports/historical_comparison.csv)相比，本轮 B 的 ACC 分别高 1.0900 和 1.2213 pp，平衡 ACC 均下降。这里没有同批固定 90 轮的 V20，无法将差异单独归因于选轮。原版 [V20](../GraphCPF-v20/README.md) 在独立目录保留。

[预注册设计](docs/GraphCPF_V20_Portable_Task_Operators_CN.md) · [配置](configs/plan.json) · [PROTEINS 计划](datasets/PROTEINS/plan.json) · [源内 CV 诊断](../GraphCPF-v20-cv/reports/cv3405_20261221_01/ANALYSIS.md)

## 主比较与范围

PROTEINS Edge、Node 各 12 方向，配对种子 3405–3409。每个外训练折内部做三折 CV。在 10、20、30、45、60、75、90 轮中，先保留内折 LR 平均 AUROC 距最高值不超过 0.5 pp 的轮次，再按平均 NLL 保留 9 位小数后取最小者，平局取早。重新训练并读出 round(T/3)、round(2T/3)、T 和 source_ce 终态。骨干、输入、类别权重、损失、融合校准、适配与评分沿用 V20。选轮结果已按 160 个外折重放，种子 3405 的 32 个结果与纯源诊断一致。

一次 `PROFILE=full` 覆盖主实验和全量搜索。唯一主键 `d00_M_TT_16`。以同轨迹 `source_ce`、`ce_plus_16`、`d00_SS_SS_16`、`d00_SS_TT_16` 为主要对照。逐方向内先配对种子，再等权汇总 12 方向，主报 Accuracy %。扫描的最佳值只作探索。

## 复现入口

远端 Linux 使用单张空闲 RTX 4080 SUPER。仓库中须有 [V19](../GraphCPF-v19/) 的锁定源码与配置、PROTEINS 的八份索引文件。输入数据在仓库外。本次运行使用全新的只读代码目录，未带入历史分数。Landlock 将 DEPS 解释为单个目录。检查与合成测试用原数值库的副本，另加 pytest 8.4.2。无标签预检和正式流程共用原始数值库。以下命令在快照根目录由对输出目录有写权限的非特权账号执行。正式命令见[启动记录](reports/evidence/v20_proteins_es05_full_01.sh)。

```bash
entry=experiments/GraphCPF-v20-es05/run_graphcpf_v20.sh
export REPO="$PWD" DATA=/root/autodl-tmp/datasets
export OUT=/root/autodl-tmp/v20p05-20261221/runs
export TMP="$OUT/temp" TEMP="$OUT/temp" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PY=/root/miniconda3/envs/gda/bin/python DEPS=/root/autodl-tmp/graphcpf-sota-deps
export SCOPE=PROTEINS SHIFT=both PROFILE=full DEVICE=cuda GPU=0 WORKERS=8
nvidia-smi
bash "$entry" plan
DEPS=/root/autodl-tmp/v20p05-20261221/checkdeps bash "$entry" check
DEPS=/root/autodl-tmp/v20p05-20261221/checkdeps bash "$entry" smoke
RUN_ID=v20_p05_preflight bash "$entry" preflight
```

复现时使用新 `RUN_ID`，由主控核验快照、空闲 GPU 与新授权，在仓库和输出目录外签发只读的 `APPROVAL_JSON`。将两项导出为环境变量后，在远端 tmux 里执行 `bash "$entry" all`。原运行留存在服务器 `/root/autodl-tmp/v20p05-20261221/runs/v20_proteins_es05_full_01`。本地只保存代码、文档、日志、收据、汇总和诊断表。
