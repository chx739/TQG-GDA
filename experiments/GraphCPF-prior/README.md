# GraphCPF-prior · 无标签先验校准

本目录归档 GraphCPF 分支 `26f5e14` 上的本地探索实验。复用 [pool-readout](../GraphCPF-pool-readout/README.md) 的 U0+R1，在 Mutagenicity Edge Shift 的 12 个方向、3 个种子上评测。估计时每项任务使用本源标签和无标签目标预测，K=0。未重训 GINE 或 V3。

| C_T 的校准方法 | ACC % | ΔACC pp [95% CI] | NLL | 距 DisRFM-H pp |
|---|---:|---:|---:|---:|
| 原始 | 73.76170 | — | 0.67993 | −0.55500 |
| 全源 Soft BBSE × 0.5 | 74.07166 | +0.30996 [0.17414, 0.42013] | **0.67824** | −0.24504 |
| 近邻 Soft BBSE | **74.09466** | +0.33296 [0.05092, 0.55082] | 0.68419 | −0.22204 |

近邻方案在 M3→M1 提升 2.70603 pp，在 M3→M0 下降 2.39852 pp。以上候选在评估后选出，区间未校正多重比较。历史盲清单仅绑定输入，本次探索没有另做预注册或独立盲封存。

[实验口径](docs/EXPERIMENT_DESIGN.md) · [分析与 12 方向对比](reports/ANALYSIS.md) · [全量评分表](reports/REPORT.md) · [汇总 JSON](reports/results_aggregate.json) · [原始输出快照](reports/snapshot.txt)

## 核验与重放

在本目录执行。默认命令只需 Python 3.10+，检查快照摘要并逐字比对两份报告。测试另需 NumPy、SciPy、pytest。

```bash
./scripts/run.sh check
./scripts/run.sh test
```

完整重放依赖原机 Linux Landlock ABI ≥ 3、空闲 CUDA 卡、历史仓库内未跟踪的 v1 检查点和 pool-readout 的完整工作目录（含源分片），以及历史 plan 指向的 Mutagenicity 数据。公开仓库只含小型汇总，单独克隆可执行 check 和 test。重放环境为 Python 3.12.4、PyTorch 2.5.1、NumPy 1.26.4、SciPy 1.15.2。确认 GPU 空闲后运行：

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run.sh replay
```

四个源进程依次执行，输出与存档快照比较。浮点数按原输出精度比对，环境差异可能影响末位。参见[重放日志](logs/run.log)与[测试日志](logs/unit_tests.log)。
