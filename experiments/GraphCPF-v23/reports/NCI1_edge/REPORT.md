# NCI1 Edge · GraphCPF V23

[四臂的 12 方向](ANALYSIS.md) · [九配置的 12 方向](SEARCH_DIRECTIONS.md) · [复算摘要](archive.json) · [预注册](../../datasets/NCI1_edge/plan.json)

[跨划分分析](../ANALYSIS.md) · [主实验](../lab/score/main-raw-30dd9cda37e3/summary.csv) · [搜索](../lab/score/sweep-raw-f03749a320ef/summary.csv) · [复算收据](../lab/verify/receipt)

运行号 `gcpf23-1222-1425`，K=0，raw。主实验 3405–3409，搜索 3405–3406。全部 12 方向，无失败单元。三机联合放行，独立复算 `rescored=True`。

| 臂 | ACC % | AUROC % | BACC % | NLL | ΔACC | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- |
| src | 62.83 | 67.08 | 63.31 | 0.7757 | 0.00 | 0.00 |
| target | 62.01 | 66.68 | 62.22 | 0.7042 | -0.82 | -0.40 |
| proxy | 61.77 | 66.43 | 62.30 | 0.7178 | -1.07 | -0.64 |
| iso | 62.11 | 66.68 | 62.24 | 0.7013 | -0.72 | -0.40 |

[主实验每种子](../lab/score/main-raw-30dd9cda37e3/per_seed.csv) · [主实验方向](../lab/score/main-raw-30dd9cda37e3/directions.csv) · [搜索每种子](../lab/score/sweep-raw-f03749a320ef/per_seed.csv) · [搜索方向](../lab/score/sweep-raw-f03749a320ef/directions.csv) · [运行登记](../../docs/EXPERIMENT_DESIGN.md) · [扩并发](../../ops/README.md) · [分析](ANALYSIS.md)
