# PROTEINS Node · GraphCPF V23

[四臂的 12 方向](ANALYSIS.md) · [九配置的 12 方向](SEARCH_DIRECTIONS.md) · [复算摘要](archive.json) · [预注册](../../datasets/PROTEINS_node/plan.json)

[跨划分分析](../ANALYSIS.md) · [主实验](../single/score/main-raw-539ca713959c/summary.csv) · [搜索](../single/score/sweep-raw-eadd3420a2af/summary.csv) · [复算收据](../single/verify/receipt)

运行号 `gcpf23-1222-1425`，K=0，raw。主实验 3405–3409，搜索 3405–3406。全部 12 方向，无失败单元。三机联合放行，独立复算 `rescored=True`。

| 臂 | ACC % | AUROC % | BACC % | NLL | ΔACC | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- |
| src | 66.18 | 66.25 | 63.04 | 0.7032 | 0.00 | 0.00 |
| target | 67.00 | 67.30 | 63.58 | 0.6445 | +0.83 | +1.05 |
| proxy | 66.47 | 67.30 | 63.78 | 0.6508 | +0.30 | +1.05 |
| iso | 67.05 | 67.24 | 63.58 | 0.6460 | +0.88 | +0.99 |

[主实验每种子](../single/score/main-raw-539ca713959c/per_seed.csv) · [主实验方向](../single/score/main-raw-539ca713959c/directions.csv) · [搜索每种子](../single/score/sweep-raw-eadd3420a2af/per_seed.csv) · [搜索方向](../single/score/sweep-raw-eadd3420a2af/directions.csv) · [运行登记](../../docs/EXPERIMENT_DESIGN.md) · [扩并发](../../ops/README.md) · [分析](ANALYSIS.md)
