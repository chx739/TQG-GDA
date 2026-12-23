# PROTEINS Edge · GraphCPF V23

[四臂的 12 方向](ANALYSIS.md) · [九配置的 12 方向](SEARCH_DIRECTIONS.md) · [复算摘要](archive.json) · [预注册](../../datasets/PROTEINS_edge/plan.json)

[跨划分分析](../ANALYSIS.md) · [主实验](../single/score/main-raw-632b21c46112/summary.csv) · [搜索](../single/score/sweep-raw-8b96a7cf73d4/summary.csv) · [复算收据](../single/verify/receipt)

运行号 `gcpf23-1222-1425`，K=0，raw。主实验 3405–3409，搜索 3405–3406。全部 12 方向，无失败单元。三机联合放行，独立复算 `rescored=True`。

| 臂 | ACC % | AUROC % | BACC % | NLL | ΔACC | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- |
| src | 65.68 | 65.12 | 61.97 | 0.7059 | 0.00 | 0.00 |
| target | 66.99 | 66.16 | 62.37 | 0.6526 | +1.31 | +1.04 |
| proxy | 66.24 | 66.00 | 62.48 | 0.6574 | +0.56 | +0.88 |
| iso | 66.99 | 66.12 | 62.26 | 0.6538 | +1.31 | +1.00 |

[主实验每种子](../single/score/main-raw-632b21c46112/per_seed.csv) · [主实验方向](../single/score/main-raw-632b21c46112/directions.csv) · [搜索每种子](../single/score/sweep-raw-8b96a7cf73d4/per_seed.csv) · [搜索方向](../single/score/sweep-raw-8b96a7cf73d4/directions.csv) · [运行登记](../../docs/EXPERIMENT_DESIGN.md) · [扩并发](../../ops/README.md) · [分析](ANALYSIS.md)
