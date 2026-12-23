# NCI1 Node · GraphCPF V23

[四臂的 12 方向](ANALYSIS.md) · [九配置的 12 方向](SEARCH_DIRECTIONS.md) · [复算摘要](archive.json) · [预注册](../../datasets/NCI1_node/plan.json)

[跨划分分析](../ANALYSIS.md) · [主实验](../lab/score/main-raw-73b84dc8c4e6/summary.csv) · [搜索](../lab/score/sweep-raw-071108cf0087/summary.csv) · [复算收据](../lab/verify/receipt)

运行号 `gcpf23-1222-1425`，K=0，raw。主实验 3405–3409，搜索 3405–3406。全部 12 方向，无失败单元。三机联合放行，独立复算 `rescored=True`。

| 臂 | ACC % | AUROC % | BACC % | NLL | ΔACC | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- |
| src | 62.01 | 67.26 | 62.71 | 0.8065 | 0.00 | 0.00 |
| target | 62.51 | 67.51 | 62.70 | 0.6975 | +0.50 | +0.25 |
| proxy | 61.92 | 67.21 | 62.50 | 0.7255 | -0.10 | -0.05 |
| iso | 62.54 | 67.59 | 62.71 | 0.6968 | +0.52 | +0.32 |

[主实验每种子](../lab/score/main-raw-73b84dc8c4e6/per_seed.csv) · [主实验方向](../lab/score/main-raw-73b84dc8c4e6/directions.csv) · [搜索每种子](../lab/score/sweep-raw-071108cf0087/per_seed.csv) · [搜索方向](../lab/score/sweep-raw-071108cf0087/directions.csv) · [运行登记](../../docs/EXPERIMENT_DESIGN.md) · [扩并发](../../ops/README.md) · [分析](ANALYSIS.md)
