# Mutagenicity Node · GraphCPF V23

[四臂的 12 方向](ANALYSIS.md) · [九配置的 12 方向](SEARCH_DIRECTIONS.md) · [复算摘要](archive.json) · [预注册](../../datasets/Mutagenicity_node/plan.json)

[跨划分分析](../ANALYSIS.md) · [主实验](../dual/score/main-raw-0f38eb343827/summary.csv) · [搜索](../dual/score/sweep-raw-2618b32fffea/summary.csv) · [复算收据](../dual/verify/receipt)

运行号 `gcpf23-1222-1425`，K=0，raw。主实验 3405–3409，搜索 3405–3406。全部 12 方向，无失败单元。三机联合放行，独立复算 `rescored=True`。

| 臂 | ACC % | AUROC % | BACC % | NLL | ΔACC | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- |
| src | 71.13 | 79.63 | 71.24 | 0.6545 | 0.00 | 0.00 |
| target | 69.51 | 79.14 | 69.72 | 0.6206 | -1.62 | -0.49 |
| proxy | 69.91 | 79.39 | 70.16 | 0.6206 | -1.22 | -0.25 |
| iso | 69.55 | 79.13 | 69.79 | 0.6240 | -1.57 | -0.51 |

[主实验每种子](../dual/score/main-raw-0f38eb343827/per_seed.csv) · [主实验方向](../dual/score/main-raw-0f38eb343827/directions.csv) · [搜索每种子](../dual/score/sweep-raw-2618b32fffea/per_seed.csv) · [搜索方向](../dual/score/sweep-raw-2618b32fffea/directions.csv) · [运行登记](../../docs/EXPERIMENT_DESIGN.md) · [扩并发](../../ops/README.md) · [分析](ANALYSIS.md)
