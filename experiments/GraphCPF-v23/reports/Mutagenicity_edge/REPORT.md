# Mutagenicity Edge · GraphCPF V23

[四臂的 12 方向](ANALYSIS.md) · [九配置的 12 方向](SEARCH_DIRECTIONS.md) · [复算摘要](archive.json) · [预注册](../../datasets/Mutagenicity_edge/plan.json)

[跨划分分析](../ANALYSIS.md) · [主实验](../dual/score/main-raw-85c08cd740c5/summary.csv) · [搜索](../dual/score/sweep-raw-3893f4bc8a2b/summary.csv) · [复算收据](../dual/verify/receipt)

运行号 `gcpf23-1222-1425`，K=0，raw。主实验 3405–3409，搜索 3405–3406。全部 12 方向，无失败单元。三机联合放行，独立复算 `rescored=True`。

| 臂 | ACC % | AUROC % | BACC % | NLL | ΔACC | ΔAUROC |
| --- | --- | --- | --- | --- | --- | --- |
| src | 71.03 | 79.40 | 71.64 | 0.6735 | 0.00 | 0.00 |
| target | 69.61 | 79.26 | 70.37 | 0.6241 | -1.42 | -0.14 |
| proxy | 69.81 | 79.38 | 70.65 | 0.6299 | -1.23 | -0.02 |
| iso | 69.62 | 79.19 | 70.37 | 0.6254 | -1.41 | -0.21 |

[主实验每种子](../dual/score/main-raw-85c08cd740c5/per_seed.csv) · [主实验方向](../dual/score/main-raw-85c08cd740c5/directions.csv) · [搜索每种子](../dual/score/sweep-raw-3893f4bc8a2b/per_seed.csv) · [搜索方向](../dual/score/sweep-raw-3893f4bc8a2b/directions.csv) · [运行登记](../../docs/EXPERIMENT_DESIGN.md) · [扩并发](../../ops/README.md) · [分析](ANALYSIS.md)
