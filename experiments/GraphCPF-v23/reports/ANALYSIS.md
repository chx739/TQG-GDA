# GraphCPF V23 主实验与超参搜索

**完整方法在 PROTEINS 的两个划分和 NCI1 Node 优于纯源。源约束选向的额外收益尚未得到支持。** 在出现提升的三个划分中，完整方法相对保留真实目标但改用目标主方向的 iso，准确率点差分别为 −0.048、+0.006、−0.021。即使在效果最好的 PROTEINS Edge，上升的 1.31 个百分点也不能归因于源约束选向。

[设计稿](../docs/GraphCPF_V23_Design_CN.md) · [运行登记](../docs/EXPERIMENT_DESIGN.md) · [原始脚本](../scripts/run_graphcpf_v23.sh) · [并发记录](../ops/README.md) · [证据](EVIDENCE.md)

## 主实验

[逐项对照设计假设](DESIGN_REVIEW.md) · [12 方向四臂结果与种子胜负](MAIN_DIRECTIONS.md) · [排序、平衡准确率与外部基准](SUMMARY.md)

点击划分名查看各自的 12 个方向、对照与搜索。表中 ACC 用百分数，点差均为完整方法减去相应参照，按原始精度计算再舍入。方向内配对 3405–3409，方向间等权。正负阈值为 ±0.0000001 个百分点，区间内记平。方向会共享源图或目标图，胜数仅描述覆盖面。H 为 [DisRFM](../../../docs/disrfm_baseline.md) 印刷表均值，跨协议仅比较点差。

| 划分 | src % | target % | ΔACC | 对 proxy | 对 iso | 胜/平/负 | 最差方向与点差 | 对 H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Mutagenicity Node](Mutagenicity_node/ANALYSIS.md) | 71.13 | 69.51 | -1.62 | -0.40 | -0.043 | 1/0/11 | 3→1 -3.97 | -5.22 |
| [Mutagenicity Edge](Mutagenicity_edge/ANALYSIS.md) | 71.03 | 69.61 | -1.42 | -0.19 | -0.011 | 1/0/11 | 3→0 -4.13 | -4.71 |
| [NCI1 Node](NCI1_node/ANALYSIS.md) | 62.01 | 62.51 | +0.50 | +0.60 | -0.021 | 9/0/3 | 1→0 -2.88 | -7.98 |
| [NCI1 Edge](NCI1_edge/ANALYSIS.md) | 62.83 | 62.01 | -0.82 | +0.25 | -0.102 | 3/0/9 | 3→0 -6.89 | -7.69 |
| [PROTEINS Node](PROTEINS_node/ANALYSIS.md) | 66.18 | 67.00 | +0.83 | +0.53 | -0.048 | 8/1/3 | 1→3 -2.37 | -8.68 |
| [PROTEINS Edge](PROTEINS_edge/ANALYSIS.md) | 65.68 | 66.99 | +1.31 | +0.75 | +0.006 | 11/0/1 | 0→2 -0.43 | -8.39 |

## 设计稿提出的三个问题

1. **完整方法能否超过同日程的纯源 GIN？** PROTEINS Edge 有 11 个方向获益，仅 0→2 退化 0.43 个百分点。Mutagenicity 两个划分各有 11 个方向退化。NCI1 的结论随偏移类型改变，Edge 最差方向 3→0 下降 6.89 个百分点。六个划分的完整方法均低于 H。
2. **真实目标是否优于源内替代？** 两个 PROTEINS 划分和 NCI1 Node 同时超过 src 与 proxy。NCI1 Edge 虽比 proxy 高 0.25 个百分点，但仍比 src 低 0.82。Mutagenicity 没有体现真实目标的增量。
3. **源约束是否选出了更好的方向？** 完整方法在五个划分低于 iso，仅 PROTEINS Edge 微幅领先。iso 仍有源复核和半径信息，因此这组对照只能检验选向约束。六划分 NLL 都下降，但三处 ACC 同时下降，概率损失改善不足以保证固定零阈值的准确率提高。缺少逐轮曲线和 ECE，无法据此确认过拟合或校准机制。

## 九组搜索

[搜索报告及各配置绝对分数](HYPERPARAM_SEARCH.md) · [训练预算与重合项核验](REPRODUCTION.md)

每格为 target 相对**相同训练配方**的 src 的 ACC 点差。仅用 3405、3406，与主实验部分重合，不作新增独立验证。源内替代和 iso 仅在 main 配置运行。

| 划分 | main | weak | strong | small | wide | tight | short | long | fast | 提升数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mutagenicity Node | -1.48 | -0.81 | -2.46 | -1.18 | -1.58 | -1.88 | -1.11 | -1.61 | -1.66 | 0/9 |
| Mutagenicity Edge | -1.43 | -0.71 | -2.30 | -1.26 | -1.56 | -1.72 | -1.08 | -1.92 | -1.39 | 0/9 |
| NCI1 Node | +0.41 | +0.36 | +0.74 | +0.43 | +0.58 | +0.71 | +0.12 | -0.16 | +1.18 | 8/9 |
| NCI1 Edge | -1.10 | -0.60 | -1.58 | -0.69 | -1.27 | -1.55 | -1.61 | -1.33 | +0.13 | 1/9 |
| PROTEINS Node | +1.62 | +0.88 | +1.68 | +1.20 | +1.51 | +1.50 | +0.58 | +2.32 | +1.56 | 9/9 |
| PROTEINS Edge | +1.68 | +1.33 | +2.19 | +1.20 | +2.08 | +2.32 | +0.45 | +2.08 | +2.37 | 9/9 |

Mutagenicity 的两个划分均为 0/9，减弱权重只能缓解退化。PROTEINS 两个划分均为 9/9，增益在五种子主实验中较小。NCI1 Edge 仅 fast 微升 0.13，不能据此事后更换主配置。没有一组配置同时改善六个划分。

默认 75 轮，预热 25 轮，学习率 0.0005，dropout 0.15，辅助权重 0.15，干预半径 0.50，logit 半径 0.25。weak / strong 将权重改为 0.05 / 0.40，small / wide 将干预半径改为 0.25 / 0.80，tight 将 logit 半径改为 0.10。short 为 45/15 轮、学习率 0.001，long 为 100/35 轮、dropout 0.25，fast 只把学习率改为 0.001。多项变化的配方不能单独识别训练轮数的作用。

## 原始汇总表

| 划分 | 主实验 | 12 方向 | 搜索 | 搜索方向 |
| --- | --- | --- | --- | --- |
| Mutagenicity Node | [主实验](dual/score/main-raw-0f38eb343827/summary.csv) | [方向](dual/score/main-raw-0f38eb343827/directions.csv) | [搜索](dual/score/sweep-raw-2618b32fffea/summary.csv) | [搜索方向](dual/score/sweep-raw-2618b32fffea/directions.csv) |
| Mutagenicity Edge | [主实验](dual/score/main-raw-85c08cd740c5/summary.csv) | [方向](dual/score/main-raw-85c08cd740c5/directions.csv) | [搜索](dual/score/sweep-raw-3893f4bc8a2b/summary.csv) | [搜索方向](dual/score/sweep-raw-3893f4bc8a2b/directions.csv) |
| NCI1 Node | [主实验](lab/score/main-raw-73b84dc8c4e6/summary.csv) | [方向](lab/score/main-raw-73b84dc8c4e6/directions.csv) | [搜索](lab/score/sweep-raw-071108cf0087/summary.csv) | [搜索方向](lab/score/sweep-raw-071108cf0087/directions.csv) |
| NCI1 Edge | [主实验](lab/score/main-raw-30dd9cda37e3/summary.csv) | [方向](lab/score/main-raw-30dd9cda37e3/directions.csv) | [搜索](lab/score/sweep-raw-f03749a320ef/summary.csv) | [搜索方向](lab/score/sweep-raw-f03749a320ef/directions.csv) |
| PROTEINS Node | [主实验](single/score/main-raw-539ca713959c/summary.csv) | [方向](single/score/main-raw-539ca713959c/directions.csv) | [搜索](single/score/sweep-raw-eadd3420a2af/summary.csv) | [搜索方向](single/score/sweep-raw-eadd3420a2af/directions.csv) |
| PROTEINS Edge | [主实验](single/score/main-raw-632b21c46112/summary.csv) | [方向](single/score/main-raw-632b21c46112/directions.csv) | [搜索](single/score/sweep-raw-8b96a7cf73d4/summary.csv) | [搜索方向](single/score/sweep-raw-8b96a7cf73d4/directions.csv) |

三数据集均为已参与开发的划分。本轮使用 raw 特征，没有追加 confirm 或选轮。结果仅作开发证据，不作独立确认或显著性声明。
