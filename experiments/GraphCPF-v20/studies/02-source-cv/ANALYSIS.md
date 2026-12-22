# 实验 02 分析 ｜ 为什么后续用 0.5 pp？

[本实验报告](REPORT.md) · [总览](../../README.md) · [总分析](../../reports/ANALYSIS.md)

## 训练过久的迹象集中在哪些源？

| 源域 | 曲线观察 | 解释 |
|---|---|---|
| [PROTEINS Node 源 3](../../../GraphCPF-v20-cv/reports/cv3405_20261221_01/reports/PROTEINS_node_source_curves.csv) | 10→90 轮，训练 BCE 约 0.67→0.57，验证 BCE 约 0.68→0.81，LR AUROC 71.67%→66.51% | 训练改善而验证恶化，符合后期过拟合。有效秩 7.90→12.18，缺少表示整体塌缩的证据。 |
| [NCI1 Node 源 3](../../../GraphCPF-v20-cv/reports/cv3405_20261221_01/reports/NCI1_node_source_curves.csv) | 10→90 轮，LR AUROC 76.92%→82.57% | 过早截断会丢失后期的排序收益。 |
| [Mutagenicity Edge 源 3](../../../GraphCPF-v20-cv/reports/cv3405_20261221_01/reports/Mutagenicity_edge_source_curves.csv) | 45→90 轮，AUROC 85.26%→85.40%，NLL 0.515→0.572 | 后期排序略升，概率质量下降，两个指标偏好的轮次不同。 |

## 容差控制了什么？

若内折最高 AUROC 为 80.00%，规则 D 允许 79.00% 及以上的检查点按 NLL 竞争，E 将下限提高到 79.50%。这约束了为降低概率误差所能接受的内折排序损失。实际选轮由源内折决定，外折只用于评估。

D 在 PROTEINS 两轴均有 9/16 个外折选择第 10 轮。缩窄窗口后，PROTEINS Node 相对固定 90 轮的 AUROC 增益从 1.98 变为 2.00 pp，NCI1 Node 的损失从 1.05 收窄至 0.45 pp。只按 NLL 选择的 C 在 NCI1 两轴分别损失 2.10、2.30 pp。E 保留了 PROTEINS Node 的大部分收益，也减少了 D 在分子集上的代价。

## 能否据此认为已经避免过拟合？

不能。E 在 PROTEINS 两轴的源外折 ACC 仍下降 0.53、0.90 pp。AUROC 衡量排序，ACC 还受决策阈值影响。更早停止也不能自动修复正类比例偏移。单种子、重叠折、仅 LR 的设计适合定位风险，无法证明统一最优轮次或类别权重的作用。

[逐源表](../../../GraphCPF-v20-cv/reports/cv3405_20261221_01/reports/per_source.csv) · [原始分析](../../../GraphCPF-v20-cv/reports/cv3405_20261221_01/ANALYSIS.md) · [下一项实验](../03-early-stopping/REPORT.md)
