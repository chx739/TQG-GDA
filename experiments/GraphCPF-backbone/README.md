# GraphCPF-backbone · Stage 1 骨干对照

**仅 Mutagenicity 达到加深推进线。** 固定源端 MeanMax 预训练和冻结 R5 读出（节点求和除以节点数平方根，再按源 RMS 缩放），比较三层与两层 D64 GINE。每集 12 方向 × 3 源种子，K=0。

| 数据集 | 两层 ACC % | 三层 ACC % | 配对差 pp [95% CI] | 正方向 | 正种子 |
|---|---:|---:|---:|---:|---:|
| [Mutagenicity](reports/Mutagenicity/ANALYSIS.md) | 71.0999 | 72.3324 | +1.2325 [+0.1461, +2.2550] | 8/12 | 3/3 |
| [NCI1](reports/NCI1/ANALYSIS.md) | 67.5006 | 67.6627 | +0.1620 [−0.6006, +0.9978] | 7/12 | 2/3 |
| [PROTEINS](reports/PROTEINS/ANALYSIS.md) | 60.0326 | 59.4546 | −0.5781 [−2.6037, +1.6493] | 5/12 | 1/3 |

[完整设计](docs/EXPERIMENT_DESIGN.md) · [共享配置](configs/plan.json) · [分集登记](datasets/README.md) · [结果索引](reports/SUMMARY.md) · [前置读出对照](../GraphCPF-v9/frozen-readout/README.md)

| 对照 | 设计目的 |
|---|---|
| 2 / 3 层 × 64 / 128 维 | 分开评估深度、宽度及二者交互 |
| 2 层 D64 直接消息 GIN | 在 NCI1 与 PROTEINS 分离首层消息截断的影响 |
| R0、R1、R2、R3、R5、R16 | 同一骨干下分开观察原生头、均值、最大值及规模信息 |
| D128 的 R5_energy | 检查宽度对特征总能量与正则的影响 |

复用 48 份冻结模型，新增 120 次源训练，912 次轻量逻辑回归。两张 RTX 3090（0、3）完成正式重跑耗时 52 分 29 秒。三集共 108 单元、3,240 组预测均通过独立复算。仅衡量源端表征迁移，保留 [V9](../GraphCPF-v9/docs/EXPERIMENT_DESIGN.md) 的首轮主干和裁决。

## 验收与复算

首轮 Mutagenicity 在历史 R0 的 NLL 核验处中止。恢复边序并同步排列边属性后，又修复了公共归档路径校验。未调整模型、预算或误差阈值。旧现场单独保留，正式重跑使用新收据和新训练状态。三集 648 个单元与读出组合的 ACC、AUC、NLL 历史回放最大误差均为零。

[初验](ACCEPTANCE.md) · [边序回放](REPLAY_ACCEPTANCE.md) · [最终归档验收](ARCHIVE_ACCEPTANCE.md) · [正式快照清单](reports/archive_acceptance.json)。最终锁为 `08d1b8fe734822fe1092e43c86063d22dfdc68a7d64b2e1cc4ec5b6d56ddce6c`，初验命令中的旧锁已失效。

在本目录执行以下命令可检查三集计划并进行无类别预检。

~~~bash
bash scripts/run.sh list
bash scripts/run.sh check --all
bash scripts/run.sh preflight --all
~~~

`src/assets.py` 重建有序图并按源提取历史参数，`src/model.py` 实现骨干与线性头，`src/ledger.py` 负责配对统计和评分后历史回放。`src/runtime.py`、`src/flow.py` 在 V9 的 Landlock、设备核验、同目录原子发布和独立复算框架上适配三集。调度进程只传递元数据和摘要，盲协调器只允许读取无类别预测和诊断。真实分片和训练状态留在私有工作目录。每个 ID 的 36 个单元分别绑定本源和目标图序。

正式运行和单独复算的命令、收据及日志位置见交接文档。报告中 `results_units.json` 为单元指标，`paired_units.json` 为单元内差，`results_aggregate.json` 包含固定比较、源聚类区间、分层与公开点差，`errors.json` 为错误与边数分桶。训练诊断保存在 `diagnostic_summary.json`。
