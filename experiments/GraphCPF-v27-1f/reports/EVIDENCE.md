# V27.1-F 证据、复算与成本

[审批摘要](approval_summary.json) · [预检、生产、硬件与复现入口](IMPLEMENTATION_CHECKS.md) · [运行资源](worker_resources.csv) · [主报告](SUMMARY.md)

## 验收

2026-12-25 02:30:02，北京时间。主控检查了快照与输入摘要、原始批准、试运行和全量收据、联合封存摘要、六项拒读记录和独立评分放行。两次评分的标签摘要分别与本项及 V27 相符。每项 120 个方向种子任务、6,450,360 个规范键，六项共 38,702,160 个规范键。每项两份收据列出同一组 144 个文件，重新读取两侧实物核对 SHA-256，六份验证日志均为 `INDEPENDENT VERIFY … rescored=True`。首次评分、独立复算与主调度退出码均为 0。复算验证的是冻结输入上的评分一致性。

| 划分 | 复算完成 | 同摘要文件 | 过程证据 | 拟合账 |
|---|---|---:|---|---|
| [Mutagenicity Node](Mutagenicity_node/archive.json) | 02:29:51 | 144/144 | [日志](../logs/Mutagenicity_node/run.log) | [明细](Mutagenicity_node/fit_cost.csv) |
| [Mutagenicity Edge](Mutagenicity_edge/archive.json) | 02:30:02 | 144/144 | [日志](../logs/Mutagenicity_edge/run.log) | [明细](Mutagenicity_edge/fit_cost.csv) |
| [NCI1 Node](NCI1_node/archive.json) | 02:29:51 | 144/144 | [日志](../logs/NCI1_node/run.log) | [明细](NCI1_node/fit_cost.csv) |
| [NCI1 Edge](NCI1_edge/archive.json) | 02:29:51 | 144/144 | [日志](../logs/NCI1_edge/run.log) | [明细](NCI1_edge/fit_cost.csv) |
| [PROTEINS Node](PROTEINS_node/archive.json) | 02:28:50 | 144/144 | [日志](../logs/PROTEINS_node/run.log) | [明细](PROTEINS_node/fit_cost.csv) |
| [PROTEINS Edge](PROTEINS_edge/archive.json) | 02:28:54 | 144/144 | [日志](../logs/PROTEINS_edge/run.log) | [明细](PROTEINS_edge/fit_cost.csv) |

原始联合封存摘要 `132e886e0e98c6fde041d558edc5e098f226946674dd589e6552438d48d176ae`。跨版对照从两版的复算表只读提取，逐项核对键集合、单元数、标签摘要和文件摘要。F04、F05、F06 的 ACC、AUROC 在六项分别按 12 方向及总体均值对齐，最大差均为 0。默认配置的 [adapt_curves 诊断汇总](size_correlation.csv) 中，新版记录的合并边际最大误差为 0。所有注册仿射头均须通过逐图判决检查，未以误差阈值替代。合成反例不证明旧失败样本的具体原因。

## 训练与存储

按划分、源域、日程与拟合 ID 区分唯一训练。每项 2,360 次，含全源 1,080、随机半源 1,160、结构半源 120。每项 330,400 次更新，模式核、联合核及投影实际求解数分别为 252、6,680、19,640。本次无额外预训练、无真实重试和跨版本缓存。首批计入全量。

| 从零预算口径 | 每源 GIN 拟合 | 六项共 24 个源 |
|---|---:|---:|
| 固定臂 F01，十个全源种子 | 10 | 240 |
| 默认 R0.A01 或同预算 A22 | 20 | 480 |
| 全部核心对照及三轮模拟 | 70 | 1,680 |
| 完整核心及 G/F/S，本次实际 | 590 | 14,160 |

全量实测共 1,982,400 次更新。二层 64 维 GIN 的参数量为 12,673 加 64 倍本源词表大小，最大实测 14,337。一次盲推理共享一个骨干，固定三分块求值，无目标训练、跨种子投票或额外模型。四行预算是包含关系，不能相加。先前 V27.1 的 648 个源日程和 1,107 个已完成盲日程是另一次失败运行的开销。其未完成联合封存，不以成功版的账目替它填入精确耗时或拟合计数。

本次目录含两套评分产物共 6,103,953,408 字节。归档后数据盘剩 4,467,294,208 字节，约 4.16 GiB。旧现场仍保留。未计量所有进程 CPU 时间、整卡峰值、空闲功率、全部缓存命中与候选排序次数，进程计时不能直接折算为 GPU 小时。单次从零运行、合成重建和独立评分复算都不能替代另一套干净环境的真实全流程复现。

## 归档边界

本地只保留聚合诊断、分项台账、轻量索引、阶段摘要与运行日志。每项 20 张 CSV 可对照 score-receipt.json、verify-receipt.json。其余文件在受控远端，包含完整搜索表、压缩记录和逐图产物。交叉表和说明文档为封存后的派生报告。未发布原始凭证、标签、模型或逐图预测。本轮只属开发探索。
