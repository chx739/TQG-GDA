# GraphCPF-v7 · 源监督的目标参照结构比较

**当前状态为预注册草案。** 已归档方法稿和实验设计，尚未实现、训练或评分。`scripts/run.sh` 仍为仓库模板占位入口。

- [完整实验设计](docs/EXPERIMENT_DESIGN.md) 覆盖主模型、消融、反事实、统计、预算、权限和验收。
- [V7 方法原稿](docs/GraphCPF_v7_Target_Referenced_Structural_Comparison_CN.md) 保存方法定义与研究动机。
- [V6 封存分析](../GraphCPF-v6/reports/ANALYSIS.md) 和 [实验 SOP](../../docs/experiment_sop.md) 提供历史依据和执行规范。

## 研究问题

在冻结的 D64 几何上，加入当前任务的无标签目标图作为局部结构参照，能否在源监督分类器与固定融合的基础上继续提高目标 ACC？

| 项目 | 预注册约定 |
|---|---|
| 数据与协议 | Mutagenicity Edge Shift，12 方向 × 3 种子，K=0，传导式 |
| 主输出 | `Fuse/Full`，完整 C 与新分支 R 的预测概率等权平均 |
| 机制对照 | Query、Source32、S16Half、GlobalRef、TypeRef、TypeMatch，另附训练与推断换库分解 |
| 预算 | 每单元 13 次训练、58 个评分键，共 468 次训练和 2,088 组预测 |
| 裁决 | 12 方向宏 ACC，2,000 次源检查点聚类配对 bootstrap。依次验证相对 C、Query、源参照及局部比较对照的增量 |
| 性能定位 | 另列 Prior-D 及 DisRFM Table 22 的距离，报告 AUC、NLL、Brier 与 ECE |

## 复现与交付

本机须保留 V6 的 12 份 D64 源资产及 36 份盲载荷。设计 §2 登记路径、模型键和哈希，§8 给出计划命令、四卡预算和分阶段权限，§9 列出九组验收测试与报告清单。后续实现须通过独立复核并获批，再运行正式流程。模型、逐图缓存与标签分片仅留在本地。
