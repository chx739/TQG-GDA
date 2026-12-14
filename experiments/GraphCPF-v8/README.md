# GraphCPF-v8 · 目标上下文条件化的源标签关系迁移

**当前为实验预注册，尚未训练或评分。** [实验设计](docs/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_v8_Source_Supervised_Relation_Transfer_Design_CN.md) · [固定配置与资产锚点](configs/design.json) · [实验台账](../README.md)

## 要回答的问题

结构相似的源图可能提供同类证据，也可能提示异类。V8 冻结 D64 完整分类器 C 与 V6 的局部表示，按参照类别学习两个线性关系通道。每个目标图只接收一次、有幅度上限的源标签修正。实验检验这种修正能否提高分类准确率，并区分参照类别、无标签目标几何和未覆盖任务内容的贡献。

| 固定项 | 约定 |
|---|---|
| 任务 | Mutagenicity Edge Shift，K=0，12 方向 × 3 种子 |
| 唯一主模型 | Full，最多新增 140 个参数，不重训历史神经网络 |
| 预算 | 4 个拟合版本，11 个复用或反事实输出。合计 96 次双通道拟合，36 单元 × 15 键 = 540 组预测 |
| Q1 性能 | Full 同时超过 C（历史 73.76170%）与 Damp（73.94618%） |
| Q2 参照类别 | Full 同时超过 RawBound 与 Shared-only |
| Q3 目标上下文 | Full 同时超过 SourceContext 与 NoContext |
| Q4 任务内容 | Full 超过 NoContent |
| 外部定位 | [DisRFM Table 22](../../docs/disrfm_baseline.md) 的 H 宏 ACC 74.3167%，只作跨协议点差 |

各门按顺序解释，要求全部对应宏 ACC 差的 95% 配对区间下界严格大于零。先验组合仅作附账，不能改变主判定。历史分数不代表 V8 收益。

## 现阶段可执行的检查

在本目录运行，使用 Python 3 标准库，无 GPU、训练或图类别读取。

```bash
bash scripts/run.sh check-design
# 仅在拥有本机历史载荷与原始无标签输入时使用
bash scripts/run.sh check-design --local-assets
```

默认检查设计摘要、历史报告与配置、预测矩阵、比较与门槛。可选本机检查按 V6 清单匹配 8 项无类别输入和 84 份 D64 载荷的原始字节。两者只检验预注册资料，后续实现仍需完成[设计 §8](docs/EXPERIMENT_DESIGN.md)的数值回放、Landlock 隔离、单测、独立复核和正式封存。

`src/` 存放设计检查器，`scripts/` 为入口。后续测试、执行记录、正式报告分别置于 `tests/`、`logs/`、`reports/`。`results/` 只保存本地工作文件，禁止上传。方法原稿逐字保留，新增对照与裁决以本轮实验设计为准。
