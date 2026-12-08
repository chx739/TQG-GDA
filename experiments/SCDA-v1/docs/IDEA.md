# SCDA S1（SCDA-v1）

Source-Constrained Scale-Conditional Decision Adaptation（SCDA）在冻结图表示上用源损害预算约束目标无标签响应。SCDA S1 在 Mutagenicity Edge Shift 的 `idx_*` 上执行 $K=0$ 无监督图域适配，覆盖 12 个有向任务 × 3 个种子，共 36 个单元。包含 E0-a 与 E0-b、E1、E2，以及 E3 的 B0–B7 和按预注册条件启用的 `B1_var`。[算法和验证设计](EXPERIMENT_DESIGN.md)

本轮在独立干净的 `SCDA` 分支上自包含地为每个源域与种子重训一个三层 GINE（`14→128→128→128`，`edge_dim=3`，ReLU，`global_add_pool`，`Linear(128, 2)`），不依赖任何外部历史分支的 `mean_pool` 检查点（`EXPERIMENT_DESIGN.md` 保留原 SCDA 规范文档全文作为算法与 E0–E3 验收依据）。求和池化保留节点贡献总量，避免均值池化在大图中稀释局部信号。源域采用按标签分层的 85/15 划分，以源验证交叉熵 `val_nll` 最小选模（patience 20，同值保留较早轮次）。源训练使用 FP32，冻结后再以确定性 FP64 路径提取表示和原分类边际。

目标图特征仅在源训练完成后构建。先完成 Landlock 隔离的盲阶段并封存，再以封存摘要开启独立评分和复算。外部首要标尺为 DisRFM Table 22 的全方向 Accuracy %。[DisRFM 基准](../../docs/disrfm_baseline.md)
