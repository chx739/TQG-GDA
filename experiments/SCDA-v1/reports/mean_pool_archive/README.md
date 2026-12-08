# `global_mean_pool` 历史封存归档说明

本目录保存 SCDA v1 在 **`global_mean_pool` 3 层 GINE** 上的完整封存分析与客观台账，作为 `SCDA-v1`（`global_add_pool` 主线）的跨池化对照证据。

- **来源分支与提交**：本地分支 `scda-v1`（commit `6d12fd4`，原路径 `experiments/scda_v1_源约束规模条件决策适配_20261208/`）
- **盲封存 SHA-256**：`bd61d5165a188495eba33e2636c97d3072820cf520f7b513eb8a9105a437783a`
- **独立复算状态**：`INDEPENDENT VERIFY units=36 rescored=True`（35 项单元测试通过）
- **为何仅归档报告而不搬运旧代码**：该历史运行复用 S15 的 12 个外部 `mean_pool` 检查点与 `s15/scripts/model.py`，为保持 `SCDA` 分支干净自包含，仅归档只读证据文件：
  - [ANALYSIS.md](ANALYSIS.md)：Codex 独立分析报告
  - [REPORT.md](REPORT.md)：自动生成的 E0–E3 客观台账
  - [blind_manifest.json](blind_manifest.json)：盲封存哈希清单
