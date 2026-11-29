# S4a 执行与核验

2026-11-29 用户确认运行。批准版的科学参数由 [plan.json](configs/plan.json) 的 SHA-256 `4657c5d61b847304051f692347d0736906cacc97881f0c70370ad56ce987e003` 固定。计划的预登记文本保留在 [README.md](README.md)。

从仓库根目录调用入口，正式产物写入本实验的 `results/s4a-001/`。

GitHub 上可直接阅读[正式报告](results/s4a-001/report.md)及其引用的 CSV。已发布表格和报告的 SHA-256 记录在 [FINAL.json](results/s4a-001/FINAL.json) 和 [source-decision.json](results/s4a-001/source-decision.json)。下列运行及全量验真命令用于原实验环境，需要原路径上的 TU 输入、S2/S3 冻结产物及完整 S4a 运行目录。

```bash
exp=experiments/s4a_Mutagenicity单源P1损失权重五种子复验_20261129
bash "$exp/run.sh" all --jobs 2 --workers 12
bash "$exp/run.sh" verify
```

第一阶段保存 50 个源验证端点。复验使用源验证文件、已认证的源模型及本次训练的 18 个 checkpoint。每套划域的五种子选择与其余四种子的敏感性检查写入 `source-decision.json`。加载 A 前，入口校验源端的完整矩阵和 checkpoint，生成 `A-release.json`。

每个 A 单元的 `fit.json` 保存结构参数、分量和图级重抽结果，`graphs.json` 保存每图的梯度范数、与估计方向的绝对余弦及排列摘要。A 数据视图只提供该方向 759 张已授权图的输入字节区间。历史 H 名单只用于角色校验，源选择和 A 阶段均无 H 推断或评分入口。

H 的封存按划域核对。两套划域沿用 S2 的固定名单，同一分子在另一套划域可能属于 P1 或 A，因此报告按划域解释两次复验，并注明它们共享部分图。

每个子任务的日志在 `logs/`。中断后可以用相同的 `all` 命令续跑。独立 `verify` 核对登记身份、源模型、源选择封存、A 单元和最终报告。运行完成后读 `report.md` 了解结果，读 `FINAL.json` 核对覆盖数与成员摘要。
