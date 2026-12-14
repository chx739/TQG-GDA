# <方法版本> · <研究问题>

一个方法版本共享一份算法实现。单数据集和多数据集都按以下格式登记。创建新方法时从仓库根目录运行 `cp -r experiments/_template experiments/<方法版本>`。已有方法只追加新的登记和必要适配器。遵循[实验 SOP](../../docs/experiment_sop.md)与[会话分工](../../docs/agent_workflow.md)。

## 结果与证据

| 数据集及划分 | 主指标 | 预注册主比较与区间 | 公开参照 | 复算状态 | 证据 |
|---|---|---|---|---|---|
| 待登记 | — | — | — | 未运行 | — |

逐数据集填写通过、未通过或失败原因。附方法级汇总和指向已追踪报告的相对链接。只在独立验证成功后填写 `rescored=True`。不同数据集不合并成单个总分。

## 文件布局

- [预注册设计](docs/EXPERIMENT_DESIGN.md)固定问题、假设、对照、消融和止损规则。可选的研究原稿、IDEA.md 放在 docs/。
- configs/plan.json 保存算法和统一超参。src/、scripts/、tests/ 分别保存共享实现、入口和测试。数据集专用字段放在 datasets/<ID>/plan.json，适配器可与其同目录。
- 每个数据集独立使用 logs/<ID>/、reports/<ID>/ 和 results/<ID>/<run>/。共享单测可以只保存一份 logs/unit_tests.log。每次正式运行使用新的仓库外收据。结果张量、类别分片与检查点仅保存在被忽略的 results/。
- reports/SUMMARY.md 汇总结果，reports/<ID>/ANALYSIS.md 独立分析。已封存的平铺报告原地登记，目录索引按 ID 提供入口，保留原链接。

## 登记与调用

复制 [plan.example.json](datasets/plan.example.json) 至 `datasets/<ID>/plan.json`，ID 使用字母、数字、下划线或连字符。补齐 [登记说明](datasets/README.md)中的实际路径、输入哈希和预算。计划阶段使用 `planned`。实现完成、可供复核时改为 `ready` 并锁定快照。登记本身不授予正式运行权限。

从方法目录运行，或在仓库根目录使用 `python3 -B scripts/experiment.py <方法版本> <动作> ...`。以下命令中的 ID 和变量用实际审定值替换。

```bash
bash scripts/run.sh list
bash scripts/run.sh check --all
bash scripts/run.sh preflight --dataset NCI1
# 在本次私有测试区保存日志，完成后仅归档所需文件
set -eo pipefail
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python3 -B -m pytest -v -p no:cacheprovider tests/ 2>&1 | tee "$TEST_LOG"
# 仅在授权和复核通过后，外部审核记录逐数据集给出快照和独立收据路径
bash scripts/formal.sh --datasets NCI1,PROTEINS --review "$REVIEW"
bash scripts/run.sh verify --dataset NCI1 --review "$VERIFIED_REVIEW"
```

程序确认无误后替换标题与结果占位符。禁止将本模板的示例 ID、样本量或成绩当作预注册值。
