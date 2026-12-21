# <方法版本> · <研究问题>

一个方法版本共享一份算法实现。单数据集和多数据集均按以下格式登记。创建新方法时从仓库根目录运行 `cp -r experiments/_template experiments/<方法版本>`。已有方法只追加新的登记和必要适配器（适配器改动按 Tier-1 审查）。遵循[实验 SOP v3](../../docs/experiment_sop.md)与[会话分工](../../docs/agent_workflow.md)。

## 结果与证据

| 数据集×划分 | 性质（开发/确认） | 独立源码审查 | 复算状态 | 主指标与预注册主比较 | 公开参照（表号） | 可引用范围与证据 |
|---|---|---|---|---|---|---|
| 待登记 | 开发 / 独立确认 | 待审（`PASS`/`HOLD`） | 未运行 | — | — | 待登记 |

逐数据集×划分填写通过、未通过、`HOLD` 或失败原因。附方法级汇总和指向已追踪报告的相对链接。只在独立验证成功后填写 `rescored=True`。不同数据集不合并成单个总分。

## 文件布局

- [预注册设计](docs/EXPERIMENT_DESIGN.md)固定问题、假设、**唯一主方法键**、协议、超参及去重拟合预算、选模信息源、阈值与同预算最小对照（源单模型 / 仅核心适配 / 仅校准 / 完整方法 / 乱序或去目标对照）、止损规则与**确认集看分历史**。可选研究原稿、IDEA.md 放在 `docs/`。
- `configs/plan.json` 保存算法和统一超参。`src/`、`scripts/`、`tests/` 分别保存共享实现、入口和测试（含 SOP §3.5 三类通用性单测与干净环境无缓存最小链重建测试）。每个 `数据集×划分` 使用独立键登记在 `datasets/<ID>/plan.json`，适配器可与其同目录。
- 每个 `数据集×划分` 独立使用 `logs/<ID>/`、`reports/<ID>/`、`results/<ID>/<run>/` 及仓库外独立收据目录，严禁同 ID 双划分互相覆盖。结果张量、类别分片与检查点仅保存在被忽略的 `results/`。
- `reports/SUMMARY.md` 汇总结果与失败/止损索引，`reports/<ID>/ANALYSIS.md` 独立分析。自 V20 起，各 `reports/<ID>/` 默认同时落盘并归档轻量聚合诊断曲线（遵循 SOP §6，不存逐图张量与检查点）：
  - `source_curves.csv`（纯源折每轮/步长 `train_loss / val_loss / val_nll / val_auroc / val_bal_acc`、logit 绝对值均值与标准差、嵌入有效秩/平均余弦相似度，以及源样本量/少数类下限/校准系数画像）；
  - `adapt_curves.csv`（严格 K=0 无标签适配轨迹：分项损失、`target_body_grad_norm`、`rel_body_movement`、目标 logit 分位数、`pred_pos_rate`、`corr(z, log|V|)` 与目标嵌入有效秩）；
  - `summary.csv` / `directions.csv`（盲封存后独立评分产出，除主指标、`Bal-ACC`、`NLL`、`extreme_fraction`、`neural_AUROC` 外默认含 `ECE`）。
- 已封存的平铺报告原地登记，目录索引按 ID 提供入口，保留原链接。

## 独立批准凭证（仓库外，实现者不可写）

`ready` 仅表示待审，**不构成运行或发布放行**。正式运行与归档前，由主控在仓库外生成最小机器可读批准 JSON（公共入口与自定义入口共用校验；缺证、旧证、改码、同人自审或 `verdict != "PASS"` 一律阻断）：

```json
{
  "approval_id": "appr_<method>_<utc_ts>",
  "run_id": "<run_id>",
  "primary_key": "<unique_primary_method_key>",
  "allowed_actions": ["formal", "score", "verify"],
  "dataset_shifts": ["NCI1_edge", "PROTEINS_edge"],
  "snapshot_sha256": "<linux_code_config_entry_deps_sha256>",
  "data_index_sha256": "<unlabeled_index_sha256>",
  "author_session": "<author_id>",
  "reviewer_session": "<independent_codex_id>",
  "verdict": "PASS",
  "checklist_refs": ["fairness:src/model.py:12-88", "tests:logs/unit_tests.log"],
  "coordinator_signoff": "<coordinator_id_and_utc_ts>",
  "user_run_auth": "<recorded_auth_ref>"
}
```

## 登记与远端调用（所有命令仅在远端 Linux GPU 服务器执行）

复制 [plan.example.json](datasets/plan.example.json) 至 `datasets/<ID>/plan.json`，ID 使用字母、数字、下划线或连字符（双划分须分开命名如 `NCI1_edge` / `NCI1_node`）。补齐 [登记说明](datasets/README.md) 中的实际路径、输入哈希和去重预算。计划阶段使用 `planned`，实现完成后改为 `ready` 并锁定 Linux 字节快照。

从远端方法目录运行，或在远端仓库根目录使用 `python3 -B scripts/experiment.py <方法版本> <动作> ...`。以下命令中的变量均须替换为实际审定值（预检与合成单测无需读取真实标签）：

```bash
set -euo pipefail
: "${TEST_LOG:?must set external test log path}"
bash scripts/run.sh list
bash scripts/run.sh check --all
bash scripts/run.sh preflight --dataset NCI1_edge
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python3 -B -m pytest -v -p no:cacheprovider tests/ 2>&1 | tee "$TEST_LOG"

# 仅在取得运行授权与独立 Codex PASS 批准凭证后执行正式流程
: "${APPROVAL_JSON:?must set external coordinator-signed approval JSON}"
bash scripts/formal.sh --datasets NCI1_edge,PROTEINS_edge --review "$APPROVAL_JSON"
bash scripts/run.sh verify --dataset NCI1_edge --review "$APPROVAL_JSON"
```

程序确认无误后替换标题与结果占位符。禁止将本模板的示例 ID、样本量或成绩当作预注册值。
