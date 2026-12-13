# GraphCPF-v6 · 任务关系对应与目标上下文推断

**正式运行与独立复算通过，主模型未观察到统计确定的 ACC 增益。** Mutagenicity Edge Shift 全 12 方向 × 3 种子，目标训练标签预算为零。两档均使用冻结的两层 GINE。每单元含 47 组预测，共 1,692 组。

| 宽度 | 模型 | ACC (%) | ROC-AUC (%) | NLL (nat) |
|---|---|---:|---:|---:|
| 64 | C | 73.76170 | 79.87699 | 0.73407 |
| 64 | V6 | 73.35173 | 79.74278 | 0.58757 |
| 64 | Damp | 73.94618 | 80.45894 | 0.59482 |
| 64 | Prior-D | 74.07166 | 79.87699 | 0.67824 |
| 128 | C | 72.66014 | 78.63751 | 0.90949 |
| 128 | V6 | 72.49876 | 78.52503 | 0.62622 |
| 128 | Damp | 72.91636 | 79.21666 | 0.64807 |

主比较 D64 V6−C 为 −0.40998 pp，95% CI [−0.88154, +0.10780]。Q1 未通过，Q2 和 Q3 仅作描述。两宽最差方向均为 M3→M0。固定分母后，加入多跳传播相对 OneHop 分别降低 ACC 0.56629 和 0.47654 pp。半阻尼 Damp 仅为预注册敏感性分析，保留完整 V6 为主模型。

## 证据与复核

- [独立分析与逐方向对照](reports/ANALYSIS.md) · [评分报告](reports/REPORT.md) · [分层汇总](reports/results_aggregate.json)
- [盲清单](reports/blind_manifest.json) · [盲诊断](reports/diagnostic_summary.json) · [单元评分](reports/results_units.json) · [评分清单](reports/diagnostic_manifest.json)
- [配置](configs/plan.json) · [单测](logs/unit_tests.log) · [预算](logs/benchmark.json) · [正式日志](logs/run.log)

- [完整实验设计、对照与验收标准](docs/EXPERIMENT_DESIGN.md)
- [V6 方法原稿](docs/GraphCPF_v6_Target_Context_Design_CN.md)

## 复现入口

在仓库根目录可先校验本轮盲清单。完整流程依赖本机历史载荷、固定工作区清单、四张 RTX 3090 和 Landlock。预检会检查 V6 以外的 Git 状态，需使用与运行时一致的独立现场。本轮已有封存产物，禁止在这里覆盖重跑。

```bash
v6=experiments/GraphCPF-v6
printf '%s  %s\n' 5e8ef2ce3d51137a0123b5d69f48b2d333d72d451b8cdb1458a439fd1dff9c14 "$v6/reports/blind_manifest.json" | sha256sum -c -
```

以下为新现场的分阶段调用。PYTEST_TARGET 指向隔离测试依赖，WORK 为全新的本实验 results 下的绝对路径。RECEIPTS 为仓库外私有目录，起初仅含独立审核确认的 review.sha256。两目录权限为 0700，摘要文件为 0600。先核准预审摘要 APPROVED，再运行正式脚本。盲封存后独立记录日志中的 BLIND，核对清单与外部 blind.sha256，写入 operator-blind.sha256 后才分别评分与复算。

```bash
"$v6/scripts/run.sh" pre-release --pytest-target "$PYTEST_TARGET"
"$v6/scripts/formal.sh" --released --work "$WORK" --receipts "$RECEIPTS" --approved-sha256 "$APPROVED"
for phase in score verify; do
  CUDA_VISIBLE_DEVICES='' "$v6/scripts/run.sh" "$phase" --work "$WORK" --receipts "$RECEIPTS" \
    --device cpu --released --approved-sha256 "$APPROVED" --blind-sha256 "$BLIND" || exit 1
done
```

本轮 23 项单测通过，四卡按源并行，从启动至盲封存用时 4,471.267 秒。独立评分与复算另行完成，日志确认 `units=36 widths=2 rescored=True`。
