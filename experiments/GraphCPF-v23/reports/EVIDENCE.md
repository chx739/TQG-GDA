# V23 运行与复算证据

[归档核验与复现](REPRODUCTION.md) · [Linux 原始清单](provenance/R2.sha256) · [源模型参数与次数](provenance/source_inventory.csv)

首轮 R1 复核为 [HOLD](../logs/review-9f77cc25/v23-tier1-r1.md)。R2 将本源类别哈希移至受限准备进程，并扩展了第三域变化与缺失测试。正式数据只用于通过复核的 R2。logs/review-9f77cc25 中的评分样例来自合成测试，真实结果以 reports 内已验证的表为准。

原始 CSV 使用 CRLF，提交时逐字节保留。54 个执行快照文件中，两份可能随归档或换行策略变化的文件另存了原件。各划分的 archive.json 给出批准、联合放行和 CSV 摘要，blind_manifest.json 登记本机封存摘要及该划分的覆盖数。

运行号 `gcpf23-1222-1425`。原始训练与盲预测于北京时间 2026-12-22 23:28:56 全部结束。巡检仅记录封存，本次主控于 12 月 23 日核实全部封存后，单独放行评分和复算。已停用本轮巡检。

[父复核](../logs/review-9f77cc25/v23-tier1-r2.md)和[并发增量复核](../logs/review-9f77cc25/width12-review.md)均通过。三端快照 `9f77cc25c524351fbb5e5f1d968762f6da7479f7d3f2edf45256773a47370e3e`。联合放行 SHA-256 `3fa6ccf26b7dedd88a1e78a42b2660736d089d52e78edcc107a1709d5f950fc2`。每端原始及追加进程均正常退出，各完成 40 个唯一包。每划分主实验 240 份预测，搜索 360 份，无缺漏。独立进程复算后，核对三份评分收据和三份复算收据，并对下载的 36 张表逐一核对 SHA-256。未传输逐图预测、标签和模型。

- lab 的[评分收据](lab/score/receipt)、[复算收据](lab/verify/receipt)和[核验摘要](lab/run.log)
- dual 的[评分收据](dual/score/receipt)、[复算收据](dual/verify/receipt)和[核验摘要](dual/run.log)
- single 的[评分收据](single/score/receipt)、[复算收据](single/verify/receipt)和[核验摘要](single/run.log)

lab 在 4 张 3090 上运行 NCI1，PyTorch 2.5.1。其独立环境检查首次未加运行目录 deps，按原调度器路径加载后版本匹配，无环境变更。dual 与 single 在 2 张和 1 张 4080 SUPER 上分别运行 Mutagenicity 与 PROTEINS，PyTorch 2.8.0。每个划分的各臂在同一环境运行。中途按请求提高并发，非独占计时。原脚本没有导出完整逐轮曲线、ECE 与预测正类率，未事后变更评分逻辑。

[原始登记](../docs/EXPERIMENT_DESIGN.md)与[追加调度](../ops/README.md)记录独立角色入口。复现须在新运行目录重新预检与签批，使用原始注册、raw 输入、main 和 sweep 配方。所有主机先封存，主控绑定三份摘要，再依次用独立 tmux 的 dispatch.py score 和 verify 传入本机批准与联合放行摘要。不得重用本轮批准。
