# 类别权重机制诊断

本研究独立预注册，完成后归入 [GraphCPF V20](../GraphCPF-v20/README.md) 实验 04。[实验报告](../GraphCPF-v20/studies/04-class-weight/REPORT.md) · [机制分析](../GraphCPF-v20/studies/04-class-weight/ANALYSIS.md) · [原预注册设计和判读规则](docs/DESIGN.md)。保留最初立项时的目录与批准范围。PROTEINS 优先，Mutagenicity 与 NCI1 检查退化。三种子，五组，固定主配置，仅作开发探索。

**2026-12-22 01:52:59 北京时间，15 个运行全部完成。** 30 个单元均已独立复算，1,440 个外折的选轮均已复核。本次按用户后续授权随 V20 归档至 GitHub，保留原预注册与运行审批记录。结果仅作开发探索，完整骨干梯度激活计数与独立确认集复现仍缺失。

[结果与机制分析](reports/ANALYSIS.md) · [主配置配对结果](reports/comparison/main.csv) · [逐方向](reports/comparison/directions.csv) · [复算收据索引](reports/comparison/receipts.csv) · [独立前审及机器预检](reports/REVIEW.md)

## 已完成的队列

每个任务均执行 Edge 和 Node。P、M、N 分别表示 PROTEINS、Mutagenicity、NCI1，后缀是权重组。2026-12-22 00:29 北京时间按用户要求将余下 12 个运行调整为**每卡最多 12 个并发进程**，数值库单线程。每次源训练有 8 个独立任务，盲适配有 24 个任务，最多同时运行 12 个。队列优先运行 P，空出的卡按顺序接续参考集，不依据目标成绩改顺序或配置。

| 服务器与索引 | 8 并发已复算 | 12 并发 tmux | 后续任务顺序 |
|---|---|---|---|
| 单卡 0 | P-A | cw_w12_one | P-E → M-B → N-B → M-D |
| 双卡 0 | P-B | cw_w12_pair0 | P-C → N-C → M-C → N-D |
| 双卡 1 | P-D | cw_w12_pair1 | M-A → M-E → N-A → N-E |

两机均在 `/root/autodl-tmp/weightstudy-1222/` 下。只读源码在 `r2/`，按 `cw_r2_<数据集>_<组>` 区分运行。外部批准、启动日志和队列退出码在 `approvals/`。后台 `cw_w12_health` 每 15 分钟将显存、利用率、剩余空间、队列进度和日志尾部记入各自的 `approvals/w12.health`，队列结束后退出。故障会阻断该队列，不自动重试或改动方案。

每个运行独立生成 `runs/<运行编号>/seal/blind_manifest.json`、`score_receipt.json` 和 `verify_receipt.json`。每个轴必须出现 `INDEPENDENT VERIFY rescored=True`，两轴均有收据才能放行下个任务。各单元的 `reports/seeds.csv` 需要按数据集、轴、方向、种子和方法对齐，按设计另算 E−A、B−A、C−A、D−A。报告中的 `delta_source_ce` 是同组对照，不能代替跨组配对。

## 复现入口

使用 Linux、[运行入口](run_study.sh)、[冻结配置](configs/plan.json)和同仓库锁定的 V19 源依赖及划分索引。内部模块名沿用历史实现。各臂使用 `PROFILE=study` 和 `ARM=A|B|C|D|E` 中的一种。见[预检脚本](reports/evidence/pre.sh)、[首批调度](reports/evidence/queue.sh)和[后续调度](reports/evidence/w12/queue12.sh)。重新运行需要独立的空输出、匹配批准和空闲卡，禁止将证据副本用作外部批准原件。
