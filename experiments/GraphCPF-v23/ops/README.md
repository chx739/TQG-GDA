# V23 同卡并发变更记录

运行号 `gcpf23-1222-1425`，2026-12-22 22:49（北京时间）生效。用户明确要求每卡 12 个训练进程且保留实验逻辑。本记录只更新[原运行登记](../docs/EXPERIMENT_DESIGN.md)中的并发安排。原脚本、设计稿、R2 快照与初始任务均保留。

## 调度与证据

[外部调度器](width12.py)放在远端锁定的 r2 目录之外。原启动器等待期间暂停，原 worker 和训练子进程继续。附加调度器通过原子创建目录领取尚未开始的包。源任务成功后，三个单目标进程可在原卡并行，仍使用 R2 的同一 task 入口与 Landlock 权限。每卡原有任务也计入 12 个上限。可运行任务不足时允许少于 12 个。禁止重复拟合填充空位。完成新增队列后自动恢复原启动器，收集原 worker 退出状态并调用原 freeze。失败时保留现场，禁止手动跳过等待检查。

三台机器均以远端 tmux 运行 [合成测试](test_width12.py)、width12.py check 与两次 R2 pre，证据见[最终预检](../logs/review-9f77cc25/width12-check.log)和[增量复核](../logs/review-9f77cc25/width12-review.md)。早先 lab 合成测试发现 pidfd_open 不可用以及进程 inode 校验不稳定，最终改用进程启动时钟与命令行，复核与实跑只对应最终版。

| 站点 | 划分 | 原已领取包数（含完成） | 追加包数 | 每卡上限 | 追加批准 SHA-256 |
|---|---|---:|---:|---:|---|
| lab | NCI1 Node / Edge | 4 | 36 | 12 | `6495da239e479cdb6c4d8bd534dc5d9d42fb8c399cd7890c9a9b582cd38ef33d` |
| dual | Mutagenicity Node / Edge | 2 | 38 | 12 | `8318737ab2f51eceec5957ad1cb74bb57500593aa9c2311e15439a4780318418` |
| single | PROTEINS Node / Edge | 2 | 38 | 12 | `550d89ad0e36e08b69a6006b764e1e673a56f260a2280b1954a2fad154a277b5` |

每机核对 logs/blind.log 与 logs/width12.log 合计 40 个唯一完成包、两份退出码、EXTRA DRAINED 和 LOCAL BLIND FREEZE。每个划分仍需 main 240、sweep 360 个预测向量。三机联合封存和主控单独放行后才能评分，仍需独立逐字节复算。不同并发阶段的单任务耗时受并发争用影响，不能作为独占卡性能比较。
