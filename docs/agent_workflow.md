# GraphCPF 会话分工与交接

适用[实验 SOP v3](experiment_sop.md)与[多机运维基线](infra_autodl_orca.md)。**本地主机仅作总控（不跑实验），全部计算与远端 Agent 编排在远端 GPU 服务器执行。**

## 派发顺序

1. **本地主控**核对用户授权、目标分支、数据集 ID、设计、工作区基线与远端服务器可用卡（`orca host list` / `nvidia-smi`）。只读审计和文档维护无需启动训练。
2. **实现会话（本地或远端 Codex）**提交文件清单、LF 锁定快照、无标签预检与合成单测证据。工程返工可复用同一会话。
3. **分级复核**：
   - **Tier-1（科学/公式/骨干/统计/隔离改动）**：派发全新上下文独立 Codex 复核，给出明确 `PASS` 或 `HOLD` 及定位依据；
   - **Tier-2（纯工程调度/并发/多卡拆分改动）**：跳过重复独立代码复核，以 `preflight` + 必要单测 + 最终 `INDEPENDENT VERIFY rescored=True` 放行，并在报告中标注。
4. **远端运行（`tmux` 后台，不养 Agent 盯屏）**：
   - 本地主控通过远程终端把审定命令挂入远端 `tmux`（支持单机双卡或跨机按源并行 `train-source`）；
   - 启动后核对前 1–2 分钟 `nvidia-smi` 并发与 Landlock 日志，随后释放终端，改用 **15–20 分钟 `schedule` 低频定时巡检**；
   - 全部源完成后，在汇总机执行 `assemble` → `BLIND FREEZE` → 独立 `score` → 独立 `verify (rescored=True)`。
5. **分析与归档**：拉取正式报告台账，由独立分析会话（可通过 `orca orchestration worker-start --on <server>` 远程调用 Codex，或按用户指令由主控直接撰写）产出 `ANALYSIS.md`；主控核对数值与 `rescored=True`，更新方法 README、跨数据集汇总与总台账，按白名单提交并在授权下推送。

## 跨机 Orca 编排规范

- 严格按当前安装的 `orca skills get orchestration` 指南执行。
- 调远端服务器上的 Codex 使用 `--on <server>`（而非在容器内互配 `orca serve`）；调远端 shell / `tmux` 使用 `--environment <server>` 或已授权 SSH。
- 主控等待完成事件或低频 `schedule` 唤醒，不循环轮询信箱或终端。独立任务可并行，但禁止争用同一 GPU 或向同一工作目录写入。
