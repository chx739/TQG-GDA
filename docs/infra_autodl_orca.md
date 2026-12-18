# AutoDL + Orca 多机实验运维基线（持久化记忆）

本文件记录经实战验证的本地总控 + 远端 AutoDL GPU 服务器执行规范，避免新会话重复踩坑。

## 1. 拓扑与角色边界（硬规则）

- **本地 Windows 主机仅作总控**：只做代码编辑、文档维护、跨机任务编排、日志巡检与 Git 归档，**不在本地跑任何正式训练或 GPU 实验**。
- **远端 AutoDL 服务器负责计算与远端 Agent 执行**：所有训练、预检、盲适配、评分、独立复算均在远端 Linux GPU 服务器执行。
- **严禁在 AutoDL 容器内互相 `orca serve` 配对**：AutoDL 容器无完整 Orca 桌面端且不开放 6768 端口；跨机编排统一从本地 Orca 主控发起：
  - 查机器：`orca host list --json`、`orca environment list --json`
  - 调远程终端：`orca --environment <name> terminal create/read/close`
  - 调远程 Agent（Codex 等）：`orca orchestration worker-start --on <server_id_or_name> --worktree <selector> --agent codex --spec-file <file>`

## 2. AutoDL 容器环境清单

- **磁盘红线**：系统盘 `/` 仅 30 GB 且不可扩容；**全部仓库、数据集、缓存、检查点、结果、仓库外收据与运行日志一律落盘 `/root/autodl-tmp/`**。
- **外网加速**：在容器内访问 GitHub 或 TU 数据集下载前执行 `[ -f /etc/network_turbo ] && source /etc/network_turbo`。
- **Python 与工具预检**：统一使用 `/root/miniconda3/envs/gda/bin/python`；新开容器首件事核验 `scipy`、`tmux`、`gpustat`（缺失则补装）。
- **跨平台换行符**：本仓库受 `.gitattributes` 约束，所有 `.py` / `.sh` / `.json` / `.md` 统一使用 **LF (`\n`)**；执行快照 `snapshot.sha256` 一律以 Linux 端字节为准。

## 3. 并发度与多机分源经验值

- **瓶颈定位**：64 维小图 GNN 瓶颈在 CPU/Python 调度，不在 GPU 算力（单张 RTX 4080 SUPER 跑 12 进程仅占 ~5.5 GB / 32 GB 显存）。
- **推荐并发公式**：按 **可用 vCPU 的 70%–80%、每张 4080 SUPER 开 12 进程**（留 20%–30% 核给系统与调度）：
  - `1×4080 SUPER`（17 vCPU）→ `GPU_WORKERS=12`
  - `2×4080 SUPER`（30 vCPU）→ 每卡 12 进程，合计 `24` 进程（GPU 0 + GPU 1 并行）
- **跨机分源汇合（加速单数据集）**：
  - 按源域拆分 `train-source --sources <list> --gpu-index <g>`（每源严格 Landlock 单源隔离）；
  - 跨机只传输**无标签源模型包 + 哈希清单**（`inner/S_*` + `source/S_*` + `source_bundle_s*.json`，几十 MB），**绝不跨机传标签**；
  - 在汇总机执行 `assemble --from-dirs ...`，本地重建 `prepare-graphs` / `prepare-source`、逐文件核验 SHA-256 后统一完成 `SOURCE READY` → `BLIND FREEZE` → 独立 `score` → 独立 `verify (rescored=True)`。

## 4. 零 Token 盯盘监控规范

- **严禁让 Codex 或主控高频轮询终端**：长耗时 GPU 训练一律放入远端 `tmux` 后台运行（断连不掉任务、训练期 0 token 消耗）。
- **标准监控节奏**：
  1. 启动后检查前 1–2 分钟：确认 `nvidia-smi` 利用率/显存与 Landlock 日志正常；
  2. 之后用 `schedule` 设 **15–20 分钟低频定时巡检**，只看 `nvidia-smi`、已完成模型数和日志末尾 5 行；
  3. 全部完成后立刻自动汇合出分并撰写报告。

## 5. 后续新方法默认 GNN 骨干偏好（用户指定）

- 针对后续新方法（V15+，小型 TU 图数据集），默认采用以下 GNN 训练配置作为起手基线（不追溯修改历史已封存方法）：
  - `num_layers = 3`
  - `embedding_size / hidden_dim = 128`
  - `batch_size = 128`（同步降低 Python/CPU 批调度开销，在 RTX 4080 SUPER 上吞吐更高）

