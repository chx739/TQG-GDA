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

- **磁盘红线与权限隔离**：系统盘 `/` 仅 30 GB 且不可扩容；**全部仓库、数据集、缓存、检查点、结果、仓库外收据与运行日志一律落盘 `/root/autodl-tmp/`**。主控保管的仓库外批准凭证与正式收据对实现/训练会话只读（或单独隔离），禁止实现账号自行篡改审批或收据。
- **外网加速**：在容器内访问 GitHub 或 TU 数据集下载前执行 `[ -f /etc/network_turbo ] && source /etc/network_turbo`。
- **Python 与工具预检**：统一使用 `/root/miniconda3/envs/gda/bin/python`；新开容器首件事核验 `scipy`、`tmux`、`gpustat`（缺失则补装）。
- **跨平台换行符**：本仓库受 `.gitattributes` 约束，所有 `.py` / `.sh` / `.json` / `.md` 统一使用 **LF (`\n`)**；执行快照 `snapshot.sha256` 一律以 Linux 端字节为准。

## 3. 并发度与多机分源经验值

- **瓶颈定位与弹性并发**：64 维轻任务小图 GNN 瓶颈常在 CPU/Python 调度，而 128 维或重计算任务（如多臂自适应/大网格）需按实际负载调低并发，显存容量一律以现场 `nvidia-smi` 查询为准。
- **推荐并发原则**：按 **可用 vCPU 的 70%–80%** 配置（留 20%–30% 核给系统与调度）：
  - 轻量 64 维任务：单张 4080 SUPER 最高约 `12` 进程（17 vCPU 单卡 `12`、30 vCPU 双卡合计 `24`）；
  - 重任务 / 128 维骨干 / 多臂训练：单卡按现场 `nvidia-smi` 与 CPU 负载下调至 **`4–8` 进程**（避免 CPU 抢核反降吞吐）。
- **跨机分源汇合（加速单数据集）**：
  - 按源域拆分 `train-source --sources <list> --gpu-index <g>`（每源严格 Landlock 单源隔离）；
  - 跨机只传输**无标签源模型包 + 完整导入清单**（绑定生产快照哈希、数据集×划分、源 ID、种子、环境、Landlock 测试与独立批准号），**绝不跨机传标签或逐图标签衍生缓存**；
  - 在汇总机执行 `assemble --from-dirs ...`：本地重建 `prepare-graphs` / `prepare-source`，逐文件核验 SHA-256 与导入清单（拒收未登记字段、错源、标签衍生缓存或旧审批），随后完成**盲适配** → `SOURCE READY` → `BLIND FREEZE` → 独立 `score` → 独立 `verify (rescored=True)`。

## 4. 零 Token 盯盘监控规范

- **严禁让 Codex 或主控高频轮询终端**：长耗时 GPU 训练一律放入远端 `tmux` 后台运行（断连不掉任务、训练期 0 token 消耗）。
- **标准监控节奏**：
  1. 启动后检查前 1–2 分钟：确认 `nvidia-smi` 利用率/显存与 Landlock 日志正常；
  2. 之后用 `schedule` 设 **15–20 分钟低频定时巡检**，只看 `nvidia-smi`、已完成单元数、磁盘余量与日志末尾若干行；
  3. 仅当**匹配运行授权、有效独立批准凭证、逐源完整性与 `BLIND FREEZE` 全部通过**后，方可自动进入独立评分与复算；否则停在对应阶段待核查。训练进程退出或日志末五行正常**绝不构成放行证据**。

## 5. 后续新方法起手骨干参考（非强制，严禁覆盖预注册）

- 针对**未在设计中显式指定骨干**的新小型 TU 图数据集方法，可采用以下起手参考配置（不追溯修改历史方法）：
  - `num_layers = 3`
  - `embedding_size / hidden_dim = 128`
  - `batch_size = 128`（降低 Python/CPU 批调度开销，提高 RTX 4080 SUPER 吞吐）
- **硬约束**：任何实验一旦在 `EXPERIMENT_DESIGN.md` / `plan.json` 中锁定骨干（例如 64 维或特定层数/批大小），**必须严格以预注册设计为准且跨数据集完全统一**，严禁援引本节参考擅自修改已预注册的骨干宽度或批大小。

