# GraphCPF 项目约定

本仓库按方法版本组织，一个方法版本可登记多个数据集。先读[实验 SOP](docs/experiment_sop.md)、[会话分工](docs/agent_workflow.md)、[多机运维基线](docs/infra_autodl_orca.md)和当前实验的预注册设计。用户对本次任务的明确指令优先。历史设计中的机型、审批点、限时、消融规模只约束对应实验。

## 拓扑与工作方式

- **本地总控、远端执行**：本地主机**仅作总控**（设计、代码编辑、跨机调度、定时巡检、文档与 Git 归档），**不在本地运行实验**；全部正式训练、预检、评分、复算及远端 Codex 任务均在远端 Linux GPU 服务器通过 Orca 编排（`--on <server>`）或远程 `tmux` 执行。
- **分级复核与最小审核开销**：
  - **Tier-1（科学/算法/骨干/评分/Landlock 隔离改动）**：需全新上下文独立 Codex 复核通过并主控终审；
  - **Tier-2（纯工程调度：并发数、GPU 索引、多卡/分源拆分，不改核心算法与评分）**：免重复独立代码复核，以 `preflight` + 必要单测 + 最终 `INDEPENDENT VERIFY rescored=True` 放行，并在报告中如实标注。
- 用户已明确授权“复核通过后自动运行”或明确指令直接执行时，在授权范围内推进，不逐阶段重复询问。正式运行授权和推送授权分别判断。
- 先核对工作区基线，保留已有修改、未跟踪文件、历史结果和失败现场。工程故障修复后自动复验。科学方案冲突、隔离或完整性失败按 SOP 停止受影响的运行。
- GPU 作业前执行 `nvidia-smi`，仅用空闲卡；按 **vCPU 70%–80%、单张 4080 约 12 进程**设置并发，CPU 数值库单线程。训练挂 `tmux` 后台，盯前 1–2 分钟后改用 15–20 分钟低频定时巡检，严禁高频轮询或让 Agent 空烧 token 盯屏。

## 实验与证据

- 新方法从 [experiments/_template](experiments/_template/README.md) 初始化。同方法增加数据集时按模板追加 `datasets/<ID>/plan.json`，共享扩展可放 `datasets/` 下避免破坏已封存快照。禁止覆盖已封存文件。
- 硬件配置**禁止把单张物理卡 PCI/UUID 静态写死在快照中**：配置只锁型号/显存下限与确定性选项，运行时通过 `--gpu-index` 选卡并在日志与收据中登记实际物理卡 PCI/UUID，原生支持单卡/双卡/多机分源训练 + 单机无标签汇合。
- 每任务严格 K=0。源训练及盲适配只有本源私有类别权限。Linux Landlock 实测拒读，盲协调器无类别权限。跨机分源只传源模型与哈希清单，不传标签。先发布 `BLIND FREEZE`，再由两个独立进程评分和逐字节复算，逐数据集确认 `rescored=True`。
- [DisRFM 基准](docs/disrfm_baseline.md)按数据集和划分选表。TU 主报 Accuracy %，OGB 主报 ROC-AUC %。四域报告全部 12 个方向和方向等权宏值。跨协议只列点差。
- 完成后产出 `ANALYSIS.md`（覆盖全部适用轴、退化、机制归因与局限），主控更新方法 README、跨数据集汇总和[总台账](experiments/README.md)。首个方法见 [v1 设计](docs/GraphCPF_v1_Design_CN_Condensed.md)。
- 全部源码、脚本、配置、文档统一 **LF (`\n`)** 换行（见 [.gitattributes](.gitattributes)）。Git 按文件白名单归档设计、代码、配置、测试、正式日志和小体积报告。严禁提交 `results/`、类别分片、检查点、逐图预测、大型缓存、临时日志或无关工作区内容。
