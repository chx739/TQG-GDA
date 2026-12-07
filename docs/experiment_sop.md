# CELA 仓库科研实验标准操作规程（SOP）

> 本规程是本仓库开展所有新实验（`experiments/<编号>_<中文主题>_<YYYYMMDD>/`）的默认强制流程。除非用户显式要求跳过或简化，主控 Agent 与所有协作者必须按本规程执行。

---

## 1. 五阶段多 Agent 严格分工流水线

为保证科学严谨性、防确认偏误与零数据泄露，实验必须采用**职责分离的多 Agent 分工**：

| 阶段 | 负责角色 | 核心职责 | 严禁越界行为 | 准出标准（Gate） |
|---|---|---|---|---|
| **Stage 0：环境与资产盘点** | **主控会话** | 检查 `nvidia-smi` 空闲 GPU、Python/PyTorch/sklearn 环境、本地数据集与上游 SHA-256 锚点 | 严禁窥视任何目标域 `A/H` 标签；严禁抢占已被外部任务占用的 GPU | 明确空闲卡号、运行环境、数据划分与只读上游哈希 |
| **Stage 1：Idea 与实验设计** | **主控会话** | 负责研究思路与 `EXPERIMENT_DESIGN.md`，预注册对照基线、评估指标、预算网格、零调参边界与通过门槛（Gate） | 严禁在看到实验结果后修改门槛或事后挑指标 | `EXPERIMENT_DESIGN.md` 落盘且关键口径明确 |
| **Stage 2 & 3：实现、冒烟与干净子 Agent 自审** | **实现会话**（Orca Worker）+ **干净上下文审核子 Agent** | 按设计文档编写 `configs/plan.json`、`scripts/`、`run.sh`、`tests/`，在临时目录跑通 `pytest` 与合成冒烟；**完成后由实现会话自行拉起一个上下文完全干净的子 Agent 独立逐行 Review 并复跑测试**，修复至 0 待修 | **严禁读取真实 `A`/`H` 标签**；**严禁跑正式实验**；严禁修改 `cela/` 或既有 `experiments/s*`；审核子 Agent 严禁继承实现对话历史 | `pytest` 100% 通过且日志存至 `unit_tests.log`；干净子 Agent 独立 Review 确认为 **0 个待修问题**；临时目录与 `results/` 已清理 |
| **Stage 4：正式全量运行与独立验证** | **运行会话**（Orca Worker） | 执行正式实验（Stage A / `blind` → `BLIND FREEZE <sha256>` → `score`）并运行 `bash run.sh verify --blind-sha256 <sha256>`；**先观察前几轮（前 1–3 个单元）确认无 OOM/NaN/报错，健康后切入低频定时检查或事件回调** | 严禁高频轮询盯屏空耗 token；严禁跳过 `BLIND FREEZE` 外部摘要核验；严禁篡改封存后的任何代码或清单 | 退出码 0，`INDEPENDENT VERIFY ... rescored=True`，五大产物完整非空 |
| **Stage 5：独立实验报告（Codex）与主控终审** | **Codex（撰报告）+ 主控（终审与推送）** | **单个实验的 `ANALYSIS.md` 与结论报告由 Codex 基于完整 `results_aggregate.json` / 原始台账独立撰写**（保持冷静克制、零夸大、对照社区标准指标/口径、逐项列明已证实与未证实边界）；主控复核口径与合规性，更新 `experiments/README.md` 并推送 Git | 严禁报喜不报忧或过度乐观渲染；严禁只复述 `REPORT.md`；严禁脱离社区标准口径自说自话 | Codex `ANALYSIS.md` 落盘且数字与台账逐项一致，短板与边界明确，Git 干净推送 |

### 1.1 会话复用与上下文隔离策略
- **主控会话（设计 / Idea / 终审）**：**固定长驻复用**（保留跨实验脉络，长了用 `/compact`）。
- **实现会话**：**同一实验内复用**（返工修复无需重读代码），**跨新实验建议开新会话**（SOP、设计文档与上游脚本均已文件化，无上下文缺失风险，同时避免旧实验路径/超参污染与历史 token 膨胀）。
- **审核子 Agent（Review）**：**永远全新干净上下文，绝不复用**，保证零确认偏误。
- **运行会话**：**可跨实验固定复用 1 个轻量运行会话**（仅执行运行与 `verify`，几乎无代码上下文污染），或按实验新开。

---

## 2. 零泄露与双阶段封存铁律

1. **物理角色隔离**：
   - 源域（`train`/`val`/`cal`）、目标适配池（`A`）与盲测集（`H`）的图 ID 必须严格互斥。
   - 目标 `A` 与 `H` 标签必须物理拆分存储（推荐 `0600` 权限）；特征提取、无标签适配、源模型训练与超参选择阶段**绝对禁止**打开 `A` 或 `H` 标签文件。
2. **主动学习物理 `ActiveOracle` 守门**：
   - 查询接口仅对 `A` 集授权，对全局 `H` 集及源集实施硬否决（`PermissionError`）。
   - 必须执行预算上限锁、单轮与跨轮去重锁，并将查询回执以 `0600` 权限写入只追加日志。
3. **双阶段盲封存（Dual-Stage Seal）**：
   - **Stage 1（`BLIND FREEZE`）**：在首次读取任何 `H` 评估标签之前，必须将全部实验代码、配置、上游冻结脚本哈希、以及全部 `H` 预测数组哈希写入 `blind_manifest.json`，并向标准输出打印 `BLIND FREEZE <sha256>`。
   - **Stage 2（`score` & `verify`）**：只有在验证 `blind_manifest.json` 完整未被篡改后才允许打开 `H` 标签计算指标；必须通过独立进程执行 `bash run.sh verify --blind-sha256 <sha256>`，重新校验全部代码/资产/盲预测哈希并从头重评分，确认 `rescored=True`。
4. **外部泛化零调参纪律**：
   - 外部泛化实验（跨数据集 / 跨主干）必须直接导入并 SHA-256 锚定上游已定型算法脚本，禁止在新基准上微调主方法超参数。

---

## 3. 只读保护、硬件礼仪与工程规范

1. **只读保护**：
   - 严禁修改 `cela/` 冻结核心及已完成并封存的历史实验目录（`experiments/s1_*` 至当前之前轮次）。
   - 已被写入 `blind_manifest.json` 的任何文件（包括 `.gitignore`、脚本、配置）在封存后**绝不可修改**，否则会破坏 SHA-256 验证链。
2. **GPU 与 CPU 调度**：
   - 启动任何 GPU 训练前**必须**先运行 `nvidia-smi` 检查各卡显存与利用率，仅通过 `CUDA_VISIBLE_DEVICES=<idle_id>` 使用空闲 GPU。
   - CPU 多进程任务（如 `--jobs 4`）统一设置 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`，防止 BLAS 线程争抢。
3. **测试隔离**：
   - 所有 `pytest` 必须运行在临时目录（`--basetemp <tmp>/fixtures -p no:cacheprovider`），并在退出时通过 `trap` 清理临时目录，不污染工作区。
4. **长跑任务防空耗 Token 机制（先验健康 + 定时/唤醒原则）**：
   - **主控侧**：派发 Orca Worker 后**直接结束本轮**，等待系统事件自动唤醒，**严禁**反复调用 `worker-read` 轮询；仅当单阶段预计超过 20 分钟且需防卡死时，挂一次低频定时器（收到回报即自动取消）。
   - **运行 Worker 侧**：启动 GPU 训练或全量实验后，**先观察前几轮（前 1–3 个单元 / 前数个 epoch）**确认无 OOM、无 NaN、无路径报错且速度符合预期；确认健康运行后立即切入**低频定时检查（如每 5–10 分钟）或后台完成回调**，严禁 `sleep` 高频盯屏刷日志浪费 token。

---

## 4. 交付物规范、全轴审计与 Git 里程碑

### 4.1 必备交付物
每个正式实验目录最终应产出并验证以下核心小体积台账文件：
- `EXPERIMENT_DESIGN.md`（预注册设计文档）
- `blind_manifest.json`、`diagnostic_manifest.json`、`unit_tests.log`
- `results_aggregate.json`、`REPORT.md`（程序自动生成的客观数据台账）
- **`ANALYSIS.md`**（**单个实验默认由 Codex 在完成全物理轴无截断审计后独立撰写**，保持冷静、克制、严谨，客观列明证据边界、社区标准对照与失败案例）

### 4.2 全物理轴无截断审计要求（撰写 `ANALYSIS.md` 前必做）
主控在撰写 `ANALYSIS.md` 时，必须对 `results_aggregate.json` 按物理维度（**全部数据集 × 全部偏移方向 × 全部主干 × 全部预算 × `single`/`+WL` 双视图 × 全部对照方法**）展开完整审计：
- 覆盖主指标（`ROC-AUC`、`AP`）、控制规模混杂的同规模指标（`AUC_{=V}`）、极端尾部分层（如 `Q5`）、少数类查询富集率、95% 成对 Bootstrap 置信区间与种子稳定性；
- 诚实汇报**所有退化、平局、失败案例与机制归因**，并给出可执行的下一步决策建议。

### 4.3 Git 版本保存规范
- **提交**：代码、配置、`run.sh`、`tests/`、`EXPERIMENT_DESIGN.md`、`ANALYSIS.md`、`REPORT.md`、`results_aggregate.json`、`blind_manifest.json`、`diagnostic_manifest.json`、`unit_tests.log` 与更新后的 `experiments/README.md`（若某些小台账被实验内 `.gitignore` 忽略且 `.gitignore` 已封存，使用 `git add -f` 纳入版本控制，勿改 `.gitignore`）。
- **严禁提交**：`results/` 目录、`results_summary.json`、大型 `.pt`/`.npz` 缓存、`__pycache__/`、临时日志及与本次任务无关的本地未跟踪文件。

---

## 5. 标准 Orca Worker Spec 模板（可直接复用）

发起多 Agent 分工时，使用 `--spec-file` 传入以下三类标准模板（严禁使用 shell heredoc）：

### 模板 A：实现、冒烟与自审 Worker
- **目标**：按 `<EXP>/EXPERIMENT_DESIGN.md` 实现或收尾全部脚本与 `tests/`，在临时目录跑通全套 `pytest` 及合成标签冒烟并将日志写入 `<EXP>/unit_tests.log`；**完成后在内部拉起一个全新干净上下文的子 Agent 逐行独立审核**（核查上游冻结一致性、物理 `ActiveOracle` 零泄露、`BLIND FREEZE`/`verify` 闭环、空边/单类边界并独立复跑 `pytest`），修净全部问题至 0 待修。
- **硬红线**：只读上游资产与历史实验；绝不读取真实 `A`/`H` 标签；绝不运行正式实验；清理临时目录与 `results/`。
- **汇报**：修改文件列表、pytest 通过数与耗时、干净子 Agent 审核发现与修复结果、建议主控终审关注的边界。

### 模板 B：正式运行与独立验证 Worker
- **目标**：检查空闲 GPU（如 `nvidia-smi`），在指定空闲卡与 CPU 核数下运行正式全量流程，记录外部 `BLIND FREEZE <sha256>`，随后执行独立命令 `bash run.sh verify --blind-sha256 <sha256> --jobs 4`。
- **先验健康 + 省 Token 约束**：启动后先观察前几轮（前 1–3 个单元）确认无报错/OOM/NaN 与速度正常，随后切入低频定时检查或后台完成回调，严禁高频 `sleep` / `tail` 盯屏浪费 token。
- **汇报**：命令退出码、总墙钟耗时、`BLIND FREEZE` 摘要、`INDEPENDENT VERIFY` 原样输出及五大产物的绝对路径与非空确认。
