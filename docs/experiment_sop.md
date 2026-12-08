# GraphCPF 科研实验标准操作规程

所有新增实验采用以下五阶段。主控复用研究上下文，实现会话可在同一实验的返工中复用。独立复核使用全新上下文，运行会话可跨实验复用。

| 阶段 | 负责人 | 工作与准出条件 |
|---|---|---|
| 1. 环境与资产盘点 | 主控 | 核查 Python、PyTorch、PyG、Linux Landlock、空闲 GPU、固定划分与无标签资产 SHA-256。记录环境和资产锚点。 |
| 2. Idea 与预注册 | 主控 | 从 `experiments/_template/` 初始化实验目录，记录研究问题、对照、指标、预算、失败判据和调参边界。在 `docs/` 落盘 `IDEA.md`（适用时）与 `EXPERIMENT_DESIGN.md`，并在根目录维护 `README.md`。 |
| 3. 实现、冒烟与复核 | 实现会话和独立审核会话 | 按标准目录分工实现核心代码（`src/`）、运行入口（`scripts/`）、配置（`configs/`）与测试（`tests/`）。在临时目录用合成标签跑单测和双阶段闭环，以 `pytest -v` 保存明细日志到 `logs/unit_tests.log`。独立审核会话复读实现、复跑测试并核验隔离、资产和数值边界。修复审核发现，清理实验目录中的 `results/`，提交主控审核。 |
| 4. 正式运行与独立验证 | 运行会话 | 用户审核通过后，按预注册设计运行全方向和种子，并将环境头、阶段耗时与关键里程碑输出（`SOURCE READY`、`BLIND FREEZE`、`SCORED`、`INDEPENDENT VERIFY`）记录到 `logs/run.log`（禁止进度条或逐 batch 刷屏）。外部记录盲摘要，独立评分和复算，核对 `INDEPENDENT VERIFY ... rescored=True` 与 `reports/` 产物完整性。 |
| 5. 独立分析与终审 | Codex 和主控 | Codex 依据完整原始台账撰写单实验 `reports/ANALYSIS.md`。主控复核数字、边界、失败项、目录合规性与 `README.md`，更新 `experiments/README.md` 台账，审定 Git 里程碑。 |

## 操作系统隔离与双阶段封存

1. 按图 ID 隔离源域训练与目标域。如预注册方案使用源验证集，按图 ID 隔离源训练、源验证与目标域。GraphCPF v1 的目标无标签特征可传导使用，目标标签预算为零。实现和审核只读无标签资产及合成标签。正式源分片在独立的 `prepare-source` 进程中按固定域索引逐位置读取已授权记录，并以 `0600` 保存。
2. Linux Landlock 文件读取白名单在盲计算前生效。盲协调进程拒绝原始图标签与所有源分片。每个源训练或盲适配进程拒绝原始图标签与其他源分片，仅能访问本源分片。所有受保护进程实际检查拒绝结果，防护不可用即退出。各源检查点完成后才构建对应目标图用于适配。
3. **盲封存**。代码、配置、全部预注册无标签资产、源检查点和单元盲载荷进入 `blind_manifest.json`。协调进程输出 `BLIND FREEZE <sha256>` 后由运行会话在实验目录外记录摘要。禁止修改任何被封存文件。
4. **评分与复算**。独立 `score --blind-sha256 <sha256>` 先核验外部摘要和全部封存对象，再按单元打开获准的目标标签。独立 `verify --blind-sha256 <sha256>` 重做完整核验、从头评分并逐字节比对评分产物，以 `rescored=True` 为准出条件。
5. 跨数据集或主干的外部泛化实验固定已定型算法与 SHA-256，遵循预注册超参及选模规则。看到结果后禁止调整门槛、挑选指标或改变主报告口径。

## 硬件与任务调度

- GPU 训练和 CUDA 测试前执行 `nvidia-smi`，用 `CUDA_VISIBLE_DEVICES` 选择空闲卡。CPU 并行任务设置 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`。
- pytest 使用临时夹具目录，并通过 `-p no:cacheprovider` 避免仓库缓存。测试退出后清理临时目录。真实目标标签及正式实验输出不得用于冒烟。
- 主控派发 Orca Worker 后等待事件唤醒。仅对可能卡死的长阶段设置一次低频定时提醒。运行会话先观察前 1–3 个单元或前数个 epoch 的 OOM、NaN、报错和速度，随后使用完成事件或每 5–10 分钟的健康检查。禁止高频轮询或反复读取 Worker 终端。
- 实现派发说明包含设计路径、合成测试和 Landlock 边界、修改文件清单、精确 pytest 结果及待审项。正式运行派发说明包含设备限制、外部盲摘要、独立复算命令、退出码、墙钟耗时和产物路径。

## 实验目录规范与 Git 归档

- **模板优先**：每个新实验必须从 `experiments/_template/` 复制初始化，保持 `README.md`、`docs/`、`src/`、`scripts/`、`configs/`、`tests/`、`logs/`、`reports/`、`results/` 标准深度学习仓库布局；模型代码与运行脚本严格分离，追踪入库的报告/清单入 `reports/`，大体积产物入 `results/`（`.gitignore` 忽略）。
- 正式产物位于 `reports/`，包括 `blind_manifest.json`、`diagnostic_manifest.json`、`results_aggregate.json`、自动生成的 `REPORT.md` 与 Codex 独立撰写的 `ANALYSIS.md`，并保留 `docs/` 设计、`logs/unit_tests.log`（`pytest -v` 明细）、`logs/run.log`（正式运行里程碑与耗时）及 `scripts/` 实验入口。
- 审计覆盖所有适用的数据集、方向、种子、主干、预算、方法、诊断划分与规模分层。GraphCPF 实验按预注册方案核查源模型对照、局部组合与遮蔽恢复的消融、退化回退、胜平负、源检查点聚类区间与种子稳定性。结论明确失败、局限与未证实的机制，按社区基准说明协议差异。[DisRFM 基准](disrfm_baseline.md)
- Git 只归档代码、配置、设计、测试日志与小体积台账。严禁提交 `results/`、源标签分片、检查点、大型缓存、临时日志或无关未跟踪文件。已封存的代码、配置、清单和 `.gitignore` 保持原始内容。
