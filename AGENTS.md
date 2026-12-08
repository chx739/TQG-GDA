# GraphCPF 项目约定

`docs/` 存放方法、实验 SOP 与社区基准，`data/` 存放固定域索引，`experiments/` 维护实验台账与标准模板（`experiments/_template/`）。每个实验目录视为独立微型深度学习仓库，**新建实验必须基于 `experiments/_template/` 创建**，严格遵循以下目录分工：

- `README.md`：实验入口说明、核心结论摘要、复现命令与目录索引。
- `docs/`：`EXPERIMENT_DESIGN.md`（必备）与 `IDEA.md`（有独立研究构想时提供）。
- `src/`：所有 Python 核心代码（模型、算法、数据、训练、评分、隔离）。
- `scripts/`：Shell 运行入口脚本（如 `run.sh`）。
- `configs/`：实验配置与无标签资产锚点（如 `plan.json`）。
- `tests/`：合成数据与隔离回归测试。
- `logs/`：带明细的单元测试日志（`pytest -v` 生成 `unit_tests.log`）与正式运行里程碑日志（`run.log`，含环境头、阶段耗时与封存/复算输出，禁止进度条或逐 batch 刷屏）。
- `reports/`：追踪入库的报告与封存摘要（`ANALYSIS.md`、`REPORT.md`、`blind_manifest.json`、`diagnostic_manifest.json`、`results_aggregate.json` 及只读对照归档）。
- `results/`：`.gitignore` 忽略的大体积中间产物（检查点、源标签分片、预测张量等）。

首个实验 GraphCPF-v1 以 [GraphCPF v1 设计](docs/GraphCPF_v1_Design_CN_Condensed.md) 为依据。

- 主社区标尺为 DisRFM。TU 报 Accuracy %，OGB 报 ROC-AUC %，四域必须报告全部 12 个有向任务及等权方向宏均值。[DisRFM 基准](docs/disrfm_baseline.md)
- 严格按五阶段 SOP 分离主控设计与终审、实现及独立复核、正式运行、Codex 独立分析。未获用户审核通过前仅运行合成测试和无标签资产检查。[实验 SOP](docs/experiment_sop.md)
- 正式运行执行操作系统级 Linux Landlock 白名单。盲协调进程无法读取原始图标签与全部源标签分片，源训练及盲适配进程仅有本源分片权限。先发布 `BLIND FREEZE <sha256>`，再独立评分，并由 `verify --blind-sha256 <sha256>` 重新评分，确认 `rescored=True`。
- GPU 作业前执行 `nvidia-smi` 并只用空闲卡。CPU 并行任务使用单线程 BLAS。长期运行使用事件唤醒或低频定时健康检查，禁止高频轮询。
- 单个实验的 `reports/ANALYSIS.md` 由 Codex 独立撰写。依据全轴审计客观陈述发现、失败、退化和局限，按社区口径对照，避免夸大。
- 保护已封存文件，只提交代码、配置、设计、测试日志与小体积台账。严禁提交 `results/`、源标签分片、检查点及大型二进制缓存。
