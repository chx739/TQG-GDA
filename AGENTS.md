# SCDA 项目约定

`docs/` 存放方法、实验 SOP 与社区基准，`data/` 存放固定域索引，`experiments/` 维护实验台账。首个实验为 SCDA S1（`experiments/SCDA-v1/`），代码、配置、入口及测试均在实验目录内。每个实验目录必备 `EXPERIMENT_DESIGN.md`，有独立研究构想时同时提供 `IDEA.md`。

- 主社区标尺为 DisRFM。TU 报 Accuracy %，OGB 报 ROC-AUC %，四域必须报告全部 12 个有向任务及等权方向宏均值。[DisRFM 基准](docs/disrfm_baseline.md)
- 严格按五阶段 SOP 分离主控设计与终审、实现及独立复核、正式运行、Codex 独立分析。未获用户审核通过前仅运行合成测试和无标签资产检查。[实验 SOP](docs/experiment_sop.md)
- 正式运行执行操作系统级 Linux Landlock 白名单。盲协调进程无法读取原始图标签与全部源标签分片，源训练及盲适配进程仅有本源分片权限。先发布 `BLIND FREEZE <sha256>`，再独立评分，并由 `verify --blind-sha256 <sha256>` 重新评分，确认 `rescored=True`。
- GPU 作业前执行 `nvidia-smi` 并只用空闲卡。CPU 并行任务使用单线程 BLAS。长期运行使用事件唤醒或低频定时健康检查，禁止高频轮询。
- 单个实验的 `ANALYSIS.md` 由 Codex 独立撰写。依据全轴审计客观陈述发现、失败、退化和局限，按社区口径对照，避免夸大。
- 保护已封存文件，只提交代码、配置、设计、测试日志与小体积台账。严禁提交 `results/`、源标签分片、检查点及大型二进制缓存。
