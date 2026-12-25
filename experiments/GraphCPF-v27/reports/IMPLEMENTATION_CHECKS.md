# V27 实现与运行核验

[主预注册](../docs/EXPERIMENT_DESIGN.md) · [执行定义](../docs/METHOD_CONTRACT.md) · [搜索与成本](../docs/SEARCH.md)

## 运行边界

本轮只在同一台双 RTX 4080 SUPER 上执行。未使用单卡服务器或本地训练。按[项目 SOP](../../../docs/experiment_sop.md)独立复核、外部批准和全局封存，六项均为开发探索。版本内单元状态 `ready` 表示具备预检入口，实际运行状态另见[台账](SUMMARY.md)。

| 环节 | 实现或证据 |
|---|---|
| 输入划分与权限 | [TU 读取与 Landlock](../src/v27_tu.py) · [快照与批准](../src/v27_protocol.py) |
| 训练与部署 | [GIN、WL、核岭与仿射合并](../src/v27_source.py) · [源模拟与目标进程](../src/v27_jobs.py) |
| 风险学习与动作 | [系数、消融与网格](../src/v27_risk.py) · [排序与前缀求和](../src/v27_scan.py) |
| 证据 | [紧凑封存](../src/v27_score.py) · [配对评分与搜索报告](../src/v27_metrics.py) |
| 运行控制 | [分阶段入口](../scripts/pipeline.sh) · [独立进程和联合封存](../src/v27_pipeline.py) · [合成测试](../tests/) |

## 复核记录

首版 rc01 因协调进程为校验摘要而打开私有类别分片被判 HOLD，未用于真实生产。rc02 将汇合限定在只读收据，Landlock 拒读原始类别及所有分片。试运行生成的私有模式缓存只由同源后续训练读取。独立评分者在封存后按原索引重构类别摘要。新增旧证、越权、错误来源、类别漂移和元数据拒读回归测试。

- 独立 Tier-1 复核者 `/root/tier1_v27` 对 rc02 给出 PASS。Linux 快照 `74e692907783b7acaa95e1dd550a87167e0153378329c949852abec88ee28b11`，输入登记摘要 `8a1bb6ddae2e3bc9b4116f0bf28de0869b663a8017c31a97b5cb0ba360a0c092`。快照覆盖 32 项，已比对 Linux 与本地文件。复核原始凭证由主控保存在仓库外。
- Python 3.11.5，PyTorch 2.8.0+cu128，NumPy 2.4.6，SciPy 1.17.1。CPU 数值库单线程。六项无标签预检通过。
- 34 项远端合成测试通过。包含双进程全键评分对照、GPU 确定性以及非当前域无关性。Landlock ABI 1 受限 GPU 的两个合成日程实现重复归档一致。另在 160 张合成图上验证分片、摘要汇合、试运行接续、同源私有缓存和三个目标盲适配。该小样本检查不代表真实联合复算完成。
- 上述测试日志的 SHA-256 依次为 `17cd78ca6717d41c495f84303f8c18732503915ba23acff08a785154ab7420da`、`a91c66b4985a592f2c5834b8434b86c8576738f686f4d2a37b418134f0ba6d39`、`65caa7bf730d5ba64c229199309c02120918ecfd4371f0ad25601d0b2f61d342`。

## 运行交接

首批来自 Mutagenicity Node 和 PROTEINS Edge 的源 0。两个源的首个日程耗时分别为 151.54 秒和 139.08 秒，六个目标盲块全部成功，试运行退出码 0。试运行只贡献两个神经日程，目标阶段也只覆盖对应的源配置与网格。初次发起全量阶段遗漏 `--pilot-pin` 参数，程序在启动任何新增训练前拒绝执行。核验原始 pilot 摘要后，另建日志重启，未覆盖失败记录。全量训练使用每张卡 12 个单线程进程。此后完成六项联合盲封，独立评分和复算全部通过。放行凭证的首次序列化错误、保留记录和最终摘要见[复算与成本](EVIDENCE.md)。

## 复现顺序

从 Git 重建时，先按[历史快照导出说明](REBUILD.md)准备独立副本，核对共享基准表的换行和摘要。

只在审定远端的干净目录执行，所有数据、收据和缓存放在远端数据盘。首先运行 `bash scripts/pipeline.sh snapshot`、`bash scripts/pipeline.sh preflight`，核准输入与版本。合成测试在方法目录用 gda 的 Python，设置 `PYTHONPATH=src`、`V27_TEST_CUDA=1`、`V27_TEST_FULL_SCORE=1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、单线程环境和空闲卡后执行 `python -B -m unittest discover -s tests -p 'test_v27*.py' -v`。另用单独干净进程执行 `python -B tests/test_v27_pipeline.py gpu <空闲卡序号>`。

真实运行必须使用新快照和授权范围相符的独立批准记录。主控从仓库外提供 V27_ROOT、V27_SESSION、V27_APPROVAL 及其 _SHA256。统一入口为 `bash scripts/pipeline.sh`，以下各阶段都要传审核快照 `--snapshot`。

1. `pilot` 在两卡各一个进程，完成指定两源的默认神经日程、九个核与投影配置及三个目标的全键盲适配。核对原始收据、资源与存储后记录 pilot 摘要。
2. `bulk` 使用原 pilot 摘要和获准并发，执行其余全部源日程与盲块。源训练完成后再运行目标选择。不得用已有失败目录覆盖执行。
3. `freeze` 核验两个阶段的原摘要和六项键空间，联合封存。逐项 `score` 和新进程 `verify` 还须由主控独立提供绑定联合摘要的 V27_RELEASE 及其 _SHA256。全部逐字节复算成功后再按 SOP 分析。
4. 紧凑记录在独立评分后按 `keys.csv.gz` 的顺序读取。每个 records 文件中的 data 按 lookup 索引恢复指标，columns 给出字段顺序。fallback 的 0、1、2 分别表示选择或直接预测、正常保留原决策、模拟不足。训练阶段不得读取这些结果。
