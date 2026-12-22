# V22.1 运行证据、成本与复现边界

[主实验](ANALYSIS.md) · [选轮](PROTEINS_EPOCH.md) · [全量搜索](HYPERPARAM_SEARCH.md) · [联合摘要与完整 SHA-256](SUMMARY.md) · [联合归档元数据](merge_summary.json)

## 实际运行

本轮采用两台 Linux 主机，三张 RTX 4080 SUPER。两项已在运行的 4 进程任务沿用原封存，其余四项每卡 12 进程。共同的科学实现和两端独立收尾分别经过审查。单机流程说明只适用于父版本。实际跨机步骤以 [R2 SOP](../closeout/SOP.md) 为准。

| 划分 | 主机 | 进程/卡 | 核心向量 | 网格向量 | 原始摘要 | 双收据 | 成本 | 摘要日志 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | single | 12 | 600 | 555,840 | [索引](Mutagenicity_node/evidence.json) | [已复算](Mutagenicity_node/blind_manifest.json) | [明细](Mutagenicity_node/budget.json) | [日志](Mutagenicity_node/run.log) |
| Mutagenicity Edge | single | 12 | 600 | 555,840 | [索引](Mutagenicity_edge/evidence.json) | [已复算](Mutagenicity_edge/blind_manifest.json) | [明细](Mutagenicity_edge/budget.json) | [日志](Mutagenicity_edge/run.log) |
| NCI1 Node | dual | 12 | 600 | 555,840 | [索引](NCI1_node/evidence.json) | [已复算](NCI1_node/blind_manifest.json) | [明细](NCI1_node/budget.json) | [日志](NCI1_node/run.log) |
| NCI1 Edge | dual | 4 | 600 | 555,840 | [索引](NCI1_edge/evidence.json) | [已复算](NCI1_edge/blind_manifest.json) | [明细](NCI1_edge/budget.json) | [日志](NCI1_edge/run.log) |
| PROTEINS Node | dual | 4 | 720 | 555,840 | [索引](PROTEINS_node/evidence.json) | [已复算](PROTEINS_node/blind_manifest.json) | [明细](PROTEINS_node/budget.json) | [日志](PROTEINS_node/run.log) |
| PROTEINS Edge | dual | 12 | 720 | 555,840 | [索引](PROTEINS_edge/evidence.json) | [已复算](PROTEINS_edge/blind_manifest.json) | [明细](PROTEINS_edge/budget.json) | [日志](PROTEINS_edge/run.log) |

- single 运行号为 `v221-mut-20261222-3gpu-01`，dual 为 `v221-full-20261222-1542`。原批准、试运行、就绪和单元封存摘要分别在各自 evidence.json 中。
- [初审 HOLD](../logs/prereview-599c9804/TIER1_REVIEW.md) 涉及导出粒度、归档验证和成本记录。修订后 [父实现复审 PASS](../logs/prereview-88138cfa/TIER1_REVIEW_R1.md)，[单卡生产范围](../logs/prereview-88138cfa/PRODUCER_SCOPE_REVIEW.md) 和 [跨机 R2 独立复审](../logs/prereview-88138cfa/TIER1_FEDERATION_R2_REVIEW.md) 分开记录。原审批记录留在主控保管位置。
- [父实现 56 个文件的快照](../logs/prereview-88138cfa/after.json) 为 `88138cfa79756c424273af880d74c2f9508fe31e3e37925e277461fe815f8dc2`。R2 唯一附加执行文件 [closeout.py](../closeout/closeout.py) 的 SHA-256 为 `5662d24890d70662e69bcba74014ee5dadfa7bf2763856b4456d53390cd3549d`。
- [合成回归](../logs/prereview-88138cfa/check-summary.log)、[CUDA 源模型测试](../logs/prereview-88138cfa/cuda-source.log)、[隔离预检](../logs/prereview-88138cfa/preflight.log) 与 R2 复核记录分阶段保留。CPU 父套件 37 项通过，另有 1 项需要显式启用 CUDA。

## K=0 和复算链

1. 源训练只读本源训练图及其类别。折内特征变换仅拟合该折训练集。盲适配额外接触单一目标域的无标签输入。Landlock 做基础拒读。源模型、H 缓存、类别及逐图预测留在原机。
2. 两端分别检查生产者收据，冻结本机单元。控制端绑定两个独立摘要，联合冻结 6 个单元、12 个家族。创建本机封存目录时曾发生重复请求，独占创建拒绝后到者，保留先创建并验过的结果。
3. 联合冻结后单独放行评分，原机评分与新进程复算读取同一冻结证据，逐字节验证结果。两端均为 `INDEPENDENT VERIFY rescored=True`。控制端核对双方复算报告后按同一配置顺序汇合，两个原机分析归档与联合归档各有独立摘要。
4. 本仓库保留复算后的聚合表和原文件摘要。本次扩展报告使用已验证的原机统计。数字化配置 ID、选列和汇总改变了展示文件的字节，原始收据中的文件摘要对应原机文件。仓库内的 [SHA256SUMS](SHA256SUMS) 单独覆盖报告副本。

**状态说明。** 预注册的 planned、ready 和方法稿中“尚未训练”等文字保留签核时状态。跨机证据采用两端独立归档与联合摘要。单机工具识别的 reports/ID/archive.json 需要同一主机绑定，本轮没有创建此类记录。通用入口列出的 ready 仅反映旧注册状态。请以 R2 双收据和联合摘要判断完成情况。

## 去重拟合与可比性

| 划分 | 全源/折内拟合 | 存盘权重 | 方向求解 | 方向复用 | 组求解 | 单图求解 | 特征批次 | 预测批次 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 320/80 | 960 | 69360 | 484080 | 346130 | 65055 | 417600 | 8143914 |
| Mutagenicity Edge | 320/80 | 960 | 69360 | 484080 | 346110 | 65055 | 417600 | 8155702 |
| NCI1 Node | 320/80 | 960 | 69360 | 484080 | 346090 | 61650 | 403200 | 7936097 |
| NCI1 Edge | 320/80 | 960 | 69360 | 484080 | 345990 | 61650 | 403200 | 7471754 |
| PROTEINS Node | 320/80 | 1080 | 69414 | 484086 | 346277 | 16695 | 116820 | 2186318 |
| PROTEINS Edge | 320/80 | 1080 | 69417 | 484083 | 346051 | 16695 | 116910 | 2165041 |

全源 1,920 条、折内 480 条，共 2,400 次从零拟合，均训练到 90 轮。网格共有 5,760 个全源检查点，PROTEINS 每划分默认轨迹多存 120 个候选检查点。全源拟合与目标方向、适配配置共享，不按逻辑向量数重复计费。上表求解和前向为家族阶段计数，含机制与选轮，H 每划分另有 20 次源内拟合，详见各自 budget.json 的 H 项。不可拿含全部干预的实测总量与纯网格理论上界直接比较。

| 划分 | 全源参数累计 | 活跃累计 | 折内参数累计 | 活跃累计 | 作业秒数合计 | 流计时合计 ms | 峰值字节 | 磁盘字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 32748800 | 32707840 | 8183744 | 8173504 | 66383.1 | 66186655 | 159860224 | 910497285 |
| Mutagenicity Edge | 32748800 | 32707840 | 8184000 | 8173760 | 65968.4 | 65775700 | 161137152 | 907760205 |
| NCI1 Node | 33178880 | 33137920 | 8279232 | 8268992 | 58594.8 | 58418966 | 146231808 | 924665333 |
| NCI1 Edge | 33178880 | 33137920 | 8277824 | 8267584 | 46436.4 | 46287426 | 145816576 | 909309131 |
| PROTEINS Node | 32359680 | 32318720 | 8089920 | 8079680 | 17614.3 | 17463857 | 254243840 | 844772079 |
| PROTEINS Edge | 32359680 | 32318720 | 8089920 | 8079680 | 20859.0 | 20666149 | 255593984 | 847653655 |

三层 GIN 的单模型规模约 10 万参数。训练总量计入所有重复拟合。源词表长度随训练图可见类型变化，OOV 的 128 个参数在源拟合时不活跃。六个单元各自 job 阶段均为 82 完成、0 失败、0 未闭合。流计时与作业时间跨进程重叠，不能解释为自然耗时或独占 GPU 小时。首块准备、拟合、方向、写入、封存时间在各 budget.json 的 pilot_seconds 中。

A 与 C 共用单模型及单一输出头。没有预训练、集成及独立校准器，校准专臂不适用。额外计算来自关系测量、求解与重推理。H、E 分别移除真实目标估计、破坏对应关系，I/J 固定更新幅度。相同训练预算不意味着相同推理成本。原始完整拟合 ID 台账留在私有运行区，仓库仅保留聚合开销。

## 阅读与重建

- 按 [数据集登记](../datasets/README.md) 核对 24 个公开索引及各 plan 中的图输入摘要。仓库不包含原始 TU 数据、私有类别、检查点、逐图输出或可执行批准凭证。
- [快照](../logs/prereview-88138cfa/after.json) 登记 Python 3.11.5、PyTorch 2.8.0+cu128、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.7.2、joblib 1.5.2 和 threadpoolctl 3.6.0。正式预检、合成测试、运行与复算均安排在远端 Linux。
- 在远端从仓库根进入 `experiments/GraphCPF-v22-1`。下列命令仅示范合成回归与快照核对。真实任务需要新运行号、独立批准与相应数据权限。生产角色见 [父流程](../docs/PRODUCTION.md)，双机汇合依次按 R2 执行 freeze、join、独立 release、score、verify、merge、archive 和 check。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHON=/root/miniconda3/envs/gda/bin/python
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B -u closeout/test_closeout.py -v
bash scripts/pipeline.sh snapshot
```

[源曲线说明](PROTEINS_EPOCH.md)列出折平均导出的边界。当前证据证明原冻结预测可独立复算。未在本次报告整理中从干净环境重新训练真实矩阵，也没有未参与开发的确认集。后续确认需另行检验这两项。
