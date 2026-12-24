# V24 运行与验证入口

本页面向后续执行会话。[预注册](EXPERIMENT_DESIGN.md)和[协议](PROTOCOL.md)保持设计时原文。登记的 ready 表示有运行入口。正式权限由仓库外的本次批准、用户授权和评分放行共同决定。不得在本机运行下列命令。

## 1. 代码边界

| 入口 | 责任 |
|---|---|
| [v24_design.py](../src/v24_design.py) | Linux 快照、配置及 324 格顺序、别名核对。复用已锁定的 V22.1 TU 解析、Landlock 与凭证检查函数 |
| [v24_gin.py](../src/v24_gin.py) | 本源两折、全源预热、V23 同配方对照、EMA 学生和曲线 |
| [v24_transport.py](../src/v24_transport.py)、[v24_policy.py](../src/v24_policy.py) | 运输求解、源证据、目标策略、提议与融合 |
| [v24_block.py](../src/v24_block.py) | 无目标类别的 479 键、学生与诊断私有块，按帧存储纯数值数组 |
| [v24_roles.py](../src/v24_roles.py)、[v24_pipeline.py](../src/v24_pipeline.py) | 准备、拒读、任务调度、本机恢复、批准检查 |
| [v24_evidence.py](../src/v24_evidence.py) | 实体核验、单元收据、全局封存、逐文件复算 |
| [v24_metrics.py](../src/v24_metrics.py)、[v24_diagnostics.py](../src/v24_diagnostics.py) | 目标评分、教师和学生分解、全格配对、主效应与交互 |
| [v24_archive.py](../src/v24_archive.py) | 全局复算通过后的轻量报告投影，不代替研究分析和发布审批 |

四域索引保留原文件顺序。折表按图号升序排列后抽样，训练和预测仍按各自的原索引顺序。V23 历史入口会将域内图号排序，本轮的 S00/S02/S03/S28 按统一的 V24 输入顺序重跑相同数学配方。只做本轮内部配对，不承诺复现历史每个预测字节。

## 2. 远端合成验证

在远端 Linux 的全新目录中保留仓库相对路径。要求 Python 3.11 及 gda 环境、当前 6 份登记锁定的域索引、V22.1 的 src/v221_role.py、src/v221_approval.py 和 configs/plan.json、仓库公共入口及 DisRFM 表。运行时使用 V22.1 Landlock 白名单，需已有 /root/autodl-tmp/graphcpf-sota-deps。合成测试不使用真实图和类别。下列命令从方法目录启动，日志和临时文件在数据盘，后台用 tmux。

```bash
export PYTHON=/root/miniconda3/envs/gda/bin/python
export TMPDIR=/root/autodl-tmp PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 CUDA_CACHE_DISABLE=1
bash scripts/run.sh check --all
bash scripts/pipeline.sh snapshot
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src "$PYTHON" -B -m unittest discover -s tests -p 'test_v24*.py' -v
```

确认 GPU 0 空闲后可另行运行 GPU 合成检查。第一条做短日程 CUDA 测试。第二条经实际 Landlock 角色，两个合成方向跑 75/25 日程、29 臂和一个网格点，独立生成两套评分表并核对文件。CPU 集成测试另走完整 324 格的短日程。合成检查不产生正式授权或正式评分收据。

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 V24_CUDA_SMOKE=1 PYTHONPATH=src "$PYTHON" -B tests/test_v24_integration.py Integration.test_cuda -v
V24_GPU_ROLES=1 PYTHONPATH=src "$PYTHON" -B tests/test_v24_linux.py -v
```

## 3. 正式阶段接口

统一入口为 `bash scripts/pipeline.sh 阶段`。以下说明接口和前置条件，不提供填好字段的批准模板。正式工作目录为 `V24_ROOT/run_id/划分名`，默认根 /root/autodl-tmp/v24。保留每次 tmux 完整原始输出、资源记录、PID、退出码与原始收据。主控固定阶段产物摘要，生产者不能代填。所有 V24_* 凭证文件都在仓库外的受保护位置，设同名变量指向只读绝对路径，另从主控独立渠道提供变量名追加 _SHA256 的原始摘要。

- **snapshot** 输出 Linux 文件清单、摘要、关键版本和唯一主方法。**preflight --dataset ID** 在拒读真实图类别后校验分区和无标签原始 TU 输入。真实预检只在运行授权范围内执行。
- **V24_APPROVAL** 由主控保管。记录 approved 所需的 approval_id、run_id、author_sessions、reviewer_session、runner_session、scorer_session、coordinator_signoff、review_evidence（含文件行号）、synthetic_tests、user_run_auth、authorized、verdict、allowed_actions、datasets、snapshot、primary_key 和 versions，另含 hosts（划分到实际 hostname 的映射）、freeze_host、hardware（models、min_mib、max_workers_per_gpu）。V24_SESSION 标识获准的当前执行会话。生产与冻结由 runner，score、verify 和 automatic 由独立 scorer 执行。不得把人员身份或静态 GPU 序列号写入代码。
- **pilot --dataset ID --gpu-index 0** 在全新单元目录完成输入准备、首源首种子和首方向的实算。检查耗时、任务台账、峰值内存、磁盘和硬件后，主控保管 PILOT 的原始摘要。**blind --dataset ID --pilot-sha256 摘要 --gpu-index 0,1 --workers W** 校验并复用首个完整结果，完成余项。卡号可以只给一个，W 为每卡并发。不得在同卡另起竞争队列。独立无类别进程重开全部文件验算摘要、键、顺序和融合恒等式后才能生成 unit.json。
- **分机边界** 按完整划分分配主机。同一划分可用多卡并行处理各源和各方向。此入口不导入异机源检查点，源私有模型与诊断、逐图文件留原机。主控只收集六个 unit.json 的副本，在独立目录各命名为 ID.json，V24_SEALS 指向该目录。核对生产主机、快照、权限、试跑摘要、原始单元摘要与身份。
- **freeze** 在 freeze_host 运行，不带 dataset。V24_ORIGINALS 含 run_id、approval_sha256 和 units（六个 ID 到原始 unit.json 摘要的映射）。六项和 172,440 键全部一致才生成 global.json 并打印 BLIND FREEZE。分发同一份公开收据与封存摘要，禁止跨机传输类别及其衍生缓存。
- **score --dataset ID** 和 **verify --dataset ID** 分别启动。另需 V24_RELEASE，含 run_id、approval_sha256、snapshot、coordinator_signoff、global_freeze 和 score_authorized。每个单元在原生产主机上先拒读类别重验本地冻结数据，再由独立进程打开类别。第二次从原始冻结输入重算，首遍结果不挂载给计算进程。逐文件比较成功后生成 verify.json 与 INDEPENDENT VERIFY 里程碑。
- **归档** 必须先核齐六个 verify.json。额外的 V24_VERIFIED 记录 freeze 和 units（六个 ID 到原始 verify.json 的摘要映射）。公共入口的 formal 调用 automatic，仅执行已验收结果的归档交接。公共 review 文件按划分含 snapshot、独占且全新的 digest_dir，后续公共 verify 还需 blind_sha256。归档 run.log 为里程碑摘要。每表的原机相对位置、行数、大小和摘要列入 verified_tables.json。只有轻量白名单表进入报告目录。研究者仍需完成 ANALYSIS.md、后审、全局台账和 Git 授权。

## 4. 失败与恢复

发现算法、权限、完整性或科学问题立即暂停，不得当作资源异常恢复。仅限已核实的中断、失联或 OOM 等工程故障，且原机、快照、输入、角色和批准保持一致。旧目录和失败成本留存。主控逐项核实可复用的完整任务，签发只读 V24_RETRY，含原 binding、previous 与 destination 两个绝对单元路径、reason、receipts（已完成任务的收据文件名到原始摘要的映射）。方向必须包含其完整源拟合。新 pilot、blind 都使用新的 --root 和同一个 --retry-from 旧根。重新准备输入、复核任务身份与摘要，只在同机新目录复制已完成的单个拟合或方向块，其余从任务起点重算。重新保管新 pilot 的原始摘要。已生成 unit.json 的单元不能使用此恢复入口。去重费用按原物理拟合与所有额外失败尝试分列。
