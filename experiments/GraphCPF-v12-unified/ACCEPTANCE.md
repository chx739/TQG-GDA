# GraphCPF V12 统一版实现验收

本页记录阶段 3 的 full 实现验收。基线为 GraphCPF `707d5616efe69b940b98e75377ea87f6291f1bb8`，本版[设计](docs/EXPERIMENT_DESIGN.md)摘要为 `0f9c42d73f545a7662c0385fabda16a1d53ebc39d598453ffe24d92a3f1ab72b`。同批三集为 ready。没有启动正式入口，没有打开真实图类别或边类别内容，也没有使用历史模型、分片、预测或缓存。所有闭环仅验证工程和数值实现。独立复核与主控终审另行记录。

## 审核范围

- 每集执行锁只含本目录的 scripts、src、configs、docs、tests 及本集计划，共 42 个文件。原 V12 设计、原共用计划作为外部摘要约束。核对公共调度器、社区基准、本版设计与计划、公共包装脚本及本集四份索引。各集无类别原始输入分别为 3、3、4 份。导入清单相对原版没有新增外部包。
- 保留逐任务 K=0、四源屏障、分权留族、错域只读供体、非有限拒绝、固定 17 键、34 配对、19 层及困难组、精确计数边界与统计裁决。仅改输入、题库、WL、两套 GIN、训练池化、冻结读出、实验身份、模板和相应用例。报告由独立评分和复算确定，旧版与统一版的配方敏感性由后续分析并列。
- 源主任务、辅助题及额外集成成员均从零训练三层 64 维 GIN，原生头为末层 Mean 加 64→2，冻结后 R1 为 FP64 Mean，独立拟合 LR。目标保持两层 64 维 Mean 和 7 维投影。两端首层用全负嵌入回归自身与邻居的有符号和，逐图验证 Mean 前向与梯度。PROTEINS 连续投影沿用本源标准化。三集均无边嵌入、边类别频率、边标签哈希及 WL 边类型。保留重边与按端点排序的双向拓扑。
- 无类别预检在 Landlock 下核验输入、节点字段、名册、覆盖、无向边数与规模饱和。边类别拒读用私有目录中同名合成文件做内核探针，另测计划中加入未授权字段即拒绝，真实 TU 图加载后无边属性字段。真实图类别只做拒读探针。真实类别文件的定长记录假设、正式全量优化和独立分析后的归档操作留待授权运行阶段验证。

## 复跑命令

从实验目录执行。每组使用新目录。CPU 全收集，CUDA 逐集运行并行等价与闭环，全部测试结束后逐集做微基准。脚本启用 bfn4jet、禁字节码、四项数值库单线程、确定性算法、禁 TF32 和固定 cuBLAS 工作区。

```bash
source scripts/env.sh
export V12_GPUS=0,1,2,3 V12_SHARED_GPUS=1
scratch=$(mktemp -d /home/hxchen/v12-unified-accept.XXXXXXXX)
bash scripts/run.sh check --all
pids=()
for id in Mutagenicity NCI1 PROTEINS; do
  GRAPHCPF_DATASET=$id bash scripts/accept.sh "$scratch/$id-cpu" cpu &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
((rc==0))
for mode in cuda bench; do
  for id in PROTEINS NCI1 Mutagenicity; do
    nvidia-smi
    nvidia-smi --query-gpu=index,pci.bus_id,uuid,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    GRAPHCPF_DATASET=$id bash scripts/accept.sh "$scratch/$id-$mode" "$mode"
  done
done
bash scripts/run.sh check --all
```

## 执行结果

三集分别通过公共 check 和无类别预检。每集 CPU 91 项、CUDA 6 项，合计 291 项，零跳过，退出码均为 0。CPU 和 CUDA 共六次主闭环分别在私有镜像中运行，每域 32 图、四域三种子、12 族、源两轮、目标两步。每次完成一次 SOURCE READY、BLIND FREEZE、独立评分和逐字节复算，公共 check 和 verify 重新打开，均为 `units=36 predictions=612 rescored=True`。CPU 另执行类别取反、留族扰动和篡改负例。日志内预期拒绝堆栈对应负例，PyTorch 首次反向传播可出现 cuBLAS 自动设置主上下文警告。

| 数据集与证据 | 执行锁 SHA-256 | 基准 SHA-256 |
|---|---|---|
| [Mutagenicity](logs/Mutagenicity/acceptance.json) | `e41705cea066e40adbbba7a239e5a10288694ef3e8f7af6504dcb0d3f6e540a2` | `c3e050cf167bf5630b64cb10cb0b41a45bae4523c46f0dc0f43f333efe9fd861` |
| [NCI1](logs/NCI1/acceptance.json) | `70300f10cf0d47d5b32b464726017b6e265fbcd9ee3f32dfc6ea87a1843801d4` | `50855ef8bcace11b724cc0cfb0af1def7ef0a65642d8f09c54daab965dff2bba` |
| [PROTEINS](logs/PROTEINS/acceptance.json) | `106a5e6b8ceffbe1bcb5aa06e6bed16859073a1b00cfafafb3f0e53d3f9e552f` | `3434be2d03d334f5c9897e7d9baa74a10df7effd2d4ed7e89a47ad70b9ba0646` |

各集 logs 目录内，snapshot.json 记录按路径的文件摘要，执行锁按排序、紧凑 UTF-8 JSON 计算。preflight.log、unit_tests.log、cuda_tests.log 和 microbench.log 用 `$scratch` 代替私有临时根。acceptance.json 记录替换前原件摘要、命令、闭环摘要、各档吞吐和额外成本。benchmark.json 为逐字节复制的基准原件。

## 四卡并发与成本

四张 RTX 3090 按物理卡号 0、1、2、3 对应四源。每次上卡前核对 PCI、UUID、显存、利用率和计算进程，仅显式共享开关允许其他负载。调度用当前整卡占用加本作业预算保留至少 20% 显存，逐档按实测单进程峰值和 PyTorch 保留峰值修正预算。采样未覆盖未来瞬时变化，正式任务须重新过门禁。

两阶段各用合成监督与实际图尺寸，每卡 1、2、3、4、6、8 进程，预热 10 步，三个同步窗口各 50 步。36 档均通过整卡显存与逐位检查，各副本的状态、预测及关系输入摘要与同卡同域串行一致。按最慢卡的窗口中位吞吐，在最优值 95% 以上取最低并发。目标仅测 Full 结构，不能外推为跨设备逐位等价。

| 数据集 | 阶段 | 1 | 2 | 3 | 4 | 6 | 8 | 选档 | 各档最高 MiB | 最低余量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mutagenicity | source | 91.061 | 192.858 | 280.334 | 329.683 | 410.432 | 471.286 | 8 | 3732 | 84.81% |
| Mutagenicity | target | 6.455 | 12.495 | 18.520 | 23.586 | 31.156 | 35.663 | 8 | 3876 | 84.23% |
| NCI1 | source | 96.472 | 187.122 | 264.091 | 326.547 | 402.665 | 469.440 | 8 | 3732 | 84.81% |
| NCI1 | target | 6.561 | 12.664 | 18.761 | 24.110 | 31.901 | 36.869 | 8 | 3716 | 84.88% |
| PROTEINS | source | 89.241 | 162.313 | 228.700 | 282.157 | 329.485 | 387.005 | 8 | 4052 | 83.51% |
| PROTEINS | target | 18.660 | 37.431 | 54.157 | 66.810 | 84.260 | 92.705 | 8 | 4020 | 83.64% |

吞吐单位为整卡更新每秒。按每源上限 219 个源模型、200 轮、每轮图数除以 64 向上取整，目标最多 36 个网络各 100 步。目标取其余三域最慢吞吐。整批用选档，尾部串行，每阶段取最慢卡再相加。常规取窗口中位数，保守取最低吞吐和最大附加开销。基准已计启动、读出、LR、推理、存储。额外成本使用同集 CUDA 合成闭环中准备、题库与静态头、源回放及调度、缓存、留出预测与评估、部署、两供体、组装、封存、评分和复算时间之和，乘最大域图数除以 32。重复公共复验、排队、独立分析时间另计。

| 数据集 | 基准常规秒 | 基准保守秒 | 额外秒 | 合计常规秒 | 合计保守秒 |
|---|---:|---:|---:|---:|---:|
| Mutagenicity | 1933.8 | 1958.8 | 1347.6 | 3281.5 | 3306.4 |
| NCI1 | 1899.6 | 1936.0 | 1274.8 | 3174.4 | 3210.7 |
| PROTEINS | 736.6 | 753.7 | 350.4 | 1087.0 | 1104.1 |

三集顺序运行预计常规 2.095 小时，保守 2.117 小时。线性外推会放大固定开销，真实题数、LR 迭代、进程排队和存储负载仍会变化。该估时用于排程，没有硬时限。正式运行使用独立复核及终审确认的三份锁、各自实测的基准与全新外部收据。
