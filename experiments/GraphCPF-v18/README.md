# GraphCPF V18

**已完成 · 独立 Tier-1 前审 `PASS` · 6/6 独立逐字节复算 `rescored=True`（开发探索 · 明确负结果归档）。** 六个划分在历史版本中参与过开发观察，本结果不构成独立确认集上的正式 SOTA 声明，亦严禁跨数据集混算总分或以事后对照项替代主方法 `v18`。

> **快照说明**：执行期通过独立 Tier-1 三审 `PASS`（`ctx_4431c27bb87f`，报告见 [CODEX_TIER1_REVIEW_V18_R3.md](seals/CODEX_TIER1_REVIEW_V18_R3.md)）的 25 文件代码摘要为 `code_sha256=5cb622666c868a61a96069b8f067461710f04da61e53ddbaf1e38e7461138d00`。归档时 `src/`、`configs/`、`datasets/`、`tests/`、`docs/` 与 `run_graphcpf_v18.sh` 均与受审执行快照逐字节一致；本 `README.md` 于运行结束后补充实验结论并随 `reports/`、`logs/`、`seals/` 一并归档（若重新执行正式运行须基于当前树重新计算快照摘要）。

[预注册设计](docs/GraphCPF_V18_Design_CN.md) · [独立实验分析与 72 方向全表](reports/ANALYSIS.md) · [Tier-1 三审 PASS 报告](seals/CODEX_TIER1_REVIEW_V18_R3.md) · [共同配置](configs/plan.json) · [Mutagenicity 计划](datasets/Mutagenicity/plan.json) · [NCI1 计划](datasets/NCI1/plan.json) · [PROTEINS 计划](datasets/PROTEINS/plan.json)

## 核心结果摘要（6/6 `INDEPENDENT VERIFY rescored=True`）

| 单元（DisRFM 表号） | 档位 | `v18` 主方法 ACC | `anchor` 冻结基准 | `v18 - anchor` | `DisRFM-H` | `ΔH` (`v18 - H`) | `wins_H` | `v18` AUROC | `v18` `evidence_ACC` | 独立复算收据 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Mutagenicity Edge (T22) | `main` | **73.57%** | 74.31% | `-0.74` | 74.32% | `-0.75` | 6/12 | 81.96% | 75.04% | [run.log](logs/v18_mutagenicity_main_r1/run.log) (`rescored=True`) |
| Mutagenicity Node (T21) | `main` | **73.90%** | 74.34% | `-0.44` | 74.73% | `-0.83` | 6/12 | 82.32% | 75.26% | [run.log](logs/v18_mutagenicity_main_r1/run.log) (`rescored=True`) |
| NCI1 Edge (T20) | `main` | **67.10%** | 67.10% | `-0.01` | 69.70% | `-2.60` | 5/12 | 75.03% | 71.41% | [run.log](logs/v18_nci1_main_r1/run.log) (`rescored=True`) |
| NCI1 Node (T19) | `main` | **69.98%** | 69.95% | `+0.03` | 70.49% | `-0.51` | 4/12 | 76.49% | 72.93% | [run.log](logs/v18_nci1_main_r1/run.log) (`rescored=True`) |
| PROTEINS Edge (T18) | `full` | **64.95%** | 65.13% | `-0.18` | 75.38% | `-10.43` | 3/12 | 64.94% | 61.87% | [run.log](logs/v18_proteins_full_r1/run.log) (`rescored=True`) |
| PROTEINS Node (T17) | `full` | **53.69%** | 53.54% | `+0.15` | 75.68% | `-21.99` | 0/12 | 65.05% | 60.17% | [run.log](logs/v18_proteins_full_r1/run.log) (`rescored=True`) |

**主要诊断结论**（详见 [ANALYSIS.md](reports/ANALYSIS.md)）：
1. 锁定主方法 `v18` 在 6 个单元中均未超过 DisRFM-H，且在 4/6 单元弱于自身冻结基准 `anchor`，未超过目标打乱对照 `shuffle_T` 与无目标对照 `source_map`。
2. 全部 6 单元一致优于 `v18` 的唯一消融是 `no_partial`（取消半折内对 `b` 的线性剔除，平均 `+0.56 pp`，NCI1 Node 达 `70.56%`），表明半折线性剔除剥离了有效判别方向。
3. PROTEINS 掉点主要由两因素叠加：跨尺寸先验翻转导致线性矩先验估计 `π̂` 外推反号（Node 去先验偏置前 `evidence_ACC=60.17%` → 加偏置后 `53.69%`，多个方向输出 0%/100% 极端预测），叠加统一底层表示在 PROTEINS 上排序上限偏低（`AUROC ≈ 65%`）。停止沿本路线扩参。

## 复现入口

在远端仓库根目录使用下列命令。脚本默认使用 gda 环境和独立 DEPS 目录，均可显式指定。预检使用一次性运行 ID。正式运行需另取新 ID 并匹配相同快照、范围和独立批准。

```bash
entry=experiments/GraphCPF-v18/run_graphcpf_v18.sh
export REPO="$PWD" DATA=/root/autodl-tmp/datasets OUT=/root/autodl-tmp/graphcpf-v18
export PROFILE=main SCOPE=all SHIFT=both GPU=0,1
bash "$entry" plan
bash "$entry" check
bash "$entry" smoke
RUN_ID=v18_fresh_preflight bash "$entry" preflight
```

`plan` 打印每单元去重拟合预算和完整网格。`check` 和 `smoke` 复用同一个合成测试文件。预检核对固定的无标签输入和分区，实测拒读类别，并在所选物理卡上用合成张量核验 CUDA 和库加载。独立的 `code_sha256` 绑定 Linux 文件清单。`snapshot_sha256` 进一步绑定解释器、依赖源码与动态库、网格和范围。`data_index_sha256` 绑定当前范围的原始无标签文件与分区字节。所有清单用键排序的紧凑 UTF-8 JSON 和一个末尾 LF 计算摘要，收据在 `OUT/<RUN_ID>.receipts/`。

正式入口限 `all` 或 `run`、`score`、`verify` 分步执行。主控应独立保管仓库外 `APPROVAL_JSON`（本次归档的三路批准记录副本见 `seals/*.approval.json`），按仓库模板记录独立会话、逐项复核依据、授权、范围与动作。运行用户必须无法改写或替换凭证。本次三路正式运行均以无特权用户 `v18runner`（`uid=10001`，`CapEff=0`）配合 `root:root 0444` 的 `/etc/graphcpf-v18/<RUN_ID>/{approval.json,grant.json}` 执行。分步评分及复算还要提供原始 `BLIND_SHA256`。全部单元冻结后才能评分。复算要求重新核验收据、从冻结预测重新计分并逐字节匹配三张 CSV。

## 实现约定

- 原始拆分仅核验顺序、端点、图号和划分，保留逐域原始字段。每个源折和全源学生各自建立首次出现词表。缺失边类型以同一个占位类别表示，未知类型的嵌入为零。连续属性 IQR 为零时分母取 1。核字典不截断，目标未命中词元不计数。
- 每条简单无向边只求一次删边替代路径，最多五跳，计入两个端点。三层消息传递、全部训练预算与正则全程固定。首层嵌入行数仅依赖本次源训练词表。输入与激活参数量、种子、拟合和诊断由分角色收据及盲预测记录。
- 学生无截距分类向量从零初始化。普通辅助对照用另一半源图拟合映射，在目标图重建核坐标。探针使用更新后的 32 维完整学生输出。相同种子配对分半，使用同一基准先验。每个方向的五种子先取均值，再等权汇总全部十二向。
- 各角色为独立的 Linux 进程。Landlock 限制每个角色可读写的文件，显式探测拒读。源训练和盲适配只接收本任务所需的摘要。Landlock 对已打开描述符和旧 ABI 的限制仍适用，不能替代外部凭证保管及源码审查。

## 部署边界与复核范围

### 隔离顺序

受信启动器只接受统一 Bash 入口。调度器在安装自己的 Landlock 前启动无预加载的 Python forkserver。它只创建新的角色进程、传递 IPC 管道和进程控制信息，不负责读取任务数据或批准。它与调度器同属受信计算基，必须由独立运行身份控制。子进程检查描述符，拒绝继承普通文件和目录，重定向的标准文件会被替换为 /dev/null。

正式子进程先核对派发与授权，所有隔离进程在单线程状态下安装 Landlock 和 seccomp 后才读取相应任务数据。GPU 角色也在安装后才导入 torch 并初始化 CUDA。驱动 595 需要用当前进程的 `/proc/self/task/<tid>/comm` 命名新线程。物理卡只放行所选 UUID 对应的设备、nvidiactl、UVM 和空设备。本机 ABI 1 下，seccomp 拒绝 `truncate`、`ftruncate`、`creat`、`openat2`、`io_uring_setup` 及列出的元数据修改系统调用；`open` 和 `openat` 的访问模式 0、3 搭配 `O_TRUNC` 时一律拒绝。

### 独立保管与诊断

- 固定信任根为 `/etc/graphcpf-v18`，运行者须无 `CAP_SYS_ADMIN`。每个新 ID 的 `APPROVAL_JSON` 固定为 `<RUN_ID>/approval.json` 并配同目录 `grant.json`（均 `root:root 0444`），核验作者、复核者与执行方三方身份分离。
- 每次拟合按单元、角色、源或方向、种子及折或方法命名；核统计直接取每次查询实际矩阵的行数与非零项数；`map_source` 与 `consumed_views` 记录实际执行分支；脚本固定 `PYTHONPYCACHEPREFIX=/dev/null/graphcpf-v18` 并在各角色关键时点校验实载模块与原生库摘要。
