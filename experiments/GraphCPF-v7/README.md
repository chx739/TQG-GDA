# GraphCPF-v7 · 源监督的目标参照结构比较

**已完成并独立复算。主比较 Q1 观察到退化。** 完整融合的宏 ACC 为 72.56755%，比 C 低 1.19416 pp，配对 95% 区间 [−1.67072, −0.76368]。12 个方向中 4 胜、0 平、8 负。最差方向 M3→M0 下降 4.70480 pp。

[独立分析](reports/ANALYSIS.md) · [评分报告](reports/REPORT.md) · [聚合结果](reports/results_aggregate.json) · [盲清单](reports/blind_manifest.json) · [运行日志](logs/run.log)

- [完整实验设计](docs/EXPERIMENT_DESIGN.md) 覆盖主模型、消融、反事实、统计、预算、权限和验收。
- [V7 方法原稿](docs/GraphCPF_v7_Target_Referenced_Structural_Comparison_CN.md) 保存方法定义与研究动机。
- [V6 封存分析](../GraphCPF-v6/reports/ANALYSIS.md) 和 [实验 SOP](../../docs/experiment_sop.md) 提供历史依据和执行规范。

## 研究问题

在冻结的 D64 几何上，加入当前任务的无标签目标图作为局部结构参照，能否在源监督分类器与固定融合的基础上继续提高目标 ACC？

| 项目 | 预注册约定 |
|---|---|
| 数据与协议 | Mutagenicity Edge Shift，12 方向 × 3 种子，K=0，传导式 |
| 主输出 | `Fuse/Full`，完整 C 与新分支 R 的预测概率等权平均 |
| 机制对照 | Query、Source32、S16Half、TypeRef，另附 Full 与 Source32 换库、差分反号及未匹配偏置诊断 |
| 预算 | 5 臂，36 次共享纯源训练与 72 次双库训练，共 108 次训练。每单元 27 个评分键，合计 972 组预测 |
| 裁决 | 12 方向宏 ACC，2,000 次源检查点聚类配对 bootstrap。依次验证相对 C、Query、源参照及局部比较对照的增量 |
| 性能定位 | 另列 Prior-D 及 DisRFM Table 22 的距离，报告 AUC、NLL、Brier 与 ECE |

## 正式结果

| 模型 | 宏 ACC % | 宏 AUC % | NLL (nat) | 相对 C 的 ACC 差 (pp) |
|---|---:|---:|---:|---:|
| C | 73.76170 | 79.87699 | 0.73407 | +0.00000 |
| Prior-D | 74.07166 | 79.87699 | 0.67824 | +0.30996 |
| R/Full | 71.27891 | 77.10222 | 1.47509 | -2.48280 |
| Fuse/Query | 72.60600 | 79.49631 | 0.75955 | -1.15570 |
| Fuse/Source32 | 72.55985 | 79.44882 | 0.77139 | -1.20185 |
| Fuse/S16Half | 72.63669 | 79.49328 | 0.76872 | -1.12501 |
| Fuse/TypeRef | 72.47782 | 79.36633 | 0.77721 | -1.28388 |
| Fuse/Full | 72.56755 | 79.41836 | 0.77216 | -1.19416 |

只用查询图的 Query 融合已经落后 C 1.15570 pp。Full 相对 Query、Source32、S16Half 和 TypeRef 的区间均跨零。按预注册顺序，Q2–Q4 只作描述。Q5 相对 Prior-D 低 1.50412 pp。

在两支路判断不同的 5,615 图次中，R/Full 正确率为 41.37%，等权概率融合有 69.74% 跟随 R。相对 C 共纠正 1,725 图次、破坏 2,191 图次。关闭一阶差后宏 ACC 回升 0.07942 pp，区间跨零。现有证据不足以归因于一阶差反号。

### 全方向与分层 ACC

DisRFM-H 为公开点估计，协议不同，仅比较数值。差值均为 Full 减对照，用未舍入值计算。

| 分层或方向 | C % | Full % | ΔC (pp) | DisRFM-H % | ΔH (pp) |
|---|---:|---:|---:|---:|---:|
| macro | 73.7617 | 72.5675 | -1.1942 | 74.3167 | -1.7491 |
| upscale | 74.7694 | 72.9039 | -1.8655 | 75.6500 | -2.7461 |
| downscale | 72.7540 | 72.2312 | -0.5228 | 72.9833 | -0.7521 |
| source_M0 | 73.1135 | 71.9961 | -1.1174 | 72.4333 | -0.4372 |
| source_M1 | 73.8414 | 73.8620 | +0.0206 | 74.5333 | -0.6714 |
| source_M2 | 76.7000 | 76.2900 | -0.4101 | 77.5667 | -1.2767 |
| source_M3 | 71.3920 | 68.1222 | -3.2698 | 72.7333 | -4.6112 |
| M0→M1 | 78.2288 | 76.4453 | -1.7835 | 78.3000 | -1.8547 |
| M0→M2 | 72.7860 | 70.8487 | -1.9373 | 71.3000 | -0.4513 |
| M0→M3 | 68.3257 | **68.6943（胜）** | +0.3687 | 67.7000 | +0.9943 |
| M1→M0 | 75.8303 | 75.9225 | +0.0923 | 76.3000 | -0.3775 |
| M1→M2 | 77.7675 | 78.0750 | +0.3075 | 79.0000 | -0.9250 |
| M1→M3 | 67.9263 | 67.5883 | -0.3379 | 68.3000 | -0.7117 |
| M2→M0 | 75.9533 | 74.6002 | -1.3530 | 76.1000 | -1.4998 |
| M2→M1 | 82.6568 | 82.5338 | -0.1230 | 83.3000 | -0.7662 |
| M2→M3 | 71.4900 | 71.7358 | +0.2458 | 73.3000 | -1.5642 |
| M3→M0 | 68.2042 | 63.4994 | -4.7048 | 69.2000 | -5.7006 |
| M3→M1 | 69.8339 | 65.8979 | -3.9360 | 73.0000 | -7.1021 |
| M3→M2 | 76.1378 | 74.9692 | -1.1685 | 76.0000 | -1.0308 |

### 运行核验

四卡按源并行，正式墙钟 975.831 秒。108 份末轮状态，36 单元 × 27 键，四份评分产物逐字节复算通过。七个历史臂共 1,925 项回放检查，最大绝对误差 0。

`INDEPENDENT VERIFY f9aaa2ae4ed07ecf0b97e0332290b7ac5eaa7171eeff0e10f1a27d80a6845641 units=36 predictions=972 rescored=True`

反事实沿设计 §5.2 用 FP32 网络前向，随后将 logit 提升到 FP64。Full 的支持率采用前 16 名的 `metrics.support`。原始 `zero_support` 计数覆盖全部缓存，SS 和 TS 包含 32 个源候选。

## 复现与交付

本机须保留 V6 的 12 份 D64 源资产及 36 份盲载荷。设计 §2 登记路径、模型键和哈希，§8 规定四卡调度、分阶段权限和自动执行，§9 列出九组验收测试与报告清单。本次运行已封存。以下命令供在独立的新工作副本中复现，须先核对本地 V6 资产和路径。模型、逐图缓存与标签分片仅留在本地。

### 无标签验收

从本目录执行。预检流式核验 V6 盲预测和评分文件的原始字节。测试中的类别、历史预测和正式入口参数全部来自独立临时夹具。真实输入仅用于无标签图、源资产和几何检查。测试按 CPU、单卡串行、四卡并行各跑 36 单元，合成训练为每域 4 图、每头 2 轮。另将一个域的合成标签置乱后重做盲阶段。

本机 bfn4jet 未预装 pytest。以下命令使用仓库外临时目录安装测试依赖，保留环境自带的 packaging。独立复核时将日志写入自己的目录，便于与 [预检](logs/preflight.log) 和 [单测](logs/unit_tests.log) 对照。

```bash
set -euo pipefail
PY=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
REVIEW=$(mktemp -d)
"$PY" -m pip install --no-compile --no-deps --target "$REVIEW/deps" pytest==8.4.2 iniconfig==2.3.1 pluggy==1.7.0 pygments==2.21.0
bash scripts/run.sh preflight 2>&1 | tee "$REVIEW/preflight.log"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$REVIEW/deps"
"$PY" -m pytest -v -s -p no:cacheprovider tests/test_graphcpf_v7.py 2>&1 | tee "$REVIEW/unit_tests.log"
```

### 正式流程

仅在独立复核和主控终审通过后使用。外部收据目录必须是仓库外尚未使用的绝对路径，由流程独占创建。命令从预检自动执行到独立复算，输出见 `logs/run.log`。首次启动前必须没有同名正式日志、清单或评分产物。失败后保留现场，另建新运行，禁止覆写封存文件。

```bash
RECEIPTS="$(mktemp -d)/receipts"
bash scripts/formal.sh --digest-dir "$RECEIPTS"
```

运行父进程只接受本次日志中唯一的 `BLIND FREEZE`，交叉核对外部收据与清单原始字节，再依次调用下列独立入口。这里列出调用形式供审计，自动流程已执行过的阶段禁止重复发布。盲摘要不可从当前清单自行推定。

```bash
bash scripts/run.sh score --digest-dir "$RECEIPTS" --blind-sha256 "$BLIND_SHA"
bash scripts/run.sh verify --digest-dir "$RECEIPTS" --blind-sha256 "$BLIND_SHA"
```

### 文件和复核要点

- [计划](configs/plan.json) 固定设备 PCI 与 UUID、V6 工作根及逐件散列、键展开、训练权限和数值规则。四卡启动前检查实际计算进程，Xorg 图形常驻不计作计算作业。
- [几何](src/geometry.py) 复用已验真的 V6 代码，分别取全节点缓存和有效中心。按 64 图前向，原生 FP32，源坐标变换、检索和 [局部矩](src/moments.py) 用 FP64。每次处理至多 256 对图，按实际有效边压紧缓存，批内掩码消除填充影响。缓存按核分批释放，训练输入为 FP32。
- [比较器](src/comparator.py) 拆分首层查询项和差分项，共享梯度。完全相同的输入强制差分响应精确为零。参数、每轮索引和学习率分别摘要。[分支](src/branch.py) 在源侧仅训练三种共享头，在盲阶段训练 Full 和 TypeRef，另算两格交叉与三个固定干预。[融合](src/fusion.py) 仅在 R 屏障后引入同单元历史概率。
- [权限](src/isolation.py) 与 [流程](src/workflow.py) 在不持有数据的单线程启动器下为每个任务建立独立进程、Landlock 白名单和真实文件探针。计划、两类图档、分片、模型、任务与发布摘要按阶段链式绑定。评分进程只写私有暂存区，由不持有类别的发布进程独占发布，复算进程只读。
- [台账](src/ledger.py) 生成单元分桶、六笔账、19 层估计与自动报告。W/T/L 顺序为胜、平、负，交互按正、零、负列示。无效指标保留 null 与分母。余弦按单元计算后汇总，负值仅表示平均方向相反。所有逐图记录均留在被忽略的本地运行目录。
- [验收测试](tests/test_graphcpf_v7.py) 检查冻结回放、双路径梯度、五臂、三项干预、移除偏置后的 Max、统计、权限、闭环和破坏性夹具。调试中修正了几何入口的导入、相同输入的浮点残差，以及评分目录权限和独占临时文件的写入模式。

### 现场摘要

五臂设计 SHA-256 为 `6423799dfabc8f9279cca804d5d0ff496fe7e3aafcc5735261ef9937f5f72be0`。冻结几何复核使用全部 12 份 D64 源档，每份的三个源尺度与存档最大绝对差均为 0。单测日志中的盲摘要只对应临时合成夹具，不能用作正式摘要。

预检的 `snapshot` 对 `docs/`、`src/`、`configs/`、`scripts/` 与 `tests/` 的相对路径及逐文件原始字节 SHA-256 以稳定 JSON 再取 SHA-256，包含模板保留的隐藏占位文件。独立复核可在实验目录比对。

```bash
PY=/home/hxchen/anaconda3/envs/bfn4jet/bin/python
"$PY" -B -c 'import sys; sys.path.insert(0,"src"); from common import sha,encode,snapshot; print(sha(encode(snapshot())))'
sha256sum docs/* configs/plan.json scripts/*.sh src/*.py tests/*.py logs/{preflight,unit_tests}.log
```
