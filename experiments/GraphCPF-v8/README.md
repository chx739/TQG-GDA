# GraphCPF-v8 · 目标上下文条件化的源标签关系迁移

**Mutagenicity 和 NCI1 均已完成独立复算，两集 Q1 均未通过。** [实验设计](docs/EXPERIMENT_DESIGN.md) · [跨数据集设计](datasets/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_v8_Source_Supervised_Relation_Transfer_Design_CN.md) · [固定配置与资产锚点](configs/design.json) · [实验台账](../README.md)

## 数据集与执行入口

[分数据集汇总](reports/SUMMARY.md) · [公共 SOP](../../docs/experiment_sop.md) · [统一入口](../_template/datasets/README.md)

| Edge Shift | 状态 | 数据集登记 | 公开参照 |
|---|---|---|---|
| Mutagenicity | 已封存，36 单元全部复算 | [计划](datasets/Mutagenicity/plan.json) · [归档](reports/Mutagenicity/archive.json) | Table 22 |
| NCI1 | 已封存，36 单元全部复算 | [计划](datasets/NCI1/plan.json) · [归档](reports/NCI1/archive.json) | Table 20 |
| PROTEINS | 首次运行在盲阶段中断，未封存、未评分 | [计划](datasets/PROTEINS/plan.json) | Table 18 |

三个数据集按同一公共协议登记。新增外测保持 D64 Full、15 个输出和四门顺序，独立核验输入、模型和适配，分别发布到 logs、reports、results 的数据集子目录。原始开发集记录按归档索引原地读取。计划状态不代表已完成外测。

从仓库根目录执行以下只读核对。check 检查公开材料和归档摘要，不重新评分。

```bash
python3 -B scripts/experiment.py GraphCPF-v8 list
python3 -B scripts/experiment.py GraphCPF-v8 check --all
```

## NCI1 正式结果

[独立分析](reports/NCI1/ANALYSIS.md) · [评分报告及 12 方向对照](reports/NCI1/REPORT.md) · [分层结果](reports/NCI1/results_aggregate.json) · [运行日志](logs/NCI1/run.log)

| D64 模型 | 宏 ACC % | DisRFM-H 宏 ACC %（本模型 − H，pp） | 宏 AUC % | NLL nat |
|---|---:|---:|---:|---:|
| Full（唯一主模型） | 62.48197 | 69.70000（−7.21803） | 70.08449 | 0.95317 |
| C | 61.91720 | 69.70000（−7.78280） | 69.80166 | 0.95950 |
| Damp | 62.40110 | 69.70000（−7.29890） | 71.09245 | 0.80403 |
| Full+Prior-Last（附账） | 62.59215 | 69.70000（−7.10785） | 70.08449 | 0.97940 |
| Damp+Prior-Last（附账） | 62.73839 | 69.70000（−6.96161） | 71.09245 | 0.82747 |

Full 相对 C 在 12 个方向上均提高 ACC，宏差 +0.56478 pp，95% 配对区间 [0.44842, 0.67835]。相对 Damp 的宏差为 +0.08087 pp，区间 [−0.05444, 0.20802] 跨零，未观察到统计确定增益。Q1 未通过，Q2 至 Q4 仅作描述。相对 [DisRFM-H Table 20](../../docs/disrfm_baseline.md) 的 69.70000%，Full 低 7.21803 pp，逐方向 1 胜 11 负，仅作跨协议点值对照。

本集已有同划分探索。本次按[登记的哈希](datasets/NCI1/plan.json)复用同源底座和盲载荷，重新完成 96 次 V8 拟合，独立评分并逐字节复算 36 单元 × 15 键。GPU 0、3 本轮用时约 15 分 18 秒，不含历史底座训练。[盲清单](reports/NCI1/blind_manifest.json) SHA-256 为 `2eb804df62ceb886ffe752962bb3138483747100cd1cee77a162a9070efacb58`。公开文件支持核验报告与统计，逐图重验另需原始输入、本机载荷和外部收据。

## Mutagenicity 正式结果

[独立分析](reports/ANALYSIS.md) · [评分报告](reports/REPORT.md) · [分层结果](reports/results_aggregate.json) · [运行日志](logs/run.log)

| D64 模型 | 宏 ACC % | DisRFM-H 宏 ACC %（本模型 − H，pp） | 宏 AUC % | NLL nat |
|---|---:|---:|---:|---:|
| Full（唯一主模型） | 73.86927 | 74.31667（−0.44740） | 79.97222 | 0.73505 |
| C | 73.76170 | 74.31667（−0.55496） | 79.87699 | 0.73407 |
| Damp | 73.94618 | 74.31667（−0.37049） | 80.45894 | 0.59482 |
| Damp+Prior-Last（历史附账） | 74.32021 | 74.31667（+0.00354） | 80.45894 | 0.59244 |

Full 相对 C 的宏 ACC 差为 +0.10756 pp，95% 配对区间 [0.02558, 0.18698]。相对 Damp 为 −0.07691 pp，区间 [−0.20245, 0.04096] 跨零。Q1 要求两项同时成立，故按预注册停止顺序检验和本数据集上的调参。Q2 至 Q4 只作描述。Mutagenicity 已用于多轮开发，Full 低于公开 DisRFM-H 0.44740 pp，跨协议只比较点差。

GPU 0、3 用时 55 分 36 秒。12 份源状态、96 次拟合、36 单元共 540 组预测均通过独立复算（`rescored=True`）。[盲清单](reports/blind_manifest.json) SHA-256 为 `8d2af557d01a7bc7d0749500bd2dfa639a390d2ab36cd6669579eb57ecfd9b3e`。

## 要回答的问题

结构相似的源图可能提供同类证据，也可能提示异类。V8 冻结 D64 完整分类器 C 与 V6 的局部表示，按参照类别学习两个线性关系通道。每个目标图只接收一次、有幅度上限的源标签修正。实验检验这种修正能否提高分类准确率，并区分参照类别、无标签目标几何和未覆盖任务内容的贡献。

| 固定项 | 约定 |
|---|---|
| 任务 | Mutagenicity Edge Shift，K=0，12 方向 × 3 种子 |
| 唯一主模型 | Full，最多新增 140 个参数，不重训历史神经网络 |
| 预算 | 4 个拟合版本，11 个复用或反事实输出。合计 96 次双通道拟合，36 单元 × 15 键 = 540 组预测 |
| Q1 性能 | Full 同时超过 C（历史 73.76170%）与 Damp（73.94618%） |
| Q2 参照类别 | Full 同时超过 RawBound 与 Shared-only |
| Q3 目标上下文 | Full 同时超过 SourceContext 与 NoContext |
| Q4 任务内容 | Full 超过 NoContent |
| 外部定位 | [DisRFM Table 22](../../docs/disrfm_baseline.md) 的 H 宏 ACC 74.3167%，只作跨协议点差 |

各门按顺序解释，要求全部对应宏 ACC 差的 95% 配对区间下界严格大于零。先验组合仅作附账，不能改变主判定。历史分数不代表 V8 收益。

## Mutagenicity 设计核对

在本目录运行，使用 Python 3 标准库，无 GPU、训练或图类别读取。

```bash
bash scripts/run.sh check-design
# 仅在拥有本机历史载荷与原始无标签输入时使用
bash scripts/run.sh check-design --local-assets
```

默认检查设计摘要、历史报告与配置、预测矩阵、比较与门槛。本机检查按 V6 清单核验 8 项无类别输入和 84 份 D64 载荷的原始字节。

## Mutagenicity 实现与验收

以下原始命令均从本方法目录执行。本机使用 bfn4jet 的 Python 3.12.4。版本、设备 UUID、PCI 顺序、历史导入清单与数值容差见 [执行配置](configs/plan.json)。预检只读无类别输入、冻结资产和历史盲输出，历史评分表只作摘要比对。它记录每个单元的首跳支持、可翻转数、缓存一致性及读写探针。预检只采样一次。每批 GPU 作业开始前重新查询设备信息和计算进程。只有设备 UUID、PCI、机型及查询结果均有效，且全部选卡无计算进程、各自显存低于 512 MiB，仅利用率尚未降至 0% 时，才每隔 1 秒重查两项，最多追加 10 次。最后一次仍须全部选卡同时满足 0% 和其余门槛。期间如出现新计算进程、显存越界、设备身份变化或查询失败，立即终止。

本次[无标签预检](logs/preflight.log)覆盖 39,033 图次，10 图次无直接支持，首跳支持的单元等权均值为 0.398307。几何可翻转 3,469 图次，RawBound、OneHop、Damp 分别翻转 741、2,281、1,438 图次，复现设计 §1.3。预检仅用缓存 OneHop 概率减去 (1−h)C 恢复首跳正类质量。该检查不涉及纠错收益。先验平移最大误差为 1.78×10⁻¹⁵。

```bash
set -eo pipefail
CHECK_DIR=$(mktemp -d)
V8_GPUS=0 bash scripts/run.sh preflight | tee "$CHECK_DIR/preflight.log"
# 确认 GPU 0 无计算进程、利用率为零且显存低于 512 MiB 后从头运行
nvidia-smi
V8_GPUS=0 bash scripts/test.sh 2>&1 | tee "$CHECK_DIR/unit_tests.log"
# 如需保留全部逐单元无标签回放记录，单独运行同一路径
V8_GPUS=0 V8_LP=1 bash scripts/run.sh geometry
```

独立复核时将上述日志写入自己的私有目录。测试入口在 /tmp 建立私有目录，临时安装固定版本 pytest 及其依赖。合成闭环以 4 个小图为一域，在 36 个单元上分别执行单 LP、双 LP 和 M0 类别反转。CPU 及 CUDA 均须通过。无标签回放逐源执行冻结前向，核验尺度、Relation、候选、TS 和 TT 各前 32 对 Q。源标签参与的 OneHop、Damp 等重放只在正式盲进程进行，历史五指标只在独立评分和复算时解析。开发与复核禁止访问真实图类别和历史分片。

- [几何](src/geometry.py) 和 [传输](src/transfer.py) 只读导入 V6 和 pool-readout 封存函数。V6 顶层 psi 属于另一模型，B_can 从 b 内取出。源侧缓存按 seed 和源域隔离，图对按全局 ID 规范化。仅中心化用补位，预测沿用 V6 的 TS 及互邻 TT 分母。
- [拟合与诊断](src/model.py) 配合 [计算流程](src/engine.py) 保留两个源拟合和两个单元拟合。每个通道独立优化，截距同样正则。首跳 h 与历史多跳 h 分开存放。内容采用等价覆盖差计算以避免相同覆盖产生伪非零尺度，同时复核 u 差公式。
- [隔离](src/isolation.py)、[LP](src/pool.py) 和 [封存](src/workflow.py) 复用 V7 的进程分工。启动器只处理收据和控制数据。受限进程先安装 Landlock 并实际打开探测。LP 使用 spawn 和匿名管道，子进程导入 NumPy 前设置 MKL_THREADING_LAYER=SEQUENTIAL，禁止 CUDA、数据文件和磁盘写入。所有载荷在同目录独占创建、同步并原子发布。
- [台账](src/ledger.py) 保留全部模型、六笔账、19 层、方向与单元胜平负、逐种子及去一源结果。公开 E/H/S 仅作点差。四门按顺序解释，后续未获检验资格的门仅作描述。

### 域身份与交接校验

本轮[完整验收](logs/unit_tests.log)在 CPU 和 GPU 0 上通过 26 项，用时 924.36 秒，无筛选、无跳过。设备检查覆盖 11 组合成序列，包括第十次追加采样归零、超时和等待期出现新任务。四域共八种错域和错序输入均在读类别前退出。CPU 和 CUDA 各三轮合成闭环均得到 `rescored=True`。36 个单元的无标签 CUDA 回放中，Relation margin 与抽查的 TS、TT 匹配质量 Q 最大绝对误差均为 0。

每次恢复流程时，无类别权限的独立进程从固定索引重建四域名单，逐域复核图号、顺序及全局覆盖。正式分片进程只能读取本域索引、对应无标签图和获准的原始类别记录。它在 Landlock 生效后对本域索引的同一份字节做 SHA-256 核验与解析，分别比对准备收据和图档，全部通过才按索引逐位置读取类别。合成模式以固定 fixture 为准。[错域和错序回归](tests/roster_case.py) 同步替换图档、摘要与准备名单，并用一旦调用即报错的读取函数检查四域。

流程在内存中保留已发布收据的摘要，拒绝接收重写的链末端。自动入口从子进程输出的 `PUBLISHED freeze` 和 `PUBLISHED score` 分别取得收据摘要，经 `--previous-sha256` 传给独立评分和首次复算。两个进程均按单元和源、目标角色校验名单，读取授权类别后重建该域分片的规范字节并与盲封存摘要比较，无需取得分片读取权限。已完成的运行可以使用原重验命令核对既有复算收据，也可附加从外部保存的评分收据摘要。

## Mutagenicity 原始执行记录与重验

下列正式命令仅作已封存运行的复现记录。当前目录禁止重新发布，重验可用公共入口的 verify 动作和仓库外原收据。原始执行快照为 `d5fc0675a8e60671364f9e366685de878722871b92bd409e7559ceb9527ef793`。须先完成全项测试和独立复核。外部记录预检末行的 SNAPSHOT 摘要，绑定 docs、configs、scripts、src 和 tests 的执行文件。README、日志、Git 状态和结果不参与计算。传入复核锁定的摘要，禁止临运行时自动取当前值替换。收据使用仓库外尚不存在的绝对路径，父目录须已存在。示例中的 REVIEWED、NEW_RECEIPTS 和 BLIND 分别取自复核记录、运行分配和外部盲摘要。

```bash
nvidia-smi
V8_GPUS=0,3 V8_LP=4 bash scripts/formal.sh --snapshot "$REVIEWED" --digest-dir "$NEW_RECEIPTS"
# 仅在需要另行重验已完成运行时执行
bash scripts/run.sh verify --snapshot "$REVIEWED" --digest-dir "$NEW_RECEIPTS" --blind-sha256 "$BLIND"
```

V8_GPUS 可选 0、3 或 0,3。固定按源分批，单源三个种子串行。V8_LP 为每个活动源的单线程求解进程数，默认 1，按空闲 CPU 登记，总数最多 32。与其他实验协调后再启动。旧档读取、冻结前向、LP 及覆盖、上下文、拟合和发布分别记录。估时应按首个种子的实测成本校正，缓存复用不代表从零训练成本。

正式脚本独占创建 logs/run.log，自动完成准备、SOURCE READY、盲计算、BLIND FREEZE、独立 score 和独立 verify。启动器检查唯一盲摘要与外部收据一致后才继续。以 INDEPENDENT VERIFY 的 36 单元、540 组预测及 rescored=True 为成功条件。失败时停止并保留现场，禁止覆盖或续写已有封存。盲清单、诊断摘要、单元和汇总台账、评分诊断、自动报告及评分清单置于 reports/。逐图预测、源分片、状态与逐对值只存 results/。
