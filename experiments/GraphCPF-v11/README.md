# GraphCPF V11 · 用目标图的谱训练源分类器

**设计 1.3 · 三集通过正式复算，NCI1 已完成探索性补评。** [完整设计](docs/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_v11_Target_Conditioned_Message_Training_CN.md) · [共用配置](configs/plan.json) · [数据登记](datasets/README.md) · [四集汇总](reports/SUMMARY.md) · [NCI1 消融与搜索](supplements/NCI1/TABLES.md)

**核心问题**是训练时使用正确目标域的无标签图谱，能否让同一个图分类器在目标域上表现更好。先在四个数据集上统一骨干和读出，再单独验证以往的强源模型能否继续受益。

**四集均未观察到目标谱相对普通续训的统计确定增益。** 下表只列通过正式复算的三集，比较相同起点和训练预算下的默认配方。每个分数都是 12 方向等权宏平均，差值单位为百分点（pp），方括号是配对 95% 区间。

| 数据集 | 主指标 | 源起点 Init | 普通续训 Native | 源谱 Source | 目标谱 Target | Target − Native |
|---|---|---:|---:|---:|---:|---|
| [Mutagenicity](reports/Mutagenicity/ANALYSIS.md) | ACC % | 72.4809 | 72.3425 | 72.3221 | 72.3195 | −0.0230 [−0.1332, +0.0821] |
| [PROTEINS](reports/PROTEINS/ANALYSIS.md) | ACC % | 59.6173 | 58.2904 | 58.0702 | 58.2001 | −0.0903 [−0.3895, +0.1889] |
| [molhiv](reports/molhiv/ANALYSIS.md) | ROC-AUC % | 60.8484 | 59.7738 | 59.9673 | 59.7907 | +0.0169 [−0.2091, +0.2519] |

**建议保留源模型起点，暂停按当前配方扩大搜索。** PROTEINS 和 molhiv 上，普通续训已分别损失 1.3268 和 1.0746 pp。加入目标谱后，两个数据集仍分别低于起点 1.4171 和 1.0577 pp。即使将正确目标域替换成错域，三集的配对差区间也都包含零。下一步优先检验续训长度和学习率对起点性能的影响。

**[NCI1 探索性补评](supplements/NCI1/ANALYSIS.md)** 复用全部 1,224 组封存预测。Init、Native、Source、Target 的 ACC 依次为 60.1380%、61.3736%、61.2304%、61.3224%。Target − Native 为 −0.0512 [−0.1838, +0.0758] pp。九格没有一格同时高于普通续训和源谱增强。历史强源的 ACC 全部吻合，AUC 有 8/36 单元超出原容差。[首次运行](logs/NCI1/run.log)的失败记录保留。依照[预注册判据](docs/EXPERIMENT_DESIGN.md)，NCI1 不计票，正式 TU 跨集裁决暂缓。molhiv 单独检验。

## 两条轨道怎么跑

| 轨道 | 源起点 | 续训 | 用途 |
|---|---|---|---|
| **Main 主实验** | 四集都从随机初始化训练 3 层、64 维 GINE，Mean 池化接 64→1 线性头 | TU 三集跑九格，molhiv 只跑默认格 | 统一架构下检验方法，仅默认 Target 参与主裁决 |
| **Strong 历史对照** | 三个 TU 各自恢复已封存的强源模型和读出 | 仅默认格，重复同样的对照 | 检查已有强模型还能获得多少增量 |

Main 从第一轮起就用 Mean。每个数据集按源和种子各训练一次，先用本源标签做 **200 轮普通监督训练**得到 Init，再从该起点分臂，分别重置优化器并整网续训 **100 轮**。每源的三个目标共享同种子的起点。Strong 复用 Strong_Init，独立续训，不向 Main 提供权重或分数。

## 同一张源图训练时看两次

以 M3→M0 为例。Target 先正常预测 M3 的一张带标签分子图，然后用 M0 一张无标签图的谱调节这张 M3 图每层的邻居消息，再预测一次。两份分类损失都使用同一张 M3 图的标签，各占一半，只更新一次。部署时只做普通前向。该方法称为 Target-Conditioned Message Response Training，简称 TMR。

| 在同轨起点上比较 | 回答的问题 |
|---|---|
| Q1 Target − Native | 相同预算下，目标谱训练能否超过普通续训 |
| Q2 Target − Source | 换成源图谱增强后，是否还有目标域特有的收益 |
| Q3/Q4 Target − Mean / Random | 细粒度响应和符号各自是否重要 |
| Q5 Target − WrongAvg | 换成其他域的无标签图谱会怎样 |
| Q6 Target − Init | 能否超过本轨直接部署的起点 |

`Mean` 对照把各正模态的对数增益取平均。**Mean 池化**则把一张图中所有节点的末层表示取平均，Main 每个臂都用它。

两轨的默认格按相同单元、批序、供体和扰动强度配对。当 Target−Strong_Init 的配对 95% 区间下界大于零，才有证据支持新主模型超过直接部署的历史强源。再把两轨 Q1、Q2、Q6 的增益分别相减，区分起点优势和续训收益。跨轨差涵盖整套模型与训练历史，不能单独归因于网络层数或池化。

## 如果扰动太弱，怎么验证

仅 TU 的 Main 搜索以下九格。保持原稿逐图 α 上限 1 和前 20% 步热身，放大对数增益，再将其限制在 ±α ln 2 内。所有倍率下单模态增益都在 [0.5, 2] 内，零模态始终为 1。**Main 唯一主格是 L3_K1**，κ=1 与原稿一致。

| TU 初始学习率 | κ=1 | κ=2 | κ=4 |
|---|---|---|---|
| 1e−4 | L1_K1 | L1_K2 | L1_K4 |
| 3e−4 | **L3_K1** | L3_K2 | L3_K4 |
| 1e−3 | L10_K1 | L10_K2 | L10_K4 |

每格比较目标供体 Target 与源供体 Source，每行共享同学习率的 Native。从同一行的 κ=1 出发，检查放大后的 **Target 自身增量** 和 **Target 相对 Source 优势的变化**。后者有可能只来自 Source 退化。九格只作灵敏度分析，不能按目标分数改主模型。

第 1、20、50、100 轮记录从截断率、邻居消息、更新块、图表示到分类分数和梯度的变化。在同一初始消息上另比较两种供体扰动的方向与差异，区分“没有传到分类头”和“传到了但没有带来分类收益”。详见[设计 §5–6](docs/EXPERIMENT_DESIGN.md)。

## 实验安排

| 数据集 | Main 读出 | Strong 历史配置 | 历史起点 ACC % | 公开 DisRFM-H % | Main 结果 |
|---|---|---|---:|---:|---|
| A · [Mutagenicity](datasets/Mutagenicity/plan.json) | Mean | 3 层 64 维 R1，Mean | 72.5373 | 74.3167 | [72.3195%，已复算](reports/Mutagenicity/REPORT.md) |
| A · [NCI1](datasets/NCI1/plan.json) | Mean | 2 层 64 维 R16，缩放和与总体标准差 | 67.9632 | 69.7000 | 历史 AUC 未通过，仅[补评](supplements/NCI1/ANALYSIS.md) |
| A · [PROTEINS](datasets/PROTEINS/plan.json) | Mean | 3 层 128 维 R2，Max | 67.5135 | 75.3750 | [58.2001%，已复算](reports/PROTEINS/REPORT.md) |
| B · [molhiv](datasets/molhiv/plan.json) | Mean | 不适用 | — | 67.5333 AUC | [59.7907%，已复算](reports/molhiv/REPORT.md) |

Strong 来自[骨干实验](../GraphCPF-backbone/reports/SUMMARY.md)，历史训练用 Mean+Max，之后另拟合读出。即使在 Mutagenicity 上，两轨起点也不能混用。表中历史值只供复核。TU 主报 ACC，molhiv 主报 ROC-AUC，分别与公开标尺比较。每集 12 方向 × 3 种子，K=0。

- A 每集新训 12 份 Main、复用 12 份 Strong。每集续训 540+132=672 次，36 单元 × 34 键共 1,224 组预测。57 个配对外另报 6 行倍率分析、3 行跨轨增量差。
- B 仅运行 Main 默认格。新训 12 份，续训 132 次，36 单元 × 8 键共 288 组预测。没有对应的历史强源，不补造对照。
- 全计划 48 次新源训练、2,148 次续训、3,960 组预测。通过评分和复算的三集合计 **108 单元、2,736 组预测**。10 小时仅作 A 批排程参考。

## 每卡并发如何确定

四张卡各负责一个源。用合成类别在真实图尺寸下逐集测试每卡 1、2、3、4、6、8 个训练进程。源初训只有三个种子，最多同时跑三个。后续可并行不同种子、轨道、超参或已授权目标任务，每个模型只训练一次。

各阶段分别选档。整卡峰值须留出至少 20% 显存，若最快安全档相对低档的吞吐提升不足 5%，就用满足该条件的最低档。正式前验证串行与选定并发档的权重和预测逐位一致。完整规则见[设计 §8.3](docs/EXPERIMENT_DESIGN.md)。

## 如何检查和阅读

在方法目录下可执行以下只读登记检查。四集原版已通过[实现验收与排程](ACCEPTANCE.md)及独立复核。公共入口仅将已生成归档索引的集合标为 sealed，首轮 NCI1 的 ready 状态不代表通过评分。

```bash
bash scripts/run.sh list
bash scripts/run.sh check --all
```

达到 ready 后按[公共 SOP](../../docs/experiment_sop.md)完成全量测试、独立复核和终审。正式运行需纳入授权范围，逐集独立评分和逐字节复算。每集先读[客观报告](reports/REPORT_TEMPLATE.md)看分数，再按[分析模板](reports/ANALYSIS_TEMPLATE.md)检查解释是否成立。未验证的数字不计入正式结果。

### 复跑 full 验收

在本机方法目录执行以下命令。外部证据目录必须是全新绝对路径，父目录须已存在。验收与正式运行各用独立目录。验收不准备真实类别，历史回放仅核对无类别前向。

```bash
bash scripts/accept.sh /home/hxchen/v11-review-new 0,1,2,3
```

脚本使用 bfn4jet 的 Python 3.12.4，pytest 7.4.4 从基础环境单独载入。先核对四集预检和 TU 的历史前向，再跑共享测试、各集 CPU 闭环及单域类别置换。每集另跑六档整卡微基准、CUDA 闭环、公共归档重开和串行重放。独立复核时保留复测选档，另对已登记档复验安全性和逐位一致性。锁定的训练进程上限仅对 CUDA 正式任务生效。

每集的 `bench/benchmark.json` 保存按卡测量值、排除原因与训练时间预测。合成闭环墙钟见各自的 `timing.json`，不能代替全量正式计时。任一阶段出错保留现场，以新目录重跑。单独复跑测试可用 `GRAPHCPF_DATASET=NCI1 bash scripts/test.sh /home/hxchen/v11-test-new "$PWD/tests/test_tracks.py"`。

### 正式运行与独立复算

仅供独立复核和主控终审通过后的运行会话使用。在仓库外审定 JSON 中按数据集给出 `snapshot` 与全新 `digest_dir`。公共入口 `bash scripts/formal.sh --dataset ID --review /absolute/review.json` 串联无类别预检、准备、训练、盲封存、独立评分和复算。不要直接运行后端的 automatic 子命令。独立重开时在同一登记项加入 `blind_sha256`，执行 `bash scripts/run.sh verify --dataset ID --review /absolute/review.json`。指定的 V11_GPUS 和登记顺序须一致。A、B 分批运行，不共享收据。正式分析完成后将 ANALYSIS.md 摘要纳入归档索引，重新执行公共 check。
