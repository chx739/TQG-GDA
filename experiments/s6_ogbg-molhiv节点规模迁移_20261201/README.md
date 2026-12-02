# S6 · ogbg-molhiv 节点规模迁移

[阶段 A 源验证与数据体检](results/a-3405-native/report.md) · [阶段 B 两域留出评分](phase-b-report.md) · [监督 Oracle 与机制诊断](s6b_diagnostics/report-public.md)

### 阶段 A

本轮以 3405 为唯一种子，在一个源域训练、两个目标域生成冻结的排名分数。原始图使用 OGB 发布的 41,127 张分子图。官方 scaffold split 用于 OGB 排行榜，本轮采用仓库的节点数规模划分。[OGB 数据说明](https://ogb.stanford.edu/docs/graphprop/#ogbg-mol)

四个 `data/node_molhiv_*.npy` 文件分别含 10,281、10,281、10,281、10,284 张图。依用户确认，H0/H1/H2/H3 分别对应原文件 0/1/2/3，H1→H0 降规模，H1→H3 升规模。输入审计保留同一节点数在边界两侧的原始成员。源域按类别与图 ID 哈希分成 80% 训练、20% 验证。H0 与 H3 各按无标签图 ID 哈希分为 70% 的 A 和 30% 的留出图。H2 只参加数据体检。[正式配置](configs/phase_a.json)

| 强基线 | 完整源图输入及读出 | 源端选择 |
|---|---|---|
| 普通 GIN | 9 个原子类别字段，3 层、宽 128、固定 ε=0，每层卷积后 BatchNorm/ReLU，末层 sum，忽略键属性 | Adam，lr=1e-4，weight decay=1e-12 |
| GINE-meanmax | 9 个原子字段、完整图显式邻居数的 log1p、3 个键字段；两层宽 128，每层两处逐节点 LayerNorm，分别 mean/max 后拼接，不拼预算 | Adam，lr=1e-3 |
| WL-SVM | 原子序数初始颜色，键类型参与 WL 子树细化；线性 SVM | 阶数 1–4、C 取 0.1/1/10，raw/L2 共 24 项；平手优先较小阶数、较小 C、L2 |

两个神经网络在源端使用无类别权重的交叉熵，batch 64、至多 100 轮。每轮只比较 H1 源验证 ROC-AUC，严格改善才更新 checkpoint，平手保留最早轮，连续 20 轮未改善时停止。WL 的词表只在源训练图上创建，L2 分母计入目标图自身未见签名。

独立评分器只报告 H1 源验证的 ROC-AUC、非插值 average precision（AP）和梯形积分 PR-AUC。域阳性率由独立进程在三组预测全部冻结后按域累计。H0、H3 留出集的连续预测在阶段 A 封存，等阶段 B 结束后统一评分。[DisRFM 对照表 23](https://arxiv.org/html/2602.00656v2#S0.T23)

### 特征与阶段边界

OGB 的 9 个节点字段按零基列号依次是原子序数、手性、总度、形式电荷、氢数、自由基电子数、杂化、芳香性、是否在环上。3 个键字段依次是键类型、立体化学、是否共轭。这里记录的是类别编码。第 2 列来自完整分子的 RDKit `GetTotalDegree()`，可含氢；预处理逐原子比较它、显式邻居数与所附氢数。[OGB 特征代码](https://github.com/snap-stanford/ogb/blob/master/ogb/utils/features.py)

为阶段 B 提供两种已检查的只读投影。移除第 2 列后剩 8 个原始字段，其中环、芳香性、杂化和氢数等仍包含完整分子信息。严格外生方案以原子序数为唯一原始节点字段（1 个类别字段），前缀度从已揭示的边实时计算。组 k 使用源训练图的 Top-4 原子序数及 OTHER 的无序端点对、候选键类型。候选类型按词表枚举，真实键类型在该边揭示时才能作为观测；先验头只读外生节点属性和设计允许的预算 (n,m)。阶段 A 的整图强基线使用的信息多于此投影。

### 阶段 B · 严格输入试点

阶段 B 沿用上述名单与种子 3405。CELA 采用两层宽 128 的 GINE、每层两处逐节点 LayerNorm、四个前缀块，源联合损失权重为 1。新增同输入 GINE，以完整图上的原子序数和键类型作对照，各层分别 mean/max，节点输入不拼度数。两个模型都按 H1 验证 ROC-AUC 选模。源端每轮用一个随机边排列训练 CELA，用八个固定排列取验证后验平均。两个严格输入模型对 max 池化中的并列最大值等分梯度。阶段 A 的归档保留原实现。[阶段 B 配置](configs/phase_b.json)

先在 H3 最大的 100 张图、H0 文件顺序的前 100 张图及一张域内最大图上测精确前向，再测 H1 完整一轮源训练和八排列验证。峰值报告 PyTorch 已分配和缓存预留显存。H0/H3 各角色另按节点数分八层抽样估算全部 A 与留出的运行时间。18 小时从阶段 B 首个基线开始，包含训练、两域并行适配与预测、统一评分。若最早合规早停的预计工时超预算，或实际出现 OOM，则保留压测和基线归档，留出标签继续封存。

每个域仅用自身 A 的四个固定排列拟合一组共享结构偏移。主比较是八排列平均后验的 `structural_only` 与 `zero`，先验偏置固定为零。六组方法在两域的预测都封存后，统一报告留出的 ROC-AUC、梯形 PR-AUC 与非插值 AP；排序净改变以域内正负图对计，平手给半分。图级源验证 NLL、结构 NLL 以及实际每轮耗时随试点记录。[压测入口](scripts/b_profile.py) · [续跑入口](scripts/b_continue.py) · [联合评分](scripts/b_score.py)


### 复核与诊断

正式结果的六组预测在两域联合封存后统一评分。公开归档提供[冻结清单](results/b-3405-native/FROZEN.json)和[联合评分汇总](results/b-3405-native/scores.json)。监督 Oracle 使用已揭晓的目标标签，供机制诊断；正式 UDA 结果以阶段 B 评分为准。

重放前需准备 OGB 原始数据、实验登记的 Python 环境及本地冻结目录。运行入口和配置记录了原机路径。阶段 B 的诊断需要 epoch 67 检查点和阶段 A/B 冻结输入。诊断的 CUDA 内核可在配有相应工具链的设备上编译，原机为 RTX 3090。

```sh
cd experiments/s6_ogbg-molhiv节点规模迁移_20261201/s6b_diagnostics
nvcc -O3 -arch=sm_86 --shared -Xcompiler -fPIC oracle_kernel.cu -o oracle_kernel.so
```
