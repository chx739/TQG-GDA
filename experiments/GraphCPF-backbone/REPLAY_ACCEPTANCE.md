# D2W64 历史回放修复交接

GraphCPF，基线 `fc83f7557a39bdd7acb1858f4781b057d82e9b9d`。方法目录原为未跟踪状态。保留 SOP、模板、台账、其他实验及原正式现场。未执行正式实验，未提交或推送。本次复核对象为三个 ID 共用的快照 `bb9824af44562503957a6f2d8c24d89610d8297068e946a531ede9b3940aef28`。旧版 ACCEPTANCE.md 的快照与命令仅供追溯。

## 故障与修复

原审计 `/tmp/backbone-formal.lXxEL732/audit.txt` 和 [日志第 138 行](logs/Mutagenicity/run.log#L138) 记录首次评分在 0-M0-M1 的 R0 NLL 差 1.7256133189036404e−9 处停止。原盲摘要 `b23bb4d60611675cfd590a25463fb4f31d044b7ac746b26249f0ecb3c44a90af`。原快照 `43f1144f1f3b398de790296b9b3df04999fbf4228f91d8bfa3dca20259020e27` 的执行文件备份和两版逐文件清单在 `/tmp/backbone-fix.5lW6fcB1/`。原日志、报告、工作区和收据均原位保留。

原始 TU 文件内序与 Stage 0 图构造器输出边序不同。原版 Mutagenicity 的 Graph.__post_init__ 及另外两集的 Graph.from_records 按较小、较大端点排序，先排正向块再排反向块。改变同一目的节点收到消息的顺序会改变 FP32 index_add 的舍入。使用相同前向和权重，只把边换回 TU 内序，首个失败单元有 644/1084 个原生 margin 与封存值不同。重排后该单元全部一致。NCI1、PROTEINS 对照中原 TU 内序的 R0 也全等。

- [src/assets.py](src/assets.py) 在域划分前按原计算序同步置换有向边和属性。无向键只用于排序，不删边、不补边、不合并记录。三集逐图核对节点、边、属性，保留方向、自环、平行边及孤点。所有臂训练与推断共用同一图。未动网络、日程、LR、分数门槛、配置或设计。
- [边序单测](tests/test_math.py) 覆盖乱序、平行边、属性、自环及空边。[交叉回放](tests/test_cross_replay.py) 独立解析已锁原始字段，使用原构造器、freeze_graphs、native_margins 和两版 linear.features。Landlock 分离图准备、各源历史骨干提取和无标签计算。只用本源尺度，四源各三种子完成后才下发给目标计算。外部 predictions.json 按登记盲清单校验摘要、来源、身份与形状。Stage 0 提供 R0，Stage 0.5 只含 R13–R19。
- 每集 36 个目标单元逐图核对封存 R0，另含 12 个源单元共 48 个，核对原版 CPU 原生 margin 和 R1、R2、R3、R5、R16 的 FP64 特征值和 strides。未用真实类别拟合 LR，原版拟合与预测逐位比对使用合成类别。未读取历史类别分片。登记预检按计划校验历史分数字节摘要，不依据成绩选择实现。六头真实 ACC 全等、AUC/NLL 误差严格小于 1e−9 仍由正式 score 和 verify 验证。

## 完整复核

从本目录执行，需 0、3 空闲和两处封存预测可读。验收入口 [scripts/accept.sh](scripts/accept.sh) 增加了独立交叉回放，并要求每集 1+8+5 个测试。原始证据在 `/tmp/backbone-fix.5lW6fcB1/full/<ID>/`。开发时首次回放测试误把阶段键当目录，第二次测试发现排序主次键颠倒，已分别修正。保留 first、second 及逐集初测日志。复核请新建证据目录。

~~~bash
bash scripts/run.sh check --all
review_logs=$(mktemp -d /tmp/backbone-review.XXXXXXXX)
bash scripts/accept.sh "$review_logs"
~~~

## 正式交接限制

等待全新上下文独立复核及主控终审。当前路径的公共入口会因已有 Mutagenicity 日志、盲清单而拒绝正式启动。建议运行会话在获准的新同级执行目录中仅复制审核的 scripts、src、tests、configs、docs、datasets 六个目录内清单文件，保持仓库入口、原设计配置和依赖在原位置。用同深度目录可维持相对路径和执行快照，原目录仍需满足计划内的设计及配置摘要。三集在该副本先 check 和 preflight，逐一对照上述固定摘要，再用新审核文件、全新外部收据及工作目录。禁止搬移原现场或以实时摘要替代审核值。本次没有创建正式副本。

默认全量重跑。此前 Mutagenicity 新训臂使用不同边序，无法证明训练轨迹等价。旧盲载荷和 LR 不可移植。仅复用预注册且摘要已锁的 48 份历史模型。若要省去新训，需要按同一训练输入和执行快照证明训练状态完全相同，现有证据不满足。未发现需变更科学设计的冲突。

## 验收结果

[逐文件摘要、日志哈希与微基准](reports/replay_acceptance.json) 绑定本次快照。三集 check 通过，完整验收退出 0，每集 14 项合计 42 通过，0 跳过、0 忽略。三集封存 R0 共 108/108 单元逐图全等，含源域的原版前向及五种静态特征共 144/144 全等。旧 TU 序在 Mutagenicity 上有 19,319/39,033 图次 R0 不同，另两集均为 0。CPU、CUDA 分别完成 936、1,152、1,152 组合成预测并独立逐字节复算，含外部收据重开验证。按代表源实测平均步耗时、200 轮、每臂 12 次、双卡均分估计纯训练约 46.5 分钟，另预留读出、推断与复算时间。未计排队与并发负载。
