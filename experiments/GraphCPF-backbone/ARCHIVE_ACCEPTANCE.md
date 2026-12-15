# 公共归档修复与复核交接

GraphCPF，基线 `fc83f7557a39bdd7acb1858f4781b057d82e9b9d`。本轮新锁为 `08d1b8fe734822fe1092e43c86063d22dfdc68a7d64b2e1cc4ec5b6d56ddce6c`，共 24 个方法内文件。旧交接的锁仅供追溯。仓库入口 `scripts/experiment.py` 的 SHA-256 仍为 `b9811cc1ad4027ae5d3674bb10f2e12e9e0cb852ebaf0811e7d8bd090bfceab4`。三集计划、设计、公共脚本及算法均未改动。

## 阻断与修复

独立复核 `/tmp/backbone-independent.B5tNC2HR/REVIEW.md` 记录了原锁 `bb9824af44562503957a6f2d8c24d89610d8297068e946a531ede9b3940aef28` 的 6/6 归档失败。原快照键含指向仓库入口的父目录，公共 check_archive 只接受方法内路径。保留原公共约束，变更如下。

- [runtime.py](src/runtime.py) 的 snapshot 每次先按当前登记计划的入口 pin 校验实际文件，再仅枚举方法内 scripts、src、tests、configs、docs、datasets。三份计划都参与方法摘要。公共 registration、preflight 继续验真原 pins。
- [flow.py](src/flow.py) 为 score 和 verify 的 Landlock 白名单单列入口文件，只开放读取该文件所需权限。源、盲和封存契约未变。
- [test_math.py](tests/test_math.py) 检查路径边界与错误入口 pin 被拒。[test_closure.py](tests/test_closure.py) 把真实合成流程的标准输出写入独立 run.log，使用 Flow.archive 生成记录，直接调用公共 check_archive，并用 bwrap 只读挂载临时报告指针，调用原 scripts/run.sh check。旧越界键即使重算匹配摘要仍被拒绝。错误盲摘要、篡改评分收据和重复里程碑都必须失败。
- [archive_fixture.py](tests/archive_fixture.py) 仅供测试使用。正例在独立进程执行原公共 experiment.main 的 verify 分支和原 prepare 校验。测试进程包装 prepare 返回的命令，把末端正式运行器切到合成 Flow.verify，保留审核参数、外部临时收据、真实重算与公共输出标记校验。正式入口不增加合成模式或回退。错误审核摘要和重复里程碑反例直接走原 scripts/run.sh verify。正式类别路径仍需授权运行后验证。
- [accept.sh](scripts/accept.sh) 要求每集 1 个边序回放、9 个数学和契约用例、5 个隔离与闭环用例，并检查 CPU 和 CUDA 两个公共归档通过标记。初次 CPU 探针的直接日志重定向被清理继承描述符的机制关闭，改用父进程内存捕获并独占发布日志，保留原隔离规则。

## 证据和独立复跑

证据根为 `/tmp/backbone-archive.QgBSj2gE/`，含原执行文件备份、两版逐文件清单、开发探针 probe.log 与 probe2.log、验收总日志 accept.log 和 full/<ID>/ 下的分项日志。复核需保留两处原封存预测可读，预先确认 GPU 0、3 空闲。请在方法目录使用新证据目录。

~~~bash
umask 077
bash scripts/run.sh check --all
review=$(mktemp -d /tmp/backbone-review.XXXXXXXX)
bash scripts/accept.sh "$review"
~~~

本轮未读真实类别、历史类别分片，未启动正式训练，未提交推送。历史分数只按原计划验字节摘要。旧现场、收据、日志和旧验收材料原位保留。等待重新独立复核和主控终审，真值六头复算仍须正式评分后确认。原路径已有 Mutagenicity 日志和报告，公共入口会拒绝覆盖。保留现场时沿用[重跑限制](REPLAY_ACCEPTANCE.md)中获准的新同深度执行副本方案，使用本轮新锁和全新收据。旧边序训练状态不可移植。

## 实测结果

[新锁清单、日志哈希、合成归档摘要和微基准](reports/archive_acceptance.json)。三集 check、preflight、微基准与完整验收退出 0。每集 15 项，合计 45 通过、0 跳过、0 忽略。六份合成归档均通过公共 check、合成 verify 和反例门禁，验收结束后再从磁盘读取并用原版 check_archive 核对 6/6 通过，路径见证据根 recheck.log。每份都有流程内、公共调度合成后端、独立重开三次复算成功标记，原归档日志只含流程内一次。两设备各覆盖 936、1,152、1,152 组预测。边序回放的封存 R0 108/108 逐图全等，含源域的原版 margin 和五种静态特征 144/144 全等。按代表源平均步耗时、200 轮、每臂 12 次、双卡均分估计纯训练约 44.7 分钟，另计读出、推断、复算和排队。
