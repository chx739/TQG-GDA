# V25.1 实现与独立复核记录

2026-12-24，开发实验。本文不代替外部批准或正式实验的复算收据。

- 运行标识为 `v251-dev-20261224-01`，仅限 24369 的两张 RTX 4080 SUPER。实际 PCI、UUID、进程及时间由各任务在运行时写入收据。运行根目录为 `/root/autodl-tmp/v251-20261224-ctrl`，正式快照目录 r1，生产记录在 work 下。
- [Linux R1 快照](implementation_snapshot.json) 的摘要为 `6fbba7786803c8b2c3509b19c596486d9c65830d3c263366ebf073603d581744`，56 项文件与本地逐一相符。Python 3.11.5、torch 2.8.0+cu128、NumPy 2.4.6、SciPy 1.17.1、scikit-learn 1.7.2。数值库单线程，关闭 TF32。gpustat 单独安装于运维目录，不进入训练依赖路径。
- 第一版试验目录 trial1 因模板脚本 formal.sh 仍含 CRLF 被快照检查拒绝。已在新版本内统一 LF。没有执行生产训练。原候选 `77618ba6a25b513eea81cf7db02314b5bc5232590893e7071ae183015f2db3f3` 通过 23 项 CPU 合成测试及完整 CUDA 合成重放。复核发现全局协调器未实际拒读，以及公共归档入口与冻结摘要传参不兼容。R1 仅修订 v251_pipeline.py 和 test_v251_gates.py，其他文件逐项相同。
- R1 再次无标签预检，六套图均核对非类别输入摘要、类别文件拒读及四域索引。25/25 项 CPU 合成检查通过（36.102 秒），包括无关域不变、容量、梯度/JVP、别名、错域、真实 Landlock、隐藏目标标签翻转、主控与公共入口错误凭证拒绝。限制环境下 CPU 子进程的 CUDA 发现告警不影响 CPU 计算。两张卡完成一个全种子、全网格的合成单元，两个独立进程从冻结输入重建 18 张表，逐字节一致（90.473 秒）。
- CPU 日志 SHA-256 为 `a65c028f6fd86982c26bcb8535f00cff3dd8de6d75276c519f334c9acab8c0be`，CUDA 日志为 `cf087e8de68f64d0f9b738cafe0ef5c1486ac015c1fbf36441e3fa26c483dc46`。日志位于控制目录 logs/cpu4.log 和 logs/gpu4.log。外部批准文件摘要为 `408b24de8c45db27c53a802a735d1f2b9de9f9c50584bce01e80e2669371d6e3`。评分仍要求另行核对六份原始封存和全局冻结标识。

## 独立 Tier-1 审查

| 分工 | 结论 | 行号及核验内容 |
|---|---|---|
| /root/tier251math | PASS，R1 数值部分原样继承 | v251_gin.py 26–304，v251_solver.py 15–397，test_v251_gin.py 44–227，test_v251_solver.py 37–194。源域词表、容量一致、四个状态、逐图切线、真实参数写回、阻尼和别名 |
| /root/tier251roles | R1 PASS | v221_role.py 26–157，v221_approval.py 76–109，v251_roles.py 25–373，v251_pipeline.py 61–204，v251_block.py 28–53，v251_evidence.py 10–179。分片隔离、只读模型错域推理、凭证、六单元封存、独立复算 |
| /root/tier251scores | R1 PASS，解除归档入口 HOLD | v251_design.py 55–132，六份登记和网格，v251_metrics.py 69–419，v251_archive.py 66–131，scripts/experiment.py 104–110，test_v251_gates.py 71–157。配对方向、错域、风险分解、全量表格和归档门禁 |

作者分别为 gin251、solve251、metrics251 及主控的接口与权限实现。三个复核上下文均独立于作者及运行者，审计只读源码与证据。主控比对摘要并签发批准，远端独立进程执行。合成验证不能代替正式评分。

## 复现顺序与边界

从仓库根目录按快照还原文件，确认输入和登记指纹。切换到本方法目录，令 PYTHON 指向远端 gda 环境。先运行 `bash scripts/pipeline.sh snapshot`、`bash scripts/run.sh check --all` 及逐划分 preflight。通过受保护的仓库外批准后，分卡运行 pilot，每个试跑包含一个源和三个目标的全部对照及错域推理。用试跑回执的受保护摘要执行 blind，仅补余项。待所有六份收据齐备，才可执行 freeze。另行核准全局摘要后在评分会话逐单元 score、verify，六份匹配后才由公共 formal 入口生成聚合报告。所有目录和批准均须绑定当前运行，封存后不可覆盖。

目标表示几何记录平均余弦。训练使用全部源图，未构造验证集，val 字段为空。不同参考阻尼的搜索格不混用默认参考点的监督差，缺少匹配基线的 B_T 与 B_S−B_T 留空。源端及目标端实际资源应按任务收据和完整 cost.jsonl 核查。
