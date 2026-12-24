# V25.1 封存、复算与后审

2026-12-24，开发探索，运行 `v251-dev-20261224-01`。主方法 S01，对照 S00。实验仅在双卡 RTX 4080 SUPER 主机 24369 上运行。实验结束后，用户另行授权推送至 GitHub 的 GraphCPF 分支。详见[实现复核及复现入口](IMPLEMENTATION_CHECKS.md)和[快照文件清单](implementation_snapshot.json)。

## 过程和凭证

- 一台主机，两张实际物理卡，身份、任务起止时间及 PID 均在各划分的 jobs.csv。生产目录为 `/root/autodl-tmp/v251-20261224-ctrl/work/v251-dev-20261224-01`。外部批准材料与评分放行凭证保存在控制目录，未并入仓库。
- 实跑前六项无标签预检、25 项 CPU 合成测试、完整双卡合成流程通过。三个独立复核分项均通过，R1 含两项门禁修订。双卡队列正常退出，巡检到队列完成后自行结束。
- [原始收据核对](../logs/evidence/audit6.log)按划分验证试跑与整单元原件一致、收据完整、主机与快照相符、拒读记录有效及生产任务退出码为零。每单元 5 份准备、20 份训练、60 份适配、60 份错域，共 870 份收据。无生产重试、求解失败或回退。
- [盲封日志](../logs/evidence/freeze.log)记录协调器的 Linux Landlock 实际拒读，覆盖 3 个原始类别文件和 24 份类别分片。核对全部 6 个原件、全局清单和 60,840 个预测键后，主控另签评分放行。独立评分与复算使用不同进程，不把既有得分挂载给复算进程。
- [评分与复算原始汇总](../logs/evidence/indscore.log)六项均为 `units=60 predictions=10140 rescored=True`。每个划分的 18 张评分表逐字节相同，共 108 张。其中网格每项 135 个配置、1,620 行方向统计及 8,100 行方向种子记录。签署六份复算收据的摘要后，通过 [formal 与 check](../logs/evidence/handoff.log)。每项的 run.log 是归档时生成的里程碑摘要。实际运行日志按 pilot.log、blind.log、score.log 和 verify.log 单独保留。
- 只取回小型汇总、逐方向与种子表及必要日志。原始图、逐图预测、模型、标签分片与运行缓存均未加入实验目录。正式评分表格与收据保持原样，作者撰写的分析及事后展示表与评分表分开保存。

| 文件或阶段 | SHA-256 |
|---|---|
| Linux 实现快照 | `6fbba7786803c8b2c3509b19c596486d9c65830d3c263366ebf073603d581744` |
| 主控批准 approval.json | `408b24de8c45db27c53a802a735d1f2b9de9f9c50584bce01e80e2669371d6e3` |
| 原件索引 originals.json | `af5e2160fc84360d29f0386ad2d562aec187dd7cebbf0e9cc3c2a1c20ac9c262` |
| 联合盲封 global.json | `3d3bb80912c5d0ea14d9a17eda9d08b7026156fbfac119e73b5eb6706259e096` |
| 独立评分放行 release.json | `d66ab4d22bacfb35d571f55a7c29c5fc98e654292897446a7f2569aee1be63b2` |
| 复算凭证 verified.json | `2621d4fb1e894334fe005a1d90e0160f4887e26450d7bf3aa88b5f0bc194395e` |
| formal-review.json | `5a1bc22be9f95f64ccafd7e21305d80fc2cdeed86d5b808249cca06477c07be6` |
| 首批传输 aggregate.tgz | `7266ab4e36ae6c8383acd828cba9a2aa30b7fe2c7076d68249ced6d7c3dae385` |

## 每个划分的原件

| 划分 | 单元盲封 SHA-256 | 独立复算收据 SHA-256 |
|---|---|---|
| [Mutagenicity Node](Mutagenicity_node/archive.json) | `8d8a9fd054009eddaaf54226b717c54d3f34006cc92dec9c3541327a2bd987bc` | [`b19ebb8e2f14a34c093a59dde056067e70da79b3de7665534d9881c7b7ee03c7`](Mutagenicity_node/verify.json) |
| [Mutagenicity Edge](Mutagenicity_edge/archive.json) | `c4139cee4575b49c865231337beb8b6c1f8d8f5f8d151607729b593dfdc849c4` | [`b94a8378b90db0a9bb443b37f147b2010b597aa2ce9ab4d97dd5e87c33812da1`](Mutagenicity_edge/verify.json) |
| [PROTEINS Node](PROTEINS_node/archive.json) | `e0e2dd291c51ddb78116c2ffafeace9507621bb42749c69e44d32c6a84b097a0` | [`a6e0add35cfc24fdd693b0bcdadd79b4a240057c82babdf8cebaa9b16a8240f5`](PROTEINS_node/verify.json) |
| [PROTEINS Edge](PROTEINS_edge/archive.json) | `0bcf86f266e070c9ebe2a725f81bbbf137788bd552a8f4c1f51e7620618711dc` | [`25556f13f3eae490727320cf9af6aedf3c3408a11f5a9c2e806021c9d7c8a2a4`](PROTEINS_edge/verify.json) |
| [NCI1 Node](NCI1_node/archive.json) | `90741cb93bd2b3e620db12476ad92742e4ed0a2dbf1af14917314256499f4072` | [`97c3de161243dc1c7f55d5e3bef79268d5b897d1d23108854fdf1d6528f0ab05`](NCI1_node/verify.json) |
| [NCI1 Edge](NCI1_edge/archive.json) | `c989f498009446a6b872784e5bba36419c1877b5d19a561c127f88fe2cd92c79` | [`cad2fe02bbca4a7907bd2a50a75f3fd654287bd4dbabf08ae7a0f405a3beba7a`](NCI1_edge/verify.json) |

## 后审与复现边界

独立后审会话 `/root/post251` 只读核查六项归档、运行日志、拟合去重、对照、全量表格与预注册结论，未发现阻塞开发探索归档的问题。另一只读会话 `/root/interpret251` 复核了目标独立价值、主干贡献、NCI1 原稿及 PROTEINS 退化。外部凭证原件由主控核验。复算确认冻结预测可以产生相同表格，不证明真实模型重训会逐位相同。

归档后在同一远端新建 cleanroom 和独立 HOME，仅复制 56 份快照文件，逐项验证摘要并复核快照。清空继承环境后显式传入运行路径、设备库、单线程和确定性选项，禁用 CUDA 缓存。用两张空闲卡从合成输入重建全流程，119.127 秒通过，18 表复算一致，见[干净目录重放日志](../logs/evidence/clean.log)，摘要 `5d993b4e0324e5141c0cb2b14b232387b99f5c199a9176b31e41696b8c03bf2f`。沿用原 gda 软件环境，未独立安装系统依赖，也未再次从头拟合真实数据。没有未参与开发的确认集。

## 核查入口

[实际成本](COSTS.md)逐划分列出拟合、求解、前向、复用、参数量与资源。每个方向的原始配对结果、数值条件、DisRFM 表号与摘要索引参见[总表](SUMMARY.md)。解盲后按已验证表进行的逐源去除、固定阻尼比较及图表整理均不改变正式成绩。自定义汇总、解释性文字、合成日志和手交后新增的文档不计入 18 张评分表。
