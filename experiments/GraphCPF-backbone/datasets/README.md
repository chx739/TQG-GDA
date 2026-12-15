# 三集 Edge Shift 登记

| 数据集 | 参考 | 复用 | 新训 | 每单元输出 |
|---|---|---:|---:|---:|
| [Mutagenicity](Mutagenicity/plan.json) | Table 22 | 24 | 24 | 26 |
| [NCI1](NCI1/plan.json) | Table 20 | 12 | 48 | 32 |
| [PROTEINS](PROTEINS/plan.json) | Table 18 | 12 | 48 | 32 |

三集共享[同一设计](../docs/EXPERIMENT_DESIGN.md)。公共 pins 相对仓库根目录。raw_root_env 指向含 TU 原始文件的目录。private_sha256 按骨干键和仓库相对路径锁定历史载荷，私有文件不随 Git 分发。校验必须逐文件执行，禁止搜索回退。历史类别和已评分结果不作为拟合输入。

新对照采用完整验收。按设计第 5 节第 3、4 项复核共享数学、各集身份和历史回放、CPU/CUDA 合成闭环与隔离。实施前核对原始 4 个域索引的有序图号和训练打乱方式。每个数据集分别保留快照、盲收据、评分收据、日志和报告，公共入口的登记检查不代表执行验收。
