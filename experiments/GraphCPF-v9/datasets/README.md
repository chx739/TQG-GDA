# 首轮数据集登记

| ID | 数据集代码 | 域前缀 | 公共计划 | 运行器 | 验收 |
|---|---:|---|---|---|---|
| Mutagenicity | 0 | M | [plan.json](Mutagenicity/plan.json) | [ready](../scripts/pipeline.sh) | full |
| NCI1 | 1 | N | [plan.json](NCI1/plan.json) | [ready](../scripts/pipeline.sh) | full |

两集共用 [算法配置](../configs/plan.json)和[设计](../docs/EXPERIMENT_DESIGN.md)。公开 pins 由仓库根目录解析，运行器另按环境变量定位 TU 原始目录，逐项核验 raw_sha256。private_sha256 以仓库根目录为相对起点，列出唯一允许复用的历史载荷。私有文件不随 Git 分发，运行时必须检查字节与原归档承诺一致。

公共登记工具只执行计划与已发表证据的检查。实现时按[统一入口契约](../../_template/datasets/README.md)逐集运行完整预检、共享数学测试、每集 CPU/CUDA 合成测试及独立复核。完整验收命令与证据见[交接说明](../ACCEPTANCE.md)。首次正式运行前锁定全部共享与分集文件，不从检出时的现值替换已有摘要。后续阶段使用独立 ID 和收据。
