# V11 数据集登记

| 计划 | 批次 | 每集预测组 | 环境变量 | 数据根目录应包含 |
|---|---|---:|---|---|
| [Mutagenicity](Mutagenicity/plan.json) | A | 1,224 | GRAPHCPF_MUTAGENICITY_RAW | TU 原始文件和键类型 |
| [NCI1](NCI1/plan.json) | A | 1,224 | GRAPHCPF_NCI1_RAW | TU 原始文件 |
| [PROTEINS](PROTEINS/plan.json) | A | 1,224 | GRAPHCPF_PROTEINS_RAW | TU 原始文件和连续属性 |
| [molhiv](molhiv/plan.json) | B | 288 | GRAPHCPF_MOLHIV_RAW | hiv/raw 下原始压缩文件 |

各集的 `host` 统一为 Main 的 3 层 64 维 GINE 与 Mean 读出，随机初始化，源训练 200 轮。A 批另登记 `strong_host`，仅供 Strong 按 `history` 还原本源模型。两轨各续训 100 轮，各自独立的权重与优化器按轨道标识保存。

A 批每集 Main 使用共用配置 `search.grid` 的九格。L1、L3、L10 标记初始学习率，K1、K2、K4 标记 κ 倍率，均保持相同的 α 采样。倍率键中的 K 与类别预算 K=0 相互独立。A 批 Strong 和 B 批 Main 仅使用 L3_K1。`cells` 为 Main 格表，`track_cells` 列各轨格表。默认 Main 键没有前后缀，Strong 对应键统一加 `Strong_`。A 每单元共 26+8 个键，B 为 8 个。计划的 `fits` 仅计实际训练，`replayed_init` 单列复用数，`fit_counts_by_track` 只计续训。

路径由运行环境指定为绝对路径，不搜索回退。TU 历史运行根相对仓库固定。每个计划分别记录原始无类别摘要、公开依赖、身份、方向和输出，TU 私有历史状态及回放文件的摘要与原实验盲清单绑定。molhiv 的公开方向列只保留原表顺序供宏平均，禁止按编号直接结算逐向差。

[设计](../docs/EXPERIMENT_DESIGN.md) · [共用配置](../configs/plan.json) · [仓库登记规范](../../_template/datasets/README.md)

## 通用接口

仓库根目录统一使用 `python3 -B scripts/experiment.py <方法目录名> <动作> [选项]`。模板中的 `scripts/run.sh` 和 `scripts/formal.sh` 是同一入口的简写。调度器不读取图类别、不实现模型，也不能替代独立复核。

## 计划

每个 ID 在 `datasets/<ID>/plan.json` 登记一次。按 [示例](plan.example.json)填写，保留任务、主指标、K、种子、域数、单元数、每单元输出数和对应公开标尺。当前协议面向 K=0 四域任务。多个划分使用不同 ID。

- `pins` 是以仓库为根的公开文件路径到 SHA-256 的映射，至少绑定域索引、共用方法和配置。原始无类别数据和未随 Git 公开的载荷另行登记，由数据集运行器在预检时核验。不得把真实图类别放进 pins。
- `planned` 表示仅登记，不能启动计算。`ready` 表示已配有入口，可在独立复核前做无标签预检。正式执行还需要主控确认授权、独立复核 PASS、审核快照和设备条件。
- 完成后新增 `reports/<ID>/archive.json`，保持运行时计划原样。已有归档首次接入时可登记为 `sealed`，须同时提供归档索引。存在归档的集合禁止重跑。
- `runner` 指向方法内真正的 Shell 流水线，不能填指回公共调度器的包装脚本。由它启动隔离进程、检查硬件和快照、记录正式日志并完成独立复算。共享实现放在方法 src/。需要扩展冻结方法时，新增实现和测试可放在 datasets/ 下共享，避免改动旧快照。

## 跨数据集验收登记

遵循[实验 SOP §4.1](../../../docs/experiment_sop.md)。首次验证使用示例的 `full`，在 `dataset_tests` 写入完整必选集。对已完整验证的冻结方法新增 ID 时默认改填 `incremental`。旧计划原地保留。以下仅示意字段，登记时换成真实证据和可执行的测试路径或 pytest 节点 ID。

```json
{
  "acceptance": {
    "mode": "incremental",
    "baseline": {
      "dataset": "<已完整验证的 ID>",
      "snapshot": "<完整验收快照 SHA-256>",
      "evidence": ["<原测试日志及摘要>", "<独立复核记录>", "<原封存及复算证据>"]
    },
    "changes": ["<变更文件、输入契约及受影响的上下游>"],
    "reuse": ["<未变模块、核对依据与基线用例位置>"],
    "shared_tests": ["tests/test_shared.py::test_new_adapter"],
    "dataset_tests": [
      "tests/test_dataset.py::test_inputs_and_replay",
      "tests/test_dataset.py::test_boundaries_and_scoring",
      "tests/test_dataset.py::test_cpu_smoke",
      "tests/test_dataset.py::test_cuda_smoke"
    ],
    "review_tests": ["tests/test_shared.py::test_new_adapter", "tests/test_dataset.py::test_inputs_and_replay", "tests/test_dataset.py::test_boundaries_and_scoring"]
  }
}
```

- `changes` 覆盖数据、代码、配置、依赖与运行环境的差异。`reuse` 逐项说明基线用例仍适用的理由。可引用已有设计或证据清单，避免复制大段说明。
- `shared_tests` 在同批同路径下测一次，登记共享日志。每个 ID 都要单独执行 `preflight` 和 `dataset_tests`，用该 ID 的配置验证。两个小闭环使用不同私有目录。仅 CPU 的正式方案注明原因并只登记 CPU 路径。用同一测试文件覆盖多项时可直接列文件名。
- `review_tests` 指定独立复核实跑范围，另复跑每集预检。复核者有疑问时扩大范围，不能凭旧 PASS 放行。日志列出实际采集的用例和结果，区分共享、复用和本集实测，记录复核结论。可在 `archive.json` 的 `files` 登记公开日志及摘要。
- `acceptance` 随计划锁入快照，用于派发和审查。公共调度器的 `check` 只核验登记和已有归档，测试由实现及复核会话按清单执行。正式 `units`、`outputs_per_unit` 和审核记录格式保持不变。

## 选择和验收

| 动作 | 作用 |
|---|---|
| `list` | 列出所有登记或所选 ID 的状态。 |
| `check` | 核对登记、公开 pins、归档摘要和日志。只检查已公布证据，不读取原始类别，也不算作独立重评分。 |
| `preflight` | 交给各数据集运行器核验环境与本机资产。 |
| `formal` | 运行审定的 automatic 入口。先检查整批登记和外部路径。已归档数据集显式指定时报错，使用 `--all` 时列明并保留。存在尚未实现的所选集合时整批不启动。 |
| `verify` | 调用独立复算入口并核对逐数据集的成功标志。需要原工作目录、原始资产和外部收据。 |

除 list 默认全选外，必须给出 `--dataset ID`、`--datasets ID1,ID2` 或 `--all` 之一。选择顺序固定，遇错非零退出。未完成的集合可按 ID 单独处理，不覆盖失败现场。

正式运行和复算用 `--review /绝对路径/审核记录.json` 传入仓库外记录。每个 ID 独享一个收据路径。正式运行前父目录必须存在，收据目录必须是新路径。首次运行无须填写 `blind_sha256`，重验时从外部已保存的摘要填写。切勿在启动时取当前值代替审核记录。

```json
{
  "DatasetA": {
    "snapshot": "<复核通过的 SHA-256>",
    "digest_dir": "/absolute/private/receipts/DatasetA",
    "blind_sha256": "<复算时的外部盲摘要>"
  }
}
```

每个子进程的工作目录为方法根目录。调度器传入 `GRAPHCPF_DATASET`、`GRAPHCPF_PLAN`、单线程和确定性环境。流水线应严格按选定 ID 与对应计划运行，不能回退到其他集合。正式快照必须覆盖实际执行的调度、计划、实现及科学依赖，复核时也记录公共入口版本。

```text
bash <runner> preflight
bash <runner> automatic --snapshot <sha> --digest-dir <新路径>
bash <runner> verify --snapshot <sha> --digest-dir <原路径> --blind-sha256 <外部摘要>
```

正式入口独占创建 logs/<ID>/run.log，顺序记录 SOURCE READY、BLIND FREEZE、SCORED 和 INDEPENDENT VERIFY。最后两项包含相同摘要、units 和 predictions，末项含 rescored=True。核查归档时 `archive.json` 的 `reports` 指向报告目录，`log` 指向运行日志，`snapshot`、`blind_sha256`、`diagnostic_sha256` 分别来自审核快照与两份清单。额外证据登记在 `files` 中，均以方法目录为根。评分清单保存 `blind_sha256`、`units`、`predictions` 以及 `files` 中各评分报告的相对路径与摘要。
