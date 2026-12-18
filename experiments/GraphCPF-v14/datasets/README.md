# 数据集登记和执行接口

仓库根目录统一使用 `python3 -B scripts/experiment.py <方法目录名> <动作> [选项]`。模板中的 `scripts/run.sh` 和 `scripts/formal.sh` 是同一入口的简写。调度器不读取图类别、不实现模型，也不能替代独立复核。

## 计划

每个 ID 在 `datasets/<ID>/plan.json` 登记一次。按 [示例](plan.example.json)填写，保留任务、主指标、K、种子、域数、单元数、每单元输出数和对应公开标尺。当前协议面向 K=0 四域任务。多个划分使用不同 ID。

- `pins` 是以仓库为根的公开文件路径到 SHA-256 的映射，至少绑定域索引、共用方法和配置。原始无类别数据和未随 Git 公开的载荷另行登记，由数据集运行器在预检时核验。不得把真实图类别放进 pins。
- `planned` 表示仅登记，不能启动计算。`ready` 表示已配有入口，可在独立复核前做无标签预检。正式执行还需要主控确认授权、独立复核 PASS、审核快照和设备条件。
- 完成后新增 `reports/<ID>/archive.json`，保持运行时计划原样。已有归档首次接入时可登记为 `sealed`，须同时提供归档索引。存在归档的集合禁止重跑。
- `runner` 指向方法内真正的 Shell 流水线，不能填指回公共调度器的包装脚本。由它启动隔离进程、检查硬件和快照、记录正式日志并完成独立复算。共享实现放在方法 src/。需要扩展冻结方法时，新增实现和测试可放在 datasets/ 下共享，避免改动旧快照。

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
