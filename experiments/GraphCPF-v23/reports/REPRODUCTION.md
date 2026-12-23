# V23 · 运行预算、归档核验与复现

[实验分析](ANALYSIS.md) · [证据与收据](EVIDENCE.md) · [实验登记](../docs/EXPERIMENT_DESIGN.md) · [同卡并发记录](../ops/README.md)

本页区分三件事。**评分复算已通过**，指独立评分进程读取同一批盲预测，生成逐字节相同的指标表。**训练成本**按成功任务的日志与代码调用核算。**从零重训**仍需要原始 TU 数据、Linux 环境和新批准，本轮没有另做一次全量重训或独立确认集实验。

## 1. 实际执行与重合

| 范围 | 源预热 | 续训 | 方向预测向量 |
|---|---:|---:|---:|
| main，5 种子 | 120 | 960 | 1,440 |
| sweep，2 种子 | 192 | 1,680 | 2,160 |
| 实际合计 | 312 | 2,640 | 3,600 |
| 两轮重合 | 48 | 384 | 576 |
| 按相同科学设置去重 | 264 | 2,256 | 3,024 |

- **核算依据。** 三机的 blind 和 width12 日志共 120 个互异的「划分、源域、种子」包。每包运行一个主实验源任务。前两个种子还各运行四个搜索源任务。两组调度日志共 312 条 SOURCE 记录，已按划分、源域、种子和配方整理为 [264 行源模型表](provenance/source_inventory.csv)。其中 executions 为实际次数，source_controls 指预热后可在三个目标复用的源侧模型数。每次预热、续训、独立目标预测的边界见[训练入口](../src/dispatch.py#L125-L155)与[实验臂枚举](../scripts/run_graphcpf_v23.sh#L85-L107)。
- **主实验。** 每个源和种子组合只做一次预热。src、proxy 各续训一次，target、iso 各在三个目标上分别续训，共 8 次，四臂各输出 3 个方向。全程使用一个无扰动 EMA 模型进行单次推理。
- **搜索。** 每个源和种子共用四种训练配方。4 个纯源模型和 1 个 proxy 各续训一次，9 个 target 和 1 个 iso 各有 3 次方向续训，共 35 次，15 个输出臂各 3 个方向。续训数按已完成的源记录、分臂规则和完整输出计，不代表等量的计算时间。纯源臂省去额外响应和扰动前向。
- **重复核对。** 每划分的 main 和 sweep 共享 3405、3406 下的 r0 纯源及 main 三个辅助臂。按配方、配置、臂、方向和种子对齐，六划分共 576 行 `per_seed.csv` 的全部字段一致。去重成本只扣相同任务，不能据此把两轮的训练开销合并为一次。未追加 confirm、折验证、校准模型、集成或补跑。早期合成测试、预检及身份检查的返工不计作真实训练。

## 2. 统一网络与参数量

下表每格为「源域词表大小 / 单个 GIN 的参数总数」。同划分同源的种子和配方共享参数形状。模型计数包含固定的 OOV 零行，不叠加优化器状态、训练用 EMA 副本或求解临时变量。

| 划分 | 源域 0 | 源域 1 | 源域 2 | 源域 3 |
| --- | ---: | ---: | ---: | ---: |
| Mutagenicity Node | 14 / 102532 | 11 / 102148 | 12 / 102276 | 13 / 102404 |
| Mutagenicity Edge | 13 / 102404 | 12 / 102276 | 12 / 102276 | 13 / 102404 |
| NCI1 Node | 26 / 104068 | 21 / 103428 | 22 / 103556 | 23 / 103684 |
| NCI1 Edge | 25 / 103940 | 17 / 102916 | 24 / 103812 | 26 / 104068 |
| PROTEINS Node | 3 / 101124 | 3 / 101124 | 3 / 101124 | 3 / 101124 |
| PROTEINS Edge | 3 / 101124 | 3 / 101124 | 3 / 101124 | 3 / 101124 |

参数个数为 100612 + 128 ×（词表大小 + 1）。每次部署包含一套三层宽度 128 的网络和 384→1 分类头，无按图规模切换的子网。嵌入层仅查询输入中出现的行，表中给出整网存储量，未统计每批实际触达的嵌入行数。不同划分间的数量差异来自源内词表。连续值和掩码的投影宽度统一。源约束的 12 个试探分量在训练时求解，推理时移除。

## 3. 静态核验

三端 Linux 的 [54 项文件清单](provenance/R2.sha256) 相同，清单本身的 SHA-256 为 `9f77cc25c524351fbb5e5f1d968762f6da7479f7d3f2edf45256773a47370e3e`。其中包含 V22.1 的输入登记、隔离与批准辅助代码、24 个公开划分索引、V23 计划以及代码。归档后的整个项目包含新增报告，不能直接用整个 Git 目录替代 r2。

在 Git 仓库根目录可离线检查文件与收据。下面的命令只读文档和已公开的汇总文件，不需要真实图、目标标签或 GPU。原清单中的方法 README 是运行时版本，示例 JSON 的原件使用 CRLF，均从 provenance 读取。原评分表保留 CSV 写出器的 CRLF 字节，[局部 Git 属性](../.gitattributes)防止检出和提交时改写。

```bash
python3 -B - <<'PY'
from pathlib import Path
import hashlib, json

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

method = Path("experiments/GraphCPF-v23")
reports = method / "reports"
prov = reports / "provenance"
manifest = prov / "R2.sha256"
assert sha(manifest) == "9f77cc25c524351fbb5e5f1d968762f6da7479f7d3f2edf45256773a47370e3e"
original = {method / "README.md": prov / "README.md.r2",
            method / "datasets/plan.example.json": prov / "plan.example.json.r2"}
for line in manifest.read_text().splitlines():
    expected, relative = line.split("  ", 1)
    path = Path(relative)
    assert sha(original.get(path, path)) == expected, path
for site in ("dual", "lab", "single"):
    root = reports / site
    first = json.loads((root / "score/receipt").read_bytes())
    second = json.loads((root / "verify/receipt").read_bytes())
    assert second.pop("rescored") is True and first == second
    assert first["release"] == "3fa6ccf26b7dedd88a1e78a42b2660736d089d52e78edcc107a1709d5f950fc2"
    assert len(first["hashes"]) == 12
    for relative, expected in first["hashes"].items():
        assert sha(root / "score" / relative) == expected, relative
print("54 snapshot files and 36 result tables verified")
PY
```

## 4. Linux 执行与复现条件

1. 原部署目录 D 下包含 `r2/`、`datasets/`、`deps/`、解释器 `py`、私有目录 `work/` 和 `logs/`。还原 r2 时仅按清单相对路径放置文件，并将上节两份原件放到清单指定的路径。各 TU 原始文件和索引摘要取自 [V22.1 划分登记](../../GraphCPF-v22-1/datasets/)。日志中的合成评分仅用于接口测试。
2. lab 使用 Python 3.12.4、PyTorch 2.5.1、NumPy 1.26.4、scikit-learn 1.5.1，另两机使用 Python 3.11.5、PyTorch 2.8.0、NumPy 2.4.6、scikit-learn 1.7.2。精确版本与核验退出状态见 [lab](lab/run.log)、[dual](dual/run.log)、[single](single/run.log)。硬件和包版本与数据集绑定，比较限定在同一划分内。数值库单线程，训练启用确定性选项。
3. [调度器](../src/dispatch.py)将主机名、运行号、快照与仓库外批准绑定。复现需重新申请适用环境的批准，迁移主机或改动配置按 SOP 分级复核。不能仅复制历史摘要获得权限。原脚本的 all、fit、score 以及模板的 run.sh、formal.sh 均未用作本轮正式入口。
4. 每端先做无标签 pre、合成 CPU/CUDA 测试并检查 Landlock 拒读。在批准和空闲卡检查通过后，由远端 tmux 在 D 以 `PYTHONHASHSEED=0 ./py -uBsP r2/experiments/GraphCPF-v23/src/dispatch.py launch <本机批准摘要>` 启动。追加调度器置于 r2 外，仅对原队列扩并发，见[追加复核](../logs/review-9f77cc25/width12-review.md)。
5. 每个划分须有 240 个 main 和 360 个 sweep 预测向量。三端全部封存后才签发联合放行。评分与复算使用上述调度器的 `score <本机批准摘要> <联合放行摘要>`、`verify <本机批准摘要> <联合放行摘要>`，分别独立启动。归档仅含聚合指标、必要日志和摘要，外部批准原件与真实数据保留在控制端或各执行主机。
