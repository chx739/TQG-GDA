# GraphCPF v2 scale-tune

同一 Mutagenicity Edge Shift 四域划分上的源侧调参、纯宽度对比和锁参迁移。每个正式阶段覆盖 12 个方向、种子 0/1/2，目标训练标签预算为零。正式运行已完成，三个盲阶段各 36 单元，独立复算全部通过。[预注册](docs/EXPERIMENT_DESIGN.md)

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| 1A | 历史 64 维 GINE、私有源图和源标签 | 两次全局选择和 26 个候选完整折记录 |
| 1B | 64 维历史主干和 Mean 头、外部 CV 摘要 | 锁参 B/C、固定轴敏感性、64 维默认协议 B/C 和 B_var 桥接、双向换权和投影 |
| 2 | 源标签和固定特征 | 12 个 128 维 GINE 与 Mean 头、A0、Mean、方差对照、默认 B/C |
| 3 | 第 2 阶段外部摘要、外部 CV 摘要 | 原样锁参的 128 维 B/C、双向换权和投影 |

## 正式结果

- 源域 CV 锁定 γ_R=0、100 epochs、λ=0.1、wd_psi=1e-4。64 维锁参 C 达到 **73.516% ACC / 79.684% AUC / 0.69529 NLL**。
- 同默认协议下，扩到 128 维使 Mean 底座 ACC 下降 0.981 pp，目标输入的 C−B 增量提高 0.213 pp，最终 C 下降 0.248 pp。
- 128 维锁参 C 达到 **72.804% ACC / 78.836% AUC / 0.84756 NLL**。相对同宽默认，ACC 差区间跨零，NLL 增加 0.06432 nat。

[独立分析](reports/ANALYSIS.md) · [运行日志](logs/run.log) · [CV 锁定记录](reports/stage1a/cv_lock.json)

## 检查与复现

使用 Linux Landlock 和包含 PyTorch、NumPy、SciPy、pytest 的 Python。运行入口默认使用本机 `bfn4jet` 解释器，可用 `GRAPHCPF_PYTHON` 指定。独立复核期间可执行以下无标签检查和合成测试。

```sh
scripts/run.sh preflight
scripts/run.sh formal --dry-run
nvidia-smi
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m pytest -v -s -p no:cacheprovider tests/test_graphcpf_v2_scale_tune.py
```

正式入口在审批之后运行。摘要目录必须是仓库外的新绝对路径。正式脚本记录空闲卡状态、阶段耗时、CV 摘要、三个独立盲摘要以及每阶段评分复算结果。

```sh
scripts/run.sh formal --approved --digest-dir /absolute/external/new-scale-tune-digests
```

按阶段运行时，先执行四次 `prepare-graphs --source N`，再执行四次 `prepare-source --source N`。图准备进程对原始图级标签执行实际拒绝探测，按源写入无标签图分片。标签准备进程按固定域索引只读本源记录，生成权限为 0600 的分片。CUDA 每源只看对应物理卡 M0→0、M1→1、M2→2、M3→3。各 worker 写入独占目录，并在同目录执行原子替换。

```sh
scripts/run.sh stage1a-cv --device cuda
scripts/run.sh stage1b --device cuda --cv-sha256 "$cv"
scripts/run.sh stage2 --device cuda
scripts/run.sh stage3 --device cuda --cv-sha256 "$cv" --stage2-sha256 "$two"
```

从外部记录读取 `CV LOCK stage1a` 和各 `BLIND FREEZE` 行的摘要。评分和验证各启动一个新进程，先检查传入摘要、对象库存和依赖，再打开目标标签。每次验证从封存 logits 独立重算，逐字节比较四项评分产物。

```sh
for action in score verify; do
  scripts/run.sh "$action" --stage stage1b --blind-sha256 "$one" --cv-sha256 "$cv"
  scripts/run.sh "$action" --stage stage2 --blind-sha256 "$two"
  scripts/run.sh "$action" --stage stage3 --blind-sha256 "$three" --cv-sha256 "$cv" \
    --stage1b-sha256 "$one" --stage2-sha256 "$two"
done
```

## 目录与统计口径

- `reports/stage1a/cv_lock.json` 保存两次选择的逐源、逐种子、逐折 ACC 和 NLL，以及锁定配方。
- `reports/stage1b/`、`reports/stage2/`、`reports/stage3/` 保存各自的盲清单、评分清单、逐单元及分层统计与自动报告。
- `results/` 保存私有输入、模型快照、逐图盲 logits 和诊断分布。
- `configs/plan.json` 固定输入与历史锚点。`logs/unit_tests.log` 保存合成和无标签检查证据。

64 维桥接和 128 维默认配方均设关系权重 AdamW 衰减为零。历史默认同时衰减关系权重和条件 MLP。宽度对比同时给出同协议差和相对历史差。调参敏感性固定其余锁参，覆盖 A1 的其余 gamma 点和 A2 的其余 lambda 点。两个交换条件分别固定表示和权重，单元报告还含方差平行/正交和源常量偏置的反事实。配对指标采用 2,000 次按源检查点的重采样，包含宏、尺度上下行、逐源和逐方向的区间与胜平负。DisRFM E/H/S 距离为不同协议下的 ACC 差。
