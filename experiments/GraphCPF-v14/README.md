# GraphCPF V14 · 从图中属性的排列估计目标标签矩

**v1.4 · ready · 仅运行 S 轨，待复核及手动启动。60 单元 × 86 键 = 5,160 组预测。**

[预注册设计](docs/EXPERIMENT_DESIGN.md) · [方法原稿](docs/GraphCPF_V14_Graph_Label_Moments_CN.md) · [算法与输出清单](configs/plan.json) · [Mutagenicity 登记](datasets/Mutagenicity/plan.json) · [数据集接口](datasets/README.md) · [实验 SOP](../../docs/experiment_sop.md)

## 结果与证据

| 数据集及划分 | 主指标 | 预注册主比较与区间 | 公开参照（DisRFM Table 22） | 复算状态 | 证据 |
|---|---|---|---|---|---|
| Mutagenicity Edge Shift（12 方向 × 5 种子 = 60 单元，S 轨） | ACC (%) | 待运行（主链：`S_Full − S_E37`） | DisRFM-H `74.32%` / DisRFM-S `74.68%` | 未运行（`ready`） | [预注册设计](docs/EXPERIMENT_DESIGN.md) |

## 实验要点

- **核心机制**：冻结纯源图分类器得到 $p_0$（CPU FP32 编码后转 FP64 R1 读出与 LR），以无权最短路相对排位构造两通道属性排列探针 $A_1, A_2$，源端 4 折折外标定 $W=\Phi B + Y d^\top + E$，目标批无标签反推 6 维标签矩 $\mathbb{E}_T[\phi Y]$，经源收缩 $\alpha$ 与目标信噪比截断后分两步更新——先调平均概率（`Level`），再保均值重排（`Shape`）。
- **强源宿主**
  - **S 轨（强源主轨，对齐 V14 原稿）**：3×64 GINE（3 类键，`MeanMax` 预训练，R1 Mean + L-BFGS-B 逻辑回归），报告 `E1` 与 `E37`（主宿），共 86 键/单元。
- **合规超参搜索**：固定默认 `Full`（`H14`）为唯一确认性主输出；另按 `(track, source, outer_seed)` 在源内切分（中 75% `H` vs 两端各 12.5% `Vlow/Vhigh`）生成 20 个锁记录（40 个宿主选择：`S-E37`/`S-E1` 各 20 个）产出 `Tuned`，评分后附 27 格事后诊断上界。
- **单机资源**：单张 **NVIDIA GeForce RTX 4080 SUPER（32,760 MiB）** 多进程并发（默认 `W_gpu=12, W_cpu=8`）+ 17 vCPU，全部数据与私有产物存于 `/root/autodl-tmp/`，不设 175 分钟软截止与放行前微基准，提供独立启动脚本供手动挂跑。

## 登记检查（无 GPU / 无标签）

```bash
bash scripts/run.sh list
bash scripts/run.sh check --all
```

## 人工启动

在本目录执行 `bash scripts/launch_mutagenicity.sh --dry-run` 核对快照、GPU 和路径。独立复核及终审通过后，再用新运行标识启动。

```bash
tmux new -s v14 'bash scripts/launch_mutagenicity.sh --gpu-workers 12 --cpu-workers 8 --run-id run01'
```

执行摘要见 `scripts/snapshot.sha256`，快照不含摘要文件本身。训练、评分和独立复算的日志在 `logs/Mutagenicity/run.log`。外部审核记录和收据存放在 `/root/autodl-tmp/v14_receipts/`。单测另需 pytest，正式运行不依赖 pytest。
