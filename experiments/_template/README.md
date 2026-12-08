# <EXPERIMENT_NAME>: <实验中文标题>

> 新建实验时直接复制本模板目录：`cp -r experiments/_template experiments/<EXPERIMENT_NAME>`，随后替换所有 `<...>` 占位符并删除不再需要的 `.gitkeep`。

## 1. 实验概述

- **研究问题**：<一句话说明本实验要验证或证伪的核心假设>
- **数据集与划分**：<如 Mutagenicity Edge Shift，4 域 12 方向 × 3 种子>
- **主干与协议**：<如 3 层 `global_add_pool` GINE，目标标签预算 `K=0`，Linux Landlock 盲封存>
- **外部社区标尺**：<如 DisRFM Table 22，见 `../../docs/disrfm_baseline.md`>

## 2. 核心结论摘要

- **总体判定**：<待完成 / 通过 / 未通过推进门槛>
- **盲封存 SHA-256**：`<待填入>`（核验状态：`rescored=True`）

| 方法 / 对照 | 宏 ACC (%) | 宏 AUC (%) | 宏 NLL | 相对主基线 ΔACC | 距 DisRFM-S |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0（源头） | — | — | — | — | — |
| B1（源 CE） | — | — | — | — | — |
| 完整方法 | — | — | — | — | — |

## 3. 目录结构（标准深度学习实验仓库规范）

```text
<EXPERIMENT_NAME>/
├── README.md          # 实验入口：目标、核心结论、复现命令与目录索引
├── .gitignore         # 忽略 results/ 等大产物与临时文件
├── docs/              # 研究构想与预注册设计（IDEA.md、EXPERIMENT_DESIGN.md）
├── src/               # Python 核心代码（模型、算法、数据、训练、评分、隔离）
├── scripts/           # Shell 运行脚本（run.sh 等）
├── configs/           # 配置文件与无标签资产锚点（plan.json / *.yaml）
├── tests/             # 单元测试与合成数据闭环测试
├── logs/              # 单元测试明细日志（pytest -v -> unit_tests.log）与正式运行里程碑日志（run.log，禁进度条刷屏）
├── reports/           # 追踪入库的报告与封存摘要（ANALYSIS.md、REPORT.md、*_manifest.json、results_aggregate.json）
└── results/           # 运行时生成（.gitignore 忽略）：检查点、源分片、预测张量等大体积产物
```

## 4. 快速运行与测试

在 `experiments/<EXPERIMENT_NAME>/` 目录下执行：

```bash
# 1. 运行单元测试并保存明细日志（禁止打开真实目标标签）
PYTHONPATH=/home/hxchen/anaconda3/lib/python3.12/site-packages \
  /home/hxchen/anaconda3/envs/bfn4jet/bin/python -m pytest -p no:cacheprovider -v tests/ | tee logs/unit_tests.log

# 2. 正式运行并保存阶段里程碑日志（先用 nvidia-smi 确认空闲 GPU）
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh <stage> 2>&1 | tee -a logs/run.log
```

## 5. 关键文档

- [研究构想 (IDEA.md)](docs/IDEA.md) · [预注册设计 (EXPERIMENT_DESIGN.md)](docs/EXPERIMENT_DESIGN.md)
- [独立分析报告 (ANALYSIS.md)](reports/ANALYSIS.md) · [客观台账 (REPORT.md)](reports/REPORT.md)
