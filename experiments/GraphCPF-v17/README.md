# GraphCPF v17（HOLD）· 类条件掩码属性预测（历史开发诊断记录）

> [!CAUTION]
> **HOLD / 历史开发诊断记录警示（事后独立 Codex 审计定级为 `HOLD`，仅作开发诊断存证，不作正式放行证据）**
>
> 经全新上下文独立 Codex 归档前只读审计（`gpt-6.3-astra`，会话 `ctx_2472f203a34f`，核验 13/13 快照哈希、全部源码与 CSV），本目录定级为 **`HOLD`**，**保留原始封存与汇总作为历史开发诊断记录，不得作为已通过现行 SOP v3 正式放行的主实验或独立确认证据**：
> 1. **缺少运行前独立源码前审与仓库外批准凭证**：本实验直接执行了用户提供的预注册脚本 [run.sh](run.sh)（运行前在远端通过 CPU `check` 及单机 CPU `harness.py` 一轮 `smoke`），运行前未完成现行 SOP v3 要求的独立 Codex 逐行源码前审与仓库外签批凭证；远端原始逐种子收据、`blind_manifest.json` 与 `results_aggregate.json` 未入库，本地 [seals/verify_evidence.txt](seals/verify_evidence.txt) 仅为远端日志摘录。
> 2. **继承自 V3 的源规模特征分支与数据集家族重合**：审计未见目标真类进入训练损失，亦未见跨四域 `lab.max()+1` 动态建表，但继承的 `src/methods_v3.py`（L280–281、308–315）按 `floor(4 * n_source / 5) >= 512` 决定字典半径（Mutagenicity 与 NCI1 取 `0/1/2` 跳，PROTEINS 仅取 `0/1` 跳），影响所有臂的 `Pre / Final`（不影响 `Direct A`），尚缺固定半径常开/常关反事实对照；另 `src/pipeline_v3.py`（L60–105、470）采用固定词表规模与 500 图界限轮数（M/N 200 轮、P 60 轮，设计稿 §3.1 已登记），且缺少 SOP §3.5 三类通用性单测与同预算单模型/仅校准完整对照。
> 3. **开发划域历史与结果定性**：本批 72 个方向已有多轮历史开发记录；实验结果本身未显示类条件目标补全带来稳定额外判别收益（6 组 `Direct A ΔAUC vs src_completion` 中 5 项微负 `-0.027 ~ -0.001 pp`、仅 NCI1 Node 微正 `+0.000033 pp`；Final ACC 仅在 NCI1 Edge 上微超三组对照 `+0.002 ~ +0.011 pp`，其余 5 项均未超过全部匹配对照）。

> **研究问题**：在同一张无标签目标图上遮蔽部分节点属性，用源端拟合的两类条件岭回归器预测隐藏属性摘要，再以冻结源分类头的类别概率混合两类预测、用混合预测与真实隐藏属性的观测误差更新 GINE 后两层，检验该目标信号能否在严格 $K=0$ 下改善图级分类表征（[预注册设计](docs/GraphCPF_V17_Design_CN.md)）。两台服务器共 8 个数据集×划域在远端日志中均记录 `BLIND FREEZE` 与 `INDEPENDENT VERIFY ... rescored=True`。

---

## 一、核心结果总览（逐数据集 × 划域，12 方向 × 5 种子等权宏 ACC %）

按 [实验 SOP v3](../../docs/experiment_sop.md) §6 逐数据集逐划分独立列示，不合并不同数据集计算正式总分（`reports/all_main/SUMMARY.md` 与 `leaderboard.csv` 为脚本原件，其跨集均值仅供核对历史原貌，**禁止作为跨数据集正式比较依据**）；与 [DisRFM](../../docs/disrfm_baseline.md) 原文印刷表为跨协议点差（胜负按未舍入精度，平局数为 0）。`source_ce` 与 `src_completion` 仅在新增适配阶段不引入目标域属性监督，部署阶段仍共用 V3 目标图推理规则，不称全流程纯源。

### 1. Edge Shift（对照 DisRFM Tables 22 / 20 / 18）

| 数据集 | 性质 | 远端复算记录 | DisRFM-H | V3 基线 | **V17 主配方** | `source_ce`（无目标适配） | `src_completion`（源替代适配） | `shuffled`（打乱类） | V17 ΔV3 / Δsrc | V17 ΔH · 胜 H | Direct A ΔAUC (vs V3 / vs src) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mutagenicity | 开发诊断 (`HOLD`) | `rescored=True` | `74.32` | `73.51` | **`73.04`** | `73.09` | `73.11` | `73.09` | `-0.47 / -0.06` | `-1.28 · 5/12` | `+0.237 / -0.027` |
| NCI1 | 开发诊断 (`HOLD`) | `rescored=True` | `69.70` | `69.51` | **`69.62`** | `69.62` | `69.61` | `69.62` | `+0.11 / +0.01` | `-0.08 · 8/12` | `-0.069 / -0.001` |
| PROTEINS | 开发诊断 (`HOLD`) | `rescored=True` | `75.38` | `72.89` | **`73.08`** | `73.09` | `73.11` | `73.14` | `+0.19 / -0.04` | `-2.30 · 2/12` | `+0.036 / -0.008` |

### 2. Node Shift（对照 DisRFM Tables 21 / 19 / 17）

| 数据集 | 性质 | 远端复算记录 | DisRFM-H | V3 基线 | **V17 主配方** | `source_ce`（无目标适配） | `src_completion`（源替代适配） | `shuffled`（打乱类） | V17 ΔV3 / Δsrc | V17 ΔH · 胜 H | Direct A ΔAUC (vs V3 / vs src) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mutagenicity | 开发诊断 (`HOLD`) | `rescored=True` | `74.73` | `74.23` | **`73.96`** | `73.99` | `73.99` | `74.01` | `-0.28 / -0.03` | `-0.77 · 5/12` | `+0.394 / -0.010` |
| NCI1 | 开发诊断 (`HOLD`) | `rescored=True` | `70.49` | `70.48` | **`70.83`** | `70.84` | `70.82` | `70.83` | `+0.36 / +0.01` | `+0.34 · 7/12` | `+0.014 / +0.000` |
| PROTEINS | 开发诊断 (`HOLD`) | `rescored=True` | `75.68` | `67.09` | **`67.40`** | `67.83` | `67.76` | `67.47` | `+0.31 / -0.36` | `-8.28 · 2/12` | `-0.018 / -0.011` |

> **PROTEINS 14 组全超参探索网格**（`1×4080`，`rescored=True`，仅作开发诊断，不替代主配方）：两划域均值靠前的是低辅助权重组 `m35_w015_r300_e08`（Node `68.22%` / Edge `73.31%`）与 `m50_w015_r100_e08`（Node `68.07%` / Edge `73.44%`，Edge 与 `m50_w150_r100_e08` 并列 `73.44%`），但 14 组探索的 `Direct A ΔAUC vs V3` 均落在 `-0.007 ~ +0.049 pp`，且距 DisRFM-H 仍有显著差距。完整 18 行网格与 72 方向明细见 [独立分析报告](reports/ANALYSIS.md)。

---

## 二、架构、拟合预算与运行依赖披露

- **骨干与非神经参数**：
  - 神经网络骨干：三数据集共用 3 层 128 维 GINE（共享消息传递 `99,840` + 线性头 `770`；仅首层输入词表/连续投影随固有输入维数变化，总参数 M `102,786` / N `105,346` / P `101,122`）；V17 适配阶段仅开放后两层，三数据集可训练神经参数均为 **`66,560`**。
  - 非神经拟合组件：条件岭回归（`model17.py`）因输入特征 $B/C$ 维数不同（M `28/33`、N `74/76`、P `14/16`），参数量分别为 `1,904`、`11,396`、`476`（每方向×配方×折组 6 成员共享 4 组掩码岭拟合）；另 `backbone_v3.py` 每成员在重拟合阶段含 6 次源端线性/头拟合，且 `methods_v3.py` 存在按源规模切换字典跳数（见顶部警示）。
- **拟合预算（计划执行与去重覆盖口径分列；未归档唯一拟合 ID，不作已核实去重总账）**：
  - `all_main`（`2×4080s`）：Phase A 源端拟合 `1,440` 次（`6 组 × 240`）；Phase B 成员级适配 `17,280` 次（主配方 `4,320` + 三组对照 `12,960`）。
  - `proteins_full`（`1×4080`）：独立重训 Phase A `480` 次，Phase B 成员级适配 `24,480` 次（其中 13 组新增探索配置占 `18,720` 次）。
  - 两次执行合计 `1,920` 次 Phase A 与 `41,760` 次 Phase B；扣除同配置同种子重叠部分（`480 / 5,760`）后覆盖 `1,440` 次 Phase A 与 `36,000` 次 Phase B（实际重训成本不可抵销）。
- **快照哈希与外部依赖边界**：
  - 本目录根部与 `src/` 下 13 个快照文件与 [seals/all_main_edge.code.sha256](seals/all_main_edge.code.sha256) **13/13 逐字节匹配**，不依赖远端历史模型检查点库。
  - 但 [run.sh](run.sh) 并非目录级独立零依赖：运行时仍需读取同仓库 `experiments/GraphCPF-sota-v3/src` 的 4 个 V3 源文件与仓库 `data/` 索引，并依赖远端 Linux x86-64（含 Landlock）、CUDA GPU、原始 TU 数据目录与 Python/PyTorch 环境（默认将外部 `DEPS=/root/autodl-tmp/graphcpf-sota-deps` 加入 `PYTHONPATH`；本归档未附依赖锁与干净环境重建证明）。
- **目录结构**：
  - [docs/GraphCPF_V17_Design_CN.md](docs/GraphCPF_V17_Design_CN.md)：预注册方法与实验设计原稿
  - [run.sh](run.sh)、[src/](src/)、`check.py`、`harness.py`、`stage17.py`、`summary17.py`、`grid.json`：远端执行的完整快照源码
  - [reports/ANALYSIS.md](reports/ANALYSIS.md)：中文独立分析（含 6×12 方向全表、PROTEINS 18 行网格与归因诊断）
  - [reports/all_main/](reports/all_main/) 与 [reports/proteins_full/](reports/proteins_full/)：远端生成的原始汇总 Markdown 与 CSV
  - [seals/](seals/)：4 份 `code.sha256`、配置快照与远端日志摘录 [verify_evidence.txt](seals/verify_evidence.txt)

## 三、历史远端运行命令记录（仅在远端 Linux GPU 环境使用）

```bash
set -euo pipefail
# 在仓库根目录执行，需配置原始数据目录 DATA、Python 环境与（如需）DEPS
bash experiments/GraphCPF-v17/run.sh check
GPU=0,1 SHIFT=both SCOPE=all PROFILE=main WORKERS=4 HOURS=48 bash experiments/GraphCPF-v17/run.sh run
GPU=0 SHIFT=both SCOPE=proteins PROFILE=full WORKERS=4 HOURS=48 bash experiments/GraphCPF-v17/run.sh run
```
