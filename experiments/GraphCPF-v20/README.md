# GraphCPF V20 · 跨域图分类、源内选轮与类别权重

**2026-12-21 至 22 日，四项开发实验已完成。** V20 研究能否把源训练轨迹里学到的分类操作迁移到无标签目标域。前两项分别检验目标适配和源模型训练质量，后两项在 PROTEINS 上追踪性能瓶颈，并用两个分子数据集检查权重改动的代价。

[跨实验分析](reports/ANALYSIS.md) · [分实验结果表](reports/SUMMARY.csv) · [共同种子核对](reports/COMMON_SEEDS.csv) · [总台账](../README.md)

| 实验与核心问题 | 报告 | 分析 | 主要发现 |
|---|---|---|---|
| 01 固定 90 轮，目标执行矩阵能否超过纯源训练？ | [分子集 full](studies/01-original/REPORT.md) | [对照与稳定性](studies/01-original/ANALYSIS.md) | 4 个单元中 3 个 ACC 微升，0 个通过稳定性检查。 |
| 02 仅用源域能否识别训练过久？ | [嵌套交叉验证](studies/02-source-cv/REPORT.md) | [曲线与选轮](studies/02-source-cv/ANALYSIS.md) | δ = 0.5 pp 时，PROTEINS Node 源外折 AUROC 提高 2.00 pp，四个分子单元略降。 |
| 03 改用源内选轮后，目标适配是否有效？ | [PROTEINS full](studies/03-early-stopping/REPORT.md) | [机制与全量搜索](studies/03-early-stopping/ANALYSIS.md) | Edge、Node 相对同批纯源续训分别为 −0.0239、−0.0541 pp，215 项中无双轴稳定候选。 |
| 04 哪个环节的类别权重影响最大？ | [A–E 配对实验](studies/04-class-weight/REPORT.md) | [阶段归因与退化](studies/04-class-weight/ANALYSIS.md) | 全部等权损害 NCI1。仅神经训练等权时 PROTEINS 提高 2.23、2.49 pp，源续训时已出现大部分增益。 |

**判断**　目前没有稳定证据支持目标执行矩阵带来额外收益。普通神经 BCE、平衡 LR/SVC 和平衡校准这一组合值得继续验证，保留原预注册主方法和全部负结果。

## 范围与证据

本目录统一登记实验、报告与比较。保留运行时的独立目录、预注册文本、代码和收据。实验 04 在运行时单独立项，完成后归入 V20 机制研究。此次归档不修改原批准范围，也没有新增运行。四项均属开发探索，已有同划分看分历史，不能作为独立确认或 SOTA 证据。

| 实验 | 实现与原始记录 | 数据与种子 | 核验 |
|---|---|---|---|
| 01 | [设计](docs/GraphCPF_V20_Portable_Task_Operators_CN.md) · [配置](configs/plan.json) · [原报告](reports/v20_mol_full_01/ANALYSIS.md) | Mutagenicity、NCI1，3405–3409 | 前审 PASS，4/4 独立复算通过 |
| 02 | [冻结方案](../GraphCPF-v20-cv/README.md) · [逐源曲线](../GraphCPF-v20-cv/reports/cv3405_20261221_01/curves.html) | 三个数据集，仅 3405 | 前审 PASS，576 项选择重放一致，无目标评分 |
| 03 | [实现](../GraphCPF-v20-es05/README.md) · [搜索图表](../GraphCPF-v20-es05/reports/explore.html) | PROTEINS，3405–3409 | 前审 PASS，2/2 独立复算通过 |
| 04 | [预注册](../class-weight-study/docs/DESIGN.md) · [逐组记录](../class-weight-study/reports/ANALYSIS.md) | 三个数据集，3405–3407 | 前审 PASS，30/30 独立复算通过 |

目标任务均为 K=0，先盲封存后独立评分与复算。每个数据集分别报告 Edge 和 Node 的 12 方向宏 ACC。实验 02 只测源内 LR，不与目标 ACC 混排。实验 01 未运行固定 90 轮的 PROTEINS，实验 03 和 04 的结果不能补作该对照。

[Mutagenicity 计划](datasets/Mutagenicity/plan.json) · [NCI1 计划](datasets/NCI1/plan.json) · [PROTEINS 计划](datasets/PROTEINS/plan.json)

## 实验 01 的原版实现与消融矩阵

本节对应[实验 01 预注册设计](docs/GraphCPF_V20_Portable_Task_Operators_CN.md) §3。其余三项的选轮、权重与运行入口见各自报告。

1. **零步强基线 $B$ 与四阶段训练轨迹**：只读复用已归档 [GraphCPF-v19](../GraphCPF-v19/README.md) 源模型代码（13 个文件 SHA-256 锁定），在不扰动原始随机数与权重的前提下捕获第 `30 / 60 / 90` 轮检查点与 `source_ce`（16 步）终态 $B$，构成 4 状态轨迹 $\theta^0,\theta^1,\theta^2,\theta^3$。
2. **坐标选择与接收状态条件执行矩阵**：同图回放计算第 2、3 层相邻阶段消息归一化增量 $D^t_{\ell v}$；源端用带主元 Cholesky 选取最多 $r=8$ 个任务通道 $P_\ell$ 与 $K=4$ 接收状态 K-means 中心；源/目标分别闭式拟合正交补全矩阵 $C_{D,\ell,g}$（满足 $P_\ell^\top C_{D,\ell,g}=0$、谱范数 $\le 2$）。
3. **参数高效任务操作**：冻结 $B$，仅在第 2、3 层消息相加处插入零初始化 $256\to 16\to r$ 无偏置 MLP（满秩时两层合计 8,448 参数），用源折 $H_k$ 标签在 `SS/ST/TS/TT` 四路径轮换（`M`）下更新 16 步（主方法键 `d00_M_TT_16`），部署固定 `TT`。
4. **完整 §3.8 验伪消融（`quick / main / full` 全部默认包含）**：
   - `anchor`、`source_ce`（$B$）、`ce_plus_<step>`（等步纯源续训）、`d00_SS_SS`、`d00_SS_TT`、`d00_M_TT`（主方法）、`d00_TT_TT`、`d00_M_SS`；
   - **`a_lora_SS_SS`**：同参数纯源普通低秩适配（$256\to 11\to 128$，每层严格 4,224 参数，逐通道源消息 RMS 尺度）；
   - **`a_nogrp_M_TT`**：不区分接收节点（`groups=1`，$r=8$）；
   - **`a_static_M_TT`**：静态消息替代训练轨迹（仅用终态 $M^B$ 估计两域联动，固定主模型 $P$ 与分组）；
   - **`a_ind_M_TT`**：消除目标同次联动（保留阶段均值外积 $J_{\rm ind}$ 与 $A_T$，抹除交叉协方差）；
   - **`a_sign_M_TT`**：翻转补全通道符号（$R_\ell C_T$，保持请求通道 $+1$ 与 $L'^\top L'=L^\top L$）。
5. **SOP §6 默认诊断曲线落盘**：
   - `reports/<ID>/source_curves.csv` 与 `source_profile.csv`（纯源折 `train_loss / val_loss / val_nll / val_auroc / val_bal_acc`、logit 绝对值均值与标准差、嵌入 `eff_rank / top1_sv_ratio / avg_cos` 及源小样本与校准画像，零目标接触）；
   - `reports/<ID>/adapt_curves.csv`（严格 K=0 无标签适配轨迹：分项损失、参数梯度范数、相对偏移、目标注入 RMS、目标 logit 分位数、`pred_pos_rate`、`corr(z, log|V|)`、目标嵌入 `eff_rank` 与平均余弦）；
   - `reports/<ID>/ablations.csv`、`summary.csv`、`directions.csv`、`seeds.csv`、`tuning.csv`（盲封存后独立评分并独立复算 `rescored=True`，含 10-bin `ECE`）。

## 实验 01 远端入口

以下为 Linux GPU 服务器的 main 示例。归档的分子集运行使用 PROFILE=full，复现时需使用新运行号和相应批准。

```bash
entry=experiments/GraphCPF-v20/run_graphcpf_v20.sh
export REPO="$PWD" DATA=/root/autodl-tmp/datasets OUT=/root/autodl-tmp/graphcpf-v20
export PY=/root/miniconda3/envs/gda/bin/python DEPS=/root/autodl-tmp/graphcpf-sota-deps
export SCOPE=molecules SHIFT=both PROFILE=main GPU=0,1 WORKERS=2

# 1. 无标签检查、合成单测与无标签预检（无需批准凭证）
bash "$entry" plan
bash "$entry" check
bash "$entry" smoke
RUN_ID=gcpf20_pre_01 bash "$entry" preflight

# 2. 仅在独立 Codex Tier-1 审查 PASS 与主控签发仓库外 APPROVAL_JSON 后正式运行
# RUN_ID=gcpf20_mol_main_01 APPROVAL_JSON=/etc/graphcpf-v20/gcpf20_mol_main_01/approval.json bash "$entry" all
```
