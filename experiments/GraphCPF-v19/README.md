# GraphCPF V19

**已完成 · 独立 Tier-1 前审 `PASS` · 6/6 独立逐字节复算 `rescored=True`（开发探索 · 机制证伪与强无偏置基准复现归档）。** 六个划分在历史版本中参与过开发观察，本结果不构成独立确认集上的正式 SOTA 声明，亦严禁跨数据集混算总分或以事后对照项替代锁定主方法 `v19`。

> **快照说明**：执行期通过独立 Tier-1 源码复核 `PASS`（`ctx_39dca3b53096`，报告见 [CODEX_TIER1_REVIEW_V19.md](seals/CODEX_TIER1_REVIEW_V19.md)）的 25 文件代码摘要为 `code_sha256=44428506adec26f2aac6172ce2306cdf2bcbe70bc2838831b845131fe000f296`（基于 `bb8220f87228617f9325ef5a63f31720d23248bb`）。归档时 `src/`、`configs/`、`datasets/`、`tests/`、`docs/` 与 `run_graphcpf_v19.sh` 均与受审执行快照逐字节一致；本 `README.md` 于运行结束后补充实验结论并随 `reports/`、`logs/`、`seals/` 一并归档（若重新正式运行须基于当前树重新计算快照摘要）。

[预注册设计](docs/GraphCPF_V19_Design_CN.md) · [独立实验分析与 72 方向全表](reports/ANALYSIS.md) · [超参搜索完整报告](reports/HYPERPARAM_SEARCH.md) · [Tier-1 复核 PASS 报告](seals/CODEX_TIER1_REVIEW_V19.md) · [共同配置](configs/plan.json) · [Mutagenicity 计划](datasets/Mutagenicity/plan.json) · [NCI1 计划](datasets/NCI1/plan.json) · [PROTEINS 计划](datasets/PROTEINS/plan.json)

## 核心结果摘要（6/6 `INDEPENDENT VERIFY rescored=True`）

| 单元（DisRFM 表号） | 档位 | `v19` 主方法 ACC | `anchor` 零步基准 | `source_ce` 纯源续训 | `DisRFM-H` | `ΔH` (`v19 - H`) | `wins_H` | `v19` AUROC | `v19` Bal-ACC | `ext` 极端向 | 独立复算收据 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Mutagenicity Edge (T22) | `main` | **75.94%** | 75.85% | 76.07% | 74.32% | **+1.62** | **10/12** | 82.90% | 75.63% | 0/12 | [run.log](logs/gcpf19_m_main_01/run.log) (`rescored=True`) |
| Mutagenicity Node (T21) | `main` | **75.85%** | 75.91% | 75.97% | 74.73% | **+1.12** | **9/12** | 82.81% | 75.48% | 0/12 | [run.log](logs/gcpf19_m_main_01/run.log) (`rescored=True`) |
| NCI1 Edge (T20) | `main` | **70.59%** | 71.50% | 72.14% | 69.70% | **+0.89** | **10/12** | 75.10% | 67.51% | 0/12 | [run.log](logs/gcpf19_n_main_01/run.log) (`rescored=True`) |
| NCI1 Node (T19) | `main` | **72.33%** | 73.30% | 73.38% | 70.49% | **+1.84** | **10/12** | 76.72% | 68.66% | 0/12 | [run.log](logs/gcpf19_n_main_01/run.log) (`rescored=True`) |
| PROTEINS Edge (T18) | `full` | **60.59%** | 62.73% | 65.87% | 75.38% | `-14.79` | 1/12 | 64.62% | 59.77% | 0/12 | [run.log](logs/gcpf19_p_full_01/run.log) (`rescored=True`) |
| PROTEINS Node (T17) | `full` | **59.91%** | 59.54% | 61.12% | 75.68% | `-15.77` | 1/12 | 65.34% | 60.13% | 0/12 | [run.log](logs/gcpf19_p_full_01/run.log) (`rescored=True`) |

**主要诊断结论**（详见 [ANALYSIS.md](reports/ANALYSIS.md)）：
1. **分子两集（4/4 全部大幅超越 DisRFM-H，合计 39/48 胜 H），但收益来自无偏置基准**：6/6 单元上 `v19` 全部落后于关闭目标匹配项的纯源续训 `source_ce`（`source_ce` 在 4 分子单元达 `76.07 / 75.97 / 72.14 / 73.38%`，40/48 胜 H）。
2. **“同图消息配对交互”已被消融证伪**：破坏同图配对的 `shuffle_T` 在 6/6 单元与 `v19` 几乎重合（差值 `[-0.36, +0.13] pp`）；删去 300 维外积的 `marginals` 在 6/6 单元全部严格高于 `v19`（`+0.08 ~ +0.95 pp`）；完全删去消息响应的 `evidence_only` 在 5/6 单元高于或持平 `v19`（NCI1 Edge 达 `72.29%`）。
3. **PROTEINS 消除了单类坍缩但仍受限于底层 `~65%` 排序天花板**：`extreme_fraction` 降至 `0/12 & 0/12`、`Bal-ACC` 与 `neural_AUROC` 均高于 `source_ce`，但底层 `AUROC` 仅 `64.6–65.3%`（`full` 全 25 臂最高 `65.92%`），导致 ACC 停留在 `60.59% / 59.91%`。停止沿本版联合外积配对路线扩参。

## 方法与实现要点

- **零步函数**：完整复用 V18 统一无分流 3×128 GINE + 5 跳删边环与无截断 WL 核校准基准（`anchor` 零步代数等价，无目标先验平移，`prior=0.5`、`z==evidence`）。
- **图内消息重分配响应与类别混合线段对齐**：冻结教师在每层仅于单图内部将已生成消息按接收度占比重分配（总消息守恒，绝不跨图交换），取真实与参照更新的节点均差沿源判别方向投影 $r(G)\in\mathbb R^3$，与当前四维证据 $e_{\theta,w}(G)$ 组成 335 维特征 $\Phi(G)=[A, B, 2\operatorname{vec}(AB^\top)]$；在四折留出集 $H_k$ 上构建两类模板 $C_0, C_1$，每步消去标量混合坐标 $q^*\in[0,1]$，直接微调原 GINE 主干与神经读出（16 步 AdamW，主干 `lr=1e-4`、读出 `head_lr=3e-3`）。
- **推理路径**：适配完成后直接调用更新后的常规 GINE 与冻结核分数四折平均输出 logit，零阈值判正，推理阶段无需消息参照、目标先验或额外学生网络。

## 复现入口

在远端仓库根目录执行（正式运行需以独立非 root 用户配合 `/etc/graphcpf-v19/<RUN_ID>/{approval.json,grant.json}` 只读信任根与全新 `RUN_ID`，本次三路批准副本见 [seals/](seals/)）：

```bash
entry=experiments/GraphCPF-v19/run_graphcpf_v19.sh
export REPO="$PWD" DATA=/root/autodl-tmp/datasets OUT=/root/autodl-tmp/graphcpf-v19
export PY=/root/miniconda3/envs/gda/bin/python DEPS=/root/autodl-tmp/graphcpf-sota-deps
export SCOPE=PROTEINS SHIFT=both PROFILE=full GPU=0
bash "$entry" plan
bash "$entry" check
bash "$entry" smoke
RUN_ID=gcpf19_p_pre_01 bash "$entry" preflight
# 仅在独立审查 PASS 与主控签批后执行：
# RUN_ID=gcpf19_p_full_01 APPROVAL_JSON=/etc/graphcpf-v19/gcpf19_p_full_01/approval.json RUNNER_SESSION=... bash "$entry" all
```
