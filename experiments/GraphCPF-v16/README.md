# GraphCPF V16 · 排序与决策边界联合优化（Edge Shift & Node Shift 全量复算）

> **定位**：基于 [GraphCPF_V16_Design_CN.md](docs/GraphCPF_V16_Design_CN.md) 与 [GraphCPF-sota-v3](../GraphCPF-sota-v3/README.md) 冻结源模型库（commit `c5fe9dd8` 四文件 SHA-256 逐字节锁死），严格 $K=0$ 口径下在 **Mutagenicity / NCI1 / PROTEINS** 的 **Edge Shift** 与 **Node Shift** 两套划域上完成完整 54 组超参网格（含预注册固定主配置 `r20_u100_l03_c40`）+ 6 组对照（共 60 组输出）的 Linux Landlock 隔离盲测与独立复算（**6/6 全部 `INDEPENDENT VERIFY ... rescored=True units=60 outputs=3600`**）。
>
> **入口文档**：[独立分析报告](reports/ANALYSIS.md) · [Edge Shift 总榜](reports/edge_shift/SUMMARY.md) · [Node Shift 总榜](reports/node_shift/SUMMARY.md) · [设计文档](docs/GraphCPF_V16_Design_CN.md)

---

## 一、核心结果总览（12 方向 × 5 种子，等权宏 ACC %）

### 1. Edge Shift（对照 [DisRFM](../../docs/disrfm_baseline.md) Tables 22 / 20 / 18：H = `74.32 / 69.70 / 75.38%`）

| 方法 | Mutagenicity | NCI1 | PROTEINS | 三集宏 ACC | AUC | NLL | ΔH (pp) | ΔV3 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stacked_sota_v3`（对照冠军）** | `73.5141` | **`69.5101`** | **`72.8913`** | **`71.9718`** | **`73.3635`** | **`0.5779`** | `-1.1615` | `0.0000` |
| `v15_sota_v3`（对照） | `73.3849` | `68.6583` | `72.6942` | `71.5792` | `72.8814` | `0.5839` | `-1.5542` | `-0.3927` |
| V16 54 组最优探索（`r00_u100_l00_c20`） | `73.5232` | `68.7442` | `71.6360` | `71.3011` | `73.2307` | `0.5830` | `-1.8322` | `-0.6707` |
| `v3_pre`（V3 去先验平移） | `73.4864` | `68.3469` | `71.0334` | `70.9556` | `73.3635` | `0.5839` | `-2.1777` | `-1.0162` |
| **V16 固定主配置（`r20_u100_l03_c40`）** | **`73.5432`** | `67.2090` | `71.7009` | `70.8177` | `73.2317` | `0.5897` | `-2.3156` | `-1.1541` |
| `r16_zero`（V16 零阈值） | `73.3143` | `68.4281` | `69.9386` | `70.5603` | `73.2307` | `0.5889` | `-2.5730` | `-1.4115` |
| `e6_source`（纯源无目标适配） | `73.3142` | `67.9317` | `65.5558` | `68.9339` | `73.2274` | `0.6035` | `-4.1994` | `-3.0379` |

### 2. Node Shift（对照 [DisRFM](../../docs/disrfm_baseline.md) Tables 21 / 19 / 17：H = `74.73 / 70.49 / 75.68%`；S = `74.75 / 69.82 / 74.83%`）

| 方法 | Mutagenicity | NCI1 | PROTEINS | 三集宏 ACC | AUC | NLL | ΔH (pp) | ΔV3 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v15_sota_v3`（对照冠军）** | `73.9479` | **`69.9731`** (>S) | **`67.9642`** | **`70.6284`** | `73.1512` | `0.5996` | `-3.0049` | `+0.0277` |
| **`stacked_sota_v3`（对照）** | `74.2338` | **`70.4776`** (≈H, >S) | `67.0908` | **`70.6007`** | `73.4327` | **`0.5977`** | `-3.0326` | `0.0000` |
| V16 54 组最优探索（`r00_u050_l00_c20`） | **`74.4197`** | `70.1699` (>S) | `64.9272` | `69.8389` | `73.3736` | `0.6014` | `-3.7944` | `-0.7618` |
| **V16 固定主配置（`r20_u100_l03_c40`）** | **`74.3613`** | `69.1698` | `65.8586` | `69.7966` | `73.5072` | `0.6040` | `-3.8368` | `-0.8042` |
| `v3_pre`（V3 去先验平移） | `74.2000` | `69.4520` | `64.0639` | `69.2386` | `73.4327` | `0.6030` | `-4.3947` | `-1.3621` |
| `r16_zero`（V16 零阈值） | `74.2123` | `69.3531` | `62.8294` | `68.7983` | `73.3736` | `0.6060` | `-4.8350` | `-1.8024` |
| `e6_source`（纯源无目标适配） | `73.9832` | `69.0013` | `58.1755` | `67.0533` | `73.3728` | `0.6183` | `-6.5800` | `-3.5474` |

> 注：与 DisRFM 的差值均为跨协议点差；54 组探索最优仅供研发诊断，正式结论以预锁定主配置 `r20_u100_l03_c40` 为准。

---

## 二、完整性凭证与复现入口

- **Edge Shift（`2 * 4080s` GPU 0，原版零改动脚本）**：
  - `Mutagenicity`：`BLIND FREEZE 28d05cb5...` → `INDEPENDENT VERIFY dataset=Mutagenicity rescored=True units=60 outputs=3600`
  - `NCI1`：`BLIND FREEZE 40c0bd52...` → `INDEPENDENT VERIFY dataset=NCI1 rescored=True units=60 outputs=3600`
  - `PROTEINS`：`BLIND FREEZE 8c5e6db1...` → `INDEPENDENT VERIFY dataset=PROTEINS rescored=True units=60 outputs=3600`
- **Node Shift（`2 * 4080s` GPU 1，独立 Node Shift 索引脚本）**：
  - `Mutagenicity`：`BLIND FREEZE 492e393d...` → `INDEPENDENT VERIFY dataset=Mutagenicity rescored=True units=60 outputs=3600`
  - `NCI1`：`BLIND FREEZE ede530a3...` → `INDEPENDENT VERIFY dataset=NCI1 rescored=True units=60 outputs=3600`
  - `PROTEINS`：`BLIND FREEZE 8b68c457...` → `INDEPENDENT VERIFY dataset=PROTEINS rescored=True units=60 outputs=3600`

复现命令（仓库根目录 `c5fe9dd8` 下执行）：

```bash
# Edge Shift（先合成校验，再完整 54 组运行）
bash experiments/GraphCPF-v16/scripts/run_graphcpf_v16.sh check
GPU=0 PROFILE=full WORKERS=4 bash experiments/GraphCPF-v16/scripts/run_graphcpf_v16.sh run

# Node Shift
bash experiments/GraphCPF-v16/scripts/run_graphcpf_v16_nodeshift.sh check
GPU=1 PROFILE=full WORKERS=4 OUT=/root/autodl-tmp/graphcpf-v16-nodeshift bash experiments/GraphCPF-v16/scripts/run_graphcpf_v16_nodeshift.sh run
```
