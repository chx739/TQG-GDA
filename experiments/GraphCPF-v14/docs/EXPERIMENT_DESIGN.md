# GraphCPF V14 实验预注册｜从图中属性的排列估计目标标签矩（Mutagenicity S 轨主实验与源内搜索）

> **v1.4 · 2026-12-18 · ready · S-track ONLY**。按用户指令推迟统一 3×64 GIN U 轨。本轮仅运行 S 轨，尚无正式结果。
> 全源 E37 训练 740 个模型，源内 E4 训练 80 个，共 820 个 GNN。60 单元 × 86 键 = **5,160 组预测**。20 个锁记录保存 40 次宿主选择（`winner_E37`、`winner_E1`），4 个派生臂，24 项配对比较。Gate 5 仅评估 `S_E1`，Gate 6 仅评估 `S_Tuned`。

[方法原稿](GraphCPF_V14_Graph_Label_Moments_CN.md) · [算法与输出清单](../configs/plan.json) · [Mutagenicity 登记](../datasets/Mutagenicity/plan.json) · [数据集接口](../datasets/README.md) · [实验 SOP v2](../../../docs/experiment_sop.md) · [会话分工](../../../docs/agent_workflow.md) · [DisRFM 公开标尺](../../../docs/disrfm_baseline.md)

---

## 0. 先读这一页

本实验检验 **GraphCPF V14** 提案在 **Mutagenicity Edge Shift**（4 域、12 个有向迁移方向、5 个外层种子 `0..4`，共 **60 个配对单元**）上的核心机制与实用价值。

V14 冻结纯源图分类器得到初始目标概率 $p_0(G)$，不改 GNN 权重、不做目标域反传、不用逐图伪标签。它将每张图拆为 6 维外貌基 $\phi(G)=(1,c(G)^\top)^\top$ 与两通道无标签属性排列统计量 $A_1(G),A_2(G)$；仅用本源标签通过 4 折折外岭回归标定 2 维类别探针 $W(G)$ 及其线性观测模型 $W=\Phi B + Y d^\top + E$；在整批无标签目标图上反推 6 维目标标签矩 $m_T=\mathbb{E}_T[\phi Y]$，并分两步温和更新：

1. **步骤一（Level）**：只调一个标量截距 $b$ 匹配目标整体正类比例（严格单调，不改排序）；
2. **步骤二（Shape）**：在锁定平均概率等于步骤一的前提下，解至多 6 维严格凸优化，沿目标外貌主轴重排预测概率。

| 研究问题 | 主配对比较（同单元左减右） | 精确裁决入口 |
|---|---|---|
| **Q1 实用增量与防偏置** | `S_Full − S_E37`（附 `S_Level − S_E37` 诊断例外） | 见 §5.3 Gate 1 与 Gate 1L |
| **Q2 水平 vs 重排解耦** | `S_Full − S_Level`、`S_Shape − S_E37` | 见 §5.3 Gate 2 |
| **Q3 目标配对信息必要性** | `S_Full − S_Shuffle`、`S_Full − S_WrongAvg`、`S_Full − S_SourceW_Mix` | 见 §5.3 Gate 3 |
| **Q4 属性排列独特性** | `S_Full − S_DescReplace` | 见 §5.3 Gate 4 |
| **Q5 单模型复核** | `S_E1_Full − S_E1` | Gate 5 独立报告 |
| **Q6 源内超参搜索可兑现性** | `S_Tuned − S_Full`、`S_Tuned − S_E37` | 见 §5.3 Gate 6（不影响默认 Full 裁决） |

- **本次范围与边界**：本次仅登记并运行 **Mutagenicity**（Edge Shift，严格 $K=0$）。Mutagenicity 已参与此前 V1–V13 多轮开发，属于**开发基准上的机制验证与主决断实验**；即使追平或超过公开点值，也不能单独宣称未见划分/新数据集的外部泛化，仍需冻结方案后在 NCI1、PROTEINS 或未参与开发的数据集上复验。
- **强源宿主**
  - **S 轨（主轨，严格对齐 V14 原稿 §3.2–3.3）**：V12 Mutagenicity 强源 3×64 GINE（含 3 类键类型、`MeanMax` 预训练、CPU FP32 冻结编码后转 FP64 R1 Mean 读出 + FP64 逻辑回归），同步报告 **S-E37（主宿）** 与 **S-E1（首成员）**；
- **单机从零训练与手动挂跑**：本机无历史 V12 检查点，S 轨从零重训 820 个 64 维小模型；实测硬件为单张 **NVIDIA GeForce RTX 4080 SUPER（32,760 MiB 显存）**，按用户指令**不设 175 分钟软截止、不做放行前微基准实测**，默认采用固定多进程并发（`W_gpu=12`，命令行可调；`W_cpu=8`），提供独立启动脚本供用户 review 后手动挂到服务器运行。

---

## 1. 研究问题、前置无标签检查与止损原则

### 1.1 研究假设与可证伪预测

在图规模和组成共同变化（Edge Shift）下，假设扣除 6 维外貌基 $\phi(G)$ 后，由单图无权最短路相对排位构造的两通道属性排列探针 $W(G)$ 满足近似跨域线性矩条件：

$$
\mathbb{E}_T\!\left[\phi\big(W - B^\top\phi - d Y\big)^\top\right] \approx 0.
$$

**核心可证伪预测**：固定目标批的原始源预测 $p_0$、所有特征的边际分布以及步骤一估计的平均概率 $\bar{p}_b$，仅随机打乱步骤二中每张目标图的探针读数 $(z_i,o_i)$ 与外貌特征 $\Phi_T$ 的行对应关系（`Shuffle`），重排收益应当消失。

**最主要风险**：若目标域变小/变大导致 $W$ 恰好沿着源域标定的类别方向 $d$ 发生整体或随外貌同步漂移（$W_T$ 残差额外增加 $d\,a(G)$），正交残差 $o$ 不会报警，无标签算法会产生自信的负迁移。因此必须同步拆检 `Level`、`Shape`、`Shuffle`、`WrongAvg`、BA 与少数类召回。

### 1.2 设计期仅用无标签文件完成的 Mutagenicity 前置检查

原稿 §3.9 仅检验了 NCI1 与 PROTEINS 的无标签可计算性，未检查 Mutagenicity。本预注册在**绝未打开 `Mutagenicity_graph_labels.txt`** 的前提下，对下载并核验哈希的 4 份无标签 TU 文本及仓库 4 份固定索引执行了完整无标签预检与合成标签压力测试：

| 无标签检查项（仅读 4 份无类别 TU 文件 + 仓库索引） | Mutagenicity 实测结果 | 与原稿 NCI1 / PROTEINS 对比及含义 |
|---|---|---|
| 4 域图数（M0 / M1 / M2 / M3） | `1084 / 1084 / 1084 / 1085`（合计 4,337） | 互斥且完整覆盖 `0..4336`，无自环、无跨图边 |
| 各域无向边数中位数 / 节点数中位数 | 边 `46 / 32 / 24 / 15`；点 `44 / 31 / 23 / 15`（点范围 `4..417`） | 严格单调降序，与 V12/V13 登记完全一致 |
| 至少一个排列通道非零（$\|A\|_2 > 10^{-10}$） | **4,337 / 4,337（100%）**，四域全满 | 优于 NCI1（4109/4110）与 PROTEINS（1099/1113） |
| S 轨（$C$ 含 3 类键）：$\Phi_S$ 满列秩 / 目标保留 5 轴 | `12 / 12` 满秩；`10 / 12` 保留 5 轴（`min s_5/√n = 0.1677`） | 2 个方向自动剔除低方差第 5 轴，保留 4 轴 |
| 单用原始排列向量 $(A_1,A_2)$ 区分域 0 vs 域 3 的 5 折 AUC（纯 SciPy LR $C=0.1$，seed 145） | **0.9858** | **显著高于 NCI1（0.801）与 PROTEINS（0.631）**；说明原始排列仍强烈携带域/规模偏移信息，扣除 $\Phi$ 与检测同向漂移至关重要 |
| 真实拓扑配合成空效应（$\theta_0=(-0.4,0.65,-0.45,0.8,0,0)^\top$，12 向 × 50 种子 `500..549`）期望 ACC 损失（pp，越小越好） | 关 $\alpha$ 均值 `8.96` → 开 V14 $\alpha$ 均值 **`0.47`**、P95 `2.93`、最坏 `14.07` | 关 $\alpha$ 风险高于 NCI1（5.25）与 PROTEINS（3.20）；证实必须保留 $\alpha$ 收缩，且搜索网格须包含更保守挡位（$s_0=9,\tau=3$） |
| 源内切分（中间 75% `H` vs 两端各 12.5% `Vlow/Vhigh`）可计算性 | M0–M3：`H` 含 814/814/814/815 图，两端各 135 图；全部 `rk=6`，保留 `4–5` 轴 | 源内嵌套选参在四源两端均良态可解 |
| 单线程计算全部 4,337 图 `C, D, m, A_1, A_2` 耗时 | **4.17 秒** | 单图最短路计算几乎零瓶颈 |

### 1.3 相对原稿的预注册增量（冲突处以本文为准）

1. **数据集聚焦**：本次仅运行 Mutagenicity（原稿以 NCI1、PROTEINS 为主集、Mutagenicity 同步报告；本轮用户指定先在 Mutagenicity 完成S 轨与搜索全量验证，后续按 Gate 裁决决定是否扩展至 PROTEINS、NCI1）。
2. **宿主选择**：严格保留原稿 S 轨的 E37 与 E1。
3. **新增严格 $K=0$ 27 格源内嵌套超参搜索（`Tuned`）与事后诊断上界**：保留固定默认 `Full`（`H14`）为唯一确认性主输出，单列源内选参 `Tuned` 与事后网格诊断表，绝不以网格最优替代 `Full`。
4. **种子一步到位至 5 种子（`0..4`）**：对齐原稿 §3.10 五种子终态与 DisRFM 5 次运行口径，同时在报告中附列前三种子（`0..2`）与 V12 历史成绩的跨机参照点差。

---

## 2. 任务、资产与S 轨定义

### 2.1 基线环境与已核验资产

- **代码基线**：分支 `GraphCPF`，提交 `8aa28a85b6f4777841ca19265f68d20d05d4b3d9`。工作区仅新增 `experiments/GraphCPF-v14/`，不修改任何历史实验目录与已封存文件。
- **软件与内核**：Python `3.11.5`（`/root/miniconda3/envs/gda`）、PyTorch `2.8.0+cu128`、NumPy `2.4.6`、SciPy `1.17.1`、Linux 内核 `5.15.0-25-generic`（实测 **Linux Landlock ABI v1** 可用，`syscall(444)` 返回 `1`，子进程 `restrict_self` 允许读取与拒读 `EACCES` 均已实测通过）。无 `scikit-learn` 依赖，所有线性模型、AUC 与优化均用双精度 NumPy/SciPy 实现。
- **硬件与磁盘身份（正式调度须核验 PCI/UUID）**：
  - GPU 0：`NVIDIA GeForce RTX 4080 SUPER`，PCI Bus ID `00000000:B2:00.0`，UUID `GPU-72d704a6-d31b-181d-dd40-a2d8e0d2149d`，总显存 `32,760 MiB`（80% 占用红线 = `26,208 MiB`，预留 $\ge 20\%$ 即 `6,552 MiB`）。
  - CPU & 内存：`17` 可用 vCPU（Xeon Platinum 8352V）、`446 GiB` 可用内存。
  - 存储：`/root/autodl-tmp` 约 `49 GiB` 空闲；系统盘 `/` 仅 30 GiB 上限且不可扩容，**一切数据、缓存、检查点、结果与仓库外收据严格落盘至 `/root/autodl-tmp/` 下**。
- **固定划域索引（仓库内公开 pins）**：
  - `data/idx_Mutagenicity_0.npy`：`3851c87429bccf05241cefe1599350f0e39fa9903b35966915f6388a2dc764c9`（1,084 图）
  - `data/idx_Mutagenicity_1.npy`：`4539b47175179d94a03ac03b3499e5f259150585cce8715ca690f2f61ae8806b`（1,084 图）
  - `data/idx_Mutagenicity_2.npy`：`0cc8c27db27cd8133de90591e37f2b152460182858c65c8f66c3b1e351b3c15b`（1,084 图）
  - `data/idx_Mutagenicity_3.npy`：`dd20a9dbbcd7d083a37cf8ecf25e1313bdca88b5b24e58236841d2ae83809d48`（1,085 图）
- **原始无类别 TU 文件（位于 `/root/autodl-tmp/datasets/Mutagenicity`，由环境变量 `GRAPHCPF_MUTAGENICITY_RAW` 指定，与 V12 登记逐字节一致）**：
  - `Mutagenicity_A.txt`：`ae85e22b4b898ebd819d2ed3adc8f06a7bf1cda746b333086472d19b36711145`
  - `Mutagenicity_edge_labels.txt`：`bf8e783386ac22e6033bbce56d765c0a4336649bd590a6f1e467b27b549f2114`
  - `Mutagenicity_graph_indicator.txt`：`88b2d83ff10fad75b3280654061e965976f74e75620058c371ed23567236b4bc`
  - `Mutagenicity_node_labels.txt`：`b429ec418c831d02dc3088b2fe08d11214627850d2bbdacfa9797c0510e70ae7`
- **受保护标签文件**：`Mutagenicity_graph_labels.txt`（类别 `{0, 1}` 映射 `0→0, 1→1`），**不纳入公开 pins，预注册/实现/复核阶段严禁读取**，仅正式 `prepare-source`（按获准源图号定长切分）与 `score`/`verify` 进程受控访问。

### 2.2 图解析规范（沿用 V12 / V13）

- 图号从 0 开始（TU 原始 1-based 节点号、图号减 1），各域严格保留 `idx_Mutagenicity_{0..3}.npy` 顺序；核验无重复、互斥、覆盖 `0..4336`。
- 节点标签词表固定 `0..13`（14 类），键类型词表固定 `0..2`（3 类），无连续节点属性；越界或缺失报错。
- 边解析：拒绝自环与跨图边；保留双向与多重性，无向边数 $m$ 为有向边数之半并核验每条无向边反向成对存在。规范边序：先排 $u<v$ 再排 $u>v$，组内按 $(u,v,\text{edge\_attr})$升序排列。`layout()` 中无权最短路忽略重边。

### 2.3 S 轨骨干与特征可见性边界

| 项目 | **S 轨（强源主轨，V14 §3.2–3.3）** |
|---|---|
| 编码器 | 3 层 64 维 **GINE**（含键嵌入 `Embedding(3, 64)`），严格复用 [V12 host12.py](../../GraphCPF-v12/src/host12.py) 构造顺序（`nodes → edges → 2 层 → head → 第 3 层`） |
| 消息传递 | `h + index_add(0, dst, (h[src] + e).relu())` → `update(64)` |
| 节点更新块 | `Linear(64,64) → ReLU → Linear(64,64) → LayerNorm(64) → ReLU`（无 dropout） |
| 预训练头 | `MeanMax`（`cat(mean, amax)`，128 维 → `Linear(128, 2)`） |
| 预训练日程 | GPU FP32（禁 TF32，启用确定性算法与 `CUBLAS_WORKSPACE_CONFIG=:4096:8`），batch 64（含尾批），平均交叉熵，`AdamW(lr=1e-3, wd=1e-4, betas=(0.9,0.999), eps=1e-8)`，恒定 200 轮末轮；批序 `default_rng(seed)` |
| 冻结编码与线性头 | **严格对齐历史 `host12.py`**：冻结网络保持 **CPU FP32**（`net.cpu().requires_grad_(False).eval()`），按 batch 64 前向 `encode(data)` 后将每图节点表示 `.double().numpy()` 转为 **FP64**，再执行 **FP64 R1（Mean）**（缩放恒为 `1.0`）与 FP64 L-BFGS-B 逻辑回归（求和 BCE + $\frac{1}{2}\|w\|_2^2$，$C=1$，自由截距，`maxiter=1000, ftol=1e-12, gtol=1e-6`） |
| 全源成员与种子 | 每 `(source, outer seed i)` 训练 **37 成员**：成员 0 种子 `i`，成员 `1..36` 种子 `1000 + 100*i + j`（`j=1..36`）；产出 `S_E1`（成员 0）与 `S_E37`（37 成员概率均值） |
| 键文件权限与 V14 $C$ 向量 | 允许读 `Mutagenicity_edge_labels.txt`；$C$ 为 14 类节点频率开方 + 3 类键频率开方（17 维） |
| V14 $D$ 与排列 $A_1,A_2$ | $D$ 为 8 维（6 档度分布开方 + $k/n$ + $(m-n+k)/\max(m,1)$）；$A_1,A_2$ 各 105 维（14 类节点独热，无权最短路） |

**种子跨用途共享与跨机复现说明**：
- 经显式枚举核验：全源 $5\times 37 = 185$ 个成员种子互不重复，内层 80 个教师生成的 160 个 uint32 种子互不重复且与全源交集为空；但**外层种子 `i=4` 的成员 `1..21`（数值 `1401..1421`）与原稿固定 `measure_seed=1401`、`shuffle_seeds=1402..1421` 在数值上重合**，且全源成员种子按 V12 配方跨源有意共享。为严格保持与原稿及 V12 的可复现性，本实验保留原稿种子约定，**明确记录上述跨用途共享，绝不宣称全部 RNG 流相互独立**。
- 本机无历史 V12/V13 检查点，且硬件从 RTX 3090 变为 RTX 4080 SUPER，所有模型均从零训练，不要求跨 GPU 逐位一致；评分后对前三种子（`0..2`）另报 `S_E1 / S_E37` 与 V12（`72.54% / 73.32%`）的跨机复现点差。

---

## 3. 共享 V14 算法、精确公式与对照实现

所有 V14 新增计算均在 **CPU FP64** 执行，严格对应原稿 §3.3–3.7 与 §3.11 参考实现，数值未收敛或非有限值必须立即抛出 `ArithmeticError` 终止，禁止静默回退。

### 3.1 特征基 $\Phi$ 与属性排列 $A_1, A_2$

1. **外貌基 $\Phi_S, \Phi_T \in \mathbb{R}^{n \times 6}$**：
   - 相对规模 $r = 2(\operatorname{midrank}(m)-0.5)/n_D - 1$，在当前源集与当前目标集内分别计算（同边数取平均秩）。
   - 对 $C$、$D$ 各自仅在**源集**中心化（$\bar c_S,\bar d_S$）并做薄 SVD，取前 2 个右奇异向量 $V_{:2}$，按 $\max(s_j/\sqrt{n_s}, 0.05)$ 缩放后截断到 $[-2.5, 2.5]$；用同一源均值、基向量与缩放因子投影目标集。
   - 拼接 $\phi = (1, r, C_1, C_2, D_1, D_2)^\top$。
2. **属性排列 $A_1, A_2 \in \mathbb{R}^{105}$**：
   - 无向无权全点对最短路 $d_{uv}$（不连通取 $+\infty$），仅计无序对 $u<v$（共 $N=n(n-1)/2$），相对中秩 $t_{uv}=(\operatorname{midrank}(d_{uv})-0.5)/N$。
   - 核函数 $f_1(t)=1-2t$、$f_2(t)=6t(1-t)-1$，分别在全部无序对上减去均值后填入对称零对角矩阵 $H_j$。
   - $A_j(G) = \operatorname{vech}(X_G^\top H_j X_G / (n(n-1)))$（按行取上三角含对角）。若 $n<2$ 或全部距离相等则置零。

### 3.2 源端 4 折折外标定与观测方程

- **通用接口**：`measure(ps, pt, (A_s0, A_s1), (A_t0, A_t1), y)` 接收两个**独立二维数组**作双通道输入（允许两通道列数不同，从而原生兼容 `DescReplace` 的 `17/14` 维与 `8` 维，无需填零）。
- 按冻结源图顺序以 `default_rng(1401).permutation(np.arange(n_s) % 4)` 分 4 折（不看标签）。
- 对每折 $k\in\{0,1,2,3\}$ 的拟合集 $F$（`fold != k`）和每通道 $j\in\{0,1\}$：
  - 以相对容差 `rcond=1e-9` 的 Moore-Penrose 伪逆扣除 $\Phi_F$：$R = A_{F,j} - \Phi_F(\Phi_F^+ A_{F,j})$，$u = y_F - \Phi_F(\Phi_F^+ y_F)$，$\lambda = \|R\|_F^2 / |F|$。
  - 若 $\lambda < 10^{-12}$ 则跳过（该折该通道贡献为零）；否则当列数严格小于行数（`R.shape[1] < len(R)`）用原始解 $w = (R^\top R + \lambda I)^{-1} R^\top u$，当列数 $\ge$ 行数用对偶解 $w = R^\top (R R^\top + \lambda I)^{-1} u$。
  - 归一化因子 $\text{norm} = \sqrt{\operatorname{mean}((R w)^2)}$；若 $\text{norm} \le 10^{-8}$ 则跳过，否则令 $w_{k,j} = w / \text{norm}$、$\mu_{k,j} = \operatorname{mean}(A_{F,j}, \text{axis}=0)$。
  - **折外与目标评分**：源折外 `ws[hold, j] = (A_{s,j}[hold] - mu_{k,j}) @ w_{k,j}`；目标四折均值 `wt[:, j] += (A_{t,j} - mu_{k,j}) @ w_{k,j} / 4`。
- 用全部源图拟合线性观测方程（令 $J = [\Phi_S, y_S] \in \mathbb{R}^{n_s \times 7}$）：先计算 $u_y = y_S - \Phi_S(\Phi_S^+ y_S)$ 与 $\nu = u_y^\top u_y$。**在执行任何除法之前，先检查源端退化条件**：若源单类（`len(unique(y_S)) < 2`）或 $\nu < \nu_{\min}=10^{-8}$，不计算 $d, B, L$，直接导出 `degenerate_calibration=True` 标志（盲端据此直接返回 `p0.copy()`，避免零除触发异常）；否则继续计算：
  $$d = W_S^\top u_y / \nu,\quad B = \Phi_S^+(W_S - y_S d^\top),$$
  $$E_S = W_S - \Phi_S B - y_S d^\top,\quad C_E = E_S^\top E_S / n_s,\quad L = \operatorname{cholesky}_{\text{lower}}\!\big(0.8 C_E + (0.1\operatorname{tr}C_E + 10^{-6})I_2\big),$$
  $$G = (J^\top J)^+ \text{（`rcond=1e-9`）}.$$
  同时在源端预检 $a=L^{-1}d$ 与 $\kappa=\|a\|_2$：若 $\kappa < \kappa_{\min}=10^{-6}$ 同样导出 `degenerate_calibration=True`（确保任何除法前已完成退化拦截）。
- 源进程仅导出上述常量 $(B, d, L, \nu, G)$、源 PCA 参数、4 折映射 $\{(w_{k,j}, \mu_{k,j})\}$、`SourceW` LR 权重、冻结 GNN+R1 LR 及搜索锁；盲进程绝不接触源标签 $y_S$。

### 3.3 目标端白化、参数化超参接口与两步适配

令可配置超参组为 $(s_0, \tau, \lambda_w, w_{\max})$，**默认主输出 `Full` 严格锁定原稿值 $(4.0, 2.0, 0.03, 1.5)$**（即网格 `H14`）：

1. **退化拦截、白化与分解**：若 `n_t < 2` 或源端已导出 `degenerate_calibration=True`（源单类、$\nu < \nu_{\min}=10^{-8}$ 或 $\kappa < \kappa_{\min}=10^{-6}$），**在任何除法前**直接返回 `p0.copy()`；否则计算 $a=L^{-1}d$，$\kappa=\|a\|_2$（再次断言 $\kappa \ge 10^{-6}$），$Z=(W_T-\Phi_T B)L^{-\top}$，$z=Za/\kappa$，$o=Z(-a_2,a_1)^\top/\kappa$。
2. **源信号收缩**：$F_s = \nu \|L^{-1}[d]_+\|_2^2$，$\alpha = (F_s / (F_s + s_0))^2$。$\alpha=0$ 直接返回 `p0.copy()`。
3. **目标信噪比截断**：对测试基 $U\in\mathbb{R}^{n_t\times r}$ 与当前概率 $q$：
   $$e_i=u_i(z_i-\kappa q_i),\quad g=\frac1{n_t}\sum_i e_i,\quad h=\frac1{n_t}U^\top o,\quad K=\frac1{n_t}U^\top[\Phi_T,q],$$
   $$V = \frac{\sum_i(e_i-g)(e_i-g)^\top}{n_t(n_t-1)} + K G K^\top + hh^\top + 10^{-9}I_r,\quad \Delta(U,q)=\left[1-\frac{\tau\cdot r}{\max(g^\top V^{-1}g,10^{-12})}\right]_+\frac{g}{\kappa}.$$
4. **步骤一（Level）与双变量不阻断契约**：
   - $\ell=\operatorname{logit}(\operatorname{clip}(p_0,10^{-6},1-10^{-6}))$，$p=\sigma(\ell)$；
   - 取 $U=\mathbf{1}$，算 $\text{inc}=\Delta(\mathbf{1},p)_0$；限幅 $m=\operatorname{clip}(\bar p+\text{inc},\overline{\sigma(\ell-2)},\overline{\sigma(\ell+2)})$；
   - 若 $\text{inc}\neq 0$，用 `brentq` 在 $[-80,80]$ 求唯一根 $b_0$ 满足 $\overline{\sigma(\ell+b_0)}=m$（求根失败立即抛 `ArithmeticError`），令 $b=\alpha b_0$；若 $\text{inc}=0$ 则令 $b=0$。
   - **严格维护两个变量（与原稿 §3.11 第 513–525 行完全一致）**：令 `pb = expit(ell + b)`（当 $b=0$ 时即 `pb = expit(ell)`），同时令 `base = pb if b != 0 else p0.copy()`。若 `level_only=True` 则返回 `base`；**否则即使 `b == 0` 仍继续进入步骤二，使用 `pb` 参与重排**，仅当步骤二也无更新时才返回 `base`（确保两步均零时精确返回原始 `p0`）。
5. **步骤二（Shape）**：
   - 对 $\Phi_{T,1:}$ 居中做薄 SVD，保留 $s_j \ge 0.2\sqrt{n_t}$ 的列令 $X=\sqrt{n_t}U_{T,\mathrm{keep}}$，$D_*=[\mathbf{1},X]$；
   - 算 $\delta=\Delta(X,p_b)$，$M=D_*^\top p_b/n_t + (0,\delta^\top)^\top$。若无保留列或 `not np.any(delta)`，返回 `base`；
   - 否则以初值 $\theta_0 = [b, 0, \dots, 0]^\top$ 调用 `trust-exact`（精确梯度与 Hessian，`gtol=1e-10, maxiter=100`）最小化
     $$\frac1{n_t}\sum_i\log(1+e^{\ell_i+D_{*,i}\theta})-\theta^\top M + \frac{\lambda_w}{2}\|w\|_2^2.$$
     严格按原稿 §3.8 & §3.11 验收：检查 `np.isfinite(res.x).all()`、`np.isfinite(res.jac).all()` 且 `np.max(np.abs(res.jac)) <= 1e-6`（不单独依赖 `res.success`），违背即抛 `ArithmeticError`。
   - 收缩 $w_* = \alpha \hat w / \max(1,\|\hat w\|_2 / w_{\max})$，再用 `brentq` 在 $[-80,80]$ 求标量截距 $b_*$ 使 $\overline{\sigma(\ell + X w_* + b_*)} = \bar p_b$（求根失败抛 `ArithmeticError`），输出 $q^* = \sigma(\ell + b_* + X w_*)$。

### 3.4 全部机制对照臂的精确定义

| 对照臂 | 精确实现 | 排除的替代解释 |
|---|---|---|
| `E1` / `E4` / `E37` | 纯源冻结预测 $p_0$ | 收益全部来自骨干或集成 |
| `SourceW` & `SourceW_Mix` | 在源端 2 维折外 $W_S$ 上按历史 `host12_linear.py` 口径拟合 FP64 L-BFGS-B $C=1$ 自由截距 LR（单类源直接输出常概率 `float(y_S[0])`；两类源未收敛或非有限抛 `ArithmeticError`），直接预测 $W_T$ 得 `SourceW`；`SourceW_Mix = 0.5 * p0 + 0.5 * SourceW` | 只需把属性排列直接加入源端预测，无需目标域矩匹配 |
| `Level` | `adapt(..., level_only=True)`（只执行步骤一，返回 `base`） | 收益全来自整体阈值/先验校准 |
| `Shape` | 跳过步骤一（固定 $b=0, p_b=p, \text{base}=p_0$），直接执行步骤二并锁定最终均值等于 $\bar p$；步骤二无更新时返回 `p0.copy()` | 重排必须依赖先验先移动 |
| `Full` | 默认参数 `H14` 执行完整两步 | 预注册主模型 |
| `Shuffle_00..19`（派生 `Shuffle`） | 保留 `Full` 步骤一得到的 $b, p_b, \text{base}$；步骤二前用固定 PCG64 种子 `1402..1421` 对目标行索引做联合置换，将 $(z_i,o_i)$ 同步置乱，保持 $\Phi_T, p_b$ 原序；分别求解并封存 20 份预测，评分时每单元取 20 次指标均值 | 目标批边际分布或噪声波动本身足以解释重排增益 |
| `DescReplace` | 将 `measure()` 的双通道输入由 `(A_1, A_2)` 替换为完整 `(C, D)`（S 轨宽 17 与 8），其余 $\Phi$、4 折标定与 `adapt()` 完全不变 | 普通全局描述符（扣掉前两主成分后的剩余维度）即可替代属性排列 |
| `Wrong1`, `Wrong2`（派生 `WrongAvg`） | 固定同一源 $s$，在另两个供体目标域 $t'\notin\{s,t\}$（按域编号升序）各自运行默认 `Full`，从供体 SVD 坐标还原参数：设供体中心 $\mu$，若发生 Shape 更新则 $\gamma=V_{\mathrm{keep}}\operatorname{diag}(\sqrt{n_{t'}}/s_j)w_*$、$b_{\mathrm{raw}}=b_*-\mu^\top\gamma$；若仅发生 Level 更新则 $\gamma=0, b_{\mathrm{raw}}=b$；若无更新则直接返回当前目标 `p0.copy()`。将 $\sigma(\ell_T + b_{\mathrm{raw}} + \Phi_{T,1:}\gamma)$ 应用于当前目标（**不在当前目标重拟合截距，不读供体类别**）。评分时每单元取两者指标均值 | 任意一批无标签目标图求出的参数方向都同样有效 |

---

## 4. 严格 $K=0$ 27 格超参搜索协议

**原则**：固定默认 `Full`（`H14`）始终是唯一确认性主输出；`Tuned` 单独列报；全部 27 格预测（S-E37）在盲阶段一并封存，仅在评分后用于绘制事后灵敏度与诊断上界，**绝不以目标成绩最高格替代主结果**。

### 4.1 固定 27 格笛卡尔网格（`H01..H27`）

按 `(source_s0, target_tau, shape_reg)` 从外到内循环编号 `H01..H27`：
- `source_s0` $\in \{1.0,\ 4.0,\ 9.0\}$；
- `target_tau` $\in \{1.0,\ 2.0,\ 3.0\}$；
- `shape_reg = (ridge_w, w_max)` $\in \{(0.01, 2.5),\ (0.03, 1.5),\ (0.10, 1.0)\}$。
- 其中 **`H14 = (4.0, 2.0, 0.03, 1.5)`** 与原稿默认 `Full` 逐参数一致，实现须校验 `max(|S_Grid_H14 - S_Full|) == 0.0`。

### 4.2 源内嵌套留出、20 锁 / 40 宿主选择与确定性规则

每个 `(S, source s, outer seed i)` 对应一条锁记录，共 20 条记录、40 次宿主选择。
- 每个 **S 轨锁记录**（20 个）分别保存两个独立胜出格：**`winner_E37`**（用内层 4 成员均值 `inner_E4` 选出）与 **`winner_E1`**（仅用内层第 0 成员 `inner_E1` 选出，全程不依赖多成员集成）；

1. **源内按边数稳定切分**：仅使用源 $s$ 全部图，按 `(无向边数 m, 原图号)` 升序稳定排列。取最小 $k=\lfloor n_s/8 \rfloor$（135 张）为 `Vlow`、最大 $k$（135 张）为 `Vhigh`、其余中间 75%（814 或 815 张）为内层拟合集 `H`。三子集均恢复原始相对顺序，两验证端严禁进入任何内层训练、PCA 或探针标定。
2. **内层无泄漏基模型与留出推理**：
   - `inner-train` 仅读 `H` 图与 `H` 类别，从零训练 4 个内层成员（GINE + CPU FP32→FP64 R1 LR），种子用 `SeedSequence([14003, track_code, s, i, m]).generate_state(2, dtype=uint32)`（`m=0..3`，`track_code`: S=1，两整数依次作 Torch 初值与批序种子）。
   - `inner-infer`（无标签权限）读入无标签 `Vlow, Vhigh` 与冻结内层状态，分别在 `(H → Vlow)` 和 `(H → Vhigh)` 上计算 27 格适配预测并冻结落盘。
3. **唯一确定性选择规则（由 `inner-select` 读取冻结预测与留出源标签执行）**：
   - 对每个宿主（`inner_E4` 或 `inner_E1`）和每格 `H01..H27`，计算 `(Vlow, Vhigh)` 等权均值 `mean_ACC`（%）、`mean_BA`（%）、`mean_AUC`（%）、`mean_NLL`（nat，截断 $[10^{-6}, 1-10^{-6}]$）：
     1. 保留 `mean_ACC >= max(mean_ACC) - 0.15`（pp）的候选集（270 图上 1 图步长 `0.37037 pp`，等价于保留 ACC 完全并列格并防浮点抖动）；
     2. **单类验证端处理**：若 `Vlow` 或 `Vhigh` 任一端为单类，**同时跳过 BA 与 AUC 两级**（记录 `single_class_tail_reason`），直接进入下一步 NLL；否则依次按 `max mean_BA`（容差 `1e-12`）→ `max mean_AUC`（容差 `1e-12`）筛选；
     3. 按 `min mean_NLL`（容差 `1e-12`）筛选；
     4. 仍并列则优先默认格 `H14`，最后按数字编号 `H01..H27` 升序取首。
   - **退化兜底**：仅当 `H` 单类或任一验证端为空时，锁定 `H14` 并标注 `search_evaluable=false`。任何数值/工程异常均不触发兜底。
4. **盲阶段引用与计算契约（消除 B2 歧义）**：
   - `S_Tuned` 直接引用 `S_Grid_{winner_E37}`（逐位相等）；
   - **`S_E1_Tuned` 在盲阶段按 `adapt(S_E1, winner_E1)` 仅计算选中格**（无需公开额外 27 个 E1 网格键；当 `winner_E1 == H14` 时须与 `S_E1_Full` 逐位相等）。

---

## 5. 预注册预测矩阵、指标与机器可执行裁决

### 5.1 每单元 86 个输出键（60 单元 × 86 键 = 5,160 组预测）

| 轨道与宿主 | 输出键清单 | 键数 | 派生指标键（评分时计算） |
|---|---|---:|---|
| **S 轨 · S-E37（主宿）** | `S_E37`, `S_SourceW`, `S_SourceW_Mix`, `S_Level`, `S_Shape`, `S_Full`, `S_DescReplace`, `S_Wrong1`, `S_Wrong2`, `S_Tuned` | 10 | `S_WrongAvg` |
| **S 轨 · S-E37 Shuffle** | `S_Shuffle_00` .. `S_Shuffle_19`（PCG64 种子 `1402..1421`） | 20 | `S_Shuffle`（20 次指标均值） |
| **S 轨 · S-E37 网格** | `S_Grid_H01` .. `S_Grid_H27`（校验 `S_Grid_H14 == S_Full`） | 27 | —（事后诊断上界） |
| **S 轨 · S-E1（首成员）** | `S_E1`, `S_E1_SourceW_Mix`, `S_E1_Level`, `S_E1_Shape`, `S_E1_Full`, `S_E1_DescReplace`, `S_E1_Wrong1`, `S_E1_Wrong2`, `S_E1_Tuned` | 9 | `S_E1_WrongAvg` |
| **S 轨 · S-E1 Shuffle** | `S_E1_Shuffle_00` .. `S_E1_Shuffle_19` | 20 | `S_E1_Shuffle` |
| **合计** | S 轨 | **86** | 4 个派生臂，24 项配对比较 |

### 5.2 评估指标、21 个显式分层与精确零边界

- **逐单元指标与退化定义（全量保留分子分母与原因码）**：
  - `ACC`（%）：`p >= 0.5` 判正，精确有理数 `correct / n * 100`。
  - `AUC`（%）：全局 ROC-AUC（真并列计 0.5）；若目标单类则输出 `null` + `reason="single_class_target"`。
  - `within_bucket_AUC`（%）：目标图按 `(无向边数 m, 原图号)` 升序后 `array_split(..., 3)`，分子为三桶一致对数之和（真并列计 0.5，乘 2 用整数保存），分母为三桶总有效正负对数之和；**若总有效对数为 0 则输出 `null` + `reason="no_valid_pairs"` + `denominator=0`**。
  - `BA`（%）：`0.5 * (TP/n1 + TN/n0) * 100`；单类目标输出 `null` + `reason="single_class_target"`。
  - `minority_recall`（%）：记 $n_1=\sum \mathbf{1}[y=1], n_0=\sum \mathbf{1}[y=0]$；单类目标输出 `null` + `reason="single_class_target"`；$n_1 < n_0$ 取正类召回 `TP/n1 * 100`；$n_0 < n_1$ 取负类召回 `TN/n0 * 100`；**两类等频（$n_1 = n_0$）取 $\min(\text{recall}_0, \text{recall}_1)$ 并记 `minority_class="tie_min"`**。
  - `NLL`（nat，截断到 $[10^{-6}, 1-10^{-6}]$，另报越界比例）与 `Brier`（截断到 $[0, 1]$）。
  - 另报纠正数、破坏数、净纠错、零更新比例（步骤一跳过、步骤二跳过、全零）、预测正率与平均预测概率。
- **21 个显式分层 ID**：
  1. `macro`（12 方向等权，每方向先等权平均 5 种子）
  2. `up`（$s>t$，6 向）
  3. `down`（$s<t$，6 向）
  4. `focus_M3_to_M0_M1`（`M3->M0, M3->M1`，原稿 §2.2 聚焦偏差方向）
  5. `hard_M0_M3_both`（`M0->M3, M3->M0`，极远端双方向）
  6–9. `source_M0`, `source_M1`, `source_M2`, `source_M3`（各聚合 3 个目标）
  10–21. `dir_M0_to_M1` .. `dir_M3_to_M2`（全部 12 个有向方向）
- **Null 传播、`drop_best_dir` 定义与精确零边界**：
  - **`drop_best_dir` 显式公式**：对任意配对比较 `(A, B)`，先对 12 个有向方向 $d$ 各自求 5 个外层种子的配对 ACC 差值均值 $\Delta_d = \frac{1}{5}\sum_{i=0}^{4}(\mathrm{ACC}_{A,d,i} - \mathrm{ACC}_{B,d,i})$；删去 $\Delta_d$ **最大**的一个方向（若并列，按 `(s, t)` 升序取首删去），再对剩余 11 个方向取等权均值 $\frac{1}{11}\sum_{d \neq d^*}\Delta_d$（禁止按绝对 ACC 排序删方向）。
  - 任一必需单元指标为 `null` 时，对应分层均值、bootstrap CI 及依赖该指标的 Gate 均记为 `null` / `UNEVALUABLE`，**不得通过 Gate**，禁止丢弃样本补均值。
  - 对 `ACC / BA / AUC / within_bucket_AUC / minority_recall` 及派生臂（`WrongAvg / Shuffle`）保留精确整数分子分母（Python `Fraction`），主重抽（`default_rng(14011).integers(5, size=(4, 2000, 5))`，按源聚类重抽 5 个外层种子）与**敏感性同步重抽**（`default_rng(14012).integers(5, size=(2000, 5))`，四源共享同组外层种子）的 2.5% / 97.5% 线性分位点均用**精确有理数线性插值判零**。`1e-12` 容差仅用于 W/T/L 计数，绝不替代 Gate 的严格 `> 0` 判定。区间仅反映固定划分下按源重抽的经验波动。

### 5.3 机器可执行顺序裁决表（主链：`S-E37`；副链独立同口径复核）

以下每个 Gate 按未舍入精确值判定；任一依赖指标为 `null` 则该 Gate 判定 `UNEVALUABLE`（视为未通过）：

| Gate | 适用宿主 | 精确判定逻辑（全为 `AND`，除非显式标注 `OR`） | 通过 / 未通过后的允许结论 |
|---|---|---|---|
| **Gate 1（Q1 实用与防偏置）** | `S_Full` vs `S_E37` | `macro ACC CI_low > 0` **AND** `drop_best_dir ACC point > 0` **AND** `macro BA CI_high >= 0` **AND** `macro within_bucket_AUC CI_high >= 0` **AND** `macro minority_recall CI_high >= 0` **AND** `(count_dirs(minority_recall_diff < 0) < 12)` | **通过**：进入 Gate 2。<br>**未通过**：**停止扩展默认 `S_Full`**；继续评估下方 Gate 1L。 |
| **Gate 1L（Level 诊断例外，不覆盖 Gate 1）** | `S_Level` vs `S_E37` | 同 Gate 1 全部 6 项条件应用于 `S_Level − S_E37`（仅当 Gate 1 未通过时作为收缩路径） | **通过**：允许记为“无标签先验校准候选（仅 Level），停止 Shape 重排”。<br>**未通过**：结束本版排列矩路线。 |
| **Gate 2（Q2 重排独立贡献）** | `S_Full / S_Level / S_Shape`（需 Gate 1 通过） | `((S_Full − S_Level) macro ACC CI_low > 0 OR ((S_Full − S_Level) macro AUC CI_low > 0 AND (S_Full − S_Level) macro within_bucket_AUC CI_low > 0))` **AND** `(S_Shape − S_E37) macro AUC point > 0` **AND** `(S_Shape − S_E37) macro within_bucket_AUC point > 0` | **通过**：进入 Gate 3。<br>**未通过**：若 `S_Level − S_E37` 满足 `macro ACC CI_low > 0`，结论收缩为“仅无标签先验校准”；否则记“机制未分离”。 |
| **Gate 3（Q3 目标联合配对）** | `S_Full`（需 Gate 2 通过） | `(S_Full − S_Shuffle) macro ACC CI_low > 0` **AND** `(S_Full − S_WrongAvg) macro ACC point > 0` **AND** `(S_Full − S_SourceW_Mix) macro ACC point > 0` | **通过**：证实依赖目标批联合矩，进入 Gate 4。<br>**未通过**：放弃“目标标签混合矩改善重排”主张。 |
| **Gate 4（Q4 排列独特性）** | `S_Full`（需 Gate 3 通过） | `(S_Full − S_DescReplace) macro ACC CI_low > 0` | **通过**：支持属性排列探针相对普通描述符的独特价值。<br>**未通过**：停止把属性排列作为核心创新点。 |
| **Gate 5（Q5 单模型复核）** | `S_E1` | 独立执行 Gate 1–4，含 1L，不补救 S-E37 |
| **Gate 6（Q6 源内搜索兑现）** | 仅 `S_Tuned` | `(Tuned − Full) macro ACC point > 0` **AND** `(Tuned − E37) macro ACC point > 0` **AND** `(Tuned − Full) macro AUC CI_high >= 0` **AND** `(Tuned − Full) macro within_bucket_AUC CI_high >= 0` | **通过**：建议外测新集保留源内选参规则。<br>**未通过**：仅保留固定默认 `Full`。不改变 Gate 1–4 裁决。 |

- **公开标尺（仅列跨协议点差）**：[DisRFM Table 22](../../../docs/disrfm_baseline.md)，锁定 `DisRFM-H = 74.3167%`、`DisRFM-S = 74.6833%`（不逐方向拼最优）。
- **扩展决策**：仅当 `S-E37` 通过 Gate 1–3（或 Gate 1L 明确证实稳定无偏置的 Level-only 校准且用户批准收缩路线）时，冻结本套代码与超参，在 PROTEINS 与 NCI1 上开展外部验证；若 Gate 1 与 Gate 1L 均未通过，结束本版路线。

---

## 6. 隔离、复核、测试与资源排程

### 6.1 严格 $K=0$ 路径统一与 Landlock ABI v1 闭合访问矩阵

- **统一路径规范（无冲突、禁止覆盖）**：
  - 私有运行工作目录、按域图缓存、私有标签分片、模型检查点与盲预测载荷**统一且仅存于** `/root/autodl-tmp/TQG-GDA/experiments/GraphCPF-v14/results/Mutagenicity/<run_id>/`（仓库 `.gitignore` 忽略，位于 `/root/autodl-tmp`，每次正式运行必须为全新 `<run_id>`）；
  - 仓库外收据目录**统一且仅存于** `/root/autodl-tmp/v14_receipts/Mutagenicity_<run_id>/`（仓库外绝对路径，全新目录，禁止覆盖）；
  - 公开报告发布至 `experiments/GraphCPF-v14/reports/Mutagenicity/`，运行日志发布至 `experiments/GraphCPF-v14/logs/Mutagenicity/run.log`。
- **按 `(track, domain)` 分离的无标签缓存与 Landlock ABI v1 闭合角色矩阵**（每个受限角色在访问数据前启用 Landlock ABI v1 白名单，并实测一条允许路径成功 + 至少一条越权路径返回 `EACCES` 写入日志）：

| 角色与阶段 | 允许读取 | 允许写入 | Landlock 实测拒读目标 |
|---|---|---|---|
| `prepare-graphs` | 4 份无类别 TU 文件、4 份 `idx_*.npy` | `cache/S/domain_{0..3}.npz` 及按边数稳定切分后的独立内层无标签缓存 `domain_{0..3}_H.npz`、`domain_{0..3}_Vlow.npz`、`domain_{0..3}_Vhigh.npz` | `Mutagenicity_graph_labels.txt` |
| `prepare-source` | 4 份 `idx_*.npy`、`Mutagenicity_graph_labels.txt`（仅按获准图号定长读取） | `0700` 分片目录、`0600` 分片（全源及 `H/Vlow/Vhigh`）与外部准备收据 `prepare/{s}/prepare.json` | 其他源输出目录 |
| `inner-train(S,s)` | **仅** `cache/S/domain_{s}_H.npz` + `labels_s{s}_H.npy` | 本源各种子内层模型、PCA、4 折探针常量 | **`domain_{s}_Vlow.npz`、`domain_{s}_Vhigh.npz`、完整 `domain_{s}.npz`**、他域图缓存 `t≠s`、他源分片、`Vlow/Vhigh` 标签、总标签文件 |
| `inner-infer(track,s,i)` | **仅** `cache/S/domain_{s}_Vlow.npz` + `cache/S/domain_{s}_Vhigh.npz` + 内层冻结状态 | 内层 27 格冻结留出预测 | **全部标签文件**（含 `H/Vlow/Vhigh`、总标签）、`domain_{s}_H.npz` 与他域缓存 |
| `inner-select(track,s,i)` | 仅内层冻结留出预测 + `labels_s{s}_Vlow.npy` + `labels_s{s}_Vhigh.npy` | `search_lock_{track}_s{s}_i{i}.json`（S 含 `winner_E37, winner_E1`） | 他源任何文件、总标签文件 |
| `source-train(track,s)` | 仅 `cache/S/domain_{s}.npz` + `labels_s{s}.npy` | 本源 37×5 冻结 GNN+R1 LR、PCA、`SourceW` LR、4 折映射、标定常量 $(B,d,L,\nu,G)$（或 `degenerate_calibration=True`） | **全部他域图缓存 `t≠s`**、他源分片、总标签文件 |
| 屏障 `SOURCE READY` | 4 源 × S 轨全部完成并核对承诺后发布唯一 `SOURCE READY <sha>` | 收据 `source/source.json` | — |
| `blind-adapt(S,s,i)`（`SOURCE READY` 之后） | `cache/S/domain_{t}.npz`（$t\neq s$ 无标签）+ 本源 `s` 导出的冻结 GNN/R1 LR/PCA/SourceW/4 折映射/标定常量/`search_lock` 胜出格 ID | **仅写出本轨键**（S 轨每单元 **86 键**）及无类别盲诊断（含同源跨目标 `Wrong1/Wrong2` 供体参数还原） | **全部源分片、全部内层标签、总标签文件、他源模型与搜索指标** |
| `blind-coordinator` | S 轨（86 键）盲预测载荷、摘要与覆盖计数 | 核验 S 轨精确覆盖每单元 **86 键**（60 单元 × 86 = 5,160 组），原子发布 `BLIND FREEZE <sha>` + 外部盲摘要 `blind/blind.sha256` | **全部标签与类别分片** |
| 独立 `score` → 独立 `verify` | 先验外部盲摘要、快照与收据链，再读目标真实类别 | `score` 写 4 份确定性报告（`REPORT.md`, `results_units.json`, `results_aggregate.json`, `diagnostic_summary.json`）及独立 `score/` 收据并输出 `SCORED <sha> units=60 predictions=5160`；`verify` 从头重算逐字节比对并输出 `INDEPENDENT VERIFY <sha> units=60 predictions=5160 rescored=True` | 禁止覆写已封存对象 |

### 6.2 盲阶段无类别诊断（不读目标类别）

盲阶段随 `blind_manifest.json` 汇总记录：每域 `A_1, A_2` 非零率、$\Phi_S$ 秩、目标 SVD 奇异值与保留轴数、源端探针强度 $F_s$ 与 $\alpha$、源类别刻度 $\kappa$ 与 $d$ 的正负号、目标端信噪比 $g^\top V^{-1} g$（步骤一与步骤二）、正交漂移项 $\|h\|_2$ 占比、步骤一/步骤二激活率与触及限幅比例、20 个源内搜索锁（40 个宿主选择）分布以及 `Grid_H14 == Full` 逐位校验结果。

### 6.3 实现与独立复核双轮测试清单（合成标签，绝不读真实标签）

实现会话与全新上下文独立复核会话须各跑完整一遍 `pytest -v -p no:cacheprovider`（私有临时目录，单线程，零跳过）：

| 测试组 | 最少覆盖项与精确容差 |
|---|---|
| 1. 图解析与排列 | 链/环/星/团/多分量/重边/孤点测试 `layout()` 与朴素定义对比（FP64 绝对差 $< 10^{-12}$）；节点重编号与图置换不变性（FP64 绝对差 $< 10^{-12}$）；随机置换节点属性期望趋零验证 |
| 2. V14 数值参考一致 | 合成数据与真实无类别拓扑+合成标签上，生产实现与原稿 §3.11 参考代码逐图比对（最大绝对差 $< 10^{-12}$）；复现原稿 §3.9 六种合成情景；校验目标行顺序置换不变性与保均值误差（$< 10^{-12}$）；`Level=0 & Shape≠0`、极端概率截断（`0/1`）、两步均零精确返回 `p0`；`trust-exact` 与 `brentq` 失败抛 `ArithmeticError` |
| 3. 对照臂、搜索与网格不变量 | `SourceW`（含单类源回退）/`Level`/`Shape`/`Shuffle`(20 种子固定)/`DescReplace`(宽 17 vs 8)/`WrongDomain`(SVD 逆变换、仅 Level、无更新三分支)；27 格无重名且 `Grid_H14 == Full` **逐位相等**；S 锁 `winner_E37 != winner_E1` 合成测试及 `winner_E1 == H14` 时 `S_E1_Tuned == S_E1_Full` **逐位相等**；单端单类、双端单类、空端回退测试；`Vlow/Vhigh` 标签扰动不改内层拟合与预测 |
| 4. 骨干对拍与硬件确定性 | S 轨 GINE 与 [V12 host12.py](../../GraphCPF-v12/src/host12.py) 构造顺序、CPU FP32 冻结编码 → FP64 R1 读出与 LR 逐位对拍；RTX 4080 SUPER 上串行（`W=1`）vs 所选并发（`W=W_gpu`）非计时张量与预测**逐位一致** |
| 5. 评分、退化与裁决 | 手算合成 ACC、AUC（含真并列/单类）、桶内 AUC（含全单类桶 `null`）、BA、少数类召回（含等频 `tie_min` 与单类 `null`）、NLL、Brier、20 次 Shuffle 均值、WrongAvg、按源聚类与同步重抽 2,000 次精确有理数判零、`null` 阻断 Gate、全部 Gate 1–6 / 1L 分支覆盖 |
| 6. 端到端小闭环与防篡改 | 4 域 × 2 种子 × 每域 24 张合成图 × S 轨 × 27 格完整闭环，24 单元 × 86 键 = 2,064 组预测（含 Landlock ABI v1 跨源/跨阶段实测拒读、篡改索引/分片/预测/搜索锁/评分报告均在正确阶段拒绝、独立 `verify` 逐字节复算返回 `rescored=True`） |

### 6.4 RTX 4080 SUPER 单卡多进程并发与手动启动规范

#### 工作量盘点（Mutagenicity，5 种子，S 轨，从零训练）

| 阶段 | 模型 / 任务数 | 单项规模 | 并发策略 | 预估参考 |
|---|---:|---|---|---:|
| 1. 无标签图准备与 `layout` | 4,337 图 | 均 30 点 / 31 边 | CPU `W_cpu=8`（已实测单线程 4.17s） | < 0.1 min |
| 2. S 轨 GNN 训练（全源 E37 + 内层 E4） | 740 + 80 = **820** 模型 | 3×64 GINE，200 轮，batch 64 | RTX 4080 SUPER 多进程队列，默认 `W_gpu=12`（可由 `--gpu-workers` 调整，受 80% 显存红线 `26,208 MiB` 约束） | ~13–20 min |
| 3. CPU FP32→FP64 编码、R1 LR、4 折标定与 20 锁选参 | 820 编码 + 20 锁 | CPU FP32 编码 + FP64 读出/LR | CPU `W_cpu=8`（17 核，每进程单线程 BLAS） | ~2–4 min |
| 4. 目标盲适配（60 单元 × 86 键）与 `BLIND FREEZE` | 5,160 组预测 + 诊断 | FP64 CPU | CPU `W_cpu=8` | ~1–2 min |
| 5. 独立 `score` + 独立 `verify`（`rescored=True`） | 全量重算 + 2,000 次重抽 | FP64 CPU | 单进程严格隔离 | ~1–2 min |
| **合计** | **820 模型 + 5,160 预测** | — | 禁 TF32、确定性算法、单线程数值库 | **~17–28 min** |

**按用户指令明确取消的约束与启动规范**：
- **不设 175 分钟软截止，不设超时自动停机**；正式运行由用户手动挂到服务器（如 `tmux` / `nohup`）直至全流程与独立复算自然完成。
- **不做放行前微基准实测**；实现与独立复核仅通过合成单测验证 `W_gpu=1` 与 `W_gpu=12` 的同硬件逐位等价性，正式默认采用 `W_gpu=12, W_cpu=8`（可在启动脚本中覆盖）。
- **独立启动脚本**：实现阶段须提供 `scripts/launch_mutagenicity.sh`（只读核验 GPU 0 PCI/UUID 空闲、固定单线程与确定性环境变量、在 `/root/autodl-tmp/v14_receipts/` 下自动创建全新收据目录与外部审核记录 JSON，并调用 `bash scripts/formal.sh --datasets Mutagenicity --review ...`），方便用户 review 后一键挂到服务器。

---

## 7. 交付物与公开归档边界

- 私有产物仅保存在被 `.gitignore` 忽略的 `results/Mutagenicity/<run_id>/` 与仓库外收据 `/root/autodl-tmp/v14_receipts/Mutagenicity_<run_id>/`，**严禁 Git 提交**。
- 正式归档（按文件白名单暂存）：`docs/EXPERIMENT_DESIGN.md`、`docs/GraphCPF_V14_Graph_Label_Moments_CN.md`、`configs/plan.json`、`datasets/Mutagenicity/plan.json`、`src/`、`scripts/`、`tests/`、`logs/unit_tests.log`、`logs/Mutagenicity/run.log`、`reports/Mutagenicity/{blind_manifest.json, diagnostic_manifest.json, REPORT.md, results_units.json, results_aggregate.json, diagnostic_summary.json, run_record.json, ANALYSIS.md, archive.json}`、`reports/SUMMARY.md` 及仓库总台账更新。
- 独立分析阶段由全新上下文独立分析会话（Codex）基于封存台账与诊断撰写 `reports/Mutagenicity/ANALYSIS.md`。
