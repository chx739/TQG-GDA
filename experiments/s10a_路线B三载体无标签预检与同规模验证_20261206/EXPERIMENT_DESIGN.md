# S10a 实验设计规范：路线 B 三类升级版数学载体无标签预检与同规模验证

**实验目录**：`experiments/s10a_路线B三载体无标签预检与同规模验证_20261206/`  
**实验性质**：**两阶段路线 B 机制验证与淘汰预检**。复用 S6/S7/S8/S8b/S8c/S9 已冻结核验资产（**零 GNN 重训**，纯 CPU 约 2–4 分钟），在 **Mutagenicity Track B（30 单元）** 与 **`ogbg-molhiv` S6/S8c（4 单元）** 双数据集上，对交叉验证筛选出的 **三类 $G \to Y$ 路线 B 升级版数学载体** 执行：
- **Phase 1（严格无标签预检与盲封存，零 `H` 标签）**：严格配对生成目标适配解 $s_A$ 与同容量纯源对照 $s_S$（隔离源建模增益 $s_S - s_{\text{raw}}$ 与真正来自无标签目标池 $A$ 的增量 $s_A - s_S$）；计算无标签精确淘汰上界 `rank_gain_bounds`（相对 `raw`、`fixed_fusion` 与 $s_S$）、两半 $A$ 稳定性（Spearman）、等节点数图对换序率与先验区间/稳定性诊断，封存 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`）；
- **Phase 2（授权开发评分与 `[DIAGNOSTIC-ORACLE]` 容量审计）**：校验盲清单后按备案白名单读取 `H` 标签，统一评估全集、Q5、**精确同节点数 `AUC_{=V}`** 及 **`|V_i - V_j| \le 2` 近同规模配对**上的排序与校准指标（附按图配对 bootstrap 95% 区间），并单列 `[DIAGNOSTIC-ORACLE]` 容量上界（含“源图非负重加权上界”与各载体基函数的 5 折折外上限）。

**严禁修改 S1–S9 或 `cela/` 任何文件；所有 `[DIAGNOSTIC-ORACLE]` 结果严禁作 UDA 方法结果引用。**

---

## 1. 上游资产与强制 SHA-256 校验

1. **Mutagenicity Track B（30 单元：`node`/`edge` × `P0`/`P2`/`P3` × `3405..3409`）**：
   - 校验 S8 `manifest_frozen.json`（`6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7`）、S8b `blind_manifest.json`（`252a05547f7656f4256ab293ef7476261cfed1601fc3202bb9a661ea26f47215`）及 S9 `blind_manifest.json`（`dd0d51dc63733932ddc65b6b7b66e922d19e2f54186f92a85ac8b1d317b25083`）；
   - 只读复用 S8 冻结基础分数/参考池/角色（`source`, `calibration`, `target` $A$, `evaluation` $H$）、S8b 冻结池化特征（`results/features/{split}-{seed}.npz`）与 S9 冻结原始图化学 1-hop 签名缓存（`results/cache/{split}.npz`）。
2. **`ogbg-molhiv` S6/S8c（4 单元：`full_gine`/`strict_gine` × `H0`/`H3`，种子 `3405`）**：
   - 校验 S6 `a-3405-native/FROZEN.json`（`835231362fa926ba5b63fbee3d56d00eded8196863e42f2c1590ce804700f873`）、`b-3405-native/FROZEN.json`（`cfc2c3e024ab202d8ba030ea7845a844332986919a40263f50cfc58ceec29bf5`）、S8c `blind_manifest.json`（`74b80a8b6d7798b7831a4d0a250ed3504aad92a667643d84145df6160d068389`）及 S9 `blind_manifest.json`（`dd0d51dc63733932ddc65b6b7b66e922d19e2f54186f92a85ac8b1d317b25083`）；
   - 只读复用 S8c `results/features/{full_gine,strict_gine}/{role}.npz`、`results/wl.npz`、`results/blind_predictions.npz`、`results/blind_artifacts.json` 及 S9 `results/cache/mol.npz`。

---

## 2. 共同防自欺工具（Phase 1 无标签淘汰界 + Phase 2 严格同规模指标）

1. **无标签精确秩增益上下界 `rank_gain_bounds(old, new, k)`（Mann–Whitney 精确恒等式）**：
   - 对任意 $n$ 张无标签图上的两个固定分数 $s_0, s_1$，记 $d_i = \operatorname{rank}(s_{1i}) - \operatorname{rank}(s_{0i})$（升序平均秩 `rankdata(..., method='average')`），将 $d$ 升序排列为 $d_{(1)}\le\dots\le d_{(n)}$：
     $$L_k = \frac{\sum_{j=1}^k d_{(j)}}{k(n-k)}, \qquad U_k = \frac{\sum_{j=n-k+1}^n d_{(j)}}{k(n-k)}.$$
   - 对每个载体的 $s_A$，在无标签目标池 $A$（及 `molhiv H3_A` 的 Q5 子池）上，分别相对 **`gine_raw`**、**`fixed_fusion`**、以及**同容量纯源对照 $s_S$** 报告：
     - **全先验包络上界** $\max_{1\le k < n} U_k$；
     - **敏感性先验情景上下界**（`molhiv`: $\pi\in\{0.03, 0.058, 0.14\}$；`Mutagenicity`: $\pi\in\{0.34, 0.50, 0.55\}$）；
     - **等节点数图对换序率**：在 $A$ 内所有满足 $|V_i|=|V_j|$ 的随机抽样图对（固定种子最多 10,000 对）中，$s_A$ 相对 `gine_raw` 和相对 $s_S$ 改变先后顺序的比例（确认不是纯 $b(V)$ 规模平移）。
2. **两半 $A$ 稳定性审计（仅用无标签 $A$）**：
   - 将 $A$ 按固定种子随机均分为互斥两半 $A_1, A_2$，分别在 $A_1$ 与 $A_2$ 上独立估计目标域参数，在同一完整 $A$（及 `H`）上比较两组预测的 Spearman 相关与关键统计稳定性；正式部署参数再合并全 $A$ 估计。
3. **Phase 2 严格同规模指标 `AUC_{=V}` 与 `AUC_{|ΔV|≤2}`**：
   - 在评价集 $H$（及 `H3_H Q5`）上，除整体 ROC-AUC / AP / NLL / Brier / NatAcc / EqAcc 外，额外计算：
     - **精确同节点数加权 AUC**：$\text{AUC}_{=V} = \frac{\sum_v n_{v+} n_{v-} \text{AUC}_v}{\sum_v n_{v+} n_{v-}}$（仅纳入含正负两类的节点数桶 $v$，同时记录纳入的阳性数、异类对总数与占全部异类对比例）；
     - **近同规模配对 AUC（$|V_i - V_j| \le 2$）**：在所有满足 $|V_i - V_j| \le 2$ 的正负图对上计算一致率（解决 `H3_H Q5` 稀疏大尾单节点数样本不足问题）；
     - 报告 $s_A - s_S$ 的**按图配对 bootstrap 95% 区间**（200 次固定种子重抽，Mutagenicity 跨种子同步图 ID 绑定）。

---

## 3. 三类路线 B 升级版数学载体精确规范

每个载体必须同时产出目标适配版 $s_A$、同容量源池对照版 $s_S$，以及两者与冻结 `WL-SVM` 在参考池 $A$（Mutagenicity 沿用 S8 `A_r`）上的 50/50 秩融合版本。

### 载体 1（`exposure_partial_id`）：带化学 1-hop 根签名的局部位点暴露部分识别与目标 Minimax 排序后悔
- **升级点**（针对 `6.2-astra` 微型核算中“4 个高 IQR 激活通道源 NLL 差且 $s_A=s_S$”的弱点）：改用 **S9 已冻结的化学 1-hop 根签名计数 $N_k(G)$**（源训练集 Top-$K$ 化学功能团 $K \le 32$，含 3 类环角色交汇指示，完全由源训练确定，零目标泄露）加冻结末层 `L1_mean` 的前 2 个源主轴作为背景调节 $u(G)\in\mathbb{R}^2$：
  - 注意极性：在 `molhiv` 中分子事件 $E$ 即 $Y=1$；在 `Mutagenicity` 中按原 TU 语义 $E$ 为 mutagen（报告 $Y=1$ 为 nonmutagen，故 $P(Y=1\mid G) = 1 - P(E\mid G) = e^{-\Lambda_m(G)}$，同时记录正反极性以防误设！主版本统一按“事件 $E$ = 两数据集上少数/突变事件，即 `molhiv` 的 $Y=1$ 与 `Mutagenicity` 的 $Y=0$”建模）。
  - 6 个暴露模板（$\alpha_m \in \{0, 0.5, 1.0\}$ × 含/不含背景项 $\gamma_m^\top u(G)$）：
    $$\Lambda_m(G) = \exp\!\big(b_m + \gamma_m^\top u(G)\big)\,|V(G)|^{-\alpha_m}\sum_{k=0}^{K-1}\theta_{mk}\,N_k(G), \qquad \theta_{mk}\ge 0,\;\sum_k \theta_{mk}=1$$
    （采用 `logsumexp`/`expm1` 数值稳定实现，以源训练 Bernoulli NLL + 轻度熵/狄利克雷防退化正则 $10^{-4}\sum_k (\theta_{mk}-1/K)^2$ 用 L-BFGS-B 拟合）。
  - **源可行集合 $\mathcal{M}$**：在源校准/验证折上计算每模板逐图 NLL，保留相对最优模板配对均值差不超过 1 个标准误的模板组成 $\mathcal{M}$。
  - **无标签目标 Minimax 排序后悔选模**：候选分数集包含 $\mathcal{M}$ 中每个成员的 $p_m$ 及其等权概率平均 $\bar{p}_{\mathcal{M}}$；在目标池 $A$（固定种子抽 10,000 对独立图对；`molhiv H3` 额外对 $A$ 的 Q5 子池抽 10,000 对，取全体与 Q5 的较大后悔）上最小化精确人口 AUROC 后悔：
    $$R_{m,A}(s) = \frac{\mathbb{E}_{A\times A}\big[|\Delta_m|\,e(s, \Delta_m)\big]}{2\pi_{m,A}(1-\pi_{m,A})}, \qquad s_A = \arg\min_{s}\max_{m\in\mathcal{M}} R_{m,A}(s)$$
    （$\pi_{m,A}=\mathbb{E}_A[p_m]$；若 $\pi_{m,A}\in\{0,1\}$ 或退化则安全截断并标记不可判）。同时记录目标先验部分识别区间 $[\min_{m\in\mathcal{M}}\pi_{m,A},\,\max_{m\in\mathcal{M}}\pi_{m,A}]$、最坏后悔值 $\min_s\max_m R_{m,A}(s)$ 及相对源选 $s_S$（相同规则在源校准/训练池上选）的后悔降幅。
  - **融合变体**：额外报告将选出 $s_A$（与 $s_S$）与冻结 `gine_raw`、`wl_raw` 在 $A$ 上做 50/50 秩融合的结果。

### 载体 2（`dual_proxy_bridge`）：面向同规模目标图对的正交化学双代理条件矩桥
- **升级点**（针对 `6.2-astra` 微型核算中“`H1 val` 仅 62 正例 + 三档标量 WL/GINE 桥奇异值塌陷至 0.013”的弱点）：
  1. **样本扩容 + 交叉拟合防过拟合**：使用整个源训练集 `S`（`molhiv H1 train` 有 **247 个正例**，4× 于 `H1 val`！Mutagenicity `P1 train` 有 ~1,100 图）配合 5 折交叉拟合（out-of-fold）构造结构代理基，避免把拟合误差带进桥方程；
  2. **结构正交的低维化学双代理**：
     - 代理 $\phi(W)\in\mathbb{R}^{p_W}$：基于 S9 冻结的 **1-hop 化学功能团频率分布**在源训练集上拟合的 5 维（或 4 维）源标准化主轴 + 常数项（纯 1-hop 化学组成，不经过 GINE 或 3-hop WL！）；
     - 工具代理 $\psi(Z)\in\mathbb{R}^{p_Z}$：基于冻结 **3-hop `WL-SVM` 分数的源 4 分位桶指示 + 冻结 `L1_q90` 第一源主轴的 2 分位桶指示**（构成**过识别**矩系统 $p_Z > p_W$，允许做独立的源留出剩余矩 $J$-检验！）；
     - 目标读出基 $x(G)\in\mathbb{R}^{d_X}$：冻结末层 `L1_mean` 与 `L1_max` 各自在源端拟合的前 8 个主轴 + 截距（共 17 维，严格低秩防过拟合；同步做同基底的纯源标签岭回归对照）。
  3. **稳健白化奇异值检验与目标投影**：
     - 在源端计算白化矩矩阵 $M_S = \mathbb{E}_S[\psi(Z)\phi(W)^\top]$ 的奇异值，并通过 **200 次源图间打乱 $W$（保持 $(Y,Z)$ 配对）** 构造独立性置换零分布 95% 分位；
     - 用正则化最小二乘 $\hat{a} = (M_S^\top M_S + \tau_a I)^{-1} M_S^\top t_S$（$\tau_a = 10^{-2}$，另记 $\tau_a=10^{-3}$ 敏感性）求解桥系数，并计算目标矩投影：
       $$b_A = (C_A + \tau_x I)^{-1} K_A \hat{a}, \qquad b_S = (C_S + \tau_x I)^{-1} K_S \hat{a}$$
       （$C_A=\mathbb{E}_A[xx^\top], K_A=\mathbb{E}_A[x\phi(W)^\top], \tau_x = 10^{-2}$）；
     - **核心无标签诊断**：① 源 5 折留出剩余矩标准化残差；② 100 次源图 bootstrap 传播到先验矩 $\hat{\pi}_T = \mathbb{E}_A[\phi(W)^\top \hat{a}]$ 的 95% 区间宽度、以及绝对修正量前 20% 的目标图对中符号在 ≥90% 重抽中保持一致的比例；③ 两半 $A$ 的 $x^\top b_A$ Spearman；④ 弱奇异子空间 $P_{\text{weak}}$ 的配对未识别宽度均值 $2B\|\Delta x^\top C_A^\dagger K_A P_{\text{weak}}\|_2$；⑤ 在 $A$ 内**相同 $|V|$ 桶内打乱 $W$** 检查 $b_A$ 是否真靠同规模定向信号。

### 载体 3（`target_laplacian_and_node_dr`）：目标 2-hop WL 流形拉普拉斯正则 + 节点测度逆密度比去稀释
包含两个彼此清晰分离、均不依赖伪标签的子载体：

- **3A（`target_wl_laplacian`）：目标流形局部核拉普拉斯二次正则**
  - 在冻结末层 256 维（Mutagenicity 为 128 维）标准化表示 $z(G)$ 上，为每个目标无标签图 $G\in A$ 提取 **L2 归一化 2-hop 带边 WL 子树特征向量** $\varphi_2(G)$（沿用 `wl.py` / `wl_geometry.py` 源词表，严格不含目标未见颜色或全色归一化均可，明确采用源投影 L2 归一化以匹配 S8c 已验证的 96.8% `H3_A` 覆盖）；
  - 在目标池 $A$ 上构建对称 $k$-NN 相似度图（$k = 15$，余弦相似度截断于 $\ge 0$）及其归一化图拉普拉斯 $L_A = I - D_A^{-1/2} W_A D_A^{-1/2}$，构造严格半正定目标畸变算子 $\mathbf{\Delta}_{\text{Lap}}(A) = \frac{1}{|A|} Z_A^\top L_A Z_A$；
  - 求解严格凸源监督 + 目标流形平滑读出头（同时构建源池拉普拉斯对照 $\mathbf{\Delta}_{\text{Lap}}(S) = \frac{1}{|S|} Z_S^\top L_S Z_S$ 生成 $s_S$，以及纯超额目标协方差对照 $\mathbf{\Delta}_{\text{cov}}(A) = (\Sigma_A - \Sigma_S)_+$）：
    $$\min_{w, b}\; \frac{1}{|S|}\sum_{i\in S}\ell(w^\top z_i + b, y_i) + \frac{\rho}{2}\|w\|_2^2 + \frac{\lambda}{2} w^\top \mathbf{\Delta}_{\text{Lap}}(A)\, w$$
    （$\rho$ 取源验证最优基础岭，$\lambda$ 按迹归一化 $\lambda = \lambda_0 / \max(\operatorname{tr}(\mathbf{\Delta})/d, 10^{-8})$，固定测试 $\lambda_0 \in \{0.1, 1.0, 10.0\}$，主报告预定 $\lambda_0 = 1.0$ 以避免在 $H$ 上挑参，全部 3 个值完整记录）。
- **3B（`node_density_ratio`）：节点测度级逆密度比去稀释读出**
  - 在 `bfn4jet` 只读回放提取每张图的冻结末层节点嵌入 $U(G)\in\mathbb{R}^{|V(G)|\times d_u}$（`molhiv` $d_u=128$，Mutagenicity $d_u=64$）——仅流式计算、不落盘全节点张量；
  - 仅用无标签源节点与目标 $A$ 节点（为提速与平衡，最多确定性抽样各 100,000 个节点），拟合带 $L_2$ 正则的域二分类逻辑回归估计节点对数密度比 $\log \frac{p_S^{\text{node}}(u)}{p_T^{\text{node}}(u)}$，截断权重 $\omega_{\text{node}}(u) = \operatorname{clip}_{[0.2, 5.0]}(\exp(\hat{\ell}_{\text{dom}}(u)))$；
  - **两个无标签变体**：
    1. `node_dr_all`：用全部源节点 vs $A$ 节点估 $\omega_{\text{node}}(u)$；
    2. `node_dr_neg`（专防 Mutagenicity P3 34%→55% 先验富集误压毒效团！）：用**源负类图（$Y=0$）节点** vs $A$ 节点估背景密度比 $\omega_{\text{neg}}(u) = \operatorname{clip}_{[0.2, 5.0]}(p_S^{\text{node}}(u\mid Y=0) / p_T^{\text{node}}(u))$；
  - 对每张图 $G$ 计算去稀释均值池化 $\tilde{h}_{\text{mean}}(G) = \frac{\sum_{v\in V(G)} \omega(u_v) u_v}{\sum_{v\in V(G)} \omega(u_v)}$，分别评估：（i）直接替换冻结 `head` 的 `L1_mean` 块输出 log-odds；（ii）用源端 `L1_mean` 线性头评分（对应同容量纯源对照 $s_S$ 即普通未加权 `mean`，$\omega \equiv 1$）。

---

## 4. Phase 2 `[DIAGNOSTIC-ORACLE]` 容量边界审计（严禁作 UDA 引用）

在 Phase 2 盲评分完成后，追加两项极轻的 `[DIAGNOSTIC-ORACLE]` 容量检验：
1. **源图非负重加权上界（`oracle_source_reweight`）**：在 `molhiv H3`（`full_gine` / `strict_gine`）与 `Mutagenicity P3` 上，检验在冻结 `L1_mean_max` 空间上允许用目标 $H$ 训练折挑选源图非负权重 $w_i \in [0, 10]$（按 $H$ 训练折 1 步梯度影响函数构造有益源图重加权，5 折留出折评价），回答“重加权源图样本本身到底有没有容量恢复 H3 的 +20 pp”。
2. **三载体基函数折外监督上界**：对载体 1（化学 1-hop 暴露模板族）与载体 2（17 维目标读出基 $x$）在 $H$ 上跑 5 折分层 CV，并同时报告整体、Q5 与精确 `AUC_{=V}`，直接回答“若某载体失败，是因为基函数容量不够，还是因为无标签方向没找对”。

---

## 5. 工程、盲门控与单元测试约束

1. **目录自包含**：全部文件放在 `experiments/s10a_路线B三载体无标签预检与同规模验证_20261206/` 内（`configs/plan.json`, `README.md`, `.gitignore`, `run.sh`, `scripts/`, `tests/`）。
2. **两阶段严格盲门控**：
   - `bash run.sh all --jobs 4`：临时目录 `pytest`（写 `unit_tests.log`）→ Phase 1 盲计算与无标签预检（零 `H` 标签读取！）→ 封存 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`）→ Phase 2 校验盲清单后授权读取 `H` 标签，完成评分、同规模指标、`[DIAGNOSTIC-ORACLE]` 容量审计、`REPORT.md` 渲染与 `diagnostic_manifest.json` → 独立子进程 `verify`；
   - `bash run.sh verify`：独立进程核对全部上游资产、`blind_manifest.json`、`diagnostic_manifest.json` 及 `REPORT.md` 逐字节重渲染一致，打印 `INDEPENDENT VERIFY {...}`。
3. **单元测试（临时目录、零真实 `H` 标签访问）**：
   - `rank_gain_bounds` 精确性测试：验证任意合成标签配置下真实 $\Delta\text{AUC}\in[L_k, U_k]$，且存在精确达到 $L_k$ 和 $U_k$ 的标签配置；$s_1 = s_0$ 时 $L_k = U_k = 0$；
   - `AUC_{=V}` 与 `AUC_{|ΔV|≤2}` 检验：验证纯规模平移 $s' = s + f(|V|)$ 在 `AUC_{=V}` 上严格不变；单类 $|V|$ 桶安全跳过且正确统计覆盖率；
   - 载体 1 暴露模型测试：数值稳定 `logsumexp`/`expm1`、$\theta$ 单纯形约束、无标签后悔公式 $R_{m,A}(s)$ 与暴力全对枚举精确一致（误差 `< 1e-12`）；
   - 载体 2 双代理桥测试：在满足排除限制的合成潜变量数据上，验证 $x^\top b_A$ 精确恢复 $E_T[Y\mid X]$（含反号旋转！）且源留出剩余矩归零；
   - 载体 3 拉普拉斯与节点逆密度比测试：验证 $Z_A^\top L_A Z_A$ 严格半正定、平移/先验不变；合成膨胀背景节点下 $\omega_{\text{node}}$ 精确恢复原均值；
   - 盲门控与双数据集合成端到端冒烟测试：篡改 $H$ 不改变 Phase 1 拟合与 $A$ 诊断；未封存或篡改盲产物拒绝读 `H` 标签（`PermissionError`）；走通 Phase 1 → 盲封存 → Phase 2 → `REPORT.md`（无标签预检与 `[DIAGNOSTIC-ORACLE]` 严格分章）→ 独立子进程 `verify`。
