# 研究设计与方法定型：图规模分布偏移下的非可识别性与对称截距解耦主动消歧（`ad_v4_unified`）

> **文档状态**：基于 S1–S13b 全量封存实验（覆盖 5 个真实图数据集 × 3 种主流 GNN 主干 × 升降规模双向 = **30 Scopes / 94 独立实验单元**）整合定型；所有方法公式与冻结超参数均与已封存代码及 SHA-256 盲测清单逐项对齐。  
> **核心定位**：**100% 面向图域适配（Active Graph Domain Adaptation under Size-Shift，不做 CV/图像任务）**——在完全冻结源域 GNN 骨干的前提下，仅用极少目标图标签（如 $K=20$ 张图）在冻结表征空间中完成安全、可识别、零负迁移的图规模偏移消歧。

---

## 0. 这次定型的决定

经过从 S8（目标结构对比残差适配）出发的连续六轮假设检验与反事实诊断（S8 → S8b/S8c → S9 → S10a/b → S11A → S11B/v2 → S12 → S13 → S13b），我们正式做出以下**定型决定**：

1. **范式定型为“极小预算主动图域适配（Active GDA）”**：在图规模分布偏移（Size-Shift）中，规模变化与标签先验偏移强耦合，纯无标签域适配存在根本的**方向不可辨识性**；但冻结 GNN 表征内蕴藏巨大线性纠偏上限。因此不再做昂贵且脆弱的 GNN 无监督微调，而是锁定**“冻结 GNN 表征 + 极少目标图预算（$K=20$）+ 源锚定线性消歧”**。
2. **主方法锁定为 `ad_v4_unified`（零数据集超参）**：由四个有机耦合的组件构成——① 无标签方向门控源锚点 + 退火同规模多假设委员会；② 稀有阳性感知的概率空间 BALD + 加权 K-Means 查询；③ **双侧对称 1 维截距解耦 CV** 的源锚定动态更新；④ **嵌套外层折 OOF + 查询居中 + `fixed_fusion` 公共尺度 $\sigma_{\text{ref}}$ 锚定**的凸单纯形融合。
3. **停止继续魔改主方法，转入投稿收官证据补齐**：`ad_v4_unified` 已在全 5 数据集 × 3 主干 × 30 场景（94 单元）的 `single` 与 `+WL` 双视图及同规模指标 `AUC_=V` 上**全部刷新历史纪录、95% CI 统计显著超越全部基线、三大主干 30/30 全胜且实现零负迁移**。下一阶段（S14，当前暂缓待确认）仅补齐外部顶会主动学习基线对照、100% Target Oracle 上限、跨比例预算与完整 8 项逐组件消融。

---

## 1. 从已有实验（S1–S13b）中保留哪些结论

### 1.1 已有证据与对应设计约束

| 轮次 | 核心实验与实证结论 | 对最终方法 `ad_v4_unified` 的直接约束 |
|---|---|---|
| **S2–S7** | 建立双阶段盲测封存协议；等权秩融合 `fixed_fusion` 稳健优于源 GNN（`+1.60 pp`）；无标签结构选择在 `30/30` 单元全部回退 | 保留 `fixed_fusion` 作为最强零标签安全锚点与公共参考尺度 $\sigma_{\text{ref}}$；放弃纯无标签模型选择 |
| **S8** | `Mutagenicity` 70 单元验证目标 2-hop WL 局部结构对比加权残差头（`target_contrast` Acc 73.38% / AUROC 79.70%），相对均匀对与置乱对照无稳定净增量（0/6） | 单靠目标局部结构加权源监督残差不足以突破无标签天花板，必须先解剖表征上限与偏移机理 |
| **S8b / S8c** | 线性上限解剖：`Mutagenicity P3` 冻结特征线性旋转上限 `+4.6–6.5 pp`；`ogbg-molhiv H3` 冻结 512 维线性上限高达 **`0.8162`**（`Q5 +22–30 pp`）；证伪无先验特征对齐与未适配 SLD-EM | **核心转折点**：瓶颈不在重训 GNN 骨干，而在冻结表征空间中存在源域无法辨识的目标域线性方向歧义 |
| **S9** | CELA v4 交叉局部子结构指数倾斜前置生杀门槛（34 单元）：Gate 1 监督上界 `0/3 FAIL`，正式退役指数倾斜路线 | 不再在子结构密度比/指数倾斜上消耗精力 |
| **S10a / S10b** | 外部顶会 TTA 对照（`TENT`/`EATA`/`SAR`/`SizeShiftReg`）：三项神经 TTA 全部 0 增益或多数类熵崩塌；同时意外发现纯源 2-hop WL 拉普拉斯算子与源样本重加权 Oracle（`H3` 0.753）潜力 | 证实神经 TTA 在图 Size-Shift 失效；保留纯源 WL 算子与源重加权作为候选动态头 |
| **S11A** | 规模差加权 WL 不变正则（`size_weighted_wl/1`）：在全部 **4/4 小→大升规模（`up`）**方向跨双数据集显著净胜基线（95% CI 下界 `>0`），但降规模（`down`）无益反损 | 固化为**无标签方向门控源锚点（`dir_source_anchor|S`）**：$\Delta|V|>0$ 启用规模差 WL 算子，$\Delta|V|\le 0$ 保持源岭回归 |
| **S11B / S11B-v2** | 极少目标标签（$K=20$）打穿零标签天花板；升级概率空间 BALD + 加权 K-Means + 退火 `divdis_v2` 后，`mol/full H3` 冲至 `0.7339`（4–6× 稀有阳性富集），全 10 向 `+WL` 断层第一 | 固化 `ad_v2_query` 查询与退火 `divdis_v2` 委员会 |
| **S12** | 零调参外推至 3 个全新数据集（`NCI1`/`DD`/`molbbbp`）+ `GCN`/`GIN` 新主干（60 单元）：`TENT` 失效、传统主动 `DFR`（含 `SimATTA`）暴跌 `-7~-11 pp`；同时精准暴露**“规模耦合标签先验偏移欺骗固定截距 CV 选大 $\mu$”**根因（致 `DD/up/gin` `-16 pp`、`molhiv/up/gcn` `-3.3 pp`） | 必须做源锚定正则（不能用纯目标 DFR）；必须将 1 维标签先验截距偏移从高维权重 CV 中彻底解耦 |
| **S13 / S13b** | 落地**双侧对称 1 维截距解耦 CV** + **嵌套 OOF + 查询居中 + $\sigma_{\text{ref}}$ 尺度锚定统一融合（`ad_v4_unified`）**，全 30 Scope / 94 单元刷新全部纪录且零负迁移；并实证捕获**“主动高尾抽样 CV 悖论”** | 确立 `ad_v4_unified` 为最终定型主方法，并将高尾 CV 悖论纳入理论边界分析 |

### 1.2 从纯无监督 GDA / 现有 Active DA 到 `ad_v4_unified` 到底改变了什么？

| 维度 | 传统无监督 GDA / 神经 TTA（`TENT`/`EATA`/`SizeShiftReg`） | 通用/CV 主动域适配（`SimATTA`/`CLUE`/`BADGE` + DFR） | 本文方法 **`ad_v4_unified`（Active GDA）** |
|---|---|---|---|
| **目标域标注需求** | 0 标签（面临方向不可辨识性硬瓶颈） | $K$ 标签，直接重训线性头或微调网络 | 仅 $K=20$ 张目标图，**完全冻结 GNN 主干** |
| **图规模先验建模** | 无方向区分，常在 `up`/`down` 顾此失彼 | 完全忽略图结构与规模偏移几何 | **无标签方向门控 + 规模差加权 WL 拉普拉斯源锚点** |
| **极稀有阳性选样** | 无 | 纯熵/梯度/聚类易在 3.5% 稀有类失明或重复 | **同规模正交多假设委员会 + 概率空间 BALD 加权 K-Means**（4–6× 富集） |
| **高维小样本防过拟合** | 熵最小化在类不平衡下发生多数类崩塌 | $K=20 \ll d=512$ 下 DFR 严重过拟合（暴跌 7–11 pp） | **双侧对称 1D 截距解耦 CV + 1-SE 安全门控 + 嵌套 OOF 凸单纯形**（零负迁移） |

---

## 2. Research Question 与 Motivation

### 2.1 主研究问题
> 在图分类的**跨规模分布偏移（Graph Size-Shift）**下，当源域已训练好任意图神经网络（`GCN`/`GIN`/`GINE`）且目标域同时伴随剧烈的**规模耦合标签先验偏移**与**极端类别不平衡**时：能否在不重新训练昂贵 GNN 骨干、且不引入任何数据集专属超参数的前提下，仅靠**极少目标图标签（$K=20$）**在冻结表征空间中实现**跨数据集、跨主干、双向稳健且零负迁移的图域消歧**？

### 2.2 核心理论与机制洞察
1. **规模偏移下的线性方向不可辨识性与冻结表征可恢复性**：
   - 在源域小图分布上，所有在源域等价（同样拟合 $\mathcal{D}_S$）的线性分类头（Rashomon Set）在目标域大图上会沿图规模捷径方向剧烈分叉；纯无标签目标数据无法唯一辨识哪一分支对应真实语义。
   - 然而冻结 GNN 的倒数第二层表征已经保留了足够的局部子结构信息（S8b/S8c 线性上限验证），因此只需极少能最大程度区分同规模歧义分支的目标标签，即可在低自由度下完成方向消歧。
2. **规模耦合先验偏移对交叉验证的“截距欺骗”机制（S12 → S13b 解决）**：
   - 真实图规模偏移普遍伴随巨大的标签先验漂移（如 `DD_up` 阳性率从 `34.6%` 骤降至 `10.8%`）。
   - 若直接用未校准截距的源锚点（$\mu=0$）与放开 512 维权重的候选更新（$\mu>0$）比较平衡 NLL CV，大 $\mu$ 仅凭“顺带拉动 1 维标量截距修正先验偏移”就能轻松越过 1-SE 门槛，却在 512 维空间用 20 个点严重扭曲排序方向（导致 `DD/up/gin` 暴跌 `-16 pp`）。
   - **解法**：在 CV 的每一折训练集中，对 $\mu=0$ 与所有 $\mu>0$ 候选**双侧对称地拟合固定斜率为 1 的 1 维阻尼截距偏移**，将“标量先验校准”与“高维方向旋转”彻底正交解耦。
3. **查询集中心化与尺度锚定机制（S13 → S13b 解决）**：
   - 主动查询（尤其是稀有阳性高尾富集）导致 $Q_K$ 的 logit 均值显著偏离无标签目标池 $A$ 的总体均值，同时不同候选头（稀有类静态头截距 $\approx -3.5$ vs 平衡动态头截距 $\approx 0$）存在量纲与截距鸿沟；若简单做单位方差归一化（$\sigma=1$），又会暗中放大单纯形先验正则项 $\tau_{\text{uni}}$ 的相对权重。
   - **解法**：统一按 **$Q_K$ 均值居中、无标签池 $A$ 标准差归一化、再乘回 `fixed_fusion` 公共参考尺度 $\sigma_{\text{ref}}$**。
4. **已知统计边界——主动高尾抽样 CV 悖论（Selection-Biased Active CV Paradox，S13b 新发现）**：
   - 在 3.5% 极稀有阳性的 `ogbg-molhiv H3` 上，高倍率富集使 $Q_{20}$ 100% 挤在高概率尾部的难边界样本中（约 5 真阳性 + 15 难假阳性，不含 99% 普通背景负样本）。此时局部 $Q_{20}$ 内部的折外平衡 NLL 看不到动态头相对 99% 背景池 $A \setminus Q_{20}$ 获得的 `+6.5 pp` 全局排序分离收益，导致对称 CV 偏保守地回退至零点锚点。

### 2.3 核心工作假设与适用边界
- **适用场景**：图分类（分子图、生物蛋白图等）跨规模分布偏移（升规模与降规模双向），支持任意预训练冻结 GNN 骨干（`GCN`/`GIN`/`GINE`）。
- **边界条件**：依赖源域特征与局部 2-hop WL 结构信息存在可迁移语义；当预算过小导致 $Q_K$ 为单类（$n_{\min}=0$）时，算法严格退化为零标签安全锚点（保证零负迁移）。

---

## 3. 方法总览与符号

### 3.1 信息流

```mermaid
flowchart TD
    IN["输入: 有标签源域 D_S / D_cal + 冻结 GNN + 无标签目标池 D_A + 预算 K"]
    S1["阶段一（无标签）<br/>方向门控源锚点 dir_source_anchor|S + 5 个退火同规模 divdis_v2 头<br/>→ 10 头静态委员会 (L_A^stat, P_A, pi)"]
    S2["阶段二（主动选样）<br/>概率空间 BALD 效用 U_v2 = H(p_bar) + JSD<br/>→ U_v2 加权确定性 K-Means + Medoid 选出 Q_K → Oracle 返回 y_{Q_K}"]
    S3["阶段三（源锚定动态更新）<br/>① 双侧对称 1D 截距解耦 CV 方向头 (ad_v4_dir_sym)<br/>② KL 受控影响函数源重加权头 (reweight)"]
    S4["阶段四（统一对齐融合 ad_v4_unified）<br/>10 静态头 + 2 嵌套外层折 OOF 动态头<br/>→ Q_K 居中 / A 标准差归一化 / sigma_ref 尺度锚定<br/>→ 方向先验正则凸单纯形融合 → 输出目标盲测集 D_H 预测 (+可选 WL 秩融合)"]

    IN --> S1 --> S2 --> S3 --> S4
```

### 3.2 主要符号

| 符号 | 含义 |
|---|---|
| $\mathcal{D}_S, \mathcal{D}_{\text{cal}}, \mathcal{D}_A, \mathcal{D}_H$ | 源训练集、源校准集、目标无标签适配池、目标盲测评估集（图 ID 严格互斥） |
| $X_S, X_A, X_H \in \mathbb{R}^{\cdot \times d}$ | 由源训练集均值/标准差标准化的冻结 GNN 倒数第二层表征 |
| $X^{\text{pca}} \in \mathbb{R}^{\cdot \times 64}$ | 源域 PCA-64 主子空间投影表征 |
| $\Delta|V| = \text{median}(|V_A|) - \text{median}(|V_S|)$ | 无标签目标与源域中位节点规模差（决定 `up` / `down` 方向门控） |
| $\hat{D}_{\text{size}}$ | 仅在源域构建的 2-hop 规模差加权 WL 拉普拉斯半正定惩罚算子 |
| $Q_K \subset \mathcal{D}_A,\ y_{Q_K}$ | 经物理 `ActiveOracle` 查询得到的 $K$ 张目标图索引及其真实标签 |
| $\omega_j,\ n_{\min}$ | $Q_K$ 上的类别平衡权重（$\omega_j = 1/(2 N_{y_j})$）与少数类样本数 |
| $\sigma_{\text{ref}}$ | 零标签强锚点 `fixed_fusion` 在无标签池 $A$ 上截断 logit 的标准差 |

---

## 4. 阶段一（无标签）：方向门控源锚点与退火同规模多假设委员会

### 4.1 源域基线头与固定融合参考
1. 在 $(X_S, y_S)$ 上训练源域岭回归逻辑分类头 `base`，在 $\mathcal{D}_{\text{cal}}$ 上择优正则系数 $\rho^*$：
   $$(\hat{w}_{\text{base}}, \hat{b}_{\text{base}}) = \arg\min_{w,b} \frac{1}{N_S}\sum_{i \in S} \ell_{\text{BCE}}(y_i, x_i^\top w + b) + \frac{\rho^*}{2}\|w\|_2^2$$
2. 提取纯拓扑局部 2-hop WL 核特征，计算源校准的 `wl_raw` 及与源 GNN 等权秩融合的 `fixed_fusion`，记录公共参考尺度 $\sigma_{\text{ref}} = \text{std}\!\big(\text{clip}(L_{A,\text{fixed\_fusion}}, -12, 12)\big)$。

### 4.2 规模差加权 WL 拉普拉斯算子与无标签方向门控（`dir_source_anchor|S`）
仅在源训练集 $\mathcal{D}_S$ 上以 2-hop WL 特征构建 $k$-近邻图 $W$（$k=10$），按对数节点规模差加权：
$$W^{\text{size}}_{ij} = W_{ij} \cdot \left(\frac{\log(1+|V_i|) - \log(1+|V_j|)}{\text{std}(\log(1+|V_S|)) + \epsilon_{\text{size}}}\right)^2$$
令 $L_{\text{size}}$ 为支持集（剔除孤立点对角项）上的归一化图拉普拉斯矩阵，构造迹归一化半正定惩罚算子：
$$\hat{D}_{\text{size}} = \text{scale}\!\left(\text{PSD}\!\left(\frac{1}{N_S}\tilde{X}_S^\top L_{\text{size}} \tilde{X}_S\right)\right)$$
在其约束下拟合抗规模捷径源头 `sw_wl`（$\lambda_{\text{dir}}=1.0$）：
$$(\hat{w}_{\text{sw}}, \hat{b}_{\text{sw}}) = \arg\min_{w,b} \frac{1}{N_S}\sum_{i \in S}\ell_{\text{BCE}}(y_i, x_i^\top w + b) + \frac{1}{2} w^\top (\rho^* I + \lambda_{\text{dir}}\hat{D}_{\text{size}}) w$$
经无标签方向门控输出源方向锚点：
$$(\hat{w}_{\text{dir}}, P_{\text{dir}}) = \begin{cases} (\hat{w}_{\text{sw}},\ \lambda_{\text{dir}} \hat{D}_{\text{size}}), & \Delta|V| > 0 \ (\texttt{up}) \\ (\hat{w}_{\text{base}},\ 0), & \Delta|V| \le 0 \ (\texttt{down}) \end{cases}$$

### 4.3 退火同规模正交多假设头（`divdis_v2`）与 10 头委员会
将目标池 $A$ 按节点规模划分为若干同规模图组 $\mathcal{G}$（每组 $\ge 5\text{–}10$ 张图），在 PCA-64 空间组内居中构造同规模 Gram 矩阵 $G_{\text{same}} = \sum_{g \in \mathcal{G}} \tilde{X}^{\text{pca}\top}_{A,g}\tilde{X}^{\text{pca}}_{A,g}$。从排斥集 $\mathcal{R} = \{\hat{w}^{\text{pca}}_{\text{base}}\}$ 出发，顺序训练 $5$ 个多假设头，每个头沿退火网格 $\eta \in \{0.5, 0.2, 0.08, 0.03, 0.01\}$ 最小化：
$$\frac{1}{N_S}\sum_{i \in S}\ell_{\text{BCE}}(y_i, x_i^{\text{pca}\top} w + b) + \frac{\rho^*}{2}\|w\|_2^2 + \eta \sum_{u \in \mathcal{R}}\left(\frac{w^\top G_{\text{same}} u}{\sqrt{w^\top G_{\text{same}} w}\sqrt{u^\top G_{\text{same}} u} + \epsilon}\right)^2$$
接受首个在源校准集上满足 $\text{CE} \le \text{CE}_0 + 0.05$、$\text{AUC} \ge \text{AUC}_0 - 0.03$ 且最大同规模余弦相关 $< 0.98$ 的解加入 $\mathcal{R}$（否则安全回退 $\hat{w}^{\text{pca}}_{\text{base}}$）。最终将 **5 个结构先验头**（`0: gnn_raw`, `1: wl_raw`, `2: fixed_fusion`, `3: dir_source_anchor|S`, `4: 对偶先验`）与 **5 个 `divdis_v2` 头**打包为 10 头委员会，按同规模秩相关 $> 0.995$ 去重并赋予均匀权重 $\pi \in \Delta^{10}$，概率矩阵 $P_A = \sigma(\text{clip}(L^{\text{stat}}_A, -12, 12))$。

---

## 5. 阶段二（极少预算主动选样）：稀有阳性感知的概率空间 BALD 聚类查询（`ad_v2_query`）

### 5.1 概率空间 BALD 复合效用
在校准概率空间定义每张无标签目标图 $x \in \mathcal{D}_A$ 的不确定性与委员会互信息（JSD）联合效用（$\gamma_{\text{jsd}} = 1.0$）：
$$\bar{p}(x) = \sum_{m=1}^{10} \pi_m P_{A, xm}, \qquad U_{v2}(x) = H\!\big(\bar{p}(x)\big) + \gamma_{\text{jsd}} \cdot \left[H\!\big(\bar{p}(x)\big) - \sum_{m=1}^{10} \pi_m H\!\big(P_{A, xm}\big)\right]$$
相比秩空间方差，概率空间 BALD 完整保留了极稀有阳性（如 `ogbg-molhiv` 3.5%）的高概率尾部动态范围，实测将稀有阳性捕获率提升至随机抽样的 **3.9×–5.0×**。

### 5.2 确定性 $U_{v2}$ 加权 K-Means + 类内 Medoid 折中选点
1. 取 $U_{v2}$ 最高的 $N_{\text{cand}} = \min\!\big(N_A, \max(10K, \lceil 0.25 N_A\rceil, 200)\big)$ 张图构成候选池 $\mathcal{C}$；
2. 在 PCA-64 空间执行确定性 $U_{v2}$ 加权最远点初始化（首中心取 $\arg\max U_{v2}$，后续按最大 $U_{v2}(x)\cdot\min_c\|z_x - \mu_c\|_2^2$ 选满 $K$ 个中心），随后运行至多 60 轮 $U_{v2}$ 加权 Lloyd 迭代（空簇按最大加权残差确定性分裂）；
3. 在每个聚类簇 $\mathcal{C}_c$ 内按中位归一化距离 $\tilde{d}_c(x) = \|z_x - \mu_c\|_2 / (\text{median}(d_c) + 10^{-8})$ 选取代表点：
   $$x_c^* = \arg\max_{x \in \mathcal{C}_c} \frac{U_{v2}(x)}{1 + 0.5\,\tilde{d}_c(x)}$$
组成 $Q_K = \{x_1^*, \dots, x_K^*\}$，经物理 `ActiveOracle` 仅获取 $y_{Q_K}$。

---

## 6. 阶段三（极少目标标签下的稳健更新）：双侧对称 1 维截距解耦 CV 与 KL 源重加权

对 $Q_K$ 做确定性 3 折分层划分 $\{(\text{tr}_r, \text{va}_r)\}_{r=1}^3$，构造 2 个受源域强锚定的动态纠偏头：

### 6.1 动态头 ①：双侧对称 1 维截距解耦方向头（`ad_v4_dir_sym`）
- **方向锚定目标函数**：对步长 $\mu \in \{0.25, 1, 4, 16, 64\}$（受少数类样本护栏约束：$n_{\min}=0 \Rightarrow \mu=0$；$n_{\min}=1 \Rightarrow \mu \le 0.25$；$n_{\min}=2 \Rightarrow \mu \le 1.0$），在源海森 Cholesky 预处理空间用 L-BFGS-B 求解：
  $$\min_{w,b} \frac{1}{N_S}\sum_{i \in S}\ell_{\text{BCE}}(y_i, x_i^\top w + b) + \frac{\rho^*}{2}\|w - \hat{w}_{\text{dir}}\|_2^2 + \frac{1}{2}w^\top P_{\text{dir}} w + \mu \sum_{j \in Q_K}\omega_j \ell_{\text{BCE}}(y_j, x_j^\top w + b)$$
- **双侧对称 1 维阻尼截距校准（核心根治先验偏移欺骗 CV）**：定义固定斜率为 1 的 1 维阻尼截距求解器（阻尼 $\delta = 0.01$，由 Brent 求根精确解）：
  $$\hat{c}(s, y) = \arg\min_{c \in \mathbb{R}} \sum_{j} \omega_j \ell_{\text{BCE}}(y_j, s_j + c) + \frac{\delta}{2} c^2$$
  对每一折 $r$，**无论零点锚点（$\mu=0$）还是每个候选更新（$\mu>0$）**，均对称地在训练折 $\text{tr}_r$ 上拟合标量截距偏移 $\hat{c}_{\mu, r}$ 并平移验证折预测 $\tilde{s}^{(\mu)}_{\text{va}_r} = s^{(\mu)}_{\text{va}_r} + \hat{c}_{\mu, r}$。
- **1-SE 净增益守门**：计算折外平衡 NLL 净差 $d_j(\mu) = \ell_{\text{BCE}}(y_j, \tilde{s}^{(0)}_j) - \ell_{\text{BCE}}(y_j, \tilde{s}^{(\mu)}_j)$、均值 $\widehat{\Delta}(\mu) = \sum_j \omega_j d_j(\mu)$ 及标准误 $\text{SE}(\mu) = \sqrt{\sum_j \omega_j^2 (d_j(\mu) - \widehat{\Delta}(\mu))^2}$。仅当 $\widehat{\Delta}(\mu) > 1.0 \cdot \text{SE}(\mu)$ 时放行最优 $\mu^*$ 并在全量 $Q_K$ 上重拟合，否则安全回退 $\mu^*=0$。

### 6.2 动态头 ②：KL 受控影响函数源重加权头（`reweight`）
利用 `base` 的源海森矩阵逆 $H_S^{-1}$ 计算源样本对 $Q_K$ 平衡梯度的标准化一阶影响分数 $I_i$，按 $q_i(\beta) \propto \exp(\beta I_i)$（$\beta \in \{0.25, 0.5, 1, 2, 4\}$）施加 KL 散度约束 $D_{\text{KL}}(q(\beta)\,\|\,\text{Unif}_S) \le 0.5$，同样由 3 折 CV + 1-SE 守门选定 $\beta^*$ 重拟合源头，否则回退 `base`。

---

## 7. 阶段四（统一对齐融合）：嵌套 OOF、查询居中与 $\sigma_{\text{ref}}$ 尺度锚定凸单纯形（`ad_v4_unified`）

将 **10 个静态委员会头 + 2 个动态更新头** 组成 **12 维候选矩阵** $(L_{Q_K}, L_A, L_H)$：

1. **严格嵌套外层折 OOF 构造**：当 $n_{\min} \ge 2$ 时，对每个外层折 $(\text{tr}_r, \text{va}_r)$ 在 $\text{tr}_r$ 内部重新执行内层 CV 拟合 2 个动态头，将其在 $\text{va}_r$ 上的折外预测作为 $L_{Q_K}$ 的第 11、12 列，彻底消除动态头在融合器中的样本内过拟合（$n_{\min}<2$ 时动态列退回零点源锚点）。
2. **查询居中 + 无标签 $A$ 标准化 + $\sigma_{\text{ref}}$ 尺度锚定**：对每一列 $m \in \{1,\dots,12\}$（外层 OOF 动态列在对应训练折 $\text{tr}_r$ 上做同等居中，严禁泄露验证折）：
   $$\hat{L}_{*, m} = \sigma_{\text{ref}} \cdot \frac{\text{clip}(L_{*, m}, -12, 12) - \mu_{Q_K, m}}{\sigma_{A, m} + 10^{-8}}$$
   其中 $\mu_{Q_K, m}$ 为该列在 $Q_K$ 上的均值，$\sigma_{A, m}$ 为其在无标签全池 $A$ 上的标准差，$\sigma_{\text{ref}}$ 为 `fixed_fusion` 的参考尺度。
3. **带方向先验正则的凸单纯形融合**：定义方向先验 $\alpha_0 = 0.5\,\mathbf{e}_{\text{fixed\_fusion}} + 0.5\,\mathbf{e}_{\text{dir\_anchor}}$（升规模 `up`）或 $\alpha_0 = \mathbf{e}_{\text{fixed\_fusion}}$（降规模 `down`），在 $\hat{L}_{Q_K}$ 上用 SLSQP 精确求解（$\tau_{\text{uni}}=0.25$）：
   $$(\hat{\alpha}, \hat{b}_{\text{uni}}) = \arg\min_{\alpha \in \Delta^{12},\ b \in \mathbb{R}} \sum_{j \in Q_K} \omega_j \ell_{\text{BCE}}\!\big(y_j,\ \hat{L}_{Q_K, j}^\top \alpha + b\big) + \tau_{\text{uni}}\|\alpha - \alpha_0\|_2^2$$
4. **最终推理输出**：`single` 视图输出 $\hat{s}_H^{\text{single}} = \hat{L}_H \hat{\alpha} + \hat{b}_{\text{uni}}$；可选 `+WL` 视图以无标签目标池 $A$ 作经验秩参考，对 $\hat{s}_H^{\text{single}}$ 与 `wl_raw` 做无标签等权秩平均。

---

## 8. 完整算法与默认冻结配置

### 8.1 流程伪代码（Algorithm 1）

```text
Algorithm 1: Symmetric Intercept-Decoupled & Query-Centered Active Disambiguation (ad_v4_unified)
Input:  Labeled source D_S, source cal D_cal, frozen GNN encoder f, unlabeled target pool D_A,
        held-out test D_H, active budget K (e.g. K=20), A-only ActiveOracle O_A
Output: Target predictions s_H on D_H

# Stage 1: Label-free direction-gated anchor & annealed multi-hypothesis committee
1. Extract standardized frozen embeddings X_S, X_cal, X_A, X_H and 2-hop WL kernel scores.
2. Fit source ridge base (w_base, rho*) via D_cal; compute fixed_fusion and reference scale sigma_ref.
3. Compute Delta_V = median(|V_A|) - median(|V_S|):
   - If Delta_V > 0 (up-scale): build size-weighted WL operator D_size on D_S; set w_dir = sw_wl, P_dir = D_size.
   - Else (down-scale): set w_dir = w_base, P_dir = 0.
4. Fit 5 annealed same-size orthogonal hypotheses (divdis_v2) in PCA-64 using D_A same-size Gram matrix.
5. Pack 5 structural priors + 5 divdis_v2 heads into deduplicated 10-head committee (L_A^stat, P_A, pi).

# Stage 2: Rare-positive-aware probability-space active query (ad_v2_query)
6. Compute BALD utility U_v2(x) = H(p_bar(x)) + JSD(x) for all x in D_A.
7. Run deterministic U_v2-weighted K-Means (K clusters) on top-U_v2 candidate pool in PCA-64;
   pick 1 medoid-utility graph per cluster to form Q_K (|Q_K| = K); query y_{Q_K} = O_A(Q_K).

# Stage 3: Symmetric 1D intercept-decoupled source-anchored updates
8. Split Q_K into deterministic 3 stratified folds {(tr_r, va_r)}.
9. For mu = 0 and each valid mu in {0.25, 1, 4, 16, 64} <= max_allowed_mu(y_{Q_K}):
     - For each fold r, fit direction-anchored head on tr_r and symmetrically fit 1D damped
       intercept shift c_{mu,r} (slope=1, damping=0.01) on tr_r; evaluate va_r.
10. Select mu* with largest 3-fold balanced NLL gain > 1.0 * SE (else mu* = 0); refit on full Q_K.
11. Fit KL-constrained (KL <= 0.5) influence-function source reweight head beta* via 3-fold 1-SE CV.

# Stage 4: Nested-OOF, query-centered, scale-anchored unified simplex fusion
12. Build nested outer-fold OOF columns for the 2 dynamic heads on Q_K (revert to anchors if n_min < 2).
13. Assemble 12-column matrices (L_{Q_K}, L_A, L_H); apply QueryCenter (subtract Q_K mean, divide by
    unlabeled A std) and rescale all columns to common reference scale sigma_ref.
14. Solve convex simplex (alpha*, b_uni*) on aligned L_{Q_K} with direction prior alpha_0 (tau_uni=0.25).
15. Output s_H = L_H_aligned @ alpha* + b_uni* (and optional label-free +WL rank fusion).
```

### 8.2 计算复杂度与工程开销
- **完全无需 GPU**：不反传任何 GNN 参数，全部计算在冻结表征（$d \le 512$）与 PCA-64 上完成。
- **Cholesky 预处理加速**：源海森分解每单元仅做一次（$O(N_S d^2 + d^3)$），随后所有 3 折内/外层 CV 的方向更新与重加权均在毫秒级收敛；94 个独立单元（含多预算与 10 种子基线）在 12 核纯 CPU 上全流程仅需 ~18 分钟（平均每单元纯 `ad_v4_unified` 仅数秒）。

### 8.3 全局冻结默认配置（零数据集超参）

| 模块 | 冻结参数值 | 实现文件 |
|---|---|---|
| 规模差 WL 算子 | 2-hop WL，$k=10$，$\lambda_{\text{dir}}=1.0$ | [s11_operators.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s11a_规模差WL不变正则前置验证_20261206/scripts/s11_operators.py) |
| 退火 `divdis_v2` 委员会 | PCA-64，$M_{\text{div}}=5$，$\eta \in \{0.5, 0.2, 0.08, 0.03, 0.01\}$，`ce_tol=0.05`, `auc_tol=0.03`, `max_same_v_corr=0.98`, `dedup_corr=0.995` | [s11b_v2_hypotheses.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s11b_v2_稀有阳性感知与方向锚定主动消歧_20261206/scripts/s11b_v2_hypotheses.py)、[s12_engine.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s12_跨数据集与跨主干零调参外部泛化验证_20261206/scripts/s12_engine.py) |
| 主动查询 `ad_v2_query` | $\gamma_{\text{jsd}}=1.0$，$\alpha_{\text{med}}=0.5$，候选池 $\max(10K, 0.25 N_A, 200)$，60 轮加权 Lloyd | [s11b_v2_query.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s11b_v2_稀有阳性感知与方向锚定主动消歧_20261206/scripts/s11b_v2_query.py) |
| 对称截距 CV 与更新 | $\mu \in \{0, 0.25, 1, 4, 16, 64\}$，阻尼 $\delta=0.01$，1-SE 倍数 `1.0`；$\beta \in \{0, 0.25, 0.5, 1, 2, 4\}$，KL 上限 `0.5` | [s13b_update.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/scripts/s13b_update.py)、[s11b_v2_update.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s11b_v2_稀有阳性感知与方向锚定主动消歧_20261206/scripts/s11b_v2_update.py) |
| 查询居中统一融合 | `logit_clip=12.0`，$\tau_{\text{uni}}=0.25$，$\sigma_{\text{ref}}=\text{std}(\text{clip}(L_{A,\text{fixed\_fusion}}))$ | [s13b_update.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/scripts/s13b_update.py)、[s13b_engine.py](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/scripts/s13b_engine.py) |

---

## 9. 这版如何逐项回应前几轮（S8–S13）暴露的核心问题

| 历史轮次暴露的问题 | `ad_v4_unified` 的精准回应与实证结果 |
|---|---|
| **S8 / S9 / S10b**：纯无标签 GDA 与神经 TTA 在 Size-Shift 下 0 增益或多数类崩塌 | 升级为极小预算（$K=20$）冻结表征 Active GDA，以 **`+4.52 pp`**（超 `gnn_raw`）彻底打破无标签天花板 |
| **S11A**：规模差 WL 算子仅利升规模（`up`），在降规模（`down`）上无益反损 | 引入无标签中位节点规模差门控 $\Delta|V|$，升规模启用 `sw_wl`、降规模保持 `base` |
| **S11B**：秩空间查询在 3.5% 极稀有阳性（`molhiv H3`）捕获 0 阳性；DivDis 易塌缩 | 改用校准概率空间 BALD + 加权 K-Means（实现 3.9×–5.0× 富集）+ 退火正交 `divdis_v2` |
| **S12**：规模耦合先验偏移欺骗固定截距 CV 选出大 $\mu$，致 `DD/up/gin` 暴跌 `-16.02 pp`、`molhiv/up/gcn` 跌 `-3.34 pp` | 引入双侧对称 1D 阻尼截距校准 + 1-SE 守门，**`DD/up/gin` 反拉 `+17.67 pp` 至 `0.7539`**，`molhiv/up/gcn` 零退化 |
| **S13**：单侧截距校准引入不对称偏置；高尾查询使 $Q_K$ 均值显著偏离无标签池 $A$；单位缩放暗改 $\tau_{\text{uni}}$ | 升级为双侧对称 1D 截距 CV + $Q_K$ 居中 + $\sigma_{\text{ref}}$ 公共尺度锚定，双视图统计显著超越 `ad_v2_unified` |

---

## 10. 与已有工作的关系及创新边界

- **严格立足图域适配（GDA）**：全部建模对象、核心算子（2-hop 规模差加权 WL 拉普拉斯、同规模图组正交委员会、无标签中位节点规模门控、同规模控制指标 `AUC_=V`）与全部 5 个真实基准均专为**图规模分布偏移（Graph Size-Shift）**设计，**不涉及任何 CV/图像任务**。
- **与无监督图域适配 / 图 Size-Shift DG 的关系**：相比 `SizeShiftReg`、`CIGA`、`GTrans`、`TENT` 等纯无标签方法，本文首先在实证上揭示了规模耦合先验偏移下的方向不可辨识性，并将规模差 WL 不变算子转化为**无标签方向锚点**而非唯一终局解。
- **与通用主动学习 / 主动域适配（`SimATTA` / `CLUE` / `EADA` / `BADGE`）的关系**：现有 Active DA 方法多面向图像视觉任务，依赖目标域微调或无源锚定 DFR，在图 Size-Shift 高维小预算与强先验偏移下发生严重崩盘（实测 `SimATTA-DFR` 落后本文 **`10.77 pp`**）；本文首次在图 Size-Shift 下提出了**源锚定方向消歧 + 双侧对称截距解耦 CV + 查询居中尺度锚定单纯形**的系统解，并揭示了极稀有类上的“主动高尾抽样 CV 悖论”。

---

## 11. 已有实证结果汇总（S13b 全 5 数据集 × 3 主干 × 30 场景 / 94 单元）

> 全部结果来自双阶段盲测封存并经独立重评分复验通过的 [S13b/results_aggregate.json](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/results_aggregate.json)（`INDEPENDENT VERIFY units=94, rescored=True, parity_passed=True`，Track 1/2 回放误差 `2.22×10⁻¹⁶ / 0.0`）。更详尽的全轴剖析见 [progress_report_20261207.md](file:///home/hxchen/research/GDA/CELA/repository/docs/progress_report_20261207.md) 与 [S13b/ANALYSIS.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/ANALYSIS.md)。

### 11.1 全 30 Scope 总榜、预算曲线与 95% 置信区间

| 方法 | 视图 | K=0 | K=10 | **K=20 (`ROC-AUC / AUC_=V`)** | K=30 | K=50 | K=20 `ad_v4_unified` 净胜（95% Paired CI） |
|---|---|---:|---:|---:|---:|---:|---|
| `gnn_raw`（源 GNN 直推） | `single` | `0.7165` | — | — | — | — | **`+4.52 pp [+3.57, +5.53]`** |
| `fixed_fusion`（S9 零标签） | `single` | `0.7513` | — | — | — | — | **`+1.05 pp [+0.61, +1.53]`** |
| `dir_source_anchor\|S`（零标签锚点） | `single` | `0.7368` | — | — | — | — | **`+2.50 pp [+1.77, +3.22]`** |
| `random_dfr`（10 seeds） | `single` | — | `0.6408` | `0.6625 / 0.6564` | `0.6793` | `0.6997` | **`+9.93 pp [+8.47, +11.26]`** |
| `simatta_dfr`（ICLR'24, 10 seeds） | `single` | — | `0.6425` | `0.6541 / 0.6323` | `0.6655` | `0.6840` | **`+10.77 pp [+8.75, +12.59]`** |
| `ad_v2_dir_anchored`（前代单头） | `single` | — | `0.7253` | `0.7367 / 0.7293` | `0.7400` | `0.7499` | **`+2.50 pp [+1.39, +3.50]`** |
| `ad_v4_dir_sym`（对称单头） | `single` | — | `0.7225` | `0.7392 / 0.7418` | `0.7391` | `0.7433` | **`+2.25 pp [+1.46, +3.06]`** |
| `ad_v2_unified`（前代融合） | `single` | — | `0.7487` | `0.7583 / 0.7696` | `0.7612` | `0.7642` | **`+0.34 pp [+0.08, +0.64]`**（严格显著） |
| `ad_v4_unified_unit`（消融 $\sigma=1$） | `single` | — | `0.7553` | `0.7607 / 0.7701` | `0.7619` | `0.7634` | `+0.11 pp`（K=20/30/50 全预算胜出） |
| **`ad_v4_unified`（定型主方法）** | `single` | — | `0.7537` | **`0.7617 / 0.7720`** | **`0.7639`** | **`0.7653`** | **全 30 Scope `single` 总榜第 1** |
| `fixed_fusion` | `+WL` | `0.7564` | — | — | — | — | **`+0.84 pp [+0.59, +1.07]`** |
| `simatta_dfr`（ICLR'24, 10 seeds） | `+WL` | — | `0.7402` | `0.7492 / 0.7392` | `0.7535` | `0.7620` | **`+1.56 pp [+0.62, +2.45]`** |
| `ad_v2_unified` | `+WL` | — | `0.7582` | `0.7620 / 0.7755` | `0.7632` | `0.7645` | **`+0.28 pp [+0.14, +0.40]`**（严格显著） |
| **`ad_v4_unified`（定型主方法）** | `+WL` | — | **`0.7615`** | **`0.7648 / 0.7781`** | `0.7658` | `0.7665` | **同规模 `AUC_=V = 0.7781` 全场第 1** |

### 11.2 跨主干、分数据集与升降方向摘要（$K=20$，`single` 视图）

- **跨主干 30/30 全胜**：`GCN` (`0.7482`, vs `gnn_raw +4.45 pp`, vs `SimATTA +8.22 pp`)；`GIN` (`0.7583`, vs `gnn_raw +5.24 pp`, vs `ad_v2_dir +4.17 pp`)；`GINE` (`0.7691`, vs `SimATTA +13.05 pp`, 显著超 `ad_v2_unified +0.39 pp`)。
- **升降方向双向稳健**：`up` 升规模（15 Scopes）达 **`0.7653`**（`AUC_=V 0.8011`，超 `gnn_raw +5.76 pp`、超 `ad_v2_unified +0.79 pp [+0.31, +1.32]`）；`down` 降规模（15 Scopes）达 **`0.7581`**（超 `SimATTA +15.55 pp`）。
- **分数据集表现**：`Mutagenicity 0.8095`、`ogbg-molhiv 0.6598`（超 `gnn_raw +8.52 pp`、超 `ad_v2_unified +2.12 pp`）、`NCI1 0.7969`、`DD 0.7227`（全场第 1，其中 `DD/up/gin` 从 `0.5772` 跃升至 **`0.7539`**）、`ogbg-molbbbp 0.8198`。

---

## 12. 按 ICML / ICLR / NeurIPS 标准，当前设计具备什么、还缺什么

### 12.1 已具备的部分
1. **清晰且有反事实实证支撑的完整研究故事**：从 S8 阴性结果 → S8b/S8c 线性上限解剖 → S10b 证伪神经 TTA → S11A 方向门控 → S11B-v2 稀有阳性突破 → S12 外推暴露先验偏移欺骗 CV → S13b 对称截距解耦根治并发现高尾 CV 悖论；
2. **极高规格的跨基准规模与防泄露严谨度**：5 真实图数据集 × 3 主干 × 30 场景 / 94 独立单元，零数据集超参，物理 `ActiveOracle` + 双阶段 SHA-256 盲封存 + 独立重评分（Parity 误差 $\le 2.2\times 10^{-16}$）；
3. **双视图 + 同规模 `AUC_=V` 统计显著全场第 1 且零负迁移**。

### 12.2 仍缺的关键证据（已规划于 S14，待确认后启动）
1. **将更多经典/顶会主动学习策略迁移到我们的 5 个图数据集 GNN 表征上作对照**：`BADGE` (ICLR'20)、`CLUE` (ICCV'21)、`EADA` (AAAI'22)、`CoreSet` (ICLR'18)，并在 `DFR` 与 `ad_v4_unified`（Query-Swap）双轨下公平对比；
2. **零泄露 `100% Target Linear Oracle` 上限与恢复率**：仅用目标授权适配池 `A_allowed` 的 100% 标签在冻结表征上拟合线性上限，量化 $K=20$ 恢复了多大比例的理论上限；
3. **跨比例预算网格**：补齐中小数据集极低预算 `K=5`（占 `0.97%–3.40%`）与大数据集 `ogbg-molhiv` 同比例预算 `K=100, 200`（占 `1.39%, 2.78%`）；
4. **完整 8 项逐组件消融与全阶段纯 CPU 耗时表**。

### 12.3 候选论文贡献表达
1. **机理与实证洞察**：系统揭示图规模分布偏移下“规模耦合标签先验偏移”导致无监督 GDA/TTA 不可辨识，以及高维小预算下纯目标主动微调过拟合与“截距欺骗 CV”的根本机制；
2. **零超参 Active GDA 方法（`ad_v4_unified`）**：提出融合无标签规模差 WL 方向门控、概率空间 BALD 聚类查询、双侧对称 1 维截距解耦 CV 与查询居中/尺度锚定凸单纯形的冻结表征主动消歧框架；
3. **跨基准与跨主干大规模验证 + 理论边界发现**：在 5 个图基准 × 3 主干 × 30 场景（94 单元）上取得双视图与同规模 `AUC_=V` 统计显著第一且零负迁移，并首次揭示极稀有阳性高尾主动抽样下的“选择偏置 CV 悖论”。

---

## 13. 可直接扩写的论文动机段落

> 图神经网络（GNN）在分子性质预测与生物蛋白分类中表现优异，但在真实部署中普遍面临**图规模分布偏移（Graph Size-Shift）**——例如在中小分子上训练的模型需要外推至大分子或超大蛋白图。我们通过大规模跨基准反事实解剖发现，图规模偏移并非单纯的协变量漂移，而是与剧烈的**标签先验偏移**强耦合；这使得经典无监督测试时适配方法（如 `TENT`/`EATA`/`SAR`）在目标域面临方向不可辨识性而普遍失效或崩塌。与此同时，冻结 GNN 倒数第二层表征实际上仍保留着巨大的线性纠偏上限。然而，直接将通用主动域适配中的无锚定线性微调（DFR）迁移至极少预算（如 $K=20$ 张图）的图域适配中，不仅会在高维特征空间发生严重过拟合，还会因规模耦合的先验偏移“欺骗”交叉验证（大步长仅靠修补 1 维截距即可压低验证损失，却破坏高维排序）而引发灾难性负迁移。为此，本文提出一种无需重训 GNN、零数据集超参的**源锚定主动消歧框架（`ad_v4_unified`）**：通过无标签规模差 WL 方向门控与同规模正交多假设委员会刻画目标歧义，在概率空间执行稀有阳性感知的 BALD 聚类选样，并引入双侧对称 1 维截距解耦 CV 与查询居中尺度锚定单纯形融合，以仅 20 张目标图标签在 5 大图数据集、3 种主流 GNN 主干与 30 个规模偏移场景上实现了统计显著的全面领先与零负迁移。

---

## 参考资料

### A. 本项目核心归档资产
- **总实验索引**：[experiments/README.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/README.md)
- **阶段性汇报文档（含完整结果表）**：[docs/progress_report_20261207.md](file:///home/hxchen/research/GDA/CELA/repository/docs/progress_report_20261207.md)
- **S13b 全轴深度分析与盲测台账**：[S13b/ANALYSIS.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/ANALYSIS.md) · [S13b/EXPERIMENT_DESIGN.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/s13b_对称截距解耦与查询居中统一消歧_20261207/EXPERIMENT_DESIGN.md)
- **S12 跨数据集跨主干外推诊断**：[S12/ANALYSIS.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/s12_跨数据集与跨主干零调参外部泛化验证_20261206/ANALYSIS.md)
- **前置方向设计文档**：[DirectionA_Source_WL_Invariance_DG_Design_CN.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/s11a_规模差WL不变正则前置验证_20261206/DirectionA_Source_WL_Invariance_DG_Design_CN.md) · [DirectionB_Active_Disambiguation_SizeShift_Design_CN.md](file:///home/hxchen/research/GDA/CELA/repository/experiments/s11b_极少目标标签主动消歧前置验证_20261206/DirectionB_Active_Disambiguation_SizeShift_Design_CN.md)

### B. 相关顶会论文与基线
- **Graph Size-Shift & GDA**：Buffelli et al., *SizeShiftReg: A Regularization Method for Improving Size-Generalization in Graph Neural Networks* (NeurIPS 2022); Yehudai et al., *From Local Structures to Size Generalization in Graph Neural Networks* (ICML 2021).
- **Multi-Hypothesis Disambiguation**：Lee et al., *Diversify and Disambiguate: Out-of-Distribution Robustness via Disagreement* (DivDis, ICLR 2023).
- **Test-Time Adaptation & Active DA Baselines**：Wang et al., *TENT* (ICLR 2021); Niu et al., *EATA* (ICML 2022) & *SAR* (ICLR 2023); Gui et al., *Active Test-Time Adaptation* (SimATTA, ICLR 2024); Prabhu et al., *CLUE* (ICCV 2021); Xie et al., *EADA* (AAAI 2022); Ash et al., *BADGE* (ICLR 2020); Sener & Savarese, *CoreSet* (ICLR 2018); Kirichenko et al., *Last Layer Re-Training / DFR* (ICLR 2023).
