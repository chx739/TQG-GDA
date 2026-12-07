# S13 实验设计文档：截距解耦 CV 与刻度对齐统一主动消歧（`ad_v3`，全 5 数据集 30 Scope / 94 单元验证）

> **目标**：针对 S12 零调参跨数据集/跨主干外推中精准暴露的 **Step 4 两大底层数学漏洞**——(1) **规模耦合标签先验偏移与 logit 尺度漂移欺骗固定源截距平衡 NLL 3 折 CV**（致 `ad_v2_dir_anchored` 在 `DD/up/gin` 暴跌 `-16.0 pp`、在 `molhiv/up/gcn` 跌 `-3.3 pp`）；(2) **静态源头与平衡动态头对数几率零点刻度失配**（致 `ad_v2_unified` 在 54 个新单元全场第一却在 `molhiv` 稀有阳性上把动态头权重压为 `0`）——提出**零新增超参数**的理论根治版本 **`ad_v3`**（`ad_v3_dir_platt` + `ad_v3_unified`），并在**全部 5 个数据集、3 种 GNN 主干（`GCN`/`GIN`/`GINE`）、双方向偏移、共 30 个 Scope / 94 个单元**上与冻结 `ad_v2` 做同查询、同特征、严格零泄露的逐一对照验证。

---

## 1. 核心诊断回顾与零新增超参的数学修正

### 1.1 修正一：截距与单调尺度解耦的 1-SE 交叉验证门控（`ad_v3_dir_platt` & `ad_v3_dir_intercept`）

**S12 病灶**：在 `ad_v2_dir_anchored` 中，3 折 CV 将候选步长 $\mu \in \{0.25, 1, 4, 16, 64\}$（同时更新 512 维方向 $w$ 与 1 维截距 $b$）与**冻结源截距的零点锚点** $s^{(0)}_i = w_{\text{anchor}}^\top x_i + b_{\text{anchor}}$ 做类别平衡 NLL 差值比较。当目标域发生剧烈标签先验偏移（如 `DD/up` $\pi_S=0.346 \to \pi_H=0.108$、`molhiv` $\pi_S=0.030$）或 `GIN` 求和池化引起 logit 尺度过度自信时，大步长 $\mu \in \{4, 16, 64\}$ 仅凭调整 1 维截距与整体尺度即可获得 $>1\text{-SE}$ 的平衡 NLL 虚假收益，从而骗过 1-SE 门控并在 $d=512 \gg K=20$ 下把 512 维排序方向严重过拟合。

**数学根治（零新增可调超参）**：
在 3 折分层 CV 的每一折 $(Q_{\text{tr}}, Q_{\text{va}})$ 内，保持 512 维锚点方向 $w_{\text{anchor}}$ **完全冻结**，先在 $Q_{\text{tr}}$ 上计算单调校准零点基准（因严格单调增变换 $a > 0$ **100% 保持原锚点 ROC-AUC 不变**）：
1. **单调仿射零点基准（主方案 `ad_v3_dir_platt`）**：在 $Q_{\text{tr}}$ 上最小化类别平衡逻辑损失加极小严格凸阻尼，求唯一最优单调参数 $(a_{\text{tr}}^* \ge 0, \delta b_{\text{tr}}^*)$：
   $$(a_{\text{tr}}^*, \delta b_{\text{tr}}^*) = \arg\min_{a \ge 0,\; \delta b \in \mathbb{R}} \sum_{i \in Q_{\text{tr}}} \omega_i \,\ell\!\left(y_i,\; a \cdot s^{(0)}_i + \delta b\right) + \frac{1}{2}\cdot 10^{-2}\!\left((a - 1)^2 + \delta b^2\right)$$
   其中 $\omega_i = \text{balanced}(y_{\text{tr}})$，验证折基准为 $s^{(0,\text{platt})}_i = a_{\text{tr}}^* s^{(0)}_i + \delta b_{\text{tr}}^*$。
   - 物理含义：同时吸收**标签先验偏移（$\delta b$）**与**图规模引起的 logit 温度/尺度漂移（$a$）**；任何 $\mu > 0$ 若不能在真正旋转 512 维方向 $w$ 上超出 $s^{(0,\text{platt})}$ 至少 `1-SE`，即严格拒绝放行并安全回退 $\mu = 0$。
2. **纯截距零点基准（外科消融 `ad_v3_dir_intercept`）**：固定 $a \equiv 1$，仅拟合 1 维截距偏移 $\delta b_{\text{tr}}^*$（同阻尼 $10^{-2}\delta b^2$），用于在 S13 中直接量化“仅解耦先验截距”与“同时解耦截距+温度尺度”各自的净贡献。
3. **其余一切冻结不变**：候选网格 $\mu \in \{0, 0.25, 1, 4, 16, 64\}$、少数类护栏（$n_{\min}=0/1/2/\ge 3$）、方向门控 $\Delta_{\text{size}} > 0$、S11A 锚点与二次惩罚、3 折划分与 1-SE 阈值（`min_gain_se = 1.0`）全部与 S11B-v2 / S12 **100% 保持冻结**。

### 1.2 修正二：无标签 $A$ 集刻度对齐的统一单纯形融合（`ad_v3_unified`）

**S12 & S11B-v2 病灶**：在 `ad_v2_unified` 中，12 列候选头混合了按源先验标定的静态头（如 `molhiv` 均值 logit $\approx -3.5$）与按平衡交叉熵拟合的动态头（均值 logit $\approx 0$）。在共享单个标量截距 $b$ 的单纯形优化下，刻度不对齐导致优化器把高排序能力的动态头权重错误压死为 `0`。

**数学根治（零标签、零新增超参）**：
在构造进入单纯形优化的 12 维矩阵 $(L_q, L_a, L_h)$ 之前，对每一列 $m \in \{1, \dots, 12\}$ 使用**无标签目标适配池 $A$** 的均值与标准差做严格零泄露的零均值单位方差对齐：
$$\tilde{L}_{i,m} = \frac{\operatorname{clip}(L_{i,m}, -12, 12) - \mu_{A,m}}{\sigma_{A,m} + 10^{-8}}$$
- **静态头（前 10 列）**：直接用第 $m$ 列在完整无标签池 $A$ 上的 $(\mu_{A,m}, \sigma_{A,m})$ 同步变换 $Q_K$、$A$ 与 $H$；
- **动态头 OOF 列（第 11 列 `ad_v3_dir_platt` 与第 12 列 `reweight`）**：为保证 OOF 矩阵 $L_q$ 与全量预测矩阵 $(L_a, L_h)$ 的分布完全一致且零泄露，在每个 CV 折 $v$ 内，使用该折模型 $f^{(-v)}$ 在**无标签池 $A$** 上算出的 $(\mu_A^{(-v)}, \sigma_A^{(-v)})$ 标准化验证折预测 $f^{(-v)}(Q_{\text{va}})$；全量列 $(L_a, L_h)$ 则使用全量模型在无标签池 $A$ 上算出的 $(\mu_A, \sigma_A)$ 标准化；当 $n_{\min} < 2$ 触发 OOF 回退时，动态列退回对应零点锚点并按同一无标签 $A$ 规则标准化；
- **单纯形优化与先验不变**：沿用冻结的 `tau_uni = 0.25`、方向感知先验（升规模 `0.5 fixed_fusion + 0.5 dir_source_anchor|S`，降规模 `1.0 fixed_fusion`）与类别平衡 SLSQP 求解。
- *(注：同样记录无 `reweight` 或以 `ad_v3_dir_platt` 替代 `ad_v2_dir_anchored` 的精确对照，见第 3 节。)*

---

## 2. 全 5 数据集 / 30 Scope / 94 单元统一验证矩阵（零重复 GPU 训练）

S13 **完全复用上游已封存并经 SHA-256 校验的冻结表征、图结构、WL 分数与隔离标签资产**（零重训 GNN，100% CPU 多核运行，保证与 S11B-v2 与 S12 在相同特征与相同查询集合上做严格配对对照）：

| 轨道 | 数据集 | 划分与偏移方向 | GNN 主干 | 种子数 | Scope 数 | 单元数 | 冻结上游锚定来源 |
|---|---|---|---|---:|---:|---:|---|
| **Track 1（原双基准）** | `Mutagenicity` | `node` / `edge` × `P0/P2/P3` | `GINE` | 5 (`3405..3409`) | 6 | 30 | S10a (`e8e90611...`) + S11A (`340fd6e8...`) + S11B-v2 (`03f283ec...`) |
| **Track 1（原双基准）** | `ogbg-molhiv` | `H0`（降）/ `H3`（升，~3.5% 稀有阳性） | `full_gine` / `strict_gine` | 1 (`3405`) | 4 | 4 | 同上 |
| **Track 2（S12 外部泛化）** | `NCI1` | `up` / `down` | `GCN` / `GIN` / `GINE` | 3 (`3405..3407`) | 6 | 18 | S12 `stage_a_manifest.json`（锚定于 `blind_manifest.json` `a7ab3eaf...`） |
| **Track 2（S12 外部泛化）** | `DD` | `up` / `down`（`|V|` 至 5,748） | `GCN` / `GIN` / `GINE` | 3 (`3405..3407`) | 6 | 18 | 同上 |
| **Track 2（S12 外部泛化）** | `ogbg-molbbbp` | `up` / `down`（~76%/24%） | `GCN` / `GIN` / `GINE` | 3 (`3405..3407`) | 6 | 18 | 同上 |
| **Track 2（S12 跨主干）** | `ogbg-molhiv` | `H3` (`up`，~3.5% 稀有阳性) | `GCN` / `GIN` | 3 (`3405..3407`) | 2 | 6 | 同上 |
| **合计** | **5 个数据集** | **升 / 降双方向** | **`GCN` / `GIN` / `GINE`** | — | **30 Scopes** | **94 单元** | **全量 SHA-256 锚定，只读复用** |

> **零修改上游纪律**：严禁修改 `cela/` 及 S1–S12 任何既有文件。S13 所有脚本、配置、清单与报告均独立存放于 `experiments/s13_截距解耦与对齐统一主动消歧_20261207/`。

---

## 3. 方法与对照清单（含精确回归与外科消融）

### 3.1 零标签基线（$K = 0$，验证与 S11B-v2 / S12 零误差复现）
- `gnn_raw`、`wl_raw`、`fixed_fusion`、`plain_source_ridge`、`size_weighted_wl/1|S`、`dir_source_anchor|S`（Track 2 另带 `tent`）。

### 3.2 同预算主动对照与 `ad_v3` 核心方法（$K \in \{10, 20, 30, 50\}$）

| 方法名 | 类别 | 查询策略 | 更新机制说明 | 随机种子 |
|---|---|---|---|---|
| `random_dfr` | 传统主动基线 | 嵌套前缀均匀随机 | 类别平衡 DFR（失败回退 `fixed_fusion`） | 10 (`0..9`) |
| `simatta_dfr` | ICLR'24 强基线 | 冻结批式高熵加权 K-Means + Hungarian | 类别平衡 DFR（失败回退 `fixed_fusion`） | 10 (`0..9`) |
| `ad_v2_dir_anchored` | **S11B-v2 冻结对照** | `ad_v2_query` | 原版固定源截距 CV 方向锚定微调（必须与 S11B-v2 / S12 精确对齐） | 1（`K=20` 另跑 `div_seeds 1..5`） |
| `ad_v2_unified` | **S11B-v2 冻结对照** | `ad_v2_query` | 原版未对齐刻度 12 头单纯形融合 | 1 |
| `ad_v3_dir_intercept` | **外科消融 1** | `ad_v2_query` | 1 维纯截距解耦 CV 基准（$a \equiv 1$）的方向锚定微调 | 1 |
| **`ad_v3_dir_platt`** | **主方法候选 A** | **`ad_v2_query`** | **2 维单调仿射（尺度+截距）解耦 CV 基准的方向锚定微调** | 1（`K=20` 另跑 `div_seeds 1..5`） |
| `ad_v3_unified_v2dir` | **外科消融 2** | `ad_v2_query` | 仅加无标签 $A$ 刻度对齐、底层仍用原 `ad_v2_dir_anchored` 的统一融合 | 1 |
| **`ad_v3_unified`** | **主方法候选 B（完整版）** | **`ad_v2_query`** | **无标签 $A$ 刻度对齐 + 底层使用 `ad_v3_dir_platt` 的 12 头 OOF 单纯形统一融合** | 1（`K=20` 另跑 `div_seeds 1..5`） |

所有方法均同时记录 **`single`** 与 **`+WL`** 双视图，且在 $K=20$ 计算成对 Bootstrap 95% 置信区间（`B = 200`，对 10 种子基线在每次重采样内平均 10 种子后再算差值与区间）。

---

## 4. 严格零泄露、双阶段封存与工程防线（继承 S12 最高标准）

1. **物理隔离独立 `ActiveOracle` 进程**：复用 S11B-v2 / S12 的独立进程物理隔离模型，仅授予目标池 `A` 权限，对全局 `H` 与源域 `S`（含 S6 `H0_H`）实施硬否决；预注册全部 cohort 的完整图 ID、轮次与预算，持锁 `0600` fd 执行两阶段预留+提交日志与崩溃恢复校验。
2. **外部摘要硬停顿边界**：CLI 严格分离 `blind`（产出 `blind_manifest.json` 并输出 `BLIND FREEZE <sha256>`，绝不打开任何 `H` 标签）、`score --blind-sha256 <sha256>`（先校验全 94 单元代码/配置/上游脚本/盲产物语义完整性与收据日志交叉一致性，随后才允许解码 `H` 标签）与独立进程 `verify --blind-sha256 <sha256>`（重验全量哈希并从头重评分，确认 `units=94, rescored=True`）。
3. **回放一致性硬验收（Parity Pin）**：对 Track 1（34 单元）与 Track 2（60 单元），要求 S13 内运行的零标签基线与冻结 `ad_v2_dir_anchored` / `ad_v2_unified` 相对 S11B-v2 与 S12 已封存台账的最大 AUC 偏差 $\le 10^{-6}$（确保 S13 与历史实验 100% 同口径可比，零任何隐蔽漂移！）。

---

## 5. 预注册通过门槛（P3 Unified Gate，全 30 Scope / 94 单元，核心预算 $K = 20$）

以 **`ad_v3_unified`** 为完整统一主方法，同时考核 **`ad_v3_dir_platt`** 的单头纠错效果：

1. **P3-1（根治 S12 两处典型负迁移）**：
   - 在 `DD/up/gin`（$K=20$ `single`）上，`ad_v3_dir_platt` 相对 `ad_v2_dir_anchored (0.5772)` 净提升 $\ge +10.0\text{ pp}$，且不低于零标签 `dir_source_anchor|S` 超过 `0.5 pp`（$\Delta \ge -0.005$）；
   - 在 `molhiv/up/gcn`（$K=20$ `single`）上，`ad_v3_dir_platt` 消除相对 `dir_source_anchor|S (0.6335)` 的 `-3.34 pp` 回撤（$\Delta \ge -0.005$）。
2. **P3-2（打通 `unified` 截距瓶颈：稀有阳性爆发 + 新基准稳居第 1）**：
   - 在 S11B-v2 `mol/full_gine/H3`（$K=20$ `single`）上，`ad_v3_unified` 突破原 `ad_v2_unified (0.684)` 达到 $\ge 0.720$；
   - 在 S12 `molhiv/up/gin`（$K=20$ `single`）上，`ad_v3_unified` 突破原 `ad_v2_unified (0.6019)` 达到 $\ge 0.680$；
   - 在 S12 3 个全新数据集（54 单元，$K=20$）宏平均上，`ad_v3_unified` 在 `single` 与 `+WL` 双视图同时击败 `gnn_raw`、`tent`、`fixed_fusion`、`dir_source_anchor|S`、`random_dfr` 与 `simatta_dfr`。
3. **P3-3（原双基准 10 Scope 保底与领先，34 单元，$K=20$）**：
   - 在 Track 1（10 Scope）宏平均上，`ad_v3_unified`（`single` 与 `+WL`）均优于 `fixed_fusion`、`dir_source_anchor|S`、`random_dfr` 与 `simatta_dfr`，且 `+WL` 宏平均 $\ge 0.760$。
4. **P3-4（全 30 Scope / 94 单元跨主干与双方向通杀，$K=20$）**：
   - `ad_v3_unified` 在 `GCN`、`GIN`、`GINE` 三种主干各自宏平均及 `up`、`down` 两个方向各自宏平均上，均在 `single` 与 `+WL` 双视图下同时优于 `gnn_raw`、`fixed_fusion`、`dir_source_anchor|S`、`random_dfr` 与 `simatta_dfr`，夺得 **全 30 Scope 宏平均第 1**。

---

## 6. 多 Agent 协作分工与交付清单

严格按 [`docs/experiment_sop.md`](file:///home/hxchen/research/GDA/CELA/repository/docs/experiment_sop.md) 执行：
1. **设计（主控）**：本 `EXPERIMENT_DESIGN.md` 已定稿；
2. **实现、单测与初步干净子 Agent Review（独立实现会话）**：编写 `configs/plan.json`、`scripts/s13_*.py`、`run.sh`、`tests/test_s13.py`，完成全部合成单元测试（含截距/尺度解耦 CV 数学验证、无标签 $A$ 刻度对齐零泄露验证、94 单元资产只读锚定校验、物理 `ActiveOracle` 与篡改闭环）并拉起干净上下文子 Agent 独立 Review 至 0 待修（严禁读取真实 `A`/`H` 标签、不跑正式实验）；
3. **终审（主控）**：逐项核查代码边界、数学公式与测试覆盖，确认放行；
4. **运行与独立核验（独立运行会话）**：先观察前 3–5 单元（覆盖 Track 1 + Track 2）的运行健康度与 parity，确认无误后切入定时/异步完成回调跑完全部 94 单元，捕获 `BLIND FREEZE <sha256>` 后执行独立 `score` 与 `verify --blind-sha256 <sha256>` 确认 `units=94, rescored=True`；
5. **全物理轴无截断审计与 `ANALYSIS.md`（主控）**：覆盖全 5 数据集 × 3 主干 × 双方向 × 4 预算 × 双视图 × 4 组外科消融，亲笔撰写 `ANALYSIS.md`。
