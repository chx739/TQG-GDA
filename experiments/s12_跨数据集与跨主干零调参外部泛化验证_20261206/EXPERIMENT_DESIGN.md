# S12 实验设计文档：跨数据集与跨主干零调参外部泛化验证（P2）

> **目标**：验证 S11B-v2 中完全冻结的核心算法 **`ad_v2_dir_anchored`**（零超参数改动、零方法改动）在 **3 个全新图规模偏移基准**（`NCI1`、`DD`、`ogbg-molbbbp`）与 **3 种不同 GNN 主干**（`GCN`、`GIN`、`GINE`）以及 **双方向规模偏移**（`小→大 up` 与 `大→小 down`）上的跨数据集、跨主干外部泛化能力；并补充 **`ogbg-molhiv H3`**（约 3.5% 稀有阳性）在 **`GCN` 与 `GIN`** 主干上的跨架构验证，与 S11B-v2 的 `GINE` 旗舰结果形成完整闭环。

---

## 1. 实验定位与零调参纪律

1. **严格零调参（Zero-Tuning Out-of-Sample Generalization）**：
   - S12 直接导入并复用 S11A 与 S11B-v2 中已封存的数学实现与超参数（`s11_operators.py`、`s11b_v2_hypotheses.py`、`s11b_v2_query.py`、`s11b_v2_update.py`），**禁止**根据 S12 的任何新数据集或新主干调整以下任何超参：
     - S11A 尺寸差 WL 算子：`wl_depth = 2`、`k = 15`、`operator = pool_centered_normalized`、`new_isolate_diagonal = support_only`、`dir_lambda = 1.0`；
     - `divdis_v2`：`pca = 64`、`heads = 5`、`eta_grid = [0.5, 0.2, 0.08, 0.03, 0.01]`、`ce_tol = 0.05`、`auc_tol = 0.03`、`max_same_v_corr = 0.98`、`dedup_corr = 0.995`、`logit_clip = 12.0`；
     - `ad_v2_query`：`gamma_jsd = 1.0`、`medoid_penalty = 0.5`、`candidate_fraction = 0.25`、`candidate_multiple = 10`、`candidate_floor = 200`、`kmeans_iterations = 60`；
     - `ad_v2_dir_anchored`：`mu ∈ {0, 0.25, 1, 4, 16, 64}`、少数类样本护栏（$n_{\min}=0 \to 0$，$1 \to 0.25$，$2 \to 1.0$，$\ge 3 \to \text{不限}$）、3 折分层 CV + 1-SE 保护（`min_gain_se = 1.0`）、无标签方向门控 $\Delta_{\text{size}} = \operatorname{median}_A(|V|) - \operatorname{median}_S(|V|) > 0$。
2. **唯一领域无关化适配（Domain-Agnostic Committee Prior）**：
   - S11B-v2 静态先验委员会第 5 位为依赖分子环特征的 `exposure_hazard|S`，无法用于非分子蛋白图（`DD`）或无键类型 TU 图（`NCI1`）。
   - S12 的 5 个静态先验头按冻结委员会槽位顺序为 `{gnn_raw, wl_raw, fixed_fusion, dir_source_anchor|S, opposite_source_prior|S}`，其中第 4 槽由方向门控选择（up 为 `size_weighted_wl/1|S`，down 为 `plain_source_ridge|S`），第 5 槽放另一头（up 为 `plain_source_ridge|S`，down 为 `size_weighted_wl/1|S`）；与 5 个 `divdis_v2` 头构成同尺寸 10 头委员会，且保持 S11B-v2 OOF 统一组合固定列索引。`ad_v2_dir_anchored` 的核心更新目标函数与方向门控与 S11B-v2 **100% 逐字节一致**。
3. **只读保护**：禁止修改 `cela/` 及 S1–S11B-v2 任何既有文件。

---

## 2. 基准矩阵与数据划分（共 60 个实验单元）

### 2.1 数据集与固定规模域划分

为保证跨方向的全局角色隔离，新数据集两个方向共享中间规模域 `D1∪D2` 作为源池，`up` 与 `down` 分别以互不重叠的最大域 `D3` 和最小域 `D0` 为目标；两方向的 A/H 名册在任何标签读取前一起确定，并把两方向 H 与共享 S 合并为每个方向的全局 Oracle 否决名册。所有原始压缩包存放于仓库外部 `/home/hxchen/research/GDA/CELA/datasets/` 并进行 SHA-256 校验：

| 数据集 | 领域与特征 | 总图数 | 域划分来源 | `up (小→大)` 源→目标 | `down (大→小)` 源→目标 | 目标集 `A / H` 规模 |
|---|---|---:|---|---|---|---|
| **`NCI1`** | 抗癌化合物，37 种离散节点标签 | 4,110 | 仓库既有 `data/node_NCI1_0..3.npy`（注：`D0` 最大，`D3` 最小） | `D1∪D2 → D0` | `D1∪D2 → D3` | `~513 / 514` |
| **`DD`** | 大型蛋白质结构，82 种离散节点标签 | 1,178 | 仓库既有 `data/node_DD_0..3.npy`（`D0` 最小，`D3` 最大至 5,748 节点） | `D1∪D2 → D3` | `D1∪D2 → D0` | `~147 / 148` |
| **`ogbg-molbbbp`** | OGB 药理分子，9 维原子 + 3 维键特征（反向不平衡约 76%/24%） | 2,039 | 按 `|V|` 稳定排序四等分 `D0..D3`（`D0` 最小，`D3` 最大） | `D1∪D2 → D3` | `D1∪D2 → D0` | `~254 / 255` |
| **`ogbg-molhiv` (`H3`)** | OGB 抗 HIV 分子，9 维原子 + 3 维键特征（~3.5% 稀有阳性） | 41,127 | 严格复用 S6/S10a/S11B-v2 冻结 `roles.json`（`train=8,225, val/cal=2,056`） | 冻结 S6 源域 → `D3`（`H3`） | —（已在 S11B-v2 `H0` 覆盖） | `7,199 / 3,085` |

原始归档 SHA-256 锚定：
- `NCI1.zip`: `10e1458f3bd9224f14e6d7627e74dcfd13e48d376d73935e7bd2900590ef1d82`
- `DD.zip`: `d033d7aeb1a48c4b2b47cf0390e7fc9671de70d98c8df5b11e458d2ec5515cd2`
- `bbbp.zip`: `3efe483a096269cdd81e2a55028d92149a8dfc8262a287e71c929e723d75f13c`
- `ogbg-molhiv`: 复用 S6 冻结缓存与 SHA-256 校验。

### 2.2 三种 GNN 主干架构（跨主干验证）

三种主干采用统一深度与宽度（2 层、`width = 128`、层归一化 `LayerNorm` + `ReLU` + 每层 `mean+max` 拼接读出 `4×128 = 512` 维 + 线性二分类头）。该 512 维双层读出不同于 S11/S6 的 256 维末层读出，因此只复用冻结的下游适配数学与超参数，不声称 GNN 表征维度相同：
1. **`GCN`**（`torch_geometric.nn.GCNConv`，对称度归一化均值聚合，忽略边特征）；
2. **`GIN`**（`torch_geometric.nn.GINConv`，2 层 MLP + `LayerNorm` + `ReLU` + `train_eps=True`，求和聚合，忽略边特征）；
3. **`GINE`**（`torch_geometric.nn.GINEConv`，2 层 MLP + `LayerNorm` + `ReLU` + `train_eps=True`；OGB 分子数据集使用 3 维键嵌入 `BondEncoder`，无边标签 TU 数据集使用可学习统一边嵌入）。

节点编码器：
- TU 数据集（`NCI1`、`DD`）：仅在源域 `train` 上建立离散节点标签词表（索引 `0` 保留给 `<UNK>`），杜绝任何目标域词表泄露；
- OGB 数据集（`ogbg-molbbbp`、`ogbg-molhiv`）：标准 9 维 `AtomEncoder`（与 S6 `ATOM_DIMS = (119,5,12,12,10,6,6,2,2)`、`BOND_DIMS = (5,6,2)` 一致）。

源域训练与划分协议（严格零目标标签）：
- 源域划分：按固定盐值 + 源标签分层切分 `70% train / 15% val / 15% cal`（`ogbg-molhiv` 直接复用 S6 冻结的 `train/val/cal` 与 `A/H` 角色）；
- 目标域划分：按确定性哈希/固定盐值 50/50 划分 `A`（主动查询与适配池）与 `H`（严格盲测集），划分过程**零读取目标标签**；
- 优化器：`AdamW(lr=1e-3, weight_decay=1e-4)` + Cosine LR 衰减，按**源域 `val` ROC-AUC** 选最优检查点（`NCI1/DD/molbbbp` 80 epoch，`molhiv` 40 epoch），标准 `BCEWithLogitsLoss`。
- 独立训练种子：每组 `(dataset, direction, backbone)` 运行 **3 个源训练种子**（`3405, 3406, 3407`）。
- DD 保持预注册的 32 图逻辑批次；按固定节点/边预算切分微批，以每微批图数加权累积 BCE/熵梯度，随后只做一次梯度裁剪与优化器更新，推断结果按原图顺序拼回。

### 2.3 总单元计数（60 单元）

- 3 个新数据集（`NCI1`、`DD`、`ogbg-molbbbp`）× 2 个方向（`up`、`down`）× 3 个主干（`GCN`、`GIN`、`GINE`）× 3 个种子 = **54 单元**；
- `ogbg-molhiv H3`（`up`）× 2 个新主干（`GCN`、`GIN`）× 3 个种子 = **6 单元**；
- **合计 = 60 个完整实验单元**。

---

## 3. 方法与基线清单

### 3.1 零标签基线（$K = 0$）

| 方法 | 说明 |
|---|---|
| `gnn_raw` | 源域训练冻结的 `GCN` / `GIN` / `GINE` 原始 logit |
| `tent` | 外部神经 TTA 基线：仅更新 `LayerNorm` 仿射参数，在无标签目标池 `A` 上执行 1 轮熵最小化（`Adam lr=1e-3`），冻结后归纳预测 `H`（绝不接触 `H` 或任何标签） |
| `wl_raw` | 源域拟合的 WL 子树 LinearSVC（严格按 S6 `wl.py` 网格在源 `val` 上选超参，并在源 `cal` 上校准） |
| `fixed_fusion` | 精确复现 S9 零标签 GNN+WL 秩空间融合 |
| `plain_source_ridge` | 冻结 512 维 `mean+max` 表征上的源域 L2 逻辑回归头 |
| `size_weighted_wl/1|S` | 精确复现冻结的 S11A 规模差加权 WL 不变正则头 |
| `dir_source_anchor|S` | 精确复现 S11B-v2 无标签方向门控源锚点（`up → size_weighted_wl/1`，`down → plain_source_ridge`） |

### 3.2 同预算主动基线与核心方法（$K \in \{10, 20, 30, 50\}$）

| 方法 | 查询策略 | 预算内更新 | 随机种子数 |
|---|---|---|---|
| `random_dfr` | 均匀随机查询 $A$ | 类别平衡 DFR | 10 (`query_seeds 0..9`) |
| `entropy_dfr` | `gnn_raw` 最大熵查询 | 类别平衡 DFR | 1（确定性） |
| `simatta_dfr` | 精确复现冻结 S11B-v2 `plan_queries()`：按 `high_entropy_fraction` 取候选池、熵加权 K-means 与匈牙利线性指派最近邻选点 | 类别平衡 DFR | 10 (`query_seeds 0..9`) |
| `naive_divdis_select` | `ad_v2_query` | 在 `divdis_v2` 委员会中选择 $Q_K$ 平衡 NLL 最小单头 | 1 |
| **`ad_v2_dir_anchored`**（**主方法**） | **`ad_v2_query`**（`U_v2 = H(p_bar) + JSD` + 加权 K-means medoid） | **冻结 S11B-v2 方向门控源锚点微调** | 1（另在 $K=20$ 对方向锚定头运行 `div_seeds 1..5` 稳定性审计） |
| `ad_v2_unified`（辅助方法） | `ad_v2_query` | 冻结 S11B-v2 OOF 单纯形统一组合 | 1（seed 0） |

所有零标签与主动方法均同时记录 **`single`** 与 **`+WL`** 两个预测视图。

---

## 4. 两阶段工程架构与零泄露双阶段封存协议

### Stage A：GPU 源模型训练与特征抽取（`bfn4jet` Python + GPU 3）
- 脚本：`scripts/s12_stage_a.py`（使用 `/home/hxchen/anaconda3/envs/bfn4jet/bin/python`，先确认物理 GPU 3 空闲，再以 UUID 限定 `CUDA_VISIBLE_DEVICES`；无可用 CUDA 时失败退出，不回退 CPU）。
- 严格物理隔离：
  1. 解析数据并校验压缩包与拆分索引 SHA-256；
  2. 先冻结仅含图 ID 的 `S/A/H` 名册，再只读取源角色所需的源标签并物理隔离 A 标签；`H` 标签始终留在哈希锚定的原始标签载体中，Stage A 完全不解码；
  3. 训练 GNN 与拟合 WL 时**绝对禁止读取 `A` 与 `H` 标签**，仅输出无标签特征包 `results/assets/units/<unit>.npz`（包含 `S/cal/A/H` 的 `mean_max` 表征、`gnn_raw`、`tent`、`wl_raw`、`sizes` 与深度-2 WL 图结构特征）及完整 SHA-256 清单 `results/assets/stage_a_manifest.json`。

### Stage B：CPU 主动消歧、双阶段盲封存与独立重评分（base Python `--jobs 4`）
- 复用 S11B-v2 同等级零泄露防线：
  1. **物理 `ActiveOracle`**：独立子进程只持有 A 标签文件；逐 cohort 注册预算和完整图 ID 顺序，对 H/S 与未注册 ID 硬否决，以持锁 `0600` 追加日志先落盘预留、再落盘答复，并要求所有注册 cohort 完整提交；
  2. **Stage-1 盲封存（`BLIND FREEZE`）**：完成全部 60 单元主动查询与 `H` 预测生成，先无标签预检方法矩阵、角色 ID、预测 slot/形状、Q5、查询日志与计数一致性，再封存代码、配置、Stage A 资产与盲预测全部 SHA-256 写入 `blind_manifest.json`，并向标准输出打印外部可审计摘要 `BLIND FREEZE <sha256>`；
  3. **Stage-2 独立重评分（`score` & `verify`）**：先验证 `blind_manifest.json` 并对完整原始标签载体做哈希校验，再按 H 名册逐条读取 H 标签并评分，产出 `results_aggregate.json` 与 `REPORT.md`；最终通过独立命令 `bash run.sh verify --blind-sha256 <sha256> --jobs 4` 重验所有输入/代码/预测哈希并从头重评分，确认 `rescored=True`。

---

## 5. 预注册外部泛化检验门槛（P2 Gate）

1. **P2-1（跨新数据集宏观胜出）**：在 3 个全新数据集（`NCI1`、`DD`、`ogbg-molbbbp`，54 单元）的宏平均 AUC 上，`ad_v2_dir_anchored`（$K=20$）同时优于 `gnn_raw`、`fixed_fusion`、`random_dfr` 与 `simatta_dfr`（`single` 与 `+WL` 双视图均检验）。
2. **P2-2（跨 GNN 主干普适性）**：仅在 3 个全新数据集、`single` 视图上，对 **`GCN`、`GIN`、`GINE`** 三种主干各自宏平均；`molhiv H3` 不混入该门槛，由 P2-3 单独检验。`ad_v2_dir_anchored`（$K=20$）均相对 `gnn_raw` 与 `dir_source_anchor|S` 实现正向提升（非仅对单一主干有效）。任何单元或物理 scope 缺失/非有限均判为未通过，不得静默忽略。
3. **P2-3（稀有阳性跨主干验证）**：在 `ogbg-molhiv H3`（~3.5% 稀有阳性）上，`ad_v2_dir_anchored`（$K=20$）在 **`GCN` 与 `GIN`** 两种新主干上均实现 `≥ 2.5×` 少数类富集率，且在 `ROC-AUC` 上同时击败 `gnn_raw`、`fixed_fusion` 与 `simatta_dfr`。
4. **P2-4（双方向安全性）**：仅在 3 个全新数据集、`single` 视图上，分别对 `up (小→大)` 与 `down (大→小)` 宏平均；`molhiv H3` 不参与。`ad_v2_dir_anchored`（$K=20$）均不出现灾难性退化（相对 `dir_source_anchor|S` 宏平均差值 $\ge -0.005$）。任何单元或物理 scope 缺失/非有限均判为未通过。

---

## 6. 交付与分析规范

- 完整代码、配置、单元测试（`tests/test_s12.py`）与 `run.sh` 位于 `experiments/s12_跨数据集与跨主干零调参外部泛化验证_20261206/`；
- 自动生成 `REPORT.md`、`results_aggregate.json`、`blind_manifest.json`、`diagnostic_manifest.json`、`unit_tests.log`；
- 全量实验与独立重评分通过后，执行 **100% 无截断物理轴全矩阵审计**（覆盖 4 数据集 × 2 方向 × 3 主干 × 5 预算 × `single/+WL` × `AUC/AP/AUC_{=V}/富集率/95% CI`）并撰写深度分析文档 **`ANALYSIS.md`**。
