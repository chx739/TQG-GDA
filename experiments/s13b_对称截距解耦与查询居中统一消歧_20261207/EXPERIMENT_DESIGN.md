# S13b 实验设计文档：双侧对称截距解耦 CV 与查询居中刻度对齐统一消歧（`ad_v4`，全 30 Scope / 94 单元）

> **目标**：基于 S13 全 94 单元取证锁定的两处精确对称性缺陷——(1) **单侧截距校准不对称**（仅给零点自由截距导致 `mol/full_gine/H3` 与 `molhiv/up/gin` 的真方向增益被冤杀）；(2) **高尾主动查询引起的 $Q_K$ 均值错位与单位方差缩放导致的 `tau_uni` 有效正则膨胀**（导致 `mol/full_gine/H3` 上动态头仍被赋权 `0.000`）——构建零新增超参数的严格对称修正版 **`ad_v4`**（`ad_v4_dir_sym` + `ad_v4_unified`），在**与 S13 完全相同的全 5 数据集 / 30 Scope / 94 单元**上验证是否一次性同时打通 S11B-v2 旗舰与 S12 外部泛化全部瓶颈。
>
> **工程原则**：S13 目录保持只读封存不动；S13b 95% 复用 S13 已通过 93 项测试与 17 轮审查的资产注册、物理独立 `ActiveOracle` 与双阶段盲封存骨架，仅聚焦更新 Step 4 对称算法与对应单元测试。

---

## 1. 两处零新增超参数的对称数学修正

### 1.1 修正一：双侧对称 1 维截距解耦 1-SE CV（`ad_v4_dir_sym`）

S13 已经证伪 2 维 Platt（13 样本折内斜率塌缩至 `0.0`），并证实 1 维固定斜率（$a \equiv 1$）截距校准彻底治愈 `DD/up/gin (+16.02 pp)`、`DD/up/gine` 与 `molhiv/up/gcn`；但 S13 只校准了零点 $s^{(0)}$ 而未校准候选 $s^{(\mu)}$。

**S13b 对称规则**：在 3 折分层 CV 的每一折 $(Q_{\text{tr}}, Q_{\text{va}})$ 内，对**零点 $s^{(0)}$** 与**每一个候选 $\mu \in \{0.25, 1, 4, 16, 64\}$ 的折内预测 $s^{(\mu)}$**，使用完全相同的 1 维严格凸 `brentq` 平衡截距校准（固定斜率 $a \equiv 1$，阻尼 $10^{-2}\delta b^2$）：
$$\delta b^{(m)*}_{\text{tr}} = \arg\min_{\delta b \in \mathbb{R}} \sum_{i \in Q_{\text{tr}}} \omega_i \,\ell\!\left(y_i,\; s^{(m)}_i + \delta b\right) + \frac{1}{2}\cdot 10^{-2} \delta b^2, \qquad m \in \{0\} \cup \{\mu > 0\}$$
随后在验证折 $Q_{\text{va}}$ 上对称比较校准后预测 $\tilde{s}^{(0)}_i = s^{(0)}_i + \delta b^{(0)*}_{\text{tr}}$ 与 $\tilde{s}^{(\mu)}_i = s^{(\mu)}_i + \delta b^{(\mu)*}_{\text{tr}}$，直接沿用冻结的 `select_cv(..., min_gain_se=1.0)` 选出 $\mu^*$（移除 S13 过度保守的额外 `TargetAffine` 双重拦截；全量重拟合与少数类护栏、方向门控、$\mu$ 网格 100% 沿用 S11B-v2）。

- **数学保证**：双方在每折拥有完全平等的 1 维平衡截距自由度——既阻止大 $\mu$ 靠先验偏移占便宜（保住 `DD/up/gin` 与 `molhiv/up/gcn`），又彻底消除源域 3% 先验对候选 $\mu$ 截距的下拉惩罚（释放 `mol/full_gine/H3` 与 `molhiv/up/gin` 的真实方向增益）。

### 1.2 修正二：按 $Q_K$ 居中 + 锚定 `fixed_fusion` 尺度的统一单纯形融合（`ad_v4_unified`）

针对 S13 发现的高尾主动抽样均值错位（`+2.30 vs +0.80`）及单位方差缩放放大 `tau_uni` 的双重失配：
- 令参考尺度 $\sigma_{\text{ref}} = \operatorname{std}_A(\operatorname{clip}(L_{A, 2}, -12, 12))$（即无标签池 $A$ 上 `fixed_fusion` 的标准差，确保 `tau_uni = 0.25` 的有效正则力度与 S11B-v2 原尺度完全一致）；
- 对每一列 $m \in \{1, \dots, 12\}$（剪裁至 `[-12, 12]`）：
  - **静态前 10 列**：缩放因子为 $c_m = \sigma_{\text{ref}} / (\sigma_{A,m} + 10^{-8})$，在进入单纯形前减去该列在 $Q_K$ 上的均值 $\mu_{Q,m}$：
    $$\hat{L}_{i,m} = c_m \cdot (L_{i,m} - \mu_{Q,m}), \quad i \in Q_K \cup A \cup H$$
  - **动态后 2 列（第 11 列 `ad_v4_dir_sym`、第 12 列 `reweight`）**：
    - 全量 $(A, H)$ 列使用全量模型在无标签 $A$ 上的 $\sigma_{A,m}$ 与在 $Q_K$ 上的均值 $\mu_{Q,m}$ 做同样变换 $c_m (L_{i,m} - \mu_{Q,m})$；
    - 严格外层折 OOF 验证预测（在 $Q_{\text{va}}$ 上）使用该折模型 $f^{(-v)}$ 在**无标签 $A$** 上的 $\sigma_A^{(-v)}$ 与在**该折查询子集 $Q_{\text{tr}}$** 上的均值 $\mu_{Q_{\text{tr}}}^{(-v)}$ 做变换 $c_m^{(-v)} (f^{(-v)}(Q_{\text{va}}) - \mu_{Q_{\text{tr}}}^{(-v)})$（零验证折泄露！），从而与静态列在 $Q_K$ 上严格共零点、共尺度！
    - 当 $n_{\min} < 2$ 触发 OOF 回退时，动态列退回对应零点锚点并按同一规则变换。
- 单纯形求解器与冻结先验（`tau_uni = 0.25`，升规模 `0.5 fixed_fusion + 0.5 dir_source_anchor|S`，降规模 `1.0 fixed_fusion`）100% 不变。

---

## 2. 实验矩阵与对照方法（全 5 数据集 / 30 Scope / 94 单元，纯 CPU）

复用与 S13 完全相同的 94 单元双轨冻结资产（Track 1: 34 单元 / 10 Scopes；Track 2: 60 单元 / 20 Scopes），预算 $K \in \{10, 20, 30, 50\}$，双视图 `single` 与 `+WL`：

| 方法 | 说明 |
|---|---|
| 零标签基线 (`K=0`) | `gnn_raw`、`wl_raw`、`fixed_fusion`、`plain_source_ridge`、`size_weighted_wl/1\|S`、`dir_source_anchor\|S`（Track 2 另含 `tent`） |
| 历史主动对照 | `random_dfr` (10 seeds)、`simatta_dfr` (10 seeds)、冻结 `ad_v2_dir_anchored`（Parity 验收）、冻结 `ad_v2_unified`（Parity 验收） |
| **`ad_v4_dir_sym`**（单头主方法） | 双侧对称 1 维截距解耦 CV 方向锚定微调（`K=20` 另跑 `div_seeds 1..5`） |
| **`ad_v4_unified`**（完整统一主方法） | $Q_K$ 居中 + `fixed_fusion` 尺度对齐 + 底层使用 `ad_v4_dir_sym` 的 12 头 OOF 单纯形（`K=20` 另跑 `div_seeds 1..5`） |
| `ad_v4_unified_unit`（尺度消融） | $Q_K$ 居中 + 单位方差（$\sigma = 1$）缩放对照，直接验证锚定 $\sigma_{\text{ref}}$ 的净贡献 |
| `ad_v4_unified_v2dir`（底层消融） | $Q_K$ 居中 + $\sigma_{\text{ref}}$ 对齐 + 底层使用冻结 `ad_v2_dir_anchored` 的对照 |

---

## 3. 预注册通过门槛（P3b Gate，核心预算 $K = 20$）

1. **P3b-1（双侧对称 CV 同时保底 `DD`/`molhiv-gcn` 且释放 `molhiv-full`/`gin`）**：
   - `ad_v4_dir_sym` (`single`) 在 `DD/up/gin` 上相对 `ad_v2_dir_anchored (0.5772)` 净提升 $\ge +10.0\text{ pp}$ 且 $\ge \text{dir\_source\_anchor|S} - 0.005$；
   - `ad_v4_dir_sym` (`single`) 在 `molhiv/up/gcn` 上相对 `dir_source_anchor|S (0.6335)` 差值 $\ge -0.005$；
   - `ad_v4_dir_sym` (`single`) 在 `mol/full_gine/H3` 上恢复至 $\ge 0.710$ 且在 `molhiv/up/gin` 上恢复至 $\ge 0.680$（告别 S13 单侧误杀！）。
2. **P3b-2（$Q_K$ 居中 + $\sigma_{\text{ref}}$ 对齐打通 `ad_v4_unified` 全线爆发）**：
   - `ad_v4_unified` (`single`) 在 `mol/full_gine/H3` 达到 $\ge 0.700$，在 `molhiv/up/gin` 达到 $\ge 0.670$；
   - `ad_v4_unified` 在 S12 3 个全新数据集（54 单元）`single` 与 `+WL` 双视图同时击败 `gnn_raw`、`tent`、`fixed_fusion`、`dir_source_anchor|S`、`random_dfr` 与 `simatta_dfr`。
3. **P3b-3（Track 1 原 10 Scope 全面领先）**：
   - `ad_v4_unified` 在 Track 1 `single` 与 `+WL` 双视图均击败 `fixed_fusion`、`dir_source_anchor|S`、`random_dfr` 与 `simatta_dfr`，且 `+WL` 宏平均 $\ge 0.760$。
4. **P3b-4（全 30 Scope / 94 单元跨主干与双方向通杀）**：
   - `ad_v4_unified` 在 `GCN` / `GIN` / `GINE` 全三主干与 `up` / `down` 双方向各自宏平均上，均在 `single` 与 `+WL` 双视图同时击败 `gnn_raw`、`fixed_fusion`、`dir_source_anchor|S`、`random_dfr`、`simatta_dfr` 与原版 `ad_v2_unified`，拿下全 30 Scope 总榜第一。
5. **Parity Pin**：全部历史零标签与 `ad_v2` 相对 S11B-v2 / S12 最大 AUC 偏差 $\le 10^{-6}$。
