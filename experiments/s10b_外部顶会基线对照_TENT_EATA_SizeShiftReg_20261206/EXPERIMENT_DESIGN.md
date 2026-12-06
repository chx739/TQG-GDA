# S10b 实验设计规范：外部顶会客观 Baseline 标尺对照（TENT / EATA / SAR / SizeShiftReg）

**实验目录**：`experiments/s10b_外部顶会基线对照_TENT_EATA_SizeShiftReg_20261206/`  
**实验性质**：**严格同划分、同骨干的外部顶会文献客观标尺实验**。在 **Mutagenicity Track B（30 单元：`node`/`edge` × `P0`/`P2`/`P3` × `3405..3409`）** 与 **`ogbg-molhiv` S6（4 单元：`full_gine`/`strict_gine` × `H0`/`H3`，种子 `3405`）** 上，严格复现四项权威已发表方法并与 S6/S7/S8 强源基线（`gine_raw`、`wl_raw`、`fixed_fusion`）客观横向对比：
1. **Tier 2A（同冻结 GINE 检查点测试时适配 TTA，零源重训）**：
   - **`TENT`**（Wang et al., ICLR 2021）：在无标签目标池 $A$ 上仅更新冻结 GINE 四个 `LayerNorm` 的仿射参数，最小化预测熵；
   - **`EATA`**（Niu et al., ICML 2022）：带熵门限过滤（$H(p) < E_0 = 0.4\ln 2$）、概率冗余去重与**源训练折对角 Fisher 锚定**的抗遗忘 TTA；
   - **`SAR`**（Niu et al., ICLR 2023 Oral）：面向类别不平衡/混合偏移的 Sharpness-Aware Minimization（SAM）可靠熵最小化 TTA（含熵过滤与防崩塌自动恢复机制）。
2. **Tier 2B（同构 GINE 骨干规模泛化正则 DG，源端重训、零目标访问）**：
   - **`SizeShiftReg`**（Buffelli, Liò, Vandin, NeurIPS 2022）：在完全相同的源训练划分、种子、GINE 架构、优化器与早停协议下，对源训练图施加确定性图粗化（$r \in \{0.5, 0.7\}$），以多核高斯 RBF MMD 最小化原图与粗化图在读出头前图表示 $Z(G)$ 上的分布差异。

**所有方法均严格遵守两阶段盲门控（全部预测封存写入 `blind_manifest.json` 后才允许按白名单读取 `H` 标签），严禁修改 S1–S10a 或 `cela/` 任何文件。**

---

## 1. 上游资产校验与同构骨干回放锚点

1. **Mutagenicity Track B（10 组源模型，30 目标单元）**：
   - 校验 S8 `manifest_frozen.json`（`6e743d44e62cb0c3d73e21658d2bb81d5f26cc1b3912e31a5d6cf7a1de34e4a7`）及 S7 冻结 `gine_meanmax` 检查点（`s7_.../results/run-001/models/{split}/{seed}/B-models/gine_meanmax/source.pt`）；
   - **锚点断言**：在无标签盲阶段回放全部 10 个 S7 冻结 `gine_meanmax` 检查点，断言其输出 log-odds 与 S8 存档 `gine` 分数在 `A` 与 `H` 上最大绝对误差 `< 1e-5`（与 S8b 一致）。
2. **`ogbg-molhiv` S6（2 组源模型，4 目标单元，种子 `3405`）**：
   - 校验 S6 `a-3405-native/FROZEN.json`（`83523136...`）、`b-3405-native/FROZEN.json`（`cfc2c3e0...`）及 S8c `blind_manifest.json`（`74b80a8b...`）；
   - **锚点断言**：回放冻结 `full_gine`（`a-3405-native/models/gine/selected.pt`）与 `strict_gine`（`b-3405-native/models/gine_same_exact/selected.pt`），断言在 `val`, `H0_H`, `H3_H` 上与 S6 `predictions.json` 最大绝对误差 `< 1e-5`（GPU 训练/推理允许 `< 1e-4` 并在文档注明设备，但冻结锚点回放均用确定性 CPU 校验 `< 1e-5`）。

---

## 2. 四项外部顶会 Baseline 精确实现规范

所有方法在每个目标单元均报告 **单模型结果** 以及 **按目标参考池 $A$（Mutagenicity 用 `A_r`）与冻结 `WL-SVM` 做 50/50 经验中秩融合** 的结果。

### 2.1 `TENT`（Wang et al., ICLR 2021）— 同冻结检查点
- **可更新参数**：仅解冻冻结 GINE 模型的全部 4 个 `nn.LayerNorm` 仿射层（`weight` 与 `bias`；S7 为 `encoder.convs.{0,1}.nn.1` + `encoder.norms.{0,1}`，S6 为 `layers.{0,1}.nn.1` + `norms.{0,1}`），其余全部参数（嵌入、MLP、GINEConv、线性头 `head`）严格冻结；
- **无标签适配过程（仅访问目标池 $A$，严禁访问 $H$）**：
  - 确定性按图 ID 排序打乱（固定种子）分批 `batch_size=64` 遍历 $A$，最小化平均二分类预测熵 $H(p) = -p\log p - (1-p)\log(1-p)$；
  - 优化器：Adam（`lr=1e-4`），同时评测 **`tent_ep1`**（遍历 $A$ 1 轮，经典单次测试流口径）与 **`tent_ep5`**（遍历 $A$ 5 轮，充分适配/观察是否崩塌）；
  - 适配完成后冻结更新后的 `LayerNorm` 参数，一次性前向预测 $A$ 与 $H$；同时记录适配前后在 $A$ 上的平均熵、预测阳性率（$\mathbb{E}_A[\sigma(s)]$）与参数位移 $\|\Delta\theta_{\text{LN}}\|_2$（直接诊断是否发生全 0 / 全 1 熵崩塌）。

### 2.2 `EATA`（Niu et al., ICML 2022）— 抗遗忘、熵过滤 + 源 Fisher 锚定
- **源端对角 Fisher 计算（仅用源训练集 $S$ 标签，零目标访问）**：在冻结 GINE 上以源训练集的真实标签交叉熵对 4 个 `LayerNorm` 仿射参数计算经验对角 Fisher 重要性 $F_i = \frac{1}{|S|}\sum_{(G,y)\in S} (\partial \ell_{\text{CE}} / \partial \theta_i)^2$；
- **目标池 $A$ 过滤与优化**：
  - 熵门限：$E_0 = 0.4 \ln 2 \approx 0.27726$（严格遵循 Niu et al. 论文公式 $0.4\ln C$）；
  - 样本权重：对满足 $H(p_g) < E_0$ 的图赋予可靠性权重 $S(p_g) = \exp(-(H(p_g) - E_0))$，并按二分类概率向量 $(1-p_g, p_g)$ 与滑动均值概率的余弦相似度做冗余过滤（$\cos < 0.99$，避免全 0 多数类样本垄断梯度；若某批过滤后无样本则跳过该步）；
  - 总损失：加权熵最小化 $+\;\lambda_F \sum_i F_i (\theta_i - \theta_{0,i})^2$（默认 $\lambda_F = 100.0$，Adam `lr=1e-4`，评测 `eata_ep1` 与 `eata_ep5`），记录每轮保留样本比例与崩塌诊断。

### 2.3 `SAR`（Niu et al., ICLR 2023 Oral）— Sharpness-Aware 可靠熵最小化
- **参数与过滤**：同解冻 4 个 `LayerNorm` 仿射层，熵门限 $E_0 = 0.4\ln 2$；
- **SAM 两步优化（仅在 $A$ 上）**：
  1. 对保留样本计算熵损失梯度 $g = \nabla_\theta \mathcal{L}_{\text{ent}}$，取归一化锐度扰动 $\hat{\epsilon} = \rho_{\text{sam}} \frac{g}{\|g\|_2 + 10^{-12}}$（$\rho_{\text{sam}} = 0.05$，严格遵循 SAR 原文）；
  2. 在 $\theta + \hat{\epsilon}$ 处重算保留样本熵损失梯度，并用 SGD（`lr=1e-3, momentum=0.9`）更新原参数 $\theta$；
  3. **SAR 崩塌恢复守卫**：维护过滤后样本平均熵的滑动均值（decay 0.9），若跌破恢复阈值 `0.05`（或整批预测阳性率塌缩至 $<10^{-4}$ / $>1-10^{-4}$ 且持续退化），触发原论文恢复机制将参数重置回冻结源权重 $\theta_0$ 并记录 `reset_count`。评测 `sar_ep1` 与 `sar_ep5`。

### 2.4 `SizeShiftReg`（Buffelli, Liò, Vandin, NeurIPS 2022）— 同构 GINE 骨干图粗化 MMD 规模正则
- **严格同构源训练协议**：
  - 使用与 S7 Track B `gine_meanmax`（Mutagenicity，10 组源模型，5 种子 `3405..3409` × 2 划域）和 S6 `full_gine`/`strict_gine`（`ogbg-molhiv`，2 组源模型，种子 `3405`）**完全相同的 GINE 架构、源训练/验证划分、批量大小、学习率、最大轮数与早停准则**（并在 `bfn4jet` GPU 上执行以将总耗时控制在 ~5–10 分钟）；
  - 额外跑一组 $\lambda = 0$ 的同 GPU 复现对照 `gine_repro`（校验与冻结 S6/S7 源验证及目标趋势完全一致，排除 CPU/GPU 实现漂移导致的伪增益！）。
- **确定性图粗化（仅在源训练集 $S$ 上预计算）**：
  - 对每张源训练图 $G$（节点数 $n \ge 4$），按目标粗化比例 $r \in \{0.5, 0.7\}$（按 Buffelli et al. 模拟跨规模缩减）执行确定性**谱/重边收缩图粗化（Spectral / Heavy-Edge Contraction）**：优先按拉普拉斯次小特征向量（Fiedler 向量）相邻边或归一化度权贪心匹配节点对合并为超节点，直至超节点数 $\approx \max(2, \lfloor r\cdot n \rfloor)$，得到超节点归属矩阵 $C \in \{0,1\}^{n_c \times n}$（每原节点归属唯一超节点）及合并去重后的超边表 $E_c$；
  - **离散原子/键特征的干净聚合**：在 GINE 嵌入层查找之后、第 1 层消息传递之前，将同一超节点内原节点的初始嵌入取均值作为超节点输入嵌入 $h_u^{(0)} = \frac{1}{|S_u|}\sum_{v\in S_u} h_v^{(0)}$，跨超节点合并后的边属性嵌入同样取均值（保留 `full_gine` 的 `log1p(degree_c)` 在粗化图上重算！）；随后用**完全相同的 GINE 层与读出**分别前向计算原图与粗化图的读出头前图表示 $Z(G), Z(G_c)$。
- **多核 RBF MMD 正则与源验证选参**：
  - 总损失：$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(G) + \lambda\,\widehat{\operatorname{MMD}}^2\big(Z(G),\, Z(G_c)\big)$，其中 $\widehat{\operatorname{MMD}}^2$ 采用 Buffelli et al. 的多带宽高斯 RBF 核（带宽按当前批中位距离乘 $\{0.25, 0.5, 1.0, 2.0, 4.0\}$，无偏/V-统计量稳定实现，防梯度 NaN）；
  - 网格扫描 $\lambda \in \{0.1, 1.0, 10.0\}$，**严格仅按源验证折**（Mutagenicity：`cal` CE 最小；`molhiv`：`H1 val` ROC-AUC 最大，同 S6 规则）选出每个源模型的最终 `sizeshiftreg_selected` 检查点（同时在报告中单列全部 3 个 $\lambda$ 与 `gine_repro` 作透明度对照）。

---

## 3. 统一评测口径、盲门控与核验要求

1. **统一对齐 S8/S8c/S10a 指标**：
   - Mutagenicity：`auc`, `natural_acc`, `natural_ba`, `equal_acc`, `nll`, `brier`（按 6 方向汇总 + 每方向 5 种子均值）；
   - `ogbg-molhiv`：`roc_auc`, `average_precision`, `pr_auc_trapezoid`, `nll`, `brier`, `equal_rate_ba`, `pred_pos_rate_mean_p`，以及 **`H3_H Q5`** 与 **精确同节点数 `AUC_{=V}`** / **`AUC_{|ΔV|≤2}`** 拆解！
2. **两阶段严格盲门控**：
   - Phase 1 完成全部 TTA（`TENT`/`EATA`/`SAR`）与 `SizeShiftReg` 源训练/推理，写入 `blind_predictions.npz`、`blind_artifacts.json` 并封存 `blind_manifest.json`（打印 `BLIND FREEZE <sha256>`，全程零 `H` 标签读取）；
   - Phase 2 校验盲清单后按白名单读 `H` 标签，统一评分并生成 `results_summary.json`、`results_aggregate.json`、`REPORT.md`、`diagnostic_manifest.json`，最后独立子进程执行 `bash run.sh verify` 打印 `INDEPENDENT VERIFY {...}`。
3. **单元测试（临时目录、零真实 `H` 标签访问）**：
   - 确认 TENT/EATA/SAR 只修改 4 个 `LayerNorm` 的 `weight/bias`，其余参数比特级不变；
   - 确认 EATA 熵门限/冗余过滤与源 Fisher 锚定生效；SAR 两步 SAM 扰动与崩塌重置触发正确；
   - 确认确定性图粗化保持连通性、无自环、超节点归属互斥完备，多核 RBF MMD 对相同分布为 0、不同分布 $>0$ 且梯度有限；
   - 确认盲门控在未封存或篡改盲产物时拒绝读 `H` 标签（`PermissionError`），并在临时目录跑通合成端到端 Phase 1 → 盲封存 → Phase 2 → `REPORT.md` → 独立 `verify`。
