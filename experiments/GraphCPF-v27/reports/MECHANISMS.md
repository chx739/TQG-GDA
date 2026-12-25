# V27 机制检验 · 分类器为什么改变了判决？

[设计稿](../docs/GraphCPF_V27_ICML_Risk_Design_CN.md) · [实验预注册 Q1–Q7](../docs/EXPERIMENT_DESIGN.md) · [方法与对照](../docs/METHOD_CONTRACT.md) · [主结果](SUMMARY.md) · [全部搜索峰值](SEARCH_PEAKS.md) · [V27.1-F 复验](../archive/experiments/GraphCPF-v27-1f/reports/MECHANISMS.md)

**最清楚的正例是 NCI1 Node。** 学习风险系数比固定系数提高 0.755 个百分点，同时胜过只调阈值和锁定判正数量两个对照。**最重要的反例是 PROTEINS。** 改变阈值可以大幅提高准确率，固定系数已经做到这一点。额外风险训练反而降低准确率，且主方法相对未适配模型有类别退化风险。

## 设计稿提出的三个假设

| 设计稿 §1 | 哪个比较可以检验 | 实验判断 | 尚未证实的解释 |
|---|---|---|---|
| 假设一，按整组改判的净收益训练，能否比逐图拟合更好地选分类器？ | Q2 同时比较逐图损失 A04 和去掉交叉项的 A07 | **未获支持**。六项都未同时净胜两者 | 某项胜过 A04，无法区分收益来自样本重权还是样本间的交叉项 |
| 假设二，源内模拟获得的监督是否值得额外训练？ | Q1 同源模型、同候选、同保护，A01 对 F01。Q6 再换模拟方式 | **局部支持**。Mutagenicity 两项和 NCI1 Node 稳定。NCI1 Edge 只赢 7 个方向。PROTEINS 两项三轮均负 | 不能声称所有数据都需要额外模拟，也未证实专门制造结构偏移更好 |
| 假设三，联合选择方向和阈值是否优于仅调阈值？ | Q3 比较 A02，再把判正数固定在联合解的水平。Q5 改候选集合 | **局部支持**。同样只有前三项满足两个条件。仅 NCI1 Node 还同时净胜锁定原判正数的 A03 | 联合解胜过 A02，不等于阈值移动和重排缺一不可 |

设计稿 §3.9 的原始 Pilot、V26 配对结果及 COAST 的差异用于提出问题。本报告依据本仓库独立实现、盲封并复算的 V27 rc02。没有可独立配对的 Pilot 与 V26 运行包，故不把稿件中的点差算作复现实验。两轮均使用看过分的开发划分。

### 判读表格

以同一源、目标和全源种子为一对，每方向先平均十个种子，再对十二个方向等权。A01 等名称省略了主轮 R0。下文消融对照的单元格为 **ACC 差（百分点） / 获胜方向数**，除非另有说明，均为 A01 减列中方法。划分名链接到相应原表。

- **✓** 表示 R0 平均差至少 +0.10 pp 且至少 7 个方向为正。**†** 表示达到此门槛但 R1 或 R2 均差不正，只能作为主轮观察。Q1 的稳定性另有更严格标准。
- **⚠** 表示相对该列对照，平衡准确率 BACC 或 AUROC 至少下降 1 pp，或者近单类比例至少增加 5 pp。即使没有触线，ACC 上升伴随 BACC 或 AUROC 下降也仅能说明当前决策阈值下的错误数变化。
- 近单类指一次任务判正比例低于 6% 或高于 94%。四个域和模拟器反复使用，三个重复也共享很多输入。方向数、重复轮数和格点占比均不构成独立样本的显著性检验。

## Q1　学习风险系数是否值得十次半源训练？

固定的 F01 与主方法共享全源 GIN、源内 WL 词表、七个候选方向、阈值、目标批次统计及保护规则。A01 额外用五次双向分半学习五个系数。A22 用相同的半源训练，只在模拟验证集选固定分类头和绝对阈值。三者从零计算的每源成本分别为 10、20、20 次 GIN 拟合，含十个全源种子。实际全量去重成本见[训练账](EVIDENCE.md)。

稳定条件为 R0 均差 ≥0.20 pp、至少 8 个正方向和 7 个正种子、最差方向 ≥−2 pp，且 R1 与 R2 均差均为正。三轮同时更换分半与模拟网络种子。下表删域范围逐一剔除一个域作源或目标的三个方向，报告其余九个方向的均值范围。

| 划分 | A01−F01 三轮 | 正方向 | 正种子 | 最差方向 | 逐源删除 | 逐目标删除 | A01−A22 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/comparisons.csv) | +0.353 / +0.463 / +0.497 | 8 | 10 | −0.904 | +0.184 至 +0.480 | +0.191 至 +0.438 | +0.995 / 8 ✓ † |
| [Mutagenicity Edge](Mutagenicity_edge/comparisons.csv) | +0.412 / +0.346 / +0.345 | 9 | 10 | −1.273 | +0.266 至 +0.539 | +0.238 至 +0.573 | +0.530 / 10 ✓ |
| [NCI1 Node](NCI1_node/comparisons.csv) | +0.755 / +0.637 / +0.580 | 9 | 10 | −1.665 | +0.451 至 +1.053 | +0.520 至 +1.015 | +3.966 / 9 ✓ |
| [NCI1 Edge](NCI1_edge/comparisons.csv) | +0.321 / +0.402 / +0.294 | 7 | 10 | −1.061 | +0.119 至 +0.443 | +0.136 至 +0.433 | +2.363 / 11 ✓ |
| [PROTEINS Node](PROTEINS_node/comparisons.csv) | −0.923 / −0.807 / −0.631 | 1 | 0 | −6.810 | −1.187 至 −0.503 | −1.231 至 −0.208 | +8.848 / 12 ✓ ⚠ |
| [PROTEINS Edge](PROTEINS_edge/comparisons.csv) | −0.508 / −0.149 / −1.013 | 3 | 1 | −4.695 | −0.726 至 −0.216 | −0.726 至 −0.152 | +12.436 / 10 ✓ ⚠ |

**删域后六项各自的正负号保持不变。** NCI1 Edge 十个种子的均差都为正，但只有七个方向获益，缺少的是方向覆盖。PROTEINS 对 F01 仍有持续损失，不宜归为单次分半偶然失利。A22 在 R0 六项均落后，但 Mutagenicity Node 的 A01−A22 到 R2 变为 −0.259 pp。半源到全源的分数尺度变化也可能伤害固定绝对阈值，单看 A22 不能证明风险损失有效。

## Q2　监督一组改判，是否比监督单图更有用？

设计稿 §3.5–3.6 对候选改变的那组图计算实际净正确数。损失平方展开后，同一动作内不同图的误差会相乘。A04 改用逐图平方损失。A07 保留由候选决定的样本权重，仅去掉交叉项。A10 去掉 10% 的逐图项。A20 在同一五维输入上做逐图逻辑回归，链接函数也改变了。

| 划分 | A04 逐图 | A07 无交叉项 | A10 纯决策 | A20 逻辑回归 |
| --- | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/comparisons.csv) | −0.113 / 3 | −0.132 / 4 | +0.135 / 9 ✓ | −0.305 / 3 |
| [Mutagenicity Edge](Mutagenicity_edge/comparisons.csv) | −0.045 / 5 | −0.051 / 3 | +0.219 / 11 ✓ | −0.131 / 6 |
| [NCI1 Node](NCI1_node/comparisons.csv) | −0.006 / 5 | +0.112 / 6 | +0.250 / 7 ✓ | +0.422 / 9 ✓ |
| [NCI1 Edge](NCI1_edge/comparisons.csv) | +0.192 / 8 ✓ | +0.321 / 6 | +0.124 / 8 ✓ † | +0.637 / 9 ✓ |
| [PROTEINS Node](PROTEINS_node/comparisons.csv) | +0.891 / 7 ✓ | −0.320 / 4 | −0.194 / 4 | +6.246 / 10 ✓ ⚠ |
| [PROTEINS Edge](PROTEINS_edge/comparisons.csv) | +0.308 / 7 ✓ | −0.278 / 4 | −0.403 / 3 | +5.676 / 9 ✓ ⚠ |

- **交叉项没有通过检验。** NCI1 Edge 相对 A07 平均高 0.321 pp，却只有 6 个方向为正。PROTEINS 相对逐图拟合有优势，相对 A07 两项都变为负值。没有一项能排除样本重权的解释。
- **混合损失的证据有方向性。** 在 Mutagenicity 两项和 NCI1 Node，加入少量逐图项比纯决策损失更好。反过来，相对纯逐图 A04，三项主轮差都不为正。NCI1 Edge 对 A10 在 R1 反转为 −0.009 pp。
- **改变链接函数也可能改变结论。** Mutagenicity 的两项 A20 三轮均高于 A01，NCI1 的两项则相反。不能用 A20 代替 A07 证明交叉项的价值。

## Q3　收益来自更改判正数量，还是选对了图？

A02 固定原始排序，只搜索切分位置。A03 可以换排序，但判正数量固定为初始的 k₀。再取 A01 实际选择的判正数 k*，沿原分数排序切出相同数量的正类。相对原模型的差叫阈值分量，再换成 A01 选出的样本得到重排分量。两种消融与这个分解回答不同问题，因为 A02 自己选出的判正数量未必是 k*。

| 划分 | 对 A02 | 对 A03 | 可比 / 120 | 阈值 pp | 重排 pp | 可比合计 | 全体对 F00 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/ANALYSIS.md) | +0.288 / 8 ✓ | −0.167 / 5 | 120 | −0.176 | +0.378 | +0.202 | +0.202 |
| [Mutagenicity Edge](Mutagenicity_edge/ANALYSIS.md) | +0.369 / 11 ✓ | −0.116 / 7 | 120 | −0.221 | +0.444 | +0.223 | +0.223 |
| [NCI1 Node](NCI1_node/ANALYSIS.md) | +0.502 / 10 ✓ | +0.500 / 11 ✓ | 119 | +0.358 | +0.564 | +0.922 | +0.897 |
| [NCI1 Edge](NCI1_edge/ANALYSIS.md) | +0.036 / 7 | +0.208 / 7 ✓ | 118 | +0.102 | +0.166 | +0.269 | +0.247 |
| [PROTEINS Node](PROTEINS_node/ANALYSIS.md) | −0.431 / 4 ⚠ | +7.852 / 10 ✓ ⚠ | 120 | +8.241 | −0.491 | +7.751 | +7.751 |
| [PROTEINS Edge](PROTEINS_edge/ANALYSIS.md) | +0.117 / 5 ⚠ | +6.682 / 9 ✓ ⚠ | 117 | +6.329 | −0.061 | +6.268 | +6.437 |

不能切开同分块的任务只从分解中排除，完整比较始终保留。各格按原始精度分别舍入。

**Mutagenicity 两项通过了重排检验，但对 A03 在三轮都为负。** 这支持改变排序可能有用，尚不足以证明还需要移动判正数量。**NCI1 Node 的证据更完整**，对 A02 与 A03 分别提高 0.502 和 0.500 pp，同 k* 重排也贡献 +0.564 pp。NCI1 Edge 虽有正的重排分量，对 A02 只高 0.036 pp。

### PROTEINS　高 ACC 伴随类别退化 ⚠

下表各项均为百分数，旧→新表示从未适配的 F00 到完整方法 A01。

| 划分 | 未适配 F00 | 只调阈值 A02 | 锁定 k₀ A03 | 固定系数 F01 | 完整 A01 | BACC 旧→新 | AUROC 旧→新 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [PROTEINS Node](PROTEINS_node/summary.csv) | 63.34 | 71.52 | 63.23 | 72.01 | 71.09 | 57.92 → 55.15 | 65.00 → 62.99 |
| [PROTEINS Edge](PROTEINS_edge/summary.csv) | 66.09 | 72.41 | 65.84 | 73.03 | 72.52 | 58.36 → 55.23 | 64.96 → 63.07 |

两个划分只调阈值就已经非常接近完整方法。对 F00，固定系数分别提高 8.674 和 6.945 pp，比完整方法更高。看 [Edge 的 1→3](PROTEINS_edge/directions.csv)，目标正类实际占 75.99%，封存后才可见。原模型仅判正 15.63%，准确率 34.41%。只改阈值后判正 74.52%，准确率达到 66.56%。联合解判正 81.97%，准确率 67.92%，但 BACC 仅 51.79%。这解释了为何能纠正大量错误，却不能据此宣称排序变好。

[Node 的 1→3](PROTEINS_node/directions.csv) 同样有严重的判正不足。相比 [V25.1](../../GraphCPF-v25-1/reports/PROTEINS_node/directions.csv)，这一方向的 ACC 从 33.33% 升至 55.02%，AUROC 却从 62.82% 降至 53.73%。两版训练和种子预算不同，这个例子只解释现象。机制判断以上表 V27 内部的配对消融为准。

## Q4　无标签目标批次提供了什么，收缩能保护哪些决策？

设计稿 §3.4、§3.7 用源域两类的结构事件均值与目标批次的事件均值估计类别偏移。若同类图的事件分布本身也发生变化，这个估计会混入结构偏移。A11 去掉收缩惩罚，A12 在目标决策中改用源比例。两者之差检验批次统计的价值。A01−A11 检验保护。A13 把未见模式比例置零并重拟合，A14 只在目标将它置一，A19 只打乱它在图之间的对应。

| 划分 | A11−A12 批次项 | 对 A11 保护项 | 对 A12 总差 | 对 A13 置零 | 对 A14 置一 | 对 A19 打乱 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/comparisons.csv) | −0.290 / 3 | +0.077 / 6 | −0.213 / 3 | −0.480 / 4 | +11.998 / 12 ✓ | −0.060 / 4 |
| [Mutagenicity Edge](Mutagenicity_edge/comparisons.csv) | −0.158 / 6 | +0.053 / 7 | −0.105 / 6 | −0.452 / 5 | +13.667 / 12 ✓ | +0.099 / 6 |
| [NCI1 Node](NCI1_node/comparisons.csv) | +0.665 / 7 ✓ | −0.211 / 3 | +0.454 / 8 ✓ | +0.206 / 8 ✓ | +9.841 / 10 ✓ | +0.068 / 7 |
| [NCI1 Edge](NCI1_edge/comparisons.csv) | +0.710 / 7 ✓ | −0.365 / 4 | +0.344 / 7 ✓ | +0.037 / 6 | +13.831 / 10 ✓ | +0.052 / 7 |
| [PROTEINS Node](PROTEINS_node/comparisons.csv) | +15.461 / 8 ✓ ⚠ | +0.930 / 6 | +16.391 / 10 ✓ | +7.481 / 11 ✓ ⚠ | +1.411 / 6 ⚠ | +1.679 / 7 ✓ ⚠ |
| [PROTEINS Edge](PROTEINS_edge/comparisons.csv) | +15.117 / 7 ✓ | +2.343 / 3 | +17.460 / 10 ✓ | +7.210 / 9 ✓ ⚠ | +2.686 / 7 ✓ ⚠ | +1.852 / 6 ⚠ |

**批次信息有用，不代表类别比例估计准确。** NCI1 和 PROTEINS 的四个划分同时满足 A11 净胜 A12、A01 净胜 A22 的要求。Mutagenicity 两项用源比例反而更好。PROTEINS 的两个 A13 损失都超过 7 pp，但打乱对应关系后只有 Node 达到净胜门槛，且有类别风险。A13 同时改变拟合和部署，不能把全部差值解释为逐图覆盖信息的贡献。

### 保护项的局部成功和失败

每行有 120 个任务。双饱和指原比例和收缩后的比例被截到同一端，此时两种情形无法区分。惩罚针对 A11 选中的动作，触发后可能仍选相同硬判。纠错与破坏均相对 A11，图次含不同种子重复图，不等于方向等权分数。

| 划分 | 双饱和 | 触发惩罚 | 实际变判 | 纠错 / 破坏图次 | 对 A11 删目标范围 pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/protection.csv) | 0 | 101 | 79 | 1,148 / 1,048 | −0.006 至 +0.115 |
| [Mutagenicity Edge](Mutagenicity_edge/protection.csv) | 0 | 86 | 75 | 1,098 / 1,029 | +0.032 至 +0.070 |
| [NCI1 Node](NCI1_node/protection.csv) | 0 | 75 | 47 | 610 / 871 | −0.275 至 −0.066 |
| [NCI1 Edge](NCI1_edge/protection.csv) | 10 | 72 | 52 | 644 / 1,095 | −0.501 至 −0.156 |
| [PROTEINS Node](PROTEINS_node/protection.csv) | 10 | 110 | 82 | 2,983 / 2,675 | −2.138 至 +3.577 |
| [PROTEINS Edge](PROTEINS_edge/protection.csv) | 10 | 110 | 54 | 2,709 / 1,928 | −0.561 至 +3.729 |

**没有划分达到保护项净胜标准。** [PROTEINS Node 的 0→2](PROTEINS_node/directions.csv) 是保护有效的正例。判正比例从 94.50% 降至 22.55%，近单类率从 80% 降至 0，ACC 从 43.35% 升到 66.22%。但 [1→3 下降 11.649 pp](PROTEINS_node/paired_directions.csv)。[Edge 的 0→2](PROTEINS_edge/paired_directions.csv) 提高 21.439 pp，2→3 又损失 5.233 pp。删去目标域 2 的三个方向后，Node 和 Edge 从 +0.930、+2.343 pp 分别变成 −2.138、−0.561 pp。不能把个别方向的大幅纠错当成普遍保护。

### 估计收益能否作为下界？

相对 F00，Ĝ 是所选动作的估计净收益，U 是计入保护后的选择分数。误差为估计减实际，正数表示高估。受损分母限 U>0 的任务。可行上限在标签放行后逐任务从冻结候选找最优，受限上限再要求该任务 BACC 不低于 F00。各列为 pp，次数列除外。

| 划分 | 实际增益 | Ĝ−实际 | U−实际 | U>0 却受损 | 最差误判 | 可行上限 | BACC 不降上限 | 距可行上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/risk_summary.csv) | +0.202 | +0.314 | +0.230 | 48 / 120 | −2.306 | +3.456 | +3.289 | 3.254 |
| [Mutagenicity Edge](Mutagenicity_edge/risk_summary.csv) | +0.223 | +0.282 | +0.195 | 43 / 119 | −2.860 | +2.962 | +2.690 | 2.739 |
| [NCI1 Node](NCI1_node/risk_summary.csv) | +0.897 | −0.405 | −0.447 | 23 / 119 | −2.142 | +3.276 | +2.790 | 2.379 |
| [NCI1 Edge](NCI1_edge/risk_summary.csv) | +0.247 | +0.237 | +0.195 | 45 / 120 | −2.045 | +3.952 | +2.927 | 3.704 |
| [PROTEINS Node](PROTEINS_node/risk_summary.csv) | +7.751 | +3.188 | −3.187 | 18 / 118 | −1.799 | +12.202 | +10.962 | 4.451 |
| [PROTEINS Edge](PROTEINS_edge/risk_summary.csv) | +6.437 | +3.404 | −1.884 | 33 / 119 | −3.237 | +9.604 | +8.985 | 3.167 |

所有划分都出现了 U 为正而实际受损的情况。即使 PROTEINS Node 的 U 平均低估 3.187 pp，仍有 18 个正分任务受损。**保守修正不能给出每个任务的安全保证。** 事后上限说明候选集内仍有选择误差，不能作为 K=0 成绩，也不证明可以从未标注数据中辨认出最优动作。

## Q5　七个分类方向和候选约束是否必要？

A15 直接看逐图风险分数的符号，同时去掉判正范围和保护。A16 按该分数排序，保留同样的阈值边界、保护与回退。A02−A16 因而比较两个受相同约束的单一排序。A17 在训练和部署都使用十五个方向。最后一列单独把部署从七方向扩至十五方向，训练不变，正数有利于十五方向，与前一列的减法顺序相反。

| 划分 | 对 A15 | 对 A16 | A02−A16 | 对 A17 | 仅部署 15 减 7 pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/comparisons.csv) | +0.071 / 6 | −0.027 / 6 | −0.315 / 4 | −0.145 / 2 | +0.138 |
| [Mutagenicity Edge](Mutagenicity_edge/comparisons.csv) | +0.168 / 7 ✓ | +0.177 / 6 | −0.191 / 2 | −0.110 / 4 | +0.105 |
| [NCI1 Node](NCI1_node/comparisons.csv) | −0.277 / 3 | −0.198 / 4 | −0.700 / 3 | +0.049 / 8 | −0.069 |
| [NCI1 Edge](NCI1_edge/comparisons.csv) | −0.332 / 3 | −0.153 / 5 | −0.190 / 4 | −0.002 / 5 | +0.011 |
| [PROTEINS Node](PROTEINS_node/comparisons.csv) | +2.874 / 9 ✓ | +1.719 / 9 ✓ ⚠ | +2.150 / 9 ✓ ⚠ | −0.006 / 5 | ≈0 |
| [PROTEINS Edge](PROTEINS_edge/comparisons.csv) | +3.731 / 10 ✓ | +2.781 / 10 ✓ ⚠ | +2.664 / 10 ✓ ⚠ | +0.150 / 3 | −0.150 |

- A01 仅在 Mutagenicity Edge、PROTEINS 两项净胜 A15。保留相同保护后，对 A16 只在 PROTEINS 两项净胜，A02 对 A16 也能做到。PROTEINS 的这部分收益不能归给扩大方向集合。
- NCI1 两项中，A15 和 A16 三轮均值都超过 A01。即使默认主比较成立，仍然存在比七方向联合选择更强的机制对照。
- 在 Mutagenicity Node、Edge，将训练和部署同时改成十五方向，R0 比七方向分别高 0.145、0.110 pp。只改部署也有接近的效果。扩容证据集中在这两个划分，尚不足以确认七方向全局最优或十五方向应当普遍替换。

**类别风险边界勘误。** [PROTEINS Node 的原始比较表](PROTEINS_node/comparisons.csv)把 R0.A01 对 R0.A16 的 `class_risk` 记为 0。[方向表](PROTEINS_node/directions.csv)和[汇总表](PROTEINS_node/summary.csv)显示近单类从 40/120 增至 46/120，恰好增加 5 pp。按预注册的“至少 5 pp”本报告标为 ⚠。复验有一处相似的 [R1 对照](../archive/experiments/GraphCPF-v27-1f/reports/MECHANISMS.md)。这两处不涉及 A01−F01，原始封存表及收据均未改动。

## Q6　结构分半、更多分半与留一集成是否值得？

A18 与 A01 都用十次半源拟合，只改变切分方式。A21 复用分半，在五个留一估计器的平均收益上扣除半个标准差，同时改变估计器组合和惩罚。三次与五次的比较固定其余 G 参数，每源分别需六次与十次半源拟合。后两列为 R0.A01。

| 划分 | A01−A18 | A01−A21 | 3 次减 5 次 R0 / R1 / R2（pp） | 模拟不足 / 120 | 正常回退 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/ANALYSIS.md) | −0.234 / 3 | +0.068 / 8 | −0.018 / +0.055 / −0.103 | 0 | 0.00% |
| [Mutagenicity Edge](Mutagenicity_edge/ANALYSIS.md) | −0.193 / 7 | +0.091 / 7 | −0.018 / −0.078 / +0.116 | 0 | 0.83% |
| [NCI1 Node](NCI1_node/ANALYSIS.md) | +1.410 / 10 ✓ | −0.020 / 5 | −0.049 / −0.002 / +0.123 | 0 | 0.83% |
| [NCI1 Edge](NCI1_edge/ANALYSIS.md) | +1.746 / 9 ✓ | −0.032 / 6 | +0.002 / +0.088 / −0.002 | 0 | 0.00% |
| [PROTEINS Node](PROTEINS_node/ANALYSIS.md) | +1.873 / 7 ✓ | +0.101 / 4 | −0.212 / −0.380 / −0.424 | 0 | 1.67% |
| [PROTEINS Edge](PROTEINS_edge/ANALYSIS.md) | +1.083 / 5 | +0.084 / 1 | −0.060 / −0.072 / +0.068 | 0 | 0.83% |

**没有证据支持统一改成结构分半或留一集成。** NCI1 两项与 PROTEINS Node 的随机分半净胜结构分半，Mutagenicity 两项的结构分半主轮领先，到另两轮反转。A21 在 NCI1 略好但差距不到 0.10 pp。三次分半只有在 PROTEINS Node 三轮均低于五次。其余划分没有一致方向，不能断言五次是最低必要预算。六项模拟不足回退均为零，排除了主比较因大量缺失模拟而失真的解释。

## Q7　默认优势能否跨超参保留？

下表中“峰值”固定指 R0.G 的最高 ACC 代表键，名次在 17,496 个 G 格点中计算。匹配 F 一列仍比较同设置。S 的 A01 列固定默认决策设置，只换源配置。

| 划分 | G 达标占比 | 默认名次 | 峰值名次在 R1 / R2 | 匹配 F 后的主轮峰值差 | S 的 A01 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mutagenicity Node](Mutagenicity_node/grid_summary.csv) | 59.2193% | 6187 | 271 / 16 | +0.869 | 73.386 |
| [Mutagenicity Edge](Mutagenicity_edge/grid_summary.csv) | 51.6404% | 5395 | 10 / 1735 | +0.672 | 72.910 |
| [NCI1 Node](NCI1_node/grid_summary.csv) | 52.8864% | 1264 | 1549 / 433 | +0.791 | 72.947 |
| [NCI1 Edge](NCI1_edge/grid_summary.csv) | 23.8740% | 3127 | 16 / 90 | +0.656 | 71.211 |
| [PROTEINS Node](PROTEINS_node/grid_summary.csv) | 0.0057% | 2916 | 187 / 572 | +0.666 | 71.490 |
| [PROTEINS Edge](PROTEINS_edge/grid_summary.csv) | 0.0000% | 1980 | 43 / 1 | +0.123 | 73.244 |

Mutagenicity 两项和 NCI1 Node 的优势覆盖超过一半的 G 格点。NCI1 Edge 不到四分之一，默认也未达稳定要求。PROTEINS Node 只有一格稳定，Edge 没有。PROTEINS Edge 的 R0.G 最大配对增益可到 +3.340 pp，但对应的 G00243 仅有 69.755% ACC。最高 ACC 的 G14508 则只有 +0.123 pp 配对优势。两种榜单不能互换。

[查看两版八个分榜、稳定子集、峰值风险和参数](SEARCH_PEAKS.md) · [全部并列配置](search_peaks.csv) · [参数邻域](SEARCH.md)

## 从设计稿到下一次验证

1. **可以保留的结论**是相同条件下，源内模拟对部分划分提供了超出固定系数的决策信息。在 NCI1 Node，阈值和方向两个受控比较均获支持。下一次确认应固定主方法及计算预算，并保留固定系数、逐图平方和对角损失。
2. **PROTEINS 的准确率改善主要来自阈值移动。** 后续[单位向量投影复验](../archive/experiments/GraphCPF-v27-1f/reports/MECHANISMS.md)相对本版提高了两个划分的 BACC、两类召回和 AUROC，仍未满足另行预注册的四项退化缓解条件。Node 的近单类比例只降 3.33 pp，未达 5 pp。Edge 的 ACC 下降 0.277 pp，超过 0.20 pp 上限。
3. **已有反例否定 U 是逐任务收益下界。** 风险估计对未见域无偏、单一超参跨数据集最优、相对 V26、COAST 或 DisRFM-H 同协议显著领先，都缺少支持证据。验证这些主张需要未参与开发的独立域、同预算重建和预先锁定的比较。本文不以封后峰值选择部署配置。

## 证据索引

| 划分 | 12 方向 | 机制配对与删域范围 | 方向点差 | 风险诊断 | 保护逐项 | 局部搜索 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mutagenicity Node | [REPORT](Mutagenicity_node/REPORT.md) | [comparisons](Mutagenicity_node/comparisons.csv) | [paired_directions](Mutagenicity_node/paired_directions.csv) | [risk_summary](Mutagenicity_node/risk_summary.csv) | [protection](Mutagenicity_node/protection.csv) | [neighbours](Mutagenicity_node/neighbours.csv) |
| Mutagenicity Edge | [REPORT](Mutagenicity_edge/REPORT.md) | [comparisons](Mutagenicity_edge/comparisons.csv) | [paired_directions](Mutagenicity_edge/paired_directions.csv) | [risk_summary](Mutagenicity_edge/risk_summary.csv) | [protection](Mutagenicity_edge/protection.csv) | [neighbours](Mutagenicity_edge/neighbours.csv) |
| NCI1 Node | [REPORT](NCI1_node/REPORT.md) | [comparisons](NCI1_node/comparisons.csv) | [paired_directions](NCI1_node/paired_directions.csv) | [risk_summary](NCI1_node/risk_summary.csv) | [protection](NCI1_node/protection.csv) | [neighbours](NCI1_node/neighbours.csv) |
| NCI1 Edge | [REPORT](NCI1_edge/REPORT.md) | [comparisons](NCI1_edge/comparisons.csv) | [paired_directions](NCI1_edge/paired_directions.csv) | [risk_summary](NCI1_edge/risk_summary.csv) | [protection](NCI1_edge/protection.csv) | [neighbours](NCI1_edge/neighbours.csv) |
| PROTEINS Node | [REPORT](PROTEINS_node/REPORT.md) | [comparisons](PROTEINS_node/comparisons.csv) | [paired_directions](PROTEINS_node/paired_directions.csv) | [risk_summary](PROTEINS_node/risk_summary.csv) | [protection](PROTEINS_node/protection.csv) | [neighbours](PROTEINS_node/neighbours.csv) |
| PROTEINS Edge | [REPORT](PROTEINS_edge/REPORT.md) | [comparisons](PROTEINS_edge/comparisons.csv) | [paired_directions](PROTEINS_edge/paired_directions.csv) | [risk_summary](PROTEINS_edge/risk_summary.csv) | [protection](PROTEINS_edge/protection.csv) | [neighbours](PROTEINS_edge/neighbours.csv) |

[封存、复算和成本](EVIDENCE.md) · [设计及角色边界](IMPLEMENTATION_CHECKS.md) · [两版 72 方向对照](COMPARISON.md)
