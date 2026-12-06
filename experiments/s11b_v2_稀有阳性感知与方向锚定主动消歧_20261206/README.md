# S11B-v2 稀有阳性感知与方向锚定主动消歧（方向 B P1 统一突破验证）

S11B-v2 在 Mutagenicity Track B 的 30 个单元和 `ogbg-molhiv` 的 4 个单元（含 `H3 Q5`）上，在不增加任何目标标签预算（$K \in \{5, 10, 20, 30, 50\}$）且严格保持双阶段零泄漏封存的前提下，通过三项正交机制升级检验统一主动消歧方法（`ad_v2_unified` / `ad_v2_dir_anchored`）：

1. **`divdis_v2` 自适应退火同规模分歧假设集**：将 PCA-64 源岭基准头 $w_0$ 纳入初始正交排斥集，沿 $\eta \in \{0.5, 0.2, 0.08, 0.03, 0.01\}$ 回溯接受满足源验证容差且同规模相关度 $< 0.98$ 的最大步长；保留全部 10 个候选头的源端原生校准对数几率（裁剪至 $[-12, 12]$），并对 $A$ 上对数几率相关度 $> 0.995$ 的等价类做均匀去重加权。
2. **`ad_v2_query` 稀有阳性感知主动查询**：在概率空间联合优化委员会预测熵与 Jensen–Shannon 互信息 $U_{\text{v2}}(g) = H(\bar{p}(g)) + \mathrm{JSD}(g)$，筛选高价值候选池后在标准化 PCA-64 流形上执行确定性最远点初始化的 $U_{\text{v2}}$-加权 $K$-Means，并以质心距离折衷选出互异合法样本。
3. **方向感知宽范围源锚定与折外统一消歧更新器**：按无标签规模中位数差 $\Delta_{\text{size}} = \operatorname{median}_A(|V|) - \operatorname{median}_S(|V|)$ 自动门控源锚点（扩图锚定 S11A `size_weighted_wl/1|S`，缩图锚定 `plain_source_ridge`），配合少数类样本数分级护栏、KL 受控平滑源重加权与严格 3 折分层折外动态头单纯形集成（`ad_v2_unified`）。

## 安全边界与运行命令

- 全程继承进程隔离事务型 `OracleClient` + `LabelFile`（2 字节 `os.pread` 点读）、`0600` 排他持久化审计日志 `oracle_receipts.jsonl`、全局跨切分 `H`/`S`/`cal` 否决白名单、阶段一盲封存（`BLIND FREEZE <sha256>`）与阶段二外部 `--blind-sha256` 独立复核（`INDEPENDENT VERIFY {...}`）。
- 启动前由 `s11b_v2_preflight.py` 核验 `configs/plan.json`、S10a 盲清单与 S11A 盲清单全部绑定代码摘要。

```bash
bash run.sh all --jobs 4
bash run.sh all --jobs 4 --blind-sha256 <原始摘要>
bash run.sh verify --jobs 4 --blind-sha256 <原始摘要>
```
