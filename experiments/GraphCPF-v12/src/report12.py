"""Deterministic Markdown for a single verified-input scoring pass."""
from collections import defaultdict
import numpy as np

from stats12_exact import exact
from stats12 import BUCKET_KEYS, FITS, KEYS, METHODS, METRICS, PAIRS


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, (float, np.floating)):
        return f"{x:.6g}"
    if isinstance(x, (list, tuple)):
        return " / ".join(map(fmt, x))
    return str(x).replace("|", "∣")


def interval(row, reverse=False):
    if row["ci"] is None:
        return f"—（{row['valid_directions']} 向有效）"
    lo, hi = row["ci"]
    d = row["delta"]
    if reverse:
        d, lo, hi = -d, -hi, -lo
    return f"{fmt(d)} [{fmt(lo)}, {fmt(hi)}]"


def mean(values):
    good = [x for x in values if x is not None]
    return np.mean(good) if good else None


def summary(stats, key):
    r = stats[key]
    return f"{fmt(r['mean'])} ({r['n']}/{r['total']})"


class Document:
    def __init__(self):
        self.lines = []

    def text(self, content):
        self.lines.extend([content, ""])

    def header(self, columns):
        self.lines += ["", "| " + " | ".join(columns.split()) + " |",
                       "|" + "---|" * len(columns.split())]

    def row(self, *values):
        self.lines.append("| " + " | ".join(map(fmt, values)) + " |")


def comparison(doc, pairs, names):
    doc.header("比较 左/右ACC% 差及95%区间pp 方向胜/平/负 单元胜/平/负 AUC差pp 桶内AUC差pp")
    for name in names:
        a, b, c = [pairs[name][k] for k in METRICS[:3]]
        doc.row(name, [a["left"], a["right"]], interval(a), a["direction_wtl"], a["unit_wtl"],
                b["delta"], c["delta"])


def overview(doc, cfg, agg, epochs):
    macro = agg["strata"]["macro"]
    pairs = macro["pairs"]
    main = pairs["Full-Strong"]["ACC_pct"]
    wrong = pairs["Full-WrongAvg"]["ACC_pct"]
    q = agg["qualification"]
    rank = ("证据不完整" if None in q["hard_delta"] else
            "两项均改善" if q["ranking"] else "未同时改善")
    def conclusion(row):
        lo, hi = exact(row, "ci")
        return "下界为正" if lo > 0 else "观察到退化" if hi < 0 else "未观察到统计确定增益"

    doc.text(f"# GraphCPF V12 · {cfg['dataset']} · Edge Shift")
    if agg["synthetic"]:
        doc.text("**合成验收样例。所有数值仅验证程序，不能作为实验成绩或推进依据。**")
    doc.text("## 1. 一分钟读懂结果")
    doc.text(f"主输出 Full 相对同次 Strong 的宏 ACC 差为 {interval(main)} pp，{conclusion(main)}。"
             f"正确目标相对 WrongAvg 的宏差为 {interval(wrong)} pp，"
             f"{'退回使比较不可裁决' if agg['fallbacks'] else conclusion(wrong)}。"
             f"困难组全域和桶内 AUC 差依次为 {fmt(q['hard_delta'])} pp，{rank}。")
    doc.text("12 向 × 3 种子，K=0，允许整批目标无类别图传导。区间只反映固定划分上的训练种子波动。")
    comparison(doc, pairs, ["Full-"+k for k in
                            ("Strong", "WL_Fusion", "Ensemble", "Direct", "Descriptor_Fusion", "WrongAvg")])
    host = cfg["strong_host"]
    doc.text("\n## 2. 实验设置")
    doc.text(f"域 0–3 图数 {fmt([r['n'] for r in agg['domains']])}，无向边数中位数 "
             f"{fmt([r['median_edges'] for r in agg['domains']])}。节点离散类别 {fmt(cfg['node_categories'])}，"
             f"连续属性 {cfg['continuous']}，边属性 {fmt(cfg['edge_categories']) or '无'}。"
             f"每源全部图训练 {host['layers']} 层 {host['width']} 维 GINE，MeanMax 预训练 "
             f"{epochs if epochs is not None else 200} 轮，{host['head']} 读出与 LR。"
             "强源与困难方向来自历史开发，本轮重新训练。历史探索不计入配对。")
    doc.text("四块描述符按固定规则和源阈值产生 12 族 × 3 个规模系数的辅助答案，目标图可直接计算。"
             "Full 用两层 64 维 GINE、7 维图表示与源尺度 vS，DualScale 另拼 vT 并重新归一化。"
             "源状态齐备后独立适应，冻结供体后各自推理，锁定全部分数后评分才读目标真值。"
             "种子 0、1、2 各跑所有异域有向任务，36 单元 × 17 键 = 612 组预测。"
             "每单元 18 份指标，34 配对。WrongAvg 仅平均两个错域指标。")
    doc.text(f"盲摘要 `{agg['blind_sha256']}`")
    doc.text("## 3. 方向、分层和稳定性")
    doc.text(f"{cfg['reference']} E/H/S 按行内方向等权，只列跨协议点差。up 为小迁大，down 为大迁小。"
             "方向内种子等权，再等权平均各方向。纠正与破坏列为图次合计。")
    doc.header("层 Strong% Full% 差pp Direct% WrongAvg% E/H/S% Full−Hpp 纠正/破坏")
    for table in (agg["strata"], agg["groups"], agg["sensitivity"]):
        for name, layer in table.items():
            m = layer["methods"]
            f = m["Full"]
            doc.row(name, m["Strong"]["ACC_pct"], f["ACC_pct"], layer["primary_delta"],
                    m["Direct"]["ACC_pct"], m["WrongAvg"]["ACC_pct"],
                    [layer["public"]["DisRFM-"+k] for k in "EHS"], f["minus_public"]["DisRFM-H"],
                    [f["counts"][k] for k in ("fixed", "broken")])
    influence = main["influence"]
    doc.text(f"\n主差最低方向 {influence['worst']}（{fmt(influence['worst_delta'])} pp），"
             f"最高方向 {influence['best']}（{fmt(influence['best_delta'])} pp），"
             f"去最高后 {fmt(influence['without_best'])} pp。")
    doc.header("方法 ACC% AUC% 桶内AUC% 原分数MSE 相对Strong差及区间 四指标有效方向数")
    for k in METHODS:
        v = macro["methods"][k]
        doc.row(k, *(v[m] for m in METRICS), "基准" if k == "Strong" else interval(pairs[k+"-Strong"]["ACC_pct"]),
                [v["valid_directions"][m] for m in METRICS])
    doc.text("\n分数 ≥ 0.5 判正，原分数不截断。AUC 精确同分给半分，纯平移用平移前排序键。"
             "同桶 AUC 按正负对数加权。无正负对记 —，不完整方向不作全层裁决。"
             "每源独立有放回抽 3 个种子，同源所有方向与方法绑定，重复 2000 次，线性取 2.5% 和 97.5% 分位。"
             "ACC 和两项 AUC 的差值与区间按计数精确计算，表格只显示近似值。"
             "胜平负容差为 10⁻¹²，资格判据直接比较分数值。"
             "分层详见 results_aggregate.json，单元详见 results_units.json。")


def blind_tables(doc, blind, agg):
    doc.text("## 4. 封存前的证据")
    doc.header("源 题/族 有效秩 投影/岭覆盖 置换中位/P95/上尾 最大族/占比 删除该族降幅 退回原因")
    for s, bank in blind["sources"].items():
        perm = bank["permutation"] or {}
        largest = min((g for g, v in bank["shares"].items() if v is not None and v == bank["max_share"]), key=int, default=None)
        doc.row(s, [bank["M"], bank["n_families"]], bank["effective_rank"], [bank["R_span"], bank["R_S"]],
                [perm.get(k) for k in ("median", "p95", "upper_tail")], [largest, bank["max_share"]],
                bank["drop_R_S"].get(largest), bank.get("reason") or "无")
    counts = agg["holdout_counts"]
    doc.text(f"\n留出两族齐全 {counts['2']} 单元，仅一族 {counts['1']}，不可评 {counts['0']}。"
             "先在族内等列，再对有效族等权。括号为有效单元或方向数 / 总数。损失降幅为初值减末值。")
    doc.header("方向 单类题 训练损失降幅 11/12族列数 零/直接/常数/完整MSE 完整Pearson/Spearman/同号率 两族对零/直接降幅")
    for name, r in [*blind["summary"]["by_direction"].items(), ("宏", blind["summary"]["macro"])]:
        doc.row(name, summary(r, "target_single_class"), summary(r, "loss_drop"),
                [r[k]["mean"] for k in ("family11", "family12")],
                [summary(r, k+".mse") for k in ("zero", "direct", "bias", "full")],
                [summary(r, "full."+k) for k in ("pearson", "spearman", "sign_rate")],
                [summary(r, "both."+k) for k in ("gain_zero", "gain_direct")])
    doc.text("\n### 题库与辅助分类器")
    doc.text("每格依次列阳性率、ACC%、AUC%、MSE、残差均值和标准差。源为训练集表现，跨种子等权。"
             "目标跨种子和目标等权，AUC 单类无定义，括号列有效次数。")
    doc.header("源 族 b 去留 源表现 目标表现")
    for s, bank in blind["sources"].items():
        data = defaultdict(list)
        for uid, unit in blind["units"].items():
            if uid.split("->")[0][1:] != s:
                continue
            for side in ("source_aux", "target_aux"):
                for entry in unit[side]:
                    data[side, entry["family"], entry["b"]].append(entry)
        for col in bank["columns"]:
            f, size = col["family"], col["b"]
            cells = []
            for side in ("source_aux", "target_aux"):
                items = data[side, f, size]
                if not items:
                    cells.append(None)
                    continue
                vals = [mean([x[k] for x in items]) for k in
                        ("positive_rate", "ACC_pct", "AUC_pct", "raw_MSE", "residual_mean", "residual_std")]
                copies = 3 if side == "source_aux" else 1
                valid = sum(x["AUC_pct"] is not None for x in items)
                cells.append(f"{fmt(vals)} ({valid//copies}/{len(items)//copies})")
            doc.row(s, f, size, col["reason"] or "保留", *cells)
    doc.text("\n### 调整过程与恒等式")
    doc.text("各单元以方向#种子标识。各步按升序，收缩因子按奇异值降序。留族训练与主拟合分开。"
             "逐项诊断见 diagnostic_summary.json 的 blind 分区。")
    doc.header("单元 方案 步 损失 α/β末值 边界命中 最小安全分母 杠杆均/P90/最大 收缩因子 最大求解残差")
    for uid, unit in blind["units"].items():
        d, h = unit["transfer"], unit["holdout"]
        if d["fallback"] or h["reason"]:
            doc.row(uid, "限制", d["fallback"] or "正常", h["reason"] or "两族完整", *([None]*6))
        for key in (*FITS, "留族"):
            arm = h.get("diag") if key == "留族" else d["arms"].get(key)
            if not arm:
                continue
            reg = arm.get("regression", {})
            curve = arm["checkpoints"]
            steps = sorted(curve, key=int)
            final = curve[steps[-1]]
            doc.row(uid, key, steps, [curve[i]["loss"] for i in steps], [final["alpha"], final["beta"]],
                    arm["boundary_hits"], arm["min_margin"], [reg.get(k) for k in ("d_mean", "d_p90", "d_max")],
                    reg.get("shrinkage"), arm["max_residual"])
    doc.text("\n越界率顺序为 " + "、".join(KEYS) + "。留族行只报告训练诊断，不作主任务部署。")
    doc.header("单元 各项核查最大绝对误差 按17键顺序越界率")
    for uid, unit in blind["units"].items():
        checks = unit["transfer"]["checks"]
        doc.row(uid, "，".join(f"{k}={fmt(checks[k])}" for k in sorted(checks)) or "退回",
                [unit["ranges"][k]["outside"] for k in KEYS])


def post_tables(doc, post, agg):
    doc.text("\n## 5. 封存后真实误差核查")
    doc.text("Pearson / Spearman 逐单元计算后平均。括号列有效分母。零方差、样本不足、零权重或无非零配对记 —。"
             "控制项为常数、Strong 分数和 log(1+边数)。相关不识别因果。")
    doc.header("方向 源与目标关系 加权同号率/平均有效列 u与残差 Δ与残差 r与残差 控制后Pearson 反号族")
    rows = [*post["summary"]["by_direction"].items(), ("宏", post["summary"]["macro"])]
    for name, v in rows:
        rev = sorted({int(c["family"]) for uid, r in post["units"].items()
                      if name == "宏" or uid.startswith(name+"#") for c in r["tasks"]["opposite"]})
        def correlations(k):
            return [summary(v, k+"."+m) for m in ("pearson", "spearman")]
        doc.row(name, correlations("task"), [summary(v, "task.weighted_sign"), v["task.sign_n"]["mean"]],
                correlations("u"), correlations("delta"), correlations("r"), summary(v, "partial"), rev or "无")
    doc.text("\n反号列按绝对权重降序。每项为族号、规模系数、权重、源相关与目标误差相关，"
             "全表见 posthoc.units 内 tasks.opposite。")
    doc.header("单元 反号数 权重最高的反号项 权重与误差相关同号率/有效数")
    for uid, item in post["units"].items():
        t = item["tasks"]
        opp = t["opposite"]
        doc.row(uid, len(opp), [opp[0][k] for k in ("family", "b", "weight", "rhoS", "rhoT")] if opp else "无",
                [t["weight"]["sign_rate"], t["weight"]["sign_n"]])
    doc.header("方向 分组 平均图数 平均残差 平均修正 判正率 FP/FN 纠正/破坏/净数 净率")
    for name, v in rows:
        for g in ("u1", "u4", "r1", "r4", "threshold1", "threshold2"):
            doc.row(name, {"threshold1": "近阈值", "threshold2": "其余"}.get(g, g),
                    *[summary(v, g+"."+k) for k in ("n", "e", "delta", "positive_rate")],
                    [v[g+"."+k]["mean"] for k in ("fp", "fn")],
                    [v[g+"."+k]["mean"] for k in ("fixed", "broken", "net")], summary(v, g+".net_rate"))
    doc.text("\n1、4 表示按 u 或 r 升序的最低与最高四分位，同值按图号。常量分组不解释趋势。"
             "近阈值指 Strong 与 0.5 距离不超过 0.1。")
    doc.header("调整器 残差均值 c 整体对齐 常数代价 逐图对齐 逐图代价 逐图净收益 总MSE降幅 直接差 恒等式最大误差")
    for k in FITS:
        vals = [r["mse"][k] for r in post["units"].values()]
        doc.row(k, *[np.mean([v[m] for v in vals]) for m in
                     ("e", "c", "bias_align", "bias_cost", "graph_align", "graph_cost", "graph_gain",
                      "total", "direct")], max(v["error"] for v in vals))
    mech = agg["mechanism"]
    doc.text(f"\n源岭覆盖超过置换 P95 的源数 {mech['coverage_above_p95']}/{mech['coverage_tested']}。"
             f"两族留出、任务关系与逐图收益{'方向一致' if mech['consistent'] else '尚不能认定方向一致'}。"
             f"非正项 {fmt(mech['conflict']) or '无'}，缺失项 {fmt(mech['missing']) or '无'}。")
    doc.header("诊断 宏均值 方向中位数 正向/负向/缺失 有效单元")
    for k, r in mech["measures"].items():
        doc.row(k, r["mean"], r["median"], [r.get("positive", 0), r.get("negative", 0), 12-r["n"]],
                r["valid_units"])


def size_tables(doc, units, agg, blind):
    doc.text("\n## 6. 是否只改变了判正率")
    doc.text("每向三种子等权。桶按边数升序，图号破平。纠正、破坏、FP 与 FN 为种子均数。"
             "单类桶无 AUC，贡献零对。")
    doc.header("方向 桶 图数/对数 边数范围 方法 真实/预测阳性率 ACC%/AUC% 纠正/破坏 FP/FN")
    for name in agg["strata"]["macro"]["directions"]:
        subset = [r for r in units if r["direction"] == name]
        for j, label in enumerate(("小", "中", "大")):
            for k in BUCKET_KEYS:
                rows = [u["buckets"][k][j] for u in subset]
                first = rows[0]
                def means(*fields):
                    return [mean([r.get(f) for r in rows]) for f in fields]
                doc.row(name, label, [first["n"], first["auc"]["pairs"]], first["edges"], k,
                        means("truth_rate", "positive_rate"),
                        [*means("ACC_pct"), mean([r["auc"]["pct"] for r in rows])],
                        means("fixed", "broken"), means("fp", "fn"))
    doc.header("方向/组 方法 ACC% 全域AUC% 桶内AUC% 相对Strong三项差pp")
    for name, layer in [*agg["strata"].items(), *agg["groups"].items()]:
        for k in BUCKET_KEYS:
            doc.row(name, k, *(layer["methods"][k][m] for m in METRICS[:3]),
                    "基准" if k == "Strong" else [layer["pairs"][k+"-Strong"][m]["delta"] for m in METRICS[:3]])
    doc.header("组 对照 指标 有符号均差pp 最差方向 差pp")
    for name, layer in agg["groups"].items():
        for key in ("Full-Strong", "Full-DualScale"):
            for m in METRICS[:3]:
                pair = layer["pairs"][key][m]
                reverse = key == "Full-DualScale"
                worst = "best" if reverse else "worst"
                def signed(x):
                    return -x if reverse and x is not None else x
                doc.row(name, "DualScale-Full" if reverse else key, m, signed(pair["delta"]),
                        pair.get(worst), signed(pair.get(worst+"_delta")))
    doc.header("方向 vS饱和率 原vS/vT标准差 Full归一vS Dual归一vS/vT Full全域/桶内AUC% DualScale−Full的ACC/全域/桶内差及区间pp")
    for name, layer in [*agg["strata"].items(), *agg["groups"].items()]:
        values = blind["summary"]["by_direction"]
        def avg(k):
            return mean([values[d][k]["mean"] for d in layer["directions"]])
        doc.row(name, avg("saturation"), [avg("vS"), avg("vT")], avg("Full_vS"),
                [avg("DualScale_vS"), avg("DualScale_vT")],
                [layer["methods"]["Full"][k] for k in METRICS[1:3]],
                [interval(layer["pairs"]["Full-DualScale"][m], True) for m in METRICS[:3]])


def controls(doc, units, agg):
    doc.text("\n## 7. 组件与单集资格")
    pairs = agg["strata"]["macro"]["pairs"]
    comparison(doc, pairs, [f"{a}-{b}" for a, b in PAIRS])
    doc.text("\n错域供体按域号升序。规模差为供体减待测域，含图数和边数中位数。"
             "正确域包含本图回代，SelfExcluded 只去除线性响应的直接自贡献。")
    doc.header("单元 错域 供体 图数/边数中位 规模差 ACC% AUC% 桶内AUC% MSE 纠正/破坏 退回")
    for row in units:
        for key, donor in row["donors"].items():
            v = row["methods"][key]
            doc.row(row["id"], key, donor["domain"], [donor["n"], donor["median_edges"]],
                    [donor["n_diff"], donor["median_diff"]], *(v[k] for k in METRICS),
                    [v["fixed"], v["broken"]], donor["fallback"] or "无")
    costs = agg["costs"]
    doc.header("源 Strong 辅助 集成新增 静态LR 目标GNN 其中留族 FrozenFeature")
    for s, c in [*costs["by_source"].items(), ("合计", costs["total"])]:
        doc.row(s, *(c[k] for k in ("strong", "aux", "ensemble", "static_lr", "target_gnn",
                                    "holdout", "frozen_scalar")))
    doc.text(f"\nFull 从零共需 {costs['full_from_scratch']} 个 GNN，已有源底座时每个有效新增目标需 1 个调整器。"
             f"源网络跨目标额外复用 {costs['extra_source_reuses']} 次，静态头跨种子与目标额外复用 "
             f"{costs['extra_static_reuses']} 次，Strong 在集成内共享。错域、拆分和去自贡献不新增训练。"
             "实测成本和独立复算状态另附。")
    q = agg["qualification"]
    doc.header("条款 结果")
    for k, label in [("positive", "主差为正"), ("gain", "主差至少 1 pp 且下界为正"),
                     ("baselines", "超过 WL_Fusion 与 Ensemble"), ("concentration", "触发集中性止损"),
                     ("direct", "超过 Direct"), ("descriptor", "超过 Descriptor_Fusion"),
                     ("wrong", "超过 WrongAvg 且下界为正"), ("ranking", "困难组两项排序均改善"),
                     ("complete", "判据证据完整")]:
        doc.row(label, "是" if q[k] else "否")
    doc.text(f"\n退回影响 {len(agg['fallbacks'])} 单元。缺失项 {fmt(q['missing']) or '无'}。"
             "所有判据按未舍入值判断。未通过对照不能证明等效。开发验证未校正多重比较。")


def render(cfg, units, agg, diag, epochs):
    doc = Document()
    overview(doc, cfg, agg, epochs)
    blind_tables(doc, diag["blind"], agg)
    post_tables(doc, diag["posthoc"], agg)
    size_tables(doc, units, agg, diag["blind"])
    controls(doc, units, agg)
    return "\n".join(doc.lines)
