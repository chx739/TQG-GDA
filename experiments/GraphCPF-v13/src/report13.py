"""Deterministic single-dataset report. No deployment times in scored files."""
from stats13 import METRICS


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return " / ".join(map(fmt, x))
    if isinstance(x, int):
        return str(x)
    value = f"{x:.6f}"
    return "0.000000" if value == "-0.000000" else value


def render(agg, summary):
    name = agg["dataset"]
    delta = agg["tracks"]["U"]["strata"]["macro"]["pairs"]["Full-E4"]["ACC_pct"]["delta"]
    result = "高于" if delta > 0 else "低于" if delta < 0 else "等于"
    stage = "合成验收，历史锚点为模拟值" if agg["synthetic"] else "正式评分，E1 和 AnswerDirect 已核对历史逐单元 ACC 和双 AUC"
    lines = [f"# GraphCPF V13 · {name} · Edge Shift", "",
             f"{stage}。只运行统一骨干 U 轨，域图数为 {fmt(agg['domain_counts'])}。K=0，36 单元，2,520 组分数。",
             "", f"盲摘要 `{agg['blind_sha256']}`", "",
             f"U 轨 Full 的宏 ACC {result} E4，差值为 {fmt(delta)} pp。完整研发结论须联合两主集按序判断。",
             "", "各方向三种子等权，再按方向等权。区间只反映固定域上的种子波动。损失越低越好。"
             "公开表仅列点差。缺组、单类或桶内无有效对记为 —，不剔除缺失单元。"
             "逐单元有效对数与截断比例见 results_units.json。每轨 142 配对、19 层、五指标和敏感性见 results_aggregate.json。"]
    def row(*cells):
        lines.append("| " + " | ".join(map(fmt, cells)) + " |")

    def table(headers):
        lines.append("")
        row(*headers.split())
        row(*(["---"]*len(headers.split())))

    for tr in "U":
        track = agg["tracks"][tr]
        diag = summary["tracks"][tr]
        strata = track["strata"]
        pairs = strata["macro"]["pairs"]
        lines.extend(["", f"## {tr} 轨性能与机制", "",
                      f"正式适应退回单元 {fmt(track['fallbacks']) or '无'}。搜索退回源 {fmt(track['search_fallbacks']) or '无'}。"])
        table("比较 左/右ACC ΔACC 95%区间 方向W/T/L 单元W/T/L ΔAUC Δ桶内AUC ΔNLL ΔBrier")
        for key, metrics in pairs.items():
            a, b = key.split("-")
            if not (a == "Full" and not b.startswith(("G", "H")) or a == "Tuned" or
                    key in ("E4Answer-AnswerDirect", "DomainPassive-Single", "BiasOnly-E4", "Centered-E4")):
                continue
            acc = metrics["ACC_pct"]
            row(key, [acc["left"], acc["right"]], acc["delta"], acc["ci"], acc["direction_wtl"],
                acc["unit_wtl"], *(metrics[m]["delta"] for m in METRICS[1:]))
        lines.extend(["", f"### 方向及分组 · {agg['reference']}", ""])
        keys = "E4 Full Single DomainPassive WrongAvg E36 Tuned".split()
        table("方向 E4 Full Single DomainPassive WrongAvg E36 Tuned H Full−H 修好/破坏")
        for label, tab in {**strata, **track["groups"]}.items():
            if not tab["directions"]:
                row(label, *(["—"]*10))
                continue
            full = tab["methods"]["Full"]
            row(label, *(tab["methods"][k]["ACC_pct"] for k in keys), tab["public"]["DisRFM-H"],
                full["minus_public"]["DisRFM-H"], [full["counts"][f] for f in ("fixed", "broken")])
        infl = pairs["Full-E4"]["ACC_pct"]["influence"]
        lines.extend(["", f"Full−E4 的逐种子 ΔACC 为 {fmt(infl['seed'])}。去一源为 {fmt(infl['drop_source'])}，"
                      f"去一种子为 {fmt(infl['drop_seed'])}。删最佳 {infl['best']} 后为 {fmt(infl['without_best'])}，"
                      f"最差方向 {infl['worst']} 为 {fmt(infl['worst_delta'])}。", "",
                      "### 事后诊断上界", "", "只对固定网格按 ACC 回看，含多重选择偏差。"])
        table("层级 ACC 相邻增量")
        for k, entry in diag["oracle"].items():
            row(k, entry["ACC_pct"], entry["increment"])
        lines.extend(["", "### 分桶及响应诊断", "",
                      "各桶计数累计三种子图次，率与损失按种子平均。近阈值组使用 E4 与 0.5 的距离不超过 0.1。"])
        table("方向 桶 Full图次 正类率 预测正率 FP FN 修好 破坏 ACC AUC 桶内AUC NLL")
        for label, d in diag["directions"].items():
            for bucket, entries in d["buckets"].items():
                x = entries["Full"]
                row(label, bucket, *(x[k] for k in ("n", "truth_rate", "positive_rate", "fp", "fn",
                                                   "fixed", "broken", *METRICS[:4])))
        top = diag["topology"]["all"]
        lines.extend(["", f"全覆盖图数 {top['fully_covered']}，R、D 拓扑平方余弦均值为 "
                      f"{fmt([top['cos2_'+op]['mean'] for op in 'RD'])}。ρ 超界方向为 {fmt(diag['outside']) or '无'}。",
                      "", "下表收益按 E4 减 Full 的逐图 BCE 计算。源内查询参与训练，外层留出参与选参。"
                      "系数与纠错收益、符号命中、饱和、供体替换和有效秩详见 diagnostic_summary.json。"])
        table("方向 BCE收益 R曲率 D曲率 R/D余弦 R/D饱和 Wrong1/2翻转")
        for label, d in diag["directions"].items():
            ds = [diag["domains"][label+"#"+str(i)] for i in range(3)]
            row(label, d["gains"]["joint"]["mean"], *(d["response"][op]["curvature"]["mean"] for op in "RD"),
                d["operators"]["cos_R_D"]["cosine"]["mean"],
                list(sum(r["coefficients"]["Full"]["saturated"] for r in ds)/3),
                [sum(r["changes"][w]["flip"] for r in ds)/3 for w in ("Wrong1", "Wrong2")])
        lines.extend(["", "### 源内选择与 22 格响应", "",
                      "六份验证按种子 0、1、2 各自低端、高端排列。H09 即 Full。目标列仅供诊断。"])
        table("源 锁定 候选 六份验证ACC 验证ACC 验证NLL 验证AUC 目标ACC 目标NLL 目标AUC")
        for s, search in track["search"].items():
            for k, test in sorted(search["target"].items()):
                valid = search["means"].get(k, {})
                fields = ("ACC_pct", "NLL", "AUC_pct")
                row(s, search["selected"], k, [r["ACC_pct"] for r in search["metrics"].get(k, [])] or None,
                    *(valid.get(m) for m in fields), *(test[m] for m in fields))
    return "\n".join(lines)+"\n"
