"""Pure deterministic GraphCPF-v10 score/verify entry point."""

import json
import math

from stats10 import CONTROLS, METRICS, aggregate, decide, score_units, strata
from stats10_diag import PROBES, diagnostics


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def references(ds, history, arms):
    pinned = ds["history_score_only"]
    key = pinned["key"]
    hist = history["arms"][key]["acc"]["means"]
    if history["dataset"] != ds["dataset"] or hist["macro"] != pinned["macro_acc_pct"]:
        raise ValueError("wrong historical reference")
    groups = strata(ds["domain_prefix"])
    directions = list(groups)[7:]
    result = {}
    for name, scores in [*ds["public_acc_pct"].items(), (key, hist)]:
        if name != key and set(scores) != set(directions):
            raise ValueError("wrong reference directions")
        acc = {
            scope: math.fsum(scores[directions[i]] for i in ix) / len(ix) for scope, ix in groups.items()
        }
        if name == key and abs(acc["macro"] - hist["macro"]) > 1e-12:
            raise ValueError("historical macro mismatch")
        result[name] = dict(
            acc=acc,
            full_minus_pp={
                scope: arms["Full"]["ACC"][scope]["mean"] - value for scope, value in acc.items()
            },
        )
    return result


FACTORS = dict(
    target_weight="目标基础 CE 权重",
    rank="任务模块宽度",
    target_epochs="目标继续轮数",
    classifier_lr="分类学习率",
    mask_fraction="训练遮蔽率",
)


def curves(plan, arms, pairs):
    defaults = dict(
        target_weight=plan["classification"]["dual_ce"][1],
        rank=plan["model"]["adapter"]["rank"],
        target_epochs=plan["epochs"]["continuation"],
        classifier_lr=plan["optimizer"]["lr"],
        mask_fraction=plan["masking"]["fraction"],
    )
    grid = {k: {v: {"Full": "Full", "TargetOnly": "TargetOnly"}} for k, v in defaults.items()}
    grid["target_weight"].update({0: {"Full": "PostTransfer"}, 1: {"Full": "TargetOnly"}})
    for name, spec in plan["search"]["variants"].items():
        grid[spec["parameter"]].setdefault(spec["value"], {})[spec["base"]] = name

    def acc(a):
        return arms[a]["ACC"]["macro"]["mean"]

    def delta(a, b):
        pair = pairs.get(f"{a}-{b}")
        return pair["ACC"]["macro"]["mean"] if pair else acc(a) - acc(b)

    result = {}
    for factor, points in grid.items():
        result[factor] = []
        for value, point in sorted(points.items()):
            f = point["Full"]
            t = point.get("TargetOnly", "TargetOnly")
            result[factor].append(
                dict(
                    value=value,
                    default=value == defaults[factor],
                    full=f,
                    target_only=t,
                    full_acc=acc(f),
                    target_acc=acc(t),
                    full_delta_pp=delta(f, "Full"),
                    target_delta_pp=delta(t, "TargetOnly"),
                    gap_pp=delta(f, t),
                )
            )
    return result


def render(plan, ds, rows, labels, history):
    names = plan["core"] + plan["diagnostic_outputs"] + sorted(plan["search"]["variants"])
    units, errors, sizes = score_units(ds, rows, labels, names)
    arms, pairs = aggregate(plan, ds, units, names)
    summary = dict(
        dataset=ds["dataset"],
        domain_counts=sizes,
        arms=arms,
        pairs=pairs,
        decision=decide(pairs, plan),
        references=references(ds, history, arms),
        search=curves(plan, arms, pairs),
        statistics=plan["statistics"],
        diagnostics=diagnostics(sorted(rows, key=lambda r: r["unit"]), names),
    )
    return {
        "results_units.json": encode(dict(dataset=ds["dataset"], units=units)),
        "results_aggregate.json": encode(summary),
        "errors.json": encode(dict(dataset=ds["dataset"], units=errors)),
        "REPORT.md": report(plan, ds, summary, errors).encode(),
    }


def fmt(x, digits=4):
    if x is None:
        return "—"
    value = f"{x:.{digits}f}"
    return value.lstrip("-") if float(value) == 0 else value


def seq(values, digits=4):
    return " / ".join(fmt(x, digits) for x in values)


def counts(values):
    return "/".join(map(str, values))


def estimate(score, metric):
    if score["ci"] is None:
        return "— (0)"
    n = 6 if metric == "NLL" else 4
    lo, hi = score["ci"]
    return f'{fmt(score["mean"], n)} [{fmt(lo, n)}, {fmt(hi, n)}]'


def explanation(arm, variants):
    if arm in variants:
        p = variants[arm]
        return f'{p["base"]} · {FACTORS[p["parameter"]]} {p["value"]}'
    if arm in PROBES:
        return (
            "仅线性头 · "
            + dict(
                zip(
                    PROBES,
                    (
                        "初始化",
                        "源25",
                        "源50",
                        "源100",
                        "源200",
                        "目标25",
                        "目标50",
                        "目标100",
                        "额外源100",
                    ),
                )
            )[arm]
        )
    return dict(
        Supervised="从零训练全网",
        Finetune="从目标基础微调整网",
        SourceOnly="源基础模块和头",
        TargetOnly="对齐目标分支模块和头",
        DualSource="两套源基础共享模块和头",
        NoAlign="双分支共享模块和头，取消对齐",
        Full="双分支共享模块和头",
        PostTransfer="复用 SourceOnly 模块和头，无更新",
        TargetNative="原生目标分支模块和头",
    )[arm]


def report(plan, ds, data, errors):
    lines = []
    add = lines.append

    def row(*cells):
        add("| " + " | ".join(map(str, cells)) + " |")

    def table(*cells):
        add("")
        row(*cells)
        row(*(["---"] * len(cells)))

    arms, pairs, dec = data["arms"], data["pairs"], data["decision"]
    refs, diag = data["references"], data["diagnostics"]
    hist = ds["history_score_only"]["key"]
    variants = plan["search"]["variants"]

    def acc(arm, scope="macro"):
        return fmt(arms[arm]["ACC"][scope]["mean"])

    def diff(control, scope="macro"):
        return fmt(pairs["Full-" + control]["ACC"][scope]["mean"])

    add(f'# GraphCPF-v10 · {ds["dataset"]} · Edge Shift')
    add("\n## 1. 实验怎么做")
    if data["domain_counts"] != ds["domain_counts"]:
        add("\n**缩小规模夹具，仅核验流程，不用于科学结论。**")
    add(
        f'\n按边规模从大到小划分四域，图数 {counts(data["domain_counts"])}。'
        "12 方向 × 3 种子 × 38 组输出。K=0，仅源图提供分类监督，目标图仅无标签参与适配。"
        "三层 128 维 GIN，邻居求和，末层 Mean，无边属性。"
        f'节点离散输入 {min(ds["node_categories"])}–{max(ds["node_categories"])}'
        + ("，连续量按源标准化。" if ds["continuous"] != "none" else "。")
    )
    add(
        f'\n[方案 v{plan["design_version"]}](../../docs/EXPERIMENT_DESIGN.md) · '
        "[快照与盲封存清单](blind_manifest.json) · "
        f'配置 SHA-256 `{ds["pins"]["experiments/GraphCPF-v10/configs/plan.json"]}`'
    )
    add("\n## 2. 最重要的两个问题")
    add("\n正差表示 Full 更高。用未舍入宏 ACC 判断，须同时满足差≥0.50 pp、下界>0、方向胜≥7、正种子≥2。")
    table(
        "问题与对照",
        "Full ACC %",
        "对照 ACC %",
        "差 pp [95% CI]",
        "方向胜/平/负",
        "正种子数",
        "判定及未达条件",
    )
    for q, other, title in zip(("Q1", "Q2"), CONTROLS, ("源分支是否有用", "目标输入是否有用")):
        score = pairs["Full-" + other]["ACC"]["macro"]
        test = dec[q]
        status = "仅描述，Q1 未过 · " if q == "Q2" and dec["Q2_descriptive_only"] else ""
        row(
            f"{q} {title} · {other}",
            acc("Full"),
            acc(other),
            estimate(score, "ACC"),
            counts(score["directions"]),
            test["positive_seeds"],
            status
            + ("四项数值均满足，不作裁决" if status and test["meets"] else test["verdict"])
            + "".join(" · 未满足 " + k for k in test["failed"]),
        )
    add(
        "\n"
        + (
            "本集支持双基础机制。"
            if dec["supports"]
            else "本集未满足双基础机制推进条件，不能认定方法等价。"
        )
    )
    add(
        "\nFull 相对各对照的宏点差（pp）为 "
        + "，".join(f"{a} {diff(a)}" for a in ("TargetNative", "Finetune", "Supervised"))
        + f'，历史 {hist} {fmt(refs[hist]["full_minus_pp"]["macro"])}，'
        f'**DisRFM-H {fmt(refs["DisRFM-H"]["full_minus_pp"]["macro"])}**。'
        "负值表示性能落后，即使机制过线也不能据此宣称整体优势。单集不能决定跨集推进。"
    )
    add("\n## 3. 方法成绩与完整差值")
    for exploratory in (False, True):
        add("\n### " + ("探索方法" if exploratory else "默认方法与探针"))
        table(
            "方法", "分类时更新什么", "ACC %", "AUC %", "有效方向", "NLL nat", "升规模 ACC", "降规模 ACC"
        )
        for a, metrics in arms.items():
            if (a in variants) == exploratory:
                auc = metrics["AUC"]["macro"]
                row(
                    a,
                    explanation(a, variants),
                    acc(a),
                    fmt(auc["mean"]),
                    auc["valid"],
                    fmt(metrics["NLL"]["macro"]["mean"], 6),
                    acc(a, "up"),
                    acc(a, "down"),
                )
    add(
        "\n差均为左减右。ACC、AUC 用 pp，NLL 用 nat，NLL 降低为胜。胜平负按 ACC、AUC、NLL 顺序列出，每项先方向后单元。"
    )
    for exploratory in (False, True):
        add(
            "\n### "
            + ("H · 29 项探索比较，未校正多重比较" if exploratory else "P 与 Q1–Q5 · 16 项固定比较")
        )
        table(
            "账",
            "左项 − 右项",
            "ΔACC [95% CI]",
            "ΔAUC [95% CI]",
            "ΔNLL [95% CI]",
            "三个种子 ΔACC",
            "方向与单元胜平负",
        )
        for p in pairs.values():
            if (p["group"] == "H") == exploratory:
                scores = [p[m]["macro"] for m in METRICS]
                row(
                    p["group"],
                    p["left"] + " − " + p["right"],
                    *(estimate(p[m]["macro"], m) for m in METRICS),
                    seq(scores[0]["seeds"]),
                    "<br>".join(counts(v["directions"]) + " · " + counts(v["units"]) for v in scores),
                )

    add("\n## 4. 具体在哪些方向有效")
    add("\nACC %，升规模表示目标域索引更小。")
    table(
        "范围", "监督 GIN", "微调", "TargetOnly", "DualSource", "Full", "Q1 差", "Q2 差", "H", "Full−H"
    )
    scopes = strata(ds["domain_prefix"])
    for k in scopes:
        row(
            {"macro": "宏", "up": "升规模", "down": "降规模"}.get(k, k),
            *(acc(a, k) for a in ("Supervised", "Finetune", "TargetOnly", "DualSource", "Full")),
            diff("TargetOnly", k),
            diff("DualSource", k),
            fmt(refs["DisRFM-H"]["acc"][k]),
            fmt(refs["DisRFM-H"]["full_minus_pp"][k]),
        )
    add(
        f'\n{ds["reference"]} 与事后选定的历史强源 {hist}。协议和输入可能不同，仅列 ACC 与 Full 减参照的点差，无配对区间。'
    )
    table("范围", "Full", "E / 差", "**H / 差**", "S / 差", hist + " / 差")
    for k in ["macro", *list(scopes)[7:]]:
        row(
            k,
            acc("Full", k),
            *(
                seq([refs[r]["acc"][k], refs[r]["full_minus_pp"][k]])
                for r in ("DisRFM-E", "DisRFM-H", "DisRFM-S", hist)
            ),
        )

    add("\n## 5. 属性恢复与分类是否同步")
    add(
        "\n固定掩码，仅在同域同字段比较。恢复测量允许使用参与无标签学习的图。线性头只用源标签，目标分类在封存后计分。— 表示不适用或缺失。"
    )
    table(
        "编码器及轮次",
        "源恢复损失",
        "目标恢复损失",
        "目标离散准确率 %",
        "目标连续 MSE",
        "线性 ACC",
        "线性 AUC",
        "线性 NLL",
        "有效单元 源/目标",
    )
    for a in PROBES:
        s, t = (diag["recovery"][a][k] for k in ("source", "target"))
        row(
            a + " · " + explanation(a, variants).split(" · ")[1],
            fmt(s["loss"], 6),
            fmt(t["loss"], 6),
            fmt(100 * t["accuracy"] if t["accuracy"] is not None else None),
            fmt(t["mse"], 6),
            acc(a),
            fmt(arms[a]["AUC"]["macro"]["mean"]),
            fmt(arms[a]["NLL"]["macro"]["mean"], 6),
            counts([s["valid"], t["valid"]]),
        )

    add("\n## 6. 对齐、训练冲突与纠错")
    add("\n对齐取单元平均，正交残差列最大值。DualSource 仅用源图。")
    table("对齐", "位置", "源误差 前/后", "目标误差 前/后", "平均秩", "最大正交残差", "有效数")
    for a, layers in diag["alignment"].items():
        for i, layer in enumerate(layers):
            orth = layer["orth_error"]
            row(
                a,
                i,
                *(seq([layer[d + "_before"], layer[d + "_after"]], 6) for d in ("source", "target")),
                fmt(layer["rank"]),
                "—" if orth is None else f"{orth:.4e}",
                layer["valid"],
            )
    add(
        "\n按轮次跨单元汇总，复用的源路径随方向重复。梯度范数取均值。余弦排除零范数，负值比例只计有效项。"
    )
    table("方法", "轮", "层", "梯度范数 源/第二路", "余弦中位数", "负值 %", "有效数")
    for a, events in diag["gradient"].items():
        if not events:
            row(a, "—", "—", "—", "—", "—", 0)
        for event in events:
            for level, g in event["groups"].items():
                row(
                    a,
                    event["epoch"],
                    level,
                    seq(g["norms"], 6),
                    fmt(g["cosine_median"]),
                    fmt(g["negative_pct"]),
                    g["valid"],
                )
    table("末态", "两路 CE", "平均绝对分数差", "源三层残差比", "第二路三层残差比")
    for a, events in diag["gradient"].items():
        if events:
            last = events[-1]
            row(
                a,
                seq(last["ce"], 6),
                fmt(last["margin_gap"], 6),
                *(seq(v, 6) for v in last["residual_ratio"]),
            )

    add("\n### 纠错与规模")
    add(
        "\n按无向边数、图号升序分三桶。纠正、破坏、净值为三种子的图次之和，同图重复三次。"
        "正类率与桶 ACC 差为种子均值。图数按单种子列，逐种子明细和桶 AUC 见 errors.json。"
    )
    table(
        "方向", "对照", "图数", "纠正/破坏/净值", "正类率 % 真/Full/对照", "小中大图数", "小中大 ΔACC pp"
    )
    for scope in list(scopes)[7:]:
        records = [errors[f"{seed}-" + scope.replace("->", "-")] for seed in range(3)]
        total = [r["all"] for r in records]
        bins = ("small", "medium", "large")
        for a in CONTROLS:
            row(
                scope,
                a,
                total[0]["n"],
                counts(sum(r["changes"][a][k] for r in total) for k in ("fixed", "broken", "net")),
                seq(
                    [
                        total[0]["true_pct"],
                        *(math.fsum(r["pred_pct"][arm] for r in total) / 3 for arm in ("Full", a)),
                    ]
                ),
                counts(records[0][k]["n"] for k in bins),
                seq(
                    (
                        math.fsum(r[k]["changes"][a]["delta_pp"] for r in records) / 3
                        if records[0][k]["n"]
                        else None
                    )
                    for k in bins
                ),
            )

    add("\n## 7. 如何复算")
    add(
        "\n盲摘要见 [diagnostic_manifest.json](diagnostic_manifest.json) 的 blind_sha256。"
        "36 单元、1,368 组预测。margin>0 判正，AUC 同分计半，缺类记 null，仅汇总有效方向。"
        "单元内配对，先平均三种子再等权平均方向。胜平负容差 1e-12。"
        "随机种子 81011，在四个源内分别对种子有放回抽样 2,000 次，同源目标及全部方法共享下标。"
        "取 2.5% 和 97.5% 线性分位数，仅反映固定划分下的种子波动，未覆盖重新划域与全部跨方向相关性。"
    )
    add(
        "\n[单元](results_units.json) · [19 层全精度统计、判据与诊断](results_aggregate.json) · [错误分桶](errors.json)。"
        "三集均独立复算且至少两集两项均过线、其余集两项均无明确退化，才推进机制验证。"
    )
    add("\n## 夜间搜索附账")
    add(
        "\n五条曲线均用宏 ACC % 和点差 pp，星号表示默认值。权重端点复用 PostTransfer 和 TargetOnly，"
        "该轴始终与默认 TargetOnly 比较。权重端点差仅为点差。探索结果不替代默认裁决，不能用于部署选参。"
    )
    for key, label in FACTORS.items():
        add("\n### " + label)
        table("取值", "双分支或端点", "ACC", "减 Full", "单分支", "ACC", "减 TargetOnly", "两路方案差")
        for p in data["search"][key]:
            row(
                str(p["value"]) + (" ★" if p["default"] else ""),
                p["full"],
                fmt(p["full_acc"]),
                fmt(p["full_delta_pp"]),
                p["target_only"],
                fmt(p["target_acc"]),
                fmt(p["target_delta_pp"]),
                fmt(p["gap_pp"]),
            )
    add("\n### 训练和部署成本")
    add(
        "\n每集源预训练 36 次，额外源继续 12 次，目标继续 108 次，神经分类 936 次，线性探针 180 次。"
        "PostTransfer 复用 SourceOnly。双路每步计算两次分类损失，更新次数相等不代表计算量相同。"
        "下表按单元平均。10 小时窗口预留 1 小时收尾，实测吞吐、显存、并发和墙钟另见运行日志与独立分析。"
    )
    table("神经分类", "平均更新步数", "训练参数", "部署参数", "末批损失")
    for a, v in diag["fits"].items():
        row(
            a,
            fmt(v["steps"], 2),
            fmt(v["parameters"], 0),
            fmt(v["deployment_parameters"], 0),
            fmt(v["loss"], 6),
        )
    return "\n".join(lines) + "\n"
