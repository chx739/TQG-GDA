"""Deterministic objective tables. No clocks, provisional verification or selection."""

import json
from stats11 import DIRECTIONS, strata


def fmt(x, n=4):
    if x is None:
        return "null"
    v = f"{x:.{n}f}"
    return v.lstrip("-") if float(v) == 0 else v


def join(values, n=4):
    return " / ".join(fmt(v, n) for v in values)


def ci(r, n=4):
    return "null" if not r else fmt(r["mean"], n) + " [" + ", ".join(fmt(v, n) for v in r["ci"]) + "]"


def wins(r):
    return "/".join(map(str, r["directions"])) if r else "null"


def render(cfg, a, rows):
    name, metric = cfg["dataset"], a["metric"]
    tu = metric == "acc"
    main = "ACC" if tu else "ROC-AUC"
    mode = "合成验收" if a["smoke"] else "封存后评分"
    sizes = [8] * 4 if a["smoke"] else cfg["domain_counts"]
    epochs = (2, 2) if a["smoke"] else (200, 100)
    diag = a["diagnostics"]
    arms, pairs = a["arms"], a["pairs"]
    lines = []
    line = lines.append

    def row(*items):
        line("| " + " | ".join(map(str, items)) + " |")

    def header(*items):
        line("")
        row(*items)
        row(*(["---"] * len(items)))

    def point(k, m=metric, d="macro"):
        v = arms[k][m][d]
        return v and v["mean"]

    line(f"# V11 · {name} · {mode} · 设计 {a['design_version']}")
    line(
        f"\nEdge Shift，逐任务 K=0。域 0–3 各 {' / '.join(map(str,sizes))} 图。12 方向 × 3 种子，"
        f"36 单元，{a['predictions']} 组预测，{len(pairs)} 个配对。主指标 {main} %，差值左减右（pp）。"
    )
    line(
        f"\nMain 用 3 层 64 维 GINE、Mean、单 margin 头。随机初始化后本源监督 {epochs[0]} 轮，"
        f"从末轮起点独立续训 {epochs[1]} 轮，批量 64，原生推理。主格 L3_K1，3e−4、κ=1。"
    )
    line(
        f"\n[输入字段与资产](../../datasets/{name}/plan.json) · [盲清单](blind_manifest.json) · "
        f"[盲诊断](diagnostic_summary.json) · [评分清单](diagnostic_manifest.json) · [日志](../../logs/{name}/run.log)"
    )
    line(
        f"\n盲摘要 `{a['blind_sha256']}`。分阶段并发档 "
        + (
            json.dumps(diag["concurrency"], sort_keys=True, ensure_ascii=False)
            if diag["concurrency"]
            else "见运行日志"
        )
        + "。"
    )
    if not a["complete"]:
        line("\n**整域缺类，主指标不完整，不可裁决。** 缺失方向不从宏平均中删除。")
    if not tu:
        line("\n仅 Main 默认格，Strong 不适用。")
    for track in cfg["tracks"]:
        main_track = track == "Main"
        line("\n## " + track + (" 默认主检验" if main_track else " 历史强源，仅列数值条件，不参与裁决"))
        if not main_track:
            line(
                "\n历史宿主和读出依登记装配。两轨起点、训练历史和读出可能同时变化，跨轨差无法单独归因。"
                "12 份源状态、36 个回放单元的前向证据与配对日程见盲诊断。"
            )
            errors = [r["historical_abs_error"] for r in rows if r["historical_abs_error"] is not None]
            if errors:
                line(
                    "\n历史核对单元数 "
                    + str(len(errors))
                    + "，ACC / AUC / NLL 最大绝对误差 "
                    + " / ".join(f"{max(e[k] for e in errors):.3e}" for k in ("acc", "auc", "nll"))
                    + "。逐单元误差见单元账。"
                )
            else:
                line("\n合成夹具无历史指标。")
        tests = a.get("decision" if main_track else "strong_descriptive", {})
        if tests:
            header(
                "问题", "配对", "左", "右", "差 [95%]", "方向胜/平/负", "正种子", "判据", "最小方向差"
            )
        for q, r in tests.items():
            k = r["pair"]
            x, y = k.split("-")
            stat = pairs[k][metric]
            worst = min((stat[f"{s}->{t}"]["mean"], f"{s}→{t}") for s, t in DIRECTIONS)
            fail = [
                {"gain": "量级", "lower": "下界", "directions": "方向", "seeds": "种子"}[key]
                for key, ok in r["criteria"].items()
                if not ok
            ]
            status = "仅描述" if r["passed"] is None else "通过" if r["passed"] else "未过"
            status += ("，不足 " + "、".join(fail)) if fail else "，数值满足"
            status += {-1: "，退化", 0: "，区间含零", 1: ""}[r["interval_sign"]]
            row(
                q,
                k,
                fmt(point(x)),
                fmt(point(y)),
                ci(stat["macro"]),
                wins(stat["macro"]),
                r["positive_seeds"],
                status,
                worst[1] + " " + fmt(worst[0]),
            )
    line(
        "\nMain Q1、Q2 依次要求 ≥0.50 pp、下界 >0、至少 7 个方向及 2 个种子为正。"
        "Q3–Q5 仅在前两项通过且相应下界 >0 时支持探索性解释。Q6 独立要求下界 >0。"
        "WrongAvg 为两个错域各自计分后的单元均值。"
    )
    if tu:
        line("\n## 跨轨及倍率附账")
        line(
            "\nTarget 超过直接部署 Strong_Init 的下界条件"
            + ("满足" if a["beats_historical"] else "未满足")
            + "。按单元验算最终差等于起点差加 Q6 增量差。"
        )
        header("增量", "Strong 轨内", "Main 轨内", "增量差 [95%]", "方向胜/平/负", "NLL 差")
        for q, inc in a["increments"].items():
            st = inc[metric]["macro"]
            row(
                q,
                ci(pairs[a["strong_descriptive"][q]["pair"]][metric]["macro"]),
                ci(pairs[a["decision"][q]["pair"]][metric]["macro"]),
                ci(st),
                wins(st),
                ci(inc["nll"]["macro"], 6),
            )
        grid = a["grid"]
        line(
            f"\nMain 九格中 {grid['count']}/9 双正。默认及三个邻格均双正且总数至少六格的条件"
            + ("满足" if grid["stable"] else "未满足")
            + "。搜索不替换默认值。"
        )
        for q, r in grid["range_summary"].items():
            line(f"\n{q} 最小值 / 中位数 " + join([r["minimum"], r["median"]]) + "。")
        for label, field in (
            ("Target ACC", "target"),
            ("减同行 Native", "Q1"),
            ("减同格 Source", "Q2"),
            ("减 Init", "Q6"),
            ("Target NLL", "nll"),
        ):
            header(label, "κ=1", "κ=2", "κ=4")
            for lr in (1, 3, 10):
                row(
                    f"L{lr}",
                    *(
                        fmt(grid["cells"][f"L{lr}_K{k}"][field], 6 if field == "nll" else 4)
                        for k in (1, 2, 4)
                    ),
                )
        header(
            "相对同行 κ=1", "ΔT [95%]", "ΔS [95%]", "D [95%]", "方向胜平负 T / S / D", "NLL 差 T / S / D"
        )
        for key, rec in a["kappa"].items():
            vals = [r[metric]["macro"] for r in rec.values()]
            row(
                key,
                *(ci(v) for v in vals),
                " · ".join(map(wins, vals)),
                join([v["nll"]["macro"]["mean"] for v in rec.values()], 6),
            )
    line("\n## 全部配对与敏感性")
    line(
        "\n按方向先取三种子均值，再等权宏平均。同源三个目标和全部配方共享源内重抽。"
        "PCG64 种子 81011，2,000 次，线性 2.5% 和 97.5% 分位。胜平负容差 1e−12。"
        "同步列用首源下标重抽四源，过零判断变化标不稳健。区间仅反映固定划分的种子波动，无多重校正。"
    )
    header(
        "配对或附账",
        "左",
        "右",
        "差 [95%]",
        "方向胜平负",
        "种子 0 / 1 / 2",
        "同步区间",
        "去种子 0 / 1 / 2",
        "NLL 差",
    )
    extra = {
        **a["increments"],
        **{k + " " + f: r for k, items in a["kappa"].items() for f, r in items.items()},
    }
    for k, item in {**pairs, **extra}.items():
        r = item[metric]["macro"]
        ends = [fmt(point(x)) for x in k.split("-")] if k in pairs else ["—", "—"]
        row(
            k,
            *ends,
            ci(r),
            wins(r),
            join(r["seeds"]) if r else "null",
            (join(r["synchronous"]) + (" 不稳健" if r["unstable"] else "")) if r else "null",
            join(r["omit_seed"]) if r else "null",
            ci(item["nll"]["macro"], 6),
        )
    line("\n## 19 层单臂统计")
    line("\nmargin >0 判正，AUC 同分计半。NLL、Brier 和等宽 ECE10 越低越好。上迁按 " + cfg["up"] + "。")
    for d in strata(cfg["up"]):
        header(
            d,
            "主指标 [95%]",
            "种子 0 / 1 / 2",
            "ACC %",
            "AUC %",
            "NLL",
            "Brier",
            "ECE10",
            *([] if tu else ["AP %"]),
        )
        for k, v in arms.items():
            r = v[metric][d]
            row(
                k,
                ci(r),
                join(r["seeds"]) if r else "null",
                *(fmt(point(k, m, d), 6 if m == "nll" else 4) for m in v),
            )
    line("\n## 公开及历史参照")
    line(
        "\n"
        + cfg["reference"]
        + "。仅报点差，固定 GNN/WL 融合缺同协议公开证据。"
        + ("V10 取历史 SUMMARY.md 已公开四位宏值。" if tu else "域序映射未核实，逐方向公开差为 null。")
    )
    if a["complete"]:
        line("\nMain Target " + ("达到" if a["meets_H"] else "未达到") + " H 公开宏标尺。")
    header("参考", "宏值", "Target 点差", "Native 点差")
    for ref, v in a["references"].items():
        row(ref, fmt(v["macro"]), *(fmt(v["differences"][k]["macro"]) for k in ("Target", "Native")))
    line("\n## 逐方向错误和近阈值子集")
    line(
        "\n按无向边数及图号等分三桶，near 取本轨 Native 绝对 margin ≤0.5。合并三种子图次，"
        "重复图不视为独立样本。纠正、破坏、净纠正均相对表中参照。"
    )
    header(
        "轨道",
        "方向",
        "桶",
        "参照",
        "图次 / 阳 / 阴",
        "Target FP / FN",
        "参照 FP / FN",
        "真实阳性占比 / 预测阳性占比",
        "纠正 / 破坏 / 净纠正",
        "翻转率",
        *([] if tu else ["排序净变化"]),
    )
    for track in cfg["tracks"]:
        for i, (s, t) in enumerate(DIRECTIONS):
            group = [r["buckets"][track] for r in rows[i * 3 : i * 3 + 3]]
            for bucket in group[0]:
                bs = [g[bucket] for g in group]
                n = sum(b["n"] for b in bs)
                pos = sum(b["positive"] for b in bs)

                def errors(key):
                    return " / ".join(str(sum(b["arms"][key][m] for b in bs)) for m in ("fp", "fn"))

                for k in ("Native", "Source", "Init"):
                    ch = [b["changes"][k] for b in bs]
                    rates = (
                        join(
                            [
                                pos / n,
                                sum(b["arms"]["Target"]["positive_rate"] * b["n"] for b in bs if b["n"])
                                / n,
                            ]
                        )
                        if n
                        else "null"
                    )
                    net = (
                        None
                        if tu or any(c["net_pairs"] is None for c in ch)
                        else sum(c["net_pairs"] for c in ch)
                    )
                    row(
                        track,
                        f"{s}→{t}",
                        bucket,
                        k,
                        f"{n} / {pos} / {n-pos}",
                        errors("Target"),
                        errors(k),
                        rates,
                        " / ".join(str(sum(c[j] for c in ch)) for j in ("fixed", "broken", "net")),
                        fmt(sum(c["flips"] for c in ch) / n if n else None),
                        *([] if tu else [fmt(net, 1)]),
                    )
    line("\n## 诊断链与开销")
    line(
        "\n每个训练键只计唯一拟合。采样统计按层、轮及拟合取均值。分域图谱、初训 BCE、权重摘要、"
        "逐轮日程、各层分布、梯度与零分母计数见盲诊断。下表分母为有效正模态及全部图次。"
    )
    if diag["domains"]:
        header("域", "节点 / 边 / 分量 / 孤点", "正模态 / 重根占比 / 正谱均值", "正谱十分位数（图均值）")
        for j, x in enumerate(diag["domains"]):
            row(
                j,
                join(x[k]["mean"] for k in ("n", "edges", "c", "isolates")),
                join(x[k]["mean"] for k in ("positive_count", "repeated", "positive_mean")),
                join(v["mean"] for v in x["deciles"]),
            )
    if diag["pretraining"]:
        header("Main 初训", "更新", "首末 BCE", "初始化 / 末态 SHA-256")
        for k, v in diag["pretraining"].items():
            row(k, v["steps"], join([v["bce"][0], v["bce"][-1]], 6), v["initial"] + " / " + v["final"])
    if diag["replay"]:
        header("方向", "种子", "Strong_Init 最大 margin 误差", "R0 最大 margin 误差")
        for r in diag["replay"]:
            row(
                f"{r['source']}→{r['target']}",
                r["seed"],
                f"{r['max_abs']:.3e}",
                f"{r['r0_max_abs']:.3e}",
            )
    if all(v["trajectory"] for v in diag["arms"].values()):
        header("续训", "合计更新", "首轮 BCE 原生 / 重放", "末轮 BCE 原生 / 重放", "首末学习率")
        for k, v in diag["arms"].items():
            first, last = v["trajectory"][0], v["trajectory"][-1]
            row(
                k,
                v["total_steps"],
                *(join([x["bce_native"], x["bce_replay"]], 6) for x in (first, last)),
                join([first["lr_first"], last["lr_last"]], 6),
            )
    header(
        "训练键",
        "拟合数",
        "漂移",
        "窗口",
        "负 / 正 / 模态",
        "负率 / 正率",
        "截断图次 / 总图次",
        "图次率",
    )
    for k, v in diag["arms"].items():
        for w, c in v["clip"].items():
            row(
                k,
                v["fits"],
                fmt(v["drift"]),
                w,
                f"{c['clip_lower']} / {c['clip_upper']} / {c['clip_denominator']}",
                join([c["lower_rate"], c["upper_rate"]]),
                f"{c['clip_graphs']} / {c['graphs']}",
                fmt(c["graph_rate"]),
            )
    header(
        "训练键",
        "轮",
        "供体 / 恒等率 / α",
        "平均 log / RMS / 算子",
        "η / E0 / 负分量",
        "局部块 / 累积 / 读出",
        "margin 差 / 绝对差 / 翻转率",
        "梯度余弦 编码器 / 头",
    )
    for k, v in diag["arms"].items():
        for e, x in v["samples"].items():
            row(
                k,
                e,
                *(
                    join(x[field] for field in group.split())
                    for group in (
                        "donors identity alpha",
                        "log_mean log_rms operator_strength",
                        "eta E0 negative",
                        "eta_B hidden readout",
                        "margin_delta margin_abs flip",
                        "encoder_cosine head_cosine",
                    )
                ),
            )
    header(
        "采样键",
        "轮",
        "批号 / 恒等批比例",
        "BCE 原生 / 重放",
        "参数组",
        "原生 / 重放 / 差 / 余弦 / 合并",
    )
    for k, v in diag["arms"].items():
        for e, x in v["samples"].items():
            for part in ("encoder", "head"):
                row(
                    k,
                    e,
                    join([x["gradient_batch"], x["gradient_identity"]]),
                    join([x["gradient_bce_native"], x["gradient_bce_replay"]], 6),
                    part,
                    join(
                        x[part + "_" + m]
                        for m in ("native", "replay", "difference", "cosine", "combined")
                    ),
                )
    header("原生推理", "同行参照", "单元均值 / 标准差", "预测正类率", "绝对位移 / 翻转率")
    for k in cfg["keys"]:
        pred = [r["prediction"][k] for r in rows]

        def average(field):
            return sum(x[field] for x in pred) / len(pred)

        row(
            k,
            pred[0]["native"],
            join([average("mean"), average("std")]),
            fmt(average("positive_rate")),
            join([average("absolute_shift"), average("flip_rate")]),
        )
    header("轨道 / κ / 轮", "同消息 ηT / ηS", "距离 / 余弦", "ηT−ηMean / ηT−ηRandom")
    for key, x in sorted(diag["probes"].items()):
        row(
            key,
            *(
                join(x["same_" + field] for field in group.split())
                for group in (
                    "eta_target eta_source",
                    "difference cosine",
                    "target_minus_mean target_minus_random",
                )
            ),
        )
    line("\n方向先压缩种子，再算 Spearman。常量或样本不足记 null。相关不代表因果。")
    header("轨道", "诊断", "比较", "方向数", "ρ", "去源 0 / 1 / 2 / 3")
    for track, assoc in diag["associations"].items():
        for key, qs in assoc["correlations"].items():
            for q, x in qs.items():
                row(
                    track,
                    key,
                    q,
                    x["full"]["n"],
                    fmt(x["full"]["rho"]),
                    join(r["rho"] for r in x["omit_source"]),
                )
    line(
        "\n[单元账](results_units.json) 列原生预测位移、翻转率及桶内各臂指标。"
        "[全精度统计](results_aggregate.json) 列各层配对、去源差与公开点差。"
        "更新步数匹配不保证墙钟相同，资源实测见日志。收据核查、跨集裁决和机制解释另由独立分析完成。"
    )
    return "\n".join(lines) + "\n"
