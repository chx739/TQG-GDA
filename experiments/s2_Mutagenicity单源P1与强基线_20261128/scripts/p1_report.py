"""Render the P1 study from frozen source/target evidence and scored H summaries."""
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from cela.artifacts import read_json
from .units import direction_dir, source_dir


METRICS = ("accuracy", "ba", "auroc", "nll")
SOURCE_METRICS = ("accuracy", "balanced_accuracy", "auroc", "nll")
SOURCE_METHODS = ("zero", "gine_sum", "gine_meanmax", "wl_svm")


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def _num(value, scale=1, *, digits=3):
    return "—" if value is None else f"{scale * value:.{digits}f}"


def _precise(value):
    return "—" if value is None else f"{value:.5g}"


def _series(values):
    return ", ".join(map(_precise, values)) or "∅"


def _mean_sd(row, field, scale=1):
    value, sd = row[field], row[field + "_sd"]
    if value is None or sd is None:
        return _num(value, scale)
    return f"{_num(value, scale)} ± {_num(sd, scale)}"


def _setting(key):
    return {"mutagenicity_node": "节点数", "mutagenicity_edge": "边数"}.get(key, key)


def _source_sections(run, plan):
    validation, quartiles, training, probes = [], [], [], []
    for setting, seed in product(plan["settings"], plan["seeds"]):
        root = source_dir(run, setting, seed)
        key = [_setting(setting), seed]
        val = read_json(root / "validation.json")
        audit = read_json(root / "wl/wl_audit.json")
        epochs = []
        for method in ("cela", "gine_sum", "gine_meanmax"):
            hist = read_json(root / method / "history.json")
            history = hist["history"]
            seconds = sum(row["seconds"] for row in history)
            epochs.append(f"{hist['best_epoch']}/{len(history)} · {seconds:.1f}")
        selected = audit["selected"]
        training.append([*key, len(audit["train_ids"]), len(val["ids"]), *epochs,
                         f"{selected['height']} / {selected['C']} / {selected['normalization']}",
                         _num(audit["training_seconds"], digits=1)])
        for method in SOURCE_METHODS:
            result = val["methods"][method]
            m = result["overall"]
            validation.append([*key, method, m["n"], *[_num(m[k], 1 if k == "nll" else 100)
                                                       for k in SOURCE_METRICS]])
            for q, m in enumerate(result["quartiles"], 1):
                quartiles.append([*key, _series(val["size_cuts"]), f"Q{q}", method, m["n"],
                                  *[_num(m[k], 1 if k == "nll" else 100) for k in SOURCE_METRICS]])
        probe = read_json(root / "probe.json")
        v = probe["validation"]
        sh, ix = "shared_linear", "shared_linear_plus_class_centered_interaction"
        boot = v["bootstrap"]
        ci = boot["interval"]
        interval = "—" if ci is None else f"[{_precise(ci[0])}, {_precise(ci[1])}]"
        probes.append([*key, f"{probe['fit'][sh]['status']} / {probe['fit'][ix]['status']}",
                       f"{sum(r['multicandidate_choices'] > 0 for r in v['per_graph'])}/{v['graphs']}",
                       f"{v['multicandidate_choices']}/{v['choices']}", _num(v["multicandidate_fraction"], 100),
                       v["single_candidate_choices"], _precise(v["single_candidate_nll"]),
                       _precise(v[sh]["mean_choice_nll"]), _precise(v[ix]["mean_choice_nll"]),
                       _precise(v["interaction_minus_shared"]), interval, f"{boot['valid_samples']}/{boot['samples']}"])
    return [
        "## P1 源训练与验证", "",
        "每个划域与种子复用同一份 P1 训练和验证名单。神经模型列给出“选中轮次/总轮次 · 各轮累计秒数”，"
        "按最低验证 CE 选模。WL 的列依次为高度、C、归一化方式，24 组候选按冻结折外校准后的验证 NLL 选择。", "",
        *_table(["划域", "种子", "训练图", "验证图", "CELA", "GINE-sum", "GINE-meanmax", "WL 参数", "WL 拟合秒数"], training),
        "源验证参与选模。下表的 Accuracy 与 BA 使用自然 argmax，前三项指标以百分比计，NLL 以 nat/图计。", "",
        *_table(["划域", "种子", "源接口", "图数", "Accuracy (%)", "BA (%)", "AUROC (%)", "NLL"], validation),
        "<details><summary>按源训练规模四分位点查看各验证层</summary>", "",
        "各组按表中三个切点分为四段，恰在切点的图进入较小的一组。单类组的 BA、AUROC 用破折号表示。", "",
        *_table(["划域", "种子", "训练切点", "层", "源接口", "图数", "Accuracy (%)", "BA (%)", "AUROC (%)", "NLL"], quartiles),
        "</details>", "", "### 冻结 CELA 的组内类别探针", "",
        "两种线性修正在源训练图拟合。在源验证图的实际被选组内，以每次多候选选择为单位计算条件 NLL。"
        "负差值表示类别交互降低 NLL。95% 区间按验证图配对重抽，每张图的全部步骤共同进入重抽。", "",
        *_table(["划域", "种子", "拟合状态（共享 / 交互）", "有多候选的图/验证图", "多候选/总步数", "覆盖 (%)",
                 "单候选步数", "单候选 NLL", "共享 NLL", "交互 NLL", "交互 − 共享", "95% 区间", "有效/总重抽"], probes),
    ]


def _adaptation_sections(run, plan):
    fits, spectra, responses, parts = [], [], [], []
    for setting, target, seed in product(plan["settings"], plan["targets"], plan["seeds"]):
        root = direction_dir(run, setting, seed, target)
        fit = read_json(root / "adaptation.json")
        pred = read_json(root / "predictions.json")
        struct = fit["diagnostics"]["structure"]
        boot = struct["graph_bootstrap"]
        key = [_setting(setting), f"P1→P{target}", seed]
        nll0, nll1 = struct["conditional_nll_zero"], struct["conditional_nll_fitted"]
        fits.append([*key, struct["graphs"], struct["status"], len(struct["components"]),
                     struct["effective_dimension"], len(struct["positive_eigenvalues"]),
                     _precise(nll0), _precise(nll1), _precise(nll1 - nll0),
                     f"{boot['valid_samples']}/{boot['samples']}"])
        spectra.append([*key, _series(struct["positive_eigenvalues"]), _series(boot["eta_std"]),
                        ", ".join(map(str, boot["eta_support_count"]))])
        r = fit["diagnostics"]["prediction_response"].get("0/1")
        gap = _precise(pred["v2_v3_max_abs_logp"])
        if r is None:
            responses.append([*key, "—", "—", "—", "—", gap])
            continue
        # Core records class 0 / class 1. Report the positive-class direction.
        delta = -np.asarray(r["graph_log_odds_change_by_graph"], dtype=np.float64)
        responses.append([*key, _series(np.quantile(delta, [.25, .5, .75])), _precise(np.abs(delta).mean()),
                          sum(r["decision_flipped_by_graph"]), _num(r["decision_flip_rate"], 100), gap])
        for rec in r["component_audit"]:
            parts.append([*key, ", ".join(map(str, rec["tokens"])), f"{rec['observed_steps']}/{rec['total_steps']}",
                          _series(rec["mean_source_mass_by_class"]), _precise(rec["max_abs_mass_error"]),
                          _precise(-rec["observed_order_log_odds_correction_sum"])])
    lines = ["## 固定 A 上的结构拟合与分类响应", "",
             "每个单元以全体 A 图估计一组 η。比较图的连通分量数为 L。条件 NLL 按图和排列平均后累加图内步骤，"
             "前后差取拟合值减零适配值。", "",
             *_table(["划域", "方向", "种子", "A 图数", "结构求解", "L", "有效维数", "正特征值数",
                      "零适配 NLL", "拟合 NLL", "前后差", "有效/总重抽"], fits),
             "<details><summary>信息矩阵正特征值和 η 的图级重抽波动</summary>", "",
             "η 标准差和支持次数按词元 0 至 9 排列。支持次数仅计求解成功且该词元原有非单例分量保持完整的重抽。", "",
             *_table(["划域", "方向", "种子", "正特征值", "η 标准差", "各词元支持次数"], spectra), "</details>", "",
             "逐图响应取 structural_only 相对 zero 的正类 log-odds 变化。分位数和翻转率均在 A 上计算。"
             "最后一列是同一单元 H 上 structural_only 与 v2_global 的最大逐类 log 后验绝对差。", "",
             *_table(["划域", "方向", "种子", "Δ log-odds Q25 / Q50 / Q75", "平均绝对变化", "翻转图数",
                      "翻转率 (%)", "H 最大 log 后验差"], responses)]
    if parts:
        lines.extend(["多分量单元按词元分量记录类条件源概率质量及其保持误差。响应和为该分量被观测步骤上，"
                      "正类相对负类的排列级 log-odds 修正累积量。", "",
                      *_table(["划域", "方向", "种子", "分量词元", "观测/总步数", "平均质量（类 0, 类 1）",
                               "最大质量绝对误差", "观测步骤响应和"], parts)])
    return lines


def report_text(run, plan, frozen, sha, summary, effects):
    run = Path(run)
    title = "合成工程验收" if plan["profile"] == "smoke" else "Mutagenicity 开发数据复验"
    methods = [r for r in summary if r["level"] == "directions_then_seeds"]
    primary = {(a, b): i for i, (a, b) in enumerate(plan["primary_contrasts"])}
    comparisons = sorted((r for r in effects if r["level"] == "directions_then_seeds"
                          and (r["left"], r["right"]) in primary),
                         key=lambda r: (r["setting"], primary[(r["left"], r["right"])]))
    positive_class = ("正式数据的原码 0 为 mutagen、1 为 nonmutagen。文中阳性数、正类 log-odds 均指原码 1。"
                      if plan["profile"] == "formal" else "合成数据的阳性数和正类 log-odds 均按类别 1 统计。")
    lines = [f"# S2 · P1 单源结构适配与强基线 · {title}", "", positive_class, "",
             f"两种划域均以 P1 为源。种子 {', '.join(map(str, plan['seeds']))}，"
             f"共 {frozen['units']} 个方向与种子单元、{len(frozen['applications'])} 次方法应用。"
             f"各 H 名单合计 {frozen['setting_heldout_graphs']} 个图位置，跨划域重叠 "
             f"{frozen['overlap_heldout_graphs']} 张，按 TU 图 ID 去重为 "
             f"{frozen['unique_heldout_graphs']} 张，计入训练种子共 {frozen['evaluation_slots']} 个单方法 H 评分位置。", "",
             f"全局冻结 SHA-256 为 `{sha}`。", ""]
    if plan["profile"] == "smoke":
        lines.extend(["本报告的所有数值均来自合成 TU 图，用于核对工程流程。", ""])
    else:
        lines.extend(["Mutagenicity 曾用于项目开发。跨域结论限于两种划域下 P1 为源的三条迁移。", ""])
    lines.extend([*_source_sections(run, plan), *_adaptation_sections(run, plan), "## H 主结果", "",
                  "先在每个划域和种子内对三个目标等权平均，再对种子取均值与样本标准差。"
                  "同一划域的种子共享 H，种子间标准差描述重复训练的波动。"
                  "单种子仅列均值，缺失用破折号表示。P1→P0 向更大图迁移，P1→P2 向更小图迁移，P1→P3 向更小图跨两档。", "",
                  *_table(["划域", "方向", "A 图数", "H 图数"],
                          [[_setting(s), f"P1→P{t}", len(frozen["A"][f"{s}/t{t}"]), len(frozen["H"][f"{s}/t{t}"])]
                           for s, t in product(plan["settings"], plan["targets"])]),
                  *_table(["划域", "方法", "完整种子", "Accuracy (%)", "BA (%)", "AUROC (%)", "NLL (nat/图)"],
                          [[_setting(r["setting"]), r["method"], f"{r['complete']}/{r['expected']}",
                            *[_mean_sd(r, f, 1 if f == "nll" else 100) for f in METRICS]] for r in methods]),
                  "### 五项主比较 · 左方法 − 右方法", "",
                  f"前三项差值以百分点计，NLL 差以 nat/图计。各单元的配对区间使用相同的 "
                  f"{plan['score_bootstrap_samples']} 次 H 图重抽。完整性按全方向、全种子计算。", "",
                  *_table(["划域", "左方法", "右方法", "完整种子", "Δ Accuracy", "Δ BA", "Δ AUROC", "Δ NLL"],
                          [[_setting(r["setting"]), r["left"], r["right"], f"{r['complete']}/{r['expected']}",
                            *[_mean_sd(r, f + "_delta") for f in METRICS]] for r in comparisons]),
                  "自然纠正指左方法正确而右方法错误。等阳性数取左方法的自然阳性数，双方按正类 log-odds 排序，"
                  "同分按 TU 图 ID 升序。下表是每方向平均图数，换位对数等于两份等长阳性名单各自换出的图数。", "",
                  *_table(["划域", "左方法", "右方法", "左/右自然阳性", "自然纠正/误改/净纠正",
                           "等阳性数", "换位对数", "等阳性数纠正/误改/净纠正"],
                          [[_setting(r["setting"]), r["left"], r["right"],
                            " / ".join(_num(r[k], digits=2) for k in ("left_positives", "right_positives")),
                            " / ".join(_num(r[k], digits=2) for k in ("corrected", "harmed", "net")),
                            _num(r["same_n_positive"], digits=2), _num(r["same_swaps"], digits=2),
                            " / ".join(_num(r[k], digits=2) for k in ("same_corrected", "same_harmed", "same_net"))]
                           for r in comparisons]),
                  "## 逐单元明细与缺失", ""])
    counts = Counter((r["method"], r["status"]) for r in frozen["applications"])
    lines.extend(_table(["方法", "拟合或应用状态", "单元数"], [(*k, n) for k, n in sorted(counts.items())]))
    lines.extend(["以下文件路径均相对于运行目录。逐方向、逐种子指标见 `score/metrics.csv`，"
                  "28 项左减右配对的差值、区间、有效次数及判决修正见 `score/paired.csv`。"
                  "方向内与种子内的独立汇总见 `score/summary.csv` 和 `score/effects.csv`。"
                  "各方法求解状态见 `score/fits.csv`，H 标签读取凭据见 `score/receipt.json`。", "",
                  "逐图探针记录位于各源目录的 `probe.json`，各目标目录的 `adaptation.json` "
                  "按 A 名单顺序保存逐图 log-odds 响应与翻转标记，`predictions.json` 保存冻结的 H 后验。", ""])
    return "\n".join(lines)
