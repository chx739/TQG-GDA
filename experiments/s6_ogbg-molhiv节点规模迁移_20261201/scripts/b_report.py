"""Publish the S6B report from aggregate scores, pressure measurements and timing logs."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP.parents[1]))
from cela.artifacts import output_file, read_json

METHODS = {
    "gin": "普通 GIN",
    "gine": "全特征 GINE-meanmax",
    "wl": "WL-SVM",
    "gine_same": "严格同输入 GINE-meanmax",
    "zero": "CELA zero",
    "structural_only": "CELA structural_only",
}
ROLES = {"val": "H1 源验证", "H0_H": "H1→H0 留出", "H3_H": "H1→H3 留出"}


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def table(lines, headers, rows):
    lines.extend([row(*headers), row(*(["---"] * len(headers)))])
    lines.extend(row(*cells) for cells in rows)
    lines.append("")


def classification(lines, score):
    rows = score["classification"]
    index = {(r["method"], r["role"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {(m, r) for m in METHODS for r in ROLES}:
        raise ValueError("Expected exactly six methods on each of the three scoring roles")
    for role, title in ROLES.items():
        r = index["gin", role]
        lines.extend([f"## {title}", "", f"共 {r['graphs']:,} 张图，其中阳性 {r['positives']:,} 张"
                      f"（{r['positive_fraction']:.2%}）。", ""])
        headers = ["方法", "ROC-AUC", "AP（非插值）", "PR-AUC（梯形）"]
        if role == "val":
            headers.append("分类 NLL（nat/图）")
        values = []
        for name, label in METHODS.items():
            r = index[name, role]
            cells = [label, *(f"{r[key]:.6f}" for key in ("roc_auc", "average_precision", "pr_auc_trapezoid"))]
            if role == "val":
                cells.append("不适用（SVM 间隔）" if name == "wl" else f"{r['classification_nll']:.6f}")
            values.append(cells)
        table(lines, headers, values)
    return index


def adaptation(lines, score, index):
    lines.extend(["## 无标签 A 上的结构拟合", "",
                  "每域在自身 A 上用四个固定排列拟合一组结构偏移 η，先验偏置固定为零。"
                  "NLL 降幅取拟合前减去拟合后，每图可比较步数对图和排列取平均。", ""])
    table(lines, ["域", "连通分量 L", "有效维数", "η 的 L2 范数", "可比较步/图",
                  "拟合前 NLL（nat/图）", "拟合后 NLL（nat/图）", "降幅（nat/图）"],
          ([domain, m["L"], m["effective_dimension"], f"{m['eta_l2']:.6f}",
            f"{m['comparison_steps_per_graph']:.3f}", f"{m['conditional_nll_zero']:.6f}",
            f"{m['conditional_nll_fitted']:.6f}", f"{m['nll_reduction_nat_per_graph']:+.6f}"]
           for domain in ("H0", "H3") for m in [score["adaptation"][domain]]))
    lines.extend(["## 留出 H 上的排序改变", "",
                  "比较同一 CELA 检查点的 structural_only 与 zero，均取八个排列的平均后验。"
                  "正样本高于负样本记 1 分，平手记 0.5 分。净积分除以域内正负对数等于 ROC-AUC 的变化量。", ""])
    values = []
    for role in ("H0_H", "H3_H"):
        m = score["ranking"][role]
        before, after = index["zero", role], index["structural_only", role]
        values.append([ROLES[role], f"{m['positive_negative_pairs']:,}", f"{m['improved_pair_count']:,}",
                       f"{m['worsened_pair_count']:,}", f"{m['gained_credit']:,.1f}", f"{m['lost_credit']:,.1f}",
                       f"{m['net_credit']:+,.1f}", f"{m['delta_roc_auc']:+.7f}",
                       f"{after['average_precision'] - before['average_precision']:+.7f}",
                       f"{after['pr_auc_trapezoid'] - before['pr_auc_trapezoid']:+.7f}"])
    table(lines, ["域", "正负对", "改善对数", "退化对数", "获得积分", "失去积分", "净积分",
                  "Δ ROC-AUC", "Δ AP", "Δ PR-AUC（梯形）"], values)


def baseline_epochs(path, method):
    pattern = re.compile(rf"^{method} epoch=(\d+) .* best_epoch=(\d+) seconds=([0-9.]+)$")
    history = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.fullmatch(line)
        if match:
            epoch, best, seconds = match.groups()
            history[int(epoch)] = (int(best), float(seconds))
    if not history or set(history) != set(range(1, max(history) + 1)):
        raise ValueError(f"Incomplete epoch timings in {path}")
    return history


def source_training(lines, source, stage_a, run):
    selected = source["validation"]
    lines.extend(["## H1 源验证的结构 NLL", "",
                  f"CELA 在 {source['train_graphs']:,} 张源图上训练 {source['epochs']} 轮，"
                  f"H1 验证 ROC-AUC 选中第 {source['selected_epoch']} 轮。"
                  f"以下结果涵盖 {selected['graph_count']:,} 张验证图、{selected['edge_count']:,} 个真实边步骤。"
                  "先对每图的八个排列取均值，再按图数或真实边步骤总数归一化。", ""])
    table(lines, ["选中检查点的源验证量", "nat/图", "nat/真实边步骤"],
          ([label, f"{selected[key + '_nll_per_graph']:.6f}", f"{selected[key + '_nll_per_step']:.6f}"]
           for label, key in (("给定观测分组的词元 NLL", "token"), ("给定真实类别的全边 NLL", "edge"))))

    lines.extend(["## 源训练每轮实测耗时", "",
                  "单位为秒。GIN/GINE 的轮时来自训练日志，包含训练、验证和保存本轮状态。"
                  "CELA 分列训练与八排列验证，两个预测模式共用该次训练。WL-SVM 按超参数组拟合。", ""])
    a_logs = stage_a / "logs"
    runs = [baseline_epochs(a_logs / "gin.log", "gin"), baseline_epochs(a_logs / "gine.log", "gine"),
            baseline_epochs(run / "logs/gine_same_exact.log", "gine_same")]
    history = {entry["epoch"]: entry for entry in source["history"]}
    if sorted(history) != list(range(1, source["epochs"] + 1)):
        raise ValueError("Incomplete CELA epoch timing history")
    lines.extend([f"源验证选中轮次为 GIN {runs[0][max(runs[0])][0]}、全特征 GINE {runs[1][max(runs[1])][0]}、"
                  f"严格同输入 GINE {runs[2][max(runs[2])][0]}、CELA {source['selected_epoch']}。", ""])
    values = []
    for epoch in range(1, max(max(r) for r in [*runs, history]) + 1):
        cells = [epoch, *(f"{r[epoch][1]:.2f}" if epoch in r else "—" for r in runs)]
        if epoch in history:
            r = history[epoch]
            train, val = r["train_seconds"], r["validation_seconds"]
            cells.extend([f"{train:.3f}", f"{val:.3f}", f"{train + val:.3f}"])
        else:
            cells.extend(["—"] * 3)
        values.append(cells)
    table(lines, ["轮", "普通 GIN", "全特征 GINE", "严格同输入 GINE", "CELA 训练",
                  "CELA 验证", "CELA 合计"], values)


def pressure(lines, profile):
    if profile["status"] != "complete":
        raise ValueError("Final report needs a complete pressure measurement")
    gpu = profile["gpu"]
    mib = 2**20
    lines.extend(["## 资源压测与预算", "",
                  f"实测设备为 {gpu['name']}（{gpu['total_memory_bytes'] / 2**30:.1f} GiB）。"
                  "逐图前向计时在 CUDA 同步后读取。显存为进程已分配与缓存预留的绝对峰值。", ""])
    h0 = profile["forwards"]["H0_first100_plus_max_K8"]
    h3 = profile["forwards"]["H3_largest100_K8"]
    if h0["first100"]["graphs"] != 100 or h3["summary"]["graphs"] != 100:
        raise ValueError("Missing the registered 100-graph stress cohorts")
    cohorts = [("H0 原始顺序前 100 张", h0["first100"]), ("H3 节点数最大 100 张", h3["summary"])]
    table(lines, ["八排列前向样本", "图数", "节点数范围", "均值 s/图", "中位 s/图", "p95 s/图", "最慢 s/图",
                  "已分配 MiB", "预留 MiB"],
          ([name, s["graphs"], f"{s['min_nodes']}–{s['max_nodes']}", f"{s['mean_seconds']:.4f}",
            f"{s['median_seconds']:.4f}", f"{s['p95_seconds']:.4f}", f"{s['max_seconds']:.4f}",
            f"{s['peak_allocated_bytes'] / mib:.1f}", f"{s['peak_reserved_bytes'] / mib:.1f}"]
           for name, s in cohorts))
    h0_max = (h0["rows"][100] if h0["supplemental_max_graph_id"] is not None
              else max(h0["rows"], key=lambda r: r["n"]))
    table(lines, ["域内最大图", "图 ID", "节点", "无向边", "候选键类型", "初始带类型候选边",
                  "八排列总秒", "已分配 MiB", "预留 MiB"],
          ([name, r["gid"], r["n"], r["m"], r["T"], f"{r['initial_typed_candidates']:,}",
            f"{r['seconds']:.4f}", f"{r['peak_allocated_bytes'] / mib:.1f}", f"{r['peak_reserved_bytes'] / mib:.1f}"]
           for name, r in [("H0", h0_max), ("H3", h3["rows"][0])]))
    if h0["supplemental_max_graph_id"] is not None:
        lines.extend(["H0 域内最大图单独补测，原始前 100 张的汇总仅包含这 100 张图。", ""])
    table(lines, ["H1 首轮实测", "图数", "总秒", "已分配 MiB", "预留 MiB"],
          ([name, r["graphs"], f"{r['seconds']:.3f}", f"{r['peak_allocated_bytes'] / mib:.1f}",
            f"{r['peak_reserved_bytes'] / mib:.1f}"]
           for name, r in [("训练（1 排列）", profile["H1_training"]), ("验证（8 排列）", profile["H1_validation"])]))
    proj = profile["projection"]
    lines.extend(["每个 A/H 角色按节点数分八层，各取一张图计时。以下全量时间用该角色八张样本的均值外推。", ""])
    table(lines, ["目标角色", "全量图数", "每图排列数", "实测均值 s/图", "预计全量 h"],
          ([key, f"{m['graphs']:,}", m["orders"], f"{m['seconds_per_graph']:.4f}", f"{m['projected_seconds']/3600:.3f}"]
           for key, m in proj["targets"].items()))
    start_wall = profile["wall_since_run_start_seconds"]
    budget = profile["identity"]["budget_hours"]
    lines.extend([f"端到端预算为 {budget:g} 小时。压测累计实测 {profile['elapsed_seconds']/3600:.3f} 小时，"
                  f"压测完成时距阶段 B 启动 {start_wall/3600:.3f} 小时。压测按首轮实测轮时 "
                  f"{proj['source_training_and_validation_seconds_per_epoch']:.3f} 秒外推，从首轮完成到以下端点"
                  "的估计包含剩余源轮次及四个目标角色串行前向。求解、评分与归档另计。", ""])
    table(lines, ["源训练总轮数", "预计剩余串行耗时 h"],
          ([k, f"{v/3600:.3f}"] for k, v in sorted(proj["remaining_seconds_by_total_epoch_count"].items(),
                                                     key=lambda kv: int(kv[0]))))


def budget_actual(lines, logs, hours):
    # The original baseline launch started the global clock. Its model is not scored.
    receipt = (logs / "gine_same.status.txt").read_text(encoding="utf-8").splitlines()
    started = datetime.fromisoformat(next(s.removeprefix("started=") for s in receipt if s.startswith("started=")))
    runs = [json.loads(s) for s in (logs / "joint-verify.status.jsonl").read_text(encoding="utf-8").splitlines() if s]
    finished = next(item["end"] for item in runs if item["exit_code"] == 0)
    elapsed = (finished - started.timestamp()) / 3600
    if elapsed < 0:
        raise ValueError("Joint verification predates pilot launch")
    lines.extend([f"从阶段 B 首次基线启动至六组联合评分复核成功实耗 **{elapsed:.3f} 小时**，"
                  f"相对 {hours:g} 小时预算的余额为 {hours - elapsed:+.3f} 小时。"
                  "此处按墙钟时间计入训练、适配和评分期间的等待及并行执行。", ""])


def report(run, stage_a):
    score = read_json(run / "scores.json")
    profile = read_json(run / "profile/profile.json")
    lines = ["# S6 阶段 B · ogbg-molhiv 节点规模迁移", "",
             "种子 3405。H1 为源域，H1→H0 检验规模下降，H1→H3 检验规模上升。"
             "六种方法的两域预测在联合评分前封存。源端按 H1 验证 ROC-AUC 选模。", ""]
    index = classification(lines, score)
    adaptation(lines, score, index)
    source_training(lines, score["source"], stage_a, run)
    pressure(lines, profile)
    budget_actual(lines, run / "logs", profile["identity"]["budget_hours"])
    lines.extend([f"六组联合冻结清单 SHA-256 为 `{score['freeze_sha256']}`。"
                  " [联合评分](scores.json) · [压力实测与预算估算](profile/profile.json) · "
                  "[严格同输入 GINE 日志](logs/gine_same_exact.log) · [联合复核时刻](logs/joint-verify.status.jsonl)"])
    body = "\n".join(lines) + "\n"
    path = run / "report.md"
    try:
        with output_file(path) as tmp:
            tmp.write_text(body, encoding="utf-8")
    except FileExistsError:
        if path.read_text(encoding="utf-8") != body:
            raise ValueError(f"Existing final report differs: {path}") from None
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=EXP / "results/b-3405-native")
    parser.add_argument("--stage-a", type=Path, default=EXP / "results/a-3405-native")
    args = parser.parse_args()
    print(report(args.run, args.stage_a))
