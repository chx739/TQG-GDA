"""Diagnostics on frozen predictions and independent target-label scoring."""
from collections import Counter
import math

import numpy as np
import torch

from scda_blind import budgets_for_gradient, E2_METHODS, E3_METHODS, loss_grad
from scda_core import (
    ce, central, cosine, discrepancy_terms, pair_scores, rank_loss, responses, seeded, tensor, variance,
)


def diagnostic_split(labels, seed):
    rng = np.random.default_rng(seed)
    fit, evaluation = [], []
    for label in (0, 1):
        rows = rng.permutation(np.flatnonzero(labels == label))
        # Floor/ceil makes the roles as close to half as possible in each class.
        mid = len(rows) // 2
        fit.extend(rows[:mid])
        evaluation.extend(rows[mid:])
    return np.sort(np.asarray(fit, dtype=np.int64)), np.sort(np.asarray(evaluation, dtype=np.int64))


def concordance(m, y):
    delta = m[y == 1][:, None] - m[y == 0][None, :]
    return delta.sign().to(torch.int8)


def metrics(m, y, order=None):
    if not len(y):
        return {"n": 0, "positive": 0, "acc": None, "auc": None, "nll": None}
    if order is None:
        order = concordance(m, y)
    return {
        "n": len(y), "positive": int(y.sum()), "acc": ((m > 0) == y.bool()).double().mean().item(),
        "auc": (order.double().mean().item() + 1) / 2 if order.numel() else None,
        "nll": ce(m, y).mean().item(),
    }


def compared(old, new, y):
    orders = concordance(old, y), concordance(new, y)
    first, last = metrics(old, y, orders[0]), metrics(new, y, orders[1])
    correct_old, correct_new = ((m > 0) == y.bool() for m in (old, new))
    gap = orders[1] - orders[0]
    return {
        **last, **{f"delta_{k}": last[k] - first[k] if last[k] is not None else None
                   for k in ("nll", "acc", "auc")},
        "classification_corrected": int((~correct_old & correct_new).sum()),
        "classification_harmed": int((correct_old & ~correct_new).sum()),
        "pair_order_improved": int((gap > 0).sum()), "pair_order_harmed": int((gap < 0).sum()),
        "pair_net_corrected": gap.sum().item() / 2 if gap.numel() else None,
        "pair_total": gap.numel(),
    }


def diag_reference(unit, fit_graphs, fit_y, settings, method):
    if not len(fit_y) or fit_y.min() == fit_y.max():
        return None, "diagnostic_fit_requires_both_classes"
    if method in ("linear_ce", "linear_rank") and unit.fallback in (
        "source_rms_parameterization", "head_norm_parameterization"
    ):
        return None, unit.fallback
    if method == "affine_ce":
        a = torch.zeros_like(unit.b, requires_grad=True)
        b = torch.zeros_like(unit.b, requires_grad=True)

        def margin(graphs):
            return a.exp() * graphs.source_margin + b

        parameters = (a, b)
    else:
        u = (unit.s * unit.u if method == "free_norm_ce" else unit.u).clone().requires_grad_()
        b = unit.b.clone().requires_grad_()
        s = 1.0 if method == "free_norm_ce" else unit.s

        def margin(graphs):
            return central(graphs, s, u, b)

        parameters = (u,) if method == "linear_rank" else (u, b)
    optimizer = torch.optim.Adam(parameters, lr=settings["fit_lr"], weight_decay=0)
    for _ in range(settings["fit_steps"]):
        optimizer.zero_grad(set_to_none=True)
        logits = margin(fit_graphs)
        loss = rank_loss(logits, fit_y) if method == "linear_rank" else ce(logits, fit_y).mean()
        if not torch.isfinite(loss):
            return None, "nonfinite_fit_loss"
        loss.backward()
        optimizer.step()
        if method in ("linear_ce", "linear_rank"):
            with torch.no_grad():
                u.div_(u.norm())
    with torch.no_grad():
        if not all(torch.isfinite(p).all() for p in parameters):
            return None, "nonfinite_fit_parameters"
        if method == "affine_ce" and a.exp().item() <= 0:
            return None, "nonpositive_affine_scale"
        return margin(unit.target).detach(), None


def e0b(unit, y, fit, evaluation, settings):
    out = {"original": {"status": "original", **metrics(unit.target.source_margin[evaluation], y[evaluation])}}
    graphs, fit_y = unit.target.subset(fit), y[fit]
    for method in ("affine_ce", "linear_ce", "linear_rank", "free_norm_ce"):
        prediction, reason = diag_reference(unit, graphs, fit_y, settings, method)
        out[method] = ({"status": "unavailable", "reason": reason} if reason else {
            "status": "fitted",
            **compared(unit.target.source_margin[evaluation], prediction[evaluation], y[evaluation]),
            "diag_eval_prediction": prediction[evaluation].tolist(),
        })
    return out


def average(x):
    return x.double().mean().item() if x.numel() else None


def e1_diagnostics(unit, frozen, y, plan):
    if not frozen:
        return {}
    cfg, settings = plan["algorithm"], plan["diagnostic"]
    pairs, pool = unit.target_pairs, unit.target
    left_y, right_y = y[pairs[:, 0]], y[pairs[:, 1]]
    categories = {"positive_positive": (left_y == 1) & (right_y == 1),
                  "negative_negative": (left_y == 0) & (right_y == 0),
                  "positive_negative": left_y != right_y}
    old_gap = pair_scores(pool.source_margin, pairs)
    cross = categories["positive_negative"]
    order = old_gap * (left_y - right_y)
    wrong, correct = cross & (order < 0), cross & (order > 0)
    gaps = old_gap.abs()
    quantiles = torch.linspace(0, 1, settings["margin_gap_bins"] + 1, dtype=gaps.dtype)
    boundaries = gaps.quantile(quantiles)[1:-1]
    bins = torch.bucketize(gaps, boundaries)
    result = {}
    for name, candidate in frozen.items():
        u, b = unit.u.clone().requires_grad_(), unit.b.clone().requires_grad_()
        a = candidate["a"].clone().requires_grad_()
        original = candidate["responses"]
        current = responses(pool, unit.s, u, b, a)
        if not torch.equal(original, current.detach()):
            raise ArithmeticError("E1 stored responses disagree with frozen opponent")
        terms = discrepancy_terms(current, pairs, cfg)
        groups = {}
        for group, mask in categories.items():
            part = (terms * mask).mean()
            head_grad = loss_grad(part, u, b)
            da, = torch.autograd.grad(part, a, retain_graph=True)
            groups[group] = {"pairs": int(mask.sum()), "share": average(mask),
                             "weighted_dt": part.item(), "head_effective_grad_norm": head_grad.norm().item(),
                             "opponent_grad_norm": da.norm().item()}
        terms = terms.detach()
        strata = []
        for index in range(settings["margin_gap_bins"]):
            rows = torch.where(cross & (bins == index))[0]
            high_count = math.ceil(len(rows) * settings["high_disagreement_fraction"])
            high = rows[torch.argsort(terms[rows], stable=True, descending=True)[:high_count]]
            stratum = {"margin_gap_upper": boundaries[index].item() if index < len(boundaries) else None,
                       "pairs": len(rows), "high_pairs": len(high), "wrong_rate": average(wrong[rows]),
                       "high_wrong_rate": average(wrong[high]), "tie_rate": average(order[rows] == 0),
                       "high_tie_rate": average(order[high] == 0)}
            stratum["wrong_rate_lift"] = (stratum["high_wrong_rate"] - stratum["wrong_rate"]
                                         if len(rows) else None)
            strata.append(stratum)
        result[name] = {**candidate["summary"], "groups": groups, "gap_strata": strata,
                        "mean_dt_wrong_cross": average(terms[wrong]),
                        "mean_dt_correct_cross": average(terms[correct]),
                        "mean_dt_tied_cross": average(terms[cross & (order == 0)])}
    return result


def e2_diagnostics(unit, frozen, y, fit, evaluation, cfg):
    directions = dict(frozen.get("directions", {}))
    is_fit_available = len(fit) and y[fit].min() != y[fit].max()
    if frozen and is_fit_available:
        u, b = unit.u.clone().requires_grad_(), unit.b.clone().requires_grad_()
        fit_m, fit_y = central(unit.target.subset(fit), unit.s, u, b), y[fit]
        for name, value in (("ce_diagnostic_oracle", ce(fit_m, fit_y).mean()),
                            ("ranking_diagnostic_oracle", rank_loss(fit_m, fit_y))):
            g = loss_grad(value, u, b)
            directions[name] = {"gradient": g, "updates": budgets_for_gradient(unit, g, cfg)}
    result = {}
    old = unit.target.source_margin
    oracles = ("ce_diagnostic_oracle", "ranking_diagnostic_oracle")
    for name in E2_METHODS:
        is_oracle = name in oracles
        if name not in directions:
            status = "fallback" if not frozen else "diagnostic_fit_requires_both_classes"
            result[name] = {"status": status, "updates": [{"budget": x, "status": status} for x in cfg["budgets"]]}
            continue
        direction = directions[name]
        g = direction["gradient"]
        out = {"status": "available", "effective_gradient_norm": g.norm().item(), "updates": [],
               "effective_gradient_cosines": {
                   oracle: cosine(g, directions[oracle]["gradient"], cfg["eps"]) if oracle in directions else None
                   for oracle in oracles}}
        for trial in direction["updates"]:
            item = {k: v for k, v in trial.items() if k not in ("prediction", "affine_prediction")}
            if trial["status"] == "matched":
                roles = {"diag_eval": evaluation}
                if not is_oracle:
                    roles["target"] = slice(None)
                for role, rows in roles.items():
                    item[role] = compared(old[rows], trial["prediction"][rows], y[rows])
                    item[f"{role}_affine"] = compared(old[rows], trial["affine_prediction"][rows], y[rows])
                if is_oracle:
                    item["diag_eval_prediction"] = trial["prediction"][evaluation].tolist()
                    item["diag_eval_affine_prediction"] = trial["affine_prediction"][evaluation].tolist()
            out["updates"].append(item)
        result[name] = out
    return {"source_dt_effective_cosine": frozen.get("source_dt_effective_cosine"), "directions": result}


def e3_scores(unit, frozen, y):
    out = {}
    for name, method in frozen.items():
        target, validation = (method["prediction"][k] for k in ("target", "validation"))
        snapshots = {}
        for step, snapshot in method["snapshots"].items():
            snapshots[step] = {
                **{k: v for k, v in snapshot.items() if k not in ("prediction", "u", "b")},
                "source_val": metrics(snapshot["prediction"]["validation"], unit.y_val),
                "target": metrics(snapshot["prediction"]["target"], y),
            }
        trajectory = method["trajectory"]
        var_steps = sum(record["var_loss"] > 0 for record in trajectory)
        opponents = [record["opponent"] for record in trajectory if record["opponent"]]
        out[name] = {
            "status": method["status"], "reason": method.get("reason"), "failure": method.get("failure"),
            "target": compared(unit.target.source_margin, target, y),
            "source_val": compared(unit.validation.source_margin, validation, unit.y_val),
            "target_margin_variance": variance(target).item(),
            "source_val_margin_variance": variance(validation).item(),
            "source_val_predicted_positive_rate": (validation > 0).double().mean().item(),
            "target_margin_change_rms": (target - unit.target.source_margin).square().mean().sqrt().item(),
            "var_activated": method["var_activated"], "var_active_steps": var_steps,
            "steps": len(trajectory), "snapshots": snapshots,
            "source_scaled_fraction": float(np.mean([x["source_scaled"] for x in opponents])) if opponents else None,
            "source_at_budget_fraction": float(np.mean([x["source_at_budget"] for x in opponents])) if opponents else None,
            "inner_seconds": method["inner_seconds"], "total_seconds": method["total_seconds"],
        }
    return out


def score_unit(payload, target_y, plan):
    unit, identity, frozen = payload["unit"], payload["identity"], payload["blind"]
    y = tensor(target_y)
    if y.shape != unit.target.old.shape or not torch.isin(y, y.new_tensor([0, 1])).all():
        raise ValueError("invalid target labels")
    fit, evaluation = diagnostic_split(target_y, seeded(plan, "diagnostic_split", (identity[2],)))
    settings = plan["diagnostic"]
    return {
        "seed": identity[0], "source": identity[1], "target": identity[2],
        "checkpoint": payload["checkpoint"], "fallback": unit.fallback,
        "source_fit_count": len(unit.y), "source_val_count": len(unit.y_val),
        "blind_trajectory_file": f"results/blind/seed{identity[0]}_M{identity[1]}_M{identity[2]}.pt",
        "diag_fit_ids": payload["target_ids"][fit].tolist(),
        "diag_eval_ids": payload["target_ids"][evaluation].tolist(),
        "e0a": frozen["e0a"], "e0b": e0b(unit, y, fit, evaluation, settings),
        "e1": e1_diagnostics(unit, frozen["e1"], y, plan),
        "e2": e2_diagnostics(unit, frozen["e2"], y, fit, evaluation, plan["algorithm"]),
        "e3": e3_scores(unit, frozen["e3"], y),
    }


def descriptive(values):
    values = [x for x in values if x is not None]
    if not values:
        return {"n": 0, "mean": None, "seed_sd": None}
    return {"n": len(values), "mean": float(np.mean(values)),
            "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def row_metric(row, method, metric):
    entry = row["e3"].get(method)
    return None if entry is None else entry["target"][metric]


def group_directions(rows):
    directions = {}
    for row in rows:
        directions.setdefault((row["source"], row["target"]), []).append(row)
    return directions


def paired_summary(rows, control, metric, plan):
    settings = plan["diagnostic"]
    deltas = []
    for row in rows:
        main, other = (row_metric(row, k, metric) for k in ("B7", control))
        if main is not None and other is not None:
            deltas.append({**{k: row[k] for k in ("seed", "source", "target", "checkpoint")},
                           "delta": main - other})
    by_direction = group_directions(deltas)
    by_cluster = {}
    for row in deltas:
        by_cluster.setdefault(row["checkpoint"], []).append(row)
    means = [np.mean([r["delta"] for r in group]) for group in by_direction.values()]
    oriented = (-1 if metric == "nll" else 1) * np.asarray(means)
    tol = settings["win_tolerance"]
    interval = None
    if len(by_cluster) >= 2:
        groups = list(by_cluster.values())
        # Keep each preregistered source and its directions represented in each
        # replicate. Resample whole checkpoint clusters within each source.
        keys = sorted(by_direction)
        counts = np.zeros((len(groups), len(keys)), dtype=int)
        totals = np.zeros_like(counts, dtype=float)
        for i, group in enumerate(groups):
            for r in group:
                j = keys.index((r["source"], r["target"]))
                counts[i, j] += 1
                totals[i, j] += r["delta"]
        rng = np.random.default_rng(plan["rng"]["bootstrap"])
        strata = {}
        for index, group in enumerate(groups):
            strata.setdefault(group[0]["source"], []).append(index)
        draw = np.concatenate([
            rng.choice(indices, size=(settings["bootstrap_replicates"], len(indices)), replace=True)
            for indices in strata.values()
        ], axis=1)
        counts, totals = counts[draw].sum(axis=1), totals[draw].sum(axis=1)
        complete = (counts > 0).all(axis=1)
        if complete.any():
            estimates = (totals[complete] / counts[complete]).mean(axis=1)
            interval = np.quantile(estimates, [0.025, 0.975]).tolist()
    return {
        "n_units": len(deltas), "n_directions": len(means), "n_source_checkpoints": len(by_cluster),
        "macro_mean_delta": float(np.mean(means)) if means else None,
        "cluster_bootstrap_95": interval,
        "wins": int((oriented > tol).sum()), "ties": int((abs(oriented) <= tol).sum()),
        "losses": int((oriented < -tol).sum()),
        "direction_deltas": {f"M{s}->M{t}": descriptive([r["delta"] for r in group])
                             for (s, t), group in by_direction.items()},
    }


def aggregate(rows, plan, digest):
    methods = [*E3_METHODS]
    if any("B1_var" in row["e3"] for row in rows):
        methods.append("B1_var")
    metric_names = ("acc", "auc", "nll")
    groups = {"all": rows,
              "upscale": [r for r in rows if r["source"] > r["target"]],
              "downscale": [r for r in rows if r["source"] < r["target"]]}
    groups.update({f"source_M{s}": [r for r in rows if r["source"] == s] for s in plan["domains"]})
    tasks = group_directions(rows)
    result = {
        "schema": 1, "blind_sha256": digest, "unit_count": len(rows),
        "protocol": plan["protocol"],
        "units": rows, "primary_metric": "acc", "e2_main_budget": plan["algorithm"]["main_budget"],
        "fallbacks": dict(Counter(row["fallback"] for row in rows if row["fallback"])),
        "status_by_method": {method: dict(Counter(r["e3"][method]["status"] for r in rows if method in r["e3"]))
                             for method in methods},
        "e1_source_at_budget_fraction": {
            name: {
                "n": len(summaries), "bound": float(np.mean([s["source_at_budget"] for s in summaries])),
                "scaled": float(np.mean([s["source_scaled"] for s in summaries])),
            }
            for name in sorted({name for r in rows for name in r["e1"]})
            if (summaries := [r["e1"][name] for r in rows if name in r["e1"]])
        },
        "timing_seconds": {m: {k: sum(r["e3"][m][k] for r in rows if m in r["e3"])
                               for k in ("inner_seconds", "total_seconds")} for m in methods},
        "directions": {
            f"M{s}->M{t}": {m: {k: descriptive([row_metric(r, m, k) for r in group])
                               for k in metric_names} for m in methods}
            for (s, t), group in tasks.items()
        },
        "macro_metrics": {
            name: {
                m: {k: descriptive([descriptive([row_metric(r, m, k) for r in task])["mean"]
                                    for task in group_directions(group).values()])["mean"]
                    for k in metric_names} for m in methods
            } for name, group in groups.items()
        },
        "paired_B7_minus": {
            name: {m: {k: paired_summary(group, m, k, plan) for k in metric_names}
                   for m in methods if m != "B7"}
            for name, group in groups.items()
        },
    }
    benchmark = plan["disrfm_table22"]
    published = benchmark["directions"]
    reference = {k: benchmark[k] for k in ("source", "url", "metric", "runs", "macro_mean_pct")}

    def gaps(accuracy, means):
        return {name: None if accuracy is None else 100 * accuracy - value for name, value in means.items()}

    reference["directions"] = {
        direction: {
            "published": published[direction],
            "gap_pp": {m: gaps(scores[m]["acc"]["mean"],
                               {name: row["mean_pct"] for name, row in published[direction].items()})
                       for m in methods},
        } for direction, scores in result["directions"].items() if direction in published
    }
    if result["directions"].keys() == published.keys():
        reference["macro_gap_pp"] = {
            m: gaps(result["macro_metrics"]["all"][m]["acc"], benchmark["macro_mean_pct"]) for m in methods
        }
    result["disrfm_table22"] = reference
    return result


def report(result):
    def number(value, digits=4):
        return "—" if value is None else f"{value:.{digits}f}"

    def percent(value):
        return None if value is None else 100 * value

    lines = ["# SCDA S1 实验台账", "", f"盲封存 SHA-256 `{result['blind_sha256']}`。",
             f"迁移单元 {result['unit_count']}。主指标 Accuracy %。E2 主预算 {result['e2_main_budget']:.2f}。",
             "目标域完整无标签特征参与传导适配。诊断标签在封存后分层为互斥的拟合与评价名单。",
             "", "## E0–E2 单元摘要", "",
             "| 单元 | E0-a | E0-b 线性 CE ΔAUC | E0-b 排序 ΔAUC | E1 规模对手 Δ偏好 | "
             "E1 规模对手严格翻转率 | E2 完整主预算 ΔACC / ΔAUC（诊断评价，百分点） |",
             "|---|---|---:|---:|---:|---:|---|"]
    for row in result["units"]:
        name = f"{row['seed']} M{row['source']}→M{row['target']}"
        opponent = row["e1"].get("scale_0", {})
        update = next((u for u in row["e2"]["directions"]["scda_full"]["updates"]
                       if u["budget"] == result["e2_main_budget"]), {})
        diag = update.get("diag_eval", {})
        lines.append(f"| {name} | {row['e0a']['status']} | "
                     f"{number(row['e0b']['linear_ce'].get('delta_auc'))} | "
                     f"{number(row['e0b']['linear_rank'].get('delta_auc'))} | "
                     f"{number(opponent.get('dt'))} | {number(opponent.get('strict_flip_rate'))} | "
                     f"{number(percent(diag.get('delta_acc')))} / {number(percent(diag.get('delta_auc')))} |")
    lines += ["", "## E3 方向 Accuracy %（种子均值 ± 样本标准差）", ""]
    methods = list(result["status_by_method"])
    lines += ["| 方向 | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for direction, row in result["directions"].items():
        cells = [f"{number(percent(row[m]['acc']['mean']))} ± {number(percent(row[m]['acc']['seed_sd']))}"
                 for m in methods]
        lines.append("| " + " | ".join([direction, *cells]) + " |")
    benchmark = result["disrfm_table22"]
    references = sorted(benchmark["macro_mean_pct"])
    lines += ["", "## DisRFM Table 22 Accuracy 对照", "",
              f"DisRFM 的方向结果汇总 {benchmark['runs']} 次独立运行。差值为 SCDA Accuracy % 减已发表均值（百分点）。"
              f" [{benchmark['source']}]({benchmark['url']})", "",
              "| 方向 | 方法 | SCDA Accuracy % | " + " | ".join(f"Δ {m}" for m in references) + " |",
              "|---|---|---:|" + "---:|" * len(references)]
    if "macro_gap_pp" in benchmark:
        for m in methods:
            accuracy = number(percent(result["macro_metrics"]["all"][m]["acc"]))
            cells = [number(benchmark["macro_gap_pp"][m][name]) for name in references]
            lines.append("| " + " | ".join(["12 方向宏均值", m, accuracy, *cells]) + " |")
    for direction, comparison in benchmark["directions"].items():
        for m in methods:
            accuracy = number(percent(result["directions"][direction][m]["acc"]["mean"]))
            cells = [number(comparison["gap_pp"][m][name]) for name in references]
            lines.append("| " + " | ".join([direction, m, accuracy, *cells]) + " |")
    lines += ["", "## E3 B7 配对 Accuracy 增量（百分点）", "",
              "| 分组 | 参照 | 单元 | 方向 | 源检查点 | 平均增量 | 95% 聚类区间 | 胜 / 平 / 负 |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for group, group_rows in result["paired_B7_minus"].items():
        for method, scores in group_rows.items():
            row = scores["acc"]
            interval = row["cluster_bootstrap_95"]
            interval = "—" if interval is None else "–".join(number(percent(value)) for value in interval)
            lines.append(f"| {group} | {method} | {row['n_units']} | {row['n_directions']} | "
                         f"{row['n_source_checkpoints']} | {number(percent(row['macro_mean_delta']))} | {interval} | "
                         f"{row['wins']} / {row['ties']} / {row['losses']} |")
    lines += ["", "各单元的 E0–E3 台账、AUC、NLL、源验证、回退与失败记录见 `results_aggregate.json`。",
              "各单元的 `blind_trajectory_file` 指向封存的逐步轨迹，含内层候选与外层诊断。", ""]
    return "\n".join(lines)
