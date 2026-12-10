"""Generate the scored report from the independently reproducible aggregate."""
from graphcpf_protocol import MODELS
from graphcpf_score import METRICS, PILOT_B, direction_name


def fmt(value):
    return "—" if value is None else f"{value:.6g}"


def interval(summary):
    return "—" if summary["ci95"] is None else " to ".join(map(fmt, summary["ci95"]))


def wtl(summary):
    return "/".join(str(summary[key]) for key in ("wins", "ties", "losses"))


def table(lines, columns, data):
    lines.extend(["", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in data)
    lines.append("")


def stats_cell(row):
    return " / ".join(fmt(row[key]) for key in ("mean", "median", "p90"))


def unit_id(row):
    return f"{direction_name(row['source'], row['target'])} seed {row['seed']}"


def render_report(digest, result, diagnostic):
    lines = [
        "# GraphCPF-v2-noedge · Mutagenicity Edge Shift", "", f"Blind SHA-256 `{digest}`", "",
        f"{len(result['units'])} unit pairs. ACC and ROC-AUC are in percent and NLL is in nats. "
        "The strata weight directions equally. Seeds receive equal weight within a direction.", "",
        f"Paired percentile intervals use {result['bootstrap_replicates']:,} bootstrap draws of source checkpoints. "
        "Seeds are resampled within each source, retaining all paired targets. W/T/L means wins, ties and losses. "
        "NLL decreases count as wins. Historical comparisons use archived uncalibrated logits.", "",
        "Projection and swap scores use the frozen Mean margin. The DisRFM Table 22 results use a different protocol.",
    ]
    for scope, summary in result["strata"].items():
        lines.extend(["", f"## {scope} ({summary['direction_count']} directions)"])
        table(lines, ("Model", *METRICS, "Directions"),
              ((name, *(fmt(metrics[k]) for k in METRICS), summary["metric_direction_count"][name])
               for name, metrics in summary["metrics"].items()))
        table(lines, ("Paired contrast", "Metric", "Mean", "95% CI", "Direction W/T/L", "Unit W/T/L"),
              ((name, metric, fmt(row["mean"]), interval(row), wtl(row), wtl(row["unit_counts"]))
               for name, metrics in summary["deltas"].items() for metric, row in metrics.items()
               if row["mean"] is not None))
        table(lines, ("DisRFM reference", "Published ACC", "C_no_edge ACC gap (pp)", "95% CI",
                      "Direction W/T/L", "Unit W/T/L"),
              ((name, fmt(row["published_acc_pct"]), fmt(row["mean"]), interval(row),
                wtl(row), wtl(row["unit_counts"]))
               for name, row in summary["C_no_edge_disrfm_gap_acc_pp"].items()))
        target = diagnostic["target_conditional_mse"][scope]
        table(lines, ("Target MSE", *target["mse"]), [("Mean", *(fmt(v) for v in target["mse"].values()))])
        table(lines, ("Paired MSE", "Mean", "95% CI", "Marginal reduction fraction"),
              ((key, fmt(entry["paired"]["mean"]), interval(entry["paired"]),
                fmt(entry["target_marginal_reduction_share"])) for key, entry in target["pairs"].items()))

    records = diagnostic["units"]
    lines.extend(["", "## Historical replay and zero initialization", "",
                  "Replay is checked on maximum absolute raw-logit error. The pilot columns give new minus "
                  "historical B_no_edge scores for the same unit and target graphs."])
    pilot_deltas = {unit_id(row): row["deltas"]["B_no_edge − historical B_no_edge"]
                    for row in result["units"] if PILOT_B in row["metrics"]}
    table(lines, ("Unit", "A_mu replay max", "B_2 replay max", "C_2 replay max", "Initial B/C max",
                  "Pilot B replay max", "Pilot ACC Δ", "Pilot AUC Δ", "Pilot NLL Δ"),
          ((unit_id(row), *(fmt(row["diagnostics"]["historical_replay_max_logit_error"][name])
                            for name in ("A_mu", "B_2", "C_2")),
            "/".join(fmt(value) for value in row["diagnostics"]["zero_init_max_logit_error"].values()),
            fmt(row["diagnostics"].get("historical_pilot_B_max_logit_error")),
            *(fmt(pilot_deltas.get(unit_id(row), {}).get(metric)) for metric in METRICS))
           for row in records))
    lines.extend(["## Swap margin diagnostics", "",
                  "The absolute-margin cells show mean / median / P90 relative to B_2. "
                  "The signed effect cells show the graph mean."])
    table(lines, ("Unit", "B_2", "w_B_r_C", "w_C_r_B", "C_2", "Representation at w_B",
                  "Representation at w_C", "Weight at r_B", "Weight at r_C", "Interaction"),
          ((unit_id(row), *(stats_cell(row["diagnostics"]["swap_abs_margin_vs_B_2"][name])
                            for name in ("B_2", "w_B_r_C", "w_C_r_B", "C_2")),
            *(fmt(row["diagnostics"]["swap_signed_margin_effect"][name]["mean"]) for name in (
                "representation_at_w_B", "representation_at_w_C", "weight_at_r_B", "weight_at_r_C",
                "interaction_at_B_2"))) for row in records))
    lines.extend(["## Relationship collapse and weight diagnostics", "",
                  "Collapse uses graphs with at least two incident nodes and excludes undefined cosines and "
                  "relative L2 values. The collapse cells show mean / median / P90."])
    table(lines, ("Unit", "Domain", "Valid graphs", *(f"{model} cosine with variance" for model in MODELS),
                  "No-edge B/C cosine", "No-edge relative L2"),
          ((unit_id(row), domain, row["diagnostics"]["valid_graphs"][f"{domain}_n_ge_2"],
            *(stats_cell(data["variance_cosine"][name]) for name in MODELS),
            stats_cell(data["noedge_B_C_cosine"]), stats_cell(data["noedge_C_minus_B_relative_l2"]))
           for row in records for domain, data in row["diagnostics"]["variance_collapse"].items()))
    table(lines, ("Unit", "Model", "Weight L2", "Source constant bias", "Absolute relation margin"),
          ((unit_id(row), name, fmt(data["weight_l2"][name]), fmt(data["source_constant_bias"][name]),
            stats_cell(data["target_abs_relation_margin"][name]))
           for row in records for data in (row["diagnostics"]["margin_transfer"],) for name in MODELS))
    table(lines, ("Unit", "B_2/C_2 weight cosine", "No-edge B/C weight cosine", "B_2/C_2 absolute margin change",
                  "No-edge B/C absolute margin change"),
          ((unit_id(row), *(fmt(data["weight_cosine"][key]) for key in ("C_2", "C_no_edge")),
            *(stats_cell(data["target_abs_C_minus_B_margin"][key]) for key in ("C_2", "C_no_edge")))
           for row in records for data in (row["diagnostics"]["margin_transfer"],)))
    lines.extend(["## Same-target conditional MSE", "",
                  "The same target graphs with at least one incident node enter every model's MSE. "
                  "The table cells show mean / median / P90."])
    table(lines, ("Unit", "Target graphs", "A_mu", *MODELS, "C_2 − B_2", "C_no_edge − B_no_edge"),
          ((unit_id(row), data["valid_graphs"]["target_n_ge_1"],
            *(stats_cell(data["target_conditional_mse"][name]) for name in ("A_mu", *MODELS)),
            *(stats_cell(data["target_paired_conditional_mse"][name])
              for name in ("C_2_minus_B_2", "C_no_edge_minus_B_no_edge")))
           for row in records for data in (row["diagnostics"],)))
    lines.extend(["## Projection diagnostics", "",
                  "Cells show mean / median / P90. Graphs with fewer than two incident nodes have zero alpha "
                  "and zero parallel and perpendicular components. The constant offset applies to every graph. "
                  "Energy fractions divide by relationship energy plus 1e-12."])
    table(lines, ("Unit", "Domain", "Model", "Alpha", "Parallel energy fraction", "Perpendicular energy fraction",
                  "Absolute parallel margin", "Absolute perpendicular margin", "Absolute constant margin"),
          ((unit_id(row), domain, model, *(stats_cell(data[key]) for key in (
              "alpha", "parallel_energy_fraction", "perpendicular_energy_fraction", "abs_parallel_margin",
              "abs_perpendicular_margin", "abs_constant_margin")))
           for row in records for domain, models in row["diagnostics"]["projection"].items()
           for model, data in models.items()))
    table(lines, ("Unit", "C model", "Absolute paired parallel change", "Absolute paired perpendicular change",
                  "Absolute paired constant change"),
          ((unit_id(row), model, *(stats_cell(data[key]) for key in ("parallel", "perpendicular", "constant")))
           for row in records for model, data in row["diagnostics"]["projection_paired_target_abs_margin"].items()))
    return "\n".join(lines).encode()

