"""Produce the quantitative tables and apply the preregistered decision matrix."""
from diag_common import finite_mean


def number(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "—"


def interval(value):
    if value is None:
        return "—"
    return f"[{number(value[0])}, {number(value[1])}]"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(row) + " |" for row in rows]])


def paired(result, contrast, metric, stratum="macro"):
    return result["paired"][contrast][metric]["strata"][stratum]


def format_report(phase1, phase2):
    d1 = phase1["D1"]
    d2 = phase1["D2"]["strata"]["macro"]
    d3 = phase1["D3b"]["directions"]["M3->M0"]
    m3_audit = phase1["D3b"]["strata"]["source_M3"]
    m3_drift = phase1["D3a"]["M3->M0"]
    eta = d1["eta_dec"]
    median = d1["margin_shifts"]["abs_C_minus_B"]["median"]
    d2_gap = d2["C_minus_B"]["mean"]
    d2_cos = d2["similarity"].get("B_vs_C.cosine", {}).get("mean")

    gradient_cosines = [row["rec1_rec2"] for result in phase2["variants"].values()
                        for epochs in result["probe_cosines_by_arm_and_epoch"].values() for row in epochs.values()]
    gradient_cos = finite_mean(gradient_cosines)
    evidence = [
        table(["D1/D2 measure", "Estimate", "95% CI"],
              [("D1 target B/C decision energy fraction", number(eta), "—"),
               ("D1 median absolute C−B margin", number(median), "—"),
               ("D2 A recovery MSE", number(d2["mse"]["A"]), "—"),
               ("D2 B recovery MSE", number(d2["mse"]["B"]), "—"),
               ("D2 C recovery MSE", number(d2["mse"]["C"]), "—"),
               ("D2 C−B recovery MSE", number(d2_gap), interval(d2["C_minus_B"]["ci95"])),
               ("D2 masked B/C residual cosine", number(d2_cos), "—"),
               ("E2 rec1/rec2 gradient cosine across reported probes", number(gradient_cos), "—")]),
        table(["M3→M0 method", "Spearman node count vs mean logit", "Spearman node count vs max logit",
               "Q4 predicted positive", "Q4 true positive", "Q4 ACC (%)"],
              [(method,
                *[number(finite_mean(row["correlations"][method]["nodes"][f"{branch}_logit"]["spearman"]
                                    for row in m3_drift)) for branch in ("mean", "max")],
                *[number(d3[method]["buckets"]["Q4"][field])
                  for field in ("predicted_positive_rate", "true_positive_rate", "ACC")])
               for method in ("A", "B", "C")]),
        table(["Source M3 method", "AUC (%)", "NLL", "Correct absolute margin", "Incorrect absolute margin",
               "Correct NLL", "Incorrect NLL", "Optimal-temperature NLL"],
              [(method, number(row["overall"]["AUC"]), number(row["overall"]["NLL"]),
                *[number(row["calibration"][bucket]["mean_abs_margin"]) for bucket in ("correct", "incorrect")],
                *[number(row["calibration"][bucket]["NLL"]) for bucket in ("correct", "incorrect")],
                number(row["calibration"]["temperature_scaled"]["optimal_NLL"]))
               for method, row in m3_audit.items()]),
        table(["Source M3 frozen readout", "ACC (%)", "AUC (%)", "NLL"],
              [(name.replace("|", "\\|"), *(number(metrics[key]) for key in ("ACC", "AUC", "NLL")))
               for name, metrics in phase1["D3c"]["strata"]["source_M3"].items()]),
    ]

    rows, e2, e3 = [], [], []
    for name, result in phase2["variants"].items():
        for contrast in (key for key in ("B_minus_B_v1", "C_minus_A", "C_minus_B") if key in result["paired"]):
            acc, auc, nll = (paired(result, contrast, metric) for metric in ("ACC", "AUC", "NLL"))
            rows.append((name, contrast, number(acc["mean"]), interval(acc["ci95"]),
                         number(auc["mean"]), interval(auc["ci95"]), number(nll["mean"]), interval(nll["ci95"])))
            if contrast != "C_minus_B":
                continue
            acc_ci, auc_ci = acc["ci95"], auc["ci95"]
            if name.startswith(("scan_", "target_only_rec_")) and (
                acc["mean"] is not None and acc["mean"] >= 0.50 and acc_ci and acc_ci[0] > 0
                and not acc["losses"] and auc_ci and auc_ci[0] >= 0
            ):
                e2.append(name)
            if name.startswith("E3_") and acc_ci and acc_ci[0] > 0:
                e3.append(name)
    evidence.append(table(["Pilot variant", "Contrast", "ACC (pp)", "95% CI", "AUC (pp)", "95% CI", "NLL", "95% CI"], rows))

    h1 = eta is not None and eta < 0.08 and median is not None and median < 0.05
    h2 = (d2_gap is not None and abs(d2_gap) < 0.01 and d2_cos is not None and d2_cos > 0.98
          and bool(gradient_cosines) and all(value is not None and value > 0.90 for value in gradient_cosines))
    conclusions = [
        ("- D1 meets the nullspace criterion. The next design should constrain write-back to a decision-relevant "
         "interface or act directly on readout weights." if h1 else
         "- D1 does not establish the preregistered nullspace criterion."),
        ("- D2 and E2 meet the local recovery equivalence criterion. The next objective should measure graph "
         "scale or global composition." if h2 else
         "- D2 and E2 do not establish local recovery equivalence across the reported measurements."),
        "- D3 shows the size associations, Q4 prediction balance, and confidence breakdown above. "
        "Use their joint pattern when assessing scale-adaptive pooling or readout calibration.",
    ]
    ablations = phase2["variants"]
    if all(name in ablations for name in ("B0_ce_only", "B_node_mlp_ce", "B_node_mlp_rec")):
        b0_down, b0_m3 = (paired(ablations["B0_ce_only"], "B_minus_B_v1", "ACC", stratum)
                           for stratum in ("downscale", "source_M3"))
        nodes = [paired(ablations[name], "B_minus_B_v1", "ACC", "downscale")
                 for name in ("B_node_mlp_ce", "B_node_mlp_rec")]
        conclusions.append("- E1 estimated B0−B_v1 at " + number(b0_down["mean"]) + " pp ACC on downscale and "
                           + number(b0_m3["mean"]) + " pp for source M3. The downscale node-MLP intervals were "
                           + " and ".join(interval(row["ci95"]) for row in nodes)
                           + ". Intervals spanning zero leave the magnitude or direction unresolved.")
    if e2:
        conclusions.append("- E2 cleared the positive target-effect criterion for " + ", ".join(e2)
                           + ". Confirm these effects over all 12 directions before changing the design.")
    else:
        conclusions.append("- E2 did not meet the positive target-effect criterion in the scored pilot.")
    if e3:
        conclusions.append("- E3 C−B ACC was positive with intervals above zero for " + ", ".join(e3)
                           + ". Decision-subspace recovery warrants confirmation.")
    elif any(name.startswith("E3_") for name in ablations):
        conclusions.append("- The scored E3 variants did not establish a positive C−B ACC effect.")
    else:
        conclusions.append("- E3 has no scored pilot result.")
    candidates = phase2["full_confirmation_candidates"]
    conclusions.append("- Full-grid confirmation candidates from the 0.40 pp direction-consistency screen "
                       + (", ".join(candidates) if candidates else "were absent") + ".")
    return "# GraphCPF-v1 diagnostic report\n\n" + "\n\n".join(evidence) + "\n\n## Interpretation\n\n" + "\n".join(conclusions) + "\n"
