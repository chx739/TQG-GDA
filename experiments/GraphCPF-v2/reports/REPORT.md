# GraphCPF-v2 Mutagenicity Edge Shift

Blind SHA-256 `a6dc7bed62daa86df2adc1c950880ad7e23e89d3e518cc9fcfb21cce7536eebb`

ACC and ROC-AUC are percentages. NLL is in nats. The macro average weights directions equally.

| Model | Macro ACC | Macro ROC-AUC | Macro NLL |
| --- | ---: | ---: | ---: |
| A_0 | 70.8383 | 77.0957 | 1.0943 |
| A_mu | 71.5428 | 78.2335 | 0.6354 |
| B_var | 72.0270 | 78.5833 | 0.7078 |
| B_2 | 72.5805 | 78.8547 | 0.6712 |
| C_2 | 72.7497 | 79.0036 | 0.6724 |
| B_no_edge | 68.4036 | 74.9917 | 0.7469 |

B_no_edge uses the four registered pilot directions.

| Direction | A_0 | A_mu | B_var | B_2 | C_2 | B_no_edge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0->M1 | 76.3223 | 77.0295 | 76.9988 | 77.6445 | 77.6753 | — |
| M0->M2 | 71.4637 | 72.4785 | 73.3087 | 73.9237 | 73.6162 | — |
| M0->M3 | 66.4209 | 68.6022 | 68.3257 | 68.6022 | 68.6636 | 68.6329 |
| M1->M0 | 73.2165 | 74.4465 | 74.0160 | 74.5387 | 74.5080 | 75.2153 |
| M1->M2 | 77.7983 | 76.1685 | 76.5990 | 77.2755 | 77.2140 | — |
| M1->M3 | 65.3763 | 66.7588 | 66.9739 | 67.2811 | 66.9739 | — |
| M2->M0 | 70.9102 | 75.3383 | 75.3998 | 76.1378 | 75.9840 | — |
| M2->M1 | 81.5806 | 80.2891 | 80.6273 | 81.7958 | 81.7036 | — |
| M2->M3 | 70.4762 | 69.8310 | 70.9370 | 70.3533 | 70.1997 | — |
| M3->M0 | 59.8708 | 63.4994 | 63.3456 | 64.0529 | 65.7749 | 64.4526 |
| M3->M1 | 63.1304 | 62.1156 | 64.2066 | 64.7294 | 66.1132 | 65.3137 |
| M3->M2 | 73.4932 | 71.9557 | 73.5855 | 74.6310 | 74.5695 | — |

## Paired accuracy changes (pp)

| Contrast | Mean | 95% checkpoint bootstrap CI | Win / tie / loss |
| --- | ---: | --- | --- |
| Delta_target | 0.1692 | 0.0667 to 0.2793 | 4 / 0 / 8 |
| Delta_overall_mu | 1.2069 | 0.7970 to 1.6527 | 12 / 0 / 0 |
| Delta_overall_0 | 1.9114 | 1.6500 to 2.2009 | 10 / 0 / 2 |
| Delta_source_mean | 0.7045 | 0.3843 to 1.0017 | 7 / 0 / 5 |
| Delta_var | 0.4842 | 0.1281 to 0.8070 | 8 / 0 / 4 |
| Delta_cond_vs_var | 0.5535 | 0.0949 to 1.1609 | 11 / 0 / 1 |
| Delta_edge | -0.4228 | -0.8533 to -0.1461 | 0 / 0 / 4 |

## Public DisRFM Table 22 macro ACC gaps (pp)

The reference results use a different backbone.

| Model | DisRFM-E | DisRFM-H | DisRFM-S |
| --- | ---: | ---: | ---: |
| A_0 | -2.0784 | -3.4784 | -3.8450 |
| A_mu | -1.3739 | -2.7739 | -3.1406 |
| B_2 | -0.3362 | -1.7362 | -2.1028 |
| C_2 | -0.1670 | -1.5670 | -1.9337 |

## Unlabeled diagnostics

Target condition MSE is evaluated on graphs with edges.

- A_mu 1.1029
- B_2 0.2686
- C_2 0.2218
- B_no_edge 0.2840

Per-unit diagnostics and stratified bootstrap intervals are in `diagnostic_summary.json`.
Per-unit metrics, per-direction seed variability and all stratified contrasts are in `results_aggregate.json`.
