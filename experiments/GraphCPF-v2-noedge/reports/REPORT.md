# GraphCPF-v2-noedge · Mutagenicity Edge Shift

Blind SHA-256 `d2fe08d98c5df2f07344cae80ffe7b90819e1a8518931032afdd666efca4ae55`

36 unit pairs. ACC and ROC-AUC are in percent and NLL is in nats. The strata weight directions equally. Seeds receive equal weight within a direction.

Paired percentile intervals use 2,000 bootstrap draws of source checkpoints. Seeds are resampled within each source, retaining all paired targets. W/T/L means wins, ties and losses. NLL decreases count as wins. Historical comparisons use archived uncalibrated logits.

Projection and swap scores use the frozen Mean margin. The DisRFM Table 22 results use a different protocol.

## all (12 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 70.8383 | 77.0957 | 1.09429 | 12 |
| A_mu | 71.5428 | 78.2335 | 0.63543 | 12 |
| B_var | 72.027 | 78.5833 | 0.707844 | 12 |
| B_2 | 72.5805 | 78.8547 | 0.671249 | 12 |
| C_2 | 72.7497 | 79.0036 | 0.672356 | 12 |
| B_no_edge | 72.8188 | 79.0569 | 0.670574 | 12 |
| C_no_edge | 72.952 | 79.1631 | 0.672736 | 12 |
| w_B_r_C | 72.8061 | 79.0135 | 0.671879 | 12 |
| w_C_r_B | 72.4088 | 78.8429 | 0.672183 | 12 |
| B_2_parallel | 72.4012 | 78.4673 | 0.686444 | 12 |
| B_2_perpendicular | 71.1099 | 78.313 | 0.63569 | 12 |
| B_2_constant | 71.5377 | 78.2335 | 0.636324 | 12 |
| C_2_parallel | 72.396 | 78.5026 | 0.689243 | 12 |
| C_2_perpendicular | 71.6044 | 78.4823 | 0.631883 | 12 |
| C_2_constant | 71.5556 | 78.2335 | 0.636154 | 12 |
| B_no_edge_parallel | 72.5011 | 78.5024 | 0.688534 | 12 |
| B_no_edge_perpendicular | 71.2251 | 78.5154 | 0.635522 | 12 |
| B_no_edge_constant | 71.5197 | 78.2335 | 0.636417 | 12 |
| C_no_edge_parallel | 72.5446 | 78.5517 | 0.692041 | 12 |
| C_no_edge_perpendicular | 71.5634 | 78.6103 | 0.631537 | 12 |
| C_no_edge_constant | 71.5274 | 78.2335 | 0.636329 | 12 |
| B_no_edge_historical | 68.4036 | 74.9917 | 0.746945 | 4 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.133277 | 0.0256863 to 0.225502 | 5/0/7 | 14/5/17 |
| C_no_edge − B_no_edge | AUC | 0.10623 | 0.0501856 to 0.158355 | 3/0/9 | 15/0/21 |
| C_no_edge − B_no_edge | NLL | 0.00216199 | 3.23691e-05 to 0.00404549 | 3/0/9 | 8/0/28 |
| B_2 − B_no_edge | ACC | -0.238261 | -0.394551 to -0.0922391 | 2/0/10 | 14/0/22 |
| B_2 − B_no_edge | AUC | -0.202187 | -0.290648 to -0.118748 | 0/0/12 | 4/0/32 |
| B_2 − B_no_edge | NLL | 0.000675702 | -0.0011762 to 0.00276232 | 6/0/6 | 14/0/22 |
| C_2 − C_no_edge | ACC | -0.20238 | -0.309983 to -0.0896599 | 1/0/11 | 8/3/25 |
| C_2 − C_no_edge | AUC | -0.159438 | -0.232361 to -0.0864093 | 1/0/11 | 4/0/32 |
| C_2 − C_no_edge | NLL | -0.000379434 | -0.00219205 to 0.00165633 | 5/0/7 | 19/0/17 |
| Edge routing difference-in-differences | ACC | 0.0358801 | -0.105144 to 0.189673 | 9/0/3 | 17/0/19 |
| Edge routing difference-in-differences | AUC | 0.0427494 | -0.0266547 to 0.10931 | 9/0/3 | 23/0/13 |
| Edge routing difference-in-differences | NLL | -0.00105514 | -0.0028061 to 0.000622675 | 9/0/3 | 19/0/17 |
| C_no_edge − A_0 | ACC | 2.11375 | 1.79324 to 2.45218 | 10/0/2 | 30/1/5 |
| C_no_edge − A_0 | AUC | 2.06736 | 1.59443 to 2.54253 | 9/0/3 | 29/0/7 |
| C_no_edge − A_0 | NLL | -0.421552 | -0.43428 to -0.409578 | 12/0/0 | 36/0/0 |
| C_no_edge − A_mu | ACC | 1.40928 | 0.983991 to 1.91153 | 12/0/0 | 29/0/7 |
| C_no_edge − A_mu | AUC | 0.929616 | 0.669219 to 1.212 | 12/0/0 | 29/0/7 |
| C_no_edge − A_mu | NLL | 0.0373056 | 0.0302442 to 0.0442574 | 2/0/10 | 7/0/29 |
| C_no_edge − B_var | ACC | 0.925043 | 0.422742 to 1.55549 | 11/0/1 | 28/1/7 |
| C_no_edge − B_var | AUC | 0.579801 | 0.34114 to 0.870454 | 10/0/2 | 27/0/9 |
| C_no_edge − B_var | NLL | -0.0351089 | -0.0419964 to -0.0295907 | 12/0/0 | 36/0/0 |
| C_2 − B_2 | ACC | 0.169157 | 0.0666774 to 0.279337 | 4/0/8 | 14/5/17 |
| C_2 − B_2 | AUC | 0.148979 | 0.0930405 to 0.206748 | 5/0/7 | 15/0/21 |
| C_2 − B_2 | NLL | 0.00110686 | -0.00051193 to 0.00282017 | 2/0/10 | 7/0/29 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| Swap representation at w_B | ACC | 0.225554 | 0.110278 to 0.330573 | 6/0/6 | 15/4/17 |
| Swap representation at w_B | AUC | 0.158813 | 0.108236 to 0.214788 | 4/0/8 | 16/0/20 |
| Swap representation at w_B | NLL | 0.000629449 | -0.00146098 to 0.00302632 | 3/0/9 | 9/0/27 |
| Swap representation at w_C | ACC | 0.340837 | 0.246047 to 0.443301 | 7/1/4 | 18/2/16 |
| Swap representation at w_C | AUC | 0.160702 | 0.104181 to 0.221419 | 4/0/8 | 16/0/20 |
| Swap representation at w_C | NLL | 0.000172764 | -0.00179287 to 0.00239029 | 3/0/9 | 10/0/26 |
| Swap weight at r_B | ACC | -0.17168 | -0.281866 to -0.0845561 | 1/1/10 | 8/7/21 |
| Swap weight at r_B | AUC | -0.011723 | -0.038891 to 0.0152708 | 3/0/9 | 15/0/21 |
| Swap weight at r_B | NLL | 0.000934094 | 7.48671e-05 to 0.00172735 | 6/0/6 | 16/0/20 |
| Swap weight at r_C | ACC | -0.0563968 | -0.112746 to 0.0025372 | 5/0/7 | 13/6/17 |
| Swap weight at r_C | AUC | -0.00983396 | -0.0279479 to 0.0137681 | 6/0/6 | 16/0/20 |
| Swap weight at r_C | NLL | 0.000477409 | -0.000594226 to 0.00148174 | 7/0/5 | 19/0/17 |
| Swap interaction at B_2 | ACC | 0.115283 | 0.0102382 to 0.240823 | 8/1/3 | 20/6/10 |
| Swap interaction at B_2 | AUC | 0.00188903 | -0.00869925 to 0.0152636 | 8/0/4 | 19/0/17 |
| Swap interaction at B_2 | NLL | -0.000456685 | -0.000731981 to -0.000103246 | 11/0/1 | 28/0/8 |
| B_2_parallel − B_2 | ACC | -0.179337 | -0.42017 to 0.0486644 | 4/0/8 | 13/5/18 |
| B_2_parallel − B_2 | AUC | -0.387345 | -0.494261 to -0.279024 | 2/0/10 | 9/0/27 |
| B_2_parallel − B_2 | NLL | 0.0151944 | 0.0109029 to 0.0200176 | 3/0/9 | 9/0/27 |
| B_2_perpendicular − B_2 | ACC | -1.47064 | -2.11885 to -0.899159 | 2/0/10 | 6/1/29 |
| B_2_perpendicular − B_2 | AUC | -0.541698 | -0.85448 to -0.264312 | 3/0/9 | 14/0/22 |
| B_2_perpendicular − B_2 | NLL | -0.035559 | -0.0453632 to -0.0257962 | 9/0/3 | 30/0/6 |
| B_2_constant − B_2 | ACC | -1.04282 | -1.39905 to -0.745619 | 0/0/12 | 5/0/31 |
| B_2_constant − B_2 | AUC | -0.621198 | -0.873485 to -0.368372 | 1/0/11 | 10/0/26 |
| B_2_constant − B_2 | NLL | -0.0349252 | -0.0401295 to -0.0296054 | 11/0/1 | 32/0/4 |
| C_2_parallel − C_2 | ACC | -0.353631 | -0.66625 to -0.0819448 | 3/0/9 | 12/1/23 |
| C_2_parallel − C_2 | AUC | -0.501055 | -0.572704 to -0.433368 | 1/0/11 | 5/0/31 |
| C_2_parallel − C_2 | NLL | 0.0168868 | 0.0136054 to 0.0204391 | 2/0/10 | 6/0/30 |
| C_2_perpendicular − C_2 | ACC | -1.1453 | -1.83715 to -0.550849 | 2/0/10 | 11/1/24 |
| C_2_perpendicular − C_2 | AUC | -0.521328 | -0.860102 to -0.216297 | 3/0/9 | 11/0/25 |
| C_2_perpendicular − C_2 | NLL | -0.0404729 | -0.0504356 to -0.0297536 | 9/0/3 | 31/0/5 |
| C_2_constant − C_2 | ACC | -1.19404 | -1.54262 to -0.876213 | 0/0/12 | 6/1/29 |
| C_2_constant − C_2 | AUC | -0.770178 | -1.04017 to -0.479791 | 1/0/11 | 8/0/28 |
| C_2_constant − C_2 | NLL | -0.0362016 | -0.0422682 to -0.0298267 | 11/0/1 | 32/0/4 |
| B_no_edge_parallel − B_no_edge | ACC | -0.317652 | -0.673763 to 0.0487454 | 3/0/9 | 12/0/24 |
| B_no_edge_parallel − B_no_edge | AUC | -0.554427 | -0.659683 to -0.453332 | 2/0/10 | 9/0/27 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0179609 | 0.0132395 to 0.0232766 | 3/0/9 | 9/0/27 |
| B_no_edge_perpendicular − B_no_edge | ACC | -1.59366 | -2.32669 to -0.965868 | 2/0/10 | 7/1/28 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.541447 | -0.88224 to -0.249758 | 3/0/9 | 14/0/22 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0350512 | -0.0466767 to -0.0237723 | 9/0/3 | 29/0/7 |
| B_no_edge_constant − B_no_edge | ACC | -1.29902 | -1.76029 to -0.891541 | 0/0/12 | 6/1/29 |
| B_no_edge_constant − B_no_edge | AUC | -0.823386 | -1.13775 to -0.531499 | 1/0/11 | 8/0/28 |
| B_no_edge_constant − B_no_edge | NLL | -0.0341564 | -0.039765 to -0.0283458 | 11/0/1 | 32/0/4 |
| C_no_edge_parallel − C_no_edge | ACC | -0.407404 | -0.712441 to -0.122842 | 3/0/9 | 11/0/25 |
| C_no_edge_parallel − C_no_edge | AUC | -0.611405 | -0.698544 to -0.517952 | 1/0/11 | 4/0/32 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0193051 | 0.0160099 to 0.0230543 | 1/0/11 | 5/0/31 |
| C_no_edge_perpendicular − C_no_edge | ACC | -1.38867 | -2.07799 to -0.735239 | 2/0/10 | 10/0/26 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.552768 | -0.905701 to -0.231097 | 4/0/8 | 12/0/24 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.041199 | -0.0521317 to -0.0302412 | 9/0/3 | 31/0/5 |
| C_no_edge_constant − C_no_edge | ACC | -1.4246 | -1.80894 to -1.07615 | 0/0/12 | 3/0/33 |
| C_no_edge_constant − C_no_edge | AUC | -0.929616 | -1.212 to -0.669219 | 0/0/12 | 7/0/29 |
| C_no_edge_constant − C_no_edge | NLL | -0.0364063 | -0.0429449 to -0.0295893 | 11/0/1 | 32/0/4 |
| C_2_parallel − B_2_parallel | ACC | -0.00513686 | -0.0461255 to 0.0409957 | 7/1/4 | 17/4/15 |
| C_2_parallel − B_2_parallel | AUC | 0.0352691 | -0.0428757 to 0.0869019 | 4/0/8 | 14/0/22 |
| C_2_parallel − B_2_parallel | NLL | 0.00279931 | 0.00175174 to 0.00390507 | 0/0/12 | 10/0/26 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.494506 | 0.368988 to 0.61234 | 9/0/3 | 23/3/10 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.169349 | 0.0971289 to 0.246745 | 5/0/7 | 16/0/20 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00380704 | -0.00569317 to -0.00212586 | 6/0/6 | 18/0/18 |
| C_2_constant − B_2_constant | ACC | 0.017933 | -0.0153775 to 0.0461893 | 5/4/3 | 7/23/6 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/12/0 | 0/36/0 |
| C_2_constant − B_2_constant | NLL | -0.000169624 | -0.000329884 to 7.47314e-05 | 8/0/4 | 18/0/18 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0435251 | 0.00507782 to 0.084528 | 6/3/3 | 17/7/12 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0492524 | -0.00576966 to 0.110628 | 7/0/5 | 17/0/19 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00350622 | 0.00266562 to 0.00436984 | 0/0/12 | 6/0/30 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.338263 | 0.246043 to 0.438303 | 7/2/3 | 22/3/11 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.0949085 | -0.00916189 to 0.216883 | 4/0/8 | 14/0/22 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0039858 | -0.00649977 to -0.00152424 | 5/0/7 | 16/0/20 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.0076923 | -0.0204978 to 0.0435653 | 3/5/4 | 8/16/12 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/12/0 | 0/36/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -8.79591e-05 | -0.000309405 to 0.000111868 | 11/0/1 | 23/0/13 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 72.9167 | 0.0353676 | -0.262038 to 0.312106 | 6/0/6 | 15/0/21 |
| DisRFM-S | 74.6833 | -1.7313 | -2.0287 to -1.45456 | 3/0/9 | 10/0/26 |
| DisRFM-H | 74.3167 | -1.36463 | -1.66204 to -1.08789 | 3/0/9 | 8/0/28 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.10286 | 0.268641 | 0.221817 | 0.270398 | 0.220259 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0468241 | -0.0493941 to -0.0443811 | 0.0531461 |
| C_no_edge_minus_B_no_edge | -0.0501389 | -0.0519514 to -0.0481947 | 0.056808 |


## upscale (6 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 70.367 | 76.3232 | 1.12753 | 6 |
| A_mu | 71.2741 | 78.3762 | 0.590857 | 6 |
| B_var | 71.8635 | 78.6364 | 0.63529 | 6 |
| B_2 | 72.6476 | 79.0766 | 0.612374 | 6 |
| C_2 | 73.1089 | 79.3568 | 0.609846 | 6 |
| B_no_edge | 72.9859 | 79.2882 | 0.610052 | 6 |
| C_no_edge | 73.3395 | 79.5462 | 0.607779 | 6 |
| w_B_r_C | 73.1704 | 79.3792 | 0.608354 | 6 |
| w_C_r_B | 72.3708 | 79.0552 | 0.614553 | 6 |
| B_2_parallel | 72.7399 | 78.5862 | 0.61992 | 6 |
| B_2_perpendicular | 70.5002 | 78.5731 | 0.599647 | 6 |
| B_2_constant | 71.433 | 78.3762 | 0.588531 | 6 |
| C_2_parallel | 72.6937 | 78.6737 | 0.622207 | 6 |
| C_2_perpendicular | 71.2997 | 78.8535 | 0.591906 | 6 |
| C_2_constant | 71.4637 | 78.3762 | 0.588274 | 6 |
| B_no_edge_parallel | 72.9039 | 78.6488 | 0.619282 | 6 |
| B_no_edge_perpendicular | 70.449 | 78.7362 | 0.602951 | 6 |
| B_no_edge_constant | 71.3971 | 78.3762 | 0.588364 | 6 |
| C_no_edge_parallel | 72.9756 | 78.7508 | 0.621984 | 6 |
| C_no_edge_perpendicular | 71.0998 | 78.9671 | 0.593265 | 6 |
| C_no_edge_constant | 71.4278 | 78.3762 | 0.588342 | 6 |
| B_no_edge_historical | 68.3272 | 75.0353 | 0.689325 | 3 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.353629 | 0.143501 to 0.522755 | 3/0/3 | 8/3/7 |
| C_no_edge − B_no_edge | AUC | 0.25796 | 0.16377 to 0.326771 | 2/0/4 | 9/0/9 |
| C_no_edge − B_no_edge | NLL | -0.00227335 | -0.00673591 to 0.00101974 | 3/0/3 | 6/0/12 |
| B_2 − B_no_edge | ACC | -0.338253 | -0.584256 to -0.174252 | 1/0/5 | 6/0/12 |
| B_2 − B_no_edge | AUC | -0.211649 | -0.33735 to -0.110984 | 0/0/6 | 1/0/17 |
| B_2 − B_no_edge | NLL | 0.00232165 | 0.00061034 to 0.00388218 | 2/0/4 | 3/0/15 |
| C_2 − C_no_edge | ACC | -0.230627 | -0.394629 to -0.0256253 | 0/0/6 | 5/1/12 |
| C_2 − C_no_edge | AUC | -0.189386 | -0.305855 to -0.0762414 | 0/0/6 | 1/0/17 |
| C_2 − C_no_edge | NLL | 0.00206706 | -0.000264253 to 0.00550528 | 1/0/5 | 7/0/11 |
| Edge routing difference-in-differences | ACC | 0.107626 | -0.0768758 to 0.261378 | 5/0/1 | 10/0/8 |
| Edge routing difference-in-differences | AUC | 0.0222631 | -0.125191 to 0.146526 | 4/0/2 | 9/0/9 |
| Edge routing difference-in-differences | NLL | -0.000254587 | -0.00309748 to 0.0028176 | 4/0/2 | 9/0/9 |
| C_no_edge − A_0 | ACC | 2.97253 | 2.34715 to 3.64391 | 6/0/0 | 16/1/1 |
| C_no_edge − A_0 | AUC | 3.22293 | 2.30242 to 4.10767 | 5/0/1 | 15/0/3 |
| C_no_edge − A_0 | NLL | -0.519754 | -0.543259 to -0.501075 | 6/0/0 | 18/0/0 |
| C_no_edge − A_mu | ACC | 2.0654 | 1.36839 to 2.94178 | 6/0/0 | 15/0/3 |
| C_no_edge − A_mu | AUC | 1.17 | 0.747988 to 1.61177 | 6/0/0 | 15/0/3 |
| C_no_edge − A_mu | NLL | 0.0169217 | 0.00678461 to 0.0274745 | 2/0/4 | 7/0/11 |
| C_no_edge − B_var | ACC | 1.47601 | 0.676379 to 2.77265 | 6/0/0 | 17/0/1 |
| C_no_edge − B_var | AUC | 0.909783 | 0.553288 to 1.49644 | 6/0/0 | 18/0/0 |
| C_no_edge − B_var | NLL | -0.0275111 | -0.0416549 to -0.0178348 | 6/0/0 | 18/0/0 |
| C_2 − B_2 | ACC | 0.461255 | 0.338253 to 0.594506 | 2/0/4 | 9/3/6 |
| C_2 − B_2 | AUC | 0.280223 | 0.19791 to 0.346356 | 2/0/4 | 8/0/10 |
| C_2 − B_2 | NLL | -0.00252793 | -0.00446834 to 0.000299253 | 2/0/4 | 5/0/13 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| Swap representation at w_B | ACC | 0.522755 | 0.425379 to 0.609881 | 3/0/3 | 9/1/8 |
| Swap representation at w_B | AUC | 0.302667 | 0.237557 to 0.365064 | 2/0/4 | 9/0/9 |
| Swap representation at w_B | NLL | -0.00401941 | -0.0073705 to 0.00102064 | 3/0/3 | 7/0/11 |
| Swap representation at w_C | ACC | 0.738007 | 0.620131 to 0.861009 | 4/1/1 | 11/2/5 |
| Swap representation at w_C | AUC | 0.301549 | 0.219114 to 0.382858 | 2/0/4 | 10/0/8 |
| Swap representation at w_C | NLL | -0.00470731 | -0.00760923 to -0.000230775 | 3/0/3 | 8/0/10 |
| Swap weight at r_B | ACC | -0.276753 | -0.49713 to -0.112751 | 0/1/5 | 3/5/10 |
| Swap weight at r_B | AUC | -0.0213264 | -0.0749514 to 0.0318737 | 2/0/4 | 6/0/12 |
| Swap weight at r_B | NLL | 0.00217938 | 0.000497122 to 0.00330946 | 2/0/4 | 6/0/12 |
| Swap weight at r_C | ACC | -0.0615006 | -0.138376 to 0.0256253 | 3/0/3 | 8/2/8 |
| Swap weight at r_C | AUC | -0.0224445 | -0.0601743 to 0.0243382 | 3/0/3 | 8/0/10 |
| Swap weight at r_C | NLL | 0.00149148 | -0.000707022 to 0.0033645 | 3/0/3 | 8/0/10 |
| Swap interaction at B_2 | ACC | 0.215252 | 0.0512505 to 0.410004 | 6/0/0 | 13/3/2 |
| Swap interaction at B_2 | AUC | -0.00111807 | -0.0224151 to 0.0261895 | 4/0/2 | 8/0/10 |
| Swap interaction at B_2 | NLL | -0.0006879 | -0.00118264 to 5.63801e-05 | 6/0/0 | 15/0/3 |
| B_2_parallel − B_2 | ACC | 0.0922509 | -0.343763 to 0.481755 | 3/0/3 | 7/5/6 |
| B_2_parallel − B_2 | AUC | -0.490359 | -0.635936 to -0.34098 | 1/0/5 | 5/0/13 |
| B_2_parallel − B_2 | NLL | 0.00754653 | 0.00204819 to 0.0162946 | 3/0/3 | 6/0/12 |
| B_2_perpendicular − B_2 | ACC | -2.1474 | -3.38253 to -1.19414 | 1/0/5 | 3/0/15 |
| B_2_perpendicular − B_2 | AUC | -0.503446 | -0.935872 to -0.163114 | 2/0/4 | 8/0/10 |
| B_2_perpendicular − B_2 | NLL | -0.0127267 | -0.0288867 to 0.00220155 | 3/0/3 | 13/0/5 |
| B_2_constant − B_2 | ACC | -1.21464 | -1.8759 to -0.676379 | 0/0/6 | 2/0/16 |
| B_2_constant − B_2 | AUC | -0.700394 | -1.12281 to -0.253178 | 1/0/5 | 5/0/13 |
| B_2_constant − B_2 | NLL | -0.0238429 | -0.0300246 to -0.0175078 | 5/0/1 | 14/0/4 |
| C_2_parallel − C_2 | ACC | -0.415129 | -0.891759 to 0.0155033 | 1/0/5 | 6/0/12 |
| C_2_parallel − C_2 | AUC | -0.683116 | -0.804345 to -0.579395 | 0/0/6 | 1/0/17 |
| C_2_parallel − C_2 | NLL | 0.0123609 | 0.00875886 to 0.017656 | 1/0/5 | 3/0/15 |
| C_2_perpendicular − C_2 | ACC | -1.80914 | -3.10066 to -0.779008 | 1/0/5 | 5/0/13 |
| C_2_perpendicular − C_2 | AUC | -0.503261 | -1.02724 to -0.0515708 | 2/0/4 | 5/0/13 |
| C_2_perpendicular − C_2 | NLL | -0.0179396 | -0.0348428 to -0.000798901 | 3/0/3 | 13/0/5 |
| C_2_constant − C_2 | ACC | -1.64514 | -2.26553 to -1.11713 | 0/0/6 | 1/0/17 |
| C_2_constant − C_2 | AUC | -0.980617 | -1.44399 to -0.447496 | 1/0/5 | 4/0/14 |
| C_2_constant − C_2 | NLL | -0.0215716 | -0.0299361 to -0.0133266 | 5/0/1 | 14/0/4 |
| B_no_edge_parallel − B_no_edge | ACC | -0.0820008 | -0.645756 to 0.50738 | 3/0/3 | 9/0/9 |
| B_no_edge_parallel − B_no_edge | AUC | -0.63944 | -0.788207 to -0.500788 | 1/0/5 | 5/0/13 |
| B_no_edge_parallel − B_no_edge | NLL | 0.00922956 | 0.00157833 to 0.0186471 | 3/0/3 | 7/0/11 |
| B_no_edge_perpendicular − B_no_edge | ACC | -2.5369 | -3.9363 to -1.42989 | 1/0/5 | 3/0/15 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.552023 | -1.10213 to -0.145313 | 2/0/4 | 7/0/11 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.00710134 | -0.0273296 to 0.0109756 | 3/0/3 | 12/0/6 |
| B_no_edge_constant − B_no_edge | ACC | -1.58877 | -2.46015 to -0.912259 | 0/0/6 | 3/0/15 |
| B_no_edge_constant − B_no_edge | AUC | -0.912043 | -1.45106 to -0.438414 | 1/0/5 | 4/0/14 |
| B_no_edge_constant − B_no_edge | NLL | -0.0216884 | -0.028553 to -0.0146353 | 5/0/1 | 14/0/4 |
| C_no_edge_parallel − C_no_edge | ACC | -0.363879 | -0.902009 to 0.123129 | 2/0/4 | 6/0/12 |
| C_no_edge_parallel − C_no_edge | AUC | -0.795324 | -0.923319 to -0.680541 | 0/0/6 | 1/0/17 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0142054 | 0.0109195 to 0.0194015 | 1/0/5 | 3/0/15 |
| C_no_edge_perpendicular − C_no_edge | ACC | -2.23965 | -3.57729 to -1.01963 | 1/0/5 | 4/0/14 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.579021 | -1.14273 to -0.0744086 | 2/0/4 | 5/0/13 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0145131 | -0.0337203 to 0.00329945 | 3/0/3 | 13/0/5 |
| C_no_edge_constant − C_no_edge | ACC | -1.91164 | -2.6394 to -1.32739 | 0/0/6 | 1/0/17 |
| C_no_edge_constant − C_no_edge | AUC | -1.17 | -1.61177 to -0.747988 | 0/0/6 | 3/0/15 |
| C_no_edge_constant − C_no_edge | NLL | -0.0194367 | -0.0290283 to -0.00992277 | 5/0/1 | 14/0/4 |
| C_2_parallel − B_2_parallel | ACC | -0.0461255 | -0.107754 to 0.0256253 | 3/1/2 | 8/1/9 |
| C_2_parallel − B_2_parallel | AUC | 0.0874658 | -0.0642937 to 0.195029 | 3/0/3 | 8/0/10 |
| C_2_parallel − B_2_parallel | NLL | 0.0022864 | 0.000606789 to 0.00413814 | 0/0/6 | 6/0/12 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.799508 | 0.558631 to 1.01476 | 5/0/1 | 12/2/4 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.280408 | 0.203264 to 0.372083 | 2/0/4 | 9/0/9 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00774084 | -0.0113331 to -0.00490667 | 3/0/3 | 10/0/8 |
| C_2_constant − B_2_constant | ACC | 0.0307503 | -0.0307503 to 0.0871259 | 3/1/2 | 4/10/4 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/6/0 | 0/18/0 |
| C_2_constant − B_2_constant | NLL | -0.000256633 | -0.000542133 to 0.000240709 | 4/0/2 | 11/0/7 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0717507 | -0.00512505 to 0.138376 | 3/3/0 | 9/4/5 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.102075 | -0.00655785 to 0.219282 | 5/0/1 | 9/0/9 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00270249 | 0.00170695 to 0.00378861 | 0/0/6 | 3/0/15 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.650882 | 0.492005 to 0.825133 | 4/0/2 | 13/1/4 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.230962 | 0.0486093 to 0.496564 | 2/0/4 | 7/0/11 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.00968515 | -0.0149113 to -0.00476127 | 3/0/3 | 9/0/9 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.0307503 | -0.0205002 to 0.0975041 | 3/1/2 | 5/7/6 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/6/0 | 0/18/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -2.16736e-05 | -0.00047465 to 0.000362108 | 5/0/1 | 12/0/6 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 74.0667 | -0.727183 | -1.02956 to -0.37868 | 2/0/4 | 5/0/13 |
| DisRFM-S | 75.9 | -2.56052 | -2.86289 to -2.21201 | 1/0/5 | 3/0/15 |
| DisRFM-H | 75.65 | -2.31052 | -2.61289 to -1.96201 | 1/0/5 | 1/0/17 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.06961 | 0.209905 | 0.171861 | 0.212873 | 0.170235 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0380436 | -0.0417798 to -0.0344568 | 0.0423766 |
| C_no_edge_minus_B_no_edge | -0.0426389 | -0.0450925 to -0.0396402 | 0.0474094 |


## downscale (6 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 71.3096 | 77.8682 | 1.06104 | 6 |
| A_mu | 71.8114 | 78.0908 | 0.680003 | 6 |
| B_var | 72.1905 | 78.5302 | 0.780399 | 6 |
| B_2 | 72.5134 | 78.6328 | 0.730125 | 6 |
| C_2 | 72.3905 | 78.6505 | 0.734867 | 6 |
| B_no_edge | 72.6517 | 78.8255 | 0.731095 | 6 |
| C_no_edge | 72.5646 | 78.78 | 0.737693 | 6 |
| w_B_r_C | 72.4417 | 78.6477 | 0.735403 | 6 |
| w_C_r_B | 72.4468 | 78.6307 | 0.729814 | 6 |
| B_2_parallel | 72.0625 | 78.3484 | 0.752967 | 6 |
| B_2_perpendicular | 71.7195 | 78.0528 | 0.671734 | 6 |
| B_2_constant | 71.6424 | 78.0908 | 0.684117 | 6 |
| C_2_parallel | 72.0983 | 78.3315 | 0.756279 | 6 |
| C_2_perpendicular | 71.909 | 78.1111 | 0.67186 | 6 |
| C_2_constant | 71.6475 | 78.0908 | 0.684035 | 6 |
| B_no_edge_parallel | 72.0984 | 78.3561 | 0.757787 | 6 |
| B_no_edge_perpendicular | 72.0012 | 78.2946 | 0.668094 | 6 |
| B_no_edge_constant | 71.6424 | 78.0908 | 0.684471 | 6 |
| C_no_edge_parallel | 72.1137 | 78.3525 | 0.762097 | 6 |
| C_no_edge_perpendicular | 72.0269 | 78.2535 | 0.669808 | 6 |
| C_no_edge_constant | 71.627 | 78.0908 | 0.684317 | 6 |
| B_no_edge_historical | 68.6329 | 74.8608 | 0.919805 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.0870739 | -0.179413 to 0.00523629 | 2/0/4 | 6/2/10 |
| C_no_edge − B_no_edge | AUC | -0.0454997 | -0.106736 to 0.0135113 | 1/0/5 | 6/0/12 |
| C_no_edge − B_no_edge | NLL | 0.00659733 | 0.00489896 to 0.00836661 | 0/0/6 | 2/0/16 |
| B_2 − B_no_edge | ACC | -0.138268 | -0.343218 to 0.071798 | 1/0/5 | 8/0/10 |
| B_2 − B_no_edge | AUC | -0.192726 | -0.326037 to -0.0776661 | 0/0/6 | 3/0/15 |
| B_2 − B_no_edge | NLL | -0.000970248 | -0.00421514 to 0.00274103 | 4/0/2 | 11/0/7 |
| C_2 − C_no_edge | ACC | -0.174134 | -0.297097 to -0.0563 | 1/0/5 | 3/2/13 |
| C_2 − C_no_edge | AUC | -0.12949 | -0.219254 to -0.041764 | 1/0/5 | 3/0/15 |
| C_2 − C_no_edge | NLL | -0.00282593 | -0.00502918 to -0.000283789 | 4/0/2 | 12/0/6 |
| Edge routing difference-in-differences | ACC | -0.0358659 | -0.250963 to 0.215068 | 4/0/2 | 7/0/11 |
| Edge routing difference-in-differences | AUC | 0.0632357 | 0.0172662 to 0.113181 | 5/0/1 | 14/0/4 |
| Edge routing difference-in-differences | NLL | -0.00185568 | -0.00394037 to 3.73458e-05 | 5/0/1 | 10/0/8 |
| C_no_edge − A_0 | ACC | 1.25497 | 0.804151 to 1.66997 | 4/0/2 | 14/0/4 |
| C_no_edge − A_0 | AUC | 0.911791 | 0.416022 to 1.34279 | 4/0/2 | 14/0/4 |
| C_no_edge − A_0 | NLL | -0.323349 | -0.336657 to -0.30992 | 6/0/0 | 18/0/0 |
| C_no_edge − A_mu | ACC | 0.753165 | 0.476578 to 1.06044 | 6/0/0 | 14/0/4 |
| C_no_edge − A_mu | AUC | 0.689229 | 0.417941 to 0.962255 | 6/0/0 | 14/0/4 |
| C_no_edge − A_mu | NLL | 0.0576894 | 0.0484409 to 0.0664702 | 0/0/6 | 0/0/18 |
| C_no_edge − B_var | ACC | 0.374072 | -0.0922273 to 0.896952 | 5/0/1 | 11/1/6 |
| C_no_edge − B_var | AUC | 0.24982 | -0.0122156 to 0.516285 | 4/0/2 | 9/0/9 |
| C_no_edge − B_var | NLL | -0.0427067 | -0.0470073 to -0.0380777 | 6/0/0 | 18/0/0 |
| C_2 − B_2 | ACC | -0.12294 | -0.281737 to 0.051293 | 2/0/4 | 5/2/11 |
| C_2 − B_2 | AUC | 0.017736 | -0.0508602 to 0.114543 | 3/0/3 | 7/0/11 |
| C_2 − B_2 | NLL | 0.00474165 | 0.00233906 to 0.00704482 | 0/0/6 | 2/0/16 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | -0.0716468 | -0.266304 to 0.107669 | 3/0/3 | 6/3/9 |
| Swap representation at w_B | AUC | 0.0149594 | -0.0579947 to 0.109701 | 2/0/4 | 7/0/11 |
| Swap representation at w_B | NLL | 0.00527831 | 0.00336928 to 0.00718474 | 0/0/6 | 2/0/16 |
| Swap representation at w_C | ACC | -0.0563331 | -0.184398 to 0.0973668 | 3/0/3 | 7/0/11 |
| Swap representation at w_C | AUC | 0.0198555 | -0.0544133 to 0.113492 | 2/0/4 | 6/0/12 |
| Swap representation at w_C | NLL | 0.00505284 | 0.00308358 to 0.007018 | 0/0/6 | 2/0/16 |
| Swap weight at r_B | ACC | -0.0666068 | -0.133176 to -0.0103114 | 1/0/5 | 5/2/11 |
| Swap weight at r_B | AUC | -0.00211957 | -0.0159041 to 0.0127428 | 1/0/5 | 9/0/9 |
| Swap weight at r_B | NLL | -0.000311194 | -0.00120954 to 0.000755284 | 4/0/2 | 10/0/8 |
| Swap weight at r_C | ACC | -0.051293 | -0.12302 to 0.020453 | 2/0/4 | 5/4/9 |
| Swap weight at r_C | AUC | 0.00277656 | -0.0102189 to 0.0160832 | 3/0/3 | 8/0/10 |
| Swap weight at r_C | NLL | -0.000536663 | -0.00143496 to 0.00047977 | 4/0/2 | 11/0/7 |
| Swap interaction at B_2 | ACC | 0.0153137 | -0.0819961 to 0.122878 | 2/1/3 | 7/3/8 |
| Swap interaction at B_2 | AUC | 0.00489613 | 0.00124096 to 0.00890855 | 4/0/2 | 11/0/7 |
| Swap interaction at B_2 | NLL | -0.000225469 | -0.000371812 to -5.85604e-05 | 5/0/1 | 13/0/5 |
| B_2_parallel − B_2 | ACC | -0.450924 | -0.773643 to -0.143553 | 1/0/5 | 6/0/12 |
| B_2_parallel − B_2 | AUC | -0.284331 | -0.462098 to -0.103343 | 1/0/5 | 4/0/14 |
| B_2_parallel − B_2 | NLL | 0.0228422 | 0.0177809 to 0.0281775 | 0/0/6 | 3/0/15 |
| B_2_perpendicular − B_2 | ACC | -0.793892 | -1.15748 to -0.394452 | 1/0/5 | 3/1/14 |
| B_2_perpendicular − B_2 | AUC | -0.579949 | -0.95214 to -0.232773 | 1/0/5 | 6/0/12 |
| B_2_perpendicular − B_2 | NLL | -0.0583914 | -0.0662965 to -0.0495738 | 6/0/0 | 17/0/1 |
| B_2_constant − B_2 | ACC | -0.870999 | -1.01439 to -0.732858 | 0/0/6 | 3/0/15 |
| B_2_constant − B_2 | AUC | -0.542003 | -0.786925 to -0.301106 | 0/0/6 | 5/0/13 |
| B_2_constant − B_2 | NLL | -0.0460074 | -0.0549724 to -0.0369723 | 6/0/0 | 18/0/0 |
| C_2_parallel − C_2 | ACC | -0.292133 | -0.748196 to 0.117744 | 2/0/4 | 6/1/11 |
| C_2_parallel − C_2 | AUC | -0.318995 | -0.466495 to -0.161534 | 1/0/5 | 4/0/14 |
| C_2_parallel − C_2 | NLL | 0.0214128 | 0.0157458 to 0.0274022 | 1/0/5 | 3/0/15 |
| C_2_perpendicular − C_2 | ACC | -0.481448 | -0.809182 to -0.153747 | 1/0/5 | 6/1/11 |
| C_2_perpendicular − C_2 | AUC | -0.539396 | -0.876374 to -0.228233 | 1/0/5 | 6/0/12 |
| C_2_perpendicular − C_2 | NLL | -0.0630063 | -0.0710526 to -0.0540057 | 6/0/0 | 18/0/0 |
| C_2_constant − C_2 | ACC | -0.742943 | -1.03999 to -0.471443 | 0/0/6 | 5/1/12 |
| C_2_constant − C_2 | AUC | -0.559739 | -0.786733 to -0.339559 | 0/0/6 | 4/0/14 |
| C_2_constant − C_2 | NLL | -0.0508317 | -0.0600928 to -0.0413453 | 6/0/0 | 18/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.553302 | -0.999026 to -0.164016 | 0/0/6 | 3/0/15 |
| B_no_edge_parallel − B_no_edge | AUC | -0.469415 | -0.624039 to -0.315216 | 1/0/5 | 4/0/14 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0266922 | 0.0210791 to 0.0328913 | 0/0/6 | 2/0/16 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.650419 | -0.947582 to -0.353392 | 1/0/5 | 4/1/13 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.530871 | -0.846731 to -0.247877 | 1/0/5 | 7/0/11 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0630011 | -0.0708834 to -0.0544062 | 6/0/0 | 17/0/1 |
| B_no_edge_constant − B_no_edge | ACC | -1.00927 | -1.27076 to -0.742896 | 0/0/6 | 3/1/14 |
| B_no_edge_constant − B_no_edge | AUC | -0.734728 | -1.02065 to -0.464575 | 0/0/6 | 4/0/14 |
| B_no_edge_constant − B_no_edge | NLL | -0.0466244 | -0.0555891 to -0.0370435 | 6/0/0 | 18/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.450929 | -0.850411 to -0.097409 | 1/0/5 | 5/0/13 |
| C_no_edge_parallel − C_no_edge | AUC | -0.427486 | -0.59253 to -0.237641 | 1/0/5 | 3/0/15 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0244048 | 0.0190213 to 0.0305047 | 0/0/6 | 2/0/16 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.537701 | -0.788667 to -0.286705 | 1/0/5 | 6/0/12 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.526516 | -0.8368 to -0.248886 | 2/0/4 | 7/0/11 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0678849 | -0.0758122 to -0.0591339 | 6/0/0 | 18/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.937563 | -1.14771 to -0.71213 | 0/0/6 | 2/0/16 |
| C_no_edge_constant − C_no_edge | AUC | -0.689229 | -0.962255 to -0.417941 | 0/0/6 | 4/0/14 |
| C_no_edge_constant − C_no_edge | NLL | -0.053376 | -0.0623025 to -0.0441566 | 6/0/0 | 18/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0358517 | -0.0256064 to 0.0973244 | 4/0/2 | 9/3/6 |
| C_2_parallel − B_2_parallel | AUC | -0.0169276 | -0.0409785 to 0.00847106 | 1/0/5 | 6/0/12 |
| C_2_parallel − B_2_parallel | NLL | 0.00331221 | 0.00184504 to 0.0048078 | 0/0/6 | 4/0/14 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.189504 | 0.0409437 to 0.358546 | 4/0/2 | 11/1/6 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.0582897 | -0.0521885 to 0.199546 | 3/0/3 | 7/0/11 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.000126756 | -0.00201179 to 0.00210892 | 3/0/3 | 8/0/10 |
| C_2_constant − B_2_constant | ACC | 0.0051156 | -0.0153846 to 0.0256158 | 2/3/1 | 3/13/2 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/6/0 | 0/18/0 |
| C_2_constant − B_2_constant | NLL | -8.26149e-05 | -0.000144503 to -2.4815e-05 | 4/0/2 | 7/0/11 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0152996 | -0.0461869 to 0.087022 | 3/0/3 | 8/3/7 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.00357061 | -0.0234667 to 0.0182727 | 2/0/4 | 8/0/10 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00430996 | 0.00298923 to 0.00580775 | 0/0/6 | 3/0/15 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.0256442 | -0.0666487 to 0.0973146 | 3/2/1 | 9/2/7 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.0411448 | -0.107397 to 0.0276912 | 2/0/4 | 7/0/11 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00171356 | -4.34613e-05 to 0.00347047 | 2/0/4 | 7/0/11 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0153657 | -0.0409815 to 0.0155032 | 0/4/2 | 3/9/6 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/6/0 | 0/18/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000154245 | -0.000283556 to -2.36333e-05 | 6/0/0 | 11/0/7 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 71.7667 | 0.797918 | 0.182922 to 1.37711 | 4/0/2 | 10/0/8 |
| DisRFM-S | 73.4667 | -0.902082 | -1.51708 to -0.322894 | 2/0/4 | 7/0/11 |
| DisRFM-H | 72.9833 | -0.418748 | -1.03374 to 0.160439 | 2/0/4 | 7/0/11 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.13611 | 0.327377 | 0.271773 | 0.327922 | 0.270283 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0556046 | -0.0594852 to -0.0520864 | 0.0643318 |
| C_no_edge_minus_B_no_edge | -0.057639 | -0.0601415 to -0.0551631 | 0.0665708 |


## source_M0 (3 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 71.4023 | 77.8119 | 1.08073 | 3 |
| A_mu | 72.7034 | 79.3699 | 0.638874 | 3 |
| B_var | 72.8777 | 79.5373 | 0.732195 | 3 |
| B_2 | 73.3901 | 79.6626 | 0.674672 | 3 |
| C_2 | 73.3184 | 79.7896 | 0.676282 | 3 |
| B_no_edge | 73.4106 | 79.859 | 0.675104 | 3 |
| C_no_edge | 73.472 | 79.8755 | 0.679227 | 3 |
| w_B_r_C | 73.4926 | 79.7927 | 0.677008 | 3 |
| w_C_r_B | 73.3696 | 79.6545 | 0.674316 | 3 |
| B_2_parallel | 72.888 | 79.3302 | 0.704554 | 3 |
| B_2_perpendicular | 72.3757 | 79.2722 | 0.623999 | 3 |
| B_2_constant | 72.6726 | 79.3699 | 0.638886 | 3 |
| C_2_parallel | 72.9392 | 79.2978 | 0.707934 | 3 |
| C_2_perpendicular | 72.6216 | 79.4725 | 0.621125 | 3 |
| C_2_constant | 72.6624 | 79.3699 | 0.638828 | 3 |
| B_no_edge_parallel | 72.9085 | 79.3288 | 0.707849 | 3 |
| B_no_edge_perpendicular | 72.6114 | 79.5471 | 0.620476 | 3 |
| B_no_edge_constant | 72.6931 | 79.3699 | 0.63889 | 3 |
| C_no_edge_parallel | 72.9289 | 79.2992 | 0.712581 | 3 |
| C_no_edge_perpendicular | 72.7753 | 79.625 | 0.619394 | 3 |
| C_no_edge_constant | 72.6829 | 79.3699 | 0.638759 | 3 |
| B_no_edge_historical | 68.6329 | 74.8608 | 0.919805 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.0614156 | -0.0921942 to 0.153525 | 2/0/1 | 3/1/5 |
| C_no_edge − B_no_edge | AUC | 0.0165648 | -0.0911765 to 0.127741 | 1/0/2 | 3/0/6 |
| C_no_edge − B_no_edge | NLL | 0.00412236 | 0.00233635 to 0.00701982 | 0/0/3 | 1/0/8 |
| B_2 − B_no_edge | ACC | -0.0204908 | -0.430391 to 0.430448 | 1/0/2 | 5/0/4 |
| B_2 − B_no_edge | AUC | -0.196311 | -0.467651 to 0.00859294 | 0/0/3 | 2/0/7 |
| B_2 − B_no_edge | NLL | -0.000432138 | -0.00413494 to 0.0063205 | 2/0/1 | 4/0/5 |
| C_2 − C_no_edge | ACC | -0.153676 | -0.399669 to 0.000141706 | 1/0/2 | 2/1/6 |
| C_2 − C_no_edge | AUC | -0.0858918 | -0.26542 to 0.0895606 | 1/0/2 | 3/0/6 |
| C_2 − C_no_edge | NLL | -0.00294435 | -0.00709894 to 0.00245491 | 2/0/1 | 5/0/4 |
| Edge routing difference-in-differences | ACC | -0.133185 | -0.430306 to 0.36889 | 1/0/2 | 4/0/5 |
| Edge routing difference-in-differences | AUC | 0.110419 | 0.0480574 to 0.202231 | 3/0/0 | 9/0/0 |
| Edge routing difference-in-differences | NLL | -0.00251221 | -0.00386558 to -0.000707048 | 3/0/0 | 7/0/2 |
| C_no_edge − A_0 | ACC | 2.06976 | 1.29083 to 2.82846 | 3/0/0 | 8/0/1 |
| C_no_edge − A_0 | AUC | 2.06362 | 1.20561 to 2.67 | 3/0/0 | 8/0/1 |
| C_no_edge − A_0 | NLL | -0.401499 | -0.429516 to -0.373244 | 3/0/0 | 9/0/0 |
| C_no_edge − A_mu | ACC | 0.768663 | 0.399442 to 1.32223 | 3/0/0 | 7/0/2 |
| C_no_edge − A_mu | AUC | 0.505669 | 0.0705151 to 0.732833 | 3/0/0 | 7/0/2 |
| C_no_edge − A_mu | NLL | 0.0403529 | 0.024904 to 0.0520525 | 0/0/3 | 0/0/9 |
| C_no_edge − B_var | ACC | 0.594326 | -0.246229 to 1.66032 | 3/0/0 | 6/0/3 |
| C_no_edge − B_var | AUC | 0.338267 | -0.128725 to 0.893117 | 3/0/0 | 5/0/4 |
| C_no_edge − B_var | NLL | -0.0529686 | -0.0590906 to -0.0452172 | 3/0/0 | 9/0/0 |
| C_2 − B_2 | ACC | -0.0717696 | -0.30739 to 0.276696 | 2/0/1 | 4/0/5 |
| C_2 − B_2 | AUC | 0.126983 | -0.0102088 to 0.329972 | 2/0/1 | 5/0/4 |
| C_2 − B_2 | NLL | 0.00161016 | -0.00152923 to 0.00405583 | 0/0/3 | 2/0/7 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 0.102473 | -0.276639 to 0.46117 | 2/0/1 | 4/2/3 |
| Swap representation at w_B | AUC | 0.130017 | -0.0158911 to 0.332687 | 2/0/1 | 6/0/3 |
| Swap representation at w_B | NLL | 0.00233644 | 0.000380091 to 0.0049321 | 0/0/3 | 2/0/7 |
| Swap representation at w_C | ACC | -0.0512316 | -0.245889 to 0.276668 | 1/0/2 | 2/0/7 |
| Swap representation at w_C | AUC | 0.135124 | -0.0165993 to 0.335589 | 2/0/1 | 5/0/4 |
| Swap representation at w_C | NLL | 0.00196652 | -0.000163853 to 0.0049161 | 0/0/3 | 2/0/7 |
| Swap weight at r_B | ACC | -0.020538 | -0.0615006 to 2.83413e-05 | 1/0/2 | 3/1/5 |
| Swap weight at r_B | AUC | -0.00814086 | -0.0251961 to 0.00639041 | 0/0/3 | 4/0/5 |
| Swap weight at r_B | NLL | -0.000356364 | -0.00136538 to 0.00115656 | 2/0/1 | 3/0/6 |
| Swap weight at r_C | ACC | -0.174242 | -0.307503 to -0.0307503 | 0/0/3 | 0/3/6 |
| Swap weight at r_C | AUC | -0.00303364 | -0.012068 to 0.00568223 | 2/0/1 | 4/0/5 |
| Swap weight at r_C | NLL | -0.000726288 | -0.00190932 to 0.000606731 | 2/0/1 | 4/0/5 |
| Swap interaction at B_2 | ACC | -0.153704 | -0.307361 to 0.0307503 | 0/0/3 | 1/2/6 |
| Swap interaction at B_2 | AUC | 0.00510722 | -0.00070818 to 0.013128 | 2/0/1 | 5/0/4 |
| Swap interaction at B_2 | NLL | -0.000369924 | -0.000549829 to -1.59994e-05 | 3/0/0 | 7/0/2 |
| B_2_parallel − B_2 | ACC | -0.502142 | -0.983868 to 0.0306936 | 0/0/3 | 2/0/7 |
| B_2_parallel − B_2 | AUC | -0.332441 | -0.625461 to -0.0150126 | 0/0/3 | 1/0/8 |
| B_2_parallel − B_2 | NLL | 0.0298824 | 0.02387 to 0.0339188 | 0/0/3 | 0/0/9 |
| B_2_perpendicular − B_2 | ACC | -1.01442 | -1.32155 to -0.61512 | 0/0/3 | 1/0/8 |
| B_2_perpendicular − B_2 | AUC | -0.390426 | -0.987939 to -0.0509656 | 0/0/3 | 2/0/7 |
| B_2_perpendicular − B_2 | NLL | -0.0506726 | -0.0634266 to -0.0336869 | 3/0/0 | 9/0/0 |
| B_2_constant − B_2 | ACC | -0.717498 | -0.768871 to -0.676648 | 0/0/3 | 3/0/6 |
| B_2_constant − B_2 | AUC | -0.292793 | -0.58983 to -0.118266 | 0/0/3 | 3/0/6 |
| B_2_constant − B_2 | NLL | -0.0357862 | -0.0485949 to -0.0181746 | 3/0/0 | 9/0/0 |
| C_2_parallel − C_2 | ACC | -0.379178 | -1.26065 to 0.215309 | 0/0/3 | 2/1/6 |
| C_2_parallel − C_2 | AUC | -0.491788 | -0.73698 to -0.336183 | 0/0/3 | 0/0/9 |
| C_2_parallel − C_2 | NLL | 0.0316523 | 0.0250675 to 0.0380808 | 0/0/3 | 0/0/9 |
| C_2_perpendicular − C_2 | ACC | -0.696761 | -1.04486 to -0.492232 | 0/0/3 | 2/1/6 |
| C_2_perpendicular − C_2 | AUC | -0.317155 | -0.809953 to -0.025696 | 0/0/3 | 3/0/6 |
| C_2_perpendicular − C_2 | NLL | -0.0551573 | -0.0670595 to -0.0380981 | 3/0/0 | 9/0/0 |
| C_2_constant − C_2 | ACC | -0.655997 | -1.07635 to -0.368862 | 0/0/3 | 3/0/6 |
| C_2_constant − C_2 | AUC | -0.419777 | -0.651017 to -0.160076 | 0/0/3 | 2/0/7 |
| C_2_constant − C_2 | NLL | -0.037454 | -0.047094 to -0.0205794 | 3/0/0 | 9/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.502161 | -1.26059 to 0.0924493 | 0/0/3 | 2/0/7 |
| B_no_edge_parallel − B_no_edge | AUC | -0.530171 | -0.767854 to -0.326347 | 0/0/3 | 1/0/8 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0327443 | 0.0246222 to 0.0415106 | 0/0/3 | 0/0/9 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.799234 | -0.89122 to -0.737611 | 0/0/3 | 1/0/8 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.311861 | -0.738647 to -0.0524557 | 0/0/3 | 3/0/6 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0546284 | -0.0648024 to -0.0397258 | 3/0/0 | 9/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -0.717488 | -1.13776 to -0.276526 | 0/0/3 | 2/1/6 |
| B_no_edge_constant − B_no_edge | AUC | -0.489104 | -0.719703 to -0.161692 | 0/0/3 | 2/0/7 |
| B_no_edge_constant − B_no_edge | NLL | -0.0362142 | -0.0447739 to -0.0215354 | 3/0/0 | 9/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.54318 | -1.22998 to -0.0613306 | 0/0/3 | 1/0/8 |
| C_no_edge_parallel − C_no_edge | AUC | -0.576309 | -0.832693 to -0.239236 | 0/0/3 | 0/0/9 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0333544 | 0.0269913 to 0.0444434 | 0/0/3 | 0/0/9 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.696714 | -0.891135 to -0.461538 | 0/0/3 | 3/0/6 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.250549 | -0.65084 to -0.0050856 | 1/0/2 | 3/0/6 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0598324 | -0.0699988 to -0.0451749 | 3/0/0 | 9/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.789154 | -1.10707 to -0.33797 | 0/0/3 | 2/0/7 |
| C_no_edge_constant − C_no_edge | AUC | -0.505669 | -0.732833 to -0.0705151 | 0/0/3 | 2/0/7 |
| C_no_edge_constant − C_no_edge | NLL | -0.0404671 | -0.0518018 to -0.0248226 | 3/0/0 | 9/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0511938 | -8.50239e-05 to 0.153667 | 2/0/1 | 4/2/3 |
| C_2_parallel − B_2_parallel | AUC | -0.0323637 | -0.0572166 to 0.010457 | 0/0/3 | 2/0/7 |
| C_2_parallel − B_2_parallel | NLL | 0.00338005 | 0.00194567 to 0.00469312 | 0/0/3 | 1/0/8 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.245889 | 0.0920809 to 0.399584 | 3/0/0 | 6/1/2 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.200255 | 0.0150607 to 0.507957 | 2/0/1 | 6/0/3 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00287454 | -0.00693917 to 0.000422931 | 3/0/0 | 7/0/2 |
| C_2_constant − B_2_constant | ACC | -0.010269 | -0.0307786 to 0.030722 | 1/1/1 | 2/5/2 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_2_constant − B_2_constant | NLL | -5.77031e-05 | -0.000100932 to -2.8326e-05 | 2/0/1 | 3/0/6 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0203963 | -0.0615856 to 0.153638 | 1/0/2 | 4/1/4 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0295736 | -0.0517091 to -0.00406567 | 0/0/3 | 2/0/7 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00473238 | 0.003548 to 0.00537995 | 0/0/3 | 0/0/9 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.163936 | -0.0306086 to 0.307276 | 2/1/0 | 5/2/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.0778758 | -0.0424206 to 0.215548 | 2/0/1 | 5/0/4 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.00108163 | -0.00263018 to 0.0018234 | 2/0/1 | 6/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0102501 | -0.0615006 to 0.0614723 | 0/2/1 | 3/2/4 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000130576 | -0.00027635 to -8.16444e-06 | 3/0/0 | 5/0/4 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 71.3 | 2.17205 | 0.942052 to 3.34066 | 3/0/0 | 8/0/1 |
| DisRFM-S | 72.4 | 1.07205 | -0.157948 to 2.24066 | 2/0/1 | 7/0/2 |
| DisRFM-H | 72.4333 | 1.03871 | -0.191282 to 2.20733 | 2/0/1 | 7/0/2 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.96818 | 0.306213 | 0.245333 | 0.302239 | 0.242147 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0608806 | -0.0687441 to -0.0544543 | 0.0842234 |
| C_no_edge_minus_B_no_edge | -0.060092 | -0.0646176 to -0.0555314 | 0.0827676 |


## source_M1 (3 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 72.1304 | 79.5639 | 0.960787 | 3 |
| A_mu | 72.4579 | 79.014 | 0.650235 | 3 |
| B_var | 72.5296 | 79.0023 | 0.7538 | 3 |
| B_2 | 73.0318 | 79.4116 | 0.712874 | 3 |
| C_2 | 72.8986 | 79.327 | 0.71901 | 3 |
| B_no_edge | 73.4519 | 79.5668 | 0.714164 | 3 |
| C_no_edge | 73.1753 | 79.4584 | 0.722448 | 3 |
| w_B_r_C | 72.7962 | 79.3112 | 0.719423 | 3 |
| w_C_r_B | 72.9908 | 79.4263 | 0.712552 | 3 |
| B_2_parallel | 72.4271 | 78.8477 | 0.726476 | 3 |
| B_2_perpendicular | 72.7553 | 79.469 | 0.64387 | 3 |
| B_2_constant | 72.0378 | 79.014 | 0.659312 | 3 |
| C_2_parallel | 72.5296 | 78.8643 | 0.728941 | 3 |
| C_2_perpendicular | 72.7348 | 79.3529 | 0.646764 | 3 |
| C_2_constant | 72.0685 | 79.014 | 0.659144 | 3 |
| B_no_edge_parallel | 72.5501 | 78.8574 | 0.731344 | 3 |
| B_no_edge_perpendicular | 73.0832 | 79.6466 | 0.640757 | 3 |
| B_no_edge_constant | 71.9455 | 79.014 | 0.660236 | 3 |
| C_no_edge_parallel | 72.5296 | 78.8963 | 0.734745 | 3 |
| C_no_edge_perpendicular | 72.9296 | 79.4684 | 0.645034 | 3 |
| C_no_edge_constant | 71.925 | 79.014 | 0.660072 | 3 |
| B_no_edge_historical | 75.2153 | 81.4722 | 0.596098 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.276621 | -0.338027 to -0.215054 | 0/0/3 | 2/2/5 |
| C_no_edge − B_no_edge | AUC | -0.108373 | -0.161531 to -0.0695005 | 0/0/3 | 2/0/7 |
| C_no_edge − B_no_edge | NLL | 0.00828406 | 0.00788547 to 0.00870563 | 0/0/3 | 0/0/9 |
| B_2 − B_no_edge | ACC | -0.420103 | -0.491778 to -0.338083 | 0/0/3 | 2/0/7 |
| B_2 − B_no_edge | AUC | -0.15518 | -0.212657 to -0.0694831 | 0/0/3 | 1/0/8 |
| B_2 − B_no_edge | NLL | -0.00128939 | -0.00277485 to 0.00129892 | 2/0/1 | 5/0/4 |
| C_2 − C_no_edge | ACC | -0.276639 | -0.461028 to -0.0308353 | 0/0/3 | 1/1/7 |
| C_2 − C_no_edge | AUC | -0.131432 | -0.176228 to -0.0943316 | 0/0/3 | 0/0/9 |
| C_2 − C_no_edge | NLL | -0.00343754 | -0.00428382 to -0.00252267 | 2/0/1 | 8/0/1 |
| Edge routing difference-in-differences | ACC | 0.143464 | -0.122945 to 0.460943 | 3/0/0 | 4/0/5 |
| Edge routing difference-in-differences | AUC | 0.0237484 | -0.0248486 to 0.0889218 | 2/0/1 | 5/0/4 |
| Edge routing difference-in-differences | NLL | -0.00214815 | -0.00558274 to -0.000130421 | 3/0/0 | 5/0/4 |
| C_no_edge − A_0 | ACC | 1.04491 | 0.706917 to 1.22967 | 2/0/1 | 7/0/2 |
| C_no_edge − A_0 | AUC | -0.105495 | -0.887162 to 0.498815 | 1/0/2 | 6/0/3 |
| C_no_edge − A_0 | NLL | -0.238339 | -0.246916 to -0.230011 | 3/0/0 | 9/0/0 |
| C_no_edge − A_mu | ACC | 0.717328 | -0.0306653 to 1.26042 | 3/0/0 | 7/0/2 |
| C_no_edge − A_mu | AUC | 0.444459 | 0.0909677 to 0.959791 | 3/0/0 | 6/0/3 |
| C_no_edge − A_mu | NLL | 0.0722131 | 0.0553519 to 0.0839184 | 0/0/3 | 0/0/9 |
| C_no_edge − B_var | ACC | 0.645643 | 0.461311 to 0.89139 | 3/0/0 | 7/1/1 |
| C_no_edge − B_var | AUC | 0.456123 | 0.30516 to 0.748987 | 2/0/1 | 7/0/2 |
| C_no_edge − B_var | NLL | -0.0313521 | -0.036516 to -0.02512 | 3/0/0 | 9/0/0 |
| C_2 − B_2 | ACC | -0.133157 | -0.337998 to 0.122916 | 0/0/3 | 2/1/6 |
| C_2 − B_2 | AUC | -0.0846241 | -0.0943491 to -0.0726096 | 1/0/2 | 2/0/7 |
| C_2 − B_2 | NLL | 0.00613591 | 0.00230272 to 0.00813067 | 0/0/3 | 0/0/9 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | -0.235582 | -0.491665 to -0.0306936 | 1/0/2 | 2/1/6 |
| Swap representation at w_B | AUC | -0.10046 | -0.115936 to -0.084187 | 0/0/3 | 0/0/9 |
| Swap representation at w_B | NLL | 0.00654833 | 0.00356634 to 0.00894814 | 0/0/3 | 0/0/9 |
| Swap representation at w_C | ACC | -0.0921659 | -0.21511 to 0.122973 | 1/0/2 | 4/0/5 |
| Swap representation at w_C | AUC | -0.0993377 | -0.111467 to -0.0874594 | 0/0/3 | 0/0/9 |
| Swap representation at w_C | NLL | 0.00645811 | 0.00363366 to 0.00883327 | 0/0/3 | 0/0/9 |
| Swap weight at r_B | ACC | -0.040991 | -0.153638 to 0.030722 | 0/1/2 | 3/2/4 |
| Swap weight at r_B | AUC | 0.0147136 | 0.00473725 to 0.0245537 | 2/0/1 | 5/0/4 |
| Swap weight at r_B | NLL | -0.000322195 | -0.00133094 to 0.00106695 | 2/0/1 | 7/0/2 |
| Swap weight at r_C | ACC | 0.102425 | 4.73695e-15 to 0.153667 | 2/0/1 | 5/1/3 |
| Swap weight at r_C | AUC | 0.0158358 | 0.00690792 to 0.0290221 | 2/0/1 | 5/0/4 |
| Swap weight at r_C | NLL | -0.000412423 | -0.00126362 to 0.000843814 | 2/0/1 | 7/0/2 |
| Swap interaction at B_2 | ACC | 0.143416 | -0.030722 to 0.307305 | 2/1/0 | 5/1/3 |
| Swap interaction at B_2 | AUC | 0.00112221 | -0.00327242 to 0.00446838 | 1/0/2 | 5/0/4 |
| Swap interaction at B_2 | NLL | -9.02275e-05 | -0.00022314 to 6.73205e-05 | 2/0/1 | 7/0/2 |
| B_2_parallel − B_2 | ACC | -0.604662 | -0.922084 to -0.246059 | 0/0/3 | 2/2/5 |
| B_2_parallel − B_2 | AUC | -0.563971 | -0.711115 to -0.426145 | 0/0/3 | 1/0/8 |
| B_2_parallel − B_2 | NLL | 0.0136014 | 0.00984472 to 0.0208547 | 0/0/3 | 2/0/7 |
| B_2_perpendicular − B_2 | ACC | -0.276517 | -1.01428 to 0.86081 | 1/0/2 | 3/1/5 |
| B_2_perpendicular − B_2 | AUC | 0.057334 | -0.297816 to 0.574361 | 2/0/1 | 6/0/3 |
| B_2_perpendicular − B_2 | NLL | -0.0690047 | -0.0799951 to -0.063242 | 3/0/0 | 9/0/0 |
| B_2_constant − B_2 | ACC | -0.994005 | -1.32201 to -0.491977 | 0/0/3 | 1/0/8 |
| B_2_constant − B_2 | AUC | -0.397652 | -0.908666 to -0.0016531 | 0/0/3 | 3/0/6 |
| B_2_constant − B_2 | NLL | -0.0535627 | -0.0662001 to -0.039304 | 3/0/0 | 9/0/0 |
| C_2_parallel − C_2 | ACC | -0.369041 | -0.737696 to -0.0618974 | 1/0/2 | 3/0/6 |
| C_2_parallel − C_2 | AUC | -0.462727 | -0.621951 to -0.309808 | 0/0/3 | 1/0/8 |
| C_2_parallel − C_2 | NLL | 0.00993098 | 0.00420982 to 0.0187787 | 1/0/2 | 2/0/7 |
| C_2_perpendicular − C_2 | ACC | -0.163822 | -0.706917 to 0.799366 | 1/0/2 | 4/0/5 |
| C_2_perpendicular − C_2 | AUC | 0.0259353 | -0.297915 to 0.581583 | 2/0/1 | 4/0/5 |
| C_2_perpendicular − C_2 | NLL | -0.0722464 | -0.0838401 to -0.0644933 | 3/0/0 | 9/0/0 |
| C_2_constant − C_2 | ACC | -0.830098 | -1.29095 to -0.307588 | 0/0/3 | 2/1/6 |
| C_2_constant − C_2 | AUC | -0.313028 | -0.836056 to 0.0852604 | 1/0/2 | 3/0/6 |
| C_2_constant − C_2 | NLL | -0.0598661 | -0.074337 to -0.0417274 | 3/0/0 | 9/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.901754 | -1.2602 to -0.553392 | 0/0/3 | 0/0/9 |
| B_no_edge_parallel − B_no_edge | AUC | -0.709396 | -0.990198 to -0.510526 | 0/0/3 | 1/0/8 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0171799 | 0.0121135 to 0.0255276 | 0/0/3 | 2/0/7 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.368701 | -1.045 to 0.584171 | 1/0/2 | 4/1/4 |
| B_no_edge_perpendicular − B_no_edge | AUC | 0.0798197 | -0.139549 to 0.467649 | 2/0/1 | 6/0/3 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0734068 | -0.0836942 to -0.0682184 | 3/0/0 | 9/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -1.50638 | -1.75234 to -1.1377 | 0/0/3 | 0/0/9 |
| B_no_edge_constant − B_no_edge | AUC | -0.552832 | -1.12132 to -0.185053 | 0/0/3 | 3/0/6 |
| B_no_edge_constant − B_no_edge | NLL | -0.0539274 | -0.0674638 to -0.0374946 | 3/0/0 | 9/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.645653 | -0.983443 to -0.215394 | 0/0/3 | 2/0/7 |
| C_no_edge_parallel − C_no_edge | AUC | -0.562134 | -0.777697 to -0.419696 | 0/0/3 | 1/0/8 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0122971 | 0.00691674 to 0.0186388 | 0/0/3 | 2/0/7 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.245672 | -0.952749 to 0.676592 | 1/0/2 | 4/0/5 |
| C_no_edge_perpendicular − C_no_edge | AUC | 0.00997199 | -0.219801 to 0.417517 | 2/0/1 | 5/0/4 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0774134 | -0.0871592 to -0.0698037 | 3/0/0 | 9/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -1.25024 | -1.56801 to -0.860924 | 0/0/3 | 0/0/9 |
| C_no_edge_constant − C_no_edge | AUC | -0.444459 | -0.959791 to -0.0909677 | 0/0/3 | 3/0/6 |
| C_no_edge_constant − C_no_edge | NLL | -0.0623754 | -0.0756582 to -0.0456441 | 3/0/0 | 9/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.102463 | -4.73695e-15 to 0.245946 | 3/0/0 | 6/1/2 |
| C_2_parallel − B_2_parallel | AUC | 0.0166203 | 0.0113194 to 0.0219877 | 1/0/2 | 5/0/4 |
| C_2_parallel − B_2_parallel | NLL | 0.0024655 | 0.00022678 to 0.00467394 | 0/0/3 | 4/0/5 |
| C_2_perpendicular − B_2_perpendicular | ACC | -0.0204624 | -0.245832 to 0.215082 | 1/0/2 | 3/1/5 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.116023 | -0.195668 to -0.0727087 | 0/0/3 | 1/0/8 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00289421 | 0.00158638 to 0.00428564 | 0/0/3 | 0/0/9 |
| C_2_constant − B_2_constant | ACC | 0.0307503 | 0 to 0.0922509 | 2/1/0 | 2/7/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_2_constant − B_2_constant | NLL | -0.000167426 | -0.000375389 to -6.22019e-06 | 3/0/0 | 7/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | -0.0205191 | -0.0615006 to -2.83413e-05 | 1/1/1 | 3/3/3 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0388887 | 0.0213294 to 0.0509698 | 3/0/0 | 6/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00340126 | 0.000996697 to 0.00614279 | 0/0/3 | 4/0/5 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | -0.153591 | -0.18436 to -0.122803 | 1/1/1 | 3/1/5 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.17822 | -0.241783 to -0.144219 | 0/0/3 | 1/0/8 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00427755 | 0.0016469 to 0.0063897 | 0/0/3 | 0/0/9 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0204813 | -0.030722 to 0 | 0/2/1 | 0/7/2 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000163933 | -0.000294416 to 6.67032e-05 | 3/0/0 | 6/0/3 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 73.4667 | -0.291393 | -0.363295 to -0.209118 | 1/0/2 | 3/0/6 |
| DisRFM-S | 75.7 | -2.52473 | -2.59663 to -2.44245 | 0/0/3 | 0/0/9 |
| DisRFM-H | 74.5333 | -1.35806 | -1.42996 to -1.27578 | 0/0/3 | 0/0/9 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.28438 | 0.287283 | 0.245563 | 0.290207 | 0.244764 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0417205 | -0.0457289 to -0.0393283 | 0.0401615 |
| C_no_edge_minus_B_no_edge | -0.045443 | -0.0495605 to -0.0427191 | 0.0437112 |


## source_M2 (3 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 74.3223 | 79.6966 | 0.96541 | 3 |
| A_mu | 75.1528 | 80.3942 | 0.587751 | 3 |
| B_var | 75.6547 | 81.12 | 0.627171 | 3 |
| B_2 | 76.0956 | 81.5318 | 0.60406 | 3 |
| C_2 | 75.9624 | 81.4504 | 0.608463 | 3 |
| B_no_edge | 76.2186 | 81.7333 | 0.602485 | 3 |
| C_no_edge | 76.1161 | 81.6382 | 0.606777 | 3 |
| w_B_r_C | 75.9009 | 81.4649 | 0.609169 | 3 |
| w_C_r_B | 75.9112 | 81.5087 | 0.60383 | 3 |
| B_2_parallel | 75.4191 | 80.8447 | 0.630367 | 3 |
| B_2_perpendicular | 75.481 | 80.7538 | 0.582123 | 3 |
| B_2_constant | 75.0504 | 80.3942 | 0.589175 | 3 |
| C_2_parallel | 75.3679 | 80.7881 | 0.63239 | 3 |
| C_2_perpendicular | 75.6244 | 80.6938 | 0.584426 | 3 |
| C_2_constant | 75.0401 | 80.3942 | 0.589155 | 3 |
| B_no_edge_parallel | 75.3576 | 80.8562 | 0.633859 | 3 |
| B_no_edge_perpendicular | 75.6654 | 80.9259 | 0.579956 | 3 |
| B_no_edge_constant | 75.0401 | 80.3942 | 0.589249 | 3 |
| C_no_edge_parallel | 75.4088 | 80.8187 | 0.635757 | 3 |
| C_no_edge_perpendicular | 75.6141 | 80.8392 | 0.582424 | 3 |
| C_no_edge_constant | 75.0401 | 80.3942 | 0.589175 | 3 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.102444 | -0.245804 to 0.0614156 | 1/0/2 | 2/2/5 |
| C_no_edge − B_no_edge | AUC | -0.0950505 | -0.21459 to -0.00234736 | 0/0/3 | 3/0/6 |
| C_no_edge − B_no_edge | NLL | 0.00429257 | 0.00167124 to 0.00779985 | 0/0/3 | 2/0/7 |
| B_2 − B_no_edge | ACC | -0.122945 | -0.307276 to 0.122916 | 1/0/2 | 4/0/5 |
| B_2 − B_no_edge | AUC | -0.201471 | -0.33109 to -0.0315807 | 0/0/3 | 0/0/9 |
| B_2 − B_no_edge | NLL | 0.00157492 | -0.00387752 to 0.00678106 | 1/0/2 | 3/0/6 |
| C_2 − C_no_edge | ACC | -0.153704 | -0.184474 to -0.122945 | 0/0/3 | 2/1/6 |
| C_2 − C_no_edge | AUC | -0.187851 | -0.296834 to -0.0781638 | 0/0/3 | 0/0/9 |
| C_2 − C_no_edge | NLL | 0.00168569 | -0.00140657 to 0.00474599 | 1/0/2 | 2/0/7 |
| Edge routing difference-in-differences | ACC | -0.0307598 | -0.245861 to 0.122803 | 2/0/1 | 3/0/6 |
| Edge routing difference-in-differences | AUC | 0.0136202 | -0.0465832 to 0.0531874 | 2/0/1 | 5/0/4 |
| Edge routing difference-in-differences | NLL | 0.000110768 | -0.00203507 to 0.00247095 | 2/0/1 | 4/0/5 |
| C_no_edge − A_0 | ACC | 1.79381 | 1.3527 to 2.15238 | 2/0/1 | 6/1/2 |
| C_no_edge − A_0 | AUC | 1.94159 | 1.69389 to 2.109 | 2/0/1 | 7/0/2 |
| C_no_edge − A_0 | NLL | -0.358633 | -0.363282 to -0.352046 | 3/0/0 | 9/0/0 |
| C_no_edge − A_mu | ACC | 0.963349 | 0.33814 to 2.18282 | 3/0/0 | 6/0/3 |
| C_no_edge − A_mu | AUC | 1.24403 | 0.810283 to 1.75873 | 3/0/0 | 8/0/1 |
| C_no_edge − A_mu | NLL | 0.0190264 | 0.00587726 to 0.0270615 | 1/0/2 | 3/0/6 |
| C_no_edge − B_var | ACC | 0.461434 | -0.122633 to 0.830485 | 2/0/1 | 6/0/3 |
| C_no_edge − B_var | AUC | 0.518195 | 0.343876 to 0.783013 | 2/0/1 | 6/0/3 |
| C_no_edge − B_var | NLL | -0.0203942 | -0.0237107 to -0.0173674 | 3/0/0 | 9/0/0 |
| C_2 − B_2 | ACC | -0.133204 | -0.184445 to -0.0921659 | 0/0/3 | 0/4/5 |
| C_2 − B_2 | AUC | -0.0814303 | -0.161402 to -0.0339583 | 0/0/3 | 1/0/8 |
| C_2 − B_2 | NLL | 0.00440334 | 0.00137155 to 0.00769627 | 0/0/3 | 0/0/9 |
| Swap representation at w_B | ACC | -0.194686 | -0.307418 to -0.122888 | 0/0/3 | 1/1/7 |
| Swap representation at w_B | AUC | -0.0668944 | -0.176408 to -0.00198488 | 0/0/3 | 3/0/6 |
| Swap representation at w_B | NLL | 0.00510902 | 0.00241895 to 0.00726233 | 0/0/3 | 0/0/9 |
| Swap representation at w_C | ACC | 0.0512316 | -0.0922793 to 0.245917 | 2/1/0 | 4/1/4 |
| Swap representation at w_C | AUC | -0.0583133 | -0.160488 to 0.00584096 | 0/0/3 | 3/0/6 |
| Swap representation at w_C | NLL | 0.00463325 | 0.00168319 to 0.00686328 | 0/0/3 | 0/0/9 |
| Swap weight at r_B | ACC | -0.184436 | -0.368919 to -0.0921659 | 0/0/3 | 1/3/5 |
| Swap weight at r_B | AUC | -0.023117 | -0.0397993 to -0.000914312 | 0/0/3 | 3/0/6 |
| Swap weight at r_B | NLL | -0.000229914 | -0.0012111 to 0.000832996 | 2/0/1 | 5/0/4 |
| Swap weight at r_C | ACC | 0.0614817 | -0.0306936 to 0.184417 | 3/0/0 | 5/2/2 |
| Swap weight at r_C | AUC | -0.014536 | -0.0319735 to 0.0150058 | 1/0/2 | 3/0/6 |
| Swap weight at r_C | NLL | -0.000705684 | -0.00150359 to 0.000433946 | 3/0/0 | 7/0/2 |
| Swap interaction at B_2 | ACC | 0.245917 | 0.0614723 to 0.553335 | 3/0/0 | 7/2/0 |
| Swap interaction at B_2 | AUC | 0.00858105 | 0.00199725 to 0.0159201 | 3/0/0 | 6/0/3 |
| Swap interaction at B_2 | NLL | -0.00047577 | -0.000735766 to -0.000292494 | 3/0/0 | 8/0/1 |
| B_2_parallel − B_2 | ACC | -0.676554 | -1.32246 to -0.153865 | 1/0/2 | 2/1/6 |
| B_2_parallel − B_2 | AUC | -0.687112 | -0.882274 to -0.542596 | 1/0/2 | 2/0/7 |
| B_2_parallel − B_2 | NLL | 0.0263072 | 0.0174606 to 0.0356224 | 0/0/3 | 1/0/8 |
| B_2_perpendicular − B_2 | ACC | -0.6146 | -1.56742 to 0.184615 | 1/0/2 | 2/0/7 |
| B_2_perpendicular − B_2 | AUC | -0.778038 | -1.60565 to -0.248398 | 1/0/2 | 4/0/5 |
| B_2_perpendicular − B_2 | NLL | -0.0219366 | -0.0376346 to 0.00184122 | 2/0/1 | 7/0/2 |
| B_2_constant − B_2 | ACC | -1.04526 | -1.81384 to -0.338225 | 0/0/3 | 0/0/9 |
| B_2_constant − B_2 | AUC | -1.13761 | -1.49585 to -0.78105 | 0/0/3 | 1/0/8 |
| B_2_constant − B_2 | NLL | -0.0148846 | -0.0202549 to -0.00780256 | 2/0/1 | 6/0/3 |
| C_2_parallel − C_2 | ACC | -0.594553 | -1.26088 to -0.000198389 | 1/0/2 | 2/0/7 |
| C_2_parallel − C_2 | AUC | -0.662281 | -0.725273 to -0.615626 | 1/0/2 | 3/0/6 |
| C_2_parallel − C_2 | NLL | 0.0239267 | 0.0191892 to 0.0303913 | 0/0/3 | 1/0/8 |
| C_2_perpendicular − C_2 | ACC | -0.338064 | -1.4447 to 0.707144 | 1/0/2 | 4/0/5 |
| C_2_perpendicular − C_2 | AUC | -0.756602 | -1.62472 to -0.184674 | 1/0/2 | 3/0/6 |
| C_2_perpendicular − C_2 | NLL | -0.0240371 | -0.0390897 to 0.00152205 | 2/0/1 | 8/0/1 |
| C_2_constant − C_2 | ACC | -0.922301 | -1.72159 to -0.15378 | 0/0/3 | 1/0/8 |
| C_2_constant − C_2 | AUC | -1.05618 | -1.46189 to -0.732119 | 0/0/3 | 1/0/8 |
| C_2_constant − C_2 | NLL | -0.0193083 | -0.0244034 to -0.00918989 | 2/0/1 | 6/0/3 |
| B_no_edge_parallel − B_no_edge | ACC | -0.860952 | -1.78332 to -0.000311754 | 0/0/3 | 2/0/7 |
| B_no_edge_parallel − B_no_edge | AUC | -0.877082 | -1.10233 to -0.663425 | 1/0/2 | 2/0/7 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0313742 | 0.0267568 to 0.0388143 | 0/0/3 | 0/0/9 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.553156 | -1.75197 to 0.461283 | 1/0/2 | 2/0/7 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.807363 | -1.72511 to -0.23703 | 1/0/2 | 3/0/6 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0225292 | -0.0417143 to 0.00485779 | 2/0/1 | 7/0/2 |
| B_no_edge_constant − B_no_edge | ACC | -1.17844 | -2.15187 to -0.21528 | 0/0/3 | 2/0/7 |
| B_no_edge_constant − B_no_edge | AUC | -1.33908 | -1.82694 to -0.81263 | 0/0/3 | 0/0/9 |
| B_no_edge_constant − B_no_edge | NLL | -0.0132362 | -0.0240106 to -0.000877039 | 2/0/1 | 6/0/3 |
| C_no_edge_parallel − C_no_edge | ACC | -0.707285 | -1.56835 to -0.000198389 | 1/0/2 | 3/0/6 |
| C_no_edge_parallel − C_no_edge | AUC | -0.819492 | -0.912092 to -0.713463 | 1/0/2 | 2/0/7 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0289798 | 0.0262801 to 0.0334264 | 0/0/3 | 0/0/9 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.502019 | -1.4447 to 0.430561 | 1/0/2 | 3/0/6 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.799041 | -1.8026 to -0.175041 | 1/0/2 | 3/0/6 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0243535 | -0.0434825 to 0.00462314 | 2/0/1 | 8/0/1 |
| C_no_edge_constant − C_no_edge | ACC | -1.076 | -1.87532 to -0.307446 | 0/0/3 | 1/0/8 |
| C_no_edge_constant − C_no_edge | AUC | -1.24403 | -1.75873 to -0.810283 | 0/0/3 | 1/0/8 |
| C_no_edge_constant − C_no_edge | NLL | -0.0176018 | -0.0256914 to -0.0044219 | 2/0/1 | 6/0/3 |
| C_2_parallel − B_2_parallel | ACC | -0.0512033 | -0.0614156 to -0.0307786 | 1/0/2 | 4/0/5 |
| C_2_parallel − B_2_parallel | AUC | -0.0565999 | -0.106988 to -0.00440108 | 0/0/3 | 1/0/8 |
| C_2_parallel − B_2_parallel | NLL | 0.00202281 | 0.000503061 to 0.00310015 | 0/0/3 | 3/0/6 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.143331 | -0.000283413 to 0.338083 | 2/0/1 | 5/1/3 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.0599941 | -0.141752 to 0.0147941 | 1/0/2 | 2/0/7 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00230278 | 0.00105238 to 0.0031689 | 0/0/3 | 2/0/7 |
| C_2_constant − B_2_constant | ACC | -0.0102501 | -0.0307503 to 0 | 0/2/1 | 0/8/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_2_constant − B_2_constant | NLL | -2.03785e-05 | -3.90636e-05 to -6.28981e-06 | 1/0/2 | 4/0/5 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0512222 | -0.0308353 to 0.122973 | 2/1/0 | 5/1/3 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0374601 | -0.0523856 to -0.0243473 | 1/0/2 | 2/0/7 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00189816 | 0.000352693 to 0.00292989 | 0/0/3 | 1/0/8 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | -0.0513072 | -0.246087 to 0.0614723 | 1/0/2 | 5/0/4 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.0867284 | -0.174124 to 0.059642 | 0/0/3 | 2/0/7 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00246824 | -9.69938e-05 to 0.00432973 | 0/0/3 | 1/0/8 |
| C_no_edge_constant − B_no_edge_constant | ACC | 1.5786e-15 | -0.0307503 to 0.0307503 | 1/1/1 | 1/7/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -7.30415e-05 | -0.000138238 to -9.55935e-06 | 3/0/0 | 8/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 76.5333 | -0.417206 | -0.78637 to -0.171562 | 1/0/2 | 3/0/6 |
| DisRFM-S | 77.3333 | -1.21721 | -1.58637 to -0.971562 | 1/0/2 | 2/0/7 |
| DisRFM-H | 77.5667 | -1.45054 | -1.8197 to -1.2049 | 1/0/2 | 1/0/8 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.26979 | 0.261994 | 0.231041 | 0.261512 | 0.227639 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0309523 | -0.0328288 to -0.0283159 | 0.0297977 |
| C_no_edge_minus_B_no_edge | -0.0338731 | -0.0348365 to -0.033328 | 0.0325031 |


## source_M3 (3 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 65.4982 | 71.3104 | 1.37023 | 3 |
| A_mu | 65.8569 | 74.1559 | 0.664861 | 3 |
| B_var | 67.0459 | 74.6735 | 0.718211 | 3 |
| B_2 | 67.8044 | 74.8126 | 0.693391 | 3 |
| C_2 | 68.8192 | 75.4476 | 0.685669 | 3 |
| B_no_edge | 68.1939 | 75.0684 | 0.690542 | 3 |
| C_no_edge | 69.0447 | 75.6802 | 0.682491 | 3 |
| w_B_r_C | 69.0344 | 75.4852 | 0.681915 | 3 |
| w_C_r_B | 67.3637 | 74.7822 | 0.698036 | 3 |
| B_2_parallel | 68.8704 | 74.8467 | 0.684378 | 3 |
| B_2_perpendicular | 63.8274 | 73.7569 | 0.692769 | 3 |
| B_2_constant | 66.3899 | 74.1559 | 0.657924 | 3 |
| C_2_parallel | 68.7474 | 75.0602 | 0.687706 | 3 |
| C_2_perpendicular | 65.4367 | 74.4101 | 0.675218 | 3 |
| C_2_constant | 66.4514 | 74.1559 | 0.657491 | 3 |
| B_no_edge_parallel | 69.1882 | 74.9673 | 0.681087 | 3 |
| B_no_edge_perpendicular | 63.5404 | 73.942 | 0.700901 | 3 |
| B_no_edge_constant | 66.4002 | 74.1559 | 0.657294 | 3 |
| C_no_edge_parallel | 69.3112 | 75.1925 | 0.68508 | 3 |
| C_no_edge_perpendicular | 64.9344 | 74.5087 | 0.679294 | 3 |
| C_no_edge_constant | 66.4617 | 74.1559 | 0.65731 | 3 |
| B_no_edge_historical | 64.8831 | 71.8168 | 0.735938 | 2 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.850759 | 0.430504 to 1.19926 | 2/0/1 | 7/0/2 |
| C_no_edge − B_no_edge | AUC | 0.611778 | 0.412383 to 0.728472 | 2/0/1 | 7/0/2 |
| C_no_edge − B_no_edge | NLL | -0.00805102 | -0.017349 to -0.00125141 | 3/0/0 | 5/0/4 |
| B_2 − B_no_edge | ACC | -0.389504 | -0.891759 to -0.0922509 | 0/0/3 | 3/0/6 |
| B_2 − B_no_edge | AUC | -0.255788 | -0.512224 to -0.0589185 | 0/0/3 | 1/0/8 |
| B_2 − B_no_edge | NLL | 0.00284941 | -0.000395597 to 0.00537008 | 1/0/2 | 2/0/7 |
| C_2 − C_no_edge | ACC | -0.225502 | -0.553506 to 0.215252 | 0/0/3 | 3/0/6 |
| C_2 − C_no_edge | AUC | -0.232578 | -0.471989 to 0.0133055 | 0/0/3 | 1/0/8 |
| C_2 − C_no_edge | NLL | 0.00317846 | -0.000720987 to 0.0103651 | 0/0/3 | 4/0/5 |
| Edge routing difference-in-differences | ACC | 0.164002 | -0.246002 to 0.399754 | 3/0/0 | 6/0/3 |
| Edge routing difference-in-differences | AUC | 0.0232102 | -0.275767 to 0.273174 | 2/0/1 | 4/0/5 |
| Edge routing difference-in-differences | NLL | 0.00032905 | -0.00547885 to 0.0067914 | 1/0/2 | 3/0/6 |
| C_no_edge − A_0 | ACC | 3.54654 | 2.52153 to 4.79705 | 3/0/0 | 9/0/0 |
| C_no_edge − A_0 | AUC | 4.36973 | 2.50722 to 6.05306 | 3/0/0 | 8/0/1 |
| C_no_edge − A_0 | NLL | -0.687735 | -0.739892 to -0.651514 | 3/0/0 | 9/0/0 |
| C_no_edge − A_mu | ACC | 3.18778 | 2.21402 to 4.92005 | 3/0/0 | 9/0/0 |
| C_no_edge − A_mu | AUC | 1.5243 | 0.612573 to 2.45841 | 3/0/0 | 8/0/1 |
| C_no_edge − A_mu | NLL | 0.0176299 | 0.00399323 to 0.0404829 | 1/0/2 | 4/0/5 |
| C_no_edge − B_var | ACC | 1.99877 | 0.615006 to 4.6433 | 3/0/0 | 9/0/0 |
| C_no_edge − B_var | AUC | 1.00662 | 0.363056 to 2.20012 | 3/0/0 | 9/0/0 |
| C_no_edge − B_var | NLL | -0.0357207 | -0.0646024 to -0.0153002 | 3/0/0 | 9/0/0 |
| C_2 − B_2 | ACC | 1.01476 | 0.768758 to 1.32226 | 2/0/1 | 8/0/1 |
| C_2 − B_2 | AUC | 0.634989 | 0.452705 to 0.766705 | 2/0/1 | 7/0/2 |
| C_2 − B_2 | NLL | -0.00772197 | -0.0110315 to -0.0015768 | 2/0/1 | 5/0/4 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/2/0 | 0/6/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/2/0 | 0/6/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/2/0 | 0/6/0 |
| Swap representation at w_B | ACC | 1.23001 | 1.04551 to 1.35301 | 3/0/0 | 8/0/1 |
| Swap representation at w_B | AUC | 0.672591 | 0.541793 to 0.779954 | 2/0/1 | 7/0/2 |
| Swap representation at w_B | NLL | -0.011476 | -0.0181782 to -0.000743784 | 3/0/0 | 7/0/2 |
| Swap representation at w_C | ACC | 1.45551 | 1.23001 to 1.66052 | 3/0/0 | 8/1/0 |
| Swap representation at w_C | AUC | 0.665336 | 0.490125 to 0.828012 | 2/0/1 | 8/0/1 |
| Swap representation at w_C | NLL | -0.0123668 | -0.0174922 to -0.00265462 | 3/0/0 | 8/0/1 |
| Swap weight at r_B | ACC | -0.440754 | -0.891759 to -0.153752 | 0/0/3 | 1/1/7 |
| Swap weight at r_B | AUC | -0.0303477 | -0.142455 to 0.0888329 | 1/0/2 | 3/0/6 |
| Swap weight at r_B | NLL | 0.00464485 | 0.00107782 to 0.00693463 | 0/0/3 | 1/0/8 |
| Swap weight at r_C | ACC | -0.215252 | -0.338253 to -0.0307503 | 0/0/3 | 3/0/6 |
| Swap weight at r_C | AUC | -0.0376021 | -0.0943979 to 0.0706798 | 1/0/2 | 4/0/5 |
| Swap weight at r_C | NLL | 0.00375403 | -0.000833018 to 0.00762062 | 0/0/3 | 1/0/8 |
| Swap interaction at B_2 | ACC | 0.225502 | -0.0615006 to 0.615006 | 3/0/0 | 7/1/1 |
| Swap interaction at B_2 | AUC | -0.00725437 | -0.0516675 to 0.0480575 | 2/0/1 | 3/0/6 |
| Swap interaction at B_2 | NLL | -0.000890818 | -0.00191083 to 0.000685986 | 3/0/0 | 6/0/3 |
| B_2_parallel − B_2 | ACC | 1.06601 | 0.584256 to 1.66052 | 3/0/0 | 7/2/0 |
| B_2_parallel − B_2 | AUC | 0.0341447 | -0.217749 to 0.344713 | 1/0/2 | 5/0/4 |
| B_2_parallel − B_2 | NLL | -0.00901351 | -0.0197803 to 0.00939658 | 3/0/0 | 6/0/3 |
| B_2_perpendicular − B_2 | ACC | -3.97704 | -6.54982 to -2.06027 | 0/0/3 | 0/0/9 |
| B_2_perpendicular − B_2 | AUC | -1.05566 | -1.98535 to -0.488345 | 0/0/3 | 2/0/7 |
| B_2_perpendicular − B_2 | NLL | -0.000622193 | -0.0370256 to 0.0270913 | 1/0/2 | 5/0/4 |
| B_2_constant − B_2 | ACC | -1.41451 | -2.70603 to -0.553506 | 0/0/3 | 1/0/8 |
| B_2_constant − B_2 | AUC | -0.656738 | -1.5338 to 0.31212 | 1/0/2 | 3/0/6 |
| B_2_constant − B_2 | NLL | -0.0354672 | -0.0437945 to -0.0276244 | 3/0/0 | 8/0/1 |
| C_2_parallel − C_2 | ACC | -0.0717507 | -0.922509 to 0.522755 | 1/0/2 | 5/0/4 |
| C_2_parallel − C_2 | AUC | -0.387424 | -0.541233 to -0.224604 | 0/0/3 | 1/0/8 |
| C_2_parallel − C_2 | NLL | 0.00203734 | -0.0052611 to 0.013036 | 1/0/2 | 3/0/6 |
| C_2_perpendicular − C_2 | ACC | -3.38253 | -6.15006 to -1.38376 | 0/0/3 | 1/0/8 |
| C_2_perpendicular − C_2 | AUC | -1.03749 | -2.11198 to -0.0878364 | 0/0/3 | 1/0/8 |
| C_2_perpendicular − C_2 | NLL | -0.0104508 | -0.0468196 to 0.0218493 | 1/0/2 | 5/0/4 |
| C_2_constant − C_2 | ACC | -2.36777 | -3.53629 to -1.44526 | 0/0/3 | 0/0/9 |
| C_2_constant − C_2 | AUC | -1.29173 | -2.21936 to -0.140584 | 0/0/3 | 2/0/7 |
| C_2_constant − C_2 | NLL | -0.0281782 | -0.0432217 to -0.0160247 | 3/0/0 | 8/0/1 |
| B_no_edge_parallel − B_no_edge | ACC | 0.99426 | 0.338253 to 2.24477 | 3/0/0 | 8/0/1 |
| B_no_edge_parallel − B_no_edge | AUC | -0.101061 | -0.337527 to 0.140974 | 1/0/2 | 5/0/4 |
| B_no_edge_parallel − B_no_edge | NLL | -0.00945488 | -0.0253169 to 0.0100176 | 3/0/0 | 7/0/2 |
| B_no_edge_perpendicular − B_no_edge | ACC | -4.65355 | -7.65683 to -2.46002 | 0/0/3 | 0/0/9 |
| B_no_edge_perpendicular − B_no_edge | AUC | -1.12638 | -2.28697 to -0.484685 | 0/0/3 | 2/0/7 |
| B_no_edge_perpendicular − B_no_edge | NLL | 0.0103595 | -0.0359503 to 0.0427856 | 1/0/2 | 4/0/5 |
| B_no_edge_constant − B_no_edge | ACC | -1.79377 | -3.59779 to -0.645756 | 0/0/3 | 2/0/7 |
| B_no_edge_constant − B_no_edge | AUC | -0.912526 | -2.04602 to 0.115899 | 1/0/2 | 3/0/6 |
| B_no_edge_constant − B_no_edge | NLL | -0.0332477 | -0.0443572 to -0.0237395 | 3/0/0 | 8/0/1 |
| C_no_edge_parallel − C_no_edge | ACC | 0.266503 | -0.399754 to 1.07626 | 2/0/1 | 5/0/4 |
| C_no_edge_parallel − C_no_edge | AUC | -0.487685 | -0.594157 to -0.314716 | 0/0/3 | 1/0/8 |
| C_no_edge_parallel − C_no_edge | NLL | 0.00258924 | -0.00398788 to 0.0133431 | 1/0/2 | 3/0/6 |
| C_no_edge_perpendicular − C_no_edge | ACC | -4.11029 | -6.85732 to -1.59902 | 0/0/3 | 0/0/9 |
| C_no_edge_perpendicular − C_no_edge | AUC | -1.17146 | -2.32001 to -0.0882046 | 0/0/3 | 1/0/8 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.00319686 | -0.0461252 to 0.0272194 | 1/0/2 | 5/0/4 |
| C_no_edge_constant − C_no_edge | ACC | -2.58303 | -4.05904 to -1.84502 | 0/0/3 | 0/0/9 |
| C_no_edge_constant − C_no_edge | AUC | -1.5243 | -2.45841 to -0.612573 | 0/0/3 | 1/0/8 |
| C_no_edge_constant − C_no_edge | NLL | -0.025181 | -0.0440738 to -0.0140875 | 3/0/0 | 8/0/1 |
| C_2_parallel − B_2_parallel | ACC | -0.123001 | -0.184502 to 0 | 1/1/1 | 3/1/5 |
| C_2_parallel − B_2_parallel | AUC | 0.21342 | -0.116613 to 0.394801 | 3/0/0 | 6/0/3 |
| C_2_parallel − B_2_parallel | NLL | 0.00332888 | 0.000364222 to 0.00755977 | 0/0/3 | 2/0/7 |
| C_2_perpendicular − B_2_perpendicular | ACC | 1.60927 | 1.16851 to 1.99877 | 3/0/0 | 9/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.653158 | 0.547336 to 0.853213 | 2/0/1 | 7/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.0175506 | -0.0250075 to -0.0113708 | 3/0/0 | 9/0/0 |
| C_2_constant − B_2_constant | ACC | 0.0615006 | -0.0615006 to 0.184502 | 2/0/1 | 3/3/3 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_2_constant − B_2_constant | NLL | -0.000432988 | -0.00100399 to 0.000568165 | 2/0/1 | 4/0/5 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.123001 | 0.0307503 to 0.215252 | 2/1/0 | 5/2/2 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.225155 | -0.00665937 to 0.486395 | 3/0/0 | 7/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00399309 | 0.00207417 to 0.0063804 | 0/0/3 | 1/0/8 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 1.39401 | 1.16851 to 1.78352 | 3/0/0 | 9/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.566707 | 0.195824 to 1.12495 | 2/0/1 | 6/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0216073 | -0.0322768 to -0.0114263 | 3/0/0 | 9/0/0 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.0615006 | -0.0307503 to 0.215252 | 2/0/1 | 4/0/5 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/3/0 | 0/9/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | 1.57132e-05 | -0.000968032 to 0.000805138 | 2/0/1 | 4/0/5 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 70.3667 | -1.32198 | -1.51673 to -1.11697 | 1/0/2 | 1/0/8 |
| DisRFM-S | 73.3 | -4.25531 | -4.45006 to -4.05031 | 0/0/3 | 1/0/8 |
| DisRFM-H | 72.7333 | -3.68864 | -3.88339 to -3.48364 | 0/0/3 | 0/0/9 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.889098 | 0.219074 | 0.165331 | 0.227633 | 0.166485 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0537429 | -0.0612854 to -0.0463428 | 0.0742544 |
| C_no_edge_minus_B_no_edge | -0.0611477 | -0.0649703 to -0.0544808 | 0.0846204 |


## pilots (4 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 65.6597 | 71.7116 | 1.34696 | 4 |
| A_mu | 67.1659 | 74.4986 | 0.701224 | 4 |
| B_var | 67.4735 | 74.6538 | 0.797382 | 4 |
| B_2 | 67.9808 | 74.716 | 0.749085 | 4 |
| C_2 | 68.7649 | 75.2768 | 0.743588 | 4 |
| B_no_edge | 68.4036 | 74.9917 | 0.746945 | 4 |
| C_no_edge | 69.0647 | 75.4679 | 0.743206 | 4 |
| w_B_r_C | 68.8648 | 75.3009 | 0.742471 | 4 |
| w_C_r_B | 67.7655 | 74.6986 | 0.750812 | 4 |
| B_2_parallel | 68.4959 | 74.6822 | 0.758208 | 4 |
| B_2_perpendicular | 65.6287 | 74.176 | 0.708704 | 4 |
| B_2_constant | 67.2889 | 74.4986 | 0.699342 | 4 |
| C_2_parallel | 68.5805 | 74.8181 | 0.761467 | 4 |
| C_2_perpendicular | 66.7356 | 74.8028 | 0.695892 | 4 |
| C_2_constant | 67.3197 | 74.4986 | 0.699151 | 4 |
| B_no_edge_parallel | 68.7804 | 74.7695 | 0.757381 | 4 |
| B_no_edge_perpendicular | 65.5825 | 74.4385 | 0.711782 | 4 |
| B_no_edge_constant | 67.2428 | 74.4986 | 0.699283 | 4 |
| C_no_edge_parallel | 68.9571 | 74.9168 | 0.762034 | 4 |
| C_no_edge_perpendicular | 66.5203 | 74.9224 | 0.697454 | 4 |
| C_no_edge_constant | 67.2505 | 74.4986 | 0.699318 | 4 |
| B_no_edge_historical | 68.4036 | 74.9917 | 0.746945 | 4 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.661068 | 0.361251 to 0.960849 | 3/0/1 | 8/1/3 |
| C_no_edge − B_no_edge | AUC | 0.47621 | 0.362913 to 0.586708 | 3/0/1 | 7/0/5 |
| C_no_edge − B_no_edge | NLL | -0.00373841 | -0.00944171 to 0.00121998 | 2/0/2 | 5/0/7 |
| B_2 − B_no_edge | ACC | -0.42281 | -0.853314 to -0.146099 | 0/0/4 | 4/0/8 |
| B_2 − B_no_edge | AUC | -0.275683 | -0.454681 to -0.125542 | 0/0/4 | 2/0/10 |
| B_2 − B_no_edge | NLL | 0.00214023 | -0.000494816 to 0.00492281 | 2/0/2 | 4/0/8 |
| C_2 − C_no_edge | ACC | -0.299759 | -0.545747 to 0.0384946 | 0/0/4 | 2/1/9 |
| C_2 − C_no_edge | AUC | -0.191066 | -0.338611 to -0.0299103 | 0/0/4 | 2/0/10 |
| C_2 − C_no_edge | NLL | 0.000381884 | -0.00310342 to 0.00451134 | 1/0/3 | 7/0/5 |
| Edge routing difference-in-differences | ACC | 0.123051 | -0.22289 to 0.42281 | 3/0/1 | 7/0/5 |
| Edge routing difference-in-differences | AUC | 0.0846175 | -0.10937 to 0.241949 | 4/0/0 | 8/0/4 |
| Edge routing difference-in-differences | NLL | -0.00175834 | -0.00535192 to 0.00204537 | 3/0/1 | 7/0/5 |
| C_no_edge − A_0 | ACC | 3.40502 | 2.65179 to 4.51997 | 4/0/0 | 12/0/0 |
| C_no_edge − A_0 | AUC | 3.75629 | 2.65897 to 4.75825 | 3/0/1 | 11/0/1 |
| C_no_edge − A_0 | NLL | -0.603752 | -0.632386 to -0.575919 | 4/0/0 | 12/0/0 |
| C_no_edge − A_mu | ACC | 1.89876 | 1.08397 to 3.05958 | 4/0/0 | 10/0/2 |
| C_no_edge − A_mu | AUC | 0.969243 | 0.365178 to 1.56682 | 4/0/0 | 10/0/2 |
| C_no_edge − A_mu | NLL | 0.0419822 | 0.030925 to 0.054689 | 0/0/4 | 2/0/10 |
| C_no_edge − B_var | ACC | 1.59119 | 0.676393 to 3.17486 | 4/0/0 | 12/0/0 |
| C_no_edge − B_var | AUC | 0.814029 | 0.297469 to 1.62416 | 4/0/0 | 10/0/2 |
| C_no_edge − B_var | NLL | -0.0541752 | -0.072278 to -0.0398038 | 4/0/0 | 12/0/0 |
| C_2 − B_2 | ACC | 0.784119 | 0.638097 to 0.953245 | 3/0/1 | 9/0/3 |
| C_2 − B_2 | AUC | 0.560828 | 0.402919 to 0.725152 | 3/0/1 | 8/0/4 |
| C_2 − B_2 | NLL | -0.00549676 | -0.00931322 to -0.00157345 | 2/0/2 | 6/0/6 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| Swap representation at w_B | ACC | 0.88405 | 0.707046 to 1.05313 | 3/0/1 | 8/1/3 |
| Swap representation at w_B | AUC | 0.58494 | 0.441504 to 0.741082 | 3/0/1 | 8/0/4 |
| Swap representation at w_B | NLL | -0.00661435 | -0.0120656 to -0.000660557 | 2/0/2 | 6/0/6 |
| Swap representation at w_C | ACC | 0.999399 | 0.807209 to 1.1685 | 2/0/2 | 8/0/4 |
| Swap representation at w_C | AUC | 0.578196 | 0.418322 to 0.752091 | 3/0/1 | 8/0/4 |
| Swap representation at w_C | NLL | -0.007224 | -0.0122356 to -0.00183903 | 2/0/2 | 6/0/6 |
| Swap weight at r_B | ACC | -0.21528 | -0.422845 to -0.0538768 | 1/1/2 | 2/3/7 |
| Swap weight at r_B | AUC | -0.0173687 | -0.0830026 to 0.0465939 | 2/0/2 | 4/0/8 |
| Swap weight at r_B | NLL | 0.00172724 | -0.000250775 to 0.00329177 | 2/0/2 | 5/0/7 |
| Swap weight at r_C | ACC | -0.0999314 | -0.184502 to -0.0230486 | 1/0/3 | 4/2/6 |
| Swap weight at r_C | AUC | -0.0241123 | -0.0659605 to 0.0310349 | 3/0/1 | 6/0/6 |
| Swap weight at r_C | NLL | 0.0011176 | -0.00161118 to 0.00343805 | 2/0/2 | 6/0/6 |
| Swap interaction at B_2 | ACC | 0.115349 | -0.0922155 to 0.392102 | 3/0/1 | 6/3/3 |
| Swap interaction at B_2 | AUC | -0.00674365 | -0.030643 to 0.0256642 | 2/0/2 | 5/0/7 |
| Swap interaction at B_2 | NLL | -0.000609644 | -0.00125532 to 0.00030181 | 4/0/0 | 8/0/4 |
| B_2_parallel − B_2 | ACC | 0.515153 | 0.161446 to 0.868943 | 2/0/2 | 6/3/3 |
| B_2_parallel − B_2 | AUC | -0.0338266 | -0.319364 to 0.255696 | 1/0/3 | 6/0/6 |
| B_2_parallel − B_2 | NLL | 0.00912327 | 0.000918589 to 0.0181721 | 2/0/2 | 5/0/7 |
| B_2_perpendicular − B_2 | ACC | -2.35214 | -3.60625 to -1.36788 | 0/0/4 | 2/0/10 |
| B_2_perpendicular − B_2 | AUC | -0.539988 | -0.956348 to -0.150189 | 1/0/3 | 4/0/8 |
| B_2_perpendicular − B_2 | NLL | -0.0403806 | -0.0571622 to -0.0259485 | 3/0/1 | 10/0/2 |
| B_2_constant − B_2 | ACC | -0.691875 | -1.44555 to -0.0385344 | 0/0/4 | 4/0/8 |
| B_2_constant − B_2 | AUC | -0.21735 | -0.789623 to 0.395861 | 1/0/3 | 5/0/7 |
| B_2_constant − B_2 | NLL | -0.0497428 | -0.0587129 to -0.0409141 | 4/0/0 | 12/0/0 |
| C_2_parallel − C_2 | ACC | -0.184445 | -0.58457 to 0.18497 | 1/0/3 | 4/0/8 |
| C_2_parallel − C_2 | AUC | -0.458699 | -0.659362 to -0.28969 | 0/0/4 | 0/0/12 |
| C_2_parallel − C_2 | NLL | 0.0178792 | 0.0133146 to 0.0225098 | 1/0/3 | 2/0/10 |
| C_2_perpendicular − C_2 | ACC | -2.02934 | -3.4601 to -0.922325 | 0/0/4 | 3/0/9 |
| C_2_perpendicular − C_2 | AUC | -0.474022 | -0.971008 to 0.0830675 | 1/0/3 | 2/0/10 |
| C_2_perpendicular − C_2 | NLL | -0.047696 | -0.0648087 to -0.0322085 | 3/0/1 | 10/0/2 |
| C_2_constant − C_2 | ACC | -1.44526 | -2.14498 to -0.745688 | 0/0/4 | 3/0/9 |
| C_2_constant − C_2 | AUC | -0.778178 | -1.36425 to -0.0147062 | 1/0/3 | 3/0/9 |
| C_2_constant − C_2 | NLL | -0.0444377 | -0.0540494 to -0.0351441 | 4/0/0 | 12/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | 0.376762 | -0.215318 to 1.1381 | 2/0/2 | 7/0/5 |
| B_no_edge_parallel − B_no_edge | AUC | -0.222207 | -0.456924 to -0.00892288 | 1/0/3 | 6/0/6 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0104359 | -0.000119089 to 0.0201079 | 2/0/2 | 5/0/7 |
| B_no_edge_perpendicular − B_no_edge | ACC | -2.82114 | -4.55875 to -1.52943 | 0/0/4 | 2/0/10 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.553216 | -1.10807 to -0.0830851 | 1/0/3 | 5/0/7 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0351626 | -0.0567139 to -0.0179105 | 3/0/1 | 9/0/3 |
| B_no_edge_constant − B_no_edge | ACC | -1.16081 | -2.3066 to -0.284468 | 0/0/4 | 3/1/8 |
| B_no_edge_constant − B_no_edge | AUC | -0.493033 | -1.19503 to 0.180787 | 1/0/3 | 4/0/8 |
| B_no_edge_constant − B_no_edge | NLL | -0.0476614 | -0.0559714 to -0.0390978 | 4/0/0 | 12/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.107569 | -0.545761 to 0.369219 | 1/0/3 | 3/0/9 |
| C_no_edge_parallel − C_no_edge | AUC | -0.551029 | -0.726963 to -0.373505 | 0/0/4 | 0/0/12 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0188273 | 0.0145928 to 0.0232413 | 1/0/3 | 2/0/10 |
| C_no_edge_perpendicular − C_no_edge | ACC | -2.54437 | -3.99772 to -1.1141 | 0/0/4 | 2/0/10 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.545453 | -1.0889 to 0.0988203 | 1/0/3 | 3/0/9 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0457526 | -0.0650389 to -0.0301049 | 3/0/1 | 10/0/2 |
| C_no_edge_constant − C_no_edge | ACC | -1.81419 | -2.67525 to -1.15264 | 0/0/4 | 1/0/11 |
| C_no_edge_constant − C_no_edge | AUC | -0.969243 | -1.56682 to -0.365178 | 0/0/4 | 2/0/10 |
| C_no_edge_constant − C_no_edge | NLL | -0.0438885 | -0.0549692 to -0.0340431 | 4/0/0 | 12/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0845208 | 0.00768758 to 0.153688 | 3/1/0 | 7/2/3 |
| C_2_parallel − B_2_parallel | AUC | 0.135955 | -0.0710872 to 0.270477 | 2/0/2 | 6/0/6 |
| C_2_parallel − B_2_parallel | NLL | 0.00325918 | 0.000734462 to 0.00591439 | 0/0/4 | 4/0/8 |
| C_2_perpendicular − B_2_perpendicular | ACC | 1.10693 | 0.837903 to 1.39164 | 4/0/0 | 9/2/1 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.626794 | 0.442232 to 0.844413 | 3/0/1 | 9/0/3 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.0128122 | -0.0183132 to -0.00752002 | 3/0/1 | 8/0/4 |
| C_2_constant − B_2_constant | ACC | 0.0307361 | -0.00768758 to 0.0691669 | 3/0/1 | 4/6/2 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| C_2_constant − B_2_constant | NLL | -0.000191627 | -0.000498143 to 0.000233141 | 3/0/1 | 6/0/6 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.176736 | 0.138298 to 0.222862 | 3/1/0 | 7/3/2 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.147389 | 0.0084495 to 0.318482 | 3/0/1 | 7/0/5 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00465298 | 0.00273272 to 0.00653703 | 0/0/4 | 2/0/10 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.937835 | 0.707047 to 1.17606 | 4/0/0 | 10/1/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.483974 | 0.202917 to 0.781562 | 3/0/1 | 7/0/5 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0143284 | -0.0208765 to -0.0073068 | 3/0/1 | 8/0/4 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.00768758 | -0.0461113 to 0.0616992 | 1/2/1 | 3/4/5 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/4/0 | 0/12/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | 3.45003e-05 | -0.00053064 to 0.000503985 | 3/0/1 | 5/0/7 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 69.575 | -0.510327 | -0.740877 to -0.256693 | 1/0/3 | 4/0/8 |
| DisRFM-S | 72.275 | -3.21033 | -3.44088 to -2.95669 | 1/0/3 | 3/0/9 |
| DisRFM-H | 71.55 | -2.48533 | -2.71588 to -2.23169 | 1/0/3 | 3/0/9 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.01543 | 0.279785 | 0.210328 | 0.284005 | 0.209152 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0694577 | -0.0746243 to -0.0643067 | 0.0862718 |
| C_no_edge_minus_B_no_edge | -0.0748531 | -0.0790676 to -0.0704942 | 0.0928378 |


## M0->M1 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 76.3223 | 82.3856 | 0.855714 | 1 |
| A_mu | 77.0295 | 83.5182 | 0.488975 | 1 |
| B_var | 76.9988 | 83.7851 | 0.518008 | 1 |
| B_2 | 77.6445 | 83.9422 | 0.502349 | 1 |
| C_2 | 77.6753 | 83.9328 | 0.503753 | 1 |
| B_no_edge | 77.7675 | 84.2105 | 0.49983 | 1 |
| C_no_edge | 77.6445 | 84.1485 | 0.502044 | 1 |
| w_B_r_C | 77.9213 | 83.9253 | 0.502734 | 1 |
| w_C_r_B | 77.5523 | 83.9418 | 0.503504 | 1 |
| B_2_parallel | 76.8143 | 83.4833 | 0.517061 | 1 |
| B_2_perpendicular | 76.8143 | 83.6029 | 0.486017 | 1 |
| B_2_constant | 76.8758 | 83.5182 | 0.48845 | 1 |
| C_2_parallel | 76.845 | 83.4681 | 0.519383 | 1 |
| C_2_perpendicular | 76.968 | 83.5776 | 0.48437 | 1 |
| C_2_constant | 76.8758 | 83.5182 | 0.488347 | 1 |
| B_no_edge_parallel | 76.845 | 83.4924 | 0.519309 | 1 |
| B_no_edge_perpendicular | 77.1218 | 83.9727 | 0.480166 | 1 |
| B_no_edge_constant | 76.9373 | 83.5182 | 0.488202 | 1 |
| C_no_edge_parallel | 76.7835 | 83.4835 | 0.521597 | 1 |
| C_no_edge_perpendicular | 77.3985 | 83.8833 | 0.480194 | 1 |
| C_no_edge_constant | 76.9065 | 83.5182 | 0.488064 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.123001 | -0.276753 to 0 | 0/0/1 | 0/1/2 |
| C_no_edge − B_no_edge | AUC | -0.0620683 | -0.0992326 to 0.00996157 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | NLL | 0.00221331 | 0.000463345 to 0.00390485 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | -0.123001 | -0.645756 to 0.184502 | 0/0/1 | 2/0/1 |
| B_2 − B_no_edge | AUC | -0.268324 | -0.322219 to -0.218388 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00251905 | 0.000510102 to 0.00572329 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | 0.0307503 | -0.0922509 to 0.276753 | 1/0/0 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.215706 | -0.289652 to -0.153638 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00170928 | -0.000496562 to 0.00466968 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | ACC | 0.153752 | -0.276753 to 0.553506 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.0526175 | 0.0325667 to 0.0647502 | 1/0/0 | 3/0/0 |
| Edge routing difference-in-differences | NLL | -0.000809777 | -0.00182033 to 0.000444605 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | ACC | 1.32226 | -0.461255 to 3.22878 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | AUC | 1.76281 | -0.0371643 to 2.84479 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | NLL | -0.35367 | -0.380327 to -0.316962 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.615006 | -0.461255 to 1.93727 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 0.630261 | -0.108045 to 1.05861 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0130688 | 0.0014994 to 0.0314977 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.645756 | -0.738007 to 1.75277 | 1/0/0 | 2/0/1 |
| C_no_edge − B_var | AUC | 0.363342 | -0.278158 to 0.7498 | 1/0/0 | 2/0/1 |
| C_no_edge − B_var | NLL | -0.0159649 | -0.0187784 to -0.0128654 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 0.0307503 | -0.369004 to 0.553506 | 1/0/0 | 1/0/2 |
| C_2 − B_2 | AUC | -0.00945072 | -0.0643671 to 0.0704973 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | NLL | 0.00140353 | -0.00135699 to 0.00285124 | 0/0/1 | 1/0/2 |
| Swap representation at w_B | ACC | 0.276753 | -0.0922509 to 0.922509 | 1/0/0 | 1/1/1 |
| Swap representation at w_B | AUC | -0.016858 | -0.0704973 to 0.0536392 | 0/0/1 | 1/0/2 |
| Swap representation at w_B | NLL | 0.000384496 | -0.0033436 to 0.00237447 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | ACC | 0.123001 | -0.184502 to 0.738007 | 1/0/0 | 1/0/2 |
| Swap representation at w_C | AUC | -0.00906758 | -0.0831408 to 0.0796926 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | NLL | 0.000249084 | -0.00372746 to 0.0023768 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | ACC | -0.0922509 | -0.184502 to 0.0922509 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | AUC | -0.000383137 | -0.0406126 to 0.0486584 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | 0.00115444 | 0.000474448 to 0.00237047 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | ACC | -0.246002 | -0.369004 to 0 | 0/0/1 | 0/1/2 |
| Swap weight at r_C | AUC | 0.00740732 | -0.030651 to 0.0360149 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | NLL | 0.00101903 | 0.000476775 to 0.00198661 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | ACC | -0.153752 | -0.184502 to -0.0922509 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | AUC | 0.00779046 | -0.0126435 to 0.0260533 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | NLL | -0.000135412 | -0.000383868 to 2.32698e-06 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | -0.830258 | -1.38376 to -0.461255 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | AUC | -0.458871 | -0.722597 to -0.0988494 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.0147114 | 0.00966993 to 0.0190672 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -0.830258 | -1.56827 to -0.369004 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.339332 | -0.712252 to 0.0467428 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | NLL | -0.0163319 | -0.0350916 to -0.00292419 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.768758 | -1.38376 to 0.0922509 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | AUC | -0.424005 | -0.833324 to 0.2272 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0138997 | -0.0285599 to -0.00323422 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.830258 | -2.12177 to 0 | 0/0/1 | 0/1/2 |
| C_2_parallel − C_2 | AUC | -0.464618 | -0.824128 to -0.0524898 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0156306 | 0.013449 to 0.0178221 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.707257 | -1.10701 to 0 | 0/0/1 | 0/1/2 |
| C_2_perpendicular − C_2 | AUC | -0.355168 | -0.71072 to 0.0298847 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | -0.0193827 | -0.0391369 to -0.00504065 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.799508 | -1.93727 to 0.184502 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | AUC | -0.414555 | -0.768957 to 0.261683 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.0154054 | -0.0314558 to -0.00187043 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.922509 | -1.84502 to -0.369004 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | AUC | -0.718127 | -1.00612 to -0.27356 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0194789 | 0.0125989 to 0.0293116 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.645756 | -1.10701 to -0.369004 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.237801 | -0.434861 to -0.0260533 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0196647 | -0.0358117 to -0.005666 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -0.830258 | -1.84502 to 0.184502 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | AUC | -0.692329 | -1.15554 to 0.00881216 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | NLL | -0.0116287 | -0.0281228 to -0.00225816 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.861009 | -1.93727 to -0.276753 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -0.664999 | -1.0406 to -0.173561 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0195534 | 0.0151668 to 0.0263419 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.246002 | -1.10701 to 0.276753 | 0/0/1 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.265131 | -0.49578 to -0.0134098 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0218494 | -0.0391207 to -0.00791739 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.738007 | -1.93727 to 0.553506 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | AUC | -0.630261 | -1.05861 to 0.108045 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0139792 | -0.0305383 to -0.00268208 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0307503 | -0.184502 to 0.184502 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | AUC | -0.0151978 | -0.0310341 to 0.0118773 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.0023227 | 0.00160612 to 0.00293985 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.153752 | -0.0922509 to 0.461255 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.0252871 | -0.0628345 to 0.0383137 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00164727 | -0.00347344 to -0.000139425 | 1/0/0 | 3/0/0 |
| C_2_constant − B_2_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000102146 | -0.000179565 to 6.7955e-06 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | -0.0615006 | -0.184502 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.00893987 | -0.0245208 to 0.000766275 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00228785 | 0.000935104 to 0.00303124 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.276753 | 0 to 0.461255 | 1/0/0 | 2/1/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.0893987 | -0.157853 to -0.0237545 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 2.86181e-05 | -0.00178805 to 0.00291118 | 0/0/1 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0307503 | -0.0922509 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000137211 | -0.000307297 to 3.94262e-05 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 77.6 | 0.0445264 | -1.86199 to 1.73579 | 1/0/0 | 2/0/1 |
| DisRFM-S | 78 | -0.355474 | -2.26199 to 1.33579 | 0/0/1 | 1/0/2 |
| DisRFM-H | 78.3 | -0.655474 | -2.56199 to 1.03579 | 0/0/1 | 1/0/2 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.903795 | 0.19321 | 0.172906 | 0.187874 | 0.168449 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0203044 | -0.0247382 to -0.0174877 | 0.0277805 |
| C_no_edge_minus_B_no_edge | -0.0194242 | -0.0204649 to -0.0187087 | 0.0264151 |


## M0->M2 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 71.4637 | 78.5601 | 1.05744 | 1 |
| A_mu | 72.4785 | 80.259 | 0.574216 | 1 |
| B_var | 73.3087 | 80.1004 | 0.635959 | 1 |
| B_2 | 73.9237 | 80.4376 | 0.602715 | 1 |
| C_2 | 73.6162 | 80.4632 | 0.605209 | 1 |
| B_no_edge | 73.8315 | 80.5056 | 0.605678 | 1 |
| C_no_edge | 73.8622 | 80.4463 | 0.610121 | 1 |
| w_B_r_C | 73.8622 | 80.4911 | 0.605955 | 1 |
| w_C_r_B | 73.8315 | 80.4297 | 0.60236 | 1 |
| B_2_parallel | 73.6162 | 79.962 | 0.627057 | 1 |
| B_2_perpendicular | 72.8167 | 80.3083 | 0.565722 | 1 |
| B_2_constant | 72.5707 | 80.259 | 0.574035 | 1 |
| C_2_parallel | 73.5547 | 79.8974 | 0.629448 | 1 |
| C_2_perpendicular | 73.032 | 80.4429 | 0.563992 | 1 |
| C_2_constant | 72.4785 | 80.259 | 0.57405 | 1 |
| B_no_edge_parallel | 73.5547 | 79.9198 | 0.631446 | 1 |
| B_no_edge_perpendicular | 72.9705 | 80.4623 | 0.563722 | 1 |
| B_no_edge_constant | 72.5707 | 80.259 | 0.573944 | 1 |
| C_no_edge_parallel | 73.3395 | 79.8661 | 0.63507 | 1 |
| C_no_edge_perpendicular | 72.9705 | 80.5109 | 0.56322 | 1 |
| C_no_edge_constant | 72.5707 | 80.259 | 0.573851 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.0307503 | -0.184502 to 0.369004 | 1/0/0 | 1/0/2 |
| C_no_edge − B_no_edge | AUC | -0.0592617 | -0.0809061 to -0.0472242 | 0/0/1 | 0/0/3 |
| C_no_edge − B_no_edge | NLL | 0.00444386 | 0.00321599 to 0.00567506 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | 0.0922509 | -0.461255 to 1.01476 | 1/0/0 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.0679426 | -0.374321 to 0.18473 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | NLL | -0.00296277 | -0.00848902 to 0.00426162 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.246002 | -0.830258 to 0.184502 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | 0.0168989 | -0.25383 to 0.301054 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | NLL | -0.00491288 | -0.00998756 to 0.00193175 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | ACC | -0.338253 | -0.830258 to 0.184502 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | AUC | 0.0848415 | 0.0177091 to 0.120491 | 1/0/0 | 3/0/0 |
| Edge routing difference-in-differences | NLL | -0.00195011 | -0.00232987 to -0.00149854 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | ACC | 2.39852 | 1.66052 to 3.41328 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 1.88619 | 1.55423 to 2.33065 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.447322 | -0.459738 to -0.426048 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 1.38376 | 0.645756 to 1.93727 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 0.187276 | -0.408003 to 0.516688 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0359049 | 0.021995 to 0.0477113 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.553506 | -0.738007 to 2.58303 | 1/0/0 | 1/0/2 |
| C_no_edge − B_var | AUC | 0.345848 | -0.0885454 to 0.996222 | 1/0/0 | 2/0/1 |
| C_no_edge − B_var | NLL | -0.0258374 | -0.0284235 to -0.0211894 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.307503 | -0.553506 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | AUC | 0.0255798 | -0.0631971 to 0.0708363 | 1/0/0 | 2/0/1 |
| C_2 − B_2 | NLL | 0.00249374 | 0.00119406 to 0.00334519 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | -0.0615006 | -0.369004 to 0.184502 | 0/0/1 | 1/1/1 |
| Swap representation at w_B | AUC | 0.0534745 | 0.00694473 to 0.0802117 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | NLL | 0.00324044 | 0.00057881 to 0.00696012 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | -0.215252 | -0.276753 to -0.184502 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | AUC | 0.0334505 | -0.0135422 to 0.0590302 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | NLL | 0.00284837 | 0.000178134 to 0.00628033 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | -0.0922509 | -0.276753 to 0.276753 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | AUC | -0.0078707 | -0.0496548 to 0.0142367 | 0/0/1 | 2/0/1 |
| Swap weight at r_B | NLL | -0.000354627 | -0.00293514 to 0.00101593 | 1/0/0 | 1/0/2 |
| Swap weight at r_C | ACC | -0.246002 | -0.553506 to -0.0922509 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | AUC | -0.0278947 | -0.0701418 to -0.00243066 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | NLL | -0.000746697 | -0.00361493 to 0.00075958 | 1/0/0 | 1/0/2 |
| Swap interaction at B_2 | ACC | -0.153752 | -0.369004 to 0.184502 | 0/0/1 | 1/0/2 |
| Swap interaction at B_2 | AUC | -0.020024 | -0.0253483 to -0.0142367 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | NLL | -0.00039207 | -0.000679788 to -9.57464e-05 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | ACC | -0.307503 | -1.10701 to 0.369004 | 0/0/1 | 1/0/2 |
| B_2_parallel − B_2 | AUC | -0.475599 | -0.602456 to -0.391336 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.0243425 | 0.0167735 to 0.0326741 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -1.10701 | -1.84502 to -0.0922509 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.129288 | -0.680237 to 0.327097 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | NLL | -0.0369926 | -0.0465752 to -0.0221401 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -1.35301 | -1.47601 to -1.29151 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -0.178595 | -0.519813 to 0.176049 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0286794 | -0.0377079 to -0.0142125 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.0615006 | -1.29151 to 0.830258 | 0/0/1 | 2/0/1 |
| C_2_parallel − C_2 | AUC | -0.565764 | -0.627109 to -0.527453 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0242392 | 0.0175172 to 0.0298667 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.584256 | -1.19926 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.0202555 | -0.561482 to 0.459047 | 0/0/1 | 2/0/1 |
| C_2_perpendicular − C_2 | NLL | -0.0412161 | -0.0526976 to -0.0256974 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -1.13776 | -1.56827 to -0.830258 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -0.204175 | -0.456616 to 0.106949 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.0311585 | -0.0410338 to -0.0153885 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.276753 | -1.38376 to 1.29151 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | AUC | -0.585788 | -0.864619 to -0.236815 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0257687 | 0.015688 to 0.0422432 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.861009 | -1.56827 to -0.461255 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.0432888 | -0.421198 to 0.197578 | 0/0/1 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0419551 | -0.0499794 to -0.0278043 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -1.26076 | -1.93727 to -0.276753 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -0.246538 | -0.566343 to 0.360779 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | NLL | -0.0317335 | -0.042645 to -0.0188891 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.522755 | -1.66052 to 0.645756 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − C_no_edge | AUC | -0.580233 | -0.843785 to -0.230565 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0249486 | 0.0168337 to 0.0380076 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.891759 | -1.19926 to -0.553506 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | 0.064586 | -0.32675 to 0.327444 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0469017 | -0.0563076 to -0.0327301 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -1.29151 | -1.66052 to -0.645756 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -0.187276 | -0.516688 to 0.408003 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0362708 | -0.0472316 to -0.022094 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | -0.0615006 | -0.0922509 to 0 | 0/0/1 | 0/1/2 |
| C_2_parallel − B_2_parallel | AUC | -0.064586 | -0.0878509 to -0.0406267 | 0/0/1 | 0/0/3 |
| C_2_parallel − B_2_parallel | NLL | 0.00239042 | 0.000537837 to 0.00469566 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.215252 | -0.369004 to 0.738007 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.134612 | 0.013195 to 0.20105 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00172979 | -0.00318043 to 0.000354301 | 1/0/0 | 2/0/1 |
| C_2_constant − B_2_constant | ACC | -0.0922509 | -0.184502 to 0 | 0/0/1 | 0/1/2 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | 1.46465e-05 | 6.47686e-06 to 1.93297e-05 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | -0.215252 | -0.369004 to 0 | 0/0/1 | 0/1/2 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0537059 | -0.0913232 to -0.0288206 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00362371 | 0.00143949 to 0.00506989 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0 | -0.276753 to 0.276753 | 0/1/0 | 1/1/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.0486131 | 0.0184035 to 0.0826423 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.000502717 | -0.00188764 to 0.00208925 | 1/0/0 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | ACC | 4.73695e-15 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -9.34892e-05 | -0.000146132 to 1.11427e-05 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 70.2 | 3.66224 | 1.94022 to 5.81476 | 1/0/0 | 3/0/0 |
| DisRFM-S | 71 | 2.86224 | 1.14022 to 5.01476 | 1/0/0 | 3/0/0 |
| DisRFM-H | 71.3 | 2.56224 | 0.840221 to 4.71476 | 1/0/0 | 3/0/0 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.94171 | 0.251193 | 0.210405 | 0.245941 | 0.207512 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0407882 | -0.0448557 to -0.037481 | 0.0557745 |
| C_no_edge_minus_B_no_edge | -0.0384293 | -0.0406148 to -0.0362833 | 0.0523419 |


## M0->M3 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 66.4209 | 72.49 | 1.32902 | 1 |
| A_mu | 68.6022 | 74.3324 | 0.85343 | 1 |
| B_var | 68.3257 | 74.7262 | 1.04262 | 1 |
| B_2 | 68.6022 | 74.6081 | 0.918952 | 1 |
| C_2 | 68.6636 | 74.973 | 0.919885 | 1 |
| B_no_edge | 68.6329 | 74.8608 | 0.919805 | 1 |
| C_no_edge | 68.9094 | 75.0318 | 0.925515 | 1 |
| w_B_r_C | 68.6943 | 74.9616 | 0.922336 | 1 |
| w_C_r_B | 68.725 | 74.592 | 0.917083 | 1 |
| B_2_parallel | 68.2335 | 74.5453 | 0.969545 | 1 |
| B_2_perpendicular | 67.4962 | 73.9055 | 0.820259 | 1 |
| B_2_constant | 68.5714 | 74.3324 | 0.854173 | 1 |
| C_2_parallel | 68.4178 | 74.528 | 0.974972 | 1 |
| C_2_perpendicular | 67.8648 | 74.3969 | 0.815012 | 1 |
| C_2_constant | 68.6329 | 74.3324 | 0.854087 | 1 |
| B_no_edge_parallel | 68.3257 | 74.5742 | 0.97279 | 1 |
| B_no_edge_perpendicular | 67.7419 | 74.2063 | 0.817539 | 1 |
| B_no_edge_constant | 68.5714 | 74.3324 | 0.854524 | 1 |
| C_no_edge_parallel | 68.6636 | 74.5481 | 0.981076 | 1 |
| C_no_edge_perpendicular | 67.957 | 74.4807 | 0.814769 | 1 |
| C_no_edge_constant | 68.5714 | 74.3324 | 0.854363 | 1 |
| B_no_edge_historical | 68.6329 | 74.8608 | 0.919805 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.276498 | -0.184332 to 0.737327 | 1/0/0 | 2/0/1 |
| C_no_edge − B_no_edge | AUC | 0.171024 | -0.127073 to 0.529811 | 1/0/0 | 2/0/1 |
| C_no_edge − B_no_edge | NLL | 0.00570993 | -0.00257087 to 0.0143472 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | ACC | -0.030722 | -0.368664 to 0.184332 | 0/0/1 | 2/0/1 |
| B_2 − B_no_edge | AUC | -0.252665 | -0.706414 to 0.0594372 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | NLL | -0.000852696 | -0.00710876 to 0.00897658 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.245776 | -0.460829 to 0 | 0/0/1 | 0/1/2 |
| C_2 − C_no_edge | AUC | -0.0588679 | -0.252779 to 0.121266 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | NLL | -0.00562943 | -0.012264 to 0.00076331 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | ACC | -0.215054 | -0.645161 to 0.368664 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | AUC | 0.193797 | 0.0618283 to 0.453636 | 1/0/0 | 3/0/0 |
| Edge routing difference-in-differences | NLL | -0.00477674 | -0.00821327 to 0.00172112 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | ACC | 2.48848 | 1.84332 to 3.41014 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 2.54185 | 2.09977 to 2.83454 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.403506 | -0.448482 to -0.329963 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.30722 | -0.184332 to 1.01382 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 0.699469 | 0.565678 to 0.805135 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | 0.0720849 | 0.0512177 to 0.0880886 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.583717 | 0.368664 to 0.737327 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.305612 | -0.128439 to 1.06475 | 1/0/0 | 1/0/2 |
| C_no_edge − B_var | NLL | -0.117104 | -0.132597 to -0.0948872 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 0.0614439 | -0.368664 to 0.368664 | 1/0/0 | 2/0/1 |
| C_2 − B_2 | AUC | 0.364821 | -0.0652443 to 0.983446 | 1/0/0 | 2/0/1 |
| C_2 − B_2 | NLL | 0.000933194 | -0.0107841 to 0.00707454 | 0/0/1 | 1/0/2 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 0.0921659 | -0.368664 to 0.368664 | 1/0/0 | 2/0/1 |
| Swap representation at w_B | AUC | 0.353435 | -0.0573876 to 0.95851 | 1/0/0 | 2/0/1 |
| Swap representation at w_B | NLL | 0.00338439 | -0.00819432 to 0.0104913 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | ACC | -0.0614439 | -0.368664 to 0.276498 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | AUC | 0.38099 | -0.0215204 to 0.971491 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | NLL | 0.0028021 | -0.00914869 to 0.0105637 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | ACC | 0.122888 | -0.0921659 to 0.460829 | 1/0/0 | 1/1/1 |
| Swap weight at r_B | AUC | -0.0161687 | -0.0437239 to 0.0119558 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | -0.00186891 | -0.00405455 to 8.32738e-05 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | ACC | -0.030722 | -0.0921659 to 0 | 0/0/1 | 0/2/1 |
| Swap weight at r_C | AUC | 0.0113864 | -0.00785664 to 0.0249363 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | NLL | -0.0024512 | -0.00398211 to -0.000781669 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | ACC | -0.15361 | -0.460829 to 0 | 0/0/1 | 0/2/1 |
| Swap interaction at B_2 | AUC | 0.0275552 | 0.0129805 to 0.0358673 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | NLL | -0.00058229 | -0.000954369 to 7.24424e-05 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | -0.368664 | -0.829493 to 0.184332 | 0/0/1 | 1/0/2 |
| B_2_parallel − B_2 | AUC | -0.0628531 | -0.551331 to 0.901464 | 0/0/1 | 1/0/2 |
| B_2_parallel − B_2 | NLL | 0.0505933 | 0.0438341 to 0.0627793 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -1.10599 | -2.30415 to 0.368664 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | AUC | -0.702657 | -1.57133 to -0.0099062 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | NLL | -0.0986935 | -0.111471 to -0.0759964 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.030722 | -0.921659 to 0.460829 | 0/0/1 | 2/0/1 |
| B_2_constant − B_2 | AUC | -0.275779 | -0.914103 to 0.670547 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0647794 | -0.0981717 to -0.0370771 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.245776 | -0.368664 to -0.184332 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | AUC | -0.444982 | -0.759703 to -0.161915 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0550871 | 0.0442362 to 0.0665537 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.798771 | -2.11982 to 0.737327 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.57604 | -1.15766 to -0.00444071 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | NLL | -0.104873 | -0.121719 to -0.0835564 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.030722 | -0.460829 to 0.276498 | 0/0/1 | 2/0/1 |
| C_2_constant − C_2 | AUC | -0.640601 | -0.848859 to -0.312899 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | NLL | -0.0657982 | -0.0873582 to -0.0444794 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.30722 | -0.645161 to 0.276498 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | AUC | -0.286597 | -0.641512 to 0.250388 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0529854 | 0.0455799 to 0.0603994 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.890937 | -1.75115 to 0.368664 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.654492 | -1.35988 to 0.00136637 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.102265 | -0.112473 to -0.0857072 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -0.0614439 | -0.737327 to 0.552995 | 0/0/1 | 1/1/1 |
| B_no_edge_constant − B_no_edge | AUC | -0.528444 | -0.854666 to -0.0358673 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | -0.0652805 | -0.0888289 to -0.0434588 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.245776 | -0.552995 to -0.0921659 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -0.483696 | -0.79113 to -0.313582 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0555611 | 0.0487291 to 0.0689808 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.952381 | -2.02765 to 0.921659 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.551103 | -1.12999 to 0.0778832 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.110746 | -0.122793 to -0.0948772 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.337942 | -0.921659 to 0.184332 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | AUC | -0.699469 | -0.805135 to -0.565678 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.0711514 | -0.0861269 to -0.0496918 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.184332 | 0 to 0.276498 | 1/0/0 | 2/1/0 |
| C_2_parallel − B_2_parallel | AUC | -0.0173074 | -0.0799328 to 0.0601204 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.00542702 | -0.00179851 to 0.0119354 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.368664 | 0 to 0.552995 | 1/0/0 | 2/1/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.491439 | -0.104527 to 1.39712 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00524657 | -0.0210324 to 0.00577818 | 1/0/0 | 2/0/1 |
| C_2_constant − B_2_constant | ACC | 0.0614439 | 0 to 0.0921659 | 1/0/0 | 2/1/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -8.56096e-05 | -0.000327724 to 4.15337e-05 | 1/0/0 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.337942 | 0.276498 to 0.368664 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0260749 | -0.0669522 to 0.0280106 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00828557 | 0.0026769 to 0.0134329 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.215054 | -0.460829 to 0.737327 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.274413 | -0.123315 to 0.759703 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0027708 | -0.012891 to 0.0083951 | 1/0/0 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | ACC | 4.73695e-15 | -0.0921659 to 0.0921659 | 0/1/0 | 1/1/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000161026 | -0.00087962 to 0.0002654 | 1/0/0 | 1/0/2 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 66.1 | 2.80937 | 2.47143 to 3.20876 | 1/0/0 | 3/0/0 |
| DisRFM-S | 68.2 | 0.70937 | 0.371429 to 1.10876 | 1/0/0 | 3/0/0 |
| DisRFM-H | 67.7 | 1.20937 | 0.871429 to 1.60876 | 1/0/0 | 3/0/0 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.05904 | 0.474236 | 0.352687 | 0.472903 | 0.350481 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.121549 | -0.136638 to -0.107195 | 0.172081 |
| C_no_edge_minus_B_no_edge | -0.122422 | -0.132773 to -0.111212 | 0.172778 |


## M1->M0 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 73.2165 | 81.3916 | 0.947893 | 1 |
| A_mu | 74.4465 | 81.2215 | 0.560037 | 1 |
| B_var | 74.016 | 80.8468 | 0.620891 | 1 |
| B_2 | 74.5387 | 81.2712 | 0.598045 | 1 |
| C_2 | 74.508 | 81.2097 | 0.59993 | 1 |
| B_no_edge | 75.2153 | 81.4722 | 0.596098 | 1 |
| C_no_edge | 74.9077 | 81.3586 | 0.599437 | 1 |
| w_B_r_C | 74.3542 | 81.2093 | 0.600733 | 1 |
| w_C_r_B | 74.5387 | 81.277 | 0.597539 | 1 |
| B_2_parallel | 74.0775 | 80.8206 | 0.610406 | 1 |
| B_2_perpendicular | 74.1082 | 81.4389 | 0.55586 | 1 |
| B_2_constant | 73.8007 | 81.2215 | 0.566891 | 1 |
| C_2_parallel | 74.1697 | 80.8125 | 0.610894 | 1 |
| C_2_perpendicular | 74.2005 | 81.3661 | 0.556941 | 1 |
| C_2_constant | 73.8315 | 81.2215 | 0.566745 | 1 |
| B_no_edge_parallel | 74.139 | 80.8217 | 0.612738 | 1 |
| B_no_edge_perpendicular | 74.4772 | 81.6711 | 0.552307 | 1 |
| B_no_edge_constant | 73.5547 | 81.2215 | 0.56769 | 1 |
| C_no_edge_parallel | 74.139 | 80.8395 | 0.613107 | 1 |
| C_no_edge_perpendicular | 74.5387 | 81.532 | 0.554553 | 1 |
| C_no_edge_constant | 73.5547 | 81.2215 | 0.567668 | 1 |
| B_no_edge_historical | 75.2153 | 81.4722 | 0.596098 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.307503 | -0.461255 to 0 | 0/0/1 | 0/1/2 |
| C_no_edge − B_no_edge | AUC | -0.113557 | -0.183621 to -0.0248689 | 0/0/1 | 0/0/3 |
| C_no_edge − B_no_edge | NLL | 0.00333957 | 0.00104031 to 0.00616687 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | -0.676507 | -0.830258 to -0.553506 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | AUC | -0.200995 | -0.262997 to -0.122301 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00194767 | 0.000229728 to 0.00295064 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | -0.399754 | -0.645756 to -0.276753 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | AUC | -0.148986 | -0.184984 to -0.126729 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00049233 | -0.000815853 to 0.0023339 | 0/0/1 | 2/0/1 |
| Edge routing difference-in-differences | ACC | 0.276753 | -0.0922509 to 0.553506 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.052009 | -0.0129455 to 0.090959 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | -0.00145534 | -0.00347851 to -0.000270784 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | ACC | 1.69127 | 1.19926 to 2.02952 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | -0.0329315 | -1.70931 to 0.820504 | 0/0/1 | 2/0/1 |
| C_no_edge − A_0 | NLL | -0.348456 | -0.365855 to -0.32783 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.461255 | -0.830258 to 1.19926 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 0.137177 | -0.442871 to 0.522588 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0394005 | 0.0242984 to 0.0569328 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.891759 | 0.461255 to 1.56827 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.5118 | 0.339308 to 0.675208 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.021454 | -0.0264257 to -0.0125361 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.0307503 | -0.0922509 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | AUC | -0.0615478 | -0.0926623 to -0.0378144 | 0/0/1 | 0/0/3 |
| C_2 − B_2 | NLL | 0.00188423 | 0.000423577 to 0.00268837 | 0/0/1 | 0/0/3 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | -0.184502 | -0.461255 to 0 | 0/0/1 | 0/1/2 |
| Swap representation at w_B | AUC | -0.0618884 | -0.12196 to -0.0180555 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | NLL | 0.00268773 | 0.00195187 to 0.00343946 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | -0.0307503 | -0.184502 to 0.184502 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | AUC | -0.0673391 | -0.129795 to -0.0313417 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | NLL | 0.00239102 | 0.00153378 to 0.00327363 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | 4.73695e-15 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| Swap weight at r_B | AUC | 0.00579139 | -0.0517819 to 0.0756288 | 1/0/0 | 1/0/2 |
| Swap weight at r_B | NLL | -0.000506791 | -0.0011102 to 0.000322708 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | ACC | 0.153752 | -0.0922509 to 0.369004 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | AUC | 0.00034067 | -0.0470125 to 0.0677934 | 1/0/0 | 1/0/2 |
| Swap weight at r_C | NLL | -0.0008035 | -0.00152829 to 1.6502e-05 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | ACC | 0.153752 | -0.0922509 to 0.276753 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | AUC | -0.00545072 | -0.0132861 to 0.00476938 | 0/0/1 | 1/0/2 |
| Swap interaction at B_2 | NLL | -0.000296709 | -0.000418094 to -0.000165826 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | ACC | -0.461255 | -1.38376 to 0 | 0/0/1 | 0/2/1 |
| B_2_parallel − B_2 | AUC | -0.450593 | -0.698715 to -0.246645 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.012361 | 0.0104075 to 0.0134311 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -0.430504 | -1.47601 to 0.738007 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | AUC | 0.167723 | -0.284119 to 0.732441 | 1/0/0 | 2/0/1 |
| B_2_perpendicular − B_2 | NLL | -0.0421854 | -0.0625268 to -0.0230149 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.738007 | -2.02952 to 0.369004 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | AUC | -0.0497379 | -0.391771 to 0.476938 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0311539 | -0.04703 to -0.0176398 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.338253 | -1.01476 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2_parallel − C_2 | AUC | -0.397108 | -0.535534 to -0.239491 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0109648 | 0.00973917 to 0.0126242 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.307503 | -0.922509 to 0.830258 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | 0.156481 | -0.293658 to 0.842477 | 1/0/0 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | -0.0429881 | -0.0647915 to -0.0231925 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.676507 | -1.84502 to 0.461255 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | AUC | 0.0118099 | -0.337604 to 0.569601 | 1/0/0 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.0331843 | -0.0497544 to -0.0184482 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -1.07626 | -1.93727 to -0.553506 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | AUC | -0.650453 | -1.01963 to -0.413914 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0166406 | 0.0142475 to 0.0193364 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.738007 | -1.47601 to 0.553506 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | AUC | 0.198951 | -0.212238 to 0.67623 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0437907 | -0.0642677 to -0.0231809 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -1.66052 | -2.67528 to -0.922509 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -0.250733 | -0.654768 to 0.25925 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | NLL | -0.0284073 | -0.0434026 to -0.0136019 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.768758 | -1.84502 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -0.519181 | -0.740617 to -0.289229 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0136702 | 0.0127149 to 0.0155327 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.369004 | -1.38376 to 1.01476 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | AUC | 0.173401 | -0.220414 to 0.770937 | 1/0/0 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0448839 | -0.0674918 to -0.0232321 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -1.35301 | -2.67528 to -0.461255 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -0.137177 | -0.522588 to 0.442871 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0317692 | -0.0497244 to -0.0149502 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0922509 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | AUC | -0.00806253 | -0.0855082 to 0.109014 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.000488043 | -0.000244723 to 0.00188147 | 0/0/1 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.0922509 | -0.184502 to 0.461255 | 1/0/0 | 1/1/1 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.0727899 | -0.188391 to 0.0173742 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00108148 | 0.000245915 to 0.00257495 | 0/0/1 | 0/0/3 |
| C_2_constant − B_2_constant | ACC | 0.0307503 | 0 to 0.0922509 | 1/0/0 | 1/2/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000146198 | -0.00038482 to -1.77765e-05 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0177149 | -0.058936 to 0.146829 | 1/0/0 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.000369208 | -0.000763327 to 0.00236322 | 0/0/1 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.0615006 | 0 to 0.0922509 | 1/0/0 | 2/1/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.139107 | -0.295361 to -0.033045 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00224639 | 0.00098906 to 0.0029428 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -2.22946e-05 | -0.000307978 to 0.000395974 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 75.5 | -0.592251 | -1.23801 to 0.422509 | 0/0/1 | 1/0/2 |
| DisRFM-S | 76.6 | -1.69225 | -2.33801 to -0.677491 | 0/0/1 | 0/0/3 |
| DisRFM-H | 76.3 | -1.39225 | -2.03801 to -0.377491 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.25492 | 0.204917 | 0.179951 | 0.203608 | 0.176496 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0249657 | -0.0258605 to -0.0238071 | 0.0232247 |
| C_no_edge_minus_B_no_edge | -0.0271124 | -0.0301191 to -0.0238392 | 0.0251408 |


## M1->M2 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 77.7983 | 84.7744 | 0.758213 | 1 |
| A_mu | 76.1685 | 82.979 | 0.533398 | 1 |
| B_var | 76.599 | 82.9355 | 0.587383 | 1 |
| B_2 | 77.2755 | 83.7368 | 0.556648 | 1 |
| C_2 | 77.214 | 83.7504 | 0.558338 | 1 |
| B_no_edge | 77.3678 | 83.8582 | 0.558836 | 1 |
| C_no_edge | 77.2755 | 83.8512 | 0.560802 | 1 |
| w_B_r_C | 77.3063 | 83.6997 | 0.55907 | 1 |
| w_C_r_B | 77.1833 | 83.7774 | 0.555955 | 1 |
| B_2_parallel | 76.23 | 82.7297 | 0.578498 | 1 |
| B_2_perpendicular | 77.6445 | 84.0071 | 0.516586 | 1 |
| B_2_constant | 75.861 | 82.979 | 0.541444 | 1 |
| C_2_parallel | 76.3223 | 82.8047 | 0.578521 | 1 |
| C_2_perpendicular | 77.6138 | 83.9819 | 0.517618 | 1 |
| C_2_constant | 75.9225 | 82.979 | 0.541415 | 1 |
| B_no_edge_parallel | 76.5683 | 82.7162 | 0.583265 | 1 |
| B_no_edge_perpendicular | 77.9828 | 84.2138 | 0.51352 | 1 |
| B_no_edge_constant | 75.7688 | 82.979 | 0.542242 | 1 |
| C_no_edge_parallel | 76.4453 | 82.7864 | 0.583327 | 1 |
| C_no_edge_perpendicular | 77.9828 | 84.1234 | 0.515036 | 1 |
| C_no_edge_constant | 75.7688 | 82.979 | 0.542188 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.0922509 | -0.461255 to 0.184502 | 0/0/1 | 1/1/1 |
| C_no_edge − B_no_edge | AUC | -0.00706048 | -0.0541689 to 0.0277789 | 0/0/1 | 2/0/1 |
| C_no_edge − B_no_edge | NLL | 0.00196596 | 0.000679474 to 0.00386327 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | -0.0922509 | -0.461255 to 0.0922509 | 0/0/1 | 2/0/1 |
| B_2 − B_no_edge | AUC | -0.121417 | -0.197925 to -0.0781283 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | -0.00218739 | -0.00333662 to -0.00094112 | 1/0/0 | 3/0/0 |
| C_2 − C_no_edge | ACC | -0.0615006 | -0.0922509 to 0 | 0/0/1 | 0/1/2 |
| C_2 − C_no_edge | AUC | -0.100814 | -0.150353 to -0.0111116 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | -0.00246426 | -0.00612504 to -0.000340475 | 1/0/0 | 3/0/0 |
| Edge routing difference-in-differences | ACC | 0.0307503 | -0.184502 to 0.369004 | 1/0/0 | 1/0/2 |
| Edge routing difference-in-differences | AUC | 0.0206027 | -0.0722252 to 0.0770865 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | -0.000276872 | -0.00278842 to 0.00135715 | 1/0/0 | 1/0/2 |
| C_no_edge − A_0 | ACC | -0.522755 | -1.93727 to 0.553506 | 0/0/1 | 1/0/2 |
| C_no_edge − A_0 | AUC | -0.923187 | -2.04661 to 0.274317 | 0/0/1 | 1/0/2 |
| C_no_edge − A_0 | NLL | -0.197411 | -0.217109 to -0.171483 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 1.10701 | 0.830258 to 1.47601 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 0.872143 | 0.813228 to 0.954206 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | 0.0274035 | 0.0234808 to 0.0305231 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.676507 | 0 to 1.01476 | 1/0/0 | 2/1/0 |
| C_no_edge − B_var | AUC | 0.915663 | 0.760101 to 1.09796 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0265814 | -0.0302447 to -0.0196162 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.0615006 | -0.0922509 to 0 | 0/0/1 | 0/1/2 |
| C_2 − B_2 | AUC | 0.0135422 | -0.0444463 to 0.0621554 | 1/0/0 | 2/0/1 |
| C_2 − B_2 | NLL | 0.00168909 | 0.00107485 to 0.00203663 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | 0.0307503 | -0.184502 to 0.184502 | 1/0/0 | 2/0/1 |
| Swap representation at w_B | AUC | -0.0371543 | -0.0489604 to -0.0298624 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | NLL | 0.00242176 | 0.0020407 to 0.00272476 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | 0.0307503 | -0.0922509 to 0.0922509 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | AUC | -0.0270845 | -0.0447935 to -0.00972263 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | NLL | 0.00238298 | 0.00190907 to 0.00282227 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | -0.0922509 | -0.184502 to 0 | 0/0/1 | 0/1/2 |
| Swap weight at r_B | AUC | 0.0406267 | 0.000347237 to 0.0888926 | 1/0/0 | 3/0/0 |
| Swap weight at r_B | NLL | -0.000693888 | -0.000866493 to -0.00038095 | 1/0/0 | 3/0/0 |
| Swap weight at r_C | ACC | -0.0922509 | -0.184502 to 0.0922509 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | AUC | 0.0506966 | 0.00451408 to 0.0947956 | 1/0/0 | 3/0/0 |
| Swap weight at r_C | NLL | -0.00073267 | -0.000965852 to -0.000463181 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | ACC | 9.4739e-15 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| Swap interaction at B_2 | AUC | 0.0100699 | 0.00416684 to 0.0201397 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | NLL | -3.87819e-05 | -0.000131631 to 9.75166e-05 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | -1.04551 | -1.38376 to -0.830258 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | AUC | -1.0071 | -1.09588 to -0.899343 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.0218493 | 0.0178273 to 0.0242386 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | 0.369004 | -0.0922509 to 1.19926 | 1/0/0 | 1/1/1 |
| B_2_perpendicular − B_2 | AUC | 0.270266 | 0.0548634 to 0.484742 | 1/0/0 | 3/0/0 |
| B_2_perpendicular − B_2 | NLL | -0.0400627 | -0.0444005 to -0.0370461 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -1.41451 | -1.75277 to -1.10701 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -0.757786 | -0.779199 to -0.743087 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | NLL | -0.0152046 | -0.0158444 to -0.0145134 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.891759 | -1.10701 to -0.461255 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | AUC | -0.945641 | -1.03754 to -0.864967 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0201835 | 0.0157482 to 0.0230126 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | 0.399754 | -0.0922509 to 1.10701 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | AUC | 0.231491 | -0.0270845 to 0.406961 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | NLL | -0.0407193 | -0.0453266 to -0.0373671 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -1.29151 | -1.66052 to -0.830258 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -0.771328 | -0.813228 to -0.69864 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | NLL | -0.0169221 | -0.0175439 to -0.016092 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.799508 | -1.38376 to -0.461255 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | AUC | -1.14206 | -1.16394 to -1.10838 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0244292 | 0.0193364 to 0.0281623 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | 0.615006 | 0 to 0.922509 | 1/0/0 | 2/1/0 |
| B_no_edge_perpendicular − B_no_edge | AUC | 0.35557 | 0.185772 to 0.451408 | 1/0/0 | 3/0/0 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0453163 | -0.050926 to -0.0413373 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -1.59902 | -2.30627 to -1.19926 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -0.879203 | -0.948998 to -0.821215 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | -0.0165943 | -0.0169835 to -0.0159374 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.830258 | -1.01476 to -0.738007 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -1.06474 | -1.15387 to -0.969138 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0225251 | 0.0175716 to 0.0255308 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | 0.707257 | 0.184502 to 1.29151 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − C_no_edge | AUC | 0.272234 | 0.0750031 to 0.42849 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0457657 | -0.0508115 to -0.041122 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -1.50677 | -1.84502 to -1.19926 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -0.872143 | -0.954206 to -0.813228 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.0186137 | -0.0207441 to -0.0170419 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0922509 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | AUC | 0.0750031 | 0.0472242 to 0.120491 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | NLL | 2.32883e-05 | -0.000151087 to 0.000344257 | 0/0/1 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | ACC | -0.0307503 | -0.184502 to 0.276753 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.0252325 | -0.0590302 to -0.00104171 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00103251 | 0.000753787 to 0.00123316 | 0/0/1 | 0/0/3 |
| C_2_constant − B_2_constant | ACC | 0.0615006 | 0 to 0.184502 | 1/0/0 | 1/2/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -2.84342e-05 | -0.000503695 to 0.000256327 | 1/0/0 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | -0.123001 | -0.276753 to 0 | 0/0/1 | 0/1/2 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0702576 | 0.0378488 to 0.0878509 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 6.19298e-05 | -0.000636361 to 0.00123181 | 0/0/1 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | -4.73695e-15 | -0.0922509 to 0.184502 | 0/1/0 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.0903973 | -0.164937 to 0.00486131 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00151651 | 0.00079401 to 0.00218506 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -5.34239e-05 | -0.000392184 to 0.000250654 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 77.9 | -0.624477 | -0.685978 to -0.501476 | 0/0/1 | 0/0/3 |
| DisRFM-S | 78.7 | -1.42448 | -1.48598 to -1.30148 | 0/0/1 | 0/0/3 |
| DisRFM-H | 79 | -1.72448 | -1.78598 to -1.60148 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.28035 | 0.232896 | 0.216431 | 0.23358 | 0.215497 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0164641 | -0.0180722 to -0.015122 | 0.015475 |
| C_no_edge_minus_B_no_edge | -0.0180826 | -0.0193777 to -0.0169419 | 0.0169814 |


## M1->M3 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 65.3763 | 72.5258 | 1.17625 | 1 |
| A_mu | 66.7588 | 72.8414 | 0.857269 | 1 |
| B_var | 66.9739 | 73.2246 | 1.05313 | 1 |
| B_2 | 67.2811 | 73.2268 | 0.983929 | 1 |
| C_2 | 66.9739 | 73.021 | 0.998764 | 1 |
| B_no_edge | 67.7727 | 73.37 | 0.987558 | 1 |
| C_no_edge | 67.3425 | 73.1655 | 1.0071 | 1 |
| w_B_r_C | 66.7281 | 73.0245 | 0.998465 | 1 |
| w_C_r_B | 67.2504 | 73.2246 | 0.984163 | 1 |
| B_2_parallel | 66.9739 | 72.9926 | 0.990523 | 1 |
| B_2_perpendicular | 66.5131 | 72.9609 | 0.859163 | 1 |
| B_2_constant | 66.4516 | 72.8414 | 0.869599 | 1 |
| C_2_parallel | 67.0968 | 72.9755 | 0.997408 | 1 |
| C_2_perpendicular | 66.3902 | 72.7108 | 0.865732 | 1 |
| C_2_constant | 66.4516 | 72.8414 | 0.869272 | 1 |
| B_no_edge_parallel | 66.9432 | 73.0343 | 0.998028 | 1 |
| B_no_edge_perpendicular | 66.7896 | 73.0549 | 0.856444 | 1 |
| B_no_edge_constant | 66.5131 | 72.8414 | 0.870777 | 1 |
| C_no_edge_parallel | 67.0046 | 73.063 | 1.0078 | 1 |
| C_no_edge_perpendicular | 66.2673 | 72.7498 | 0.865514 | 1 |
| C_no_edge_constant | 66.4516 | 72.8414 | 0.870361 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.430108 | -0.737327 to 0.0921659 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | AUC | -0.2045 | -0.380193 to -0.103844 | 0/0/1 | 0/0/3 |
| C_no_edge − B_no_edge | NLL | 0.0195467 | 0.0172613 to 0.0212133 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | -0.491551 | -0.737327 to -0.184332 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | AUC | -0.143127 | -0.296844 to 0.00204956 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | NLL | -0.00362846 | -0.00889828 to 0.00595144 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.368664 | -0.737327 to 0.276498 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.144494 | -0.260977 to -0.0358673 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | -0.0083407 | -0.0118832 to -0.00641168 | 1/0/0 | 3/0/0 |
| Edge routing difference-in-differences | ACC | 0.122888 | -0.460829 to 1.01382 | 1/0/0 | 1/0/2 |
| Edge routing difference-in-differences | AUC | -0.00136637 | -0.138687 to 0.260977 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | NLL | -0.00471224 | -0.0178346 to 0.0024866 | 1/0/0 | 1/0/2 |
| C_no_edge − A_0 | ACC | 1.96621 | 1.10599 to 3.68664 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 0.639633 | 0.0450903 to 1.44169 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.16915 | -0.176934 to -0.158562 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.583717 | -0.276498 to 1.10599 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 0.324058 | -0.297186 to 1.50779 | 1/0/0 | 1/0/2 |
| C_no_edge − A_mu | NLL | 0.149835 | 0.100879 to 0.177286 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.368664 | -0.184332 to 1.19816 | 1/0/0 | 2/0/1 |
| C_no_edge − B_var | AUC | -0.0590956 | -0.365505 to 0.47379 | 0/0/1 | 1/0/2 |
| C_no_edge − B_var | NLL | -0.0460209 | -0.0544802 to -0.0293181 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.30722 | -0.829493 to 0.276498 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | AUC | -0.205867 | -0.268151 to -0.119216 | 0/0/1 | 0/0/3 |
| C_2 − B_2 | NLL | 0.0148344 | 0.00233079 to 0.0224246 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | -0.552995 | -1.10599 to -0.184332 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | AUC | -0.202337 | -0.269517 to -0.0816407 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | NLL | 0.0145355 | 0.00475977 to 0.0214478 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | -0.276498 | -0.460829 to 0.0921659 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | AUC | -0.203589 | -0.266784 to -0.0877894 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | NLL | 0.0146003 | 0.00520978 to 0.0213119 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | -0.030722 | -0.368664 to 0.184332 | 0/0/1 | 2/0/1 |
| Swap weight at r_B | AUC | -0.00227729 | -0.0314266 to 0.0365505 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | 0.000234092 | -0.002879 to 0.00514528 | 0/0/1 | 2/0/1 |
| Swap weight at r_C | ACC | 0.245776 | 0 to 0.460829 | 1/0/0 | 2/1/0 |
| Swap weight at r_C | AUC | -0.00352979 | -0.0375752 to 0.0392832 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | NLL | 0.0002989 | -0.00242898 to 0.00502559 | 0/0/1 | 2/0/1 |
| Swap interaction at B_2 | ACC | 0.276498 | -0.0921659 to 0.645161 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | AUC | -0.00125251 | -0.00614867 to 0.00273274 | 0/0/1 | 1/0/2 |
| Swap interaction at B_2 | NLL | 6.4808e-05 | -0.000135899 to 0.000450019 | 0/0/1 | 2/0/1 |
| B_2_parallel − B_2 | ACC | -0.30722 | -1.38249 to 0.276498 | 0/0/1 | 2/0/1 |
| B_2_parallel − B_2 | AUC | -0.234219 | -0.408545 to 0.0273274 | 0/0/1 | 1/0/2 |
| B_2_parallel − B_2 | NLL | 0.00659387 | -0.00433172 to 0.0258376 | 0/0/1 | 2/0/1 |
| B_2_perpendicular − B_2 | ACC | -0.768049 | -1.56682 to 0.645161 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | AUC | -0.265987 | -1.21949 to 0.505899 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | NLL | -0.124766 | -0.138717 to -0.105916 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.829493 | -1.56682 to -0.0921659 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -0.385431 | -1.59114 to 0.269175 | 0/0/1 | 2/0/1 |
| B_2_constant − B_2 | NLL | -0.11433 | -0.135726 to -0.0738641 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | 0.122888 | -1.01382 to 1.29032 | 1/0/0 | 2/0/1 |
| C_2_parallel − C_2 | AUC | -0.0454319 | -0.395906 to 0.351841 | 0/0/1 | 1/0/2 |
| C_2_parallel − C_2 | NLL | -0.00135538 | -0.015743 to 0.0240155 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | ACC | -0.583717 | -1.10599 to 0.460829 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.310166 | -1.12897 to 0.49531 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | -0.133032 | -0.147265 to -0.107173 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.522273 | -1.84332 to 0.276498 | 0/0/1 | 1/1/1 |
| C_2_constant − C_2 | AUC | -0.179564 | -1.47192 to 0.499409 | 0/0/1 | 2/0/1 |
| C_2_constant − C_2 | NLL | -0.129492 | -0.156061 to -0.0767012 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.829493 | -1.84332 to -0.276498 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | AUC | -0.335672 | -0.78703 to 0.0946213 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0104699 | -0.00233212 to 0.034456 | 0/0/1 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.983103 | -1.65899 to 0.276498 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.315063 | -1.00292 to 0.297186 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.131114 | -0.145478 to -0.110074 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -1.2596 | -2.21198 to -0.184332 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -0.528558 | -1.88798 to 0.167722 | 0/0/1 | 2/0/1 |
| B_no_edge_constant − B_no_edge | NLL | -0.116781 | -0.143051 to -0.0672828 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.337942 | -1.84332 to 0.460829 | 0/0/1 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | AUC | -0.102478 | -0.438605 to 0.237749 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − C_no_edge | NLL | 0.000695891 | -0.0123541 to 0.0186804 | 0/0/1 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | ACC | -1.07527 | -1.65899 to -0.276498 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.415719 | -1.05757 to 0.168405 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.14159 | -0.157236 to -0.114672 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.890937 | -1.56682 to -0.276498 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -0.324058 | -1.50779 to 0.297186 | 0/0/1 | 2/0/1 |
| C_no_edge_constant − C_no_edge | NLL | -0.136743 | -0.161778 to -0.0882443 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.122888 | 0 to 0.184332 | 1/0/0 | 2/1/0 |
| C_2_parallel − B_2_parallel | AUC | -0.0170797 | -0.106577 to 0.0563629 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.00688517 | 0.000508697 to 0.0144176 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | ACC | -0.122888 | -0.552995 to 0.552995 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.250046 | -0.480621 to -0.0286938 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00656863 | 0.0010736 to 0.0112002 | 0/0/1 | 0/0/3 |
| C_2_constant − B_2_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000327647 | -0.000506298 to -0.000237653 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0614439 | 0 to 0.0921659 | 1/0/0 | 2/1/0 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0286938 | -0.0317682 to 0.104186 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00977264 | 0.00438978 to 0.0176888 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | -0.522273 | -0.645161 to -0.460829 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.305156 | -0.434848 to -0.232625 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00906976 | 0.00176659 to 0.0155678 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0614439 | -0.0921659 to 0 | 0/0/1 | 0/1/2 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.00041608 | -0.000796045 to 0.000104335 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 67 | 0.34255 | -0.548387 to 0.834101 | 1/0/0 | 2/0/1 |
| DisRFM-S | 71.8 | -4.45745 | -5.34839 to -3.9659 | 0/0/1 | 0/0/3 |
| DisRFM-H | 68.3 | -0.95745 | -1.84839 to -0.465899 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.31788 | 0.424038 | 0.340306 | 0.433432 | 0.342298 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0837317 | -0.0951279 to -0.0776332 | 0.0856524 |
| C_no_edge_minus_B_no_edge | -0.0911339 | -0.100634 to -0.0838367 | 0.0934147 |


## M2->M0 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 70.9102 | 77.1761 | 1.06047 | 1 |
| A_mu | 75.3383 | 81.8609 | 0.543364 | 1 |
| B_var | 75.3998 | 81.6098 | 0.587717 | 1 |
| B_2 | 76.1378 | 82.2026 | 0.569214 | 1 |
| C_2 | 75.984 | 82.1105 | 0.574077 | 1 |
| B_no_edge | 76.0763 | 82.2691 | 0.569591 | 1 |
| C_no_edge | 76.107 | 82.2072 | 0.5747 | 1 |
| w_B_r_C | 75.9533 | 82.1363 | 0.575449 | 1 |
| w_C_r_B | 75.8918 | 82.1753 | 0.56875 | 1 |
| B_2_parallel | 75.0615 | 81.3279 | 0.598729 | 1 |
| B_2_perpendicular | 76.722 | 82.4707 | 0.531272 | 1 |
| B_2_constant | 75.1845 | 81.8609 | 0.544512 | 1 |
| C_2_parallel | 74.877 | 81.2479 | 0.601042 | 1 |
| C_2_perpendicular | 76.5068 | 82.3479 | 0.535238 | 1 |
| C_2_constant | 75.1538 | 81.8609 | 0.544413 | 1 |
| B_no_edge_parallel | 75.0615 | 81.3165 | 0.601829 | 1 |
| B_no_edge_perpendicular | 76.722 | 82.4731 | 0.531961 | 1 |
| B_no_edge_constant | 75.1538 | 81.8609 | 0.544592 | 1 |
| C_no_edge_parallel | 75.0615 | 81.2316 | 0.605162 | 1 |
| C_no_edge_perpendicular | 76.5068 | 82.4507 | 0.534973 | 1 |
| C_no_edge_constant | 75.1845 | 81.8609 | 0.544442 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.0307503 | 0 to 0.0922509 | 1/0/0 | 1/2/0 |
| C_no_edge − B_no_edge | AUC | -0.0618884 | -0.136268 to 0.0231656 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | NLL | 0.00510896 | 0.00309659 to 0.00622986 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | 0.0615006 | -0.276753 to 0.369004 | 1/0/0 | 2/0/1 |
| B_2 − B_no_edge | AUC | -0.0665443 | -0.115147 to -0.00476938 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | -0.000376529 | -0.0033985 to 0.00161779 | 1/0/0 | 1/0/2 |
| C_2 − C_no_edge | ACC | -0.123001 | -0.645756 to 0.276753 | 0/0/1 | 1/1/1 |
| C_2 − C_no_edge | AUC | -0.0967503 | -0.180896 to -0.0180555 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | -0.000623029 | -0.00285015 to 0.000729363 | 1/0/0 | 1/0/2 |
| Edge routing difference-in-differences | ACC | -0.184502 | -0.369004 to -0.0922509 | 0/0/1 | 0/0/3 |
| Edge routing difference-in-differences | AUC | -0.0302061 | -0.101179 to 0.0238469 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | NLL | -0.0002465 | -0.00136609 to 0.000548345 | 1/0/0 | 1/0/2 |
| C_no_edge − A_0 | ACC | 5.1968 | 4.24354 to 5.99631 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 5.03113 | 3.97596 to 6.1847 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.485772 | -0.511775 to -0.446721 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.768758 | -0.645756 to 3.04428 | 1/0/0 | 1/0/2 |
| C_no_edge − A_mu | AUC | 0.346348 | -0.0626833 to 0.903457 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0313357 | 0.00889754 to 0.0502489 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.707257 | -0.369004 to 1.75277 | 1/0/0 | 2/0/1 |
| C_no_edge − B_var | AUC | 0.597422 | 0.385979 to 0.709275 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.013017 | -0.0229313 to -0.0026521 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.153752 | -0.369004 to 0 | 0/0/1 | 0/1/2 |
| C_2 − B_2 | AUC | -0.0920945 | -0.237447 to 0.00987944 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | NLL | 0.00486246 | 0.0017305 to 0.0067782 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | -0.184502 | -0.369004 to -0.0922509 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | AUC | -0.0663171 | -0.260953 to 0.0357704 | 0/0/1 | 2/0/1 |
| Swap representation at w_B | NLL | 0.00623452 | 0.00235881 to 0.00834204 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | 0.0922509 | -0.0922509 to 0.461255 | 1/0/0 | 1/0/2 |
| Swap representation at w_C | AUC | -0.0648409 | -0.256525 to 0.0415618 | 0/0/1 | 2/0/1 |
| Swap representation at w_C | NLL | 0.0053265 | 0.00111337 to 0.00780888 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | -0.246002 | -0.830258 to 0.0922509 | 0/0/1 | 1/1/1 |
| Swap weight at r_B | AUC | -0.0272536 | -0.0691561 to 0.0190775 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | -0.000464038 | -0.00103068 to 0.000617124 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | ACC | 0.0307503 | 0 to 0.0922509 | 1/0/0 | 1/2/0 |
| Swap weight at r_C | AUC | -0.0257774 | -0.0844862 to 0.0235062 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | NLL | -0.00137206 | -0.00192403 to -0.000628313 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | ACC | 0.276753 | 0 to 0.830258 | 1/0/0 | 1/2/0 |
| Swap interaction at B_2 | AUC | 0.00147624 | -0.0153302 to 0.0153302 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | NLL | -0.000908022 | -0.00124544 to -0.000533152 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | ACC | -1.07626 | -2.76753 to 0 | 0/0/1 | 0/1/2 |
| B_2_parallel − B_2 | AUC | -0.874728 | -1.22369 to -0.514412 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.0295147 | 0.0218963 to 0.0376367 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | 0.584256 | -0.0922509 to 1.29151 | 1/0/0 | 2/0/1 |
| B_2_perpendicular − B_2 | AUC | 0.268107 | 0.0286163 to 0.618998 | 1/0/0 | 3/0/0 |
| B_2_perpendicular − B_2 | NLL | -0.0379429 | -0.0518709 to -0.020395 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.95326 | -1.84502 to -0.184502 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -0.341692 | -0.860874 to 0.00613206 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0247021 | -0.0440373 to -0.00496485 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -1.10701 | -2.58303 to -0.184502 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | AUC | -0.862577 | -1.32657 to -0.280031 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0269653 | 0.014644 to 0.0338473 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | 0.522755 | -0.0922509 to 1.10701 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | AUC | 0.237447 | -0.0851676 to 0.674527 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | NLL | -0.0388388 | -0.0553898 to -0.0169643 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.830258 | -1.56827 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -0.249598 | -0.812158 to 0.243579 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.029664 | -0.0502686 to -0.00679782 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -1.01476 | -2.85978 to 0.0922509 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | AUC | -0.952628 | -1.33032 to -0.5386 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0322376 | 0.0230056 to 0.0424271 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | 0.645756 | -0.738007 to 1.56827 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | AUC | 0.203948 | -0.136949 to 0.746749 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.03763 | -0.0580354 to -0.0159902 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -0.922509 | -2.21402 to 0.184502 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | AUC | -0.408236 | -0.97602 to -0.0735848 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | -0.0249994 | -0.0434445 to -0.00311154 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -1.04551 | -3.04428 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − C_no_edge | AUC | -0.97568 | -1.39573 to -0.424134 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0304625 | 0.018539 to 0.039224 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | 0.399754 | -0.461255 to 1.38376 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | AUC | 0.243466 | -0.208831 to 0.851335 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0397271 | -0.0618394 to -0.0143593 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.922509 | -2.12177 to 0.184502 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | AUC | -0.346348 | -0.903457 to 0.0626833 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0302581 | -0.0495304 to -0.00649549 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | -0.184502 | -0.276753 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_2_parallel − B_2_parallel | AUC | -0.0799439 | -0.151598 to -0.00306603 | 0/0/1 | 0/0/3 |
| C_2_parallel − B_2_parallel | NLL | 0.0023131 | -0.00117366 to 0.00512413 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | -0.215252 | -0.369004 to 0 | 0/0/1 | 0/1/2 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.122755 | -0.271174 to 0.0654087 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00396652 | 0.00325927 to 0.00516114 | 0/0/1 | 0/0/3 |
| C_2_constant − B_2_constant | ACC | -0.0307503 | -0.0922509 to 0 | 0/0/1 | 0/2/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -9.94023e-05 | -0.000152651 to -4.30813e-05 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 4.73695e-15 | -0.184502 to 0.184502 | 0/1/0 | 1/1/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0849404 | -0.137971 to -0.0218029 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00333381 | 0.00153387 to 0.00544074 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | -0.215252 | -0.738007 to 0.276753 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.0223707 | -0.144444 to 0.127751 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.0030118 | 0.00188211 to 0.00472748 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.0307503 | 0 to 0.0922509 | 1/0/0 | 1/2/0 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000149715 | -0.000287366 to -7.6347e-05 | 1/0/0 | 3/0/0 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 75.5 | 0.607011 | -0.0387454 to 1.52952 | 1/0/0 | 2/0/1 |
| DisRFM-S | 75.8 | 0.307011 | -0.338745 to 1.22952 | 1/0/0 | 2/0/1 |
| DisRFM-H | 76.1 | 0.00701107 | -0.638745 to 0.92952 | 1/0/0 | 1/0/2 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.25387 | 0.209112 | 0.177589 | 0.20629 | 0.172274 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0315235 | -0.036496 to -0.0265255 | 0.0292892 |
| C_no_edge_minus_B_no_edge | -0.0340163 | -0.0380481 to -0.0315476 | 0.0314499 |


## M2->M1 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 81.5806 | 85.4405 | 0.646153 | 1 |
| A_mu | 80.2891 | 84.7071 | 0.447158 | 1 |
| B_var | 80.6273 | 85.341 | 0.448496 | 1 |
| B_2 | 81.7958 | 86.5478 | 0.426809 | 1 |
| C_2 | 81.7036 | 86.4778 | 0.42806 | 1 |
| B_no_edge | 82.0418 | 86.7828 | 0.422998 | 1 |
| C_no_edge | 81.8881 | 86.6707 | 0.425063 | 1 |
| w_B_r_C | 81.6113 | 86.4742 | 0.428198 | 1 |
| w_C_r_B | 81.7036 | 86.5323 | 0.426921 | 1 |
| B_2_parallel | 80.6888 | 84.8285 | 0.457253 | 1 |
| B_2_perpendicular | 80.6888 | 86.2583 | 0.432443 | 1 |
| B_2_constant | 80.4428 | 84.7071 | 0.446009 | 1 |
| C_2_parallel | 80.8733 | 84.8011 | 0.458183 | 1 |
| C_2_perpendicular | 80.7811 | 86.1768 | 0.433602 | 1 |
| C_2_constant | 80.4428 | 84.7071 | 0.446014 | 1 |
| B_no_edge_parallel | 80.6581 | 84.8524 | 0.457862 | 1 |
| B_no_edge_perpendicular | 80.8733 | 86.4469 | 0.430732 | 1 |
| B_no_edge_constant | 80.4736 | 84.7071 | 0.446018 | 1 |
| C_no_edge_parallel | 80.7196 | 84.8566 | 0.458395 | 1 |
| C_no_edge_perpendicular | 80.7503 | 86.294 | 0.432185 | 1 |
| C_no_edge_constant | 80.4428 | 84.7071 | 0.446013 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.153752 | -0.276753 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_no_edge − B_no_edge | AUC | -0.112132 | -0.219538 to 0.00421451 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | NLL | 0.00206445 | -0.000427363 to 0.00483392 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | ACC | -0.246002 | -0.553506 to 0.0922509 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.234991 | -0.414938 to -0.0831408 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00381053 | 0.000531181 to 0.007555 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | -0.184502 | -0.461255 to 0.184502 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.192846 | -0.265897 to -0.05862 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.0029977 | 0.00037008 to 0.00472906 | 0/0/1 | 0/0/3 |
| Edge routing difference-in-differences | ACC | 0.0615006 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.0421451 | -0.0471259 to 0.14904 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | -0.000812831 | -0.00366104 to 0.00138365 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | ACC | 0.307503 | -1.19926 to 2.12177 | 1/0/0 | 1/1/1 |
| C_no_edge − A_0 | AUC | 1.23019 | -0.195017 to 3.56605 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | NLL | -0.22109 | -0.238639 to -0.195637 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 1.59902 | 1.29151 to 2.02952 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 1.96358 | 1.795 to 2.18312 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | -0.0220956 | -0.0348685 to -0.0151258 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | ACC | 1.26076 | 1.10701 to 1.47601 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 1.32961 | 0.824512 to 1.71799 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0234336 | -0.0288242 to -0.0191929 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.0922509 | -0.276753 to 0 | 0/0/1 | 0/2/1 |
| C_2 − B_2 | AUC | -0.0699864 | -0.0965506 to -0.0429114 | 0/0/1 | 0/0/3 |
| C_2 − B_2 | NLL | 0.00125162 | 0.000956286 to 0.0016257 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | -0.184502 | -0.369004 to 0.0922509 | 0/0/1 | 1/0/2 |
| Swap representation at w_B | AUC | -0.0735624 | -0.130267 to -0.036398 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | NLL | 0.00138927 | 0.00126928 to 0.00153299 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | 0 | -0.276753 to 0.276753 | 0/1/0 | 1/1/1 |
| Swap representation at w_C | AUC | -0.0545332 | -0.0992326 to -0.0237545 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | NLL | 0.00113905 | 0.00104886 to 0.00124323 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | -0.0922509 | -0.276753 to 0 | 0/0/1 | 0/2/1 |
| Swap weight at r_B | AUC | -0.0154532 | -0.0559381 to 0.0287353 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | 0.000112569 | -9.25697e-05 to 0.000382472 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | ACC | 0.0922509 | -0.0922509 to 0.276753 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | AUC | 0.00357595 | -0.0601526 to 0.0597694 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | NLL | -0.000137649 | -0.000409258 to 0.000356419 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | ACC | 0.184502 | 0.0922509 to 0.276753 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | AUC | 0.0190292 | -0.00421451 to 0.0310341 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | NLL | -0.000250218 | -0.000407912 to -2.60528e-05 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | ACC | -1.10701 | -1.84502 to -0.645756 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | AUC | -1.71927 | -2.07775 to -1.32221 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.0304441 | 0.0249712 to 0.0404981 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -1.10701 | -1.84502 to -0.369004 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.289524 | -0.996157 to 0.510722 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | NLL | 0.00563481 | -0.00681041 to 0.0252697 | 0/0/1 | 2/0/1 |
| B_2_constant − B_2 | ACC | -1.35301 | -2.21402 to -0.738007 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -1.84072 | -1.97201 to -1.71722 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | NLL | 0.0192002 | 0.0106031 to 0.0301139 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | ACC | -0.830258 | -1.56827 to -0.461255 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | AUC | -1.67674 | -1.90228 to -1.27815 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0301231 | 0.0254308 to 0.0389149 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.922509 | -2.39852 to 0.645756 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.301018 | -1.09807 to 0.48965 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | 0.00554198 | -0.00800128 to 0.0274113 | 0/0/1 | 2/0/1 |
| C_2_constant − C_2 | ACC | -1.26076 | -2.21402 to -0.461255 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -1.77073 | -1.9291 to -1.64672 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | NLL | 0.0179533 | 0.00944484 to 0.0291579 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | ACC | -1.38376 | -1.84502 to -1.10701 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | AUC | -1.93037 | -2.36396 to -1.35554 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0348638 | 0.0277904 to 0.0465628 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -1.16851 | -1.93727 to -0.0922509 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.335884 | -1.1111 to 0.512255 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | NLL | 0.00773421 | -0.00474652 to 0.0294922 | 0/0/1 | 2/0/1 |
| B_no_edge_constant − B_no_edge | ACC | -1.56827 | -2.12177 to -0.922509 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -2.07571 | -2.1789 to -1.91607 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | 0.0230197 | 0.0174188 to 0.0334695 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | ACC | -1.16851 | -1.93727 to -0.738007 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -1.81403 | -2.11607 to -1.24022 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.033332 | 0.0261009 to 0.0426803 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -1.13776 | -2.02952 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.376624 | -1.21225 to 0.490416 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | 0.00712269 | -0.00750123 to 0.031412 | 0/0/1 | 2/0/1 |
| C_no_edge_constant − C_no_edge | ACC | -1.44526 | -2.02952 to -0.922509 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.96358 | -2.18312 to -1.795 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | 0.0209501 | 0.0133286 to 0.033893 | 0/0/1 | 0/0/3 |
| C_2_parallel − B_2_parallel | ACC | 0.184502 | 0.0922509 to 0.276753 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | AUC | -0.0274582 | -0.134864 to 0.10498 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.000930633 | -0.000410287 to 0.00200862 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.0922509 | -0.553506 to 0.738007 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.0814805 | -0.144826 to -0.00804588 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00115879 | -1.79809e-05 to 0.00309792 | 0/0/1 | 1/0/2 |
| C_2_constant − B_2_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | 4.76603e-06 | -7.16791e-07 to 1.46571e-05 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0615006 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.00421451 | -0.00996157 to 0.0283522 | 1/0/0 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.000532649 | 9.72676e-05 to 0.000951363 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | -0.123001 | -0.276753 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.152872 | -0.241377 to -0.0969338 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00145294 | 0.000787144 to 0.00207921 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0307503 | -0.0922509 to 0 | 0/0/1 | 0/2/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -5.1722e-06 | -8.2758e-06 to -3.39552e-06 | 1/0/0 | 3/0/0 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 82.3 | -0.411931 | -1.76494 to 0.72583 | 0/0/1 | 1/0/2 |
| DisRFM-S | 83.1 | -1.21193 | -2.56494 to -0.0741697 | 0/0/1 | 0/0/3 |
| DisRFM-H | 83.3 | -1.41193 | -2.76494 to -0.27417 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.24158 | 0.188179 | 0.177635 | 0.184443 | 0.173182 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0105437 | -0.0141141 to -0.00724452 | 0.00990993 |
| C_no_edge_minus_B_no_edge | -0.0112614 | -0.0138032 to -0.00963407 | 0.0105405 |


## M2->M3 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 70.4762 | 76.4733 | 1.18961 | 1 |
| A_mu | 69.831 | 74.6146 | 0.77273 | 1 |
| B_var | 70.937 | 76.4092 | 0.845301 | 1 |
| B_2 | 70.3533 | 75.845 | 0.816156 | 1 |
| C_2 | 70.1997 | 75.7628 | 0.823252 | 1 |
| B_no_edge | 70.5376 | 76.1479 | 0.814865 | 1 |
| C_no_edge | 70.3533 | 76.0368 | 0.820569 | 1 |
| w_B_r_C | 70.1382 | 75.7842 | 0.823859 | 1 |
| w_C_r_B | 70.1382 | 75.8184 | 0.815818 | 1 |
| B_2_parallel | 70.5069 | 76.3777 | 0.835119 | 1 |
| B_2_perpendicular | 69.0323 | 73.5323 | 0.782654 | 1 |
| B_2_constant | 69.5238 | 74.6146 | 0.777004 | 1 |
| C_2_parallel | 70.3533 | 76.3153 | 0.837943 | 1 |
| C_2_perpendicular | 69.5853 | 73.5566 | 0.784437 | 1 |
| C_2_constant | 69.5238 | 74.6146 | 0.777038 | 1 |
| B_no_edge_parallel | 70.3533 | 76.3997 | 0.841886 | 1 |
| B_no_edge_perpendicular | 69.4009 | 73.8578 | 0.777173 | 1 |
| B_no_edge_constant | 69.4931 | 74.6146 | 0.777136 | 1 |
| C_no_edge_parallel | 70.4455 | 76.368 | 0.843714 | 1 |
| C_no_edge_perpendicular | 69.5853 | 73.7728 | 0.780113 | 1 |
| C_no_edge_constant | 69.4931 | 74.6146 | 0.777072 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.184332 | -0.645161 to 0.276498 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | AUC | -0.111132 | -0.287963 to 0.0908638 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | NLL | 0.00570429 | -0.00300293 to 0.0125652 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | ACC | -0.184332 | -0.737327 to 0.276498 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.302879 | -0.67123 to -0.00683186 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00129077 | -0.00876525 to 0.01538 | 0/0/1 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.15361 | -0.184332 to -0.0921659 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | AUC | -0.273958 | -0.545183 to -0.118874 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00268241 | -0.00173964 to 0.00925723 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | ACC | 0.030722 | -0.460829 to 0.645161 | 1/0/0 | 1/0/2 |
| Edge routing difference-in-differences | AUC | 0.0289215 | -0.150984 to 0.126048 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | 0.00139163 | -0.00612277 to 0.00702561 | 0/0/1 | 1/0/2 |
| C_no_edge − A_0 | ACC | -0.122888 | -1.84332 to 1.01382 | 0/0/1 | 2/0/1 |
| C_no_edge − A_0 | AUC | -0.436556 | -2.43317 to 0.786176 | 0/0/1 | 2/0/1 |
| C_no_edge − A_0 | NLL | -0.369037 | -0.396354 to -0.349075 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.522273 | -0.276498 to 1.47465 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 1.42217 | 0.437581 to 2.18961 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | 0.0478392 | 0.0372985 to 0.0626162 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | -0.583717 | -1.19816 to 0.184332 | 0/0/1 | 1/0/2 |
| C_no_edge − B_var | AUC | -0.37245 | -0.800694 to -0.0782248 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | NLL | -0.0247319 | -0.0290078 to -0.0206258 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.15361 | -0.276498 to 0 | 0/0/1 | 0/1/2 |
| C_2 − B_2 | AUC | -0.0822101 | -0.176262 to -0.0102478 | 0/0/1 | 0/0/3 |
| C_2 − B_2 | NLL | 0.00709593 | 0.00142786 to 0.0158372 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | -0.215054 | -0.368664 to 0 | 0/0/1 | 0/1/2 |
| Swap representation at w_B | AUC | -0.0608036 | -0.138004 to 0.0122973 | 0/0/1 | 1/0/2 |
| Swap representation at w_B | NLL | 0.00770327 | 0.0035325 to 0.0122513 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | 0.0614439 | -0.184332 to 0.276498 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | AUC | -0.0555658 | -0.125706 to 0.0208372 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | NLL | 0.0074342 | 0.00288733 to 0.0124075 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | -0.215054 | -0.276498 to -0.0921659 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | AUC | -0.0266443 | -0.0505558 to 0.00170797 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | -0.000338274 | -0.00298509 to 0.00342974 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | ACC | 0.0614439 | -0.184332 to 0.276498 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | AUC | -0.0214065 | -0.0382584 to -0.00341593 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | NLL | -0.000607344 | -0.00330336 to 0.00358598 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | ACC | 0.276498 | 0.0921659 to 0.552995 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | AUC | 0.00523776 | -0.0051239 to 0.0122973 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | NLL | -0.00026907 | -0.000645173 to 0.00015624 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | 0.15361 | -0.552995 to 0.645161 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | AUC | 0.532657 | -0.0546549 to 1.35373 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | NLL | 0.0189628 | -0.00160049 to 0.0444727 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | ACC | -1.32104 | -2.76498 to -0.368664 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -2.3127 | -3.84941 to -0.981055 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | NLL | -0.0335017 | -0.0594779 to 0.000648924 | 1/0/0 | 2/0/1 |
| B_2_constant − B_2 | ACC | -0.829493 | -1.38249 to -0.0921659 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -1.23042 | -1.69669 to -0.339885 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | NLL | -0.0391518 | -0.0525443 to -0.0163545 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | 0.15361 | -0.552995 to 0.645161 | 1/0/0 | 2/0/1 |
| C_2_parallel − C_2 | AUC | 0.55247 | 0.00649027 to 1.32948 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | NLL | 0.0146916 | -0.000860652 to 0.037615 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | ACC | -0.614439 | -1.84332 to 0.368664 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -2.20624 | -3.69091 to -0.933915 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | NLL | -0.0388146 | -0.0590951 to -0.00588086 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.675883 | -1.38249 to 0.0921659 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | AUC | -1.14821 | -1.64443 to -0.279765 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | NLL | -0.0462142 | -0.056542 to -0.0321709 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.184332 | -0.921659 to 1.01382 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | AUC | 0.251754 | -0.404446 to 0.805476 | 1/0/0 | 2/0/1 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0270212 | 0.0154368 to 0.0468745 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -1.13671 | -2.58065 to -0.0921659 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -2.29015 | -3.9273 to -1.04903 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0376918 | -0.0655645 to 0.00107134 | 1/0/0 | 2/0/1 |
| B_no_edge_constant − B_no_edge | ACC | -1.04455 | -2.11982 to 0.0921659 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | AUC | -1.5333 | -2.32591 to -0.346717 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | -0.037729 | -0.0610084 to -0.0191894 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | 0.0921659 | -0.645161 to 0.645161 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | AUC | 0.331231 | -0.196074 to 0.982763 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0231449 | 0.0140012 to 0.0390599 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.768049 | -1.84332 to -0.184332 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -2.26396 | -3.98673 to -0.968416 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0404561 | -0.0660654 to -0.0031833 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.860215 | -1.47465 to -0.184332 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.42217 | -2.18961 to -0.437581 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.0434975 | -0.0579544 to -0.0318748 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | -0.15361 | -0.276498 to 0.0921659 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | AUC | -0.0623977 | -0.115117 to -0.0345009 | 0/0/1 | 0/0/3 |
| C_2_parallel − B_2_parallel | NLL | 0.00282469 | -0.0026732 to 0.00897958 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.552995 | 0.184332 to 0.921659 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.0242531 | -0.0625115 to 0.148251 | 1/0/0 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00178303 | -0.00510192 to 0.00604553 | 0/0/1 | 1/0/2 |
| C_2_constant − B_2_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | 3.35008e-05 | 2.08034e-05 to 5.47703e-05 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0921659 | -0.0921659 to 0.276498 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0316543 | -0.0795912 to 0.0409912 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00182804 | -0.002066 to 0.00475049 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.184332 | 0.0921659 to 0.276498 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.0849428 | -0.230575 to 0.17148 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00293998 | -0.00350393 to 0.00902789 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -6.42377e-05 | -0.000123503 to 5.10644e-05 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 71.8 | -1.4467 | -3.13641 to -0.279263 | 0/0/1 | 0/0/3 |
| DisRFM-S | 73.1 | -2.7467 | -4.43641 to -1.57926 | 0/0/1 | 0/0/3 |
| DisRFM-H | 73.3 | -2.9467 | -4.63641 to -1.77926 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.31391 | 0.38869 | 0.3379 | 0.393802 | 0.337461 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0507897 | -0.0566651 to -0.0445263 | 0.0520381 |
| C_no_edge_minus_B_no_edge | -0.0563414 | -0.0584695 to -0.0526582 | 0.0577004 |


## M3->M0 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 59.8708 | 63.6997 | 1.54205 | 1 |
| A_mu | 63.4994 | 70.1196 | 0.710707 | 1 |
| B_var | 63.3456 | 69.7438 | 0.800567 | 1 |
| B_2 | 64.0529 | 69.8321 | 0.774867 | 1 |
| C_2 | 65.7749 | 71.0895 | 0.766028 | 1 |
| B_no_edge | 64.4526 | 70.0479 | 0.776213 | 1 |
| C_no_edge | 66.0824 | 71.3008 | 0.764319 | 1 |
| w_B_r_C | 65.8672 | 71.2421 | 0.765913 | 1 |
| w_C_r_B | 63.7146 | 69.756 | 0.775222 | 1 |
| B_2_parallel | 65.4367 | 70.4305 | 0.768668 | 1 |
| B_2_perpendicular | 60.9779 | 69.158 | 0.735563 | 1 |
| B_2_constant | 63.6224 | 70.1196 | 0.706783 | 1 |
| C_2_parallel | 65.4982 | 70.6356 | 0.772382 | 1 |
| C_2_perpendicular | 63.1611 | 70.6657 | 0.715747 | 1 |
| C_2_constant | 63.7146 | 70.1196 | 0.707231 | 1 |
| B_no_edge_parallel | 65.7442 | 70.6119 | 0.767855 | 1 |
| B_no_edge_perpendicular | 60.7626 | 69.1576 | 0.746333 | 1 |
| B_no_edge_constant | 63.6531 | 70.1196 | 0.706503 | 1 |
| C_no_edge_parallel | 66.0517 | 70.8683 | 0.771843 | 1 |
| C_no_edge_perpendicular | 62.4231 | 70.5983 | 0.718517 | 1 |
| C_no_edge_constant | 63.7761 | 70.1196 | 0.707402 | 1 |
| B_no_edge_historical | 64.4526 | 70.0479 | 0.776213 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 1.62977 | 1.10701 to 2.39852 | 1/0/0 | 3/0/0 |
| C_no_edge − B_no_edge | AUC | 1.25287 | 1.0261 to 1.50202 | 1/0/0 | 3/0/0 |
| C_no_edge − B_no_edge | NLL | -0.0118936 | -0.0234614 to 0.0104216 | 1/0/0 | 2/0/1 |
| B_2 − B_no_edge | ACC | -0.399754 | -1.01476 to 0.0922509 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.215871 | -0.371671 to 0.00102201 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | NLL | -0.00134524 | -0.00761821 to 0.00618547 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.307503 | -0.922509 to 0.553506 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.211329 | -0.440487 to 0.186006 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | NLL | 0.00170938 | -0.00247864 to 0.00975775 | 0/0/1 | 2/0/1 |
| Edge routing difference-in-differences | ACC | 0.0922509 | -0.276753 to 0.461255 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.00454227 | -0.163522 to 0.184984 | 1/0/0 | 1/0/2 |
| Edge routing difference-in-differences | NLL | 0.00305462 | 0.000124343 to 0.00546724 | 0/0/1 | 0/0/3 |
| C_no_edge − A_0 | ACC | 6.21156 | 4.61255 to 9.13284 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 7.60109 | 4.91519 to 9.42345 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.777731 | -0.886916 to -0.696176 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 2.58303 | 1.29151 to 4.98155 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 1.18122 | -0.273218 to 2.9502 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0536116 | 0.0298549 to 0.0934944 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 2.73678 | 0.553506 to 6.91882 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 1.55698 | 0.507939 to 3.53343 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0362478 | -0.0640233 to -0.0114345 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 1.72202 | 1.47601 to 2.12177 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | AUC | 1.25741 | 1.06698 to 1.49418 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | NLL | -0.00883901 | -0.0198892 to 0.0105459 | 1/0/0 | 2/0/1 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 1.81427 | 1.38376 to 2.67528 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | AUC | 1.41003 | 1.20325 to 1.77046 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | NLL | -0.00895494 | -0.0254945 to 0.0169143 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | ACC | 2.06027 | 1.56827 to 2.39852 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | AUC | 1.3335 | 1.11433 to 1.73674 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | NLL | -0.00919364 | -0.0240033 to 0.0140784 | 1/0/0 | 2/0/1 |
| Swap weight at r_B | ACC | -0.338253 | -0.922509 to 0 | 0/0/1 | 0/1/2 |
| Swap weight at r_B | AUC | -0.076083 | -0.242557 to 0.0616613 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | 0.00035463 | -0.00353249 to 0.00411412 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | ACC | -0.0922509 | -0.553506 to 0.184502 | 0/0/1 | 2/0/1 |
| Swap weight at r_C | AUC | -0.15262 | -0.276284 to 0.00783542 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | NLL | 0.000115925 | -0.00636843 to 0.00560531 | 0/0/1 | 1/0/2 |
| Swap interaction at B_2 | ACC | 0.246002 | -0.461255 to 1.01476 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | AUC | -0.0765372 | -0.142059 to -0.0337264 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | NLL | -0.000238704 | -0.00283594 to 0.0014912 | 1/0/0 | 1/0/2 |
| B_2_parallel − B_2 | ACC | 1.38376 | 0 to 2.76753 | 1/0/0 | 2/1/0 |
| B_2_parallel − B_2 | AUC | 0.598444 | 0.193841 to 1.0554 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | NLL | -0.00619985 | -0.0272601 to 0.0223174 | 1/0/0 | 2/0/1 |
| B_2_perpendicular − B_2 | ACC | -3.07503 | -4.79705 to -0.830258 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.674073 | -2.27193 to 0.225183 | 0/0/1 | 2/0/1 |
| B_2_perpendicular − B_2 | NLL | -0.0393041 | -0.0868957 to -0.0119611 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.430504 | -2.49077 to 1.29151 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | AUC | 0.287526 | -1.07652 to 1.78068 | 1/0/0 | 2/0/1 |
| B_2_constant − B_2 | NLL | -0.0680844 | -0.0801314 to -0.0519138 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.276753 | -1.47601 to 0.461255 | 0/0/1 | 2/0/1 |
| C_2_parallel − C_2 | AUC | -0.453886 | -0.552567 to -0.271514 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.00635305 | 0.000983443 to 0.0144315 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -2.61378 | -4.98155 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.423794 | -2.2365 to 1.15249 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | -0.0502814 | -0.100564 to -0.0147175 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -2.06027 | -4.05904 to -0.830258 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -0.969888 | -2.5707 to 0.713704 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.058797 | -0.0903907 to -0.0343776 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | 1.29151 | 0.184502 to 3.32103 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | AUC | 0.563923 | 0.121619 to 0.814202 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | NLL | -0.00835735 | -0.0300634 to 0.0222106 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | ACC | -3.69004 | -6.45756 to -0.645756 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.890285 | -3.17096 to 0.331131 | 0/0/1 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0298793 | -0.0870611 to 0.000228308 | 1/0/0 | 2/0/1 |
| B_no_edge_constant − B_no_edge | ACC | -0.799508 | -3.59779 to 1.01476 | 0/0/1 | 2/0/1 |
| B_no_edge_constant − B_no_edge | AUC | 0.0716543 | -1.44819 to 1.50372 | 1/0/0 | 2/0/1 |
| B_no_edge_constant − B_no_edge | NLL | -0.0697093 | -0.0826238 to -0.0603673 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.0307503 | -0.553506 to 0.922509 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − C_no_edge | AUC | -0.432538 | -0.536556 to -0.2337 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.00752419 | 0.0022571 to 0.0135597 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -3.65929 | -5.90406 to -0.553506 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.702462 | -2.65587 to 1.05097 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0458021 | -0.0994552 to -0.015629 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -2.30627 | -4.8893 to -0.553506 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.18122 | -2.9502 to 0.273218 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0569166 | -0.0927899 to -0.0368281 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0615006 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | AUC | 0.205083 | -0.259931 to 0.479664 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | NLL | 0.00371388 | 0.000127254 to 0.00835436 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | ACC | 2.18327 | 1.29151 to 2.76753 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 1.50769 | 0.999186 to 1.99428 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.0198163 | -0.0363958 to -0.00312288 | 1/0/0 | 3/0/0 |
| C_2_constant − B_2_constant | ACC | 0.0922509 | -0.0922509 to 0.369004 | 1/0/0 | 1/1/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | 0.000448391 | 0.000286603 to 0.000696149 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.307503 | 0 to 0.553506 | 1/0/0 | 2/1/0 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.256411 | -0.062002 to 0.67078 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.0039879 | 0.00133394 to 0.0088591 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 1.66052 | 1.19926 to 1.93727 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 1.44069 | 0.354638 to 2.01711 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0278165 | -0.0429786 to -0.00197257 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.123001 | -0.0922509 to 0.369004 | 1/0/0 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | 0.000898996 | 0.000255514 to 0.00154336 | 0/0/1 | 0/0/3 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 66.8 | -0.717589 | -1.5786 to -0.287085 | 0/0/1 | 0/0/3 |
| DisRFM-S | 71.5 | -5.41759 | -6.2786 to -4.98708 | 0/0/1 | 0/0/3 |
| DisRFM-H | 69.2 | -3.11759 | -3.9786 to -2.68708 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.867782 | 0.228701 | 0.150985 | 0.239874 | 0.150951 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0777159 | -0.0869301 to -0.067432 | 0.108421 |
| C_no_edge_minus_B_no_edge | -0.088923 | -0.0981822 to -0.0774357 | 0.12405 |


## M3->M1 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 63.1304 | 69.2651 | 1.56887 | 1 |
| A_mu | 62.1156 | 72.3211 | 0.680723 | 1 |
| B_var | 64.2066 | 73.2985 | 0.72545 | 1 |
| B_2 | 64.7294 | 73.1525 | 0.704475 | 1 |
| C_2 | 66.1132 | 73.8352 | 0.68851 | 1 |
| B_no_edge | 65.3137 | 73.5857 | 0.695664 | 1 |
| C_no_edge | 66.3592 | 74.1802 | 0.683554 | 1 |
| w_B_r_C | 66.5437 | 73.7907 | 0.6809 | 1 |
| w_C_r_B | 64.0836 | 73.1695 | 0.713405 | 1 |
| B_2_parallel | 66.2362 | 72.9322 | 0.684214 | 1 |
| B_2_perpendicular | 59.9323 | 72.2016 | 0.723136 | 1 |
| B_2_constant | 63.1611 | 72.3211 | 0.669522 | 1 |
| C_2_parallel | 66.2362 | 73.2963 | 0.687622 | 1 |
| C_2_perpendicular | 61.7159 | 72.7824 | 0.695868 | 1 |
| C_2_constant | 63.0996 | 72.3211 | 0.668539 | 1 |
| B_no_edge_parallel | 66.9127 | 73.07 | 0.676139 | 1 |
| B_no_edge_perpendicular | 59.3481 | 72.7187 | 0.730949 | 1 |
| B_no_edge_constant | 63.1919 | 72.3211 | 0.668415 | 1 |
| C_no_edge_parallel | 66.9742 | 73.4115 | 0.682108 | 1 |
| C_no_edge_perpendicular | 61.1624 | 73.0786 | 0.701976 | 1 |
| C_no_edge_constant | 63.0996 | 72.3211 | 0.667838 | 1 |
| B_no_edge_historical | 65.3137 | 73.5857 | 0.695664 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 1.04551 | 0.0922509 to 1.56827 | 1/0/0 | 3/0/0 |
| C_no_edge − B_no_edge | AUC | 0.594501 | -0.0547886 to 0.952479 | 1/0/0 | 2/0/1 |
| C_no_edge − B_no_edge | NLL | -0.0121095 | -0.0250637 to 0.00351522 | 1/0/0 | 2/0/1 |
| B_2 − B_no_edge | ACC | -0.584256 | -1.75277 to 0.276753 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.433201 | -0.967422 to -0.144443 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00881117 | 0.000423343 to 0.0224553 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | -0.246002 | -0.553506 to 0.369004 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.345079 | -0.742137 to -0.0249039 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00495526 | -0.00224646 to 0.0152168 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | ACC | 0.338253 | -0.830258 to 1.19926 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.0881216 | -0.5544 to 0.699226 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | -0.00385592 | -0.0205598 to 0.0116619 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | ACC | 3.22878 | 1.93727 to 4.8893 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 4.91514 | 2.59154 to 6.95509 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.885314 | -0.896135 to -0.879894 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 4.24354 | 2.49077 to 6.54982 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 1.85911 | 0.660529 to 2.54403 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | 0.00283179 | -0.00944966 to 0.018129 | 0/0/1 | 2/0/1 |
| C_no_edge − B_var | ACC | 2.15252 | 0.830258 to 4.42804 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.881727 | 0.195783 to 2.22105 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0418954 | -0.089057 to -0.00922333 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 1.38376 | 0.645756 to 2.21402 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | AUC | 0.682623 | 0.331414 to 1.07202 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | NLL | -0.0159654 | -0.0174498 to -0.0134019 | 1/0/0 | 3/0/0 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 1.81427 | 0.922509 to 2.85978 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | AUC | 0.638179 | 0.354402 to 0.938303 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | NLL | -0.0235746 | -0.0255476 to -0.0198591 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | ACC | 2.02952 | 1.01476 to 2.85978 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | AUC | 0.665637 | 0.345973 to 0.913016 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | NLL | -0.0248955 | -0.0290599 to -0.0211994 | 1/0/0 | 3/0/0 |
| Swap weight at r_B | ACC | -0.645756 | -0.922509 to -0.369004 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | AUC | 0.0169858 | -0.0934855 to 0.159002 | 1/0/0 | 1/0/2 |
| Swap weight at r_B | NLL | 0.00893003 | 0.00374955 to 0.0120153 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | ACC | -0.430504 | -0.645756 to -0.276753 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | AUC | 0.0444439 | -0.0229882 to 0.133715 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | NLL | 0.00760916 | 0.00240924 to 0.0119153 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | ACC | 0.215252 | 0 to 0.553506 | 1/0/0 | 2/1/0 |
| Swap interaction at B_2 | AUC | 0.0274582 | -0.0252871 to 0.116091 | 1/0/0 | 1/0/2 |
| Swap interaction at B_2 | NLL | -0.00132087 | -0.00351232 to 0.000890013 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | 1.50677 | 1.29151 to 1.75277 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | AUC | -0.220304 | -1.17087 to 0.28084 | 0/0/1 | 2/0/1 |
| B_2_parallel − B_2 | NLL | -0.0202613 | -0.0334615 to -0.00817366 | 1/0/0 | 3/0/0 |
| B_2_perpendicular − B_2 | ACC | -4.79705 | -8.39483 to -2.76753 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.950947 | -1.595 to -0.409957 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | NLL | 0.0186605 | -0.00956427 to 0.0418938 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | ACC | -1.56827 | -2.49077 to -0.830258 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -0.831408 | -1.6314 to 0.413022 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0349535 | -0.0387769 to -0.0295399 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | 0.123001 | -0.461255 to 0.922509 | 1/0/0 | 1/0/2 |
| C_2_parallel − C_2 | AUC | -0.538819 | -1.28121 to -0.0984663 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | -0.000888127 | -0.0106957 to 0.00910548 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | ACC | -4.39729 | -7.93358 to -2.58303 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | AUC | -1.05273 | -1.84711 to -0.203446 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | NLL | 0.00735861 | -0.0169367 to 0.03271 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | ACC | -3.01353 | -3.78229 to -1.47601 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -1.51403 | -2.34787 to 0.0816083 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.0199711 | -0.0248271 to -0.0116893 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | 1.59902 | 0.461255 to 2.95203 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | AUC | -0.515703 | -1.67469 to 0.0796926 | 0/0/1 | 2/0/1 |
| B_no_edge_parallel − B_no_edge | NLL | -0.0195251 | -0.0425129 to -0.00793726 | 1/0/0 | 3/0/0 |
| B_no_edge_perpendicular − B_no_edge | ACC | -5.96556 | -10.2399 to -3.78229 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.86704 | -1.42374 to -0.308042 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | NLL | 0.0352849 | -0.00740211 to 0.0690802 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | ACC | -2.12177 | -4.15129 to -0.461255 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -1.26461 | -2.59882 to 0.225285 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | NLL | -0.0272484 | -0.0387416 to -0.00984912 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | 0.615006 | -0.276753 to 1.75277 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | AUC | -0.768701 | -1.34596 to -0.192718 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | -0.00144638 | -0.0114134 to 0.00784597 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | ACC | -5.1968 | -8.85609 to -2.21402 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -1.10165 | -2.06664 to -0.0471259 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | NLL | 0.0184217 | -0.0170066 to 0.0436848 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | ACC | -3.25953 | -4.33579 to -2.02952 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.85911 | -2.54403 to -0.660529 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.0157165 | -0.0263989 to -0.00864171 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 4.73695e-15 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| C_2_parallel − B_2_parallel | AUC | 0.364108 | -0.0478922 to 0.606123 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | NLL | 0.00340776 | -0.000170704 to 0.00936388 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 1.78352 | 0.830258 to 2.76753 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.580836 | 0.38467 to 0.819914 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.0272674 | -0.0307514 to -0.0248223 | 1/0/0 | 3/0/0 |
| C_2_constant − B_2_constant | ACC | -0.0615006 | -0.184502 to 0 | 0/0/1 | 0/2/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000983093 | -0.00206998 to 0.000806006 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0615006 | -0.0922509 to 0.276753 | 1/0/0 | 1/1/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.341503 | 0.0704973 to 0.680069 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00596922 | 0.00100319 to 0.0108687 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 1.81427 | 0.830258 to 3.13653 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.359894 | -0.376624 to 1.14673 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0289726 | -0.0406531 to -0.0218802 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0922509 | -0.0922509 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000577674 | -0.00243736 to 0.00125534 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 69.9 | -3.54084 | -4.4941 to -2.37232 | 0/0/1 | 0/0/3 |
| DisRFM-S | 72.8 | -6.44084 | -7.3941 to -5.27232 | 0/0/1 | 0/0/3 |
| DisRFM-H | 73 | -6.64084 | -7.5941 to -5.47232 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.879988 | 0.211288 | 0.157688 | 0.219636 | 0.158681 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0535998 | -0.0599847 to -0.0464947 | 0.0742071 |
| C_no_edge_minus_B_no_edge | -0.0609546 | -0.0640654 to -0.0557986 | 0.0845057 |


## M3->M2 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 73.4932 | 80.9665 | 0.999758 | 1 |
| A_mu | 71.9557 | 80.0268 | 0.603152 | 1 |
| B_var | 73.5855 | 80.9783 | 0.628617 | 1 |
| B_2 | 74.631 | 81.4532 | 0.600831 | 1 |
| C_2 | 74.5695 | 81.4181 | 0.602469 | 1 |
| B_no_edge | 74.8155 | 81.5715 | 0.599748 | 1 |
| C_no_edge | 74.6925 | 81.5594 | 0.599599 | 1 |
| w_B_r_C | 74.6925 | 81.4227 | 0.598932 | 1 |
| w_C_r_B | 74.2927 | 81.4212 | 0.605481 | 1 |
| B_2_parallel | 74.9385 | 81.1775 | 0.600251 | 1 |
| B_2_perpendicular | 70.572 | 79.9112 | 0.619608 | 1 |
| B_2_constant | 72.3862 | 80.0268 | 0.597467 | 1 |
| C_2_parallel | 74.508 | 81.2485 | 0.603116 | 1 |
| C_2_perpendicular | 71.433 | 79.7821 | 0.61404 | 1 |
| C_2_constant | 72.54 | 80.0268 | 0.596703 | 1 |
| B_no_edge_parallel | 74.9077 | 81.2201 | 0.599266 | 1 |
| B_no_edge_perpendicular | 70.5105 | 79.9496 | 0.625421 | 1 |
| B_no_edge_constant | 72.3555 | 80.0268 | 0.596963 | 1 |
| C_no_edge_parallel | 74.9077 | 81.2976 | 0.601288 | 1 |
| C_no_edge_perpendicular | 71.2177 | 79.8492 | 0.617388 | 1 |
| C_no_edge_constant | 72.5092 | 80.0268 | 0.596689 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.123001 | -0.276753 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_no_edge − B_no_edge | AUC | -0.0120375 | -0.210078 to 0.104865 | 0/0/1 | 2/0/1 |
| C_no_edge − B_no_edge | NLL | -0.000149913 | -0.00352172 to 0.00246772 | 1/0/0 | 1/0/2 |
| B_2 − B_no_edge | ACC | -0.184502 | -0.369004 to 0.0922509 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.118292 | -0.197578 to -0.0333347 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00108231 | 0.000980895 to 0.00127318 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | -0.123001 | -0.276753 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.141325 | -0.233343 to -0.0694473 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00287075 | -7.08161e-05 to 0.00612095 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | ACC | 0.0615006 | -0.276753 to 0.369004 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | -0.0230334 | -0.10938 to 0.12813 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | NLL | 0.00178845 | -0.001344 to 0.00514005 | 0/0/1 | 1/0/2 |
| C_no_edge − A_0 | ACC | 1.19926 | 0.369004 to 2.21402 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 0.592965 | -0.0166674 to 1.78063 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | NLL | -0.40016 | -0.436626 to -0.37845 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 2.73678 | 2.30627 to 3.22878 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 1.53259 | 1.26637 to 1.88098 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | -0.00355382 | -0.0120611 to 0.00982516 | 1/0/0 | 2/0/1 |
| C_no_edge − B_var | ACC | 1.10701 | 0.276753 to 2.58303 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.581158 | 0.23126 to 0.845869 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0290188 | -0.0407269 to -0.0210867 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.0615006 | -0.461255 to 0.184502 | 0/0/1 | 2/0/1 |
| C_2 − B_2 | AUC | -0.0350709 | -0.0819479 to 0.0170146 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | NLL | 0.00163854 | 0.00112373 to 0.00217354 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | ACC | 0.0615006 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| Swap representation at w_B | AUC | -0.0304411 | -0.0534745 to 0.0145839 | 0/0/1 | 1/0/2 |
| Swap representation at w_B | NLL | -0.00189848 | -0.00372293 to 0.000713412 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | ACC | 0.276753 | 0 to 0.461255 | 1/0/0 | 2/1/0 |
| Swap representation at w_C | AUC | -0.00312513 | -0.0288206 to 0.0100699 | 0/0/1 | 2/0/1 |
| Swap representation at w_C | NLL | -0.00301135 | -0.00414503 to -0.000842841 | 1/0/0 | 3/0/0 |
| Swap weight at r_B | ACC | -0.338253 | -0.830258 to 0.184502 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | AUC | -0.0319458 | -0.0913232 to 0.0458352 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | 0.00464989 | 0.00301638 to 0.00566452 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | ACC | -0.123001 | -0.553506 to 0.369004 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | AUC | -0.00462982 | -0.0548634 to 0.070489 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | NLL | 0.00353701 | 0.00146013 to 0.00534127 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | ACC | 0.215252 | 0.184502 to 0.276753 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | AUC | 0.027316 | -0.00451408 to 0.0618081 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | NLL | -0.00111288 | -0.00155625 to -0.000323251 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | ACC | 0.307503 | 0 to 0.738007 | 1/0/0 | 2/1/0 |
| B_2_parallel − B_2 | AUC | -0.275706 | -0.496548 to -0.0284734 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | -0.000579365 | -0.0171649 to 0.014046 | 1/0/0 | 1/0/2 |
| B_2_perpendicular − B_2 | ACC | -4.05904 | -6.45756 to -2.12177 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -1.54196 | -2.83623 to -0.509396 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | NLL | 0.018777 | -0.014617 to 0.0513412 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | ACC | -2.24477 | -3.13653 to -1.47601 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -1.42633 | -1.89348 to -1.12817 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | NLL | -0.00336362 | -0.0124753 to 0.00380383 | 1/0/0 | 2/0/1 |
| C_2_parallel − C_2 | ACC | -0.0615006 | -0.830258 to 0.461255 | 0/0/1 | 2/0/1 |
| C_2_parallel − C_2 | AUC | -0.169567 | -0.414948 to 0.210078 | 0/0/1 | 1/0/2 |
| C_2_parallel − C_2 | NLL | 0.000647101 | -0.0183533 to 0.0155711 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | ACC | -3.13653 | -5.53506 to -1.56827 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | AUC | -1.63595 | -2.99179 to -0.703502 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | NLL | 0.0115703 | -0.0229577 to 0.0475554 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | ACC | -2.02952 | -2.76753 to -1.29151 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -1.39126 | -1.81153 to -1.14519 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | NLL | -0.00576642 | -0.0158775 to 0.000585229 | 1/0/0 | 2/0/1 |
| B_no_edge_parallel − B_no_edge | ACC | 0.0922509 | -0.369004 to 0.461255 | 1/0/0 | 2/0/1 |
| B_no_edge_parallel − B_no_edge | AUC | -0.351404 | -0.521202 to -0.15209 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | -0.000482159 | -0.0138514 to 0.0157793 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | ACC | -4.30504 | -6.27306 to -2.95203 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -1.62183 | -2.8206 to -0.567732 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | NLL | 0.0256728 | -0.0133877 to 0.0590484 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | ACC | -2.46002 | -3.04428 to -1.84502 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -1.54462 | -2.09106 to -1.16151 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | -0.00278547 | -0.0117061 to 0.00435174 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | ACC | 0.215252 | -0.369004 to 0.553506 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | AUC | -0.261816 | -0.51773 to 0.210773 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − C_no_edge | NLL | 0.00168991 | -0.0179476 to 0.0186237 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | ACC | -3.47478 | -5.81181 to -2.02952 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -1.71026 | -3.11298 to -0.749337 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | NLL | 0.0177898 | -0.0219137 to 0.0536025 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | ACC | -2.18327 | -2.95203 to -1.56827 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.53259 | -1.88098 to -1.26637 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.00290974 | -0.0130326 to 0.0075112 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | ACC | -0.430504 | -0.645756 to -0.184502 | 0/0/1 | 0/0/3 |
| C_2_parallel − B_2_parallel | AUC | 0.0710678 | -0.0420156 to 0.156604 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | NLL | 0.002865 | -6.47028e-05 to 0.00496107 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.861009 | 0.461255 to 1.38376 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.129056 | -0.23751 to 0.0274317 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00556824 | -0.00787544 to -0.00266205 | 1/0/0 | 3/0/0 |
| C_2_constant − B_2_constant | ACC | 0.153752 | -0.0922509 to 0.369004 | 1/0/0 | 2/0/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000764262 | -0.00160026 to 0.000536065 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | -4.73695e-15 | -0.184502 to 0.0922509 | 0/1/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0775495 | -0.0284734 to 0.152784 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00202216 | -0.00162853 to 0.00424636 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.707257 | 0.276753 to 1.01476 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.100467 | -0.502451 to 0.277789 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0080329 | -0.0131987 to -0.00297819 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.153752 | -0.0922509 to 0.369004 | 1/0/0 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000274183 | -0.000722252 to 0.000261961 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 74.4 | 0.292497 | -0.507011 to 1.43026 | 1/0/0 | 1/0/2 |
| DisRFM-S | 75.6 | -0.907503 | -1.70701 to 0.230258 | 0/0/1 | 1/0/2 |
| DisRFM-H | 76 | -1.3075 | -2.10701 to -0.169742 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.919522 | 0.217233 | 0.187321 | 0.223389 | 0.189823 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0299129 | -0.0369413 to -0.0251018 | 0.0408534 |
| C_no_edge_minus_B_no_edge | -0.0335656 | -0.0378255 to -0.030208 | 0.0459992 |


## pilot_M3->M0 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 59.8708 | 63.6997 | 1.54205 | 1 |
| A_mu | 63.4994 | 70.1196 | 0.710707 | 1 |
| B_var | 63.3456 | 69.7438 | 0.800567 | 1 |
| B_2 | 64.0529 | 69.8321 | 0.774867 | 1 |
| C_2 | 65.7749 | 71.0895 | 0.766028 | 1 |
| B_no_edge | 64.4526 | 70.0479 | 0.776213 | 1 |
| C_no_edge | 66.0824 | 71.3008 | 0.764319 | 1 |
| w_B_r_C | 65.8672 | 71.2421 | 0.765913 | 1 |
| w_C_r_B | 63.7146 | 69.756 | 0.775222 | 1 |
| B_2_parallel | 65.4367 | 70.4305 | 0.768668 | 1 |
| B_2_perpendicular | 60.9779 | 69.158 | 0.735563 | 1 |
| B_2_constant | 63.6224 | 70.1196 | 0.706783 | 1 |
| C_2_parallel | 65.4982 | 70.6356 | 0.772382 | 1 |
| C_2_perpendicular | 63.1611 | 70.6657 | 0.715747 | 1 |
| C_2_constant | 63.7146 | 70.1196 | 0.707231 | 1 |
| B_no_edge_parallel | 65.7442 | 70.6119 | 0.767855 | 1 |
| B_no_edge_perpendicular | 60.7626 | 69.1576 | 0.746333 | 1 |
| B_no_edge_constant | 63.6531 | 70.1196 | 0.706503 | 1 |
| C_no_edge_parallel | 66.0517 | 70.8683 | 0.771843 | 1 |
| C_no_edge_perpendicular | 62.4231 | 70.5983 | 0.718517 | 1 |
| C_no_edge_constant | 63.7761 | 70.1196 | 0.707402 | 1 |
| B_no_edge_historical | 64.4526 | 70.0479 | 0.776213 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 1.62977 | 1.10701 to 2.39852 | 1/0/0 | 3/0/0 |
| C_no_edge − B_no_edge | AUC | 1.25287 | 1.0261 to 1.50202 | 1/0/0 | 3/0/0 |
| C_no_edge − B_no_edge | NLL | -0.0118936 | -0.0234614 to 0.0104216 | 1/0/0 | 2/0/1 |
| B_2 − B_no_edge | ACC | -0.399754 | -1.01476 to 0.0922509 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.215871 | -0.371671 to 0.00102201 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | NLL | -0.00134524 | -0.00761821 to 0.00618547 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.307503 | -0.922509 to 0.553506 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.211329 | -0.440487 to 0.186006 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | NLL | 0.00170938 | -0.00247864 to 0.00975775 | 0/0/1 | 2/0/1 |
| Edge routing difference-in-differences | ACC | 0.0922509 | -0.276753 to 0.461255 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.00454227 | -0.163522 to 0.184984 | 1/0/0 | 1/0/2 |
| Edge routing difference-in-differences | NLL | 0.00305462 | 0.000124343 to 0.00546724 | 0/0/1 | 0/0/3 |
| C_no_edge − A_0 | ACC | 6.21156 | 4.61255 to 9.13284 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 7.60109 | 4.91519 to 9.42345 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.777731 | -0.886916 to -0.696176 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 2.58303 | 1.29151 to 4.98155 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 1.18122 | -0.273218 to 2.9502 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0536116 | 0.0298549 to 0.0934944 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 2.73678 | 0.553506 to 6.91882 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 1.55698 | 0.507939 to 3.53343 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0362478 | -0.0640233 to -0.0114345 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 1.72202 | 1.47601 to 2.12177 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | AUC | 1.25741 | 1.06698 to 1.49418 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | NLL | -0.00883901 | -0.0198892 to 0.0105459 | 1/0/0 | 2/0/1 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 1.81427 | 1.38376 to 2.67528 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | AUC | 1.41003 | 1.20325 to 1.77046 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | NLL | -0.00895494 | -0.0254945 to 0.0169143 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | ACC | 2.06027 | 1.56827 to 2.39852 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | AUC | 1.3335 | 1.11433 to 1.73674 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | NLL | -0.00919364 | -0.0240033 to 0.0140784 | 1/0/0 | 2/0/1 |
| Swap weight at r_B | ACC | -0.338253 | -0.922509 to 0 | 0/0/1 | 0/1/2 |
| Swap weight at r_B | AUC | -0.076083 | -0.242557 to 0.0616613 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | 0.00035463 | -0.00353249 to 0.00411412 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | ACC | -0.0922509 | -0.553506 to 0.184502 | 0/0/1 | 2/0/1 |
| Swap weight at r_C | AUC | -0.15262 | -0.276284 to 0.00783542 | 0/0/1 | 1/0/2 |
| Swap weight at r_C | NLL | 0.000115925 | -0.00636843 to 0.00560531 | 0/0/1 | 1/0/2 |
| Swap interaction at B_2 | ACC | 0.246002 | -0.461255 to 1.01476 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | AUC | -0.0765372 | -0.142059 to -0.0337264 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | NLL | -0.000238704 | -0.00283594 to 0.0014912 | 1/0/0 | 1/0/2 |
| B_2_parallel − B_2 | ACC | 1.38376 | 0 to 2.76753 | 1/0/0 | 2/1/0 |
| B_2_parallel − B_2 | AUC | 0.598444 | 0.193841 to 1.0554 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | NLL | -0.00619985 | -0.0272601 to 0.0223174 | 1/0/0 | 2/0/1 |
| B_2_perpendicular − B_2 | ACC | -3.07503 | -4.79705 to -0.830258 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.674073 | -2.27193 to 0.225183 | 0/0/1 | 2/0/1 |
| B_2_perpendicular − B_2 | NLL | -0.0393041 | -0.0868957 to -0.0119611 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.430504 | -2.49077 to 1.29151 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | AUC | 0.287526 | -1.07652 to 1.78068 | 1/0/0 | 2/0/1 |
| B_2_constant − B_2 | NLL | -0.0680844 | -0.0801314 to -0.0519138 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.276753 | -1.47601 to 0.461255 | 0/0/1 | 2/0/1 |
| C_2_parallel − C_2 | AUC | -0.453886 | -0.552567 to -0.271514 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.00635305 | 0.000983443 to 0.0144315 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -2.61378 | -4.98155 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.423794 | -2.2365 to 1.15249 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | -0.0502814 | -0.100564 to -0.0147175 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -2.06027 | -4.05904 to -0.830258 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -0.969888 | -2.5707 to 0.713704 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.058797 | -0.0903907 to -0.0343776 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | 1.29151 | 0.184502 to 3.32103 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | AUC | 0.563923 | 0.121619 to 0.814202 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | NLL | -0.00835735 | -0.0300634 to 0.0222106 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | ACC | -3.69004 | -6.45756 to -0.645756 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.890285 | -3.17096 to 0.331131 | 0/0/1 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0298793 | -0.0870611 to 0.000228308 | 1/0/0 | 2/0/1 |
| B_no_edge_constant − B_no_edge | ACC | -0.799508 | -3.59779 to 1.01476 | 0/0/1 | 2/0/1 |
| B_no_edge_constant − B_no_edge | AUC | 0.0716543 | -1.44819 to 1.50372 | 1/0/0 | 2/0/1 |
| B_no_edge_constant − B_no_edge | NLL | -0.0697093 | -0.0826238 to -0.0603673 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.0307503 | -0.553506 to 0.922509 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − C_no_edge | AUC | -0.432538 | -0.536556 to -0.2337 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.00752419 | 0.0022571 to 0.0135597 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -3.65929 | -5.90406 to -0.553506 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.702462 | -2.65587 to 1.05097 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0458021 | -0.0994552 to -0.015629 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -2.30627 | -4.8893 to -0.553506 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.18122 | -2.9502 to 0.273218 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0569166 | -0.0927899 to -0.0368281 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0615006 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | AUC | 0.205083 | -0.259931 to 0.479664 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | NLL | 0.00371388 | 0.000127254 to 0.00835436 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − B_2_perpendicular | ACC | 2.18327 | 1.29151 to 2.76753 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 1.50769 | 0.999186 to 1.99428 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.0198163 | -0.0363958 to -0.00312288 | 1/0/0 | 3/0/0 |
| C_2_constant − B_2_constant | ACC | 0.0922509 | -0.0922509 to 0.369004 | 1/0/0 | 1/1/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | 0.000448391 | 0.000286603 to 0.000696149 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.307503 | 0 to 0.553506 | 1/0/0 | 2/1/0 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.256411 | -0.062002 to 0.67078 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.0039879 | 0.00133394 to 0.0088591 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 1.66052 | 1.19926 to 1.93727 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 1.44069 | 0.354638 to 2.01711 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0278165 | -0.0429786 to -0.00197257 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0.123001 | -0.0922509 to 0.369004 | 1/0/0 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | 0.000898996 | 0.000255514 to 0.00154336 | 0/0/1 | 0/0/3 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 66.8 | -0.717589 | -1.5786 to -0.287085 | 0/0/1 | 0/0/3 |
| DisRFM-S | 71.5 | -5.41759 | -6.2786 to -4.98708 | 0/0/1 | 0/0/3 |
| DisRFM-H | 69.2 | -3.11759 | -3.9786 to -2.68708 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.867782 | 0.228701 | 0.150985 | 0.239874 | 0.150951 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0777159 | -0.0869301 to -0.067432 | 0.108421 |
| C_no_edge_minus_B_no_edge | -0.088923 | -0.0981822 to -0.0774357 | 0.12405 |


## pilot_M3->M1 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 63.1304 | 69.2651 | 1.56887 | 1 |
| A_mu | 62.1156 | 72.3211 | 0.680723 | 1 |
| B_var | 64.2066 | 73.2985 | 0.72545 | 1 |
| B_2 | 64.7294 | 73.1525 | 0.704475 | 1 |
| C_2 | 66.1132 | 73.8352 | 0.68851 | 1 |
| B_no_edge | 65.3137 | 73.5857 | 0.695664 | 1 |
| C_no_edge | 66.3592 | 74.1802 | 0.683554 | 1 |
| w_B_r_C | 66.5437 | 73.7907 | 0.6809 | 1 |
| w_C_r_B | 64.0836 | 73.1695 | 0.713405 | 1 |
| B_2_parallel | 66.2362 | 72.9322 | 0.684214 | 1 |
| B_2_perpendicular | 59.9323 | 72.2016 | 0.723136 | 1 |
| B_2_constant | 63.1611 | 72.3211 | 0.669522 | 1 |
| C_2_parallel | 66.2362 | 73.2963 | 0.687622 | 1 |
| C_2_perpendicular | 61.7159 | 72.7824 | 0.695868 | 1 |
| C_2_constant | 63.0996 | 72.3211 | 0.668539 | 1 |
| B_no_edge_parallel | 66.9127 | 73.07 | 0.676139 | 1 |
| B_no_edge_perpendicular | 59.3481 | 72.7187 | 0.730949 | 1 |
| B_no_edge_constant | 63.1919 | 72.3211 | 0.668415 | 1 |
| C_no_edge_parallel | 66.9742 | 73.4115 | 0.682108 | 1 |
| C_no_edge_perpendicular | 61.1624 | 73.0786 | 0.701976 | 1 |
| C_no_edge_constant | 63.0996 | 72.3211 | 0.667838 | 1 |
| B_no_edge_historical | 65.3137 | 73.5857 | 0.695664 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 1.04551 | 0.0922509 to 1.56827 | 1/0/0 | 3/0/0 |
| C_no_edge − B_no_edge | AUC | 0.594501 | -0.0547886 to 0.952479 | 1/0/0 | 2/0/1 |
| C_no_edge − B_no_edge | NLL | -0.0121095 | -0.0250637 to 0.00351522 | 1/0/0 | 2/0/1 |
| B_2 − B_no_edge | ACC | -0.584256 | -1.75277 to 0.276753 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | AUC | -0.433201 | -0.967422 to -0.144443 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00881117 | 0.000423343 to 0.0224553 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | -0.246002 | -0.553506 to 0.369004 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | AUC | -0.345079 | -0.742137 to -0.0249039 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00495526 | -0.00224646 to 0.0152168 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | ACC | 0.338253 | -0.830258 to 1.19926 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.0881216 | -0.5544 to 0.699226 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | -0.00385592 | -0.0205598 to 0.0116619 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | ACC | 3.22878 | 1.93727 to 4.8893 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 4.91514 | 2.59154 to 6.95509 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.885314 | -0.896135 to -0.879894 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 4.24354 | 2.49077 to 6.54982 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | AUC | 1.85911 | 0.660529 to 2.54403 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | 0.00283179 | -0.00944966 to 0.018129 | 0/0/1 | 2/0/1 |
| C_no_edge − B_var | ACC | 2.15252 | 0.830258 to 4.42804 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.881727 | 0.195783 to 2.22105 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.0418954 | -0.089057 to -0.00922333 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 1.38376 | 0.645756 to 2.21402 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | AUC | 0.682623 | 0.331414 to 1.07202 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | NLL | -0.0159654 | -0.0174498 to -0.0134019 | 1/0/0 | 3/0/0 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 1.81427 | 0.922509 to 2.85978 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | AUC | 0.638179 | 0.354402 to 0.938303 | 1/0/0 | 3/0/0 |
| Swap representation at w_B | NLL | -0.0235746 | -0.0255476 to -0.0198591 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | ACC | 2.02952 | 1.01476 to 2.85978 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | AUC | 0.665637 | 0.345973 to 0.913016 | 1/0/0 | 3/0/0 |
| Swap representation at w_C | NLL | -0.0248955 | -0.0290599 to -0.0211994 | 1/0/0 | 3/0/0 |
| Swap weight at r_B | ACC | -0.645756 | -0.922509 to -0.369004 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | AUC | 0.0169858 | -0.0934855 to 0.159002 | 1/0/0 | 1/0/2 |
| Swap weight at r_B | NLL | 0.00893003 | 0.00374955 to 0.0120153 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | ACC | -0.430504 | -0.645756 to -0.276753 | 0/0/1 | 0/0/3 |
| Swap weight at r_C | AUC | 0.0444439 | -0.0229882 to 0.133715 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | NLL | 0.00760916 | 0.00240924 to 0.0119153 | 0/0/1 | 0/0/3 |
| Swap interaction at B_2 | ACC | 0.215252 | 0 to 0.553506 | 1/0/0 | 2/1/0 |
| Swap interaction at B_2 | AUC | 0.0274582 | -0.0252871 to 0.116091 | 1/0/0 | 1/0/2 |
| Swap interaction at B_2 | NLL | -0.00132087 | -0.00351232 to 0.000890013 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | 1.50677 | 1.29151 to 1.75277 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | AUC | -0.220304 | -1.17087 to 0.28084 | 0/0/1 | 2/0/1 |
| B_2_parallel − B_2 | NLL | -0.0202613 | -0.0334615 to -0.00817366 | 1/0/0 | 3/0/0 |
| B_2_perpendicular − B_2 | ACC | -4.79705 | -8.39483 to -2.76753 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | AUC | -0.950947 | -1.595 to -0.409957 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | NLL | 0.0186605 | -0.00956427 to 0.0418938 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | ACC | -1.56827 | -2.49077 to -0.830258 | 0/0/1 | 0/0/3 |
| B_2_constant − B_2 | AUC | -0.831408 | -1.6314 to 0.413022 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0349535 | -0.0387769 to -0.0295399 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | 0.123001 | -0.461255 to 0.922509 | 1/0/0 | 1/0/2 |
| C_2_parallel − C_2 | AUC | -0.538819 | -1.28121 to -0.0984663 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | -0.000888127 | -0.0106957 to 0.00910548 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − C_2 | ACC | -4.39729 | -7.93358 to -2.58303 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | AUC | -1.05273 | -1.84711 to -0.203446 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | NLL | 0.00735861 | -0.0169367 to 0.03271 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | ACC | -3.01353 | -3.78229 to -1.47601 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | AUC | -1.51403 | -2.34787 to 0.0816083 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.0199711 | -0.0248271 to -0.0116893 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | 1.59902 | 0.461255 to 2.95203 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | AUC | -0.515703 | -1.67469 to 0.0796926 | 0/0/1 | 2/0/1 |
| B_no_edge_parallel − B_no_edge | NLL | -0.0195251 | -0.0425129 to -0.00793726 | 1/0/0 | 3/0/0 |
| B_no_edge_perpendicular − B_no_edge | ACC | -5.96556 | -10.2399 to -3.78229 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.86704 | -1.42374 to -0.308042 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | NLL | 0.0352849 | -0.00740211 to 0.0690802 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | ACC | -2.12177 | -4.15129 to -0.461255 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -1.26461 | -2.59882 to 0.225285 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | NLL | -0.0272484 | -0.0387416 to -0.00984912 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | 0.615006 | -0.276753 to 1.75277 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − C_no_edge | AUC | -0.768701 | -1.34596 to -0.192718 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | -0.00144638 | -0.0114134 to 0.00784597 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − C_no_edge | ACC | -5.1968 | -8.85609 to -2.21402 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | AUC | -1.10165 | -2.06664 to -0.0471259 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | NLL | 0.0184217 | -0.0170066 to 0.0436848 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | ACC | -3.25953 | -4.33579 to -2.02952 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -1.85911 | -2.54403 to -0.660529 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.0157165 | -0.0263989 to -0.00864171 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 4.73695e-15 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| C_2_parallel − B_2_parallel | AUC | 0.364108 | -0.0478922 to 0.606123 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | NLL | 0.00340776 | -0.000170704 to 0.00936388 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 1.78352 | 0.830258 to 2.76753 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.580836 | 0.38467 to 0.819914 | 1/0/0 | 3/0/0 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.0272674 | -0.0307514 to -0.0248223 | 1/0/0 | 3/0/0 |
| C_2_constant − B_2_constant | ACC | -0.0615006 | -0.184502 to 0 | 0/0/1 | 0/2/1 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000983093 | -0.00206998 to 0.000806006 | 1/0/0 | 2/0/1 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.0615006 | -0.0922509 to 0.276753 | 1/0/0 | 1/1/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.341503 | 0.0704973 to 0.680069 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00596922 | 0.00100319 to 0.0108687 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 1.81427 | 0.830258 to 3.13653 | 1/0/0 | 3/0/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.359894 | -0.376624 to 1.14673 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0289726 | -0.0406531 to -0.0218802 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − B_no_edge_constant | ACC | -0.0922509 | -0.0922509 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000577674 | -0.00243736 to 0.00125534 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 69.9 | -3.54084 | -4.4941 to -2.37232 | 0/0/1 | 0/0/3 |
| DisRFM-S | 72.8 | -6.44084 | -7.3941 to -5.27232 | 0/0/1 | 0/0/3 |
| DisRFM-H | 73 | -6.64084 | -7.5941 to -5.47232 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 0.879988 | 0.211288 | 0.157688 | 0.219636 | 0.158681 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0535998 | -0.0599847 to -0.0464947 | 0.0742071 |
| C_no_edge_minus_B_no_edge | -0.0609546 | -0.0640654 to -0.0557986 | 0.0845057 |


## pilot_M1->M0 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 73.2165 | 81.3916 | 0.947893 | 1 |
| A_mu | 74.4465 | 81.2215 | 0.560037 | 1 |
| B_var | 74.016 | 80.8468 | 0.620891 | 1 |
| B_2 | 74.5387 | 81.2712 | 0.598045 | 1 |
| C_2 | 74.508 | 81.2097 | 0.59993 | 1 |
| B_no_edge | 75.2153 | 81.4722 | 0.596098 | 1 |
| C_no_edge | 74.9077 | 81.3586 | 0.599437 | 1 |
| w_B_r_C | 74.3542 | 81.2093 | 0.600733 | 1 |
| w_C_r_B | 74.5387 | 81.277 | 0.597539 | 1 |
| B_2_parallel | 74.0775 | 80.8206 | 0.610406 | 1 |
| B_2_perpendicular | 74.1082 | 81.4389 | 0.55586 | 1 |
| B_2_constant | 73.8007 | 81.2215 | 0.566891 | 1 |
| C_2_parallel | 74.1697 | 80.8125 | 0.610894 | 1 |
| C_2_perpendicular | 74.2005 | 81.3661 | 0.556941 | 1 |
| C_2_constant | 73.8315 | 81.2215 | 0.566745 | 1 |
| B_no_edge_parallel | 74.139 | 80.8217 | 0.612738 | 1 |
| B_no_edge_perpendicular | 74.4772 | 81.6711 | 0.552307 | 1 |
| B_no_edge_constant | 73.5547 | 81.2215 | 0.56769 | 1 |
| C_no_edge_parallel | 74.139 | 80.8395 | 0.613107 | 1 |
| C_no_edge_perpendicular | 74.5387 | 81.532 | 0.554553 | 1 |
| C_no_edge_constant | 73.5547 | 81.2215 | 0.567668 | 1 |
| B_no_edge_historical | 75.2153 | 81.4722 | 0.596098 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | -0.307503 | -0.461255 to 0 | 0/0/1 | 0/1/2 |
| C_no_edge − B_no_edge | AUC | -0.113557 | -0.183621 to -0.0248689 | 0/0/1 | 0/0/3 |
| C_no_edge − B_no_edge | NLL | 0.00333957 | 0.00104031 to 0.00616687 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | ACC | -0.676507 | -0.830258 to -0.553506 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | AUC | -0.200995 | -0.262997 to -0.122301 | 0/0/1 | 0/0/3 |
| B_2 − B_no_edge | NLL | 0.00194767 | 0.000229728 to 0.00295064 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | ACC | -0.399754 | -0.645756 to -0.276753 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | AUC | -0.148986 | -0.184984 to -0.126729 | 0/0/1 | 0/0/3 |
| C_2 − C_no_edge | NLL | 0.00049233 | -0.000815853 to 0.0023339 | 0/0/1 | 2/0/1 |
| Edge routing difference-in-differences | ACC | 0.276753 | -0.0922509 to 0.553506 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | AUC | 0.052009 | -0.0129455 to 0.090959 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | NLL | -0.00145534 | -0.00347851 to -0.000270784 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | ACC | 1.69127 | 1.19926 to 2.02952 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | -0.0329315 | -1.70931 to 0.820504 | 0/0/1 | 2/0/1 |
| C_no_edge − A_0 | NLL | -0.348456 | -0.365855 to -0.32783 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.461255 | -0.830258 to 1.19926 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 0.137177 | -0.442871 to 0.522588 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | NLL | 0.0394005 | 0.0242984 to 0.0569328 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.891759 | 0.461255 to 1.56827 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.5118 | 0.339308 to 0.675208 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | NLL | -0.021454 | -0.0264257 to -0.0125361 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | -0.0307503 | -0.0922509 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2 − B_2 | AUC | -0.0615478 | -0.0926623 to -0.0378144 | 0/0/1 | 0/0/3 |
| C_2 − B_2 | NLL | 0.00188423 | 0.000423577 to 0.00268837 | 0/0/1 | 0/0/3 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | -0.184502 | -0.461255 to 0 | 0/0/1 | 0/1/2 |
| Swap representation at w_B | AUC | -0.0618884 | -0.12196 to -0.0180555 | 0/0/1 | 0/0/3 |
| Swap representation at w_B | NLL | 0.00268773 | 0.00195187 to 0.00343946 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | ACC | -0.0307503 | -0.184502 to 0.184502 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | AUC | -0.0673391 | -0.129795 to -0.0313417 | 0/0/1 | 0/0/3 |
| Swap representation at w_C | NLL | 0.00239102 | 0.00153378 to 0.00327363 | 0/0/1 | 0/0/3 |
| Swap weight at r_B | ACC | 4.73695e-15 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| Swap weight at r_B | AUC | 0.00579139 | -0.0517819 to 0.0756288 | 1/0/0 | 1/0/2 |
| Swap weight at r_B | NLL | -0.000506791 | -0.0011102 to 0.000322708 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | ACC | 0.153752 | -0.0922509 to 0.369004 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | AUC | 0.00034067 | -0.0470125 to 0.0677934 | 1/0/0 | 1/0/2 |
| Swap weight at r_C | NLL | -0.0008035 | -0.00152829 to 1.6502e-05 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | ACC | 0.153752 | -0.0922509 to 0.276753 | 1/0/0 | 2/0/1 |
| Swap interaction at B_2 | AUC | -0.00545072 | -0.0132861 to 0.00476938 | 0/0/1 | 1/0/2 |
| Swap interaction at B_2 | NLL | -0.000296709 | -0.000418094 to -0.000165826 | 1/0/0 | 3/0/0 |
| B_2_parallel − B_2 | ACC | -0.461255 | -1.38376 to 0 | 0/0/1 | 0/2/1 |
| B_2_parallel − B_2 | AUC | -0.450593 | -0.698715 to -0.246645 | 0/0/1 | 0/0/3 |
| B_2_parallel − B_2 | NLL | 0.012361 | 0.0104075 to 0.0134311 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -0.430504 | -1.47601 to 0.738007 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | AUC | 0.167723 | -0.284119 to 0.732441 | 1/0/0 | 2/0/1 |
| B_2_perpendicular − B_2 | NLL | -0.0421854 | -0.0625268 to -0.0230149 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.738007 | -2.02952 to 0.369004 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | AUC | -0.0497379 | -0.391771 to 0.476938 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0311539 | -0.04703 to -0.0176398 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.338253 | -1.01476 to 0.0922509 | 0/0/1 | 1/0/2 |
| C_2_parallel − C_2 | AUC | -0.397108 | -0.535534 to -0.239491 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0109648 | 0.00973917 to 0.0126242 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.307503 | -0.922509 to 0.830258 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | 0.156481 | -0.293658 to 0.842477 | 1/0/0 | 1/0/2 |
| C_2_perpendicular − C_2 | NLL | -0.0429881 | -0.0647915 to -0.0231925 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.676507 | -1.84502 to 0.461255 | 0/0/1 | 1/0/2 |
| C_2_constant − C_2 | AUC | 0.0118099 | -0.337604 to 0.569601 | 1/0/0 | 1/0/2 |
| C_2_constant − C_2 | NLL | -0.0331843 | -0.0497544 to -0.0184482 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -1.07626 | -1.93727 to -0.553506 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | AUC | -0.650453 | -1.01963 to -0.413914 | 0/0/1 | 0/0/3 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0166406 | 0.0142475 to 0.0193364 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.738007 | -1.47601 to 0.553506 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | AUC | 0.198951 | -0.212238 to 0.67623 | 1/0/0 | 2/0/1 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.0437907 | -0.0642677 to -0.0231809 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -1.66052 | -2.67528 to -0.922509 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | AUC | -0.250733 | -0.654768 to 0.25925 | 0/0/1 | 1/0/2 |
| B_no_edge_constant − B_no_edge | NLL | -0.0284073 | -0.0434026 to -0.0136019 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.768758 | -1.84502 to -0.0922509 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -0.519181 | -0.740617 to -0.289229 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0136702 | 0.0127149 to 0.0155327 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.369004 | -1.38376 to 1.01476 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | AUC | 0.173401 | -0.220414 to 0.770937 | 1/0/0 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.0448839 | -0.0674918 to -0.0232321 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -1.35301 | -2.67528 to -0.461255 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | AUC | -0.137177 | -0.522588 to 0.442871 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | NLL | -0.0317692 | -0.0497244 to -0.0149502 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.0922509 | -0.184502 to 0.276753 | 1/0/0 | 2/0/1 |
| C_2_parallel − B_2_parallel | AUC | -0.00806253 | -0.0855082 to 0.109014 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.000488043 | -0.000244723 to 0.00188147 | 0/0/1 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.0922509 | -0.184502 to 0.461255 | 1/0/0 | 1/1/1 |
| C_2_perpendicular − B_2_perpendicular | AUC | -0.0727899 | -0.188391 to 0.0173742 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | NLL | 0.00108148 | 0.000245915 to 0.00257495 | 0/0/1 | 0/0/3 |
| C_2_constant − B_2_constant | ACC | 0.0307503 | 0 to 0.0922509 | 1/0/0 | 1/2/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -0.000146198 | -0.00038482 to -1.77765e-05 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0 | -0.0922509 to 0.0922509 | 0/1/0 | 1/1/1 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | 0.0177149 | -0.058936 to 0.146829 | 1/0/0 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.000369208 | -0.000763327 to 0.00236322 | 0/0/1 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.0615006 | 0 to 0.0922509 | 1/0/0 | 2/1/0 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | -0.139107 | -0.295361 to -0.033045 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | 0.00224639 | 0.00098906 to 0.0029428 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − B_no_edge_constant | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -2.22946e-05 | -0.000307978 to 0.000395974 | 1/0/0 | 2/0/1 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 75.5 | -0.592251 | -1.23801 to 0.422509 | 0/0/1 | 1/0/2 |
| DisRFM-S | 76.6 | -1.69225 | -2.33801 to -0.677491 | 0/0/1 | 0/0/3 |
| DisRFM-H | 76.3 | -1.39225 | -2.03801 to -0.377491 | 0/0/1 | 0/0/3 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.25492 | 0.204917 | 0.179951 | 0.203608 | 0.176496 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.0249657 | -0.0258605 to -0.0238071 | 0.0232247 |
| C_no_edge_minus_B_no_edge | -0.0271124 | -0.0301191 to -0.0238392 | 0.0251408 |


## pilot_M0->M3 (1 directions)

| Model | ACC | AUC | NLL | Directions |
| --- | --- | --- | --- | --- |
| A_0 | 66.4209 | 72.49 | 1.32902 | 1 |
| A_mu | 68.6022 | 74.3324 | 0.85343 | 1 |
| B_var | 68.3257 | 74.7262 | 1.04262 | 1 |
| B_2 | 68.6022 | 74.6081 | 0.918952 | 1 |
| C_2 | 68.6636 | 74.973 | 0.919885 | 1 |
| B_no_edge | 68.6329 | 74.8608 | 0.919805 | 1 |
| C_no_edge | 68.9094 | 75.0318 | 0.925515 | 1 |
| w_B_r_C | 68.6943 | 74.9616 | 0.922336 | 1 |
| w_C_r_B | 68.725 | 74.592 | 0.917083 | 1 |
| B_2_parallel | 68.2335 | 74.5453 | 0.969545 | 1 |
| B_2_perpendicular | 67.4962 | 73.9055 | 0.820259 | 1 |
| B_2_constant | 68.5714 | 74.3324 | 0.854173 | 1 |
| C_2_parallel | 68.4178 | 74.528 | 0.974972 | 1 |
| C_2_perpendicular | 67.8648 | 74.3969 | 0.815012 | 1 |
| C_2_constant | 68.6329 | 74.3324 | 0.854087 | 1 |
| B_no_edge_parallel | 68.3257 | 74.5742 | 0.97279 | 1 |
| B_no_edge_perpendicular | 67.7419 | 74.2063 | 0.817539 | 1 |
| B_no_edge_constant | 68.5714 | 74.3324 | 0.854524 | 1 |
| C_no_edge_parallel | 68.6636 | 74.5481 | 0.981076 | 1 |
| C_no_edge_perpendicular | 67.957 | 74.4807 | 0.814769 | 1 |
| C_no_edge_constant | 68.5714 | 74.3324 | 0.854363 | 1 |
| B_no_edge_historical | 68.6329 | 74.8608 | 0.919805 | 1 |


| Paired contrast | Metric | Mean | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| C_no_edge − B_no_edge | ACC | 0.276498 | -0.184332 to 0.737327 | 1/0/0 | 2/0/1 |
| C_no_edge − B_no_edge | AUC | 0.171024 | -0.127073 to 0.529811 | 1/0/0 | 2/0/1 |
| C_no_edge − B_no_edge | NLL | 0.00570993 | -0.00257087 to 0.0143472 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | ACC | -0.030722 | -0.368664 to 0.184332 | 0/0/1 | 2/0/1 |
| B_2 − B_no_edge | AUC | -0.252665 | -0.706414 to 0.0594372 | 0/0/1 | 1/0/2 |
| B_2 − B_no_edge | NLL | -0.000852696 | -0.00710876 to 0.00897658 | 1/0/0 | 2/0/1 |
| C_2 − C_no_edge | ACC | -0.245776 | -0.460829 to 0 | 0/0/1 | 0/1/2 |
| C_2 − C_no_edge | AUC | -0.0588679 | -0.252779 to 0.121266 | 0/0/1 | 1/0/2 |
| C_2 − C_no_edge | NLL | -0.00562943 | -0.012264 to 0.00076331 | 1/0/0 | 2/0/1 |
| Edge routing difference-in-differences | ACC | -0.215054 | -0.645161 to 0.368664 | 0/0/1 | 1/0/2 |
| Edge routing difference-in-differences | AUC | 0.193797 | 0.0618283 to 0.453636 | 1/0/0 | 3/0/0 |
| Edge routing difference-in-differences | NLL | -0.00477674 | -0.00821327 to 0.00172112 | 1/0/0 | 2/0/1 |
| C_no_edge − A_0 | ACC | 2.48848 | 1.84332 to 3.41014 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | AUC | 2.54185 | 2.09977 to 2.83454 | 1/0/0 | 3/0/0 |
| C_no_edge − A_0 | NLL | -0.403506 | -0.448482 to -0.329963 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | ACC | 0.30722 | -0.184332 to 1.01382 | 1/0/0 | 2/0/1 |
| C_no_edge − A_mu | AUC | 0.699469 | 0.565678 to 0.805135 | 1/0/0 | 3/0/0 |
| C_no_edge − A_mu | NLL | 0.0720849 | 0.0512177 to 0.0880886 | 0/0/1 | 0/0/3 |
| C_no_edge − B_var | ACC | 0.583717 | 0.368664 to 0.737327 | 1/0/0 | 3/0/0 |
| C_no_edge − B_var | AUC | 0.305612 | -0.128439 to 1.06475 | 1/0/0 | 1/0/2 |
| C_no_edge − B_var | NLL | -0.117104 | -0.132597 to -0.0948872 | 1/0/0 | 3/0/0 |
| C_2 − B_2 | ACC | 0.0614439 | -0.368664 to 0.368664 | 1/0/0 | 2/0/1 |
| C_2 − B_2 | AUC | 0.364821 | -0.0652443 to 0.983446 | 1/0/0 | 2/0/1 |
| C_2 − B_2 | NLL | 0.000933194 | -0.0107841 to 0.00707454 | 0/0/1 | 1/0/2 |
| B_no_edge − historical B_no_edge | ACC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| B_no_edge − historical B_no_edge | NLL | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| Swap representation at w_B | ACC | 0.0921659 | -0.368664 to 0.368664 | 1/0/0 | 2/0/1 |
| Swap representation at w_B | AUC | 0.353435 | -0.0573876 to 0.95851 | 1/0/0 | 2/0/1 |
| Swap representation at w_B | NLL | 0.00338439 | -0.00819432 to 0.0104913 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | ACC | -0.0614439 | -0.368664 to 0.276498 | 0/0/1 | 1/0/2 |
| Swap representation at w_C | AUC | 0.38099 | -0.0215204 to 0.971491 | 1/0/0 | 2/0/1 |
| Swap representation at w_C | NLL | 0.0028021 | -0.00914869 to 0.0105637 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | ACC | 0.122888 | -0.0921659 to 0.460829 | 1/0/0 | 1/1/1 |
| Swap weight at r_B | AUC | -0.0161687 | -0.0437239 to 0.0119558 | 0/0/1 | 1/0/2 |
| Swap weight at r_B | NLL | -0.00186891 | -0.00405455 to 8.32738e-05 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | ACC | -0.030722 | -0.0921659 to 0 | 0/0/1 | 0/2/1 |
| Swap weight at r_C | AUC | 0.0113864 | -0.00785664 to 0.0249363 | 1/0/0 | 2/0/1 |
| Swap weight at r_C | NLL | -0.0024512 | -0.00398211 to -0.000781669 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | ACC | -0.15361 | -0.460829 to 0 | 0/0/1 | 0/2/1 |
| Swap interaction at B_2 | AUC | 0.0275552 | 0.0129805 to 0.0358673 | 1/0/0 | 3/0/0 |
| Swap interaction at B_2 | NLL | -0.00058229 | -0.000954369 to 7.24424e-05 | 1/0/0 | 2/0/1 |
| B_2_parallel − B_2 | ACC | -0.368664 | -0.829493 to 0.184332 | 0/0/1 | 1/0/2 |
| B_2_parallel − B_2 | AUC | -0.0628531 | -0.551331 to 0.901464 | 0/0/1 | 1/0/2 |
| B_2_parallel − B_2 | NLL | 0.0505933 | 0.0438341 to 0.0627793 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | ACC | -1.10599 | -2.30415 to 0.368664 | 0/0/1 | 1/0/2 |
| B_2_perpendicular − B_2 | AUC | -0.702657 | -1.57133 to -0.0099062 | 0/0/1 | 0/0/3 |
| B_2_perpendicular − B_2 | NLL | -0.0986935 | -0.111471 to -0.0759964 | 1/0/0 | 3/0/0 |
| B_2_constant − B_2 | ACC | -0.030722 | -0.921659 to 0.460829 | 0/0/1 | 2/0/1 |
| B_2_constant − B_2 | AUC | -0.275779 | -0.914103 to 0.670547 | 0/0/1 | 1/0/2 |
| B_2_constant − B_2 | NLL | -0.0647794 | -0.0981717 to -0.0370771 | 1/0/0 | 3/0/0 |
| C_2_parallel − C_2 | ACC | -0.245776 | -0.368664 to -0.184332 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | AUC | -0.444982 | -0.759703 to -0.161915 | 0/0/1 | 0/0/3 |
| C_2_parallel − C_2 | NLL | 0.0550871 | 0.0442362 to 0.0665537 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | ACC | -0.798771 | -2.11982 to 0.737327 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − C_2 | AUC | -0.57604 | -1.15766 to -0.00444071 | 0/0/1 | 0/0/3 |
| C_2_perpendicular − C_2 | NLL | -0.104873 | -0.121719 to -0.0835564 | 1/0/0 | 3/0/0 |
| C_2_constant − C_2 | ACC | -0.030722 | -0.460829 to 0.276498 | 0/0/1 | 2/0/1 |
| C_2_constant − C_2 | AUC | -0.640601 | -0.848859 to -0.312899 | 0/0/1 | 0/0/3 |
| C_2_constant − C_2 | NLL | -0.0657982 | -0.0873582 to -0.0444794 | 1/0/0 | 3/0/0 |
| B_no_edge_parallel − B_no_edge | ACC | -0.30722 | -0.645161 to 0.276498 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | AUC | -0.286597 | -0.641512 to 0.250388 | 0/0/1 | 1/0/2 |
| B_no_edge_parallel − B_no_edge | NLL | 0.0529854 | 0.0455799 to 0.0603994 | 0/0/1 | 0/0/3 |
| B_no_edge_perpendicular − B_no_edge | ACC | -0.890937 | -1.75115 to 0.368664 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | AUC | -0.654492 | -1.35988 to 0.00136637 | 0/0/1 | 1/0/2 |
| B_no_edge_perpendicular − B_no_edge | NLL | -0.102265 | -0.112473 to -0.0857072 | 1/0/0 | 3/0/0 |
| B_no_edge_constant − B_no_edge | ACC | -0.0614439 | -0.737327 to 0.552995 | 0/0/1 | 1/1/1 |
| B_no_edge_constant − B_no_edge | AUC | -0.528444 | -0.854666 to -0.0358673 | 0/0/1 | 0/0/3 |
| B_no_edge_constant − B_no_edge | NLL | -0.0652805 | -0.0888289 to -0.0434588 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − C_no_edge | ACC | -0.245776 | -0.552995 to -0.0921659 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | AUC | -0.483696 | -0.79113 to -0.313582 | 0/0/1 | 0/0/3 |
| C_no_edge_parallel − C_no_edge | NLL | 0.0555611 | 0.0487291 to 0.0689808 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − C_no_edge | ACC | -0.952381 | -2.02765 to 0.921659 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | AUC | -0.551103 | -1.12999 to 0.0778832 | 0/0/1 | 1/0/2 |
| C_no_edge_perpendicular − C_no_edge | NLL | -0.110746 | -0.122793 to -0.0948772 | 1/0/0 | 3/0/0 |
| C_no_edge_constant − C_no_edge | ACC | -0.337942 | -0.921659 to 0.184332 | 0/0/1 | 1/0/2 |
| C_no_edge_constant − C_no_edge | AUC | -0.699469 | -0.805135 to -0.565678 | 0/0/1 | 0/0/3 |
| C_no_edge_constant − C_no_edge | NLL | -0.0711514 | -0.0861269 to -0.0496918 | 1/0/0 | 3/0/0 |
| C_2_parallel − B_2_parallel | ACC | 0.184332 | 0 to 0.276498 | 1/0/0 | 2/1/0 |
| C_2_parallel − B_2_parallel | AUC | -0.0173074 | -0.0799328 to 0.0601204 | 0/0/1 | 1/0/2 |
| C_2_parallel − B_2_parallel | NLL | 0.00542702 | -0.00179851 to 0.0119354 | 0/0/1 | 1/0/2 |
| C_2_perpendicular − B_2_perpendicular | ACC | 0.368664 | 0 to 0.552995 | 1/0/0 | 2/1/0 |
| C_2_perpendicular − B_2_perpendicular | AUC | 0.491439 | -0.104527 to 1.39712 | 1/0/0 | 2/0/1 |
| C_2_perpendicular − B_2_perpendicular | NLL | -0.00524657 | -0.0210324 to 0.00577818 | 1/0/0 | 2/0/1 |
| C_2_constant − B_2_constant | ACC | 0.0614439 | 0 to 0.0921659 | 1/0/0 | 2/1/0 |
| C_2_constant − B_2_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_2_constant − B_2_constant | NLL | -8.56096e-05 | -0.000327724 to 4.15337e-05 | 1/0/0 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | ACC | 0.337942 | 0.276498 to 0.368664 | 1/0/0 | 3/0/0 |
| C_no_edge_parallel − B_no_edge_parallel | AUC | -0.0260749 | -0.0669522 to 0.0280106 | 0/0/1 | 1/0/2 |
| C_no_edge_parallel − B_no_edge_parallel | NLL | 0.00828557 | 0.0026769 to 0.0134329 | 0/0/1 | 0/0/3 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | ACC | 0.215054 | -0.460829 to 0.737327 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | AUC | 0.274413 | -0.123315 to 0.759703 | 1/0/0 | 2/0/1 |
| C_no_edge_perpendicular − B_no_edge_perpendicular | NLL | -0.0027708 | -0.012891 to 0.0083951 | 1/0/0 | 2/0/1 |
| C_no_edge_constant − B_no_edge_constant | ACC | 4.73695e-15 | -0.0921659 to 0.0921659 | 0/1/0 | 1/1/1 |
| C_no_edge_constant − B_no_edge_constant | AUC | 0 | 0 to 0 | 0/1/0 | 0/3/0 |
| C_no_edge_constant − B_no_edge_constant | NLL | -0.000161026 | -0.00087962 to 0.0002654 | 1/0/0 | 1/0/2 |


| DisRFM reference | Published ACC | C_no_edge ACC gap (pp) | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | --- | --- | --- | --- | --- |
| DisRFM-E | 66.1 | 2.80937 | 2.47143 to 3.20876 | 1/0/0 | 3/0/0 |
| DisRFM-S | 68.2 | 0.70937 | 0.371429 to 1.10876 | 1/0/0 | 3/0/0 |
| DisRFM-H | 67.7 | 1.20937 | 0.871429 to 1.60876 | 1/0/0 | 3/0/0 |


| Target MSE | A_mu | B_2 | C_2 | B_no_edge | C_no_edge |
| --- | --- | --- | --- | --- | --- |
| Mean | 1.05904 | 0.474236 | 0.352687 | 0.472903 | 0.350481 |


| Paired MSE | Mean | 95% CI | Marginal reduction fraction |
| --- | --- | --- | --- |
| C_2_minus_B_2 | -0.121549 | -0.136638 to -0.107195 | 0.172081 |
| C_no_edge_minus_B_no_edge | -0.122422 | -0.132773 to -0.111212 | 0.172778 |


## Historical replay and zero initialization

Replay is checked on maximum absolute raw-logit error. The pilot columns give new minus historical B_no_edge scores for the same unit and target graphs.

| Unit | A_mu replay max | B_2 replay max | C_2 replay max | Initial B/C max | Pilot B replay max | Pilot ACC Δ | Pilot AUC Δ | Pilot NLL Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0->M1 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M0->M1 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M0->M1 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M0->M2 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M0->M2 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M0->M2 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M0->M3 seed 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M0->M3 seed 1 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M0->M3 seed 2 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M1->M0 seed 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M1->M0 seed 1 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M1->M0 seed 2 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M1->M2 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M1->M2 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M1->M2 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M1->M3 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M1->M3 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M1->M3 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M0 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M0 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M0 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M1 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M1 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M1 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M3 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M3 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M2->M3 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M3->M0 seed 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M3->M0 seed 1 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M3->M0 seed 2 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M3->M1 seed 0 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M3->M1 seed 1 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M3->M1 seed 2 | 0 | 0 | 0 | 0/0 | 0 | 0 | 0 | 0 |
| M3->M2 seed 0 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M3->M2 seed 1 | 0 | 0 | 0 | 0/0 | — | — | — | — |
| M3->M2 seed 2 | 0 | 0 | 0 | 0/0 | — | — | — | — |

## Swap margin diagnostics

The absolute-margin cells show mean / median / P90 relative to B_2. The signed effect cells show the graph mean.

| Unit | B_2 | w_B_r_C | w_C_r_B | C_2 | Representation at w_B | Representation at w_C | Weight at r_B | Weight at r_C | Interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0->M1 seed 0 | 0 / 0 / 0 | 0.0719168 / 0.0556663 / 0.149164 | 0.0572524 / 0.0534625 / 0.0991206 | 0.0513307 / 0.0325385 / 0.116095 | -0.0562135 | -0.0570715 | 0.05652 | 0.0556619 | -0.000858066 |
| M0->M1 seed 1 | 0 / 0 / 0 | 0.0618048 / 0.0456148 / 0.140676 | 0.0323383 / 0.027522 / 0.0627325 | 0.0533159 / 0.0367174 / 0.128408 | -0.0384402 | -0.0378489 | 0.0238406 | 0.0244319 | 0.000591316 |
| M0->M1 seed 2 | 0 / 0 / 0 | 0.0908933 / 0.0553752 / 0.224125 | 0.034433 / 0.0275756 / 0.0765432 | 0.0800676 / 0.052236 / 0.197747 | -0.0483221 | -0.0439644 | 0.0245305 | 0.0288882 | 0.00435769 |
| M0->M2 seed 0 | 0 / 0 / 0 | 0.0955659 / 0.0710889 / 0.203755 | 0.0747254 / 0.0725524 / 0.138469 | 0.0749203 / 0.0566731 / 0.159421 | -0.0666357 | -0.0655326 | 0.071136 | 0.0722391 | 0.0011031 |
| M0->M2 seed 1 | 0 / 0 / 0 | 0.0890532 / 0.0626793 / 0.202879 | 0.0508422 / 0.0402888 / 0.10428 | 0.0814834 / 0.0552937 / 0.185127 | -0.052192 | -0.0501141 | 0.0385288 | 0.0406068 | 0.00207792 |
| M0->M2 seed 2 | 0 / 0 / 0 | 0.130386 / 0.0827066 / 0.309803 | 0.0411785 / 0.0346802 / 0.0867749 | 0.11403 / 0.0858189 / 0.267261 | -0.0441178 | -0.0380567 | 9.41295e-05 | 0.00615525 | 0.00606112 |
| M0->M3 seed 0 | 0 / 0 / 0 | 0.176513 / 0.115015 / 0.407861 | 0.053476 / 0.0420396 / 0.119173 | 0.171407 / 0.105255 / 0.410364 | -0.0114393 | -0.00450773 | 0.0190359 | 0.0259675 | 0.00693158 |
| M0->M3 seed 1 | 0 / 0 / 0 | 0.2102 / 0.134884 / 0.50609 | 0.0677368 / 0.0540215 / 0.14303 | 0.223211 / 0.134549 / 0.563865 | 0.0399125 | 0.04102 | 0.042086 | 0.0431934 | 0.00110747 |
| M0->M3 seed 2 | 0 / 0 / 0 | 0.296854 / 0.164669 / 0.727208 | 0.0397116 / 0.0328132 / 0.0855024 | 0.28455 / 0.155317 / 0.682304 | -0.0483637 | -0.0425936 | -0.00116324 | 0.0046069 | 0.00577014 |
| M1->M0 seed 0 | 0 / 0 / 0 | 0.063417 / 0.0497823 / 0.134195 | 0.0391203 / 0.0341513 / 0.0789293 | 0.0507849 / 0.0370936 / 0.105933 | 0.0257395 | 0.0242396 | -0.0313955 | -0.0328954 | -0.00149988 |
| M1->M0 seed 1 | 0 / 0 / 0 | 0.077064 / 0.0650703 / 0.155247 | 0.0483867 / 0.0411097 / 0.100836 | 0.0518747 / 0.0398262 / 0.109457 | 0.0545852 | 0.0518829 | -0.0423813 | -0.0450836 | -0.00270228 |
| M1->M0 seed 2 | 0 / 0 / 0 | 0.0691707 / 0.0433625 / 0.160479 | 0.0355925 / 0.0275181 / 0.0790732 | 0.0590516 / 0.0397273 / 0.125157 | 0.00663272 | 0.00316338 | -0.0188118 | -0.0222811 | -0.00346933 |
| M1->M2 seed 0 | 0 / 0 / 0 | 0.0535484 / 0.038061 / 0.116099 | 0.0166946 / 0.0119531 / 0.0393999 | 0.0518254 / 0.035917 / 0.112482 | 0.00622768 | 0.00654423 | -0.000906427 | -0.000589877 | 0.000316549 |
| M1->M2 seed 1 | 0 / 0 / 0 | 0.0659188 / 0.0457506 / 0.146596 | 0.0218475 / 0.0176447 / 0.0443286 | 0.0621678 / 0.0413261 / 0.136578 | 0.0170798 | 0.015879 | -0.0120298 | -0.0132306 | -0.00120085 |
| M1->M2 seed 2 | 0 / 0 / 0 | 0.0567873 / 0.0382861 / 0.124129 | 0.0325549 / 0.0247136 / 0.0713021 | 0.0650738 / 0.0458601 / 0.149754 | -0.0113134 | -0.0120761 | -0.00145687 | -0.00221958 | -0.000762709 |
| M1->M3 seed 0 | 0 / 0 / 0 | 0.13908 / 0.0790965 / 0.323573 | 0.0413713 / 0.0339473 / 0.0869074 | 0.151051 / 0.0872096 / 0.345249 | 0.0482279 | 0.0526574 | 0.00271648 | 0.00714599 | 0.00442951 |
| M1->M3 seed 1 | 0 / 0 / 0 | 0.166194 / 0.117618 / 0.354052 | 0.064216 / 0.0501274 / 0.144772 | 0.159814 / 0.102463 / 0.356744 | 0.0551277 | 0.0555254 | -0.0343257 | -0.033928 | 0.000397775 |
| M1->M3 seed 2 | 0 / 0 / 0 | 0.159715 / 0.0857015 / 0.362719 | 0.0390098 / 0.0302219 / 0.0878121 | 0.159686 / 0.0860169 / 0.394361 | -0.0253549 | -0.0310471 | 0.000757056 | -0.0049351 | -0.00569215 |
| M2->M0 seed 0 | 0 / 0 / 0 | 0.116505 / 0.0897402 / 0.266934 | 0.0751264 / 0.0725693 / 0.140019 | 0.0961616 / 0.0785668 / 0.206716 | 0.0481639 | 0.0453064 | -0.0725753 | -0.0754328 | -0.00285756 |
| M2->M0 seed 1 | 0 / 0 / 0 | 0.0746785 / 0.0549744 / 0.16172 | 0.0276366 / 0.0194464 / 0.0644365 | 0.071392 / 0.0566127 / 0.150234 | -0.0119827 | -0.00835913 | 0.00424121 | 0.00786479 | 0.00362359 |
| M2->M0 seed 2 | 0 / 0 / 0 | 0.09677 / 0.0841787 / 0.196079 | 0.0837944 / 0.0756877 / 0.157219 | 0.0627738 / 0.048677 / 0.13477 | 0.0646039 | 0.0622935 | -0.0777803 | -0.0800907 | -0.00231042 |
| M2->M1 seed 0 | 0 / 0 / 0 | 0.0581374 / 0.042057 / 0.129377 | 0.0217277 / 0.0166749 / 0.0490303 | 0.0609359 / 0.0439917 / 0.140677 | -0.0152246 | -0.01474 | -0.0112722 | -0.0107877 | 0.00048451 |
| M2->M1 seed 1 | 0 / 0 / 0 | 0.0507281 / 0.0391702 / 0.114123 | 0.0366407 / 0.0352044 / 0.0678995 | 0.0450324 / 0.0378709 / 0.0912137 | -0.000333998 | 0.00114083 | -0.00654512 | -0.00507029 | 0.00147483 |
| M2->M1 seed 2 | 0 / 0 / 0 | 0.0625445 / 0.0502029 / 0.133239 | 0.0480102 / 0.0448503 / 0.089678 | 0.0491375 / 0.0379593 / 0.110453 | 0.00708209 | 0.00814752 | -0.0285446 | -0.0274792 | 0.00106543 |
| M2->M3 seed 0 | 0 / 0 / 0 | 0.107371 / 0.0629074 / 0.237434 | 0.0492731 / 0.0350232 / 0.116899 | 0.0861216 / 0.0551873 / 0.185352 | -0.0217177 | -0.0232285 | 0.0200649 | 0.0185542 | -0.00151073 |
| M2->M3 seed 1 | 0 / 0 / 0 | 0.130031 / 0.0692066 / 0.256253 | 0.054998 / 0.0397205 / 0.124166 | 0.146604 / 0.0862988 / 0.30744 | 0.00495391 | 0.00178926 | -0.0135884 | -0.0167531 | -0.00316465 |
| M2->M3 seed 2 | 0 / 0 / 0 | 0.133032 / 0.0800949 / 0.295268 | 0.040239 / 0.0367466 / 0.0788319 | 0.124672 / 0.0744511 / 0.276243 | -0.0060733 | -0.00434298 | -0.00885257 | -0.00712225 | 0.00173032 |
| M3->M0 seed 0 | 0 / 0 / 0 | 0.264463 / 0.204687 / 0.583335 | 0.0760024 / 0.068264 / 0.139665 | 0.217853 / 0.166466 / 0.459572 | -0.230442 | -0.217786 | 0.073539 | 0.0861942 | 0.0126551 |
| M3->M0 seed 1 | 0 / 0 / 0 | 0.162649 / 0.120463 / 0.353087 | 0.0346017 / 0.0282052 / 0.0731018 | 0.13679 / 0.102227 / 0.298054 | -0.129088 | -0.118839 | 0.0229963 | 0.0332458 | 0.0102495 |
| M3->M0 seed 2 | 0 / 0 / 0 | 0.180471 / 0.161961 / 0.350112 | 0.0548801 / 0.0443534 / 0.120014 | 0.142935 / 0.127417 / 0.27934 | -0.109649 | -0.107969 | 0.0334836 | 0.0351629 | 0.00167932 |
| M3->M1 seed 0 | 0 / 0 / 0 | 0.241693 / 0.192598 / 0.533438 | 0.0623193 / 0.0571782 / 0.120959 | 0.194859 / 0.144827 / 0.444726 | -0.227999 | -0.218954 | 0.0612953 | 0.0703396 | 0.00904432 |
| M3->M1 seed 1 | 0 / 0 / 0 | 0.142771 / 0.112156 / 0.291496 | 0.0572858 / 0.0513302 / 0.102892 | 0.098816 / 0.0776758 / 0.214038 | -0.13245 | -0.121386 | 0.0547193 | 0.0657838 | 0.0110645 |
| M3->M1 seed 2 | 0 / 0 / 0 | 0.226527 / 0.188437 / 0.502244 | 0.0823103 / 0.0743094 / 0.160389 | 0.171842 / 0.136311 / 0.386835 | -0.197428 | -0.193042 | 0.0657964 | 0.0701826 | 0.00438618 |
| M3->M2 seed 0 | 0 / 0 / 0 | 0.148397 / 0.0996237 / 0.361332 | 0.0755119 / 0.0698878 / 0.136252 | 0.109403 / 0.0673687 / 0.282914 | -0.136388 | -0.130302 | 0.0749357 | 0.0810212 | 0.00608551 |
| M3->M2 seed 1 | 0 / 0 / 0 | 0.0917519 / 0.0736112 / 0.190437 | 0.0566365 / 0.0551251 / 0.0951952 | 0.067851 / 0.0511001 / 0.1471 | -0.0725234 | -0.0680272 | 0.0551974 | 0.0596935 | 0.00449614 |
| M3->M2 seed 2 | 0 / 0 / 0 | 0.162674 / 0.104449 / 0.40579 | 0.0899649 / 0.0709291 / 0.202958 | 0.114805 / 0.0862 / 0.251063 | -0.107284 | -0.0907772 | 0.061814 | 0.078321 | 0.016507 |

## Relationship collapse and weight diagnostics

Collapse uses graphs with at least two incident nodes and excludes undefined cosines and relative L2 values. The collapse cells show mean / median / P90.

| Unit | Domain | Valid graphs | B_2 cosine with variance | C_2 cosine with variance | B_no_edge cosine with variance | C_no_edge cosine with variance | No-edge B/C cosine | No-edge relative L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0->M1 seed 0 | source | 1084 | 0.988952 / 0.993334 / 0.997577 | 0.9884 / 0.992334 / 0.997376 | 0.989362 / 0.993469 / 0.997941 | 0.988762 / 0.992729 / 0.997737 | 0.999461 / 0.999589 / 0.999852 | 0.0341974 / 0.0321009 / 0.0508629 |
| M0->M1 seed 0 | target | 1084 | 0.980192 / 0.990116 / 0.997031 | 0.981942 / 0.991068 / 0.998054 | 0.981049 / 0.99079 / 0.997716 | 0.982657 / 0.991475 / 0.998434 | 0.99913 / 0.99939 / 0.999817 | 0.045327 / 0.0410906 / 0.0742967 |
| M0->M1 seed 1 | source | 1084 | 0.989543 / 0.994872 / 0.998776 | 0.989234 / 0.994101 / 0.9988 | 0.989011 / 0.994385 / 0.99905 | 0.988453 / 0.993878 / 0.999002 | 0.999545 / 0.999676 / 0.999909 | 0.0301151 / 0.0274002 / 0.0478827 |
| M0->M1 seed 1 | target | 1084 | 0.983077 / 0.989786 / 0.998428 | 0.985394 / 0.991879 / 0.9989 | 0.983102 / 0.990142 / 0.99868 | 0.985123 / 0.991858 / 0.999253 | 0.999234 / 0.999464 / 0.999892 | 0.0412068 / 0.0372157 / 0.0717702 |
| M0->M1 seed 2 | source | 1084 | 0.987159 / 0.993432 / 0.998149 | 0.986906 / 0.993416 / 0.998115 | 0.987436 / 0.993495 / 0.998109 | 0.987065 / 0.993524 / 0.998119 | 0.999438 / 0.999584 / 0.999845 | 0.035101 / 0.0327692 / 0.0526561 |
| M0->M1 seed 2 | target | 1084 | 0.980358 / 0.989657 / 0.997231 | 0.982772 / 0.992086 / 0.997924 | 0.980907 / 0.990747 / 0.997529 | 0.982924 / 0.992346 / 0.998011 | 0.999049 / 0.999286 / 0.999797 | 0.0462004 / 0.0417754 / 0.0761627 |
| M0->M2 seed 0 | source | 1084 | 0.988909 / 0.993417 / 0.997589 | 0.988464 / 0.99204 / 0.997114 | 0.98935 / 0.993479 / 0.997982 | 0.988327 / 0.992253 / 0.997151 | 0.999181 / 0.999364 / 0.99975 | 0.0418294 / 0.0394932 / 0.0608638 |
| M0->M2 seed 0 | target | 1084 | 0.968647 / 0.98515 / 0.995277 | 0.973175 / 0.988826 / 0.996457 | 0.970142 / 0.985889 / 0.99651 | 0.973886 / 0.989047 / 0.996988 | 0.998115 / 0.998766 / 0.999591 | 0.0663304 / 0.0591916 / 0.105081 |
| M0->M2 seed 1 | source | 1084 | 0.989663 / 0.994997 / 0.998768 | 0.988995 / 0.994148 / 0.998715 | 0.989076 / 0.994399 / 0.999049 | 0.988259 / 0.993757 / 0.99876 | 0.999266 / 0.999489 / 0.999846 | 0.0381588 / 0.0346216 / 0.0610102 |
| M0->M2 seed 1 | target | 1084 | 0.972034 / 0.984734 / 0.997132 | 0.977134 / 0.989503 / 0.998216 | 0.97186 / 0.984941 / 0.99791 | 0.977189 / 0.989065 / 0.998224 | 0.99786 / 0.99886 / 0.999774 | 0.0660309 / 0.0574551 / 0.114785 |
| M0->M2 seed 2 | source | 1084 | 0.98733 / 0.993469 / 0.998085 | 0.986862 / 0.992738 / 0.997775 | 0.987458 / 0.993619 / 0.998136 | 0.987094 / 0.992979 / 0.997838 | 0.999174 / 0.999401 / 0.999792 | 0.0425389 / 0.040281 / 0.0644111 |
| M0->M2 seed 2 | target | 1084 | 0.96736 / 0.985554 / 0.995178 | 0.972939 / 0.988072 / 0.996986 | 0.9681 / 0.985888 / 0.995191 | 0.973024 / 0.988605 / 0.996889 | 0.997819 / 0.998528 / 0.999664 | 0.0708061 / 0.0632279 / 0.124619 |
| M0->M3 seed 0 | source | 1084 | 0.988869 / 0.993273 / 0.997496 | 0.987671 / 0.991124 / 0.99642 | 0.989331 / 0.993446 / 0.997871 | 0.988111 / 0.99165 / 0.996609 | 0.998481 / 0.998891 / 0.999491 | 0.0612124 / 0.0569755 / 0.0838486 |
| M0->M3 seed 0 | target | 1085 | 0.903763 / 0.956587 / 0.99178 | 0.926317 / 0.974939 / 0.994385 | 0.905906 / 0.960985 / 0.992909 | 0.928673 / 0.975374 / 0.995298 | 0.985506 / 0.995026 / 0.998805 | 0.169382 / 0.112016 / 0.366323 |
| M0->M3 seed 1 | source | 1084 | 0.989619 / 0.994915 / 0.998752 | 0.988639 / 0.993307 / 0.998502 | 0.989033 / 0.994432 / 0.99903 | 0.987849 / 0.992785 / 0.998535 | 0.998805 / 0.999151 / 0.99969 | 0.0592878 / 0.0561697 / 0.0838791 |
| M0->M3 seed 1 | target | 1085 | 0.921105 / 0.964608 / 0.993759 | 0.938887 / 0.978539 / 0.996448 | 0.917373 / 0.966297 / 0.995367 | 0.93824 / 0.979103 / 0.996666 | 0.986806 / 0.996453 / 0.999294 | 0.147272 / 0.102479 / 0.282515 |
| M0->M3 seed 2 | source | 1084 | 0.987236 / 0.993474 / 0.998065 | 0.98636 / 0.992052 / 0.997591 | 0.987376 / 0.993513 / 0.99817 | 0.986845 / 0.992501 / 0.997624 | 0.998386 / 0.99888 / 0.999627 | 0.0620168 / 0.057836 / 0.0914024 |
| M0->M3 seed 2 | target | 1085 | 0.897209 / 0.953408 / 0.992469 | 0.920852 / 0.971261 / 0.995091 | 0.89675 / 0.957032 / 0.992652 | 0.921319 / 0.973063 / 0.995181 | 0.983398 / 0.994949 / 0.998941 | 0.164303 / 0.11662 / 0.346902 |
| M1->M0 seed 0 | source | 1084 | 0.989708 / 0.993962 / 0.998473 | 0.989434 / 0.993607 / 0.998546 | 0.990366 / 0.994522 / 0.998718 | 0.990125 / 0.994045 / 0.998631 | 0.999301 / 0.999533 / 0.999852 | 0.03807 / 0.0351905 / 0.0580877 |
| M1->M0 seed 0 | target | 1084 | 0.989656 / 0.994333 / 0.998416 | 0.991626 / 0.995297 / 0.998676 | 0.989787 / 0.994822 / 0.998569 | 0.99214 / 0.995962 / 0.998832 | 0.998913 / 0.999592 / 0.999871 | 0.0428767 / 0.036094 / 0.0656531 |
| M1->M0 seed 1 | source | 1084 | 0.98369 / 0.989731 / 0.997686 | 0.982482 / 0.988805 / 0.997309 | 0.983621 / 0.989898 / 0.997751 | 0.982331 / 0.98929 / 0.997575 | 0.999212 / 0.999436 / 0.999824 | 0.039525 / 0.035985 / 0.0634439 |
| M1->M0 seed 1 | target | 1084 | 0.985521 / 0.98947 / 0.996634 | 0.987452 / 0.99116 / 0.997216 | 0.98572 / 0.990076 / 0.997142 | 0.987287 / 0.991154 / 0.997454 | 0.999058 / 0.999375 / 0.999795 | 0.045286 / 0.0391962 / 0.0745697 |
| M1->M0 seed 2 | source | 1084 | 0.983839 / 0.991018 / 0.998077 | 0.983454 / 0.991089 / 0.997669 | 0.983836 / 0.990906 / 0.99812 | 0.98353 / 0.990946 / 0.997659 | 0.999158 / 0.999399 / 0.999821 | 0.0425098 / 0.0401762 / 0.0664915 |
| M1->M0 seed 2 | target | 1084 | 0.98575 / 0.991486 / 0.997224 | 0.988829 / 0.993349 / 0.997758 | 0.985166 / 0.99166 / 0.997291 | 0.98869 / 0.993441 / 0.997986 | 0.998433 / 0.999473 / 0.999822 | 0.0469943 / 0.0383151 / 0.0712957 |
| M1->M2 seed 0 | source | 1084 | 0.989757 / 0.994088 / 0.998515 | 0.989932 / 0.994082 / 0.998401 | 0.990345 / 0.994587 / 0.998698 | 0.990298 / 0.994453 / 0.998529 | 0.999596 / 0.999722 / 0.999894 | 0.0290821 / 0.0268284 / 0.0420367 |
| M1->M2 seed 0 | target | 1084 | 0.983845 / 0.991488 / 0.997823 | 0.98568 / 0.992387 / 0.997905 | 0.984148 / 0.991795 / 0.997941 | 0.985841 / 0.992467 / 0.998041 | 0.999311 / 0.999631 / 0.999895 | 0.0351972 / 0.0306213 / 0.0569388 |
| M1->M2 seed 1 | source | 1084 | 0.983678 / 0.9896 / 0.997881 | 0.983668 / 0.989519 / 0.997087 | 0.983707 / 0.990044 / 0.997786 | 0.983758 / 0.990403 / 0.997526 | 0.999483 / 0.999682 / 0.999881 | 0.0320533 / 0.028362 / 0.0490081 |
| M1->M2 seed 1 | target | 1084 | 0.973583 / 0.985436 / 0.996191 | 0.97659 / 0.98711 / 0.996105 | 0.974515 / 0.986029 / 0.995989 | 0.976893 / 0.987708 / 0.996359 | 0.999015 / 0.999572 / 0.999875 | 0.0400858 / 0.0316075 / 0.0642382 |
| M1->M2 seed 2 | source | 1084 | 0.983977 / 0.991166 / 0.998141 | 0.983087 / 0.989902 / 0.997134 | 0.983925 / 0.991109 / 0.998216 | 0.983595 / 0.990235 / 0.997465 | 0.999437 / 0.999602 / 0.999855 | 0.0346342 / 0.0314358 / 0.05327 |
| M1->M2 seed 2 | target | 1084 | 0.97365 / 0.987021 / 0.996534 | 0.975298 / 0.987127 / 0.996477 | 0.974293 / 0.986769 / 0.996286 | 0.976364 / 0.988082 / 0.996329 | 0.99912 / 0.999551 / 0.999863 | 0.0391822 / 0.0326521 / 0.0665546 |
| M1->M3 seed 0 | source | 1084 | 0.989621 / 0.993883 / 0.998535 | 0.989613 / 0.993512 / 0.997971 | 0.990411 / 0.994527 / 0.998722 | 0.989849 / 0.993621 / 0.998227 | 0.998828 / 0.999188 / 0.999628 | 0.061277 / 0.0567959 / 0.0855873 |
| M1->M3 seed 0 | target | 1085 | 0.949416 / 0.979473 / 0.99613 | 0.961945 / 0.985031 / 0.996775 | 0.950238 / 0.980299 / 0.996491 | 0.962401 / 0.984951 / 0.99681 | 0.992545 / 0.998014 / 0.999461 | 0.105448 / 0.0723897 / 0.196796 |
| M1->M3 seed 1 | source | 1084 | 0.983577 / 0.989613 / 0.997823 | 0.982784 / 0.988445 / 0.996988 | 0.983629 / 0.989779 / 0.997762 | 0.982608 / 0.989104 / 0.996936 | 0.99849 / 0.999028 / 0.999609 | 0.0624116 / 0.056718 / 0.0908443 |
| M1->M3 seed 1 | target | 1085 | 0.925112 / 0.967035 / 0.992561 | 0.935553 / 0.973291 / 0.993868 | 0.925574 / 0.96588 / 0.992252 | 0.937275 / 0.973583 / 0.994048 | 0.992639 / 0.997346 / 0.999421 | 0.115635 / 0.0802895 / 0.245488 |
| M1->M3 seed 2 | source | 1084 | 0.983813 / 0.991099 / 0.998088 | 0.982169 / 0.988913 / 0.99677 | 0.983848 / 0.991021 / 0.99815 | 0.982326 / 0.989328 / 0.99689 | 0.998298 / 0.99879 / 0.99956 | 0.0665373 / 0.0618617 / 0.0962223 |
| M1->M3 seed 2 | target | 1085 | 0.903278 / 0.962565 / 0.993469 | 0.916539 / 0.970315 / 0.994436 | 0.903657 / 0.963985 / 0.992388 | 0.918579 / 0.970505 / 0.994068 | 0.988719 / 0.996419 / 0.999257 | 0.135298 / 0.0962754 / 0.278811 |
| M2->M0 seed 0 | source | 1084 | 0.977954 / 0.987369 / 0.995983 | 0.974367 / 0.986152 / 0.996107 | 0.976146 / 0.987421 / 0.996234 | 0.972957 / 0.985806 / 0.996593 | 0.998601 / 0.999154 / 0.999727 | 0.0522312 / 0.0450831 / 0.0837915 |
| M2->M0 seed 0 | target | 1084 | 0.98516 / 0.989111 / 0.996305 | 0.98846 / 0.991721 / 0.998211 | 0.984743 / 0.989506 / 0.996578 | 0.988388 / 0.99205 / 0.998289 | 0.998477 / 0.998985 / 0.999689 | 0.0606979 / 0.0535626 / 0.101042 |
| M2->M0 seed 1 | source | 1084 | 0.98043 / 0.988232 / 0.996957 | 0.977749 / 0.9867 / 0.996459 | 0.979367 / 0.987692 / 0.997468 | 0.977162 / 0.98599 / 0.996608 | 0.998591 / 0.999047 / 0.999566 | 0.0516513 / 0.0463929 / 0.076271 |
| M2->M0 seed 1 | target | 1084 | 0.986655 / 0.990412 / 0.997073 | 0.988412 / 0.99207 / 0.998178 | 0.985902 / 0.990368 / 0.997913 | 0.987919 / 0.991948 / 0.998321 | 0.998908 / 0.999297 / 0.999703 | 0.0458154 / 0.0395102 / 0.0672492 |
| M2->M0 seed 2 | source | 1084 | 0.971866 / 0.984116 / 0.994637 | 0.969434 / 0.983436 / 0.994346 | 0.970784 / 0.984787 / 0.995068 | 0.96713 / 0.983002 / 0.995082 | 0.998352 / 0.998973 / 0.999568 | 0.0574739 / 0.0506657 / 0.0904151 |
| M2->M0 seed 2 | target | 1084 | 0.984018 / 0.987885 / 0.994612 | 0.986079 / 0.990359 / 0.99664 | 0.984028 / 0.988336 / 0.995156 | 0.985714 / 0.990545 / 0.996708 | 0.998677 / 0.998972 / 0.999559 | 0.0568256 / 0.052647 / 0.0909197 |
| M2->M1 seed 0 | source | 1084 | 0.978232 / 0.987555 / 0.996082 | 0.976612 / 0.98721 / 0.996107 | 0.976144 / 0.987391 / 0.996303 | 0.974449 / 0.986515 / 0.996304 | 0.99933 / 0.999603 / 0.999862 | 0.0356179 / 0.0307135 / 0.05971 |
| M2->M1 seed 0 | target | 1084 | 0.983547 / 0.989557 / 0.996978 | 0.984557 / 0.99043 / 0.99809 | 0.982513 / 0.990149 / 0.997274 | 0.983353 / 0.990651 / 0.998421 | 0.999343 / 0.999548 / 0.999828 | 0.0412042 / 0.0338894 / 0.072994 |
| M2->M1 seed 1 | source | 1084 | 0.980415 / 0.988182 / 0.996961 | 0.978813 / 0.987001 / 0.996909 | 0.97945 / 0.987608 / 0.997444 | 0.977991 / 0.986144 / 0.997294 | 0.999333 / 0.999549 / 0.999836 | 0.0354263 / 0.0320422 / 0.0522459 |
| M2->M1 seed 1 | target | 1084 | 0.986191 / 0.991878 / 0.99763 | 0.986426 / 0.992379 / 0.998235 | 0.985391 / 0.991871 / 0.998221 | 0.98591 / 0.992235 / 0.998464 | 0.999494 / 0.999622 / 0.999831 | 0.0323236 / 0.0299564 / 0.0470579 |
| M2->M1 seed 2 | source | 1084 | 0.972243 / 0.984545 / 0.994731 | 0.970241 / 0.983748 / 0.994754 | 0.970929 / 0.984859 / 0.995082 | 0.968224 / 0.983572 / 0.994881 | 0.999254 / 0.999507 / 0.999818 | 0.0379826 / 0.0343058 / 0.0596156 |
| M2->M1 seed 2 | target | 1084 | 0.980573 / 0.988233 / 0.995967 | 0.98105 / 0.988601 / 0.997466 | 0.980462 / 0.988583 / 0.996311 | 0.980358 / 0.988776 / 0.997533 | 0.99936 / 0.999464 / 0.999809 | 0.038547 / 0.0359841 / 0.0607944 |
| M2->M3 seed 0 | source | 1084 | 0.977931 / 0.987364 / 0.996084 | 0.977411 / 0.98618 / 0.995302 | 0.975874 / 0.987286 / 0.996295 | 0.975896 / 0.985765 / 0.995452 | 0.998661 / 0.999198 / 0.999662 | 0.0590722 / 0.0543267 / 0.0840497 |
| M2->M3 seed 0 | target | 1085 | 0.92985 / 0.971486 / 0.993374 | 0.938372 / 0.975257 / 0.99456 | 0.925243 / 0.969603 / 0.99378 | 0.936217 / 0.973349 / 0.994599 | 0.994233 / 0.998493 / 0.999605 | 0.0919352 / 0.0614805 / 0.166958 |
| M2->M3 seed 1 | source | 1084 | 0.980493 / 0.98815 / 0.997012 | 0.979841 / 0.987834 / 0.996144 | 0.97935 / 0.987669 / 0.997416 | 0.979487 / 0.987706 / 0.996436 | 0.998364 / 0.99891 / 0.999488 | 0.0597237 / 0.0546922 / 0.0866197 |
| M2->M3 seed 1 | target | 1085 | 0.940423 / 0.972885 / 0.993067 | 0.948703 / 0.976916 / 0.994387 | 0.934303 / 0.970692 / 0.992869 | 0.946716 / 0.975535 / 0.994049 | 0.992676 / 0.997819 / 0.99934 | 0.10084 / 0.0704159 / 0.175935 |
| M2->M3 seed 2 | source | 1084 | 0.971817 / 0.984319 / 0.994713 | 0.972756 / 0.984315 / 0.994148 | 0.970553 / 0.984372 / 0.99506 | 0.971852 / 0.984376 / 0.994606 | 0.998451 / 0.99899 / 0.999515 | 0.0581193 / 0.0522561 / 0.0779606 |
| M2->M3 seed 2 | target | 1085 | 0.91577 / 0.964777 / 0.990742 | 0.924465 / 0.969521 / 0.991635 | 0.913853 / 0.96219 / 0.990963 | 0.924566 / 0.96848 / 0.992261 | 0.993861 / 0.997985 / 0.999362 | 0.0992824 / 0.0692286 / 0.193688 |
| M3->M0 seed 0 | source | 1085 | 0.957374 / 0.982052 / 0.995023 | 0.951923 / 0.978999 / 0.994774 | 0.95598 / 0.980978 / 0.995218 | 0.950716 / 0.97955 / 0.994574 | 0.996081 / 0.997667 / 0.999316 | 0.0876819 / 0.0752709 / 0.151722 |
| M3->M0 seed 0 | target | 1084 | 0.985969 / 0.989422 / 0.995046 | 0.993121 / 0.995336 / 0.997858 | 0.981059 / 0.983409 / 0.994146 | 0.992807 / 0.995215 / 0.998139 | 0.990751 / 0.993883 / 0.998576 | 0.206091 / 0.155706 / 0.431138 |
| M3->M0 seed 1 | source | 1085 | 0.958771 / 0.983341 / 0.996194 | 0.953625 / 0.98121 / 0.995743 | 0.958464 / 0.982187 / 0.995435 | 0.953211 / 0.97965 / 0.995031 | 0.997059 / 0.998397 / 0.99964 | 0.0709106 / 0.0632023 / 0.113567 |
| M3->M0 seed 1 | target | 1084 | 0.989088 / 0.992861 / 0.997153 | 0.993852 / 0.99618 / 0.998731 | 0.987657 / 0.992448 / 0.997156 | 0.993712 / 0.996205 / 0.998768 | 0.995818 / 0.998402 / 0.999591 | 0.105786 / 0.0885401 / 0.172025 |
| M3->M0 seed 2 | source | 1085 | 0.918417 / 0.967971 / 0.991563 | 0.90411 / 0.964529 / 0.990699 | 0.917993 / 0.967231 / 0.991693 | 0.904224 / 0.965819 / 0.991143 | 0.991618 / 0.996313 / 0.998741 | 0.119059 / 0.0945556 / 0.200701 |
| M3->M0 seed 2 | target | 1084 | 0.975688 / 0.982104 / 0.991899 | 0.986744 / 0.99276 / 0.997652 | 0.970399 / 0.976214 / 0.990747 | 0.986989 / 0.993111 / 0.997885 | 0.989842 / 0.992996 / 0.997821 | 0.191593 / 0.1635 / 0.342395 |
| M3->M1 seed 0 | source | 1085 | 0.9571 / 0.98246 / 0.994989 | 0.952467 / 0.978611 / 0.995009 | 0.955873 / 0.980826 / 0.995225 | 0.951172 / 0.97909 / 0.994944 | 0.996948 / 0.998171 / 0.999477 | 0.0769479 / 0.0652328 / 0.134317 |
| M3->M1 seed 0 | target | 1084 | 0.985266 / 0.989337 / 0.99557 | 0.990335 / 0.994596 / 0.998343 | 0.980275 / 0.984893 / 0.994491 | 0.989501 / 0.994331 / 0.998257 | 0.991304 / 0.995115 / 0.999164 | 0.196213 / 0.130192 / 0.419798 |
| M3->M1 seed 1 | source | 1085 | 0.958985 / 0.983037 / 0.996238 | 0.953608 / 0.981237 / 0.996356 | 0.958285 / 0.982129 / 0.99546 | 0.953782 / 0.97978 / 0.995643 | 0.997623 / 0.99876 / 0.999738 | 0.0637903 / 0.0551934 / 0.0993455 |
| M3->M1 seed 1 | target | 1084 | 0.987636 / 0.992563 / 0.997522 | 0.991432 / 0.995377 / 0.998668 | 0.986071 / 0.991638 / 0.997164 | 0.991169 / 0.994893 / 0.998564 | 0.996307 / 0.998832 / 0.999747 | 0.0894979 / 0.0671141 / 0.152528 |
| M3->M1 seed 2 | source | 1085 | 0.918582 / 0.967861 / 0.991637 | 0.906319 / 0.9655 / 0.991359 | 0.918204 / 0.966644 / 0.99168 | 0.907048 / 0.966135 / 0.991225 | 0.99285 / 0.997253 / 0.999101 | 0.107 / 0.0813767 / 0.189242 |
| M3->M1 seed 2 | target | 1084 | 0.971224 / 0.979935 / 0.991321 | 0.981522 / 0.990695 / 0.997342 | 0.966532 / 0.975316 / 0.991347 | 0.980116 / 0.990046 / 0.997213 | 0.991419 / 0.993773 / 0.998716 | 0.176216 / 0.155686 / 0.318488 |
| M3->M2 seed 0 | source | 1085 | 0.957376 / 0.982288 / 0.995032 | 0.953672 / 0.979987 / 0.994807 | 0.956107 / 0.981508 / 0.995221 | 0.951959 / 0.979784 / 0.994758 | 0.997739 / 0.99876 / 0.999622 | 0.0654838 / 0.0531475 / 0.115046 |
| M3->M2 seed 0 | target | 1084 | 0.983046 / 0.98941 / 0.996017 | 0.985893 / 0.992417 / 0.997211 | 0.980269 / 0.986604 / 0.995515 | 0.984566 / 0.99155 / 0.997237 | 0.996793 / 0.998625 / 0.999551 | 0.0949805 / 0.0624092 / 0.209834 |
| M3->M2 seed 1 | source | 1085 | 0.958843 / 0.983114 / 0.996117 | 0.954594 / 0.981646 / 0.996408 | 0.958294 / 0.982286 / 0.995553 | 0.954615 / 0.980701 / 0.995828 | 0.998351 / 0.999126 / 0.999799 | 0.0558331 / 0.0478201 / 0.0859884 |
| M3->M2 seed 1 | target | 1084 | 0.985087 / 0.992377 / 0.997538 | 0.986114 / 0.99372 / 0.998138 | 0.984469 / 0.991489 / 0.997329 | 0.985967 / 0.993094 / 0.998047 | 0.998994 / 0.999397 / 0.999823 | 0.0557327 / 0.0499722 / 0.0876151 |
| M3->M2 seed 2 | source | 1085 | 0.918424 / 0.968289 / 0.991695 | 0.906108 / 0.968663 / 0.992131 | 0.918058 / 0.967263 / 0.991771 | 0.908323 / 0.967606 / 0.991849 | 0.994945 / 0.998058 / 0.999426 | 0.0911714 / 0.0687412 / 0.160435 |
| M3->M2 seed 2 | target | 1084 | 0.969149 / 0.980681 / 0.992905 | 0.973514 / 0.986332 / 0.995882 | 0.966036 / 0.979168 / 0.992708 | 0.972331 / 0.98596 / 0.995356 | 0.995834 / 0.997514 / 0.99938 | 0.112758 / 0.0868655 / 0.227092 |


| Unit | Model | Weight L2 | Source constant bias | Absolute relation margin |
| --- | --- | --- | --- | --- |
| M0->M1 seed 0 | B_2 | 1.27574 | -0.024393 | 0.493756 / 0.362056 / 1.08609 |
| M0->M1 seed 0 | C_2 | 1.27496 | -0.0241942 | 0.504327 / 0.370144 / 1.10893 |
| M0->M1 seed 0 | B_no_edge | 1.3365 | -0.0347926 | 0.574914 / 0.417535 / 1.26995 |
| M0->M1 seed 0 | C_no_edge | 1.35673 | -0.0335905 | 0.586157 / 0.408439 / 1.27087 |
| M0->M1 seed 1 | B_2 | 1.15139 | 0.0196141 | 0.563577 / 0.438008 / 1.27155 |
| M0->M1 seed 1 | C_2 | 1.1719 | 0.0166745 | 0.588094 / 0.455234 / 1.36823 |
| M0->M1 seed 1 | B_no_edge | 1.20459 | 0.0184206 | 0.608592 / 0.492199 / 1.38756 |
| M0->M1 seed 1 | C_no_edge | 1.2157 | 0.0160625 | 0.617807 / 0.485929 / 1.43624 |
| M0->M1 seed 2 | B_2 | 1.24463 | -0.0402192 | 0.633502 / 0.444211 / 1.42693 |
| M0->M1 seed 2 | C_2 | 1.23246 | -0.0432755 | 0.661355 / 0.467409 / 1.46782 |
| M0->M1 seed 2 | B_no_edge | 1.29798 | -0.0476593 | 0.700425 / 0.479498 / 1.52112 |
| M0->M1 seed 2 | C_no_edge | 1.29306 | -0.0548995 | 0.71125 / 0.490457 / 1.61989 |
| M0->M2 seed 0 | B_2 | 1.28615 | -0.0232624 | 0.5306 / 0.430557 / 1.05647 |
| M0->M2 seed 0 | C_2 | 1.29531 | -0.0168469 | 0.546078 / 0.441904 / 1.09366 |
| M0->M2 seed 0 | B_no_edge | 1.35502 | -0.0326078 | 0.613692 / 0.495493 / 1.23233 |
| M0->M2 seed 0 | C_no_edge | 1.38503 | -0.0253024 | 0.623519 / 0.504892 / 1.22815 |
| M0->M2 seed 1 | B_2 | 1.11256 | 0.0153109 | 0.634533 / 0.497782 / 1.35011 |
| M0->M2 seed 1 | C_2 | 1.13351 | 0.0154566 | 0.66017 / 0.514018 / 1.42758 |
| M0->M2 seed 1 | B_no_edge | 1.16588 | 0.014451 | 0.689667 / 0.547267 / 1.47781 |
| M0->M2 seed 1 | C_no_edge | 1.18626 | 0.0111369 | 0.724039 / 0.562326 / 1.57676 |
| M0->M2 seed 2 | B_2 | 1.25456 | -0.0370086 | 0.671452 / 0.493945 / 1.56259 |
| M0->M2 seed 2 | C_2 | 1.25821 | -0.0363057 | 0.709441 / 0.516189 / 1.66903 |
| M0->M2 seed 2 | B_no_edge | 1.30884 | -0.0451953 | 0.737472 / 0.551641 / 1.69256 |
| M0->M2 seed 2 | C_no_edge | 1.30329 | -0.0508131 | 0.763093 / 0.558046 / 1.72523 |
| M0->M3 seed 0 | B_2 | 1.29057 | -0.0233468 | 0.692336 / 0.573226 / 1.45251 |
| M0->M3 seed 0 | C_2 | 1.32313 | -0.0188602 | 0.73798 / 0.598086 / 1.57989 |
| M0->M3 seed 0 | B_no_edge | 1.36484 | -0.0331824 | 0.807205 / 0.665512 / 1.67612 |
| M0->M3 seed 0 | C_no_edge | 1.39814 | -0.0212624 | 0.829036 / 0.711154 / 1.70846 |
| M0->M3 seed 1 | B_2 | 1.13609 | 0.0179257 | 0.874922 / 0.669318 / 1.93911 |
| M0->M3 seed 1 | C_2 | 1.14247 | 0.0170955 | 0.915176 / 0.668799 / 2.03824 |
| M0->M3 seed 1 | B_no_edge | 1.19239 | 0.0186959 | 0.901491 / 0.712912 / 1.93791 |
| M0->M3 seed 1 | C_no_edge | 1.2084 | 0.0134086 | 0.976198 / 0.71301 / 2.18177 |
| M0->M3 seed 2 | B_2 | 1.26664 | -0.03822 | 0.829503 / 0.60766 / 1.82448 |
| M0->M3 seed 2 | C_2 | 1.26731 | -0.038943 | 0.866994 / 0.650947 / 1.93466 |
| M0->M3 seed 2 | B_no_edge | 1.31552 | -0.0471326 | 0.880231 / 0.655806 / 1.87171 |
| M0->M3 seed 2 | C_no_edge | 1.31454 | -0.0502694 | 0.922936 / 0.701482 / 2.05354 |
| M1->M0 seed 0 | B_2 | 1.56261 | -0.176216 | 0.557104 / 0.476758 / 1.09276 |
| M1->M0 seed 0 | C_2 | 1.57111 | -0.175816 | 0.55349 / 0.488807 / 1.08829 |
| M1->M0 seed 0 | B_no_edge | 1.63261 | -0.18389 | 0.600421 / 0.524221 / 1.15294 |
| M1->M0 seed 0 | C_no_edge | 1.6356 | -0.192481 | 0.59321 / 0.518157 / 1.16438 |
| M1->M0 seed 1 | B_2 | 1.24198 | -0.216217 | 0.521353 / 0.457364 / 1.0501 |
| M1->M0 seed 1 | C_2 | 1.2486 | -0.209116 | 0.518491 / 0.454988 / 1.01624 |
| M1->M0 seed 1 | B_no_edge | 1.28071 | -0.235622 | 0.549845 / 0.491025 / 1.07883 |
| M1->M0 seed 1 | C_no_edge | 1.28001 | -0.230219 | 0.545538 / 0.480579 / 1.08399 |
| M1->M0 seed 2 | B_2 | 1.36162 | -0.144596 | 0.585114 / 0.537191 / 1.12454 |
| M1->M0 seed 2 | C_2 | 1.35005 | -0.143928 | 0.568146 / 0.51666 / 1.1011 |
| M1->M0 seed 2 | B_no_edge | 1.45342 | -0.162091 | 0.632157 / 0.565382 / 1.19579 |
| M1->M0 seed 2 | C_no_edge | 1.4336 | -0.159332 | 0.614534 / 0.545907 / 1.19627 |
| M1->M2 seed 0 | B_2 | 1.57258 | -0.179093 | 0.784551 / 0.621546 / 1.72642 |
| M1->M2 seed 0 | C_2 | 1.57008 | -0.18148 | 0.782337 / 0.639109 / 1.68059 |
| M1->M2 seed 0 | B_no_edge | 1.64616 | -0.187251 | 0.838221 / 0.661391 / 1.87229 |
| M1->M2 seed 0 | C_no_edge | 1.64879 | -0.18152 | 0.84893 / 0.666371 / 1.85861 |
| M1->M2 seed 1 | B_2 | 1.26238 | -0.21877 | 0.722677 / 0.586302 / 1.52359 |
| M1->M2 seed 1 | C_2 | 1.27522 | -0.209522 | 0.728647 / 0.609508 / 1.52048 |
| M1->M2 seed 1 | B_no_edge | 1.30493 | -0.23633 | 0.799336 / 0.642992 / 1.65882 |
| M1->M2 seed 1 | C_no_edge | 1.32159 | -0.236003 | 0.816573 / 0.674843 / 1.70787 |
| M1->M2 seed 2 | B_2 | 1.36262 | -0.149122 | 0.752278 / 0.598453 / 1.5407 |
| M1->M2 seed 2 | C_2 | 1.3834 | -0.154627 | 0.777785 / 0.596829 / 1.58491 |
| M1->M2 seed 2 | B_no_edge | 1.44515 | -0.167007 | 0.82457 / 0.662615 / 1.71069 |
| M1->M2 seed 2 | C_no_edge | 1.45175 | -0.172121 | 0.83456 / 0.650801 / 1.719 |
| M1->M3 seed 0 | B_2 | 1.56423 | -0.171622 | 0.928402 / 0.713544 / 1.98176 |
| M1->M3 seed 0 | C_2 | 1.55679 | -0.165628 | 0.914997 / 0.691422 / 1.98877 |
| M1->M3 seed 0 | B_no_edge | 1.63331 | -0.179008 | 0.973783 / 0.770728 / 2.09995 |
| M1->M3 seed 0 | C_no_edge | 1.63123 | -0.16966 | 0.98664 / 0.768733 / 2.21593 |
| M1->M3 seed 1 | B_2 | 1.27938 | -0.222583 | 0.850601 / 0.653775 / 1.91373 |
| M1->M3 seed 1 | C_2 | 1.31051 | -0.219597 | 0.915243 / 0.673033 / 2.07679 |
| M1->M3 seed 1 | B_no_edge | 1.32015 | -0.239052 | 0.933553 / 0.711548 / 2.1051 |
| M1->M3 seed 1 | C_no_edge | 1.35739 | -0.23221 | 0.986203 / 0.712603 / 2.24159 |
| M1->M3 seed 2 | B_2 | 1.37634 | -0.14595 | 0.935705 / 0.732009 / 2.0643 |
| M1->M3 seed 2 | C_2 | 1.39634 | -0.142691 | 0.985785 / 0.747331 / 2.16527 |
| M1->M3 seed 2 | B_no_edge | 1.46482 | -0.166979 | 0.99955 / 0.788048 / 2.19397 |
| M1->M3 seed 2 | C_no_edge | 1.47207 | -0.168349 | 1.04268 / 0.781674 / 2.28976 |
| M2->M0 seed 0 | B_2 | 1.15112 | -0.101197 | 0.5058 / 0.421 / 1.0084 |
| M2->M0 seed 0 | C_2 | 1.15339 | -0.0956463 | 0.566154 / 0.466126 / 1.13579 |
| M2->M0 seed 0 | B_no_edge | 1.20745 | -0.108235 | 0.54013 / 0.462805 / 1.06801 |
| M2->M0 seed 0 | C_no_edge | 1.21678 | -0.0992335 | 0.600078 / 0.506324 / 1.18828 |
| M2->M0 seed 1 | B_2 | 1.18748 | -0.130252 | 0.642161 / 0.586886 / 1.18943 |
| M2->M0 seed 1 | C_2 | 1.17221 | -0.120413 | 0.640977 / 0.595107 / 1.21197 |
| M2->M0 seed 1 | B_no_edge | 1.25369 | -0.126598 | 0.650972 / 0.603112 / 1.22056 |
| M2->M0 seed 1 | C_no_edge | 1.23208 | -0.121011 | 0.674421 / 0.627527 / 1.26763 |
| M2->M0 seed 2 | B_2 | 1.46543 | -0.128506 | 0.541282 / 0.44826 / 1.13955 |
| M2->M0 seed 2 | C_2 | 1.48067 | -0.124946 | 0.548373 / 0.45216 / 1.14248 |
| M2->M0 seed 2 | B_no_edge | 1.52735 | -0.136442 | 0.547481 / 0.473784 / 1.14025 |
| M2->M0 seed 2 | C_no_edge | 1.57789 | -0.126713 | 0.56504 / 0.461485 / 1.18001 |
| M2->M1 seed 0 | B_2 | 1.18842 | -0.10578 | 0.500219 / 0.432791 / 1.01075 |
| M2->M1 seed 0 | C_2 | 1.18922 | -0.104793 | 0.528569 / 0.456381 / 1.07238 |
| M2->M1 seed 0 | B_no_edge | 1.2459 | -0.109562 | 0.535607 / 0.455011 / 1.07415 |
| M2->M1 seed 0 | C_no_edge | 1.25139 | -0.106435 | 0.560275 / 0.477494 / 1.13794 |
| M2->M1 seed 1 | B_2 | 1.22637 | -0.137652 | 0.689773 / 0.627928 / 1.30766 |
| M2->M1 seed 1 | C_2 | 1.22444 | -0.133685 | 0.698995 / 0.648485 / 1.30856 |
| M2->M1 seed 1 | B_no_edge | 1.29031 | -0.134172 | 0.715517 / 0.669381 / 1.31027 |
| M2->M1 seed 1 | C_no_edge | 1.27681 | -0.136379 | 0.731096 / 0.683437 / 1.33693 |
| M2->M1 seed 2 | B_2 | 1.42722 | -0.128984 | 0.5392 / 0.440267 / 1.15467 |
| M2->M1 seed 2 | C_2 | 1.45132 | -0.129184 | 0.549085 / 0.453332 / 1.17726 |
| M2->M1 seed 2 | B_no_edge | 1.49665 | -0.133817 | 0.553357 / 0.446738 / 1.19558 |
| M2->M1 seed 2 | C_no_edge | 1.51119 | -0.132182 | 0.564407 / 0.458681 / 1.197 |
| M2->M3 seed 0 | B_2 | 1.20238 | -0.10426 | 0.690861 / 0.580715 / 1.38967 |
| M2->M3 seed 0 | C_2 | 1.19986 | -0.104785 | 0.699124 / 0.593171 / 1.41861 |
| M2->M3 seed 0 | B_no_edge | 1.27187 | -0.110559 | 0.751176 / 0.616222 / 1.51938 |
| M2->M3 seed 0 | C_no_edge | 1.25925 | -0.111618 | 0.743375 / 0.630577 / 1.53432 |
| M2->M3 seed 1 | B_2 | 1.19036 | -0.134466 | 0.708719 / 0.547419 / 1.53796 |
| M2->M3 seed 1 | C_2 | 1.19001 | -0.134879 | 0.739114 / 0.555299 / 1.65626 |
| M2->M3 seed 1 | B_no_edge | 1.25502 | -0.132623 | 0.752059 / 0.572712 / 1.67844 |
| M2->M3 seed 1 | C_no_edge | 1.25666 | -0.130212 | 0.754155 / 0.557076 / 1.75743 |
| M2->M3 seed 2 | B_2 | 1.45843 | -0.129728 | 0.824507 / 0.641117 / 1.7231 |
| M2->M3 seed 2 | C_2 | 1.44951 | -0.13151 | 0.821068 / 0.664808 / 1.71434 |
| M2->M3 seed 2 | B_no_edge | 1.52218 | -0.135779 | 0.847416 / 0.689739 / 1.75874 |
| M2->M3 seed 2 | C_no_edge | 1.52912 | -0.131812 | 0.856615 / 0.700961 / 1.80117 |
| M3->M0 seed 0 | B_2 | 1.68659 | -0.039213 | 0.519547 / 0.435298 / 1.09747 |
| M3->M0 seed 0 | C_2 | 1.68728 | -0.060026 | 0.66979 / 0.557228 / 1.4013 |
| M3->M0 seed 0 | B_no_edge | 1.73483 | -0.0478969 | 0.521719 / 0.435077 / 1.10379 |
| M3->M0 seed 0 | C_no_edge | 1.74857 | -0.065 | 0.666271 / 0.551274 / 1.36737 |
| M3->M0 seed 1 | B_2 | 1.52441 | -0.0414809 | 0.499545 / 0.437532 / 0.978453 |
| M3->M0 seed 1 | C_2 | 1.52535 | -0.0356449 | 0.550686 / 0.476496 / 1.09992 |
| M3->M0 seed 1 | B_no_edge | 1.56763 | -0.0424425 | 0.503519 / 0.425594 / 1.05164 |
| M3->M0 seed 1 | C_no_edge | 1.58602 | -0.0295521 | 0.562584 / 0.468149 / 1.1395 |
| M3->M0 seed 2 | B_2 | 1.48076 | -0.10723 | 0.502859 / 0.407503 / 1.01952 |
| M3->M0 seed 2 | C_2 | 1.50707 | -0.10079 | 0.572399 / 0.482419 / 1.16513 |
| M3->M0 seed 2 | B_no_edge | 1.5564 | -0.122626 | 0.592522 / 0.487323 / 1.2468 |
| M3->M0 seed 2 | C_no_edge | 1.59518 | -0.106103 | 0.646089 / 0.562549 / 1.32285 |
| M3->M1 seed 0 | B_2 | 1.63865 | -0.0453319 | 0.605551 / 0.517891 / 1.24054 |
| M3->M1 seed 0 | C_2 | 1.65105 | -0.0633803 | 0.702522 / 0.580964 / 1.4677 |
| M3->M1 seed 0 | B_no_edge | 1.68676 | -0.0486791 | 0.601006 / 0.501657 / 1.23567 |
| M3->M1 seed 0 | C_no_edge | 1.71072 | -0.070091 | 0.707067 / 0.57327 / 1.48359 |
| M3->M1 seed 1 | B_2 | 1.52188 | -0.0395373 | 0.540775 / 0.445555 / 1.09794 |
| M3->M1 seed 1 | C_2 | 1.52089 | -0.0479216 | 0.572366 / 0.488574 / 1.13768 |
| M3->M1 seed 1 | B_no_edge | 1.5704 | -0.040359 | 0.553341 / 0.461739 / 1.12904 |
| M3->M1 seed 1 | C_no_edge | 1.58123 | -0.0430956 | 0.598089 / 0.516162 / 1.23426 |
| M3->M1 seed 2 | B_2 | 1.51096 | -0.106677 | 0.621955 / 0.527038 / 1.28813 |
| M3->M1 seed 2 | C_2 | 1.52814 | -0.102166 | 0.723713 / 0.611262 / 1.46562 |
| M3->M1 seed 2 | B_no_edge | 1.58954 | -0.122306 | 0.739372 / 0.631941 / 1.50365 |
| M3->M1 seed 2 | C_no_edge | 1.6234 | -0.115178 | 0.77796 / 0.66022 / 1.59256 |
| M3->M2 seed 0 | B_2 | 1.62773 | -0.0393325 | 0.689406 / 0.609319 / 1.38051 |
| M3->M2 seed 0 | C_2 | 1.63691 | -0.0628209 | 0.744111 / 0.65675 / 1.49052 |
| M3->M2 seed 0 | B_no_edge | 1.68282 | -0.0434815 | 0.682159 / 0.580263 / 1.36203 |
| M3->M2 seed 0 | C_no_edge | 1.70298 | -0.0572588 | 0.740267 / 0.652104 / 1.45875 |
| M3->M2 seed 1 | B_2 | 1.51991 | -0.0363881 | 0.667436 / 0.54391 / 1.35077 |
| M3->M2 seed 1 | C_2 | 1.52195 | -0.0525537 | 0.694031 / 0.574435 / 1.37903 |
| M3->M2 seed 1 | B_no_edge | 1.56875 | -0.0407206 | 0.697876 / 0.562958 / 1.38277 |
| M3->M2 seed 1 | C_no_edge | 1.57625 | -0.0443688 | 0.718134 / 0.588805 / 1.42305 |
| M3->M2 seed 2 | B_2 | 1.47717 | -0.111799 | 0.705153 / 0.621577 / 1.37717 |
| M3->M2 seed 2 | C_2 | 1.48935 | -0.105826 | 0.749627 / 0.649937 / 1.51469 |
| M3->M2 seed 2 | B_no_edge | 1.56181 | -0.12148 | 0.785997 / 0.653099 / 1.56674 |
| M3->M2 seed 2 | C_no_edge | 1.58054 | -0.118497 | 0.811061 / 0.68365 / 1.6371 |


| Unit | B_2/C_2 weight cosine | No-edge B/C weight cosine | B_2/C_2 absolute margin change | No-edge B/C absolute margin change |
| --- | --- | --- | --- | --- |
| M0->M1 seed 0 | 0.998285 | 0.998433 | 0.0513307 / 0.0325385 / 0.116095 | 0.0514719 / 0.0387383 / 0.109804 |
| M0->M1 seed 1 | 0.998119 | 0.998661 | 0.0533159 / 0.0367174 / 0.128408 | 0.0446625 / 0.031337 / 0.100576 |
| M0->M1 seed 2 | 0.998321 | 0.998575 | 0.0800676 / 0.052236 / 0.197747 | 0.0680146 / 0.0481828 / 0.154682 |
| M0->M2 seed 0 | 0.996244 | 0.99739 | 0.0749203 / 0.0566731 / 0.159421 | 0.0840782 / 0.0617789 / 0.182757 |
| M0->M2 seed 1 | 0.996852 | 0.997837 | 0.0814834 / 0.0552937 / 0.185127 | 0.0809666 / 0.0575284 / 0.187831 |
| M0->M2 seed 2 | 0.996471 | 0.99665 | 0.11403 / 0.0858189 / 0.267261 | 0.103148 / 0.0691067 / 0.238563 |
| M0->M3 seed 0 | 0.994826 | 0.995713 | 0.171407 / 0.105255 / 0.410364 | 0.1758 / 0.106422 / 0.424864 |
| M0->M3 seed 1 | 0.995779 | 0.996164 | 0.223211 / 0.134549 / 0.563865 | 0.23531 / 0.137504 / 0.582897 |
| M0->M3 seed 2 | 0.996127 | 0.995718 | 0.28455 / 0.155317 / 0.682304 | 0.250941 / 0.145796 / 0.600927 |
| M1->M0 seed 0 | 0.998597 | 0.998714 | 0.0507849 / 0.0370936 / 0.105933 | 0.0551683 / 0.0470098 / 0.11082 |
| M1->M0 seed 1 | 0.998594 | 0.998807 | 0.0518747 / 0.0398262 / 0.109457 | 0.0436373 / 0.0315952 / 0.0947534 |
| M1->M0 seed 2 | 0.998073 | 0.997763 | 0.0590516 / 0.0397273 / 0.125157 | 0.0684043 / 0.0419031 / 0.147786 |
| M1->M2 seed 0 | 0.999249 | 0.999617 | 0.0518254 / 0.035917 / 0.112482 | 0.051658 / 0.0342891 / 0.120322 |
| M1->M2 seed 1 | 0.998631 | 0.998641 | 0.0621678 / 0.0413261 / 0.136578 | 0.0542918 / 0.0353626 / 0.120088 |
| M1->M2 seed 2 | 0.99894 | 0.998687 | 0.0650738 / 0.0458601 / 0.149754 | 0.0564398 / 0.0403688 / 0.127341 |
| M1->M3 seed 0 | 0.998131 | 0.998871 | 0.151051 / 0.0872096 / 0.345249 | 0.142019 / 0.0815 / 0.332808 |
| M1->M3 seed 1 | 0.9969 | 0.996618 | 0.159814 / 0.102463 / 0.356744 | 0.154212 / 0.0942599 / 0.326767 |
| M1->M3 seed 2 | 0.997067 | 0.997402 | 0.159686 / 0.0860169 / 0.394361 | 0.160055 / 0.0972921 / 0.376221 |
| M2->M0 seed 0 | 0.996995 | 0.997949 | 0.0961616 / 0.0785668 / 0.206716 | 0.0973425 / 0.0755326 / 0.214571 |
| M2->M0 seed 1 | 0.997828 | 0.996181 | 0.071392 / 0.0566127 / 0.150234 | 0.0692913 / 0.0436183 / 0.165191 |
| M2->M0 seed 2 | 0.99808 | 0.997594 | 0.0627738 / 0.048677 / 0.13477 | 0.0686362 / 0.0573961 / 0.146039 |
| M2->M1 seed 0 | 0.998486 | 0.998567 | 0.0609359 / 0.0439917 / 0.140677 | 0.0546896 / 0.0412496 / 0.126374 |
| M2->M1 seed 1 | 0.998346 | 0.998768 | 0.0450324 / 0.0378709 / 0.0912137 | 0.0467686 / 0.0318528 / 0.102747 |
| M2->M1 seed 2 | 0.998444 | 0.999228 | 0.0491375 / 0.0379593 / 0.110453 | 0.0426067 / 0.0339802 / 0.0909554 |
| M2->M3 seed 0 | 0.996581 | 0.996869 | 0.0861216 / 0.0551873 / 0.185352 | 0.0980388 / 0.0615785 / 0.21543 |
| M2->M3 seed 1 | 0.996379 | 0.997543 | 0.146604 / 0.0862988 / 0.30744 | 0.125155 / 0.0788445 / 0.245418 |
| M2->M3 seed 2 | 0.99781 | 0.997777 | 0.124672 / 0.0744511 / 0.276243 | 0.118945 / 0.0680009 / 0.257428 |
| M3->M0 seed 0 | 0.996105 | 0.996083 | 0.217853 / 0.166466 / 0.459572 | 0.217047 / 0.162751 / 0.482556 |
| M3->M0 seed 1 | 0.994543 | 0.99599 | 0.13679 / 0.102227 / 0.298054 | 0.14854 / 0.123362 / 0.318906 |
| M3->M0 seed 2 | 0.993051 | 0.992648 | 0.142935 / 0.127417 / 0.27934 | 0.149536 / 0.122986 / 0.306577 |
| M3->M1 seed 0 | 0.997275 | 0.997103 | 0.194859 / 0.144827 / 0.444726 | 0.193864 / 0.143959 / 0.448482 |
| M3->M1 seed 1 | 0.997216 | 0.997167 | 0.098816 / 0.0776758 / 0.214038 | 0.116155 / 0.0831308 / 0.283036 |
| M3->M1 seed 2 | 0.992167 | 0.99273 | 0.171842 / 0.136311 / 0.386835 | 0.134745 / 0.105592 / 0.288454 |
| M3->M2 seed 0 | 0.997915 | 0.997858 | 0.109403 / 0.0673687 / 0.282914 | 0.108339 / 0.0607162 / 0.279844 |
| M3->M2 seed 1 | 0.99811 | 0.998374 | 0.067851 / 0.0511001 / 0.1471 | 0.0711357 / 0.0488514 / 0.157629 |
| M3->M2 seed 2 | 0.993591 | 0.994865 | 0.114805 / 0.0862 / 0.251063 | 0.106967 / 0.0849963 / 0.241906 |

## Same-target conditional MSE

The same target graphs with at least one incident node enter every model's MSE. The table cells show mean / median / P90.

| Unit | Target graphs | A_mu | B_2 | C_2 | B_no_edge | C_no_edge | C_2 − B_2 | C_no_edge − B_no_edge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0->M1 seed 0 | 1084 | 1.12495 / 1.12684 / 1.33595 | 0.196974 / 0.152524 / 0.405597 | 0.179486 / 0.137629 / 0.358464 | 0.19033 / 0.145798 / 0.39483 | 0.171621 / 0.130721 / 0.353692 | -0.0174877 / -0.00850024 / 0.0115803 | -0.0187087 / -0.0117854 / 0.0101575 |
| M0->M1 seed 1 | 1084 | 0.627035 / 0.626089 / 0.884091 | 0.176904 / 0.138407 / 0.356555 | 0.158216 / 0.124511 / 0.308991 | 0.174827 / 0.13525 / 0.367441 | 0.155728 / 0.118064 / 0.313436 | -0.0186873 / -0.0108965 / 0.00983277 | -0.019099 / -0.0110812 / 0.00739533 |
| M0->M1 seed 2 | 1084 | 0.9594 / 0.959747 / 1.22197 | 0.205753 / 0.165812 / 0.412973 | 0.181015 / 0.140831 / 0.358411 | 0.198465 / 0.150994 / 0.418375 | 0.178 / 0.134267 / 0.366311 | -0.0247382 / -0.0155984 / 0.00980334 | -0.0204649 / -0.0133368 / 0.0101642 |
| M0->M2 seed 0 | 1084 | 1.13745 / 1.15271 / 1.40151 | 0.258663 / 0.193542 / 0.503682 | 0.218635 / 0.157937 / 0.416267 | 0.252419 / 0.185064 / 0.492112 | 0.214029 / 0.150227 / 0.413845 | -0.0400278 / -0.0279553 / 0.00839579 | -0.0383898 / -0.0250432 / 0.00773258 |
| M0->M2 seed 1 | 1084 | 0.6837 / 0.660849 / 0.97068 | 0.22731 / 0.181205 / 0.426076 | 0.189829 / 0.143958 / 0.350905 | 0.225679 / 0.18051 / 0.435454 | 0.189395 / 0.14573 / 0.354892 | -0.037481 / -0.0281627 / 0.00753146 | -0.0362833 / -0.0245121 / 0.00698204 |
| M0->M2 seed 2 | 1084 | 1.00398 / 1.00086 / 1.31063 | 0.267607 / 0.202492 / 0.536531 | 0.222751 / 0.163446 / 0.43833 | 0.259726 / 0.190484 / 0.551148 | 0.219111 / 0.156598 / 0.449333 | -0.0448557 / -0.0363745 / 0.01038 | -0.0406148 / -0.0276473 / 0.00915558 |
| M0->M3 seed 0 | 1085 | 1.20205 / 1.18558 / 1.57313 | 0.488564 / 0.37615 / 1.0476 | 0.367749 / 0.281774 / 0.7816 | 0.488059 / 0.372721 / 1.06108 | 0.364777 / 0.275237 / 0.773393 | -0.120815 / -0.0840661 / 0.00301703 | -0.123282 / -0.0807516 / 0.000668143 |
| M0->M3 seed 1 | 1085 | 0.866567 / 0.797249 / 1.31471 | 0.436177 / 0.340223 / 0.936932 | 0.328982 / 0.253562 / 0.704489 | 0.439085 / 0.335019 / 0.957056 | 0.327873 / 0.247775 / 0.715201 | -0.107195 / -0.0692798 / 0.0028158 | -0.111212 / -0.0682964 / 0.0014947 |
| M0->M3 seed 2 | 1085 | 1.10849 / 1.09592 / 1.55552 | 0.497967 / 0.371298 / 1.05747 | 0.361329 / 0.283815 / 0.74776 | 0.491565 / 0.360396 / 1.05103 | 0.358792 / 0.280306 / 0.760041 | -0.136638 / -0.0894145 / 0.00218132 | -0.132773 / -0.0798535 / 0.00210636 |
| M1->M0 seed 0 | 1084 | 1.16674 / 1.18121 / 1.36955 | 0.189121 / 0.158293 / 0.326822 | 0.163891 / 0.133387 / 0.28342 | 0.187306 / 0.157304 / 0.314985 | 0.159927 / 0.130474 / 0.283528 | -0.0252296 / -0.0170541 / 0.00553295 | -0.0273787 / -0.0182773 / 0.00394496 |
| M1->M0 seed 1 | 1084 | 1.00912 / 1.02292 / 1.28128 | 0.203133 / 0.170197 / 0.338338 | 0.179326 / 0.150904 / 0.312337 | 0.196884 / 0.164979 / 0.333703 | 0.173045 / 0.142042 / 0.312563 | -0.0238071 / -0.0169539 / 0.00684933 | -0.0238392 / -0.0146045 / 0.00581983 |
| M1->M0 seed 2 | 1084 | 1.58889 / 1.56692 / 1.90737 | 0.222496 / 0.189773 / 0.355367 | 0.196636 / 0.166431 / 0.31891 | 0.226636 / 0.193598 / 0.379155 | 0.196516 / 0.165925 / 0.329252 | -0.0258605 / -0.0152424 / 0.00750124 | -0.0301191 / -0.0178122 / 0.00611652 |
| M1->M2 seed 0 | 1084 | 1.26835 / 1.2519 / 1.5176 | 0.215855 / 0.166522 / 0.411638 | 0.200733 / 0.156254 / 0.373009 | 0.219669 / 0.17478 / 0.419742 | 0.202727 / 0.159923 / 0.383636 | -0.015122 / -0.00849353 / 0.005696 | -0.0169419 / -0.0104067 / 0.00476375 |
| M1->M2 seed 1 | 1084 | 1.01845 / 1.00145 / 1.31081 | 0.234115 / 0.182692 / 0.439762 | 0.216042 / 0.169099 / 0.398583 | 0.229836 / 0.176839 / 0.4375 | 0.210459 / 0.160232 / 0.406348 | -0.0180722 / -0.0104185 / 0.00823435 | -0.0193777 / -0.0115364 / 0.00564209 |
| M1->M2 seed 2 | 1084 | 1.55424 / 1.55893 / 1.94026 | 0.248717 / 0.20068 / 0.476917 | 0.232519 / 0.186848 / 0.43836 | 0.251235 / 0.199343 / 0.484697 | 0.233307 / 0.184854 / 0.43574 | -0.0161982 / -0.00865838 / 0.00820673 | -0.0179282 / -0.0109968 / 0.00631345 |
| M1->M3 seed 0 | 1085 | 1.28454 / 1.25965 / 1.63842 | 0.390855 / 0.305502 / 0.791852 | 0.313222 / 0.256459 / 0.621631 | 0.401628 / 0.318494 / 0.80563 | 0.317791 / 0.262451 / 0.62228 | -0.0776332 / -0.0513936 / 0.00478678 | -0.0838367 / -0.055011 / 0.00301732 |
| M1->M3 seed 1 | 1085 | 1.12934 / 1.1081 / 1.52712 | 0.423159 / 0.332182 / 0.845367 | 0.344725 / 0.275533 / 0.678873 | 0.42756 / 0.327046 / 0.878699 | 0.338629 / 0.268455 / 0.673696 | -0.078434 / -0.0482032 / 0.0043464 | -0.0889307 / -0.0519574 / 0.006007 |
| M1->M3 seed 2 | 1085 | 1.53977 / 1.54191 / 2.04696 | 0.4581 / 0.350957 / 0.925963 | 0.362972 / 0.277378 / 0.732562 | 0.471109 / 0.364701 / 0.951811 | 0.370474 / 0.291498 / 0.726554 | -0.0951279 / -0.052748 / 0.00394031 | -0.100634 / -0.0616783 / 0.00298932 |
| M2->M0 seed 0 | 1084 | 1.4967 / 1.43464 / 1.89484 | 0.214581 / 0.189348 / 0.330285 | 0.178085 / 0.156966 / 0.293964 | 0.211161 / 0.184293 / 0.335746 | 0.173113 / 0.150911 / 0.298063 | -0.036496 / -0.0327543 / 0.0015411 | -0.0380481 / -0.0292893 / 0.00289389 |
| M2->M0 seed 1 | 1084 | 0.802266 / 0.791769 / 0.962973 | 0.193067 / 0.161579 / 0.319699 | 0.166541 / 0.138009 / 0.291366 | 0.191936 / 0.15812 / 0.316681 | 0.159482 / 0.130527 / 0.283973 | -0.0265255 / -0.0202942 / 0.00247062 | -0.0324532 / -0.0240531 / -0.00163629 |
| M2->M0 seed 2 | 1084 | 1.46266 / 1.48211 / 1.67286 | 0.219689 / 0.189869 / 0.357855 | 0.18814 / 0.157954 / 0.31917 | 0.215774 / 0.184056 / 0.344621 | 0.184226 / 0.154792 / 0.314448 | -0.031549 / -0.027269 / 0.00303335 | -0.0315476 / -0.0281526 / 0.00548789 |
| M2->M1 seed 0 | 1084 | 1.41354 / 1.35913 / 1.74437 | 0.192152 / 0.164577 / 0.343691 | 0.178038 / 0.149059 / 0.330955 | 0.189264 / 0.158363 / 0.346637 | 0.175461 / 0.140526 / 0.339882 | -0.0141141 / -0.0112499 / 0.00676138 | -0.0138032 / -0.010289 / 0.00745819 |
| M2->M1 seed 1 | 1084 | 0.827341 / 0.824616 / 0.990974 | 0.168771 / 0.136416 / 0.327281 | 0.161527 / 0.129179 / 0.321102 | 0.164802 / 0.131051 / 0.33096 | 0.155168 / 0.120509 / 0.317429 | -0.00724452 / -0.00651415 / 0.0092601 | -0.00963407 / -0.00866465 / 0.00787417 |
| M2->M1 seed 2 | 1084 | 1.48387 / 1.50335 / 1.72879 | 0.203613 / 0.171348 / 0.365964 | 0.19334 / 0.156706 / 0.364747 | 0.199265 / 0.161316 / 0.365247 | 0.188917 / 0.153644 / 0.35834 | -0.0102723 / -0.00959857 / 0.0110984 | -0.0103471 / -0.00993714 / 0.0109494 |
| M2->M3 seed 0 | 1085 | 1.48894 / 1.46795 / 1.87655 | 0.364721 / 0.287547 / 0.717386 | 0.320195 / 0.259113 / 0.609729 | 0.375533 / 0.290955 / 0.761757 | 0.322875 / 0.261193 / 0.623824 | -0.0445263 / -0.0256684 / 0.0102671 | -0.0526582 / -0.0291381 / 0.0106555 |
| M2->M3 seed 1 | 1085 | 0.95022 / 0.930107 / 1.20196 | 0.371296 / 0.271266 / 0.760882 | 0.320119 / 0.24613 / 0.630826 | 0.372832 / 0.274117 / 0.754533 | 0.314935 / 0.238821 / 0.633789 | -0.0511776 / -0.0197654 / 0.0110592 | -0.0578966 / -0.0307307 / 0.0101999 |
| M2->M3 seed 2 | 1085 | 1.50257 / 1.53503 / 1.85917 | 0.430051 / 0.327412 / 0.895961 | 0.373386 / 0.2953 / 0.735801 | 0.433043 / 0.325895 / 0.90383 | 0.374573 / 0.293349 / 0.741663 | -0.0566651 / -0.0289755 / 0.0115353 | -0.0584695 / -0.0250286 / 0.0138233 |
| M3->M0 seed 0 | 1084 | 0.831325 / 0.838226 / 1.04861 | 0.226691 / 0.203937 / 0.333574 | 0.147905 / 0.131176 / 0.247171 | 0.250859 / 0.229096 / 0.371992 | 0.152676 / 0.134492 / 0.25396 | -0.0787854 / -0.075538 / -0.0248345 | -0.0981822 / -0.0959311 / -0.0311277 |
| M3->M0 seed 1 | 1084 | 0.915773 / 0.913276 / 1.08381 | 0.210276 / 0.191032 / 0.302806 | 0.142844 / 0.127911 / 0.236937 | 0.217878 / 0.200781 / 0.317821 | 0.140442 / 0.12284 / 0.239376 | -0.067432 / -0.0668457 / -0.0216119 | -0.0774357 / -0.0748981 / -0.0246347 |
| M3->M0 seed 2 | 1084 | 0.856249 / 0.861452 / 1.03983 | 0.249135 / 0.229851 / 0.367297 | 0.162205 / 0.138686 / 0.275304 | 0.250887 / 0.229201 / 0.375792 | 0.159735 / 0.13509 / 0.282307 | -0.0869301 / -0.0864582 / -0.0354044 | -0.0911511 / -0.090388 / -0.0360244 |
| M3->M1 seed 0 | 1084 | 0.817184 / 0.808956 / 1.05997 | 0.203868 / 0.185042 / 0.32599 | 0.149548 / 0.129091 / 0.282288 | 0.22071 / 0.202306 / 0.347464 | 0.156644 / 0.134444 / 0.291651 | -0.05432 / -0.0481386 / -0.00798502 | -0.0640654 / -0.0585323 / -0.00940615 |
| M3->M1 seed 1 | 1084 | 0.982258 / 0.975794 / 1.16447 | 0.193667 / 0.17945 / 0.294704 | 0.147172 / 0.128121 / 0.269118 | 0.200443 / 0.185264 / 0.306771 | 0.144645 / 0.127156 / 0.269876 | -0.0464947 / -0.044027 / -0.00544823 | -0.0557986 / -0.0516834 / -0.0089688 |
| M3->M1 seed 2 | 1084 | 0.840524 / 0.83304 / 1.05263 | 0.236329 / 0.213768 / 0.363625 | 0.176344 / 0.146492 / 0.32604 | 0.237755 / 0.211596 / 0.36867 | 0.174755 / 0.144752 / 0.326557 | -0.0599847 / -0.0640487 / -0.0108487 | -0.0629998 / -0.0660966 / -0.0145964 |
| M3->M2 seed 0 | 1084 | 0.868394 / 0.868836 / 1.10525 | 0.205486 / 0.178491 / 0.343712 | 0.17779 / 0.146285 / 0.314388 | 0.219237 / 0.190136 / 0.366469 | 0.186573 / 0.154983 / 0.326554 | -0.0276957 / -0.0236306 / 0.0023956 | -0.0326632 / -0.0278517 / 0.00157697 |
| M3->M2 seed 1 | 1084 | 1.00855 / 1.01074 / 1.20524 | 0.195782 / 0.174543 / 0.300641 | 0.17068 / 0.14541 / 0.292488 | 0.198901 / 0.175243 / 0.309352 | 0.168693 / 0.143093 / 0.290634 | -0.0251018 / -0.0257106 / 0.000354147 | -0.030208 / -0.0290467 / -0.00206785 |
| M3->M2 seed 2 | 1084 | 0.881623 / 0.873225 / 1.1014 | 0.250433 / 0.210462 / 0.402907 | 0.213492 / 0.16732 / 0.3757 | 0.25203 / 0.211149 / 0.410943 | 0.214204 / 0.17095 / 0.377032 | -0.0369413 / -0.038405 / 0.000813745 | -0.0378255 / -0.0382587 / 5.20021e-05 |

## Projection diagnostics

Cells show mean / median / P90. Graphs with fewer than two incident nodes have zero alpha and zero parallel and perpendicular components. The constant offset applies to every graph. Energy fractions divide by relationship energy plus 1e-12.

| Unit | Domain | Model | Alpha | Parallel energy fraction | Perpendicular energy fraction | Absolute parallel margin | Absolute perpendicular margin | Absolute constant margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0->M1 seed 0 | source | B_2 | 0.874326 / 0.891538 / 0.95959 | 0.978328 / 0.986713 / 0.99516 | 0.0216719 / 0.0132874 / 0.0419177 | 0.443721 / 0.376204 / 0.907691 | 0.198926 / 0.154254 / 0.434871 | 0.024393 / 0.024393 / 0.024393 |
| M0->M1 seed 0 | source | B_no_edge | 0.877093 / 0.893862 / 0.963262 | 0.979126 / 0.98698 / 0.995885 | 0.0208741 / 0.0130198 / 0.0398658 | 0.464057 / 0.395711 / 0.944054 | 0.216425 / 0.166807 / 0.471441 | 0.0347926 / 0.0347926 / 0.0347926 |
| M0->M1 seed 0 | source | C_2 | 0.870015 / 0.883911 / 0.967701 | 0.977232 / 0.984727 / 0.99476 | 0.0227682 / 0.0152732 / 0.0417657 | 0.43927 / 0.370296 / 0.905897 | 0.213302 / 0.167956 / 0.455188 | 0.0241942 / 0.0241942 / 0.0241942 |
| M0->M1 seed 0 | source | C_no_edge | 0.874942 / 0.888181 / 0.966988 | 0.977953 / 0.98551 / 0.99548 | 0.0220468 / 0.01449 / 0.0412991 | 0.473306 / 0.408272 / 0.969245 | 0.245461 / 0.184022 / 0.52864 | 0.0335905 / 0.0335905 / 0.0335905 |
| M0->M1 seed 0 | target | B_2 | 0.842841 / 0.86379 / 0.964245 | 0.962244 / 0.980329 / 0.994072 | 0.0377563 / 0.0196712 / 0.0751757 | 0.540295 / 0.419172 / 1.15001 | 0.217921 / 0.165202 / 0.457672 | 0.024393 / 0.024393 / 0.024393 |
| M0->M1 seed 0 | target | B_no_edge | 0.848049 / 0.868598 / 0.969922 | 0.963897 / 0.981666 / 0.995438 | 0.0361027 / 0.0183342 / 0.0740412 | 0.572597 / 0.435804 / 1.22068 | 0.246164 / 0.179569 / 0.528801 | 0.0347926 / 0.0347926 / 0.0347926 |
| M0->M1 seed 0 | target | C_2 | 0.85527 / 0.875482 / 0.97451 | 0.96556 / 0.982217 / 0.996111 | 0.0344398 / 0.0177833 / 0.069124 | 0.543527 / 0.419664 / 1.16052 | 0.21819 / 0.174056 / 0.458802 | 0.0241942 / 0.0241942 / 0.0241942 |
| M0->M1 seed 0 | target | C_no_edge | 0.861114 / 0.878253 / 0.974403 | 0.966893 / 0.983024 / 0.996871 | 0.0331073 / 0.0169764 / 0.0667718 | 0.591076 / 0.442267 / 1.27451 | 0.250777 / 0.191826 / 0.512412 | 0.0335905 / 0.0335905 / 0.0335905 |
| M0->M1 seed 1 | source | B_2 | 0.899065 / 0.916971 / 0.972194 | 0.979782 / 0.989771 / 0.997554 | 0.0202178 / 0.0102291 / 0.0422457 | 0.544582 / 0.482898 / 1.05488 | 0.204228 / 0.141594 / 0.458936 | 0.0196141 / 0.0196141 / 0.0196141 |
| M0->M1 seed 1 | source | B_no_edge | 0.897521 / 0.915912 / 0.96896 | 0.978721 / 0.988801 / 0.998101 | 0.0212791 / 0.0111988 / 0.0432642 | 0.589778 / 0.507623 / 1.13486 | 0.243193 / 0.162407 / 0.56342 | 0.0184206 / 0.0184206 / 0.0184206 |
| M0->M1 seed 1 | source | C_2 | 0.896113 / 0.912563 / 0.971812 | 0.979221 / 0.988238 / 0.997601 | 0.0207787 / 0.0117622 / 0.0414506 | 0.555454 / 0.484087 / 1.06536 | 0.226023 / 0.165038 / 0.504112 | 0.0166745 / 0.0166745 / 0.0166745 |
| M0->M1 seed 1 | source | C_no_edge | 0.894045 / 0.912294 / 0.965839 | 0.977658 / 0.987794 / 0.998006 | 0.0223421 / 0.0122061 / 0.0460427 | 0.594465 / 0.514935 / 1.15153 | 0.259697 / 0.181115 / 0.587376 | 0.0160625 / 0.0160625 / 0.0160625 |
| M0->M1 seed 1 | target | B_2 | 0.869892 / 0.885747 / 0.963526 | 0.967189 / 0.979677 / 0.996858 | 0.0328108 / 0.0203234 / 0.0654709 | 0.635827 / 0.51424 / 1.43002 | 0.244805 / 0.151373 / 0.586298 | 0.0196141 / 0.0196141 / 0.0196141 |
| M0->M1 seed 1 | target | B_no_edge | 0.867458 / 0.887068 / 0.962291 | 0.967316 / 0.980382 / 0.997362 | 0.0326842 / 0.0196185 / 0.0661585 | 0.678031 / 0.556387 / 1.53676 | 0.260008 / 0.178275 / 0.602336 | 0.0184206 / 0.0184206 / 0.0184206 |
| M0->M1 seed 1 | target | C_2 | 0.883615 / 0.902566 / 0.966718 | 0.971714 / 0.983825 / 0.9978 | 0.0282862 / 0.0161753 / 0.0546524 | 0.645557 / 0.506457 / 1.46908 | 0.242567 / 0.153396 / 0.58195 | 0.0166745 / 0.0166745 / 0.0166745 |
| M0->M1 seed 1 | target | C_no_edge | 0.878712 / 0.899688 / 0.959761 | 0.971258 / 0.983782 / 0.998507 | 0.0287422 / 0.016218 / 0.0566705 | 0.678233 / 0.536694 / 1.54257 | 0.251608 / 0.170715 / 0.588844 | 0.0160625 / 0.0160625 / 0.0160625 |
| M0->M1 seed 2 | source | B_2 | 0.869574 / 0.882606 / 0.955364 | 0.974966 / 0.986908 / 0.996301 | 0.0250335 / 0.0130924 / 0.0541824 | 0.583661 / 0.457382 / 1.15425 | 0.275005 / 0.164753 / 0.628364 | 0.0402192 / 0.0402192 / 0.0402192 |
| M0->M1 seed 2 | source | B_no_edge | 0.87384 / 0.889273 / 0.955591 | 0.975504 / 0.987033 / 0.996221 | 0.0244965 / 0.012967 / 0.0510624 | 0.604457 / 0.478747 / 1.17358 | 0.312803 / 0.191591 / 0.727006 | 0.0476593 / 0.0476593 / 0.0476593 |
| M0->M1 seed 2 | source | C_2 | 0.86737 / 0.879599 / 0.959769 | 0.974548 / 0.986876 / 0.996233 | 0.0254523 / 0.013124 / 0.0531709 | 0.570204 / 0.450791 / 1.12144 | 0.264731 / 0.163558 / 0.603854 | 0.0432755 / 0.0432755 / 0.0432755 |
| M0->M1 seed 2 | source | C_no_edge | 0.868599 / 0.879555 / 0.960524 | 0.974827 / 0.987089 / 0.996241 | 0.0251728 / 0.0129106 / 0.0515071 | 0.59426 / 0.474629 / 1.1531 | 0.312411 / 0.18261 / 0.719079 | 0.0548995 / 0.0548995 / 0.0548995 |
| M0->M1 seed 2 | target | B_2 | 0.840344 / 0.851587 / 0.946197 | 0.961908 / 0.97942 / 0.99447 | 0.038092 / 0.02058 / 0.081549 | 0.70165 / 0.552919 / 1.54527 | 0.342394 / 0.223392 / 0.825268 | 0.0402192 / 0.0402192 / 0.0402192 |
| M0->M1 seed 2 | target | B_no_edge | 0.843749 / 0.859768 / 0.94776 | 0.962972 / 0.98158 / 0.995065 | 0.0370276 / 0.0184201 / 0.0827948 | 0.724891 / 0.556309 / 1.61486 | 0.368346 / 0.239467 / 0.897668 | 0.0476593 / 0.0476593 / 0.0476593 |
| M0->M1 seed 2 | target | C_2 | 0.857244 / 0.874942 / 0.953916 | 0.966617 / 0.984234 / 0.995853 | 0.0333833 / 0.0157662 / 0.0755025 | 0.701396 / 0.541031 / 1.55266 | 0.306208 / 0.184229 / 0.770003 | 0.0432755 / 0.0432755 / 0.0432755 |
| M0->M1 seed 2 | target | C_no_edge | 0.85509 / 0.870646 / 0.954661 | 0.966905 / 0.98475 / 0.996026 | 0.0330946 / 0.0152502 / 0.073595 | 0.726806 / 0.556601 / 1.63294 | 0.340995 / 0.20646 / 0.869333 | 0.0548995 / 0.0548995 / 0.0548995 |
| M0->M2 seed 0 | source | B_2 | 0.873936 / 0.892433 / 0.959776 | 0.978253 / 0.986877 / 0.995184 | 0.0217471 / 0.0131227 / 0.0431679 | 0.446301 / 0.380226 / 0.908978 | 0.1992 / 0.160644 / 0.432043 | 0.0232624 / 0.0232624 / 0.0232624 |
| M0->M2 seed 0 | source | B_no_edge | 0.876962 / 0.893906 / 0.962839 | 0.979103 / 0.987 / 0.995969 | 0.0208972 / 0.0130003 / 0.0400755 | 0.469307 / 0.399455 / 0.957475 | 0.219862 / 0.169485 / 0.477117 | 0.0326078 / 0.0326078 / 0.0326078 |
| M0->M2 seed 0 | source | C_2 | 0.869058 / 0.883386 / 0.961375 | 0.977339 / 0.984143 / 0.994236 | 0.0226605 / 0.0158573 / 0.0419422 | 0.441593 / 0.375258 / 0.898112 | 0.22418 / 0.17636 / 0.47852 | 0.0168469 / 0.0168469 / 0.0168469 |
| M0->M2 seed 0 | source | C_no_edge | 0.871051 / 0.887035 / 0.96119 | 0.977094 / 0.984566 / 0.994309 | 0.0229057 / 0.015434 / 0.0436624 | 0.482538 / 0.417938 / 0.983819 | 0.267037 / 0.207182 / 0.576897 | 0.0253024 / 0.0253024 / 0.0253024 |
| M0->M2 seed 0 | target | B_2 | 0.791504 / 0.818983 / 0.93444 | 0.941731 / 0.97052 / 0.990576 | 0.0582689 / 0.0294798 / 0.128178 | 0.561519 / 0.458253 / 1.15044 | 0.233832 / 0.180642 / 0.47513 | 0.0232624 / 0.0232624 / 0.0232624 |
| M0->M2 seed 0 | target | B_no_edge | 0.800374 / 0.82828 / 0.944027 | 0.944554 / 0.971976 / 0.993033 | 0.055446 / 0.0280237 / 0.115003 | 0.598038 / 0.48535 / 1.2353 | 0.264754 / 0.203142 / 0.56138 | 0.0326078 / 0.0326078 / 0.0326078 |
| M0->M2 seed 0 | target | C_2 | 0.816487 / 0.846192 / 0.949404 | 0.950263 / 0.977777 / 0.992928 | 0.049737 / 0.0222234 / 0.105764 | 0.562883 / 0.468862 / 1.1624 | 0.226648 / 0.171711 / 0.492589 | 0.0168469 / 0.0168469 / 0.0168469 |
| M0->M2 seed 0 | target | C_no_edge | 0.819045 / 0.85155 / 0.950162 | 0.951491 / 0.978214 / 0.993984 | 0.0485088 / 0.0217858 / 0.109964 | 0.621576 / 0.509137 / 1.28394 | 0.259254 / 0.207002 / 0.546376 | 0.0253024 / 0.0253024 / 0.0253024 |
| M0->M2 seed 1 | source | B_2 | 0.900308 / 0.91827 / 0.972202 | 0.980019 / 0.99002 / 0.997538 | 0.0199807 / 0.00998027 / 0.0421882 | 0.525924 / 0.463191 / 1.01942 | 0.19477 / 0.135125 / 0.435463 | 0.0153109 / 0.0153109 / 0.0153109 |
| M0->M2 seed 1 | source | B_no_edge | 0.898279 / 0.916656 / 0.969301 | 0.978854 / 0.98883 / 0.998098 | 0.0211458 / 0.0111701 / 0.0433606 | 0.570292 / 0.489936 / 1.09472 | 0.230024 / 0.152939 / 0.536534 | 0.014451 / 0.014451 / 0.014451 |
| M0->M2 seed 1 | source | C_2 | 0.894356 / 0.910781 / 0.966663 | 0.978744 / 0.988331 / 0.997433 | 0.0212555 / 0.0116693 / 0.0425309 | 0.537125 / 0.46579 / 1.03877 | 0.220954 / 0.162495 / 0.493828 | 0.0154566 / 0.0154566 / 0.0154566 |
| M0->M2 seed 1 | source | C_no_edge | 0.891924 / 0.909749 / 0.963721 | 0.977263 / 0.987553 / 0.997521 | 0.0227375 / 0.0124475 / 0.0465023 | 0.579096 / 0.506578 / 1.11674 | 0.251883 / 0.175033 / 0.574269 | 0.0111369 / 0.0111369 / 0.0111369 |
| M0->M2 seed 1 | target | B_2 | 0.832434 / 0.853018 / 0.950634 | 0.948301 / 0.9697 / 0.994272 | 0.0516993 / 0.0302998 / 0.109333 | 0.687409 / 0.561315 / 1.41703 | 0.275335 / 0.169342 / 0.645276 | 0.0153109 / 0.0153109 / 0.0153109 |
| M0->M2 seed 1 | target | B_no_edge | 0.829802 / 0.856181 / 0.948121 | 0.947803 / 0.970109 / 0.995825 | 0.0521968 / 0.0298907 / 0.116632 | 0.738028 / 0.606462 / 1.5371 | 0.296705 / 0.189205 / 0.690209 | 0.014451 / 0.014451 / 0.014451 |
| M0->M2 seed 1 | target | C_2 | 0.855675 / 0.882224 / 0.953828 | 0.95798 / 0.979117 / 0.996435 | 0.04202 / 0.0208834 / 0.0914918 | 0.703756 / 0.560954 / 1.48871 | 0.266004 / 0.163687 / 0.644592 | 0.0154566 / 0.0154566 / 0.0154566 |
| M0->M2 seed 1 | target | C_no_edge | 0.851368 / 0.880618 / 0.952958 | 0.957373 / 0.978249 / 0.996452 | 0.042627 / 0.0217506 / 0.0927277 | 0.76264 / 0.624446 / 1.59757 | 0.283355 / 0.174746 / 0.686573 | 0.0111369 / 0.0111369 / 0.0111369 |
| M0->M2 seed 2 | source | B_2 | 0.869771 / 0.88319 / 0.955714 | 0.975296 / 0.986981 / 0.996173 | 0.0247038 / 0.0130194 / 0.053077 | 0.590743 / 0.462525 / 1.16618 | 0.27937 / 0.16525 / 0.643656 | 0.0370086 / 0.0370086 / 0.0370086 |
| M0->M2 seed 2 | source | B_no_edge | 0.873947 / 0.88911 / 0.956843 | 0.975545 / 0.987279 / 0.996275 | 0.0244554 / 0.0127215 / 0.050588 | 0.611298 / 0.486547 / 1.18728 | 0.316174 / 0.197363 / 0.735586 | 0.0451953 / 0.0451953 / 0.0451953 |
| M0->M2 seed 2 | source | C_2 | 0.863788 / 0.874946 / 0.948552 | 0.974429 / 0.985529 / 0.995554 | 0.0255706 / 0.0144714 / 0.0520092 | 0.576567 / 0.45709 / 1.12275 | 0.274651 / 0.175932 / 0.606282 | 0.0363057 / 0.0363057 / 0.0363057 |
| M0->M2 seed 2 | source | C_no_edge | 0.864455 / 0.8763 / 0.950998 | 0.974845 / 0.986008 / 0.995681 | 0.0251554 / 0.0139924 / 0.0531168 | 0.597278 / 0.477345 / 1.16039 | 0.314516 / 0.193831 / 0.691795 | 0.0508131 / 0.0508131 / 0.0508131 |
| M0->M2 seed 2 | target | B_2 | 0.791209 / 0.813053 / 0.911687 | 0.938719 / 0.971317 / 0.990378 | 0.0612811 / 0.0286831 / 0.141395 | 0.765076 / 0.606888 / 1.66188 | 0.379822 / 0.254893 / 0.839196 | 0.0370086 / 0.0370086 / 0.0370086 |
| M0->M2 seed 2 | target | B_no_edge | 0.792623 / 0.81755 / 0.912005 | 0.940057 / 0.971975 / 0.990404 | 0.0599428 / 0.0280247 / 0.145879 | 0.785798 / 0.622624 / 1.75974 | 0.406361 / 0.280286 / 0.846193 | 0.0451953 / 0.0451953 / 0.0451953 |
| M0->M2 seed 2 | target | C_2 | 0.816338 / 0.842279 / 0.920599 | 0.949084 / 0.976286 / 0.993981 | 0.0509165 / 0.0237143 / 0.118398 | 0.777608 / 0.622165 / 1.67394 | 0.334114 / 0.2216 / 0.751692 | 0.0363057 / 0.0363057 / 0.0363057 |
| M0->M2 seed 2 | target | C_no_edge | 0.81367 / 0.841137 / 0.920276 | 0.949252 / 0.977339 / 0.993788 | 0.0507476 / 0.0226607 / 0.118195 | 0.793777 / 0.617642 / 1.76268 | 0.363557 / 0.245827 / 0.764852 | 0.0508131 / 0.0508131 / 0.0508131 |
| M0->M3 seed 0 | source | B_2 | 0.872898 / 0.891213 / 0.958566 | 0.978167 / 0.986591 / 0.994997 | 0.0218325 / 0.0134089 / 0.0434866 | 0.446592 / 0.384246 / 0.908595 | 0.200629 / 0.158531 / 0.42614 | 0.0233468 / 0.0233468 / 0.0233468 |
| M0->M3 seed 0 | source | B_no_edge | 0.87608 / 0.8927 / 0.962722 | 0.979066 / 0.986934 / 0.995746 | 0.0209337 / 0.0130655 / 0.0399143 | 0.47248 / 0.397157 / 0.963816 | 0.222483 / 0.171765 / 0.484709 | 0.0331824 / 0.0331824 / 0.0331824 |
| M0->M3 seed 0 | source | C_2 | 0.852195 / 0.865858 / 0.945929 | 0.975751 / 0.982327 / 0.992852 | 0.0242494 / 0.0176732 / 0.0445113 | 0.449627 / 0.385901 / 0.90739 | 0.237538 / 0.188557 / 0.497068 | 0.0188602 / 0.0188602 / 0.0188602 |
| M0->M3 seed 0 | source | C_no_edge | 0.851129 / 0.865534 / 0.939239 | 0.97661 / 0.983371 / 0.99323 | 0.0233896 / 0.0166294 / 0.0438999 | 0.478655 / 0.408366 / 0.977545 | 0.267664 / 0.21132 / 0.564146 | 0.0212624 / 0.0212624 / 0.0212624 |
| M0->M3 seed 0 | target | B_2 | 0.652896 / 0.698945 / 0.883532 | 0.838833 / 0.915058 / 0.983627 | 0.161167 / 0.0849421 / 0.400093 | 0.626384 / 0.533456 / 1.2783 | 0.390042 / 0.27052 / 0.862232 | 0.0233468 / 0.0233468 / 0.0233468 |
| M0->M3 seed 0 | target | B_no_edge | 0.661664 / 0.710249 / 0.895285 | 0.842158 / 0.923492 / 0.985869 | 0.157842 / 0.0765082 / 0.412129 | 0.677742 / 0.57555 / 1.40289 | 0.449988 / 0.307817 / 0.978488 | 0.0331824 / 0.0331824 / 0.0331824 |
| M0->M3 seed 0 | target | C_2 | 0.705022 / 0.759507 / 0.91368 | 0.877188 / 0.950505 / 0.988801 | 0.122812 / 0.0494949 / 0.307796 | 0.677526 / 0.580164 / 1.41979 | 0.364895 / 0.255939 / 0.834667 | 0.0188602 / 0.0188602 / 0.0188602 |
| M0->M3 seed 0 | target | C_no_edge | 0.709039 / 0.760203 / 0.921234 | 0.879067 / 0.951355 / 0.990618 | 0.120933 / 0.0486449 / 0.314628 | 0.74614 / 0.633525 / 1.57225 | 0.406141 / 0.281951 / 0.878031 | 0.0212624 / 0.0212624 / 0.0212624 |
| M0->M3 seed 1 | source | B_2 | 0.899912 / 0.917104 / 0.972598 | 0.979931 / 0.989856 / 0.997506 | 0.0200689 / 0.010144 / 0.0416678 | 0.537959 / 0.474871 / 1.02832 | 0.20147 / 0.143254 / 0.459265 | 0.0179257 / 0.0179257 / 0.0179257 |
| M0->M3 seed 1 | source | B_no_edge | 0.897978 / 0.916589 / 0.96989 | 0.978768 / 0.988896 / 0.998062 | 0.0212316 / 0.0111044 / 0.0438115 | 0.580156 / 0.496135 / 1.12059 | 0.236833 / 0.155439 / 0.545358 | 0.0186959 / 0.0186959 / 0.0186959 |
| M0->M3 seed 1 | source | C_2 | 0.868749 / 0.883081 / 0.941527 | 0.977959 / 0.986658 / 0.997006 | 0.022041 / 0.0133419 / 0.0433064 | 0.536272 / 0.472127 / 1.02219 | 0.212057 / 0.14647 / 0.480537 | 0.0170955 / 0.0170955 / 0.0170955 |
| M0->M3 seed 1 | source | C_no_edge | 0.866763 / 0.881575 / 0.94123 | 0.976399 / 0.985622 / 0.997073 | 0.0236012 / 0.0143784 / 0.0478237 | 0.587527 / 0.513175 / 1.11893 | 0.250943 / 0.183927 / 0.55699 | 0.0134086 / 0.0134086 / 0.0134086 |
| M0->M3 seed 1 | target | B_2 | 0.719483 / 0.762194 / 0.935869 | 0.863696 / 0.930469 / 0.987556 | 0.136304 / 0.0695311 / 0.379421 | 0.844538 / 0.648268 / 1.84195 | 0.548466 / 0.345473 / 1.28265 | 0.0179257 / 0.0179257 / 0.0179257 |
| M0->M3 seed 1 | target | B_no_edge | 0.711409 / 0.767306 / 0.932688 | 0.858968 / 0.93373 / 0.990755 | 0.141032 / 0.0662696 / 0.403738 | 0.876306 / 0.682818 / 1.9108 | 0.569958 / 0.369126 / 1.34257 | 0.0186959 / 0.0186959 / 0.0186959 |
| M0->M3 seed 1 | target | C_2 | 0.752133 / 0.799262 / 0.925432 | 0.894872 / 0.957538 / 0.992909 | 0.105128 / 0.0424621 / 0.295846 | 0.903428 / 0.690942 / 1.97387 | 0.477 / 0.272775 / 1.16885 | 0.0170955 / 0.0170955 / 0.0170955 |
| M0->M3 seed 1 | target | C_no_edge | 0.74809 / 0.799288 / 0.92816 | 0.893931 / 0.958642 / 0.993344 | 0.106069 / 0.0413581 / 0.305041 | 0.959319 / 0.732616 / 2.07911 | 0.498045 / 0.303078 / 1.22078 | 0.0134086 / 0.0134086 / 0.0134086 |
| M0->M3 seed 2 | source | B_2 | 0.868963 / 0.881882 / 0.954659 | 0.975103 / 0.98699 / 0.996134 | 0.0248973 / 0.0130096 / 0.0534711 | 0.593177 / 0.470644 / 1.17742 | 0.280124 / 0.172465 / 0.645356 | 0.03822 / 0.03822 / 0.03822 |
| M0->M3 seed 2 | source | B_no_edge | 0.873445 / 0.888618 / 0.955567 | 0.975384 / 0.987068 / 0.996343 | 0.0246162 / 0.0129317 / 0.0512124 | 0.610027 / 0.484608 / 1.18922 | 0.315444 / 0.195221 / 0.729763 | 0.0471326 / 0.0471326 / 0.0471326 |
| M0->M3 seed 2 | source | C_2 | 0.841941 / 0.854343 / 0.920881 | 0.973382 / 0.984167 / 0.995188 | 0.0266179 / 0.0158329 / 0.0534462 | 0.570279 / 0.452427 / 1.12827 | 0.280356 / 0.182063 / 0.582739 | 0.038943 / 0.038943 / 0.038943 |
| M0->M3 seed 2 | source | C_no_edge | 0.847493 / 0.859529 / 0.929109 | 0.9743 / 0.985059 / 0.995254 | 0.0257003 / 0.0149414 / 0.0541728 | 0.599426 / 0.486328 / 1.18652 | 0.321202 / 0.202214 / 0.678581 | 0.0502694 / 0.0502694 / 0.0502694 |
| M0->M3 seed 2 | target | B_2 | 0.655589 / 0.705506 / 0.859341 | 0.831158 / 0.908987 / 0.984995 | 0.168842 / 0.0910131 / 0.447059 | 0.957016 / 0.766659 / 1.99406 | 0.545075 / 0.343477 / 1.30407 | 0.03822 / 0.03822 / 0.03822 |
| M0->M3 seed 2 | target | B_no_edge | 0.652272 / 0.70323 / 0.861877 | 0.833159 / 0.915911 / 0.985358 | 0.166841 / 0.0840892 / 0.443524 | 0.978842 / 0.770634 / 2.08772 | 0.557305 / 0.343061 / 1.31515 | 0.0471326 / 0.0471326 / 0.0471326 |
| M0->M3 seed 2 | target | C_2 | 0.699087 / 0.760552 / 0.882911 | 0.869028 / 0.943348 / 0.990207 | 0.130972 / 0.0566517 / 0.377491 | 1.02423 / 0.811364 / 2.14331 | 0.478269 / 0.280976 / 1.16453 | 0.038943 / 0.038943 / 0.038943 |
| M0->M3 seed 2 | target | C_no_edge | 0.694403 / 0.753707 / 0.879826 | 0.868932 / 0.946851 / 0.990385 | 0.131068 / 0.0531491 / 0.368669 | 1.05015 / 0.834306 / 2.18772 | 0.503584 / 0.284192 / 1.19586 | 0.0502694 / 0.0502694 / 0.0502694 |
| M1->M0 seed 0 | source | B_2 | 0.881657 / 0.899053 / 0.956507 | 0.979771 / 0.98796 / 0.996948 | 0.0202289 / 0.01204 / 0.039978 | 0.665801 / 0.533574 / 1.4697 | 0.245502 / 0.187755 / 0.534338 | 0.176216 / 0.176216 / 0.176216 |
| M1->M0 seed 0 | source | B_no_edge | 0.872672 / 0.889373 / 0.950883 | 0.98105 / 0.989075 / 0.997438 | 0.0189503 / 0.0109252 / 0.0380435 | 0.685963 / 0.548158 / 1.50794 | 0.290728 / 0.227861 / 0.632343 | 0.18389 / 0.18389 / 0.18389 |
| M1->M0 seed 0 | source | C_2 | 0.881683 / 0.901135 / 0.958819 | 0.97925 / 0.987255 / 0.997094 | 0.0207496 / 0.0127451 / 0.0402454 | 0.676347 / 0.539733 / 1.473 | 0.250513 / 0.191688 / 0.53362 | 0.175816 / 0.175816 / 0.175816 |
| M1->M0 seed 0 | source | C_no_edge | 0.871326 / 0.889978 / 0.954018 | 0.980565 / 0.988125 / 0.997264 | 0.019435 / 0.0118752 / 0.0381459 | 0.703474 / 0.573131 / 1.53514 | 0.289088 / 0.221116 / 0.637509 | 0.192481 / 0.192481 / 0.192481 |
| M1->M0 seed 0 | target | B_2 | 0.877702 / 0.896131 / 0.950493 | 0.979885 / 0.988699 / 0.996835 | 0.0201152 / 0.0113009 / 0.0350357 | 0.536562 / 0.460132 / 1.07947 | 0.24693 / 0.191575 / 0.551623 | 0.176216 / 0.176216 / 0.176216 |
| M1->M0 seed 0 | target | B_no_edge | 0.86998 / 0.885604 / 0.945264 | 0.980293 / 0.98967 / 0.99714 | 0.0197068 / 0.0103296 / 0.0328964 | 0.561997 / 0.478019 / 1.10955 | 0.272227 / 0.21014 / 0.609516 | 0.18389 / 0.18389 / 0.18389 |
| M1->M0 seed 0 | target | C_2 | 0.891928 / 0.910898 / 0.95657 | 0.983586 / 0.990617 / 0.997354 | 0.0164144 / 0.00938324 / 0.0293063 | 0.545657 / 0.467221 / 1.09189 | 0.230826 / 0.179257 / 0.494799 | 0.175816 / 0.175816 / 0.175816 |
| M1->M0 seed 0 | target | C_no_edge | 0.885968 / 0.903762 / 0.956028 | 0.984582 / 0.991939 / 0.997666 | 0.0154181 / 0.00806062 / 0.0284239 | 0.567967 / 0.490285 / 1.13613 | 0.244675 / 0.183477 / 0.55101 | 0.192481 / 0.192481 / 0.192481 |
| M1->M0 seed 1 | source | B_2 | 0.850681 / 0.864135 / 0.956984 | 0.968236 / 0.979568 / 0.995378 | 0.0317637 / 0.0204322 / 0.0633066 | 0.704503 / 0.636687 / 1.37115 | 0.265955 / 0.205519 / 0.58497 | 0.216217 / 0.216217 / 0.216217 |
| M1->M0 seed 1 | source | B_no_edge | 0.854408 / 0.871781 / 0.958642 | 0.968127 / 0.979899 / 0.995506 | 0.0318731 / 0.0201012 / 0.0651463 | 0.736439 / 0.665095 / 1.45047 | 0.317565 / 0.256846 / 0.697103 | 0.235622 / 0.235622 / 0.235622 |
| M1->M0 seed 1 | source | C_2 | 0.848094 / 0.865404 / 0.954317 | 0.965902 / 0.977736 / 0.994625 | 0.0340983 / 0.0222643 / 0.0665027 | 0.702836 / 0.633006 / 1.3734 | 0.28008 / 0.228975 / 0.585346 | 0.209116 / 0.209116 / 0.209116 |
| M1->M0 seed 1 | source | C_no_edge | 0.850709 / 0.869662 / 0.956119 | 0.96567 / 0.978695 / 0.995156 | 0.0343297 / 0.021305 / 0.0714285 | 0.723766 / 0.650792 / 1.43148 | 0.323091 / 0.259961 / 0.721305 | 0.230219 / 0.230219 / 0.230219 |
| M1->M0 seed 1 | target | B_2 | 0.839541 / 0.849708 / 0.940401 | 0.971637 / 0.979051 / 0.993279 | 0.0283635 / 0.0209487 / 0.0473002 | 0.594695 / 0.524123 / 1.13834 | 0.271682 / 0.210193 / 0.577368 | 0.216217 / 0.216217 / 0.216217 |
| M1->M0 seed 1 | target | B_no_edge | 0.84404 / 0.855616 / 0.940783 | 0.97203 / 0.980251 / 0.994293 | 0.0279702 / 0.0197492 / 0.0517391 | 0.612507 / 0.536631 / 1.18049 | 0.284247 / 0.220854 / 0.601555 | 0.235622 / 0.235622 / 0.235622 |
| M1->M0 seed 1 | target | C_2 | 0.855628 / 0.864253 / 0.944774 | 0.975372 / 0.982397 / 0.994441 | 0.0246285 / 0.0176028 / 0.0439338 | 0.587578 / 0.515313 / 1.13373 | 0.255566 / 0.197829 / 0.55735 | 0.209116 / 0.209116 / 0.209116 |
| M1->M0 seed 1 | target | C_no_edge | 0.855932 / 0.867044 / 0.943557 | 0.975068 / 0.982386 / 0.994915 | 0.0249324 / 0.0176135 / 0.0452044 | 0.600507 / 0.519441 / 1.15711 | 0.275595 / 0.216381 / 0.586345 | 0.230219 / 0.230219 / 0.230219 |
| M1->M0 seed 2 | source | B_2 | 0.8381 / 0.852661 / 0.942434 | 0.968645 / 0.982117 / 0.996158 | 0.0313545 / 0.0178827 / 0.0639847 | 0.659677 / 0.568556 / 1.29657 | 0.253321 / 0.19584 / 0.52296 | 0.144596 / 0.144596 / 0.144596 |
| M1->M0 seed 2 | source | B_no_edge | 0.832909 / 0.850496 / 0.936799 | 0.968677 / 0.981895 / 0.996244 | 0.031323 / 0.0181048 / 0.0626068 | 0.711582 / 0.6187 / 1.38226 | 0.301752 / 0.228323 / 0.673813 | 0.162091 / 0.162091 / 0.162091 |
| M1->M0 seed 2 | source | C_2 | 0.834299 / 0.850886 / 0.935166 | 0.967918 / 0.982257 / 0.995344 | 0.0320822 / 0.0177435 / 0.068825 | 0.640252 / 0.559063 / 1.26018 | 0.23983 / 0.18766 / 0.514551 | 0.143928 / 0.143928 / 0.143928 |
| M1->M0 seed 2 | source | C_no_edge | 0.828167 / 0.847433 / 0.935601 | 0.968063 / 0.981974 / 0.995324 | 0.031937 / 0.0180265 / 0.0685081 | 0.702576 / 0.621155 / 1.36663 | 0.286084 / 0.228851 / 0.613136 | 0.159332 / 0.159332 / 0.159332 |
| M1->M0 seed 2 | target | B_2 | 0.833738 / 0.845409 / 0.928737 | 0.972387 / 0.983045 / 0.994456 | 0.0276129 / 0.0169553 / 0.0455794 | 0.595541 / 0.527061 / 1.21835 | 0.225231 / 0.176049 / 0.468129 | 0.144596 / 0.144596 / 0.144596 |
| M1->M0 seed 2 | target | B_no_edge | 0.830533 / 0.845673 / 0.931357 | 0.971566 / 0.98339 / 0.994589 | 0.0284343 / 0.0166104 / 0.0470533 | 0.638989 / 0.55758 / 1.29038 | 0.267677 / 0.199251 / 0.572337 | 0.162091 / 0.162091 / 0.162091 |
| M1->M0 seed 2 | target | C_2 | 0.84727 / 0.863077 / 0.934009 | 0.978101 / 0.986742 / 0.99552 | 0.021899 / 0.0132582 / 0.0422277 | 0.589428 / 0.517302 / 1.20262 | 0.186159 / 0.145269 / 0.390172 | 0.143928 / 0.143928 / 0.143928 |
| M1->M0 seed 2 | target | C_no_edge | 0.844007 / 0.862167 / 0.936535 | 0.97788 / 0.986926 / 0.995975 | 0.0221204 / 0.0130744 / 0.0415501 | 0.635163 / 0.556971 / 1.28384 | 0.224873 / 0.170944 / 0.483266 | 0.159332 / 0.159332 / 0.159332 |
| M1->M2 seed 0 | source | B_2 | 0.882401 / 0.899785 / 0.956982 | 0.979862 / 0.988211 / 0.997031 | 0.0201381 / 0.0117887 / 0.0400508 | 0.66843 / 0.534945 / 1.47687 | 0.247712 / 0.188666 / 0.549433 | 0.179093 / 0.179093 / 0.179093 |
| M1->M2 seed 0 | source | B_no_edge | 0.872468 / 0.890037 / 0.950887 | 0.98101 / 0.989203 / 0.997399 | 0.0189905 / 0.010797 / 0.0384049 | 0.688449 / 0.55803 / 1.51395 | 0.291804 / 0.226437 / 0.639173 | 0.187251 / 0.187251 / 0.187251 |
| M1->M2 seed 0 | source | C_2 | 0.877666 / 0.897769 / 0.949642 | 0.980185 / 0.9882 / 0.996805 | 0.0198148 / 0.0118003 / 0.0402078 | 0.661323 / 0.532262 / 1.48889 | 0.246088 / 0.193487 / 0.543809 | 0.18148 / 0.18148 / 0.18148 |
| M1->M2 seed 0 | source | C_no_edge | 0.868435 / 0.886187 / 0.9433 | 0.980894 / 0.988936 / 0.99706 | 0.0191058 / 0.011064 / 0.0391767 | 0.684557 / 0.55197 / 1.5002 | 0.295546 / 0.225906 / 0.650789 | 0.18152 / 0.18152 / 0.18152 |
| M1->M2 seed 0 | target | B_2 | 0.854617 / 0.878583 / 0.945374 | 0.968607 / 0.983048 / 0.995651 | 0.0313934 / 0.0169523 / 0.068666 | 0.751708 / 0.60889 / 1.60992 | 0.270887 / 0.197168 / 0.596408 | 0.179093 / 0.179093 / 0.179093 |
| M1->M2 seed 0 | target | B_no_edge | 0.839707 / 0.862267 / 0.936216 | 0.969279 / 0.983656 / 0.995886 | 0.0307209 / 0.0163436 / 0.0646427 | 0.767593 / 0.620522 / 1.66969 | 0.328388 / 0.246191 / 0.699574 | 0.187251 / 0.187251 / 0.187251 |
| M1->M2 seed 0 | target | C_2 | 0.857039 / 0.882943 / 0.946567 | 0.972083 / 0.984831 / 0.995814 | 0.0279168 / 0.015169 / 0.0613992 | 0.747618 / 0.607716 / 1.60589 | 0.261236 / 0.193256 / 0.56695 | 0.18148 / 0.18148 / 0.18148 |
| M1->M2 seed 0 | target | C_no_edge | 0.843844 / 0.865206 / 0.933912 | 0.972398 / 0.984991 / 0.996086 | 0.0276019 / 0.0150088 / 0.057094 | 0.770595 / 0.622722 / 1.66366 | 0.319708 / 0.242626 / 0.677817 | 0.18152 / 0.18152 / 0.18152 |
| M1->M2 seed 1 | source | B_2 | 0.85006 / 0.862924 / 0.959208 | 0.96821 / 0.979309 / 0.995767 | 0.0317903 / 0.0206909 / 0.0634597 | 0.711384 / 0.645206 / 1.38376 | 0.268631 / 0.212996 / 0.574034 | 0.21877 / 0.21877 / 0.21877 |
| M1->M2 seed 1 | source | B_no_edge | 0.854502 / 0.87141 / 0.960059 | 0.968306 / 0.980187 / 0.995577 | 0.0316939 / 0.019813 / 0.0649819 | 0.744357 / 0.662312 / 1.46504 | 0.316083 / 0.253831 / 0.68897 | 0.23633 / 0.23633 / 0.23633 |
| M1->M2 seed 1 | source | C_2 | 0.84463 / 0.860349 / 0.94581 | 0.96818 / 0.979148 / 0.994182 | 0.0318195 / 0.0208525 / 0.0640629 | 0.712243 / 0.644604 / 1.37901 | 0.277618 / 0.215511 / 0.610118 | 0.209522 / 0.209522 / 0.209522 |
| M1->M2 seed 1 | source | C_no_edge | 0.848933 / 0.868892 / 0.948084 | 0.968397 / 0.980897 / 0.995058 | 0.0316034 / 0.0191028 / 0.0653869 | 0.753232 / 0.66471 / 1.4851 | 0.314166 / 0.237502 / 0.717609 | 0.236003 / 0.236003 / 0.236003 |
| M1->M2 seed 1 | target | B_2 | 0.811951 / 0.833449 / 0.940259 | 0.949698 / 0.971085 / 0.992396 | 0.0503019 / 0.0289153 / 0.113802 | 0.732379 / 0.610527 / 1.51706 | 0.291633 / 0.228469 / 0.635025 | 0.21877 / 0.21877 / 0.21877 |
| M1->M2 seed 1 | target | B_no_edge | 0.818788 / 0.848158 / 0.938315 | 0.951163 / 0.972253 / 0.991995 | 0.048837 / 0.0277473 / 0.107356 | 0.787039 / 0.652573 / 1.6307 | 0.341749 / 0.263416 / 0.754168 | 0.23633 / 0.23633 / 0.23633 |
| M1->M2 seed 1 | target | C_2 | 0.817429 / 0.837616 / 0.937544 | 0.955208 / 0.974386 / 0.992225 | 0.0447924 / 0.0256143 / 0.0927709 | 0.742733 / 0.616054 / 1.53976 | 0.280411 / 0.220089 / 0.603678 | 0.209522 / 0.209522 / 0.209522 |
| M1->M2 seed 1 | target | C_no_edge | 0.824344 / 0.852759 / 0.93611 | 0.955629 / 0.975568 / 0.992731 | 0.0443714 / 0.0244321 / 0.0921578 | 0.80827 / 0.671001 / 1.67745 | 0.329249 / 0.246777 / 0.716564 | 0.236003 / 0.236003 / 0.236003 |
| M1->M2 seed 2 | source | B_2 | 0.839704 / 0.854315 / 0.942667 | 0.968909 / 0.98241 / 0.996286 | 0.031091 / 0.0175902 / 0.063414 | 0.659233 / 0.570109 / 1.29164 | 0.249341 / 0.191742 / 0.521672 | 0.149122 / 0.149122 / 0.149122 |
| M1->M2 seed 2 | source | B_no_edge | 0.835122 / 0.852787 / 0.937799 | 0.968869 / 0.982296 / 0.996436 | 0.0311315 / 0.0177039 / 0.0627844 | 0.709397 / 0.611301 / 1.39177 | 0.297883 / 0.224722 / 0.657767 | 0.167007 / 0.167007 / 0.167007 |
| M1->M2 seed 2 | source | C_2 | 0.828434 / 0.843542 / 0.923153 | 0.967172 / 0.979907 / 0.994275 | 0.0328284 / 0.020093 / 0.0643221 | 0.679776 / 0.592485 / 1.3152 | 0.269637 / 0.214978 / 0.560333 | 0.154627 / 0.154627 / 0.154627 |
| M1->M2 seed 2 | source | C_no_edge | 0.827285 / 0.845137 / 0.923725 | 0.968164 / 0.980565 / 0.994937 | 0.0318362 / 0.0194355 / 0.0627875 | 0.722635 / 0.631498 / 1.40376 | 0.310308 / 0.242037 / 0.676551 | 0.172121 / 0.172121 / 0.172121 |
| M1->M2 seed 2 | target | B_2 | 0.803709 / 0.827875 / 0.921448 | 0.949822 / 0.974211 / 0.99308 | 0.0501779 / 0.0257894 / 0.12249 | 0.681645 / 0.579188 / 1.38403 | 0.281373 / 0.222827 / 0.589585 | 0.149122 / 0.149122 / 0.149122 |
| M1->M2 seed 2 | target | B_no_edge | 0.793457 / 0.815847 / 0.91372 | 0.950834 / 0.973713 / 0.992586 | 0.0491661 / 0.0262871 / 0.118027 | 0.726931 / 0.614601 / 1.45338 | 0.331234 / 0.256033 / 0.682708 | 0.167007 / 0.167007 / 0.167007 |
| M1->M2 seed 2 | target | C_2 | 0.803304 / 0.826305 / 0.914217 | 0.9528 / 0.97442 / 0.992966 | 0.0472003 / 0.0255801 / 0.109792 | 0.695584 / 0.58523 / 1.40443 | 0.28803 / 0.227382 / 0.617025 | 0.154627 / 0.154627 / 0.154627 |
| M1->M2 seed 2 | target | C_no_edge | 0.796194 / 0.819839 / 0.912682 | 0.95468 / 0.976307 / 0.992672 | 0.04532 / 0.0236934 / 0.100544 | 0.737984 / 0.619663 / 1.46864 | 0.325704 / 0.251056 / 0.713875 | 0.172121 / 0.172121 / 0.172121 |
| M1->M3 seed 0 | source | B_2 | 0.881575 / 0.898562 / 0.957702 | 0.9796 / 0.987804 / 0.997071 | 0.0204004 / 0.0121956 / 0.040874 | 0.659325 / 0.525163 / 1.45772 | 0.244978 / 0.187481 / 0.530941 | 0.171622 / 0.171622 / 0.171622 |
| M1->M3 seed 0 | source | B_no_edge | 0.872538 / 0.889496 / 0.951489 | 0.981134 / 0.989083 / 0.997446 | 0.0188659 / 0.0109167 / 0.0374425 | 0.6774 / 0.543951 / 1.47713 | 0.287006 / 0.224134 / 0.628054 | 0.179008 / 0.179008 / 0.179008 |
| M1->M3 seed 0 | source | C_2 | 0.846587 / 0.864239 / 0.917871 | 0.979527 / 0.987067 / 0.995947 | 0.0204727 / 0.012933 / 0.0412256 | 0.63025 / 0.509246 / 1.39684 | 0.246257 / 0.196283 / 0.51914 | 0.165628 / 0.165628 / 0.165628 |
| M1->M3 seed 0 | source | C_no_edge | 0.838905 / 0.853072 / 0.912639 | 0.979995 / 0.987284 / 0.996458 | 0.0200045 / 0.0127164 / 0.0414024 | 0.647023 / 0.520636 / 1.42973 | 0.290321 / 0.217812 / 0.627925 | 0.16966 / 0.16966 / 0.16966 |
| M1->M3 seed 0 | target | B_2 | 0.769057 / 0.814794 / 0.940879 | 0.912084 / 0.959366 / 0.992274 | 0.0879157 / 0.0406336 / 0.22384 | 0.856778 / 0.662809 / 1.81783 | 0.391012 / 0.269962 / 0.907931 | 0.171622 / 0.171622 / 0.171622 |
| M1->M3 seed 0 | target | B_no_edge | 0.74995 / 0.792911 / 0.918089 | 0.913338 / 0.960987 / 0.992993 | 0.0866623 / 0.0390129 / 0.209524 | 0.866417 / 0.666552 / 1.83339 | 0.430151 / 0.291612 / 1.01311 | 0.179008 / 0.179008 / 0.179008 |
| M1->M3 seed 0 | target | C_2 | 0.766288 / 0.805592 / 0.913521 | 0.932661 / 0.970285 / 0.993561 | 0.0673393 / 0.0297148 / 0.151839 | 0.853305 / 0.665421 / 1.81603 | 0.357357 / 0.253545 / 0.82558 | 0.165628 / 0.165628 / 0.165628 |
| M1->M3 seed 0 | target | C_no_edge | 0.755463 / 0.789953 / 0.899967 | 0.932495 / 0.970129 / 0.99363 | 0.0675048 / 0.0298711 / 0.155158 | 0.886341 / 0.682273 / 1.87973 | 0.390129 / 0.270885 / 0.892777 | 0.16966 / 0.16966 / 0.16966 |
| M1->M3 seed 1 | source | B_2 | 0.850873 / 0.863837 / 0.95741 | 0.968017 / 0.979335 / 0.99565 | 0.0319831 / 0.0206654 / 0.0647617 | 0.714968 / 0.646216 / 1.39127 | 0.270421 / 0.20466 / 0.584597 | 0.222583 / 0.222583 / 0.222583 |
| M1->M3 seed 1 | source | B_no_edge | 0.854136 / 0.871209 / 0.958297 | 0.968142 / 0.979663 / 0.99553 | 0.0318581 / 0.0203375 / 0.0657724 | 0.749881 / 0.671774 / 1.47243 | 0.321772 / 0.255861 / 0.710555 | 0.239052 / 0.239052 / 0.239052 |
| M1->M3 seed 1 | source | C_2 | 0.824665 / 0.840869 / 0.924779 | 0.966428 / 0.977023 / 0.993986 | 0.0335715 / 0.0229765 / 0.0645666 | 0.712142 / 0.635287 / 1.39228 | 0.285256 / 0.214285 / 0.625461 | 0.219597 / 0.219597 / 0.219597 |
| M1->M3 seed 1 | source | C_no_edge | 0.825722 / 0.842882 / 0.925597 | 0.966147 / 0.978327 / 0.993882 | 0.0338528 / 0.0216731 / 0.0695765 | 0.744001 / 0.643538 / 1.47234 | 0.315705 / 0.239262 / 0.703753 | 0.23221 / 0.23221 / 0.23221 |
| M1->M3 seed 1 | target | B_2 | 0.691539 / 0.736852 / 0.900943 | 0.869279 / 0.935157 / 0.985177 | 0.130721 / 0.0648435 / 0.334422 | 0.848991 / 0.700619 / 1.75261 | 0.366544 / 0.28769 / 0.786765 | 0.222583 / 0.222583 / 0.222583 |
| M1->M3 seed 1 | target | B_no_edge | 0.698863 / 0.744845 / 0.905105 | 0.86924 / 0.932925 / 0.984564 | 0.13076 / 0.0670755 / 0.345517 | 0.925895 / 0.763978 / 1.9522 | 0.42307 / 0.33145 / 0.906177 | 0.239052 / 0.239052 / 0.239052 |
| M1->M3 seed 1 | target | C_2 | 0.708996 / 0.749508 / 0.892238 | 0.887122 / 0.947296 / 0.987774 | 0.112878 / 0.0527037 / 0.294496 | 0.912064 / 0.739431 / 1.88613 | 0.359843 / 0.27692 / 0.779395 | 0.219597 / 0.219597 / 0.219597 |
| M1->M3 seed 1 | target | C_no_edge | 0.714331 / 0.754583 / 0.898905 | 0.888384 / 0.947863 / 0.988131 | 0.111616 / 0.0521366 / 0.283777 | 0.99373 / 0.792431 / 2.09886 | 0.382888 / 0.301864 / 0.839736 | 0.23221 / 0.23221 / 0.23221 |
| M1->M3 seed 2 | source | B_2 | 0.838159 / 0.852641 / 0.94103 | 0.968599 / 0.982277 / 0.99618 | 0.0314014 / 0.0177235 / 0.0640786 | 0.665607 / 0.57982 / 1.31212 | 0.256164 / 0.20252 / 0.529081 | 0.14595 / 0.14595 / 0.14595 |
| M1->M3 seed 2 | source | B_no_edge | 0.83384 / 0.851407 / 0.937332 | 0.968712 / 0.982123 / 0.996303 | 0.0312879 / 0.0178775 / 0.0631973 | 0.717492 / 0.621115 / 1.39775 | 0.306861 / 0.238601 / 0.673759 | 0.166979 / 0.166979 / 0.166979 |
| M1->M3 seed 2 | source | C_2 | 0.809056 / 0.822166 / 0.904716 | 0.965352 / 0.977948 / 0.993551 | 0.0346477 / 0.0220517 / 0.0697815 | 0.653578 / 0.571534 / 1.28657 | 0.260219 / 0.201173 / 0.55831 | 0.142691 / 0.142691 / 0.142691 |
| M1->M3 seed 2 | source | C_no_edge | 0.803944 / 0.817776 / 0.900034 | 0.965715 / 0.97877 / 0.99379 | 0.0342848 / 0.0212305 / 0.0684567 | 0.718379 / 0.637115 / 1.39381 | 0.322562 / 0.24935 / 0.706606 | 0.168349 / 0.168349 / 0.168349 |
| M1->M3 seed 2 | target | B_2 | 0.665609 / 0.704347 / 0.887627 | 0.845666 / 0.926531 / 0.986982 | 0.154334 / 0.0734687 / 0.408003 | 0.781865 / 0.641374 / 1.61225 | 0.442216 / 0.340428 / 0.947548 | 0.14595 / 0.14595 / 0.14595 |
| M1->M3 seed 2 | target | B_no_edge | 0.647806 / 0.690275 / 0.870554 | 0.845112 / 0.929267 / 0.984834 | 0.154888 / 0.0707327 / 0.403225 | 0.83214 / 0.694353 / 1.73638 | 0.47876 / 0.364982 / 1.00802 | 0.166979 / 0.166979 / 0.166979 |
| M1->M3 seed 2 | target | C_2 | 0.682133 / 0.725042 / 0.879623 | 0.867061 / 0.941511 / 0.988903 | 0.132939 / 0.0584893 / 0.350002 | 0.815916 / 0.665524 / 1.70796 | 0.42643 / 0.320099 / 0.882635 | 0.142691 / 0.142691 / 0.142691 |
| M1->M3 seed 2 | target | C_no_edge | 0.666558 / 0.706588 / 0.861186 | 0.868676 / 0.94188 / 0.988171 | 0.131324 / 0.0581198 / 0.339489 | 0.871433 / 0.709326 / 1.84783 | 0.474784 / 0.346204 / 1.00322 | 0.168349 / 0.168349 / 0.168349 |
| M2->M0 seed 0 | source | B_2 | 0.831421 / 0.852697 / 0.931284 | 0.959042 / 0.974898 / 0.991982 | 0.0409579 / 0.0251018 / 0.0830586 | 0.60294 / 0.527125 / 1.17908 | 0.243281 / 0.189816 / 0.512828 | 0.101197 / 0.101197 / 0.101197 |
| M2->M0 seed 0 | source | B_no_edge | 0.824951 / 0.852495 / 0.929857 | 0.956233 / 0.974999 / 0.992482 | 0.0437672 / 0.0250005 / 0.0955087 | 0.658418 / 0.582437 / 1.29919 | 0.281783 / 0.216263 / 0.575755 | 0.108235 / 0.108235 / 0.108235 |
| M2->M0 seed 0 | source | C_2 | 0.824643 / 0.850657 / 0.937964 | 0.95239 / 0.972496 / 0.99223 | 0.0476102 / 0.0275039 / 0.100673 | 0.610353 / 0.543837 / 1.19812 | 0.248174 / 0.189586 / 0.5249 | 0.0956463 / 0.0956463 / 0.0956463 |
| M2->M0 seed 0 | source | C_no_edge | 0.81951 / 0.852687 / 0.932405 | 0.950292 / 0.971814 / 0.993199 | 0.0497079 / 0.0281858 / 0.111097 | 0.658685 / 0.580094 / 1.28509 | 0.286778 / 0.219937 / 0.580137 | 0.0992335 / 0.0992335 / 0.0992335 |
| M2->M0 seed 0 | target | B_2 | 0.841501 / 0.851691 / 0.910308 | 0.970818 / 0.978341 / 0.992624 | 0.0291816 / 0.0216592 / 0.0559508 | 0.639942 / 0.55696 / 1.31378 | 0.249765 / 0.206142 / 0.521285 | 0.101197 / 0.101197 / 0.101197 |
| M2->M0 seed 0 | target | B_no_edge | 0.845146 / 0.860172 / 0.917698 | 0.969993 / 0.979122 / 0.993168 | 0.0300073 / 0.0208784 / 0.0595414 | 0.695492 / 0.597515 / 1.41806 | 0.274199 / 0.223901 / 0.563722 | 0.108235 / 0.108235 / 0.108235 |
| M2->M0 seed 0 | target | C_2 | 0.872585 / 0.884659 / 0.94205 | 0.977254 / 0.983511 / 0.996426 | 0.0227465 / 0.016489 / 0.0440086 | 0.661668 / 0.568231 / 1.34154 | 0.205397 / 0.169713 / 0.414652 | 0.0956463 / 0.0956463 / 0.0956463 |
| M2->M0 seed 0 | target | C_no_edge | 0.870889 / 0.885289 / 0.943028 | 0.977124 / 0.984162 / 0.996581 | 0.0228761 / 0.0158377 / 0.0459107 | 0.713893 / 0.618662 / 1.43249 | 0.228344 / 0.183246 / 0.476973 | 0.0992335 / 0.0992335 / 0.0992335 |
| M2->M0 seed 1 | source | B_2 | 0.853459 / 0.870705 / 0.952306 | 0.962298 / 0.976603 / 0.993924 | 0.0377016 / 0.0233974 / 0.0778377 | 0.726609 / 0.62443 / 1.4468 | 0.367193 / 0.265845 / 0.815604 | 0.130252 / 0.130252 / 0.130252 |
| M2->M0 seed 1 | source | B_no_edge | 0.852512 / 0.873258 / 0.954069 | 0.960382 / 0.975536 / 0.994942 | 0.0396182 / 0.0244643 / 0.0832052 | 0.746594 / 0.645548 / 1.47287 | 0.398899 / 0.286889 / 0.8684 | 0.126598 / 0.126598 / 0.126598 |
| M2->M0 seed 1 | source | C_2 | 0.845474 / 0.864807 / 0.949549 | 0.957255 / 0.973577 / 0.99293 | 0.0427447 / 0.0264235 / 0.0883096 | 0.714703 / 0.612608 / 1.43361 | 0.377575 / 0.27799 / 0.793476 | 0.120413 / 0.120413 / 0.120413 |
| M2->M0 seed 1 | source | C_no_edge | 0.845356 / 0.866034 / 0.947871 | 0.956237 / 0.972175 / 0.993228 | 0.043763 / 0.0278246 / 0.0899571 | 0.747079 / 0.644649 / 1.47508 | 0.413343 / 0.30062 / 0.922145 | 0.121011 / 0.121011 / 0.121011 |
| M2->M0 seed 1 | target | B_2 | 0.872399 / 0.888053 / 0.948753 | 0.973714 / 0.980915 / 0.994154 | 0.0262861 / 0.0190846 / 0.0479047 | 0.747062 / 0.675616 / 1.40543 | 0.297751 / 0.191763 / 0.664193 | 0.130252 / 0.130252 / 0.130252 |
| M2->M0 seed 1 | target | B_no_edge | 0.871036 / 0.886093 / 0.9574 | 0.97231 / 0.98083 / 0.99583 | 0.0276905 / 0.0191703 / 0.0516153 | 0.756905 / 0.699778 / 1.41654 | 0.326467 / 0.219247 / 0.749991 | 0.126598 / 0.126598 / 0.126598 |
| M2->M0 seed 1 | target | C_2 | 0.878845 / 0.893895 / 0.958417 | 0.977141 / 0.984204 / 0.996359 | 0.0228586 / 0.0157964 / 0.0470959 | 0.73349 / 0.665352 / 1.37992 | 0.269343 / 0.178595 / 0.612007 | 0.120413 / 0.120413 / 0.120413 |
| M2->M0 seed 1 | target | C_no_edge | 0.879798 / 0.893773 / 0.96317 | 0.976207 / 0.98396 / 0.996646 | 0.0237934 / 0.0160401 / 0.0464605 | 0.766206 / 0.704687 / 1.43126 | 0.309829 / 0.209884 / 0.707294 | 0.121011 / 0.121011 / 0.121011 |
| M2->M0 seed 2 | source | B_2 | 0.797868 / 0.824058 / 0.911238 | 0.947266 / 0.968485 / 0.989303 | 0.0527341 / 0.0315155 / 0.113275 | 0.753113 / 0.624497 / 1.59619 | 0.39195 / 0.286932 / 0.884427 | 0.128506 / 0.128506 / 0.128506 |
| M2->M0 seed 2 | source | B_no_edge | 0.796396 / 0.825247 / 0.912112 | 0.945985 / 0.969805 / 0.990161 | 0.0540147 / 0.0301946 / 0.118391 | 0.804103 / 0.673228 / 1.70821 | 0.438911 / 0.310755 / 0.951455 | 0.136442 / 0.136442 / 0.136442 |
| M2->M0 seed 2 | source | C_2 | 0.789687 / 0.820122 / 0.911577 | 0.942884 / 0.967145 / 0.988724 | 0.0571161 / 0.0328546 / 0.123732 | 0.784757 / 0.660429 / 1.67949 | 0.434107 / 0.304715 / 0.987327 | 0.124946 / 0.124946 / 0.124946 |
| M2->M0 seed 2 | source | C_no_edge | 0.7854 / 0.816902 / 0.908061 | 0.939212 / 0.966293 / 0.990189 | 0.0607882 / 0.0337074 / 0.130358 | 0.83296 / 0.723883 / 1.75732 | 0.473341 / 0.342444 / 1.05515 | 0.126713 / 0.126713 / 0.126713 |
| M2->M0 seed 2 | target | B_2 | 0.830457 / 0.850022 / 0.90132 | 0.968726 / 0.975917 / 0.989254 | 0.0312736 / 0.0240834 / 0.0537104 | 0.60734 / 0.523326 / 1.28636 | 0.276947 / 0.217438 / 0.614808 | 0.128506 / 0.128506 / 0.128506 |
| M2->M0 seed 2 | target | B_no_edge | 0.827221 / 0.844526 / 0.90114 | 0.968746 / 0.976808 / 0.990335 | 0.0312543 / 0.0231921 / 0.0558491 | 0.620046 / 0.524854 / 1.29307 | 0.311611 / 0.239766 / 0.694691 | 0.136442 / 0.136442 / 0.136442 |
| M2->M0 seed 2 | target | C_2 | 0.846889 / 0.865126 / 0.919532 | 0.972822 / 0.98081 / 0.993291 | 0.0271783 / 0.0191895 / 0.0486342 | 0.627739 / 0.516358 / 1.30705 | 0.296222 / 0.220591 / 0.662125 | 0.124946 / 0.124946 / 0.124946 |
| M2->M0 seed 2 | target | C_no_edge | 0.846553 / 0.862315 / 0.925582 | 0.972185 / 0.981179 / 0.993427 | 0.0278151 / 0.0188207 / 0.0512646 | 0.654126 / 0.531164 / 1.36713 | 0.324649 / 0.236873 / 0.730758 | 0.126713 / 0.126713 / 0.126713 |
| M2->M1 seed 0 | source | B_2 | 0.832339 / 0.852711 / 0.932117 | 0.959586 / 0.975264 / 0.992179 | 0.0404142 / 0.024736 / 0.0817513 | 0.618897 / 0.543995 / 1.20564 | 0.247939 / 0.195481 / 0.517347 | 0.10578 / 0.10578 / 0.10578 |
| M2->M1 seed 0 | source | B_no_edge | 0.824403 / 0.852164 / 0.928386 | 0.956277 / 0.974942 / 0.99262 | 0.0437226 / 0.0250582 / 0.0958355 | 0.676182 / 0.593728 / 1.34886 | 0.288333 / 0.223139 / 0.592749 | 0.109562 / 0.109562 / 0.109562 |
| M2->M1 seed 0 | source | C_2 | 0.829143 / 0.852958 / 0.933254 | 0.956903 / 0.974583 / 0.992229 | 0.0430974 / 0.0254167 / 0.0898046 | 0.622758 / 0.554453 / 1.23427 | 0.255791 / 0.197874 / 0.514665 | 0.104793 / 0.104793 / 0.104793 |
| M2->M1 seed 0 | source | C_no_edge | 0.823756 / 0.854946 / 0.933137 | 0.953159 / 0.973212 / 0.992621 | 0.0468413 / 0.0267882 / 0.103467 | 0.673922 / 0.593737 / 1.3469 | 0.2935 / 0.229324 / 0.595046 | 0.106435 / 0.106435 / 0.106435 |
| M2->M1 seed 0 | target | B_2 | 0.840463 / 0.855515 / 0.927856 | 0.967924 / 0.979223 / 0.993965 | 0.0320759 / 0.0207774 / 0.0665299 | 0.575543 / 0.500152 / 1.13351 | 0.234697 / 0.187468 / 0.493717 | 0.10578 / 0.10578 / 0.10578 |
| M2->M1 seed 0 | target | B_no_edge | 0.83785 / 0.860304 / 0.927809 | 0.966014 / 0.980395 / 0.994555 | 0.0339856 / 0.0196051 / 0.0691639 | 0.629182 / 0.550944 / 1.25258 | 0.261503 / 0.219992 / 0.541089 | 0.109562 / 0.109562 / 0.109562 |
| M2->M1 seed 0 | target | C_2 | 0.856948 / 0.873113 / 0.950153 | 0.969874 / 0.980952 / 0.996184 | 0.0301263 / 0.0190483 / 0.0596803 | 0.594804 / 0.517746 / 1.16636 | 0.228157 / 0.173739 / 0.4754 | 0.104793 / 0.104793 / 0.104793 |
| M2->M1 seed 0 | target | C_no_edge | 0.852128 / 0.871229 / 0.948496 | 0.967596 / 0.981389 / 0.996845 | 0.0324043 / 0.0186108 / 0.0675829 | 0.638653 / 0.556999 / 1.28051 | 0.249189 / 0.196356 / 0.520093 | 0.106435 / 0.106435 / 0.106435 |
| M2->M1 seed 1 | source | B_2 | 0.853321 / 0.870111 / 0.952291 | 0.962302 / 0.976503 / 0.993932 | 0.0376981 / 0.0234968 / 0.0778855 | 0.73629 / 0.637848 / 1.46337 | 0.373927 / 0.270899 / 0.830581 | 0.137652 / 0.137652 / 0.137652 |
| M2->M1 seed 1 | source | B_no_edge | 0.852244 / 0.873162 / 0.953789 | 0.960525 / 0.97537 / 0.994894 | 0.0394752 / 0.02463 / 0.0832838 | 0.754824 / 0.656461 / 1.49533 | 0.402129 / 0.285607 / 0.862709 | 0.134172 / 0.134172 / 0.134172 |
| M2->M1 seed 1 | source | C_2 | 0.850255 / 0.866599 / 0.954878 | 0.959254 / 0.974171 / 0.993827 | 0.0407463 / 0.0258285 / 0.0838848 | 0.735689 / 0.634438 / 1.46443 | 0.383363 / 0.279886 / 0.831458 | 0.133685 / 0.133685 / 0.133685 |
| M2->M1 seed 1 | source | C_no_edge | 0.84883 / 0.868342 / 0.952537 | 0.957787 / 0.972479 / 0.994595 | 0.0422128 / 0.0275209 / 0.0898501 | 0.757914 / 0.663274 / 1.50533 | 0.413495 / 0.296 / 0.917325 | 0.136379 / 0.136379 / 0.136379 |
| M2->M1 seed 1 | target | B_2 | 0.878134 / 0.896556 / 0.961049 | 0.973061 / 0.983823 / 0.995265 | 0.026939 / 0.0161774 / 0.0530139 | 0.763683 / 0.672176 / 1.52705 | 0.323401 / 0.222237 / 0.757517 | 0.137652 / 0.137652 / 0.137652 |
| M2->M1 seed 1 | target | B_no_edge | 0.874439 / 0.897583 / 0.962234 | 0.971603 / 0.983807 / 0.996444 | 0.0283973 / 0.0161925 / 0.0577553 | 0.779492 / 0.699288 / 1.53637 | 0.342878 / 0.226603 / 0.83137 | 0.134172 / 0.134172 / 0.134172 |
| M2->M1 seed 1 | target | C_2 | 0.8811 / 0.899966 / 0.967639 | 0.973521 / 0.984817 / 0.996472 | 0.0264795 / 0.0151834 / 0.0554537 | 0.77777 / 0.701185 / 1.54424 | 0.313434 / 0.216783 / 0.733443 | 0.133685 / 0.133685 / 0.133685 |
| M2->M1 seed 1 | target | C_no_edge | 0.879181 / 0.899352 / 0.966338 | 0.97262 / 0.98453 / 0.99693 | 0.0273798 / 0.0154704 / 0.0558639 | 0.797152 / 0.722586 / 1.56039 | 0.33206 / 0.225323 / 0.814253 | 0.136379 / 0.136379 / 0.136379 |
| M2->M1 seed 2 | source | B_2 | 0.799754 / 0.826481 / 0.91327 | 0.947998 / 0.969328 / 0.989489 | 0.0520019 / 0.0306721 / 0.113168 | 0.739491 / 0.612629 / 1.55996 | 0.383523 / 0.281921 / 0.876078 | 0.128984 / 0.128984 / 0.128984 |
| M2->M1 seed 2 | source | B_no_edge | 0.797129 / 0.825207 / 0.912817 | 0.946188 / 0.969947 / 0.990189 | 0.0538121 / 0.0300531 / 0.11992 | 0.79207 / 0.666154 / 1.67297 | 0.429889 / 0.301864 / 0.938187 | 0.133817 / 0.133817 / 0.133817 |
| M2->M1 seed 2 | source | C_2 | 0.796391 / 0.823531 / 0.920263 | 0.944386 / 0.96776 / 0.989535 | 0.0556139 / 0.0322398 / 0.118208 | 0.758322 / 0.628835 / 1.62152 | 0.407793 / 0.28821 / 0.940432 | 0.129184 / 0.129184 / 0.129184 |
| M2->M1 seed 2 | source | C_no_edge | 0.792114 / 0.82095 / 0.916294 | 0.941359 / 0.967414 / 0.989787 | 0.0586414 / 0.0325861 / 0.127601 | 0.80182 / 0.6798 / 1.68526 | 0.446427 / 0.305509 / 0.987797 | 0.132182 / 0.132182 / 0.132182 |
| M2->M1 seed 2 | target | B_2 | 0.828465 / 0.852525 / 0.919228 | 0.962471 / 0.976605 / 0.99195 | 0.0375294 / 0.0233955 / 0.0737795 | 0.596044 / 0.498379 / 1.21021 | 0.335154 / 0.251983 / 0.732285 | 0.128984 / 0.128984 / 0.128984 |
| M2->M1 seed 2 | target | B_no_edge | 0.827552 / 0.851466 / 0.920926 | 0.962362 / 0.977297 / 0.992636 | 0.0376381 / 0.0227031 / 0.0744845 | 0.630515 / 0.518799 / 1.28719 | 0.374975 / 0.273676 / 0.857664 | 0.133817 / 0.133817 / 0.133817 |
| M2->M1 seed 2 | target | C_2 | 0.838173 / 0.85805 / 0.940804 | 0.96343 / 0.977331 / 0.994938 | 0.0365696 / 0.022669 / 0.073209 | 0.614772 / 0.51198 / 1.26062 | 0.339295 / 0.238293 / 0.7898 | 0.129184 / 0.129184 / 0.129184 |
| M2->M1 seed 2 | target | C_no_edge | 0.836142 / 0.856262 / 0.944984 | 0.962237 / 0.977678 / 0.995071 | 0.0377635 / 0.0223217 / 0.0753696 | 0.643587 / 0.527371 / 1.32889 | 0.374944 / 0.260831 / 0.889648 | 0.132182 / 0.132182 / 0.132182 |
| M2->M3 seed 0 | source | B_2 | 0.832065 / 0.852262 / 0.930571 | 0.958972 / 0.974888 / 0.992183 | 0.0410276 / 0.0251118 / 0.0850065 | 0.626379 / 0.553952 / 1.22838 | 0.254673 / 0.20099 / 0.519928 | 0.10426 / 0.10426 / 0.10426 |
| M2->M3 seed 0 | source | B_no_edge | 0.824267 / 0.852671 / 0.929539 | 0.955828 / 0.974734 / 0.992604 | 0.0441716 / 0.0252658 / 0.0964451 | 0.690082 / 0.607243 / 1.37 | 0.298521 / 0.230536 / 0.603221 | 0.110559 / 0.110559 / 0.110559 |
| M2->M3 seed 0 | source | C_2 | 0.808437 / 0.824894 / 0.90671 | 0.958411 / 0.972551 / 0.990626 | 0.0415894 / 0.0274489 / 0.0785378 | 0.590735 / 0.51858 / 1.18044 | 0.251725 / 0.199784 / 0.520948 | 0.104785 / 0.104785 / 0.104785 |
| M2->M3 seed 0 | source | C_no_edge | 0.797492 / 0.819499 / 0.898627 | 0.955835 / 0.971732 / 0.990924 | 0.0441654 / 0.0282676 / 0.0918356 | 0.651123 / 0.583853 / 1.29661 | 0.292717 / 0.233243 / 0.587825 | 0.111618 / 0.111618 / 0.111618 |
| M2->M3 seed 0 | target | B_2 | 0.720584 / 0.770744 / 0.913387 | 0.887235 / 0.943786 / 0.986792 | 0.112765 / 0.0562143 / 0.273974 | 0.700905 / 0.578231 / 1.39005 | 0.379307 / 0.306416 / 0.802301 | 0.10426 / 0.10426 / 0.10426 |
| M2->M3 seed 0 | target | B_no_edge | 0.709073 / 0.761196 / 0.91758 | 0.878099 / 0.94013 / 0.987599 | 0.121901 / 0.05987 / 0.297509 | 0.765256 / 0.647617 / 1.49615 | 0.43001 / 0.32676 / 0.944058 | 0.110559 / 0.110559 / 0.110559 |
| M2->M3 seed 0 | target | C_2 | 0.728104 / 0.7705 / 0.901398 | 0.901556 / 0.951127 / 0.989149 | 0.0984442 / 0.0488729 / 0.223556 | 0.687136 / 0.570847 / 1.34854 | 0.345725 / 0.289146 / 0.734219 | 0.104785 / 0.104785 / 0.104785 |
| M2->M3 seed 0 | target | C_no_edge | 0.714294 / 0.760021 / 0.898884 | 0.896781 / 0.947408 / 0.989227 | 0.103219 / 0.0525923 / 0.237691 | 0.752 / 0.62538 / 1.4828 | 0.395164 / 0.319529 / 0.849907 | 0.111618 / 0.111618 / 0.111618 |
| M2->M3 seed 1 | source | B_2 | 0.853018 / 0.869518 / 0.951911 | 0.962438 / 0.976441 / 0.994033 | 0.0375624 / 0.0235592 / 0.0781174 | 0.727387 / 0.633141 / 1.44487 | 0.366548 / 0.258898 / 0.819299 | 0.134466 / 0.134466 / 0.134466 |
| M2->M3 seed 1 | source | B_no_edge | 0.852877 / 0.874105 / 0.954586 | 0.960348 / 0.975491 / 0.994839 | 0.0396524 / 0.0245091 / 0.082718 | 0.749733 / 0.645665 / 1.49307 | 0.400313 / 0.286897 / 0.885999 | 0.132623 / 0.132623 / 0.132623 |
| M2->M3 seed 1 | source | C_2 | 0.83446 / 0.852035 / 0.927636 | 0.961209 / 0.975816 / 0.992304 | 0.0387912 / 0.0241837 / 0.0796861 | 0.713407 / 0.6144 / 1.41463 | 0.359789 / 0.255993 / 0.817189 | 0.134879 / 0.134879 / 0.134879 |
| M2->M3 seed 1 | source | C_no_edge | 0.83599 / 0.85795 / 0.928461 | 0.960535 / 0.975564 / 0.992885 | 0.0394646 / 0.0244362 / 0.083774 | 0.729363 / 0.613336 / 1.46454 | 0.394092 / 0.271721 / 0.909691 | 0.130212 / 0.130212 / 0.130212 |
| M2->M3 seed 1 | target | B_2 | 0.746742 / 0.788038 / 0.917208 | 0.89397 / 0.946506 / 0.986183 | 0.10603 / 0.0534939 / 0.257162 | 0.762336 / 0.614704 / 1.64551 | 0.478811 / 0.356769 / 1.0954 | 0.134466 / 0.134466 / 0.134466 |
| M2->M3 seed 1 | target | B_no_edge | 0.73611 / 0.778143 / 0.91768 | 0.88449 / 0.942243 / 0.985789 | 0.11551 / 0.0577565 / 0.290527 | 0.766238 / 0.617352 / 1.65922 | 0.519039 / 0.414794 / 1.12873 | 0.132623 / 0.132623 / 0.132623 |
| M2->M3 seed 1 | target | C_2 | 0.75789 / 0.794081 / 0.909518 | 0.910293 / 0.954365 / 0.988805 | 0.0897066 / 0.0456345 / 0.188393 | 0.787249 / 0.615578 / 1.72603 | 0.448535 / 0.326745 / 0.985754 | 0.134879 / 0.134879 / 0.134879 |
| M2->M3 seed 1 | target | C_no_edge | 0.751547 / 0.7876 / 0.908746 | 0.9063 / 0.951668 / 0.988133 | 0.0936999 / 0.0483323 / 0.194085 | 0.783275 / 0.599525 / 1.74048 | 0.478501 / 0.364321 / 1.10762 | 0.130212 / 0.130212 / 0.130212 |
| M2->M3 seed 2 | source | B_2 | 0.799016 / 0.825202 / 0.912968 | 0.947212 / 0.968884 / 0.989453 | 0.0527882 / 0.0311161 / 0.114222 | 0.758905 / 0.618704 / 1.61112 | 0.399046 / 0.28516 / 0.904166 | 0.129728 / 0.129728 / 0.129728 |
| M2->M3 seed 2 | source | B_no_edge | 0.795218 / 0.824601 / 0.910787 | 0.945564 / 0.968988 / 0.990144 | 0.054436 / 0.0310119 / 0.120422 | 0.812623 / 0.678822 / 1.71431 | 0.446771 / 0.312852 / 0.975394 | 0.135779 / 0.135779 / 0.135779 |
| M2->M3 seed 2 | source | C_2 | 0.787398 / 0.813005 / 0.895576 | 0.948817 / 0.968876 / 0.98833 | 0.0511828 / 0.0311244 / 0.107417 | 0.73211 / 0.592269 / 1.56555 | 0.384541 / 0.272195 / 0.860741 | 0.13151 / 0.13151 / 0.13151 |
| M2->M3 seed 2 | source | C_no_edge | 0.781279 / 0.806119 / 0.889874 | 0.947539 / 0.968996 / 0.989241 | 0.0524609 / 0.0310044 / 0.10986 | 0.787701 / 0.64052 / 1.67003 | 0.434199 / 0.30988 / 0.965019 | 0.131812 / 0.131812 / 0.131812 |
| M2->M3 seed 2 | target | B_2 | 0.665417 / 0.713125 / 0.86686 | 0.860768 / 0.930796 / 0.98157 | 0.139232 / 0.0692044 / 0.352423 | 0.895428 / 0.74326 / 1.84181 | 0.603041 / 0.435868 / 1.34164 | 0.129728 / 0.129728 / 0.129728 |
| M2->M3 seed 2 | target | B_no_edge | 0.659807 / 0.709587 / 0.869207 | 0.855557 / 0.925809 / 0.982007 | 0.144443 / 0.0741912 / 0.343455 | 0.949933 / 0.785876 / 1.9148 | 0.643226 / 0.495272 / 1.44336 | 0.135779 / 0.135779 / 0.135779 |
| M2->M3 seed 2 | target | C_2 | 0.681506 / 0.727599 / 0.868443 | 0.876018 / 0.93997 / 0.98334 | 0.123982 / 0.0600296 / 0.308772 | 0.892721 / 0.719664 / 1.82865 | 0.56316 / 0.401864 / 1.2917 | 0.13151 / 0.13151 / 0.13151 |
| M2->M3 seed 2 | target | C_no_edge | 0.675832 / 0.725498 / 0.867261 | 0.873432 / 0.937953 / 0.984582 | 0.126568 / 0.0620474 / 0.291079 | 0.963202 / 0.794586 / 1.95009 | 0.615835 / 0.444328 / 1.37256 | 0.131812 / 0.131812 / 0.131812 |
| M3->M0 seed 0 | source | B_2 | 0.749145 / 0.788585 / 0.890391 | 0.922858 / 0.964426 / 0.99007 | 0.0771415 / 0.0355738 / 0.17077 | 0.842614 / 0.692623 / 1.72386 | 0.361559 / 0.263887 / 0.798231 | 0.039213 / 0.039213 / 0.039213 |
| M3->M0 seed 0 | source | B_no_edge | 0.733503 / 0.769864 / 0.877327 | 0.920415 / 0.962317 / 0.990459 | 0.0795854 / 0.0376831 / 0.182322 | 0.854177 / 0.710427 / 1.72835 | 0.387947 / 0.284599 / 0.856648 | 0.0478969 / 0.0478969 / 0.0478969 |
| M3->M0 seed 0 | source | C_2 | 0.739049 / 0.780945 / 0.890609 | 0.91342 / 0.958439 / 0.989576 | 0.0865796 / 0.0415607 / 0.209312 | 0.834948 / 0.710206 / 1.67268 | 0.37832 / 0.278615 / 0.835377 | 0.060026 / 0.060026 / 0.060026 |
| M3->M0 seed 0 | source | C_no_edge | 0.730459 / 0.770246 / 0.883076 | 0.911649 / 0.959518 / 0.989178 | 0.0883507 / 0.0404824 / 0.217497 | 0.869384 / 0.731843 / 1.74414 | 0.412436 / 0.315117 / 0.908289 | 0.065 / 0.065 / 0.065 |
| M3->M0 seed 0 | target | B_2 | 0.76912 / 0.780274 / 0.848793 | 0.972276 / 0.978956 / 0.990117 | 0.0277239 / 0.0210438 / 0.0520576 | 0.631859 / 0.547565 / 1.29505 | 0.269429 / 0.230851 / 0.55073 | 0.039213 / 0.039213 / 0.039213 |
| M3->M0 seed 0 | target | B_no_edge | 0.738252 / 0.748339 / 0.829828 | 0.962669 / 0.967092 / 0.988327 | 0.0373307 / 0.0329077 / 0.0681615 | 0.637071 / 0.562138 / 1.3107 | 0.293383 / 0.239781 / 0.608929 | 0.0478969 / 0.0478969 / 0.0478969 |
| M3->M0 seed 0 | target | C_2 | 0.868907 / 0.872388 / 0.939321 | 0.986372 / 0.990693 / 0.99572 | 0.0136283 / 0.00930665 / 0.0242915 | 0.685189 / 0.587783 / 1.43248 | 0.174354 / 0.126074 / 0.383663 | 0.060026 / 0.060026 / 0.060026 |
| M3->M0 seed 0 | target | C_no_edge | 0.848672 / 0.852468 / 0.925934 | 0.985755 / 0.990453 / 0.996281 | 0.0142449 / 0.00954723 / 0.0270202 | 0.705505 / 0.613136 / 1.47322 | 0.189306 / 0.148163 / 0.400954 | 0.065 / 0.065 / 0.065 |
| M3->M0 seed 1 | source | B_2 | 0.787851 / 0.827578 / 0.922523 | 0.928324 / 0.96696 / 0.992402 | 0.0716764 / 0.0330402 / 0.158193 | 0.939561 / 0.761572 / 2.02426 | 0.441886 / 0.32964 / 0.956591 | 0.0414809 / 0.0414809 / 0.0414809 |
| M3->M0 seed 1 | source | B_no_edge | 0.782057 / 0.818311 / 0.917157 | 0.926852 / 0.964691 / 0.990891 | 0.0731476 / 0.0353089 / 0.163512 | 0.96085 / 0.779507 / 2.0366 | 0.480579 / 0.361885 / 1.03521 | 0.0424425 / 0.0424425 / 0.0424425 |
| M3->M0 seed 1 | source | C_2 | 0.787555 / 0.826009 / 0.940197 | 0.921126 / 0.962773 / 0.991505 | 0.0788739 / 0.037227 / 0.176114 | 0.93031 / 0.765526 / 1.97765 | 0.436385 / 0.327019 / 0.955397 | 0.0356449 / 0.0356449 / 0.0356449 |
| M3->M0 seed 1 | source | C_no_edge | 0.781628 / 0.822569 / 0.93043 | 0.918939 / 0.959713 / 0.990086 | 0.081061 / 0.0402867 / 0.182953 | 0.940596 / 0.798508 / 1.99418 | 0.470992 / 0.349199 / 1.03246 | 0.0295521 / 0.0295521 / 0.0295521 |
| M3->M0 seed 1 | target | B_2 | 0.837746 / 0.849511 / 0.909467 | 0.978507 / 0.985772 / 0.994315 | 0.0214935 / 0.0142275 / 0.0376941 | 0.59194 / 0.502709 / 1.18131 | 0.312404 / 0.251945 / 0.654666 | 0.0414809 / 0.0414809 / 0.0414809 |
| M3->M0 seed 1 | target | B_no_edge | 0.819176 / 0.833486 / 0.894462 | 0.975835 / 0.984953 / 0.99432 | 0.0241646 / 0.0150475 / 0.0432588 | 0.609687 / 0.523037 / 1.20669 | 0.351378 / 0.297349 / 0.736334 | 0.0424425 / 0.0424425 / 0.0424425 |
| M3->M0 seed 1 | target | C_2 | 0.885151 / 0.896351 / 0.94932 | 0.987853 / 0.992374 / 0.997463 | 0.0121472 / 0.00762579 / 0.0223844 | 0.620739 / 0.535978 / 1.23293 | 0.207198 / 0.159865 / 0.447213 | 0.0356449 / 0.0356449 / 0.0356449 |
| M3->M0 seed 1 | target | C_no_edge | 0.880568 / 0.894762 / 0.944843 | 0.987573 / 0.992424 / 0.997538 | 0.0124272 / 0.00757589 / 0.0225789 | 0.640776 / 0.553276 / 1.27681 | 0.248689 / 0.188399 / 0.564502 | 0.0295521 / 0.0295521 / 0.0295521 |
| M3->M0 seed 2 | source | B_2 | 0.64332 / 0.690269 / 0.876604 | 0.871616 / 0.936967 / 0.983198 | 0.128384 / 0.0630331 / 0.329972 | 0.869828 / 0.728253 / 1.79787 | 0.469935 / 0.365782 / 1.02512 | 0.10723 / 0.10723 / 0.10723 |
| M3->M0 seed 2 | source | B_no_edge | 0.638573 / 0.680664 / 0.872134 | 0.869533 / 0.935535 / 0.983454 | 0.130467 / 0.0644646 / 0.32802 | 0.951472 / 0.777236 / 1.95116 | 0.522384 / 0.384964 / 1.13668 | 0.122626 / 0.122626 / 0.122626 |
| M3->M0 seed 2 | source | C_2 | 0.634161 / 0.690377 / 0.88158 | 0.855562 / 0.930316 / 0.981485 | 0.144438 / 0.0696839 / 0.367956 | 0.859464 / 0.717213 / 1.80973 | 0.51436 / 0.412705 / 1.06971 | 0.10079 / 0.10079 / 0.10079 |
| M3->M0 seed 2 | source | C_no_edge | 0.63122 / 0.689865 / 0.873017 | 0.854232 / 0.932807 / 0.982364 | 0.145768 / 0.0671932 / 0.393054 | 0.932206 / 0.771195 / 1.89706 | 0.567503 / 0.451988 / 1.19892 | 0.106103 / 0.106103 / 0.106103 |
| M3->M0 seed 2 | target | B_2 | 0.725579 / 0.742812 / 0.825024 | 0.952455 / 0.964528 / 0.983863 | 0.0475453 / 0.0354722 / 0.0959708 | 0.58464 / 0.520807 / 1.1807 | 0.265006 / 0.22499 / 0.555642 | 0.10723 / 0.10723 / 0.10723 |
| M3->M0 seed 2 | target | B_no_edge | 0.724553 / 0.742447 / 0.821937 | 0.942266 / 0.952993 / 0.981579 | 0.0577337 / 0.047007 / 0.109648 | 0.725404 / 0.6516 / 1.42296 | 0.345022 / 0.283426 / 0.751608 | 0.122626 / 0.122626 / 0.122626 |
| M3->M0 seed 2 | target | C_2 | 0.830336 / 0.848474 / 0.928283 | 0.974142 / 0.985572 / 0.995309 | 0.0258578 / 0.014428 / 0.0601497 | 0.646733 / 0.577718 / 1.29676 | 0.20534 / 0.150639 / 0.465317 | 0.10079 / 0.10079 / 0.10079 |
| M3->M0 seed 2 | target | C_no_edge | 0.825923 / 0.84338 / 0.936709 | 0.97459 / 0.98627 / 0.995774 | 0.0254095 / 0.0137304 / 0.0598161 | 0.734072 / 0.656205 / 1.45486 | 0.231342 / 0.163207 / 0.533518 | 0.106103 / 0.106103 / 0.106103 |
| M3->M1 seed 0 | source | B_2 | 0.748437 / 0.788563 / 0.890549 | 0.922469 / 0.965228 / 0.990004 | 0.0775312 / 0.034772 / 0.173679 | 0.819856 / 0.67294 / 1.64293 | 0.350964 / 0.258592 / 0.760414 | 0.0453319 / 0.0453319 / 0.0453319 |
| M3->M1 seed 0 | source | B_no_edge | 0.734036 / 0.769199 / 0.877506 | 0.920378 / 0.962021 / 0.990473 | 0.079622 / 0.0379795 / 0.181125 | 0.83508 / 0.701109 / 1.68302 | 0.37748 / 0.277384 / 0.833105 | 0.0486791 / 0.0486791 / 0.0486791 |
| M3->M1 seed 0 | source | C_2 | 0.744571 / 0.780204 / 0.899178 | 0.914308 / 0.957679 / 0.990044 | 0.0856923 / 0.0423213 / 0.204401 | 0.809886 / 0.691091 / 1.60807 | 0.368387 / 0.279725 / 0.812298 | 0.0633803 / 0.0633803 / 0.0633803 |
| M3->M1 seed 0 | source | C_no_edge | 0.732867 / 0.769455 / 0.888872 | 0.912631 / 0.958616 / 0.989913 | 0.0873693 / 0.0413837 / 0.200797 | 0.835954 / 0.713018 / 1.69206 | 0.397216 / 0.297213 / 0.900963 | 0.070091 / 0.070091 / 0.070091 |
| M3->M1 seed 0 | target | B_2 | 0.77176 / 0.777378 / 0.876226 | 0.971056 / 0.978789 / 0.99116 | 0.0289435 / 0.0212114 / 0.052234 | 0.677565 / 0.559934 / 1.4315 | 0.295689 / 0.241346 / 0.620209 | 0.0453319 / 0.0453319 / 0.0453319 |
| M3->M1 seed 0 | target | B_no_edge | 0.743782 / 0.751214 / 0.858628 | 0.961315 / 0.970014 / 0.989013 | 0.0386855 / 0.0299856 / 0.0717517 | 0.681847 / 0.559947 / 1.43995 | 0.32118 / 0.268048 / 0.66254 | 0.0486791 / 0.0486791 / 0.0486791 |
| M3->M1 seed 0 | target | C_2 | 0.864551 / 0.876972 / 0.950144 | 0.981061 / 0.98922 / 0.996688 | 0.0189389 / 0.0107796 / 0.0387778 | 0.737757 / 0.609982 / 1.54233 | 0.211658 / 0.15741 / 0.467942 | 0.0633803 / 0.0633803 / 0.0633803 |
| M3->M1 seed 0 | target | C_no_edge | 0.845095 / 0.855097 / 0.93529 | 0.97945 / 0.988693 / 0.996518 | 0.02055 / 0.0113068 / 0.0427009 | 0.741808 / 0.608536 / 1.55953 | 0.220943 / 0.166641 / 0.472425 | 0.070091 / 0.070091 / 0.070091 |
| M3->M1 seed 1 | source | B_2 | 0.788357 / 0.826265 / 0.923892 | 0.928522 / 0.966361 / 0.99249 | 0.0714775 / 0.0336387 / 0.155665 | 0.936837 / 0.756798 / 2.01444 | 0.437662 / 0.329943 / 0.946975 | 0.0395373 / 0.0395373 / 0.0395373 |
| M3->M1 seed 1 | source | B_no_edge | 0.781433 / 0.818278 / 0.917497 | 0.926451 / 0.964577 / 0.99094 | 0.0735494 / 0.0354232 / 0.164669 | 0.958303 / 0.780572 / 2.04081 | 0.480205 / 0.360758 / 1.04899 | 0.040359 / 0.040359 / 0.040359 |
| M3->M1 seed 1 | source | C_2 | 0.790328 / 0.825735 / 0.940541 | 0.921489 / 0.962825 / 0.992725 | 0.0785113 / 0.0371749 / 0.174595 | 0.925485 / 0.761038 / 1.99002 | 0.440933 / 0.331202 / 0.959749 | 0.0479216 / 0.0479216 / 0.0479216 |
| M3->M1 seed 1 | source | C_no_edge | 0.785554 / 0.824012 / 0.934026 | 0.920212 / 0.959969 / 0.991305 | 0.0797881 / 0.0400306 / 0.175322 | 0.944275 / 0.78092 / 2.00804 | 0.480159 / 0.376331 / 1.05543 | 0.0430956 / 0.0430956 / 0.0430956 |
| M3->M1 seed 1 | target | B_2 | 0.843539 / 0.85843 / 0.916505 | 0.975742 / 0.985182 / 0.99505 | 0.0242577 / 0.0148184 / 0.0465885 | 0.625309 / 0.499495 / 1.31713 | 0.300424 / 0.252822 / 0.612456 | 0.0395373 / 0.0395373 / 0.0395373 |
| M3->M1 seed 1 | target | B_no_edge | 0.830995 / 0.84761 / 0.907282 | 0.972732 / 0.983345 / 0.994336 | 0.0272677 / 0.0166548 / 0.0498576 | 0.668791 / 0.528319 / 1.38971 | 0.340784 / 0.285875 / 0.681949 | 0.040359 / 0.040359 / 0.040359 |
| M3->M1 seed 1 | target | C_2 | 0.883115 / 0.900189 / 0.960689 | 0.983157 / 0.990775 / 0.997338 | 0.016843 / 0.00922523 / 0.0322343 | 0.62339 / 0.51074 / 1.3195 | 0.22628 / 0.177593 / 0.489675 | 0.0479216 / 0.0479216 / 0.0479216 |
| M3->M1 seed 1 | target | C_no_edge | 0.879911 / 0.894461 / 0.958575 | 0.98264 / 0.989813 / 0.99713 | 0.0173604 / 0.0101871 / 0.0330917 | 0.676171 / 0.559458 / 1.40752 | 0.262374 / 0.198849 / 0.550186 | 0.0430956 / 0.0430956 / 0.0430956 |
| M3->M1 seed 2 | source | B_2 | 0.643392 / 0.689783 / 0.876018 | 0.872042 / 0.936754 / 0.983345 | 0.127958 / 0.0632456 / 0.32625 | 0.891814 / 0.74666 / 1.85232 | 0.484974 / 0.382487 / 1.04634 | 0.106677 / 0.106677 / 0.106677 |
| M3->M1 seed 2 | source | B_no_edge | 0.638659 / 0.680021 / 0.870199 | 0.869435 / 0.9344 / 0.983428 | 0.130565 / 0.0655997 / 0.334461 | 0.966923 / 0.786419 / 1.98319 | 0.536544 / 0.401261 / 1.16796 | 0.122306 / 0.122306 / 0.122306 |
| M3->M1 seed 2 | source | C_2 | 0.638767 / 0.689968 / 0.879696 | 0.858098 / 0.93219 / 0.982793 | 0.141902 / 0.0678105 / 0.382412 | 0.887748 / 0.755231 / 1.85644 | 0.513335 / 0.405589 / 1.10186 | 0.102166 / 0.102166 / 0.102166 |
| M3->M1 seed 2 | source | C_no_edge | 0.635798 / 0.691788 / 0.881298 | 0.857034 / 0.933417 / 0.982526 | 0.142966 / 0.0665835 / 0.370797 | 0.943477 / 0.792517 / 1.93813 | 0.562054 / 0.435473 / 1.19348 | 0.115178 / 0.115178 / 0.115178 |
| M3->M1 seed 2 | target | B_2 | 0.708332 / 0.719211 / 0.834214 | 0.944321 / 0.960272 / 0.982717 | 0.0556788 / 0.0397279 / 0.110318 | 0.737329 / 0.62674 / 1.51293 | 0.340989 / 0.275247 / 0.717665 | 0.106677 / 0.106677 / 0.106677 |
| M3->M1 seed 2 | target | B_no_edge | 0.713683 / 0.729397 / 0.841357 | 0.935372 / 0.951242 / 0.982768 | 0.0646285 / 0.0487584 / 0.131907 | 0.899255 / 0.781007 / 1.77624 | 0.417142 / 0.328267 / 0.872762 | 0.122306 / 0.122306 / 0.122306 |
| M3->M1 seed 2 | target | C_2 | 0.81023 / 0.831041 / 0.947101 | 0.964544 / 0.981477 / 0.994691 | 0.035456 / 0.0185231 / 0.0782347 | 0.812491 / 0.674122 / 1.68858 | 0.269723 / 0.205075 / 0.581996 | 0.102166 / 0.102166 / 0.102166 |
| M3->M1 seed 2 | target | C_no_edge | 0.804623 / 0.823784 / 0.950382 | 0.961909 / 0.980191 / 0.994433 | 0.0380908 / 0.0198088 / 0.0832994 | 0.900448 / 0.75153 / 1.82997 | 0.317788 / 0.253112 / 0.668519 | 0.115178 / 0.115178 / 0.115178 |
| M3->M2 seed 0 | source | B_2 | 0.748084 / 0.788706 / 0.888043 | 0.922937 / 0.96489 / 0.990089 | 0.0770632 / 0.0351098 / 0.171884 | 0.823719 / 0.681631 / 1.6632 | 0.348203 / 0.251529 / 0.76755 | 0.0393325 / 0.0393325 / 0.0393325 |
| M3->M2 seed 0 | source | B_no_edge | 0.733896 / 0.769644 / 0.877092 | 0.920707 / 0.963357 / 0.990465 | 0.0792932 / 0.036643 / 0.18761 | 0.839681 / 0.693 / 1.68694 | 0.376754 / 0.276991 / 0.832314 | 0.0434815 / 0.0434815 / 0.0434815 |
| M3->M2 seed 0 | source | C_2 | 0.748324 / 0.786597 / 0.901561 | 0.916536 / 0.960374 / 0.989641 | 0.0834637 / 0.0396265 / 0.198459 | 0.81833 / 0.694995 / 1.62656 | 0.360491 / 0.271448 / 0.813911 | 0.0628209 / 0.0628209 / 0.0628209 |
| M3->M2 seed 0 | source | C_no_edge | 0.733462 / 0.771716 / 0.889139 | 0.913993 / 0.959977 / 0.989544 | 0.0860069 / 0.0400226 / 0.202129 | 0.836099 / 0.720112 / 1.71107 | 0.391411 / 0.298487 / 0.853077 | 0.0572588 / 0.0572588 / 0.0572588 |
| M3->M2 seed 0 | target | B_2 | 0.793691 / 0.805728 / 0.897402 | 0.966999 / 0.978932 / 0.992049 | 0.0330011 / 0.0210683 / 0.0660269 | 0.727156 / 0.652157 / 1.43663 | 0.270341 / 0.216389 / 0.590864 | 0.0393325 / 0.0393325 / 0.0393325 |
| M3->M2 seed 0 | target | B_no_edge | 0.771932 / 0.783332 / 0.881439 | 0.961592 / 0.973387 / 0.991051 | 0.038408 / 0.0266134 / 0.0745529 | 0.730468 / 0.650008 / 1.45458 | 0.305676 / 0.242586 / 0.645913 | 0.0434815 / 0.0434815 / 0.0434815 |
| M3->M2 seed 0 | target | C_2 | 0.837357 / 0.852938 / 0.927349 | 0.972603 / 0.984891 / 0.994429 | 0.0273974 / 0.0151088 / 0.0557591 | 0.760465 / 0.685128 / 1.47886 | 0.22835 / 0.173842 / 0.504759 | 0.0628209 / 0.0628209 / 0.0628209 |
| M3->M2 seed 0 | target | C_no_edge | 0.814858 / 0.829421 / 0.905852 | 0.970016 / 0.983171 / 0.994481 | 0.0299841 / 0.0168293 / 0.0592742 | 0.762092 / 0.679517 / 1.51241 | 0.260041 / 0.199549 / 0.557441 | 0.0572588 / 0.0572588 / 0.0572588 |
| M3->M2 seed 1 | source | B_2 | 0.787668 / 0.826978 / 0.923372 | 0.928214 / 0.966513 / 0.992249 | 0.0717864 / 0.033487 / 0.16004 | 0.937458 / 0.760529 / 2.02243 | 0.439923 / 0.332842 / 0.948017 | 0.0363881 / 0.0363881 / 0.0363881 |
| M3->M2 seed 1 | source | B_no_edge | 0.78162 / 0.818581 / 0.917042 | 0.926664 / 0.964885 / 0.991126 | 0.0733358 / 0.0351152 / 0.163779 | 0.960656 / 0.781527 / 2.03449 | 0.481215 / 0.360799 / 1.05609 | 0.0407206 / 0.0407206 / 0.0407206 |
| M3->M2 seed 1 | source | C_2 | 0.792435 / 0.829912 / 0.940617 | 0.923098 / 0.96363 / 0.992828 | 0.0769024 / 0.0363703 / 0.173695 | 0.932049 / 0.767356 / 1.99819 | 0.442133 / 0.332799 / 0.961818 | 0.0525537 / 0.0525537 / 0.0525537 |
| M3->M2 seed 1 | source | C_no_edge | 0.786794 / 0.825841 / 0.936912 | 0.921583 / 0.961775 / 0.991672 | 0.0784171 / 0.0382251 / 0.178018 | 0.949917 / 0.782266 / 2.02256 | 0.477402 / 0.356506 / 1.03826 | 0.0443688 / 0.0443688 / 0.0443688 |
| M3->M2 seed 1 | target | B_2 | 0.841345 / 0.861323 / 0.928791 | 0.972054 / 0.984811 / 0.995082 | 0.0279456 / 0.0151887 / 0.0530065 | 0.725411 / 0.573161 / 1.55937 | 0.306588 / 0.233339 / 0.680485 | 0.0363881 / 0.0363881 / 0.0363881 |
| M3->M2 seed 1 | target | B_no_edge | 0.832672 / 0.854446 / 0.919293 | 0.970689 / 0.983051 / 0.994665 | 0.0293105 / 0.0169494 / 0.0544823 | 0.765838 / 0.623524 / 1.63869 | 0.351302 / 0.282841 / 0.776547 | 0.0407206 / 0.0407206 / 0.0407206 |
| M3->M2 seed 1 | target | C_2 | 0.865311 / 0.887744 / 0.952264 | 0.974166 / 0.98748 / 0.99628 | 0.0258337 / 0.0125198 / 0.0483547 | 0.723708 / 0.571168 / 1.55805 | 0.280886 / 0.216356 / 0.635866 | 0.0525537 / 0.0525537 / 0.0525537 |
| M3->M2 seed 1 | target | C_no_edge | 0.860957 / 0.883038 / 0.947852 | 0.973738 / 0.986235 / 0.996099 | 0.0262622 / 0.0137646 / 0.0510899 | 0.765507 / 0.617795 / 1.61548 | 0.314476 / 0.241045 / 0.708866 | 0.0443688 / 0.0443688 / 0.0443688 |
| M3->M2 seed 2 | source | B_2 | 0.644146 / 0.692453 / 0.871257 | 0.872612 / 0.937583 / 0.983459 | 0.127388 / 0.0624169 / 0.323478 | 0.884389 / 0.742584 / 1.82307 | 0.474981 / 0.370669 / 1.03615 | 0.111799 / 0.111799 / 0.111799 |
| M3->M2 seed 2 | source | B_no_edge | 0.63946 / 0.680599 / 0.873512 | 0.869992 / 0.935598 / 0.983609 | 0.130008 / 0.0644017 / 0.330884 | 0.947727 / 0.777027 / 1.9362 | 0.522469 / 0.384084 / 1.14937 | 0.12148 / 0.12148 / 0.12148 |
| M3->M2 seed 2 | source | C_2 | 0.645737 / 0.706817 / 0.888616 | 0.860505 / 0.938308 / 0.984324 | 0.139495 / 0.0616924 / 0.365267 | 0.873759 / 0.736119 / 1.83273 | 0.501185 / 0.392227 / 1.10663 | 0.105826 / 0.105826 / 0.105826 |
| M3->M2 seed 2 | source | C_no_edge | 0.640644 / 0.695593 / 0.883237 | 0.859905 / 0.936261 / 0.983765 | 0.140095 / 0.0637391 / 0.370015 | 0.9238 / 0.780978 / 1.89157 | 0.538007 / 0.409666 / 1.16736 | 0.118497 / 0.118497 / 0.118497 |
| M3->M2 seed 2 | target | B_2 | 0.723537 / 0.746609 / 0.859021 | 0.942384 / 0.961736 / 0.98586 | 0.057616 / 0.0382639 / 0.111 | 0.777461 / 0.670268 / 1.576 | 0.336012 / 0.281087 / 0.689537 | 0.111799 / 0.111799 / 0.111799 |
| M3->M2 seed 2 | target | B_no_edge | 0.718192 / 0.742467 / 0.861436 | 0.936679 / 0.958771 / 0.985469 | 0.0633208 / 0.0412293 / 0.1285 | 0.877895 / 0.745926 / 1.79726 | 0.401422 / 0.327581 / 0.853132 | 0.12148 / 0.12148 / 0.12148 |
| M3->M2 seed 2 | target | C_2 | 0.776447 / 0.80816 / 0.908426 | 0.951633 / 0.972851 / 0.99178 | 0.048367 / 0.0271495 / 0.106113 | 0.800661 / 0.697062 / 1.66629 | 0.296411 / 0.233843 / 0.648721 | 0.105826 / 0.105826 / 0.105826 |
| M3->M2 seed 2 | target | C_no_edge | 0.768682 / 0.798652 / 0.906644 | 0.949086 / 0.972116 / 0.990733 | 0.0509143 / 0.0278837 / 0.109568 | 0.882799 / 0.747265 / 1.77377 | 0.343625 / 0.268978 / 0.749918 | 0.118497 / 0.118497 / 0.118497 |


| Unit | C model | Absolute paired parallel change | Absolute paired perpendicular change | Absolute paired constant change |
| --- | --- | --- | --- | --- |
| M0->M1 seed 0 | C_2 | 0.0523291 / 0.045795 / 0.0986036 | 0.0657327 / 0.0508361 / 0.136198 | 0.000198875 / 0.000198875 / 0.000198875 |
| M0->M1 seed 0 | C_no_edge | 0.0518217 / 0.0397441 / 0.112615 | 0.0590489 / 0.0452716 / 0.127195 | 0.00120203 / 0.00120203 / 0.00120203 |
| M0->M1 seed 1 | C_2 | 0.0492562 / 0.0411584 / 0.101162 | 0.0574639 / 0.0453439 / 0.116769 | 0.00293958 / 0.00293958 / 0.00293958 |
| M0->M1 seed 1 | C_no_edge | 0.0458265 / 0.040747 / 0.0937763 | 0.0561227 / 0.0438834 / 0.12734 | 0.00235814 / 0.00235814 / 0.00235814 |
| M0->M1 seed 2 | C_2 | 0.0384255 / 0.0285254 / 0.0809617 | 0.0816207 / 0.05882 / 0.182919 | 0.00305621 / 0.00305621 / 0.00305621 |
| M0->M1 seed 2 | C_no_edge | 0.0296135 / 0.0221794 / 0.0676305 | 0.0709813 / 0.052814 / 0.16281 | 0.0072402 / 0.0072402 / 0.0072402 |
| M0->M2 seed 0 | C_2 | 0.0689136 / 0.0592073 / 0.139623 | 0.086811 / 0.0652664 / 0.182158 | 0.00641541 / 0.00641541 / 0.00641541 |
| M0->M2 seed 0 | C_no_edge | 0.0643737 / 0.0516427 / 0.136834 | 0.0888785 / 0.0637693 / 0.196584 | 0.00730541 / 0.00730541 / 0.00730541 |
| M0->M2 seed 1 | C_2 | 0.0676308 / 0.0539276 / 0.141303 | 0.0744073 / 0.0541007 / 0.159028 | 0.000145673 / 0.000145673 / 0.000145673 |
| M0->M2 seed 1 | C_no_edge | 0.0580749 / 0.0453912 / 0.122937 | 0.0766858 / 0.0616036 / 0.161156 | 0.00331414 / 0.00331414 / 0.00331414 |
| M0->M2 seed 2 | C_2 | 0.0550347 / 0.041382 / 0.118626 | 0.110006 / 0.0713035 / 0.260079 | 0.00070285 / 0.00070285 / 0.00070285 |
| M0->M2 seed 2 | C_no_edge | 0.0437319 / 0.032015 / 0.0985774 | 0.100806 / 0.0682291 / 0.228316 | 0.00561779 / 0.00561779 / 0.00561779 |
| M0->M3 seed 0 | C_2 | 0.089629 / 0.0574178 / 0.197899 | 0.146928 / 0.100624 / 0.328044 | 0.00448663 / 0.00448663 / 0.00448663 |
| M0->M3 seed 0 | C_no_edge | 0.104549 / 0.0655506 / 0.221842 | 0.151081 / 0.105197 / 0.338208 | 0.0119201 / 0.0119201 / 0.0119201 |
| M0->M3 seed 1 | C_2 | 0.132547 / 0.0892834 / 0.264872 | 0.170223 / 0.106311 / 0.385288 | 0.000830153 / 0.000830153 / 0.000830153 |
| M0->M3 seed 1 | C_no_edge | 0.134626 / 0.0823102 / 0.293622 | 0.177658 / 0.107923 / 0.424039 | 0.00528732 / 0.00528732 / 0.00528732 |
| M0->M3 seed 2 | C_2 | 0.111147 / 0.0589134 / 0.256079 | 0.247297 / 0.136847 / 0.557666 | 0.000722989 / 0.000722989 / 0.000722989 |
| M0->M3 seed 2 | C_no_edge | 0.115182 / 0.067088 / 0.254774 | 0.209237 / 0.122508 / 0.462916 | 0.00313678 / 0.00313678 / 0.00313678 |
| M1->M0 seed 0 | C_2 | 0.042595 / 0.0353383 / 0.0910005 | 0.0649806 / 0.0495109 / 0.135795 | 0.000400791 / 0.000400791 / 0.000400791 |
| M1->M0 seed 0 | C_no_edge | 0.0506157 / 0.0388624 / 0.111377 | 0.0704996 / 0.0565049 / 0.154454 | 0.00859046 / 0.00859046 / 0.00859046 |
| M1->M0 seed 1 | C_2 | 0.0409046 / 0.0352246 / 0.0863891 | 0.0635895 / 0.0535628 / 0.127101 | 0.00710141 / 0.00710141 / 0.00710141 |
| M1->M0 seed 1 | C_no_edge | 0.0348511 / 0.0315058 / 0.0675934 | 0.0515651 / 0.0423592 / 0.104549 | 0.00540333 / 0.00540333 / 0.00540333 |
| M1->M0 seed 2 | C_2 | 0.0403849 / 0.0278381 / 0.090821 | 0.0685118 / 0.0430473 / 0.158216 | 0.000667552 / 0.000667552 / 0.000667552 |
| M1->M0 seed 2 | C_no_edge | 0.0531936 / 0.0408399 / 0.117339 | 0.0744161 / 0.0459445 / 0.167603 | 0.00275924 / 0.00275924 / 0.00275924 |
| M1->M2 seed 0 | C_2 | 0.0224565 / 0.0160911 / 0.0480487 | 0.0503889 / 0.0368774 / 0.107825 | 0.0023873 / 0.0023873 / 0.0023873 |
| M1->M2 seed 0 | C_no_edge | 0.0213079 / 0.0156575 / 0.0460527 | 0.0525482 / 0.0377094 / 0.11989 | 0.00573115 / 0.00573115 / 0.00573115 |
| M1->M2 seed 1 | C_2 | 0.0321851 / 0.0254683 / 0.0611063 | 0.0615052 / 0.0445873 / 0.136256 | 0.00924847 / 0.00924847 / 0.00924847 |
| M1->M2 seed 1 | C_no_edge | 0.0438644 / 0.0349605 / 0.0855693 | 0.0497734 / 0.0378503 / 0.108205 | 0.000326392 / 0.000326392 / 0.000326392 |
| M1->M2 seed 2 | C_2 | 0.0409713 / 0.0315441 / 0.0870333 | 0.0540854 / 0.0376683 / 0.115534 | 0.00550447 / 0.00550447 / 0.00550447 |
| M1->M2 seed 2 | C_no_edge | 0.0326911 / 0.0255489 / 0.0673104 | 0.0512432 / 0.0372408 / 0.118765 | 0.00511409 / 0.00511409 / 0.00511409 |
| M1->M3 seed 0 | C_2 | 0.0716402 / 0.0451688 / 0.143104 | 0.120611 / 0.0807906 / 0.26394 | 0.00599398 / 0.00599398 / 0.00599398 |
| M1->M3 seed 0 | C_no_edge | 0.0605029 / 0.0349085 / 0.120541 | 0.119329 / 0.0782731 / 0.288278 | 0.00934887 / 0.00934887 / 0.00934887 |
| M1->M3 seed 1 | C_2 | 0.11042 / 0.0808153 / 0.217213 | 0.135496 / 0.104803 / 0.297905 | 0.0029865 / 0.0029865 / 0.0029865 |
| M1->M3 seed 1 | C_no_edge | 0.107114 / 0.0666223 / 0.214446 | 0.126713 / 0.0980193 / 0.281053 | 0.00684176 / 0.00684176 / 0.00684176 |
| M1->M3 seed 2 | C_2 | 0.0689387 / 0.045291 / 0.1545 | 0.138611 / 0.0794772 / 0.329004 | 0.00325857 / 0.00325857 / 0.00325857 |
| M1->M3 seed 2 | C_no_edge | 0.0819989 / 0.0558622 / 0.180987 | 0.13625 / 0.0827944 / 0.32084 | 0.0013704 / 0.0013704 / 0.0013704 |
| M2->M0 seed 0 | C_2 | 0.0889102 / 0.0832349 / 0.155385 | 0.0966072 / 0.0799673 / 0.207202 | 0.00555068 / 0.00555068 / 0.00555068 |
| M2->M0 seed 0 | C_no_edge | 0.0889657 / 0.0836576 / 0.159778 | 0.0941678 / 0.0780768 / 0.201425 | 0.00900134 / 0.00900134 / 0.00900134 |
| M2->M0 seed 1 | C_2 | 0.0335857 / 0.022033 / 0.080081 | 0.074249 / 0.0550719 / 0.164059 | 0.0098394 / 0.0098394 / 0.0098394 |
| M2->M0 seed 1 | C_no_edge | 0.0357298 / 0.0297925 / 0.0722707 | 0.0694132 / 0.046448 / 0.140992 | 0.00558779 / 0.00558779 / 0.00558779 |
| M2->M0 seed 2 | C_2 | 0.100393 / 0.0905769 / 0.190176 | 0.102884 / 0.0946795 / 0.196889 | 0.00356001 / 0.00356001 / 0.00356001 |
| M2->M0 seed 2 | C_no_edge | 0.0848104 / 0.0697222 / 0.17367 | 0.0775045 / 0.061624 / 0.165057 | 0.00972926 / 0.00972926 / 0.00972926 |
| M2->M1 seed 0 | C_2 | 0.0338551 / 0.0251839 / 0.0796246 | 0.04878 / 0.0364404 / 0.105032 | 0.000987208 / 0.000987208 / 0.000987208 |
| M2->M1 seed 0 | C_no_edge | 0.0297368 / 0.024004 / 0.0628038 | 0.0476256 / 0.0374943 / 0.102023 | 0.00312682 / 0.00312682 / 0.00312682 |
| M2->M1 seed 1 | C_2 | 0.0396092 / 0.0363589 / 0.0765651 | 0.0530724 / 0.0378446 / 0.117371 | 0.00396749 / 0.00396749 / 0.00396749 |
| M2->M1 seed 1 | C_no_edge | 0.0316003 / 0.0269076 / 0.0664296 | 0.0468199 / 0.035071 / 0.0966402 | 0.00220743 / 0.00220743 / 0.00220743 |
| M2->M1 seed 2 | C_2 | 0.0523249 / 0.0469604 / 0.103575 | 0.0607299 / 0.0512216 / 0.125405 | 0.000200209 / 0.000200209 / 0.000200209 |
| M2->M1 seed 2 | C_no_edge | 0.0377606 / 0.0342375 / 0.0728555 | 0.0493112 / 0.0426505 / 0.0991267 | 0.00163542 / 0.00163542 / 0.00163542 |
| M2->M3 seed 0 | C_2 | 0.0625651 / 0.0475042 / 0.130431 | 0.0952435 / 0.0664494 / 0.216582 | 0.000525279 / 0.000525279 / 0.000525279 |
| M2->M3 seed 0 | C_no_edge | 0.0593632 / 0.0416816 / 0.122496 | 0.088596 / 0.0596022 / 0.203804 | 0.00105886 / 0.00105886 / 0.00105886 |
| M2->M3 seed 1 | C_2 | 0.0815551 / 0.0495755 / 0.178424 | 0.107259 / 0.0698977 / 0.236838 | 0.000413653 / 0.000413653 / 0.000413653 |
| M2->M3 seed 1 | C_no_edge | 0.0752073 / 0.0462666 / 0.13713 | 0.10807 / 0.0822372 / 0.21761 | 0.00241093 / 0.00241093 / 0.00241093 |
| M2->M3 seed 2 | C_2 | 0.067039 / 0.0483306 / 0.124013 | 0.11258 / 0.0732441 / 0.256441 | 0.00178274 / 0.00178274 / 0.00178274 |
| M2->M3 seed 2 | C_no_edge | 0.0696228 / 0.0410134 / 0.142671 | 0.105957 / 0.0759687 / 0.230922 | 0.00396649 / 0.00396649 / 0.00396649 |
| M3->M0 seed 0 | C_2 | 0.108079 / 0.0906149 / 0.211121 | 0.195941 / 0.146397 / 0.418335 | 0.020813 / 0.020813 / 0.020813 |
| M3->M0 seed 0 | C_no_edge | 0.119406 / 0.0943872 / 0.241808 | 0.200096 / 0.17805 / 0.419581 | 0.0171031 / 0.0171031 / 0.0171031 |
| M3->M0 seed 1 | C_2 | 0.0552351 / 0.0420031 / 0.120611 | 0.14217 / 0.099744 / 0.323834 | 0.00583595 / 0.00583595 / 0.00583595 |
| M3->M0 seed 1 | C_no_edge | 0.0756612 / 0.0673612 / 0.133674 | 0.152058 / 0.117269 / 0.333266 | 0.0128904 / 0.0128904 / 0.0128904 |
| M3->M0 seed 2 | C_2 | 0.085225 / 0.0609141 / 0.201878 | 0.115193 / 0.0953158 / 0.243505 | 0.00643943 / 0.00643943 / 0.00643943 |
| M3->M0 seed 2 | C_no_edge | 0.113983 / 0.096282 / 0.233562 | 0.17591 / 0.149769 / 0.372487 | 0.0165227 / 0.0165227 / 0.0165227 |
| M3->M1 seed 0 | C_2 | 0.102545 / 0.0833802 / 0.212678 | 0.167649 / 0.111077 / 0.384613 | 0.0180484 / 0.0180484 / 0.0180484 |
| M3->M1 seed 0 | C_no_edge | 0.122152 / 0.110188 / 0.228557 | 0.185668 / 0.148755 / 0.401939 | 0.0214119 / 0.0214119 / 0.0214119 |
| M3->M1 seed 1 | C_2 | 0.0596745 / 0.0555967 / 0.11517 | 0.125003 / 0.0948889 / 0.278559 | 0.00838424 / 0.00838424 / 0.00838424 |
| M3->M1 seed 1 | C_no_edge | 0.0593791 / 0.0533806 / 0.111001 | 0.134221 / 0.111898 / 0.287126 | 0.00273655 / 0.00273655 / 0.00273655 |
| M3->M1 seed 2 | C_2 | 0.116497 / 0.0824535 / 0.267855 | 0.136232 / 0.113425 / 0.265315 | 0.0045104 / 0.0045104 / 0.0045104 |
| M3->M1 seed 2 | C_no_edge | 0.133897 / 0.112942 / 0.273256 | 0.165191 / 0.127023 / 0.362309 | 0.0071285 / 0.0071285 / 0.0071285 |
| M3->M2 seed 0 | C_2 | 0.0904169 / 0.0793621 / 0.174923 | 0.112256 / 0.0838712 / 0.24407 | 0.0234883 / 0.0234883 / 0.0234883 |
| M3->M2 seed 0 | C_no_edge | 0.0921127 / 0.0844555 / 0.170367 | 0.120401 / 0.0916464 / 0.269622 | 0.0137774 / 0.0137774 / 0.0137774 |
| M3->M2 seed 1 | C_2 | 0.0567946 / 0.0544062 / 0.101662 | 0.0825554 / 0.0660215 / 0.17894 | 0.0161656 / 0.0161656 / 0.0161656 |
| M3->M2 seed 1 | C_no_edge | 0.0510902 / 0.0477036 / 0.0981459 | 0.0864116 / 0.0703234 / 0.170564 | 0.00364813 / 0.00364813 / 0.00364813 |
| M3->M2 seed 2 | C_2 | 0.0922912 / 0.0770594 / 0.184503 | 0.113067 / 0.0895648 / 0.244836 | 0.00597356 / 0.00597356 / 0.00597356 |
| M3->M2 seed 2 | C_no_edge | 0.100511 / 0.0849955 / 0.20601 | 0.120928 / 0.0928026 / 0.276457 | 0.00298248 / 0.00298248 / 0.00298248 |
