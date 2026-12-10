# GraphCPF scale-tune stage2

Blind SHA-256 `7228712787c82114800657807a254468e629404997e9941346b03da2cc3c829c`

Direction macro averages. NLL uses natural logarithms. DisRFM distances use the registered published ACC.

| Model | ACC % | AUC % | NLL |
| --- | ---: | ---: | ---: |
| stage2/A_0 | 70.241203 | 76.611454 | 1.338595 |
| stage2/A_mu | 70.561370 | 77.613665 | 0.676811 |
| stage2/B_var | 71.002028 | 77.582051 | 0.808012 |
| stage2/default_B | 72.357663 | 78.705746 | 0.781345 |
| stage2/default_C | 72.703583 | 78.755845 | 0.783239 |

| Contrast | ACC pp | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | ---: | --- | --- | --- |
| stage2/Mean_minus_A0 | 0.320167 | [-0.105199, 0.819814] | 6/1/5 | 18/2/16 |
| stage2/B_var_minus_Mean | 0.440658 | [0.176635, 0.702143] | 7/0/5 | 20/0/16 |
| stage2/default_B_minus_Mean | 1.796293 | [1.194049, 2.326738] | 8/1/3 | 21/3/12 |
| stage2/default_C_target_gain | 0.345920 | [0.235689, 0.445799] | 8/0/4 | 19/3/14 |
| stage2/default_C_minus_Mean | 2.142212 | [1.552836, 2.618861] | 9/0/3 | 24/1/11 |
