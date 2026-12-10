# GraphCPF scale-tune stage3

Blind SHA-256 `18f56de0ecae80d212a777f03b31f551d1629e4c54802742640aa79900e53e82`

Direction macro averages. NLL uses natural logarithms. DisRFM distances use the registered published ACC.

| Model | ACC % | AUC % | NLL |
| --- | ---: | ---: | ---: |
| stage1b/A_0 | 70.838284 | 77.095724 | 1.094287 |
| stage1b/A_mu | 71.542754 | 78.233469 | 0.635430 |
| stage1b/bridge_B | 72.818757 | 79.056847 | 0.670576 |
| stage1b/bridge_B_var | 72.026991 | 78.583216 | 0.707849 |
| stage1b/bridge_C | 72.952034 | 79.163106 | 0.672738 |
| stage1b/gamma_0.5_B | 73.287713 | 79.515150 | 0.695042 |
| stage1b/gamma_0.5_C | 73.526019 | 79.683379 | 0.694780 |
| stage1b/gamma_10_B | 73.244153 | 79.498913 | 0.686643 |
| stage1b/gamma_10_C | 73.490162 | 79.673753 | 0.686160 |
| stage1b/gamma_1_B | 73.287709 | 79.513819 | 0.694548 |
| stage1b/gamma_1_C | 73.538827 | 79.683492 | 0.694273 |
| stage1b/gamma_2_B | 73.272333 | 79.512664 | 0.693579 |
| stage1b/gamma_2_C | 73.526028 | 79.682291 | 0.693279 |
| stage1b/gamma_5_B | 73.297961 | 79.506720 | 0.690814 |
| stage1b/gamma_5_C | 73.510648 | 79.676272 | 0.690440 |
| stage1b/historical_B | 72.818757 | 79.056855 | 0.670574 |
| stage1b/historical_B_var | 72.026991 | 78.583284 | 0.707844 |
| stage1b/historical_C | 72.952034 | 79.163085 | 0.672736 |
| stage1b/lambda_0.25_B | 73.064771 | 79.342554 | 0.676827 |
| stage1b/lambda_0.25_C | 73.305651 | 79.471455 | 0.678273 |
| stage1b/lambda_0.5_B | 72.818757 | 79.056847 | 0.670576 |
| stage1b/lambda_0.5_C | 72.952034 | 79.163106 | 0.672738 |
| stage1b/lambda_1_B | 72.413918 | 78.778690 | 0.668402 |
| stage1b/lambda_1_C | 72.567691 | 78.882083 | 0.670260 |
| stage1b/tuned_B | 73.290269 | 79.516939 | 0.695542 |
| stage1b/tuned_B_constant | 71.532612 | 78.233469 | 0.637058 |
| stage1b/tuned_B_orthogonal | 71.050742 | 78.546832 | 0.657903 |
| stage1b/tuned_B_parallel | 72.565253 | 78.678816 | 0.710133 |
| stage1b/tuned_C | 73.515769 | 79.684368 | 0.695292 |
| stage1b/tuned_C_constant | 71.499299 | 78.233469 | 0.637078 |
| stage1b/tuned_C_orthogonal | 71.591425 | 78.718303 | 0.648872 |
| stage1b/tuned_C_parallel | 72.652351 | 78.794273 | 0.714058 |
| stage1b/tuned_w_B_r_C | 73.602873 | 79.692016 | 0.694191 |
| stage1b/tuned_w_C_r_B | 73.118577 | 79.501341 | 0.697959 |
| stage2/A_0 | 70.241203 | 76.611454 | 1.338595 |
| stage2/A_mu | 70.561370 | 77.613665 | 0.676811 |
| stage2/B_var | 71.002028 | 77.582051 | 0.808012 |
| stage2/default_B | 72.357663 | 78.705746 | 0.781345 |
| stage2/default_C | 72.703583 | 78.755845 | 0.783239 |
| stage3/A_0 | 70.241203 | 76.611454 | 1.338595 |
| stage3/A_mu | 70.561370 | 77.613665 | 0.676811 |
| stage3/tuned_B | 72.439787 | 78.718563 | 0.855707 |
| stage3/tuned_B_constant | 70.492383 | 77.613665 | 0.680086 |
| stage3/tuned_B_orthogonal | 69.039284 | 76.693990 | 0.788726 |
| stage3/tuned_B_parallel | 72.024646 | 77.775950 | 0.841280 |
| stage3/tuned_C | 72.803613 | 78.836160 | 0.847557 |
| stage3/tuned_C_constant | 70.528253 | 77.613665 | 0.679599 |
| stage3/tuned_C_orthogonal | 69.049508 | 76.763612 | 0.775035 |
| stage3/tuned_C_parallel | 72.209155 | 77.945266 | 0.843824 |
| stage3/tuned_w_B_r_C | 72.765201 | 78.794352 | 0.847903 |
| stage3/tuned_w_C_r_B | 72.447451 | 78.732564 | 0.856684 |

| Contrast | ACC pp | 95% CI | Direction W/T/L | Unit W/T/L |
| --- | ---: | --- | --- | --- |
| stage1b/Mean_minus_A0 | 0.704470 | [0.384266, 1.001747] | 7/0/5 | 23/2/11 |
| stage1b/bridge_B_minus_Mean | 1.276003 | [0.771128, 1.867865] | 12/0/0 | 28/0/8 |
| stage1b/bridge_B_var_minus_Mean | 0.484237 | [0.128140, 0.806977] | 8/0/4 | 26/1/9 |
| stage1b/bridge_C_target_gain | 0.133277 | [0.025686, 0.225502] | 5/0/7 | 14/5/17 |
| stage1b/bridge_C_minus_Mean | 1.409280 | [0.983991, 1.911532] | 12/0/0 | 29/0/7 |
| stage1b/gamma_0.5_C_target_gain | 0.238305 | [0.128121, 0.351046] | 8/0/4 | 21/2/13 |
| stage1b/gamma_10_C_target_gain | 0.246010 | [0.143532, 0.358751] | 6/1/5 | 17/5/14 |
| stage1b/gamma_1_C_target_gain | 0.251118 | [0.133258, 0.363848] | 7/1/4 | 21/5/10 |
| stage1b/gamma_2_C_target_gain | 0.253695 | [0.148659, 0.366439] | 8/0/4 | 20/1/15 |
| stage1b/gamma_5_C_target_gain | 0.212687 | [0.107633, 0.340807] | 5/1/6 | 16/7/13 |
| stage1b/historical_B_var_minus_Mean | 0.484237 | [0.128140, 0.806977] | 8/0/4 | 26/1/9 |
| stage1b/historical_C_target_gain | 0.133277 | [0.025686, 0.225502] | 5/0/7 | 14/5/17 |
| stage1b/lambda_0.25_C_target_gain | 0.240880 | [0.112770, 0.340807] | 5/0/7 | 17/3/16 |
| stage1b/lambda_0.5_C_target_gain | 0.133277 | [0.025686, 0.225502] | 5/0/7 | 14/5/17 |
| stage1b/lambda_1_C_target_gain | 0.153773 | [0.074365, 0.228065] | 6/0/6 | 21/2/13 |
| stage1b/tuned_B_minus_Mean | 1.747515 | [1.009491, 2.700878] | 11/0/1 | 31/1/4 |
| stage1b/tuned_C_target_gain | 0.225500 | [0.117887, 0.335788] | 8/0/4 | 19/4/13 |
| stage1b/tuned_C_minus_Mean | 1.973015 | [1.291285, 2.831449] | 11/0/1 | 32/0/4 |
| stage1b/representation_at_w_B | 0.312605 | [0.135783, 0.456165] | 9/0/3 | 21/3/12 |
| stage1b/representation_at_w_C | 0.397191 | [0.325380, 0.471467] | 8/1/3 | 22/5/9 |
| stage1b/weight_at_r_B | -0.171692 | [-0.248546, -0.092260] | 3/0/9 | 12/4/20 |
| stage1b/weight_at_r_C | -0.087105 | [-0.158907, -0.010236] | 4/2/6 | 10/8/18 |
| stage1b/swap_interaction | 0.084587 | [-0.023016, 0.215327] | 7/1/4 | 15/3/18 |
| stage1b/B_parallel_minus_B | -0.725015 | [-1.321911, -0.184436] | 2/1/9 | 9/1/26 |
| stage1b/C_parallel_minus_C | -0.863418 | [-1.391107, -0.373843] | 3/0/9 | 10/0/26 |
| stage1b/parallel_target_gain | 0.087098 | [0.040986, 0.140903] | 8/0/4 | 20/2/14 |
| stage1b/B_orthogonal_minus_B | -2.239527 | [-3.651467, -1.186266] | 2/0/10 | 8/1/27 |
| stage1b/C_orthogonal_minus_C | -1.924343 | [-3.157050, -0.937781] | 3/0/9 | 9/3/24 |
| stage1b/orthogonal_target_gain | 0.540683 | [0.407444, 0.663683] | 9/0/3 | 21/5/10 |
| stage1b/B_constant_minus_B | -1.757656 | [-2.562260, -1.152932] | 1/0/11 | 3/2/31 |
| stage1b/C_constant_minus_C | -2.016469 | [-2.731459, -1.455330] | 1/0/11 | 4/0/32 |
| stage1b/constant_target_gain | -0.033313 | [-0.064051, 0.010236] | 2/5/5 | 8/10/18 |
| stage2/Mean_minus_A0 | 0.320167 | [-0.105199, 0.819814] | 6/1/5 | 18/2/16 |
| stage2/B_var_minus_Mean | 0.440658 | [0.176635, 0.702143] | 7/0/5 | 20/0/16 |
| stage2/default_B_minus_Mean | 1.796293 | [1.194049, 2.326738] | 8/1/3 | 21/3/12 |
| stage2/default_C_target_gain | 0.345920 | [0.235689, 0.445799] | 8/0/4 | 19/3/14 |
| stage2/default_C_minus_Mean | 2.142212 | [1.552836, 2.618861] | 9/0/3 | 24/1/11 |
| stage3/Mean_minus_A0 | 0.320167 | [-0.105199, 0.819814] | 6/1/5 | 18/2/16 |
| stage3/tuned_B_minus_Mean | 1.878416 | [1.340275, 2.360135] | 8/0/4 | 20/2/14 |
| stage3/tuned_C_target_gain | 0.363827 | [0.248544, 0.489335] | 8/2/2 | 25/4/7 |
| stage3/tuned_C_minus_Mean | 2.242243 | [1.663093, 2.785459] | 8/1/3 | 21/3/12 |
| stage3/representation_at_w_B | 0.325415 | [0.204997, 0.463719] | 8/0/4 | 24/4/8 |
| stage3/representation_at_w_C | 0.356163 | [0.197276, 0.522801] | 8/1/3 | 21/5/10 |
| stage3/weight_at_r_B | 0.007664 | [-0.071760, 0.092173] | 5/1/6 | 17/6/13 |
| stage3/weight_at_r_C | 0.038412 | [-0.035868, 0.102444] | 8/1/3 | 17/8/11 |
| stage3/swap_interaction | 0.030748 | [-0.061477, 0.122945] | 7/1/4 | 16/6/14 |
| stage3/B_parallel_minus_B | -0.415141 | [-0.845511, -0.038419] | 3/0/9 | 13/1/22 |
| stage3/C_parallel_minus_C | -0.594459 | [-1.055635, -0.181995] | 3/0/9 | 12/0/24 |
| stage3/parallel_target_gain | 0.184509 | [0.010199, 0.369091] | 7/1/4 | 22/4/10 |
| stage3/B_orthogonal_minus_B | -3.400502 | [-4.046274, -2.788056] | 4/0/8 | 13/2/21 |
| stage3/C_orthogonal_minus_C | -3.754105 | [-4.156382, -3.362031] | 3/0/9 | 12/0/24 |
| stage3/orthogonal_target_gain | 0.010224 | [-0.266467, 0.292064] | 6/1/5 | 20/0/16 |
| stage3/B_constant_minus_B | -1.947404 | [-2.454746, -1.411881] | 2/0/10 | 7/3/26 |
| stage3/C_constant_minus_C | -2.275360 | [-2.785269, -1.698824] | 2/0/10 | 7/0/29 |
| stage3/constant_target_gain | 0.035871 | [0.012796, 0.061491] | 5/2/5 | 14/12/10 |
| tune64_B | 0.471512 | [0.166556, 0.881588] | 8/0/4 | 23/2/11 |
| tuned64_vs_historical64_B | 0.471512 | [0.166556, 0.881588] | 8/0/4 | 23/2/11 |
| default_bridge_vs_historical64_B | 0.000000 | [0.000000, 0.000000] | 0/12/0 | 0/36/0 |
| stage1b/gamma_0.5_B_minus_tuned | -0.002555 | [-0.017921, 0.012813] | 3/5/4 | 4/28/4 |
| stage1b/gamma_10_B_minus_tuned | -0.046116 | [-0.094790, -0.002555] | 4/2/6 | 15/4/17 |
| stage1b/gamma_1_B_minus_tuned | -0.002560 | [-0.028178, 0.025613] | 3/5/4 | 8/18/10 |
| stage1b/gamma_2_B_minus_tuned | -0.017935 | [-0.056361, 0.017933] | 4/4/4 | 11/11/14 |
| stage1b/gamma_5_B_minus_tuned | 0.007692 | [-0.035864, 0.046135] | 6/2/4 | 17/8/11 |
| stage1b/lambda_0.25_B_minus_tuned | -0.225498 | [-0.369021, -0.094787] | 3/1/8 | 10/4/22 |
| stage1b/lambda_0.5_B_minus_tuned | -0.471512 | [-0.881588, -0.166556] | 4/0/8 | 11/2/23 |
| stage1b/lambda_1_B_minus_tuned | -0.876351 | [-1.704264, -0.302395] | 3/0/9 | 7/3/26 |
| tune64_C | 0.563734 | [0.240887, 0.971220] | 9/0/3 | 24/4/8 |
| tuned64_vs_historical64_C | 0.563734 | [0.240887, 0.971220] | 9/0/3 | 24/4/8 |
| default_bridge_vs_historical64_C | 0.000000 | [0.000000, 0.000000] | 0/12/0 | 0/36/0 |
| stage1b/gamma_0.5_C_minus_tuned | 0.010250 | [0.002563, 0.017938] | 5/5/2 | 6/28/2 |
| stage1b/gamma_10_C_minus_tuned | -0.025606 | [-0.084537, 0.030776] | 4/0/8 | 16/4/16 |
| stage1b/gamma_1_C_minus_tuned | 0.023058 | [0.007692, 0.038426] | 4/7/1 | 9/24/3 |
| stage1b/gamma_2_C_minus_tuned | 0.010260 | [-0.015340, 0.033315] | 3/6/3 | 9/19/8 |
| stage1b/gamma_5_C_minus_tuned | -0.005120 | [-0.048662, 0.035854] | 3/3/6 | 11/10/15 |
| stage1b/lambda_0.25_C_minus_tuned | -0.210118 | [-0.374059, -0.066635] | 3/0/9 | 14/2/20 |
| stage1b/lambda_0.5_C_minus_tuned | -0.563734 | [-0.971220, -0.240887] | 3/0/9 | 8/4/24 |
| stage1b/lambda_1_C_minus_tuned | -0.948078 | [-1.642513, -0.425414] | 3/0/9 | 7/2/27 |
| width_A_0 | -0.597080 | [-1.022368, -0.212633] | 4/0/8 | 11/1/24 |
| width_A_mu | -0.981384 | [-1.706519, -0.268988] | 6/0/6 | 14/1/21 |
| width_B_var | -1.024963 | [-1.737587, -0.435571] | 2/0/10 | 12/0/24 |
| width_B_var_plus_optimizer_change_vs_historical | -1.024963 | [-1.737587, -0.435571] | 2/0/10 | 12/0/24 |
| tune128_B | 0.082124 | [-0.184454, 0.335830] | 4/0/8 | 16/3/17 |
| tune128_C | 0.100031 | [-0.207461, 0.422838] | 5/0/7 | 16/2/18 |
| tune128_target_gain_difference | 0.017907 | [-0.151140, 0.204969] | 7/0/5 | 17/4/15 |
| width_same_default_protocol_B | -0.461094 | [-0.820151, -0.151057] | 6/0/6 | 11/3/22 |
| width_same_default_protocol_C | -0.248452 | [-0.550968, 0.015723] | 6/0/6 | 14/1/21 |
| width_same_default_protocol_target_gain_difference | 0.212642 | [0.084622, 0.327965] | 8/0/4 | 22/2/12 |
| width_vs_historical_default_B | -0.461094 | [-0.820151, -0.151057] | 6/0/6 | 11/3/22 |
| width_vs_historical_default_C | -0.248452 | [-0.550968, 0.015723] | 6/0/6 | 14/1/21 |
| width_vs_historical_default_target_gain_difference | 0.212642 | [0.084622, 0.327965] | 8/0/4 | 22/2/12 |
| width_locked_tuned_protocol_B | -0.850482 | [-1.375807, -0.314936] | 0/0/12 | 7/1/28 |
| width_locked_tuned_protocol_C | -0.712155 | [-1.183823, -0.230167] | 3/0/9 | 10/1/25 |
| width_locked_tuned_protocol_target_gain_difference | 0.138327 | [-0.051248, 0.363815] | 8/1/3 | 21/2/13 |
| combined_vs_historical64_B | -0.378970 | [-0.817190, 0.018106] | 6/0/6 | 15/0/21 |
| combined_vs_historical64_C | -0.148421 | [-0.596918, 0.261738] | 6/0/6 | 15/1/20 |
| combined_vs_historical64_target_gain_difference | 0.230549 | [0.035799, 0.448317] | 9/0/3 | 24/3/9 |
| combined_vs_bridge64_B | -0.378970 | [-0.817190, 0.018106] | 6/0/6 | 15/0/21 |
| combined_vs_bridge64_C | -0.148421 | [-0.596918, 0.261738] | 6/0/6 | 15/1/20 |
| combined_vs_bridge64_target_gain_difference | 0.230549 | [0.035799, 0.448317] | 9/0/3 | 24/3/9 |
