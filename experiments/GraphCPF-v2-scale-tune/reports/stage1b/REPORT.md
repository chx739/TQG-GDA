# GraphCPF scale-tune stage1b

Blind SHA-256 `5ec97b6606c10afc472362d5c3aa2474cef3dd621f673e1eaa82d1fc7d3277e2`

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
