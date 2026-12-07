# S13 评分台账

共 94 单元，30 Scope。

## 回放一致性

| 轨道 | 检查数 | 最大 AUC 偏差 |
| --- | ---: | ---: |
| 1 | 1852 | 2.22044605e-16 |
| 2 | 2400 | 0 |

## P3 门槛

| 门槛 | 验收项 | 值 | 阈值 | 结果 |
| --- | --- | ---: | ---: | --- |
| P3-1 | DD/up/gin/vs/dir_source_anchor&#124;S | -0.125000 | -0.005000 | 未通过 |
| P3-1 | molhiv/up/gcn/vs/dir_source_anchor&#124;S | 0.000000 | -0.005000 | 通过 |
| P3-1 | DD/up/gin/vs/ad_v2_dir_anchored | 0.035196 | 0.100000 | 未通过 |
| P3-2 | mol/full_gine/H3 | 0.672077 | 0.720000 | 未通过 |
| P3-2 | molhiv/up/gin | 0.632950 | 0.680000 | 未通过 |
| P3-2 | new_datasets/single/vs/gnn_raw | 0.036915 | 0.000000 | 通过 |
| P3-2 | new_datasets/single/vs/tent | 0.036773 | 0.000000 | 通过 |
| P3-2 | new_datasets/single/vs/fixed_fusion | 0.001398 | 0.000000 | 通过 |
| P3-2 | new_datasets/single/vs/dir_source_anchor&#124;S | 0.028158 | 0.000000 | 通过 |
| P3-2 | new_datasets/single/vs/random_dfr | 0.110039 | 0.000000 | 通过 |
| P3-2 | new_datasets/single/vs/simatta_dfr | 0.113255 | 0.000000 | 通过 |
| P3-2 | new_datasets/wl/vs/gnn_raw | 0.006171 | 0.000000 | 通过 |
| P3-2 | new_datasets/wl/vs/tent | 0.006022 | 0.000000 | 通过 |
| P3-2 | new_datasets/wl/vs/fixed_fusion | 0.003555 | 0.000000 | 通过 |
| P3-2 | new_datasets/wl/vs/dir_source_anchor&#124;S | 0.003731 | 0.000000 | 通过 |
| P3-2 | new_datasets/wl/vs/random_dfr | 0.022084 | 0.000000 | 通过 |
| P3-2 | new_datasets/wl/vs/simatta_dfr | 0.015745 | 0.000000 | 通过 |
| P3-3 | track/1/single/vs/fixed_fusion | 0.014049 | 0.000000 | 通过 |
| P3-3 | track/1/single/vs/dir_source_anchor&#124;S | 0.025412 | 0.000000 | 通过 |
| P3-3 | track/1/single/vs/random_dfr | 0.087543 | 0.000000 | 通过 |
| P3-3 | track/1/single/vs/simatta_dfr | 0.128687 | 0.000000 | 通过 |
| P3-3 | track/1/wl/vs/fixed_fusion | 0.009532 | 0.000000 | 通过 |
| P3-3 | track/1/wl/vs/dir_source_anchor&#124;S | 0.002920 | 0.000000 | 通过 |
| P3-3 | track/1/wl/vs/random_dfr | 0.021018 | 0.000000 | 通过 |
| P3-3 | track/1/wl/vs/simatta_dfr | 0.026898 | 0.000000 | 通过 |
| P3-3 | track/1/wl | 0.755543 | 0.760000 | 未通过 |
| P3-4 | backbone/gcn/single/vs/gnn_raw | 0.041813 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/single/vs/fixed_fusion | 0.002292 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/single/vs/dir_source_anchor&#124;S | 0.018942 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/single/vs/random_dfr | 0.099769 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/single/vs/simatta_dfr | 0.079442 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/wl/vs/gnn_raw | 0.012866 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/wl/vs/fixed_fusion | 0.004550 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/wl/vs/dir_source_anchor&#124;S | 0.001559 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/wl/vs/random_dfr | 0.018536 | 0.000000 | 通过 |
| P3-4 | backbone/gcn/wl/vs/simatta_dfr | 0.000771 | 0.000000 | 通过 |
| P3-4 | backbone/gin/single/vs/gnn_raw | 0.051626 | 0.000000 | 通过 |
| P3-4 | backbone/gin/single/vs/fixed_fusion | 0.012585 | 0.000000 | 通过 |
| P3-4 | backbone/gin/single/vs/dir_source_anchor&#124;S | 0.024410 | 0.000000 | 通过 |
| P3-4 | backbone/gin/single/vs/random_dfr | 0.091566 | 0.000000 | 通过 |
| P3-4 | backbone/gin/single/vs/simatta_dfr | 0.080175 | 0.000000 | 通过 |
| P3-4 | backbone/gin/wl/vs/gnn_raw | 0.016834 | 0.000000 | 通过 |
| P3-4 | backbone/gin/wl/vs/fixed_fusion | 0.009191 | 0.000000 | 通过 |
| P3-4 | backbone/gin/wl/vs/dir_source_anchor&#124;S | 0.001405 | 0.000000 | 通过 |
| P3-4 | backbone/gin/wl/vs/random_dfr | 0.014915 | 0.000000 | 通过 |
| P3-4 | backbone/gin/wl/vs/simatta_dfr | 0.005127 | 0.000000 | 通过 |
| P3-4 | backbone/gine/single/vs/gnn_raw | 0.041431 | 0.000000 | 通过 |
| P3-4 | backbone/gine/single/vs/fixed_fusion | 0.010712 | 0.000000 | 通过 |
| P3-4 | backbone/gine/single/vs/dir_source_anchor&#124;S | 0.025435 | 0.000000 | 通过 |
| P3-4 | backbone/gine/single/vs/random_dfr | 0.100009 | 0.000000 | 通过 |
| P3-4 | backbone/gine/single/vs/simatta_dfr | 0.129614 | 0.000000 | 通过 |
| P3-4 | backbone/gine/wl/vs/gnn_raw | 0.010785 | 0.000000 | 通过 |
| P3-4 | backbone/gine/wl/vs/fixed_fusion | 0.008039 | 0.000000 | 通过 |
| P3-4 | backbone/gine/wl/vs/dir_source_anchor&#124;S | 0.002168 | 0.000000 | 通过 |
| P3-4 | backbone/gine/wl/vs/random_dfr | 0.023882 | 0.000000 | 通过 |
| P3-4 | backbone/gine/wl/vs/simatta_dfr | 0.025093 | 0.000000 | 通过 |
| P3-4 | direction/up/single/vs/gnn_raw | 0.054468 | 0.000000 | 通过 |
| P3-4 | direction/up/single/vs/fixed_fusion | 0.015473 | 0.000000 | 通过 |
| P3-4 | direction/up/single/vs/dir_source_anchor&#124;S | 0.011672 | 0.000000 | 通过 |
| P3-4 | direction/up/single/vs/random_dfr | 0.071975 | 0.000000 | 通过 |
| P3-4 | direction/up/single/vs/simatta_dfr | 0.056676 | 0.000000 | 通过 |
| P3-4 | direction/up/wl/vs/gnn_raw | 0.020329 | 0.000000 | 通过 |
| P3-4 | direction/up/wl/vs/fixed_fusion | 0.012169 | 0.000000 | 通过 |
| P3-4 | direction/up/wl/vs/dir_source_anchor&#124;S | -0.002415 | 0.000000 | 未通过 |
| P3-4 | direction/up/wl/vs/random_dfr | 0.012283 | 0.000000 | 通过 |
| P3-4 | direction/up/wl/vs/simatta_dfr | -0.002132 | 0.000000 | 未通过 |
| P3-4 | direction/down/single/vs/gnn_raw | 0.033330 | 0.000000 | 通过 |
| P3-4 | direction/down/single/vs/fixed_fusion | 0.002895 | 0.000000 | 通过 |
| P3-4 | direction/down/single/vs/dir_source_anchor&#124;S | 0.035689 | 0.000000 | 通过 |
| P3-4 | direction/down/single/vs/random_dfr | 0.123991 | 0.000000 | 通过 |
| P3-4 | direction/down/single/vs/simatta_dfr | 0.156067 | 0.000000 | 通过 |
| P3-4 | direction/down/wl/vs/gnn_raw | 0.005035 | 0.000000 | 通过 |
| P3-4 | direction/down/wl/vs/fixed_fusion | 0.002819 | 0.000000 | 通过 |
| P3-4 | direction/down/wl/vs/dir_source_anchor&#124;S | 0.006112 | 0.000000 | 通过 |
| P3-4 | direction/down/wl/vs/random_dfr | 0.028801 | 0.000000 | 通过 |
| P3-4 | direction/down/wl/vs/simatta_dfr | 0.031651 | 0.000000 | 通过 |
| P3-4 | all/single/vs/gnn_raw | 0.043899 | 0.000000 | 通过 |
| P3-4 | all/single/vs/wl_raw | 0.006532 | 0.000000 | 通过 |
| P3-4 | all/single/vs/fixed_fusion | 0.009184 | 0.000000 | 通过 |
| P3-4 | all/single/vs/plain_source_ridge | 0.035565 | 0.000000 | 通过 |
| P3-4 | all/single/vs/size_weighted_wl/1&#124;S | 0.038748 | 0.000000 | 通过 |
| P3-4 | all/single/vs/dir_source_anchor&#124;S | 0.023681 | 0.000000 | 通过 |
| P3-4 | all/single/vs/random_dfr | 0.097983 | 0.000000 | 通过 |
| P3-4 | all/single/vs/simatta_dfr | 0.106371 | 0.000000 | 通过 |
| P3-4 | all/single/vs/ad_v2_dir_anchored | 0.023738 | 0.000000 | 通过 |
| P3-4 | all/single/vs/ad_v2_unified | 0.002118 | 0.000000 | 通过 |
| P3-4 | all/single/vs/ad_v3_dir_intercept | 0.021934 | 0.000000 | 通过 |
| P3-4 | all/single/vs/ad_v3_dir_platt | 0.026893 | 0.000000 | 通过 |
| P3-4 | all/single/vs/ad_v3_unified_v2dir | -0.000978 | 0.000000 | 未通过 |
| P3-4 | all/single/vs/ad_v3_unified_v2dir_nested_oof | -0.000708 | 0.000000 | 未通过 |
| P3-4 | all/single/vs/ad_v3_unified_no_reweight | 0.000061 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/gnn_raw | 0.012682 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/wl_raw | 0.010006 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/fixed_fusion | 0.007494 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/plain_source_ridge | 0.008924 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/size_weighted_wl/1&#124;S | 0.007903 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/dir_source_anchor&#124;S | 0.001848 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/random_dfr | 0.020542 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/simatta_dfr | 0.014759 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/ad_v2_dir_anchored | -0.001432 | 0.000000 | 未通过 |
| P3-4 | all/wl/vs/ad_v2_unified | 0.001921 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/ad_v3_dir_intercept | -0.000927 | 0.000000 | 未通过 |
| P3-4 | all/wl/vs/ad_v3_dir_platt | 0.002156 | 0.000000 | 通过 |
| P3-4 | all/wl/vs/ad_v3_unified_v2dir | -0.000652 | 0.000000 | 未通过 |
| P3-4 | all/wl/vs/ad_v3_unified_v2dir_nested_oof | -0.000385 | 0.000000 | 未通过 |
| P3-4 | all/wl/vs/ad_v3_unified_no_reweight | -0.000018 | 0.000000 | 未通过 |

完整逐单元指标、双视图、稳定性及配对区间见 [results_aggregate.json](results_aggregate.json)。
