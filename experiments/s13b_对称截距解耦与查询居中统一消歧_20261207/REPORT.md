# S13b 评分台账

共 94 单元，30 Scope。

## 回放一致性

| 轨道 | 检查数 | 最大 AUC 偏差 |
| --- | ---: | ---: |
| 1 | 1852 | 2.22044605e-16 |
| 2 | 2400 | 0 |

## P3b 门槛

| 门槛 | 验收项 | 值 | 阈值 | 结果 |
| --- | --- | ---: | ---: | --- |
| P3b-1 | DD/up/gin/vs/dir_source_anchor&#124;S | 0.000000 | -0.005000 | 通过 |
| P3b-1 | molhiv/up/gcn/vs/dir_source_anchor&#124;S | 0.000000 | -0.005000 | 通过 |
| P3b-1 | DD/up/gin/vs/ad_v2_dir_anchored | 0.160196 | 0.100000 | 通过 |
| P3b-1 | mol/full_gine/H3 | 0.669084 | 0.710000 | 未通过 |
| P3b-1 | molhiv/up/gin | 0.657137 | 0.680000 | 未通过 |
| P3b-2 | mol/full_gine/H3 | 0.679451 | 0.700000 | 未通过 |
| P3b-2 | molhiv/up/gin | 0.632251 | 0.670000 | 未通过 |
| P3b-2 | new_datasets/single/vs/gnn_raw | 0.038128 | 0.000000 | 通过 |
| P3b-2 | new_datasets/single/vs/tent | 0.037986 | 0.000000 | 通过 |
| P3b-2 | new_datasets/single/vs/fixed_fusion | 0.002611 | 0.000000 | 通过 |
| P3b-2 | new_datasets/single/vs/dir_source_anchor&#124;S | 0.029371 | 0.000000 | 通过 |
| P3b-2 | new_datasets/single/vs/random_dfr | 0.111252 | 0.000000 | 通过 |
| P3b-2 | new_datasets/single/vs/simatta_dfr | 0.114468 | 0.000000 | 通过 |
| P3b-2 | new_datasets/wl/vs/gnn_raw | 0.006869 | 0.000000 | 通过 |
| P3b-2 | new_datasets/wl/vs/tent | 0.006721 | 0.000000 | 通过 |
| P3b-2 | new_datasets/wl/vs/fixed_fusion | 0.004254 | 0.000000 | 通过 |
| P3b-2 | new_datasets/wl/vs/dir_source_anchor&#124;S | 0.004430 | 0.000000 | 通过 |
| P3b-2 | new_datasets/wl/vs/random_dfr | 0.022783 | 0.000000 | 通过 |
| P3b-2 | new_datasets/wl/vs/simatta_dfr | 0.016443 | 0.000000 | 通过 |
| P3b-3 | track/1/single/vs/fixed_fusion | 0.015656 | 0.000000 | 通过 |
| P3b-3 | track/1/single/vs/dir_source_anchor&#124;S | 0.027019 | 0.000000 | 通过 |
| P3b-3 | track/1/single/vs/random_dfr | 0.089150 | 0.000000 | 通过 |
| P3b-3 | track/1/single/vs/simatta_dfr | 0.130294 | 0.000000 | 通过 |
| P3b-3 | track/1/wl/vs/fixed_fusion | 0.010870 | 0.000000 | 通过 |
| P3b-3 | track/1/wl/vs/dir_source_anchor&#124;S | 0.004258 | 0.000000 | 通过 |
| P3b-3 | track/1/wl/vs/random_dfr | 0.022356 | 0.000000 | 通过 |
| P3b-3 | track/1/wl/vs/simatta_dfr | 0.028236 | 0.000000 | 通过 |
| P3b-3 | track/1/wl | 0.756881 | 0.760000 | 未通过 |
| P3b-4 | backbone/gcn/single/vs/gnn_raw | 0.044532 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/single/vs/fixed_fusion | 0.005011 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/single/vs/dir_source_anchor&#124;S | 0.021661 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/single/vs/random_dfr | 0.102487 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/single/vs/simatta_dfr | 0.082160 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/single/vs/ad_v2_unified | -0.000025 | 0.000000 | 未通过 |
| P3b-4 | backbone/gcn/wl/vs/gnn_raw | 0.013769 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/wl/vs/fixed_fusion | 0.005452 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/wl/vs/dir_source_anchor&#124;S | 0.002461 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/wl/vs/random_dfr | 0.019438 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/wl/vs/simatta_dfr | 0.001674 | 0.000000 | 通过 |
| P3b-4 | backbone/gcn/wl/vs/ad_v2_unified | 0.001107 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/single/vs/gnn_raw | 0.052353 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/single/vs/fixed_fusion | 0.013312 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/single/vs/dir_source_anchor&#124;S | 0.025137 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/single/vs/random_dfr | 0.092293 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/single/vs/simatta_dfr | 0.080902 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/single/vs/ad_v2_unified | 0.005779 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/wl/vs/gnn_raw | 0.017351 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/wl/vs/fixed_fusion | 0.009709 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/wl/vs/dir_source_anchor&#124;S | 0.001923 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/wl/vs/random_dfr | 0.015433 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/wl/vs/simatta_dfr | 0.005645 | 0.000000 | 通过 |
| P3b-4 | backbone/gin/wl/vs/ad_v2_unified | 0.004040 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/single/vs/gnn_raw | 0.042335 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/single/vs/fixed_fusion | 0.011616 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/single/vs/dir_source_anchor&#124;S | 0.026339 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/single/vs/random_dfr | 0.100913 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/single/vs/simatta_dfr | 0.130518 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/single/vs/ad_v2_unified | 0.003866 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/wl/vs/gnn_raw | 0.011773 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/wl/vs/fixed_fusion | 0.009027 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/wl/vs/dir_source_anchor&#124;S | 0.003156 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/wl/vs/random_dfr | 0.024869 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/wl/vs/simatta_dfr | 0.026081 | 0.000000 | 通过 |
| P3b-4 | backbone/gine/wl/vs/ad_v2_unified | 0.002960 | 0.000000 | 通过 |
| P3b-4 | direction/up/single/vs/gnn_raw | 0.057616 | 0.000000 | 通过 |
| P3b-4 | direction/up/single/vs/fixed_fusion | 0.018621 | 0.000000 | 通过 |
| P3b-4 | direction/up/single/vs/dir_source_anchor&#124;S | 0.014820 | 0.000000 | 通过 |
| P3b-4 | direction/up/single/vs/random_dfr | 0.075122 | 0.000000 | 通过 |
| P3b-4 | direction/up/single/vs/simatta_dfr | 0.059824 | 0.000000 | 通过 |
| P3b-4 | direction/up/single/vs/ad_v2_unified | 0.007944 | 0.000000 | 通过 |
| P3b-4 | direction/up/wl/vs/gnn_raw | 0.021283 | 0.000000 | 通过 |
| P3b-4 | direction/up/wl/vs/fixed_fusion | 0.013123 | 0.000000 | 通过 |
| P3b-4 | direction/up/wl/vs/dir_source_anchor&#124;S | -0.001461 | 0.000000 | 未通过 |
| P3b-4 | direction/up/wl/vs/random_dfr | 0.013237 | 0.000000 | 通过 |
| P3b-4 | direction/up/wl/vs/simatta_dfr | -0.001178 | 0.000000 | 未通过 |
| P3b-4 | direction/up/wl/vs/ad_v2_unified | 0.006080 | 0.000000 | 通过 |
| P3b-4 | direction/down/single/vs/gnn_raw | 0.032754 | 0.000000 | 通过 |
| P3b-4 | direction/down/single/vs/fixed_fusion | 0.002319 | 0.000000 | 通过 |
| P3b-4 | direction/down/single/vs/dir_source_anchor&#124;S | 0.035113 | 0.000000 | 通过 |
| P3b-4 | direction/down/single/vs/random_dfr | 0.123415 | 0.000000 | 通过 |
| P3b-4 | direction/down/single/vs/simatta_dfr | 0.155491 | 0.000000 | 通过 |
| P3b-4 | direction/down/single/vs/ad_v2_unified | -0.001135 | 0.000000 | 未通过 |
| P3b-4 | direction/down/wl/vs/gnn_raw | 0.005797 | 0.000000 | 通过 |
| P3b-4 | direction/down/wl/vs/fixed_fusion | 0.003581 | 0.000000 | 通过 |
| P3b-4 | direction/down/wl/vs/dir_source_anchor&#124;S | 0.006874 | 0.000000 | 通过 |
| P3b-4 | direction/down/wl/vs/random_dfr | 0.029563 | 0.000000 | 通过 |
| P3b-4 | direction/down/wl/vs/simatta_dfr | 0.032413 | 0.000000 | 通过 |
| P3b-4 | direction/down/wl/vs/ad_v2_unified | -0.000522 | 0.000000 | 未通过 |
| P3b-4 | all/single/vs/gnn_raw | 0.045185 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/wl_raw | 0.007818 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/fixed_fusion | 0.010470 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/plain_source_ridge | 0.036851 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/size_weighted_wl/1&#124;S | 0.040034 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/dir_source_anchor&#124;S | 0.024967 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/random_dfr | 0.099269 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/simatta_dfr | 0.107658 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/ad_v2_dir_anchored | 0.025024 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/ad_v2_unified | 0.003404 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/ad_v4_dir_sym | 0.022484 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/ad_v4_unified_unit | 0.001074 | 0.000000 | 通过 |
| P3b-4 | all/single/vs/ad_v4_unified_v2dir | -0.000144 | 0.000000 | 未通过 |
| P3b-4 | all/wl/vs/gnn_raw | 0.013540 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/wl_raw | 0.010864 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/fixed_fusion | 0.008352 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/plain_source_ridge | 0.009782 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/size_weighted_wl/1&#124;S | 0.008761 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/dir_source_anchor&#124;S | 0.002706 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/random_dfr | 0.021400 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/simatta_dfr | 0.015617 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/ad_v2_dir_anchored | -0.000574 | 0.000000 | 未通过 |
| P3b-4 | all/wl/vs/ad_v2_unified | 0.002779 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/ad_v4_dir_sym | -0.000135 | 0.000000 | 未通过 |
| P3b-4 | all/wl/vs/ad_v4_unified_unit | 0.000600 | 0.000000 | 通过 |
| P3b-4 | all/wl/vs/ad_v4_unified_v2dir | -0.000156 | 0.000000 | 未通过 |

完整逐单元指标、双视图、稳定性及配对区间见 [results_aggregate.json](results_aggregate.json)。
