# Track B · Round 5 | Five-view graph transfer

**Round5, the sole predeclared primary, missed DisRFM-H on both shifts.** Its 73.1055% Edge and 73.4784% Node scores were 0.0278 and 0.1549 percentage points below the references. It exceeded E and S on both shifts and H on Mutagenicity and NCI1 individually. PROTEINS averaged 74.5543% Edge and 74.2793% Node, still 0.8257 and 1.4007 points below H.

**The prespecified R5_AnchorClosed control exceeded H on both shifts**, reaching 73.6818% Edge (+0.5484) and 74.1643% Node (+0.5310). Even its lowest of five seed macros exceeded the H point references. It uses the same learned ranking with Guard’s positive count on every closed transfer. It remains a diagnostic control. The primary was fixed before training and has not been replaced.

The main loss came from using raw thresholds for transfers to smaller graphs. On NCI1 0→3 the five-view score predicted about 60% positive on both shifts against 32–34% actual prevalence. The anchor changed accuracy from 51.06% to 63.58% on Edge and from 52.63% to 64.16% on Node. The two policies produce identical probabilities on the 24 larger closed transfers and all 24 partial or fully open transfers.

## Unified results

All scores use five seed-level evaluations per direction, 12 equally weighted ordered transfers per dataset and three equally weighted datasets. ACC, AUC and balanced accuracy are percentages. NLL uses natural logarithms. Deltas are percentage points. Seed SD is the sample standard deviation of the five seed macros. Reported E, S and H values come from tables 17–22 of `/root/autodl-tmp/TQG-GDA/docs/disrfm_baseline.md`. Reference macros average the three printed two-decimal dataset means. Wins compare the unrounded five-seed mean against the printed one-decimal direction mean, with ties excluded. These are point comparisons, with no paired significance claim.

### Edge Shift

| Method | Mutagenicity | NCI1 | PROTEINS | Macro ACC | Δ H | AUC | Bal. ACC | NLL | Seed SD | H wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Round5 · primary** | 74.8825 | 69.8796 | 74.5543 | 73.1055 | -0.0278 | 75.26 | 66.83 | 0.5459 | 0.1691 | 17/36 |
| R5_AnchorClosed | 75.2729 | 71.2180 | 74.5543 | 73.6818 | +0.5484 | 75.26 | 66.71 | 0.5411 | 0.2061 | 19/36 |
| R5_RawClosed | 74.7565 | 68.5148 | 74.5543 | 72.6085 | -0.5248 | 75.26 | 67.51 | 0.5575 | 0.1296 | 17/36 |
| Round4 | 73.7110 | 70.4167 | 74.6446 | 72.9241 | -0.2092 | 74.04 | 66.12 | 0.5557 | 0.2514 | 16/36 |
| Round 3 NewMean | 73.4343 | 70.7904 | 74.4831 | 72.9026 | -0.2308 | 74.46 | 65.79 | 0.5530 | 0.1126 | 20/36 |
| Guard | 73.5479 | 69.4895 | 72.1984 | 71.7453 | -1.3881 | 73.36 | 65.97 | 0.5770 | 0.2911 | 11/36 |
| V16 | 73.5432 | 67.2090 | 71.7009 | 70.8177 | -2.3156 | 73.23 | 66.62 | 0.5897 | 0.2053 | 12/36 |
| V3 | 73.5141 | 69.5101 | 72.8913 | 71.9718 | -1.1615 | 73.36 | 65.52 | 0.5779 | 0.3381 | 13/36 |
| RingGINE | 76.1318 | 59.0104 | 50.2081 | 61.7834 | -11.3499 | 71.55 | 64.04 | 0.7453 | 0.3899 | 9/36 |
| NormWL | 74.7135 | 65.3662 | 53.4424 | 64.5074 | -8.6260 | 73.21 | 65.73 | 0.6593 | 0.0571 | 15/36 |
| Raw5 | 74.7565 | 68.5148 | 54.5562 | 65.9425 | -7.1908 | 74.84 | 66.71 | 0.6433 | 0.0876 | 14/36 |
| V3pre | 73.4864 | 68.3469 | 71.0334 | 70.9556 | -2.1777 | 73.36 | 66.11 | 0.5839 | 0.2811 | 11/36 |
| DisRFM-E | 72.92 | 68.37 | 73.12 | 71.4700 | -1.6633 | — | — | — | — | — |
| DisRFM-S | 74.68 | 68.99 | 73.73 | 72.4667 | -0.6667 | — | — | — | — | — |
| DisRFM-H | 74.32 | 69.70 | 75.38 | 73.1333 | +0.0000 | — | — | — | — | — |

Round5 moved accuracy by +0.1814 and AUC by +1.2150 points versus Round4. Its macro gaps to E, S and H were +1.6355, +0.6388 and -0.0278. The primary seed macros ranged from 72.8501 to 73.2920. The anchored control ranged from 73.3699 to 73.9321.

### Node Shift

| Method | Mutagenicity | NCI1 | PROTEINS | Macro ACC | Δ H | AUC | Bal. ACC | NLL | Seed SD | H wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Round5 · primary** | 75.4483 | 70.7076 | 74.2793 | 73.4784 | -0.1549 | 75.60 | 67.35 | 0.5406 | 0.1482 | 17/36 |
| R5_AnchorClosed | 75.7097 | 72.5040 | 74.2793 | 74.1643 | +0.5310 | 75.60 | 67.40 | 0.5354 | 0.1722 | 21/36 |
| R5_RawClosed | 74.9209 | 67.9520 | 74.2793 | 72.3841 | -1.2493 | 75.60 | 67.62 | 0.5550 | 0.0741 | 16/36 |
| Round4 | 74.3784 | 71.1966 | 74.0578 | 73.2109 | -0.4224 | 74.33 | 66.53 | 0.5546 | 0.1225 | 17/36 |
| Round 3 NewMean | 74.4675 | 71.6188 | 74.0945 | 73.3936 | -0.2397 | 74.74 | 66.53 | 0.5511 | 0.2220 | 18/36 |
| Guard | 74.4090 | 70.8107 | 66.1811 | 70.4669 | -3.1664 | 73.43 | 66.80 | 0.5946 | 0.1445 | 14/36 |
| V16 | 74.3613 | 69.1698 | 65.8586 | 69.7966 | -3.8368 | 73.51 | 67.04 | 0.6040 | 0.1086 | 13/36 |
| V3 | 74.2338 | 70.4776 | 67.0908 | 70.6007 | -3.0326 | 73.43 | 66.17 | 0.5977 | 0.1502 | 13/36 |
| RingGINE | 76.0887 | 58.5595 | 48.5347 | 61.0610 | -12.5724 | 71.80 | 64.06 | 0.7228 | 0.2236 | 9/36 |
| NormWL | 74.4598 | 66.6773 | 52.8391 | 64.6587 | -8.9746 | 73.95 | 66.12 | 0.6459 | 0.0760 | 13/36 |
| Raw5 | 74.9209 | 67.9520 | 53.3259 | 65.3996 | -8.2337 | 75.27 | 66.70 | 0.6327 | 0.1101 | 13/36 |
| V3pre | 74.2000 | 69.4520 | 64.0639 | 69.2386 | -4.3947 | 73.43 | 66.69 | 0.6030 | 0.2150 | 10/36 |
| DisRFM-E | 73.58 | 68.92 | 73.87 | 72.1233 | -1.5100 | — | — | — | — | — |
| DisRFM-S | 74.75 | 69.82 | 74.83 | 73.1333 | -0.5000 | — | — | — | — | — |
| DisRFM-H | 74.73 | 70.49 | 75.68 | 73.6333 | +0.0000 | — | — | — | — | — |

Round5 moved accuracy by +0.2675 and AUC by +1.2689 points versus Round4. Its macro gaps to E, S and H were +1.3551, +0.3451 and -0.1549. The primary seed macros ranged from 73.2716 to 73.6406. The anchored control ranged from 73.9116 to 74.3247.

RingGINE and NormWL denote the individual OOF-calibrated logits thresholded at zero, without a transfer-specific decision layer. Raw5 is the unadjusted five-view decision threshold after fusion and size shrinkage on every transfer. R5_RawClosed uses it only on closed gates. All open and partial gates use the same transport policy in the primary and both required controls. None of the component rows is an alternative primary.

## Direction wins against DisRFM-H

| Shift | Dataset | H | Round5 | Δ H | Wins | Anchor | Δ H | Wins | RawClosed | Δ H | Wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Edge | Mutagenicity | 74.32 | 74.8825 | +0.5625 | 7/12 | 75.2729 | +0.9529 | 8/12 | 74.7565 | +0.4365 | 8/12 |
| Edge | NCI1 | 69.70 | 69.8796 | +0.1796 | 7/12 | 71.2180 | +1.5180 | 8/12 | 68.5148 | -1.1852 | 6/12 |
| Edge | PROTEINS | 75.38 | 74.5543 | -0.8257 | 3/12 | 74.5543 | -0.8257 | 3/12 | 74.5543 | -0.8257 | 3/12 |
| Node | Mutagenicity | 74.73 | 75.4483 | +0.7183 | 7/12 | 75.7097 | +0.9797 | 8/12 | 74.9209 | +0.1909 | 7/12 |
| Node | NCI1 | 70.49 | 70.7076 | +0.2176 | 7/12 | 72.5040 | +2.0140 | 10/12 | 67.9520 | -2.5380 | 6/12 |
| Node | PROTEINS | 75.68 | 74.2793 | -1.4007 | 3/12 | 74.2793 | -1.4007 | 3/12 | 74.2793 | -1.4007 | 3/12 |

## Why the threshold mattered

Only 12 transfers per shift separate Round5 and R5_AnchorClosed. The table measures their differences on this subset. A positive delta favors the fully anchored control. Corrections and newly introduced errors use all prediction changes on the same graphs, averaged equally over seeds and directions. Positive-rate MAE uses the absolute error against target prevalence revealed during evaluation.

| Shift | Dataset | Round5 | Anchor | Δ ACC | Raw rate MAE | Anchor rate MAE | Flipped % | Fixed % | Harmed % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Edge | Mutagenicity | 74.21 | 74.99 | 0.78 | 7.63 | 3.73 | 5.33 | 3.05 | 2.27 |
| Edge | NCI1 | 67.80 | 70.47 | 2.68 | 13.57 | 13.22 | 15.83 | 9.25 | 6.58 |
| Node | Mutagenicity | 74.74 | 75.26 | 0.52 | 4.49 | 3.78 | 5.67 | 3.09 | 2.57 |
| Node | NCI1 | 68.11 | 71.70 | 3.59 | 13.27 | 10.07 | 14.27 | 8.93 | 5.34 |

- **NCI1** accounted for 1.3384 of the 1.7288 summed dataset points gained by anchoring Edge, and 1.7964 of 2.0577 on Node. On 0→2, anchoring also gained 4.07 and 6.91 points. Improvements were uneven. Edge 1→2 lost 2.03 points and Node 2→3 lost 2.02. The anchored control changed macro balanced accuracy by −0.1153 Edge and +0.0493 Node. Rank AUC was effectively unchanged. A raw logit threshold learned from source folds did not reliably transport across sizes.
- **Mutagenicity** showed strong stand-alone RingGINE accuracy of 76.1318% Edge and 76.0887% Node. On Edge 3→0 the new fused ranking reached 68.49% versus Guard’s 64.13%, while RingGINE reached 73.75%. The source-loss fit often favored NormWL, so adding the stronger view did not recover its full target gain. The closed-gate count constraint also limits possible corrections.
- **PROTEINS** used only mean transport or the partial gate. Anchoring all closed cases cannot change its results. On 1→3 the primary reached 77.06% Edge and 73.26% Node, but AUC was only 63.79% and 58.46%. Hard positive rates of 96.77% and 89.18% indicate dependence on prevalence. Improving this ranking remains more important than further threshold changes.
- **Reference fidelity** is limited by the missing Track A `data.py` helper. This run reproduced the supplied kernel construction and implemented the missing finite-map logistic solver with unit L2 penalty and a free intercept. The stand-alone source-calibrated NormWL did not reproduce the quoted NCI1 accuracies. Its 74.54% and 75.99% AUC show that it still contributed useful ranking information. Track A’s external numbers are context only.

### Mean fusion weights after shrinkage

| Shift | Dataset | V3pre | DisGNN-K0 | Structural | RingGINE | NormWL |
| --- | --- | --- | --- | --- | --- | --- |
| Edge | Mutagenicity | 18.71 | 16.32 | 11.50 | 9.88 | 43.59 |
| Edge | NCI1 | 18.62 | 17.26 | 4.96 | 2.52 | 56.65 |
| Edge | PROTEINS | 22.99 | 17.15 | 50.91 | 1.96 | 6.99 |
| Node | Mutagenicity | 19.08 | 13.51 | 13.14 | 9.54 | 44.72 |
| Node | NCI1 | 15.24 | 9.51 | 7.65 | 5.79 | 61.80 |
| Node | PROTEINS | 20.45 | 20.84 | 42.89 | 3.00 | 12.81 |

## All 72 directions

Each table contains twelve directed transfers. Round5 is primary. Anchor and RawClosed are the two prespecified decision controls. The decision column identifies the primary component used. Partial means the smooth gate combines anchored and mean-matched logits. The detailed CSV includes each direction’s E, S and H references, every view weight before and after shrinkage, estimated prior and post-freeze truth.

### PROTEINS · Edge Shift

Round5 won **3/12** versus H. Anchor won 3/12 and RawClosed won 3/12.

| Pair | Decision | H | Round5 | Δ H | Anchor | RawClosed | R4 | AUC | Bal. ACC | NLL | Pred + % | True + % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0→1 | partial | 77.00 | 71.0072 | -5.9928 | 71.01 | 71.01 | 71.22 | 63.75 | 58.20 | 0.6007 | 18.78 | 26.62 |
| 0→2 | partial | 67.40 | 66.4029 | -0.9971 | 66.40 | 66.40 | 66.55 | 63.65 | 63.89 | 0.6580 | 31.29 | 42.45 |
| 0→3 | partial | 75.90 | 71.4695 | -4.4305 | 71.47 | 71.47 | 71.90 | 67.16 | 47.13 | 0.5353 | 95.34 | 75.99 |
| 1→0 | mean | 85.60 | 84.2446 | -1.3554 | 84.24 | 84.24 | 83.96 | 69.12 | 62.50 | 0.4693 | 9.14 | 16.55 |
| 1→2 | mean | 67.90 | 67.3381 | -0.5619 | 67.34 | 67.34 | 68.78 | 73.25 | 64.73 | 0.6179 | 30.50 | 42.45 |
| 1→3 | mean | 75.90 | 77.0609 | +1.1609 | 77.06 | 77.06 | 75.84 | 63.79 | 53.77 | 0.5290 | 96.77 | 75.99 |
| 2→0 | mean | 84.30 | 83.6691 | -0.6309 | 83.67 | 83.67 | 83.38 | 66.83 | 63.38 | 0.4548 | 10.72 | 16.55 |
| 2→1 | mean | 74.90 | 73.7410 | -1.1590 | 73.74 | 73.74 | 74.24 | 71.86 | 62.13 | 0.5381 | 19.50 | 26.62 |
| 2→3 | mean | 74.50 | 78.2796 | +3.7796 | 78.28 | 78.28 | 77.92 | 71.36 | 58.55 | 0.4926 | 92.40 | 75.99 |
| 3→0 | mean | 83.80 | 80.7914 | -3.0086 | 80.79 | 80.79 | 79.21 | 63.30 | 62.17 | 0.4852 | 14.03 | 16.55 |
| 3→1 | mean | 74.40 | 72.2302 | -2.1698 | 72.23 | 72.23 | 73.67 | 67.77 | 58.26 | 0.5566 | 16.26 | 26.62 |
| 3→2 | mean | 62.90 | 68.4173 | +5.5173 | 68.42 | 68.42 | 69.06 | 72.56 | 67.82 | 0.6127 | 43.38 | 42.45 |

### PROTEINS · Node Shift

Round5 won **3/12** versus H. Anchor won 3/12 and RawClosed won 3/12.

| Pair | Decision | H | Round5 | Δ H | Anchor | RawClosed | R4 | AUC | Bal. ACC | NLL | Pred + % | True + % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0→1 | partial | 76.40 | 72.5180 | -3.8820 | 72.52 | 72.52 | 73.02 | 62.30 | 59.67 | 0.6000 | 18.35 | 26.26 |
| 0→2 | partial | 69.00 | 64.8921 | -4.1079 | 64.89 | 64.89 | 64.60 | 65.44 | 62.72 | 0.6560 | 33.67 | 42.45 |
| 0→3 | partial | 75.90 | 73.6201 | -2.2799 | 73.62 | 73.62 | 73.19 | 68.50 | 52.86 | 0.5308 | 91.97 | 75.63 |
| 1→0 | mean | 84.10 | 79.8561 | -4.2439 | 79.86 | 79.86 | 77.84 | 66.52 | 60.30 | 0.4900 | 13.38 | 17.27 |
| 1→2 | mean | 67.20 | 66.4029 | -0.7971 | 66.40 | 66.40 | 66.33 | 73.57 | 63.43 | 0.6205 | 28.27 | 42.45 |
| 1→3 | mean | 75.70 | 73.2616 | -2.4384 | 73.26 | 73.26 | 71.97 | 58.46 | 54.32 | 0.5772 | 89.18 | 75.63 |
| 2→0 | mean | 84.30 | 84.8921 | +0.5921 | 84.89 | 84.89 | 84.68 | 67.95 | 61.36 | 0.4504 | 6.62 | 17.27 |
| 2→1 | mean | 75.50 | 73.1655 | -2.3345 | 73.17 | 73.17 | 74.10 | 68.16 | 61.16 | 0.5467 | 19.42 | 26.26 |
| 2→3 | mean | 75.70 | 77.3477 | +1.6477 | 77.35 | 77.35 | 78.06 | 68.94 | 57.82 | 0.5142 | 92.11 | 75.63 |
| 3→0 | mean | 83.90 | 80.7914 | -3.1086 | 80.79 | 80.79 | 80.29 | 72.07 | 60.37 | 0.4564 | 12.01 | 17.27 |
| 3→1 | mean | 74.40 | 73.9568 | -0.4432 | 73.96 | 73.96 | 73.96 | 67.87 | 60.20 | 0.5459 | 16.19 | 26.26 |
| 3→2 | mean | 66.10 | 70.6475 | +4.5475 | 70.65 | 70.65 | 70.65 | 74.07 | 69.69 | 0.5947 | 40.72 | 42.45 |

### Mutagenicity · Edge Shift

Round5 won **7/12** versus H. Anchor won 8/12 and RawClosed won 8/12.

| Pair | Decision | H | Round5 | Δ H | Anchor | RawClosed | R4 | AUC | Bal. ACC | NLL | Pred + % | True + % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0→1 | raw | 78.30 | 81.1624 | +2.8624 | 83.03 | 81.16 | 79.85 | 88.44 | 81.18 | 0.4258 | 39.63 | 33.30 |
| 0→2 | raw | 71.30 | 75.3875 | +4.0875 | 75.50 | 75.39 | 75.24 | 83.35 | 76.04 | 0.5156 | 51.00 | 42.99 |
| 0→3 | raw | 67.70 | 68.9401 | +1.2401 | 68.98 | 68.94 | 68.50 | 76.13 | 68.28 | 0.5939 | 60.44 | 53.64 |
| 1→0 | anchor | 76.30 | 79.1697 | +2.8697 | 79.17 | 78.15 | 77.40 | 86.93 | 79.21 | 0.4551 | 50.66 | 48.62 |
| 1→2 | raw | 79.00 | 80.8856 | +1.8856 | 81.31 | 80.89 | 79.50 | 87.94 | 79.34 | 0.4422 | 34.87 | 42.99 |
| 1→3 | raw | 68.30 | 66.8018 | -1.4982 | 68.96 | 66.80 | 67.45 | 76.37 | 67.65 | 0.6227 | 39.65 | 53.64 |
| 2→0 | anchor | 76.10 | 75.6827 | -0.4173 | 75.68 | 78.28 | 76.09 | 85.00 | 75.41 | 0.4996 | 39.35 | 48.62 |
| 2→1 | anchor | 83.30 | 84.0221 | +0.7221 | 84.02 | 85.39 | 83.28 | 89.61 | 78.20 | 0.3907 | 23.15 | 33.30 |
| 2→3 | raw | 73.30 | 72.0737 | -1.2263 | 72.17 | 72.07 | 70.80 | 79.43 | 71.74 | 0.5563 | 56.17 | 53.64 |
| 3→0 | anchor | 69.20 | 68.4871 | -0.7129 | 68.49 | 67.71 | 63.99 | 76.79 | 68.69 | 0.5938 | 56.73 | 48.62 |
| 3→1 | anchor | 73.00 | 67.3247 | -5.6753 | 67.32 | 64.78 | 65.92 | 75.87 | 68.94 | 0.5884 | 48.52 | 33.30 |
| 3→2 | anchor | 76.00 | 78.6531 | +2.6531 | 78.65 | 77.51 | 76.51 | 86.06 | 79.14 | 0.4856 | 49.35 | 42.99 |

### Mutagenicity · Node Shift

Round5 won **7/12** versus H. Anchor won 8/12 and RawClosed won 7/12.

| Pair | Decision | H | Round5 | Δ H | Anchor | RawClosed | R4 | AUC | Bal. ACC | NLL | Pred + % | True + % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0→1 | raw | 79.80 | 83.0258 | +3.2258 | 84.93 | 83.03 | 81.20 | 89.60 | 82.64 | 0.3953 | 37.56 | 32.66 |
| 0→2 | raw | 71.70 | 75.6089 | +3.9089 | 76.53 | 75.61 | 74.32 | 82.96 | 75.95 | 0.5151 | 46.59 | 40.13 |
| 0→3 | raw | 66.70 | 68.7558 | +2.0558 | 68.41 | 68.76 | 67.45 | 75.87 | 68.39 | 0.5947 | 56.79 | 53.27 |
| 1→0 | anchor | 72.30 | 77.5092 | +5.2092 | 77.51 | 76.57 | 76.00 | 85.09 | 77.13 | 0.4871 | 58.93 | 52.49 |
| 1→2 | raw | 81.10 | 81.3100 | +0.2100 | 81.38 | 81.31 | 80.06 | 88.82 | 79.44 | 0.4152 | 34.72 | 40.13 |
| 1→3 | raw | 68.50 | 68.4424 | -0.0576 | 68.94 | 68.44 | 68.98 | 76.62 | 68.52 | 0.5937 | 50.03 | 53.27 |
| 2→0 | anchor | 74.00 | 75.2583 | +1.2583 | 75.26 | 76.42 | 74.52 | 83.93 | 75.54 | 0.5036 | 45.61 | 52.49 |
| 2→1 | anchor | 84.40 | 86.2362 | +1.8362 | 86.24 | 87.36 | 85.13 | 91.26 | 81.05 | 0.3619 | 24.28 | 32.66 |
| 2→3 | raw | 73.30 | 71.2995 | -2.0005 | 71.39 | 71.30 | 69.62 | 79.71 | 71.40 | 0.5500 | 49.86 | 53.27 |
| 3→0 | anchor | 70.90 | 67.8598 | -3.0402 | 67.86 | 67.27 | 66.79 | 74.41 | 67.42 | 0.6264 | 59.69 | 52.49 |
| 3→1 | anchor | 74.90 | 73.2288 | -1.6712 | 73.23 | 67.93 | 72.68 | 79.55 | 73.52 | 0.5510 | 42.68 | 32.66 |
| 3→2 | anchor | 79.10 | 76.8450 | -2.2550 | 76.85 | 75.06 | 75.81 | 85.83 | 77.73 | 0.4921 | 49.00 | 40.13 |

### NCI1 · Edge Shift

Round5 won **7/12** versus H. Anchor won 8/12 and RawClosed won 6/12.

| Pair | Decision | H | Round5 | Δ H | Anchor | RawClosed | R4 | AUC | Bal. ACC | NLL | Pred + % | True + % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0→1 | raw | 70.20 | 71.8987 | +1.6987 | 73.20 | 71.90 | 73.55 | 83.81 | 72.18 | 0.5462 | 63.45 | 48.98 |
| 0→2 | raw | 63.90 | 62.7653 | -1.1347 | 66.84 | 62.77 | 66.41 | 71.70 | 63.56 | 0.6828 | 61.71 | 46.84 |
| 0→3 | raw | 64.60 | 51.0593 | -13.5407 | 63.58 | 51.06 | 64.47 | 59.06 | 55.69 | 0.8406 | 60.62 | 31.78 |
| 1→0 | anchor | 80.60 | 81.8695 | +1.2695 | 81.87 | 78.91 | 81.48 | 86.55 | 71.08 | 0.4030 | 83.37 | 72.64 |
| 1→2 | raw | 70.70 | 70.3992 | -0.3008 | 68.37 | 70.40 | 68.22 | 78.83 | 69.57 | 0.5571 | 35.66 | 46.84 |
| 1→3 | raw | 68.00 | 69.5238 | +1.5238 | 69.87 | 69.52 | 70.30 | 64.62 | 59.94 | 0.6183 | 20.08 | 31.78 |
| 2→0 | anchor | 75.70 | 76.2610 | +0.5610 | 76.26 | 77.62 | 75.05 | 78.67 | 59.24 | 0.4936 | 91.78 | 72.64 |
| 2→1 | anchor | 71.90 | 70.8082 | -1.0918 | 70.81 | 75.19 | 68.59 | 82.46 | 71.12 | 0.5606 | 65.00 | 48.98 |
| 2→3 | raw | 74.40 | 81.1273 | +6.7273 | 80.97 | 81.13 | 77.78 | 84.52 | 78.38 | 0.4585 | 32.11 | 31.78 |
| 3→0 | anchor | 72.60 | 71.1003 | -1.4997 | 71.10 | 59.45 | 71.22 | 68.72 | 57.24 | 0.5510 | 83.89 | 72.64 |
| 3→1 | anchor | 58.20 | 61.7916 | +3.5916 | 61.79 | 57.23 | 60.00 | 67.44 | 61.87 | 0.6529 | 53.77 | 48.98 |
| 3→2 | anchor | 65.60 | 69.9513 | +4.3513 | 69.95 | 66.99 | 67.93 | 76.48 | 69.52 | 0.5684 | 41.91 | 46.84 |

### NCI1 · Node Shift

Round5 won **7/12** versus H. Anchor won 10/12 and RawClosed won 6/12.

| Pair | Decision | H | Round5 | Δ H | Anchor | RawClosed | R4 | AUC | Bal. ACC | NLL | Pred + % | True + % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0→1 | raw | 74.90 | 72.8530 | -2.0470 | 76.77 | 72.85 | 76.11 | 84.15 | 72.60 | 0.5313 | 64.01 | 50.93 |
| 0→2 | raw | 64.00 | 62.0058 | -1.9942 | 68.92 | 62.01 | 68.45 | 71.88 | 63.51 | 0.6713 | 58.42 | 42.75 |
| 0→3 | raw | 63.80 | 52.6336 | -11.1664 | 64.16 | 52.63 | 63.27 | 59.95 | 56.82 | 0.8223 | 60.45 | 33.53 |
| 1→0 | anchor | 79.20 | 82.0643 | +2.8643 | 82.06 | 76.49 | 80.90 | 85.26 | 77.70 | 0.4311 | 72.23 | 73.03 |
| 1→2 | raw | 71.60 | 73.9046 | +2.3046 | 73.96 | 73.90 | 73.38 | 82.35 | 72.21 | 0.5075 | 35.11 | 42.75 |
| 1→3 | raw | 65.90 | 67.4636 | +1.5636 | 68.63 | 67.46 | 67.46 | 67.66 | 59.58 | 0.6163 | 22.92 | 33.53 |
| 2→0 | anchor | 75.70 | 76.9815 | +1.2815 | 76.98 | 75.83 | 75.58 | 80.02 | 62.54 | 0.4655 | 87.13 | 73.03 |
| 2→1 | anchor | 75.60 | 75.0925 | -0.5075 | 75.09 | 77.74 | 72.25 | 84.70 | 74.94 | 0.5088 | 58.85 | 50.93 |
| 2→3 | raw | 74.30 | 79.7862 | +5.4862 | 77.76 | 79.79 | 75.74 | 82.31 | 75.23 | 0.4743 | 27.85 | 33.53 |
| 3→0 | anchor | 73.50 | 73.1646 | -0.3354 | 73.16 | 50.59 | 72.81 | 68.31 | 54.72 | 0.5454 | 92.23 | 73.03 |
| 3→1 | anchor | 59.70 | 63.5638 | +3.8638 | 63.56 | 55.97 | 61.23 | 69.75 | 63.21 | 0.6547 | 69.21 | 50.93 |
| 3→2 | anchor | 67.70 | 68.9776 | +1.2776 | 68.98 | 70.15 | 67.19 | 77.83 | 69.06 | 0.5646 | 47.83 | 42.75 |

## Training and decision protocol

1. **Isolation.** The raw TU topology and attribute files were processed under a separate Landlock policy with all graph label files blocked. A source process could read its own private shard, blind features and the source’s existing fold identifiers. Other private graph labels, raw graph labels and previous evaluation summaries were explicitly probed for EACCES. Permission was scoped by shift, dataset and source. Node labels are graph features. No graph target labels entered preprocessing, model fitting, calibration, fusion, priors or rule selection. Both shifts use the same policy function without dataset or shift arguments.
2. **RingGINE.** A source batch contains ten separately initialized networks. The first five mask one held fold each, with masked labels zeroed and no graph-to-graph normalization. The other five use the full source. The three 128-wide GINE blocks use layer normalization, ReLU and layerwise sum divided by square root of node count. Features include node code, degree, cycle lengths 3–6 and Track A neighborhood flags. Bond codes are used when present, a uniform category otherwise. PROTEINS uses signed log-one-plus-absolute-value attributes divided by three, with no fitted target statistics. Training followed Track A’s 100 epochs, batch size up to 192, dropout 0.25 and AdamW with a cosine schedule from 0.001 to 0.00002.
3. **NormWL.** Dictionary compression preserves exact edge-colored neighborhood tuples for three refinements. The kernel sums six times the normalized binary-presence kernel, six times the square-root relative-frequency kernel and the ring/attribute kernel. The latter uses normalized ring colors, maximum flags and square-root graph means. The source Gram matrix uses a 10⁻⁷ diagonal ridge for Cholesky. Weighted logistic regression fits use independent uniform weights from 0.8 to 1.2. The feature dictionary uses unlabeled topology and the kernel reference uses the source. Held source examples enter no supervised fitting objective for their own fold. Folds use initialization seeds 5–9 and full fits use seeds 0–4. Source-only models are reused across the three targets. The neural fits ran on GPU 0 for Edge and GPU 1 for Node, with four concurrent source processes per GPU. The sparse WL kernel and logistic solver ran on CPU with single-threaded BLAS.
4. **Fusion.** Each of the five views receives an affine source OOF logistic calibration with a 0.001 squared penalty toward identity. Nonnegative weights sum to one and minimize the mean source OOF log loss plus 0.004 times the squared weight norm. Calibration and fusion use the same source OOF scores, so their training losses are optimistic. DisGNN-K0 and Structural use the sealed Round 4 matched evidence. V3pre supplies the cross-fitted bank and its five target logits. The gate is clip((6 − d√n)/2, 0, 1) from source U class-mean separation d. On fully closed transfers, let r be target median size divided by source p95. Multiply DisGNN, Structural and NormWL weights by 1 / (1 + (max(0, log₂ r) / 0.75)⁴). Distribute removed mass to V3pre and RingGINE proportionally to their fitted weights plus 0.02 each.
5. **Decision.** The primary uses the raw calibrated threshold when closed and the target median does not exceed the source median. Larger closed targets take the highest-scoring graphs up to Guard’s positive count, with stable tie resolution. No additional flip cap is applied. For open gates, the sealed Round 4 prior combines raw U, regularized Q, size trend and matched neural/structural BBSE. Its additional raw-U disagreement penalty applies only on larger targets with absolute disagreement over 0.15. A bounded dispersion adjustment, ridge-fitted residual source size slope and a fitted scalar offset make the mean posterior equal to that prior. Partial gates interpolate anchored and transported logits. The two controls differ from Round5 only at gate zero. Neither weight learning nor the prior uses a dataset or shift identifier.

## Freeze and independent checks

The prospective declaration was hashed at Sat Dec 19 10:38:27 UTC 2026. The input bank freeze preceded fusion. The final blind freeze at 2026-12-19T10:43:57.699180+00:00 covered 72 prediction bundles, 500 inputs or evidence files and 36 source or supporting files. Its SHA-256 digest is `f0e6c57dbdc3bc5430abedee6a97beb815f2433e00b7bdd008c66acec648df71`. The scoring and independent audit processes verified the manifest before reading any target labels.

Two initial source calibration fits reported line-search failures. The original attempt is retained in `initial/`. Before target scoring, the same calibration objective received a bounded SLSQP fallback and all 72 transfers were rerun under Landlock. This changed the numerical solver only. The final weight optimality checks passed.

- The audit verified 24 source/target label shards against original TU labels mapped by the selected shift indices, complete disjoint coverage, 72 source-restricted training, fusion and preflight contexts, and 480 new fits. There were 120 OOF and 120 full fits per new view. The feature and freeze processes each denied all 27 raw and private graph-label paths.
- An independent cycle enumeration, WL tuple correspondence check, raw attribute check and kernel replay verified all three datasets. The maximum difference in reconstructed NormWL logits was 5.68e-10. The largest WL gradient residual was 9.02e-04. The largest fusion simplex optimality gap was 1.12e-07.
- The audit independently reconstructed gate values, extrapolation factors, calibrations, count constraints and all primary and control decisions from saved scores. It confirmed 24 raw, 24 anchored, 6 partial and 18 fully transported directions. ACC, rank-sum AUC, balanced ACC, NLL and hard positive rates matched over 4,320 vectors through the macro level to within 4.26e-14.
- These checks test permissions, executed code, logged masks, training evidence and saved outputs. They do not independently retrain RingGINE or guarantee bitwise CUDA reproducibility. The same benchmark domains informed earlier rounds. These results are development evidence, with the anchored control requiring prospective confirmation.

| Dataset | Graphs | Nodes | 3-cycles | 4-cycles | 5-cycles | 6-cycles |
| --- | --- | --- | --- | --- | --- | --- |
| Mutagenicity | 4337 | 131488 | 295 | 27 | 1267 | 7348 |
| NCI1 | 4110 | 122747 | 186 | 145 | 3089 | 11036 |
| PROTEINS | 1113 | 43471 | 30501 | 47173 | 57675 | 104748 |

## Recommended next test

Predeclare the all-closed count anchor on a fresh confirmation split and keep the present primary as a fixed comparator. Retain a source-only lower-size holdout to measure disagreement between transported counts and raw thresholds. A separate controlled experiment should test how much the five-view loss suppresses RingGINE on the most distant targets. For PROTEINS, prioritize held-size ranking validation and calibration of the size signal. Its weak AUC and unchanged decisions across the two controls show that changing closed-gate thresholds alone cannot address its remaining gap.

## Artifacts and reproduction

All paths below are relative to `/root/autodl-tmp/v16_iter_lab/trackB_v16_iter/round5/` except the report itself, `/root/autodl-tmp/v16_iter_lab/trackB_v16_iter/ROUND5_REPORT.md`. The repository and Track A references were used read-only.

- `PRIMARY.md`, `declared.txt`, `seals/rule.sha256`, `seals/banks.json`, `seals/banks.sha256`, `seals/freeze.json` and `seals/freeze.sha256` capture the declaration and evidence hashes.
- `environment.sh`, `launch.sh`, `inputs5.py`, `prep.sh`, `chem5.py`, `train5.py` and `banks5.py` cover environment setup, isolation, feature construction, both new models and bank sealing. Inputs and model scores live in `prep/<dataset>/` and `train5/<shift>/<dataset>/<source>/bank.npz`.
- `policy5.py`, `fuse5.py`, `preflight5.py` and `freeze5.py` implement the decision, source-side checks and freeze. The saved predictions and proofs are in `fuse5/<shift>/<dataset>/<source>/<target>.npz` and the adjacent `.proof.npz` files. Logs live in `logs/`.
- `score5.py`, `audit5.py` and `checkviews5.py` produce and verify `results/fuse5/seeds.csv`, `directions.csv`, `summary.csv`, `macro.csv`, `trace.csv`, `diagnostics.csv` and `audit.json` in the same directory.
- `references5.py`, `analyze5.py`, `report5.py` and `check_report5.py` provide reference matching and report verification. Additional results are in `results/fuse5/benchmark.csv`, `changes.csv`, `comparison.csv` and `seed_macros.csv`. The scored artifact hashes are in `seals/reported.sha256`.

For read-only digest verification, run `sha256sum -c seals/freeze.sha256` and `sha256sum -c seals/reported.sha256` in this directory. To recompute the independent audit, use `source environment.sh` followed by `python audit5.py`. The original sequence used `bash prep.sh`, `bash launch.sh train5 Mutagenicity NCI1 PROTEINS`, `python banks5.py`, the same launch command for `fuse5` and `preflight5`, then `python freeze5.py | tee logs/freeze5`, `python score5.py fuse5`, `python audit5.py`, `python report5.py` and `python check_report5.py`. Preserve the frozen directory when reproducing training.
