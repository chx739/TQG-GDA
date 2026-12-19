# Edge Shift at K=0 | decision memo

**#1 Refit a source logistic head on frozen features. #2 Average four independent source classifiers (E4). #3 Add the source-fitted AnswerDirect rule correction.** Test all three together as the primary challenger. They change the readout, reduce seed variance and add structural information respectively. V13 E4Answer beat either component on all three datasets. No locked combination has yet established a win.

## Distance to DisRFM

ACC %, equal weight over 12 directions. External S/H from GraphCPF 274bd5bb docs/disrfm_baseline.md tables 22/20/18, using displayed averages. Cross-protocol point comparisons only. A = LN_GINE_JK_SumSqrt, B = LN_GINE_MeanSumSqrtMax. Local figures from mutag/nci1/proteins.json, wd1e4, bench_3x128.py seeds 0–4. These retrospective snapshots illustrate opportunity and **must not select** epoch, backbone or deployment rule.

|Data, epoch|S / H|A native → LR|B native → LR|Shortfall to S / H from higher LR|
|---|---|---|---|---|
|Mutagenicity 200|74.68 / 74.32|70.7900 → 71.7294|70.5899 → 69.9505|2.95 / 2.59|
|NCI1 200|68.99 / 69.70|57.8468 → 67.3003|65.7408 → 68.2689|0.72 / 1.43|
|PROTEINS 60|73.73 / 75.38|56.3655 → 71.3318|65.0970 → 68.3077|2.40 / 4.05|

**NCI1** is the credible S attempt and H is possible. **Mutagenicity** is unlikely for either. **PROTEINS** S is a stretch and H unlikely. As a sensitivity check, transferring V13 E4Answer minus E1 intact (+1.4580/+2.6849/+2.6758 pp M/N/P) onto those higher LR scores gives 73.19/70.95/74.01. This optimistic arithmetic assumes weak-host gains survive. On stronger V12 hosts even summing Ensemble and AnswerDirect deltas gives only +0.77/+1.33/+0.56. Neither calculation is a forecast or a selectable system.

## Seven branch audit

Figures are archived measurements, not fresh reruns. GraphCPF paths relative to experiments/GraphCPF-*, indexed by experiments/README.md. Formal means branch-reported verified scoring, including secondary controls. Exploratory maxima are ineligible for selection. Triples follow M/N/P.

|Branch and evidence|Result and exclusion|
|---|---|
|GraphCPF 274bd5bb v1–4, M|v1 C 71.09, C−B +0.01 pp. v2 C 72.75, noedge 72.9520, scale-tune 64/128 locked 73.516/72.804. v3 C 73.2953 (−0.3408 vs B), reg 73.6105. v4 73.4696. No distinct v5 report in tree or named commit found.|
|GraphCPF pool-readout, prior, backbone|U1+R2 71.9757 vs U0+R1 73.7617. Exploratory prior NS5 74.09466 (+0.33296 [0.05092,0.55082]), short of both. Fixed R5 D3−D2 W64 +1.2325/+0.1620/−0.5781 pp.|
|GraphCPF v6–9|M v6 73.35173, v7 72.56755 (−1.19416 vs C). v8 73.86927/62.48197 M/N, M below Damp by 0.07691. v9 Full−SourceOnly −0.6458/−0.2191. Exploratory v9/frozen-readout/README.md R10/R16/R2 peaks 73.07258/67.96318/63.60636, different heads.|
|GraphCPF v10–14 reports/SUMMARY.md|v10 Full−TargetOnly +0.4154/+0.0183/−0.9996. v11 strong Target−Native −0.0973/+0.0460/−0.0496 (N supplemental). v12 Full−Strong +0.0180/−0.2243/−0.5891, unified +0.0641/+1.2005/+0.0600. v13 Full−E4 +0.0590/−0.5543/+1.0688, P Single 62.4322 beats Full 61.6429. Exclude target-ranked 22-grid winners. v14 S-only 60 units planned, no formal score in HEAD.|
|cela-v3 823df4c0 docs/progress_report_20261207.md table 1|94 units, 30 scopes, ROC-AUC. K=0 raw .7165, WL .7539, fixed fusion .7513. K=20 unified .7617 uses queried labels, exclude rotation CV, intercept and query fusion. V12 WL_Fusion ACC deltas −0.5380/−0.5865/−0.6949 pp argue against importing the AUC win.|
|TSBA aec06dd3 experiments/mutagenicity/README.md|B0 69.658%, zero-request B1 70.020%, A2 69.701%. R7 edge +0.53 pp balanced accuracy, P incomplete. No comparable three-set win.|
|SCDA 140848d3 SCDA-v1/reports and mean_pool_archive ANALYSIS.md|M add B7 67.9278 below shuffled B4 67.9662. Mean B7 66.9004 below continued B1 66.9030. Drop scale adversary.|
|SEGA-ref ab085906 README|35 tracked files, reference initialization, zero comparable score tables found.|
|SEGA-fixed-2 d2926fa4 README|80 tracked files, geometry/OT implementation explicitly ships no training results.|
|TQG 9b56186f docs/results/tqg_sega_minimal_20261107|M 0→1 and 0→3, all four version/task mean extra single-step gains negative, 0→3 v1/v2 −0.00647/−0.03724 in diagnostic units. M2 zero trajectories. No macro ACC inference.|

## Where the methods can help

Direction key below uses JSON keys, with paper columns reordered by name. Each cell gives native → LR at the snapshots above. These are diagnostics only, never routing inputs.

|Direction|A|B|S / H|
|---|---|---|---|
|M3→0|60.61→64.56|57.21→55.50|71.5 / 69.2|
|M3→1|59.61→65.04|58.19→55.22|72.8 / 73.0|
|N0→3|45.40→53.35|49.95→52.36|63.9 / 64.6|
|N1→2|66.76→64.38|62.47→62.82|70.4 / 70.7|
|N3→0|30.89→70.24|70.26→75.74|71.1 / 72.6|
|P1→3|40.43→54.34|31.97→47.38|73.7 / 75.9|
|P3→0|24.10→78.35|73.81→75.40|81.3 / 83.8|

### 1. Frozen source LR

Use source RMS scaling, FP64 logistic regression C=1 with intercept as in bench_3x128.py lines 258–279. A wins 7/12, 10/12, 12/12 directions and B 3/12, 12/12, 10/12 over native (rounded rows, no seed CI available). Observed A/B gain spans in pp are M −0.64 to +0.94, N +2.53 to +9.45, P +3.21 to +14.97. Use these as conditional planning ranges only. N3→0 and P3→0 largely recover on A. B deteriorates on both M3 exits above, and A loses 2.38 on N1→2. P A LR falls to 65.7419 at epoch 200. A refit cannot recover discarded features. Neither backbone clears S alone here.

### 2. E4 probability averaging

V13 reports/SUMMARY.md, three-layer 64 GIN Mean without edge attributes, three outer seeds. E1→E4 71.0178→71.8865, 59.6702→60.5194, 59.3156→60.5742. E36 only 72.4091/60.6330/60.6235. Independent corroboration from v12/reports/{dataset}/REPORT.md Ensemble vs Strong, a different budget, +0.7786 [0.0507,1.5346], +0.6756 [0.2726,1.0918], +0.1910 [−0.6375,1.1601] pp (95%). Do not assign these intervals to E4.

Plan for roughly 0–1.3 pp over LR, with downside on P. N S is within reach alone on B. Average independent initializations within each architecture. Mixing A/B blindly risks diluting A on M3→0/1 and P1→3 and B on N3→0. Both miss N0→3 and N1→2, so averaging may preserve shared error. JSON means cannot reveal prediction disagreement.

### 3. AnswerDirect and the combined challenger

V12 dataset reports, AnswerDirect vs Strong, ACC and paired 95% delta in pp. M 72.5297, −0.0076 [−0.1127,0.1000]. N 68.6201, +0.6569 [0.5516,0.7540]. P 67.8825, +0.3690 [0.1882,0.5583]. V13 E4Answer reached 72.4758/62.3551/61.9914, beating Full on 6/12, 12/12, 8/12 directions. Versus E4 the gains were 0.5893/1.8357/1.4172. Use approximately −0.1 to +0.6 M, +0.5 to +1.8 N, 0 to +1.4 P as planning scenarios, not confidence bounds. N is the only plausible solo crossover from LR.

Follow v13/docs/EXPERIMENT_DESIGN.md and v12 §§3,5. Build 12 rule families, deduplicate and fit centered ridge weights entirely on source. Add the source-centered rule answer residual once to the averaged probability. Preserve archived fallback and threshold 0.5. Structural rules can change rankings on shared N0→3, N1→2 and P1→3 misses. Even matching H on A P1→3 recovers only 1.80 macro pp. Protect recovered P3→0 and inspect both M3 exits after sealing. No measured locked direction gains for this port. Rules can extrapolate outside [0,1], V13 N/M AUC fell 0.5237/0.2686 pp and NLL rose on all three. No target-based rescaling.

## Minimal three-GPU shootout

1. Freeze code, split hashes, seeds, normalization and output manifest before scoring. Keep the locked 3×128 LN-GINEs, batch 128, wd 1e−4. Use a common fixed 100-epoch midpoint for a new comparison, or a predeclared source-only validation schedule if already mandated. No dataset-specific retrospective milestones. Separate every source job including preprocessing. Never pool labels across domains.
2. Assign local GPUs N and M, remote P, then redistribute remaining whole source jobs by queue. Verify identical environment and index hashes. Four fresh initializations per dataset/source/architecture give 3×4×2×4 = 96 fits, each serving three targets. Cache embeddings and probabilities. JSON summaries alone cannot be ensembled. Compute rules once per source on CPU.
3. Seal native, LR, E4(LR), LR+Answer and primary E4(LR)+Answer together for both A and B. Compare single-member metrics averaged over four seeds against the ensemble of those same four. Report A and B separately with equal status, no target-selected winner. No further searches or mechanism runs.
4. Isolate target labels in a scorer until all predictions and hashes are locked. Report 12 paired direction deltas, W/T/L and macro ACC against each paper row. One quartet gives one ensemble realization. For uncertainty precommit independent repeat quartets before opening scores, resampling quartets within source jointly over its three destinations. Treat paper gaps as descriptive even then. Historical benchmark exposure prevents a fresh blind-dataset claim.
