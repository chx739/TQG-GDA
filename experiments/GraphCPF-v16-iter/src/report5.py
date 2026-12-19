from analyze5 import *
rows,summary,refs,audit=read_results()
report=[]
def say(s):report.append(s.strip()+'\n')
def f4(x):return f'{x:.4f}'
def diff(x):return f'{x:+.4f}'
def fmt(v):return f'{v:.2f}' if isinstance(v,(float,np.floating)) else str(v)
def table(head,values):
    def line(items):return '| '+' | '.join(map(fmt,items))+' |'
    say('\n'.join([line(head),line(['---']*len(head))]+[line(r) for r in values]))
def names(m):return {P:'**Round5 · primary**',A:'R5_AnchorClosed',R:'R5_RawClosed','Round3_NewMean':'Round 3 NewMean'}.get(m,m)
def wins(rs,m):return sum(r[m+'_ACC']>r['H'] for r in rs)
say('# Track B · Round 5 | Five-view graph transfer')
say("""**Round5, the sole predeclared primary, missed DisRFM-H on both shifts.** Its 73.1055% Edge and 73.4784% Node scores were 0.0278 and 0.1549 percentage points below the references. It exceeded E and S on both shifts and H on Mutagenicity and NCI1 individually. PROTEINS averaged 74.5543% Edge and 74.2793% Node, still 0.8257 and 1.4007 points below H.

**The prespecified R5_AnchorClosed control exceeded H on both shifts**, reaching 73.6818% Edge (+0.5484) and 74.1643% Node (+0.5310). Even its lowest of five seed macros exceeded the H point references. It uses the same learned ranking with Guard’s positive count on every closed transfer. It remains a diagnostic control. The primary was fixed before training and has not been replaced.

The main loss came from using raw thresholds for transfers to smaller graphs. On NCI1 0→3 the five-view score predicted about 60% positive on both shifts against 32–34% actual prevalence. The anchor changed accuracy from 51.06% to 63.58% on Edge and from 52.63% to 64.16% on Node. The two policies produce identical probabilities on the 24 larger closed transfers and all 24 partial or fully open transfers.""")
say('## Unified results')
say("""All scores use five seed-level evaluations per direction, 12 equally weighted ordered transfers per dataset and three equally weighted datasets. ACC, AUC and balanced accuracy are percentages. NLL uses natural logarithms. Deltas are percentage points. Seed SD is the sample standard deviation of the five seed macros. Reported E, S and H values come from tables 17–22 of `/root/autodl-tmp/TQG-GDA/docs/disrfm_baseline.md`. Reference macros average the three printed two-decimal dataset means. Wins compare the unrounded five-seed mean against the printed one-decimal direction mean, with ties excluded. These are point comparisons, with no paired significance claim.""")
for sh in shifts:
    say('### '+sh+' Shift')
    data=[]
    for m in [P,A,R,'Round4','Round3_NewMean','Guard','V16','V3','RingGINE','NormWL','Raw5','V3pre']:
        r=summary[sh,m]
        data.append([names(m),*[f4(r[d]) for d in datasets+['macro']],diff(r['delta_H']),r['AUC'],r['Balanced'],f4(r['NLL']),f4(r['sd']),str(r['wins'])+'/36'])
    for k in 'ESH':
        v=[refs[sh,d,k] for d in datasets]
        data.append(['DisRFM-'+k,*v,f4(np.mean(v)),diff(np.mean(v)-np.mean([refs[sh,d,'H'] for d in datasets])),*['—']*5])
    table(['Method',*datasets,'Macro ACC','Δ H','AUC','Bal. ACC','NLL','Seed SD','H wins'],data)
    p=summary[sh,P];a=summary[sh,A];old=summary[sh,'Round4']
    say(f"Round5 moved accuracy by {diff(p['macro']-old['macro'])} and AUC by {diff(p['AUC']-old['AUC'])} points versus Round4. Its macro gaps to E, S and H were {diff(p['delta_E'])}, {diff(p['delta_S'])} and {diff(p['delta_H'])}. The primary seed macros ranged from {f4(p['minimum'])} to {f4(p['maximum'])}. The anchored control ranged from {f4(a['minimum'])} to {f4(a['maximum'])}.")
say("""RingGINE and NormWL denote the individual OOF-calibrated logits thresholded at zero, without a transfer-specific decision layer. Raw5 is the unadjusted five-view decision threshold after fusion and size shrinkage on every transfer. R5_RawClosed uses it only on closed gates. All open and partial gates use the same transport policy in the primary and both required controls. None of the component rows is an alternative primary.""")
say('## Direction wins against DisRFM-H')
data=[]
for sh in shifts:
    for ds in datasets:
        rs=group(rows,sh,ds)
        data.append([sh,ds,refs[sh,ds,'H'],*[v for m in [P,A,R] for v in [f4(avg(rs,m+'_ACC')),diff(avg(rs,m+'_ACC')-refs[sh,ds,'H']),str(wins(rs,m))+'/12']]])
table(['Shift','Dataset','H','Round5','Δ H','Wins','Anchor','Δ H','Wins','RawClosed','Δ H','Wins'],data)
say('## Why the threshold mattered')
say("""Only 12 transfers per shift separate Round5 and R5_AnchorClosed. The table measures their differences on this subset. A positive delta favors the fully anchored control. Corrections and newly introduced errors use all prediction changes on the same graphs, averaged equally over seeds and directions. Positive-rate MAE uses the absolute error against target prevalence revealed during evaluation.""")
data=[]
changes=read('changes.csv')
for sh in shifts:
    for ds in datasets[:2]:
        rs=[r for r in group(rows,sh,ds) if r['policy']=='raw']
        keys=set(map(key,rs))
        cs=[r for r in changes if key(r) in keys and r['before']==P and r['after']==A]
        assert len(cs)==len(rs)==6
        data.append([sh,ds,avg(rs,P+'_ACC'),avg(rs,A+'_ACC'),avg(rs,P+'To'+A),
                     avg(rs,P+'_rate_error'),avg(rs,A+'_rate_error'),*[np.mean([float(c[k]) for c in cs]) for k in ['flips','corrected','damaged']]])
table(['Shift','Dataset','Round5','Anchor','Δ ACC','Raw rate MAE','Anchor rate MAE','Flipped %','Fixed %','Harmed %'],data)
say("""- **NCI1** accounted for 1.3384 of the 1.7288 summed dataset points gained by anchoring Edge, and 1.7964 of 2.0577 on Node. On 0→2, anchoring also gained 4.07 and 6.91 points. Improvements were uneven. Edge 1→2 lost 2.03 points and Node 2→3 lost 2.02. The anchored control changed macro balanced accuracy by −0.1153 Edge and +0.0493 Node. Rank AUC was effectively unchanged. A raw logit threshold learned from source folds did not reliably transport across sizes.
- **Mutagenicity** showed strong stand-alone RingGINE accuracy of 76.1318% Edge and 76.0887% Node. On Edge 3→0 the new fused ranking reached 68.49% versus Guard’s 64.13%, while RingGINE reached 73.75%. The source-loss fit often favored NormWL, so adding the stronger view did not recover its full target gain. The closed-gate count constraint also limits possible corrections.
- **PROTEINS** used only mean transport or the partial gate. Anchoring all closed cases cannot change its results. On 1→3 the primary reached 77.06% Edge and 73.26% Node, but AUC was only 63.79% and 58.46%. Hard positive rates of 96.77% and 89.18% indicate dependence on prevalence. Improving this ranking remains more important than further threshold changes.
- **Reference fidelity** is limited by the missing Track A `data.py` helper. This run reproduced the supplied kernel construction and implemented the missing finite-map logistic solver with unit L2 penalty and a free intercept. The stand-alone source-calibrated NormWL did not reproduce the quoted NCI1 accuracies. Its 74.54% and 75.99% AUC show that it still contributed useful ranking information. Track A’s external numbers are context only.""")
say('### Mean fusion weights after shrinkage')
table(['Shift','Dataset','V3pre','DisGNN-K0','Structural','RingGINE','NormWL'],[[sh,ds,*[100*avg(group(rows,sh,ds),'w'+c) for c in 'vnsrw']] for sh in shifts for ds in datasets])
say('## All 72 directions')
say("""Each table contains twelve directed transfers. Round5 is primary. Anchor and RawClosed are the two prespecified decision controls. The decision column identifies the primary component used. Partial means the smooth gate combines anchored and mean-matched logits. The detailed CSV includes each direction’s E, S and H references, every view weight before and after shrinkage, estimated prior and post-freeze truth.""")
for ds in ['PROTEINS','Mutagenicity','NCI1']:
    for sh in shifts:
        rs=group(rows,sh,ds)
        say(f"### {ds} · {sh} Shift")
        say(f"Round5 won **{wins(rs,P)}/12** versus H. Anchor won {wins(rs,A)}/12 and RawClosed won {wins(rs,R)}/12.")
        data=[]
        for r in rs:
            data.append([pair(r),r['policy'],r['H'],f4(r[P+'_ACC']),diff(r[P+'_gap']),r[A+'_ACC'],r[R+'_ACC'],
                         r['Round4_ACC'],r[P+'_AUC'],r[P+'_Balanced'],f4(r[P+'_NLL']),r[P+'_positive'],100*r['truth']])
        table(['Pair','Decision','H','Round5','Δ H','Anchor','RawClosed','R4','AUC','Bal. ACC','NLL','Pred + %','True + %'],data)
say('## Training and decision protocol')
say("""1. **Isolation.** The raw TU topology and attribute files were processed under a separate Landlock policy with all graph label files blocked. A source process could read its own private shard, blind features and the source’s existing fold identifiers. Other private graph labels, raw graph labels and previous evaluation summaries were explicitly probed for EACCES. Permission was scoped by shift, dataset and source. Node labels are graph features. No graph target labels entered preprocessing, model fitting, calibration, fusion, priors or rule selection. Both shifts use the same policy function without dataset or shift arguments.
2. **RingGINE.** A source batch contains ten separately initialized networks. The first five mask one held fold each, with masked labels zeroed and no graph-to-graph normalization. The other five use the full source. The three 128-wide GINE blocks use layer normalization, ReLU and layerwise sum divided by square root of node count. Features include node code, degree, cycle lengths 3–6 and Track A neighborhood flags. Bond codes are used when present, a uniform category otherwise. PROTEINS uses signed log-one-plus-absolute-value attributes divided by three, with no fitted target statistics. Training followed Track A’s 100 epochs, batch size up to 192, dropout 0.25 and AdamW with a cosine schedule from 0.001 to 0.00002.
3. **NormWL.** Dictionary compression preserves exact edge-colored neighborhood tuples for three refinements. The kernel sums six times the normalized binary-presence kernel, six times the square-root relative-frequency kernel and the ring/attribute kernel. The latter uses normalized ring colors, maximum flags and square-root graph means. The source Gram matrix uses a 10⁻⁷ diagonal ridge for Cholesky. Weighted logistic regression fits use independent uniform weights from 0.8 to 1.2. The feature dictionary uses unlabeled topology and the kernel reference uses the source. Held source examples enter no supervised fitting objective for their own fold. Folds use initialization seeds 5–9 and full fits use seeds 0–4. Source-only models are reused across the three targets. The neural fits ran on GPU 0 for Edge and GPU 1 for Node, with four concurrent source processes per GPU. The sparse WL kernel and logistic solver ran on CPU with single-threaded BLAS.
4. **Fusion.** Each of the five views receives an affine source OOF logistic calibration with a 0.001 squared penalty toward identity. Nonnegative weights sum to one and minimize the mean source OOF log loss plus 0.004 times the squared weight norm. Calibration and fusion use the same source OOF scores, so their training losses are optimistic. DisGNN-K0 and Structural use the sealed Round 4 matched evidence. V3pre supplies the cross-fitted bank and its five target logits. The gate is clip((6 − d√n)/2, 0, 1) from source U class-mean separation d. On fully closed transfers, let r be target median size divided by source p95. Multiply DisGNN, Structural and NormWL weights by 1 / (1 + (max(0, log₂ r) / 0.75)⁴). Distribute removed mass to V3pre and RingGINE proportionally to their fitted weights plus 0.02 each.
5. **Decision.** The primary uses the raw calibrated threshold when closed and the target median does not exceed the source median. Larger closed targets take the highest-scoring graphs up to Guard’s positive count, with stable tie resolution. No additional flip cap is applied. For open gates, the sealed Round 4 prior combines raw U, regularized Q, size trend and matched neural/structural BBSE. Its additional raw-U disagreement penalty applies only on larger targets with absolute disagreement over 0.15. A bounded dispersion adjustment, ridge-fitted residual source size slope and a fitted scalar offset make the mean posterior equal to that prior. Partial gates interpolate anchored and transported logits. The two controls differ from Round5 only at gate zero. Neither weight learning nor the prior uses a dataset or shift identifier.""")
say('## Freeze and independent checks')
rec=json.loads((T/'seals/freeze.json').read_bytes())
say(f"""The prospective declaration was hashed at {(T/'declared.txt').read_text().splitlines()[0]}. The input bank freeze preceded fusion. The final blind freeze at {rec['time']} covered {len(rec['vectors'])} prediction bundles, {len(rec['inputs'])} inputs or evidence files and {len(rec['code'])} source or supporting files. Its SHA-256 digest is `{(T/'seals/freeze.sha256').read_text().split()[0]}`. The scoring and independent audit processes verified the manifest before reading any target labels.

Two initial source calibration fits reported line-search failures. The original attempt is retained in `initial/`. Before target scoring, the same calibration objective received a bounded SLSQP fallback and all 72 transfers were rerun under Landlock. This changed the numerical solver only. The final weight optimality checks passed.

- The audit verified {audit['shards']} source/target label shards against original TU labels mapped by the selected shift indices, complete disjoint coverage, {audit['contexts']} source-restricted training, fusion and preflight contexts, and {audit['fits']} new fits. There were 120 OOF and 120 full fits per new view. The feature and freeze processes each denied all 27 raw and private graph-label paths.
- An independent cycle enumeration, WL tuple correspondence check, raw attribute check and kernel replay verified all three datasets. The maximum difference in reconstructed NormWL logits was {audit['max_WL_prediction_error']:.2e}. The largest WL gradient residual was {audit['max_WL_gradient']:.2e}. The largest fusion simplex optimality gap was {audit['max_kkt_gap']:.2e}.
- The audit independently reconstructed gate values, extrapolation factors, calibrations, count constraints and all primary and control decisions from saved scores. It confirmed {audit['branches']['raw']} raw, {audit['branches']['anchored']} anchored, {audit['branches']['partial']} partial and {audit['branches']['open']} fully transported directions. ACC, rank-sum AUC, balanced ACC, NLL and hard positive rates matched over {audit['vectors']:,} vectors through the macro level to within {audit['max_metric_error']:.2e}.
- These checks test permissions, executed code, logged masks, training evidence and saved outputs. They do not independently retrain RingGINE or guarantee bitwise CUDA reproducibility. The same benchmark domains informed earlier rounds. These results are development evidence, with the anchored control requiring prospective confirmation.""")
table(['Dataset','Graphs','Nodes','3-cycles','4-cycles','5-cycles','6-cycles'],[[ds,m['graphs'],m['nodes'],*m['rings']] for ds in datasets for m in [json.loads((T/f'prep/{ds}/meta.json').read_bytes())]])
say('## Recommended next test')
say("""Predeclare the all-closed count anchor on a fresh confirmation split and keep the present primary as a fixed comparator. Retain a source-only lower-size holdout to measure disagreement between transported counts and raw thresholds. A separate controlled experiment should test how much the five-view loss suppresses RingGINE on the most distant targets. For PROTEINS, prioritize held-size ranking validation and calibration of the size signal. Its weak AUC and unchanged decisions across the two controls show that changing closed-gate thresholds alone cannot address its remaining gap.""")
say('## Artifacts and reproduction')
say(f"""All paths below are relative to `{T}/` except the report itself, `{B}/ROUND5_REPORT.md`. The repository and Track A references were used read-only.

- `PRIMARY.md`, `declared.txt`, `seals/rule.sha256`, `seals/banks.json`, `seals/banks.sha256`, `seals/freeze.json` and `seals/freeze.sha256` capture the declaration and evidence hashes.
- `environment.sh`, `launch.sh`, `inputs5.py`, `prep.sh`, `chem5.py`, `train5.py` and `banks5.py` cover environment setup, isolation, feature construction, both new models and bank sealing. Inputs and model scores live in `prep/<dataset>/` and `train5/<shift>/<dataset>/<source>/bank.npz`.
- `policy5.py`, `fuse5.py`, `preflight5.py` and `freeze5.py` implement the decision, source-side checks and freeze. The saved predictions and proofs are in `fuse5/<shift>/<dataset>/<source>/<target>.npz` and the adjacent `.proof.npz` files. Logs live in `logs/`.
- `score5.py`, `audit5.py` and `checkviews5.py` produce and verify `results/fuse5/seeds.csv`, `directions.csv`, `summary.csv`, `macro.csv`, `trace.csv`, `diagnostics.csv` and `audit.json` in the same directory.
- `references5.py`, `analyze5.py`, `report5.py` and `check_report5.py` provide reference matching and report verification. Additional results are in `results/fuse5/benchmark.csv`, `changes.csv`, `comparison.csv` and `seed_macros.csv`. The scored artifact hashes are in `seals/reported.sha256`.

For read-only digest verification, run `sha256sum -c seals/freeze.sha256` and `sha256sum -c seals/reported.sha256` in this directory. To recompute the independent audit, use `source environment.sh` followed by `python audit5.py`. The original sequence used `bash prep.sh`, `bash launch.sh train5 Mutagenicity NCI1 PROTEINS`, `python banks5.py`, the same launch command for `fuse5` and `preflight5`, then `python freeze5.py | tee logs/freeze5`, `python score5.py fuse5`, `python audit5.py`, `python report5.py` and `python check_report5.py`. Preserve the frozen directory when reproducing training.""")
(B/'ROUND5_REPORT.md').write_text('\n'.join(report))
