# Edge Shift at K=0 · SOTA campaign

**Lock before scoring.** Use `idx_{dataset}_{0..3}.npy` and the same recipe on all 12 ordered pairs per dataset. Each outer seed 0–4 produces one separately initialized four-member probability ensemble (E4). For each system report $100\sum_{s\ne t}\sum_{j=0}^4\mathrm{Acc}_{stj}/60$ per dataset, direction means and signed gaps to both displayed averages. Predict 1 at $p\ge0.5$. A win requires **strictly above both** in that dataset. These are cross-protocol point comparisons.

| Dataset | DisRFM table | S / H (%) | Must exceed |
|---|---:|---:|---:|
| Mutagenicity | 22 | 74.68 / 74.32 | 74.68 |
| NCI1 | 20 | 68.99 / 69.70 | 69.70 |
| PROTEINS | 18 | 73.73 / 75.38 | 75.38 |

Isolate each labeled source $S$. An adaptation sees only its own unlabeled $T$, never another source's bank, scores, labels or choices. Keep target labels in a separate scorer until **all** split, configuration, model and prediction hashes are sealed. Historical gaps motivate design only. Report the fixed and source-selected policies side by side for each of the five systems. No retrospective winner, threshold search, ablations or timing trials.

## Part A — GraphCPF-v15-sota

### Diagnosis and common Stage A

At insertion $Q=0,\ f=f_0$. The derivative of Huber on $[|I|-|I_0|]_+$ vanishes there, as does the quadratic penalty's gradient. The hinge tolerates every existing interaction and even an equal-magnitude sign reversal. Mixed differences cancel additive first-order terms and the intercept. Trace removal also discards common variance shifts. None supplies a direction for a prior correction. The native head leaves 0.94/9.45/14.97 pp on A at the M/N/P reference snapshots. Another 140 supervised upper-layer epochs risk erasing the recovery, especially on P where A+LR fell from 71.33 at 60 to 65.74 at 200 in the backbone study. This is indirect evidence of overfitting risk.

Use **A only**, `LN_GINE_JK_SumSqrt`, to retain early signals on M3→0/1 and P1→3. The cited N0→3 deficit of 12.24 pp is B vs H. On A it is 11.25 pp. A also trails S by 6.94/7.76 pp on M3→0/1 and H by 6.32 pp on N1→2. These deficits motivate corrections beyond seed averaging.

For every training subset $R\subseteq S$ refit preprocessing on $R$. Use locked attribute encoders, zero missing edge embeddings, source z-scores for continuous inputs (SD floor $10^{-6}$). Three width-128 GINE blocks use $h_v+\sum_{u\sim v}\mathrm{ReLU}(h_u+e_{uv})$, then linear–ReLU–linear–per-node LN–ReLU. Concatenate $X_G=[\sum_v h_v^\ell/\sqrt{n_G}]_{\ell=1}^3$. Train a linear head and encoder by equal-graph CE, AdamW (LR $10^{-3}$, decay $10^{-4}$, standard betas), shuffled batches 128, no dropout or schedule. Take the last epoch, **200 if $|S|\ge500$, else 60**, fixed also for folds of that source.

Freeze in eval mode. Fix the unspecified RMS axis by using one uncentered scalar $s=\max(10^{-6},\sqrt{\mathbb E_R\|X\|^2/384})$, $x=X/s$. Replace the head by the FP64 minimizer
$$
 (w,b)=\arg\min\sum_R \mathrm{BCELogits}(y,w^\top x+b)+\tfrac12\|w\|^2 .
$$
Here $\mathrm{BCELogits}(y,z)=\log(1+e^z)-yz$, $C=1$, intercept free. This logit $m_0$ initializes Stage B. Use FP32 for neural passes, FP64 for statistics and solves. Use L-BFGS for logistic fits (gradient infinity norm $10^{-6}$, max 500 iterations). Weight graphs equally, then nodes equally within graph. Use population SD and linear quantiles unless specified. All logits of probabilities use clipping to $[10^{-6},1-10^{-6}]$.

### Stage B · one signed, margin-protected update per member and target

1. Retain V15.1 sections 3.2–3.3. Whiten $h^2$ with the top $r\le16$ source covariance eigenvalues $>10^{-6}\lambda_{\max}$, $z=\Lambda^{-1/2}U^\top(h^2-\mu_R), L=U\Lambda^{1/2}$. Let $m_G=\mathrm{mean}_v z_v,\ m_D=\mathbb E_D m_G$. Use $W_G=\mathrm{Cov}_v(z)$ (divisor $n_G$) and $B_{D,G}=(m_G-m_D)(m_G-m_D)^\top$. For each $A=W,B$ form $D_A=\mathrm{tf}(\bar A_T-\bar A_R)$, where tf subtracts trace/r times identity. Set
$$
 E_A=\|D_A\|_F^2,\quad
 \nu_A=\sum_{D=R,T}\frac{\sum_{G\in D}\|\mathrm{tf}(A_{D,G}-\bar A_D)\|_F^2}{|D|(|D|-1)},\quad
 q_A=[1-\nu_A/E_A]_+,\quad \omega=\frac{\sum q_A E_A}{\sum E_A}.
$$
Set $q_A=0$ for $E_A\le10^{-10}$. Skip probes and set $\omega=0$ if $r<2$, either domain has fewer than two graphs or $\sum q_AE_A\le10^{-10}$.

2. Draw **one fixed pair per target graph**, shared across configs, among eigenvector pairs $i<j$ of each $D_A$ with mass proportional to $q_A(\delta_i-\delta_j)^2$ for eigenvalues $\delta$. For repeated eigenvalues draw a uniform unit direction in the eigenspace. For probe directions $u,v$ use $\rho=0.5,\ d_{u,t}=\rho Luu^\top(z_t-m_T)$ and similarly for $v$. Cache
$$
 D_G=(x_3(H)-x_3(H-d_u)-x_3(H-d_v)+x_3(H-d_u-d_v))/\rho^2 .
$$
Here $H=h^2$, $x_3$ is the last 128 entries after rerunning block 3 and pooling with fixed $s$. Earlier JK blocks cancel. No extra pair weighting.

3. Soften size extrapolation outside source support. With $l=\log\sqrt n$ and $Q_p$ its source quantiles, set $g=\exp[-a\,\mathrm{clip}(l-\mathrm{clip}(l,Q_{.1},Q_{.9}),-\log2,\log2)]$. Define $c=(g-1)w^\top x,\ \psi=g x_3,\ F=gD_G,\ I=F^\top w_3$. Use $u$ from here on for a readout increment initialized to zero. Replace the trainable quadratic module and 140 epochs by one 128-dimensional ridge solve
$$
 \min_u\ \tfrac12\mathbb E_R(c+\psi^\top u)^2+0.025\|u\|^2+
 \frac{\omega}{2(0.01+\mathbb E_T I^2)}\mathbb E_T(F^\top u+\gamma I)^2 .
$$
The first term protects source logits. Before output clipping, the last targets signed response $(1-\gamma)I$. Its initial gradient dotted with $w_3$ is positive when $\omega\gamma\mathbb E_T I^2>0$. Solve by Cholesky with $k=\omega/(0.01+\mathbb E_T I^2)$,
$$
 u=-(\mathbb E_R\psi\psi^\top+0.05\,\mathrm{Id}+k\mathbb E_T FF^\top)^{-1}
 (\mathbb E_R\psi c+k\gamma\mathbb E_T FI).
$$
Omit target terms when probes are skipped. Output $m=m_0+\mathrm{clip}(c+\psi^\top u,-1.25,1.25)$. Average $\sigma(m)$ across the four members, take logit, then apply **Part B's matched OOF calibration and prior shift once**. Size shrinkage addresses first-order error. The intercept handles possible prior shifts on P1→3 (−21.56 pp vs H), N0→3 and M3→0/1. Neither can restore a collapsed ranking.

**Six ordered triples $(a,\gamma,\alpha)$**, with prior damping $\alpha$. Default **(.50,.40,.55)**, then (.25,.25,.35), (.75,.40,.55), (.50,.65,.55), (.50,.40,.85), (.75,.55,.85). Use the common selector below.

## Part B — Three upgraded methods and the stacked challenger

### One source-isolated bank for both tracks

For each dataset and source cache four models per fit, their $h^2,X$, fitted LR, probabilities, rule inputs and graph moments. Reuse a source model for every destination, with separate target statistics. Key every random stream by the first 32 bits of SHA-256 of the UTF-8 `dataset/source/role/index/member/operation` string (decimal indices from 0, include target in probe operation only). Set member=0 for all split seeds. Set index=0 for the global OOF partition. Use operation names train, split, headcv and probe-{target} (use the proxy index for a proxy target). Use shuffled StratifiedKFold for both CV levels and StratifiedShuffleSplit for proxy calibration.

| Role | Fits per source | Use |
|---|---:|---|
| proxy | 2 × 4 | Two source-only selection problems below. Run grids here first. |
| oof | 5 × 4 | Stratified shuffled fivefold split of $S$. In fold $j$, train everything on $R=S\setminus V_j$, predict held-out $V_j$. |
| final | 5 × 4 | Train on $R=S$ with five disjoint quartets. Never pool the five predictions into E20. |

For each retained config replay its **whole** branch inside each OOF fit, including preprocessing, rule thresholds, LR and adaptation using the same unlabeled destination $T$. Predict $V_j$ with that fitted map. Concatenate raw held-out E4 logits into one calibration vector shared across the five final seeds. Each final quartet uses its own target predictions. Never estimate confusion from a full-source encoder's training features.

For residual **training only**, obtain member offsets $l_k^o$ on $R$ by four stratified folds refitting just RMS and LR on the complementary part of $R$ with its encoder frozen. At inference $l_k$ uses the whole $R$ LR. Write $E(l)=\mathrm{logit}[\tfrac14\sum_{k=1}^4\sigma(l_k)]$. Use superscript $o$ for the analogous training computation. The rule and operator definitions below specify self-contained ports because the supplied summaries omit the original feature dictionaries and operator equations.

### Top 1 · E4(LR) + AnswerDirect in logit space

On each simple undirected graph without loops compute 12 node signals
$$
 (d,\ \mathrm{mean}_{N}d,\ |N_2|,\ |N_3|,\ t,\ t/\tbinom d2,\ \mathrm{core},\
 1_{\rm on\ cycle},\ 1_{\rm articulation},\ \#\mathrm{incident\ bridges},\ h,\ \mathrm{mean}_{N}h).
$$
Here $d$ is degree, $N=N_1$, $N_j$ the shortest-distance shell, $t$ incident triangles, core the core number and $h$ the fraction of neighbors matching the input categorical node type. Missing types, empty reductions and zero denominators give zero. For each signal take graph mean, population SD, max and fraction nonzero. These frequency and depth views avoid raw motif counts growing with graph size. Threshold each summary by `>` its linearly interpolated $R$ deciles 1–9. Drop constant and duplicate source bit columns in listed order, keeping the first. Center each bit by source prevalence $p$, divide by $\max(0.15,\sqrt{p(1-p)})\sqrt{J}$ for $J$ kept bits. Call this row $A$. Empty dictionary gives zero correction.

Start at $z_0=E(l)$. On $R$, with $p_i=\sigma(z_{0i}^o)$, take one regularized logistic Newton step
$$
 H=\mathrm{diag}(p_i(1-p_i)),\quad
 \theta=(A^\top HA+|R|\lambda I)^{-1}A^\top(y-p),\qquad
 z_1=z_0+\beta\,\mathrm{clip}(A\theta,-1,1).
$$
Apply once after averaging. Source-calibrate $z_1$ below without prior shift. The bounded residual avoids invalid probabilities. Source NLL and AUC guard against overconfident or rank-damaging blends.

### Top 2 · calibrated, regularized soft BBSE

Top 2 starts at $z_0$. Use the same procedure on **each branch's own** raw OOF and deployment logits. Let $C$ denote the calibration pool (all OOF source rows in deployment). Fit
$$
 (a_c,b_c)=\arg\min_{0.1\le a_c\le3,\ b_c\in\mathbb R}
 \mathbb E_C\mathrm{BCELogits}(y,a_c z+b_c)+0.005(a_c-1)^2 .
$$
Use L-BFGS-B. Set $l'=a_c z+b_c,\ p=\sigma(l'),\ \pi=\mathbb E_C y,\ c_j=\mathbb E_{C:y=j}p,\ d=c_1-c_0$. The soft confusion columns are $(1-c_j,c_j)^\top$. For branches with prior correction let $t=\mathbb E_Tp$, and $s^2$ be sample variance of $p$. Compute
$$
 v=\frac{s_T^2}{|T|}+\sum_{j=0}^1\pi_j^2\frac{s^2_{C:j}}{|C_j|},\quad
 \pi_1=\pi,\quad\pi_0=1-\pi,\quad
 L=d^2+v/0.20^2+0.02^2,\qquad
 \hat\pi=\mathrm{clip}\left(\pi+\frac{d(t-\mathbb E_C p)}{L},.02,.98\right).
$$
This is binary moment inversion with ridge toward the source prior. For $d>0$ set
$$
 \Delta=\alpha\,\frac{d}{\sqrt L}
 \frac{0.03+2\sqrt v}{0.03+2\sqrt v+\mathrm{dist}(t,[c_0,c_1])}
 \mathrm{clip}\big(\mathrm{logit}(\hat\pi)-\mathrm{logit}(\pi),-\log5,\log5\big).
$$
Return $\sigma(l'+\Delta)$. Use $\Delta=0$ for Top 1/3, nonpositive separation or fewer than two rows in either calibration class or target. Single-class calibration uses identity and zero shift. Weak separation and target means outside the feasible mixture interval reduce the shift, protecting M3→0 against overshoot. Conditional shift can still mimic prior shift.

### Top 3 · within-graph cross-covariance and operator difference

Per member use Part A's source-whitened $z_v$ and neighbor mean $p_v=\mathrm{mean}_{u\sim v}z_u$ (zero for isolates). With graph-centered row matrices $Z,P$, form $W_G=Z^\top Z/n,\ C_G=Z^\top P/n$. Average each matrix over graphs to get $W_R,C_R,W_T,C_T$. Set $W_M=(W_R+W_T)/2,\ C_M=(C_R+C_T)/2$. Set
$$
 \tau=\max\{10^{-5},\,\eta\,\mathrm{tr}(W_R)/r,\,
 \max(\lambda_{\max}(W_R),\lambda_{\max}(W_M))/99\},\qquad
 \Theta_D=(W_D+\tau I)^{-1}C_D,\quad D=R,M .
$$
The shared ridge bounds both condition numbers by 100. Compute $f_G=\mathrm{diag}(C_G)$, $b_G=\mathrm{diag}[W_G(\Theta_M-\Theta_R)]$. Subtract the respective $R$ means. Divide $f_j$ by $s_j=\max(.05,\mathrm{SD}_R f_j)$ and $b_j$ by $\max(s_j,\mathrm{SD}_R b_j)$ so tiny differences stay small. Concatenate and divide by $\sqrt{2r}$ to get $d_G$. Skip the correction for $r<2$. Fit per member with no added intercept, using that member’s $d_G$ throughout
$$
 u_k=\arg\min_u\sum_R\mathrm{BCELogits}(y,l_k^o+d_G^\top u)+\tfrac12\|u\|^2,\quad
 z_3=E\big((l_k+\xi\,\mathrm{clip}(d_G^\top u_k,-1,1))_{k=1}^4\big).
$$
Calibrate $z_3$ without prior shift. This targets local structure on M3→0/1 where graph-level scale correction alone can miss changes in neighbor dependence.

### Stacked challenger · operator → orthogonalized answers → prior

Compute $z_3$ first. For training compute $z_3^o$ using the fitted $u_k$ and offsets $l_k^o$. In the Top 1 equations replace the base by $z_3$, recompute $p,H$ from $z_3^o$, and remove overlapping score directions before ridge fitting. With $B=[1,z_0,z_3-z_0]$, fit
$$
 J_*=(H^{1/2}B^o)^+H^{1/2}A_R,\qquad A_\perp=A-BJ_* .
$$
Use SVD pseudoinverse with relative cutoff $10^{-6}$, $B^o$ on training rows and deployment $B$ elsewhere. This makes the training features orthogonal to the retained score directions under $H$. Refit $\theta$ on $A_\perp$, add the bounded answer once to $z_3$, then fit the matched Top 2 calibration and apply **one** prior shift. No intermediate calibration.

| Row | Answer $\lambda$ | Blend $\beta$ | Ridge $\eta$ | Operator $\xi$ | Prior $\alpha$ |
|---|---:|---:|---:|---:|---:|
| **0 fixed** | .010 | .75 | .10 | .75 | .55 |
| 1 | .030 | .50 | .30 | .50 | .35 |
| 2 | .003 | 1 | .10 | .75 | .55 |
| 3 | .010 | .75 | .03 | 1 | .55 |
| 4 | .010 | .75 | .10 | .75 | .85 |
| 5 | .003 | .75 | .03 | .75 | .85 |

Use these six rows jointly for the stack. Project onto just $(\lambda,\beta)$, $\alpha$, or $(\eta,\xi)$ for Top 1, 2 or 3 respectively, dropping duplicates in order. No Cartesian products.

### Common source-only selector and compute budget

Before loading the real destination, sort $S$ by simple undirected edge density $2|E|/[n(n-1)]$ (zero for $n=1$), breaking ties by original graph ID. Run two proxy problems. Hold out the bottom, then the top $\lfloor|S|/5\rfloor$ as $V$. In each problem use a seeded stratified 75/25 split of the remainder into $R,C$. Train on $R$, adapt to unlabeled $V$, predict $C,V$ under that same map, calibrate on $C$, and use $V$ as the query pool for BBSE where specified. Only the selector sees $y_V$, after predictions. Both proxies use source data exclusively. Within a proxy, substitute $V$ for $T$ everywhere and use the single held-out $C$ in place of the OOF pool.

For each system independently average accuracy, binary NLL and ROC-AUC equally over tails. Disqualify rows whose NLL exceeds the default by more than .01 or whose AUC falls by more than .005. Pick highest eligible accuracy, then lower NLL, then earlier row. Retain default unless accuracy improves by at least .002 (fraction). Fall back to default if a tail lacks a class or any proxy split cannot be stratified. Freeze **one row per system per source** for all three destinations and five seeds. Only that row and the fixed default go through the real OOF and final fits. Save both prediction sets even for identical rows. Never use another domain's proxy results for selection.

**Budget.** $3\times4\times4\times(2+5+5)=576$ Stage A fits total, including 240 final, 240 OOF and 96 proxy fits. Cache once per fit, stream source jobs and release node tensors after caching probe differences and moments. Run M and N on the two local cards, P on the third, then balance independent fit jobs across free cards. Cache structural summaries once per graph. Use one BLAS thread per CPU process and overlap solves with GPU work. Batch the three additional block-3 passes together. Grids reuse all neural passes. Seal $5\times2\times3\times12\times5=1{,}800$ system/policy/dataset/direction/seed prediction vectors. Linear scaling of the README's 96-fit estimate gives 18–48 minutes for the bank, leaving headroom for CPU fits and I/O within a planned 1–2 hours on three RTX 4080 SUPER cards. This is a planning estimate only.
