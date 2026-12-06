"""Fold-local proxy bridges with exact deployment coordinates and source audits."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2
from sklearn.model_selection import StratifiedKFold

from s10_linear import Axes
from s10_stats import independent_pairs, size_groups


@dataclass(frozen=True)
class Proxy:
    w: Axes
    q: Axes
    wl_edges: np.ndarray
    q_edge: float

    @classmethod
    def fit(cls, w, wl, q, dim):
        axis = Axes.fit(q, 1)
        return cls(Axes.fit(w, dim), axis, np.quantile(wl,[.25,.5,.75]), float(np.median(axis(q)[:,0])))

    def transform(self, w, wl, q):
        x = self.w(w)
        z = 2*np.searchsorted(self.wl_edges, wl, side='right') + (self.q(q)[:,0]>=self.q_edge)
        # Joint cells avoid the redundancy of collinear marginal indicator sets.
        return np.column_stack((np.ones(len(w)),x)),np.eye(8)[z]


def invroot(x):
    val, vec = np.linalg.eigh(x)
    inv = np.divide(1.,np.sqrt(np.maximum(val,0.)),where=val>1e-10,out=np.zeros_like(val))
    return (vec*inv)@vec.T


def moment(w,z,y,ridge):
    n = len(w)
    m,t = z.T@w/n,z.T@y/n
    wz,ww = invroot(z.T@z/n),invroot(w.T@w/n)
    ms,ts = wz@m@ww,wz@t
    gram,right = ms.T@ms,ms.T@ts
    eta = (np.linalg.solve(gram+ridge*np.eye(len(gram)),right) if ridge
           else np.linalg.lstsq(ms,ts,rcond=None)[0])
    return ww@eta,m


def projection(x, w, ridge, coef):
    cov,cross = x.T@x/len(x),x.T@w/len(x)
    return np.linalg.solve(cov+ridge*np.eye(x.shape[1]),cross@coef),cov,cross


def proxy_args(row):
    return row.counts/row.sizes[:,None], row.wl, row.q90


def subset(args, ix):
    return tuple(x[ix] for x in args)


def strength(w,z,rng,replicates):
    wc,zc = w[:,1:]-w[:,1:].mean(0),z-z.mean(0)
    cov = wc.T@wc/len(w)
    wi = invroot(cov)
    ww,zz = wc@wi,zc@invroot(zc.T@zc/len(w))
    observed=zz.T@ww/len(w)
    _,sv,vk = np.linalg.svd(observed,full_matrices=False)
    null = np.array([np.linalg.svd(zz.T@ww[rng.permutation(len(w))]/len(w),compute_uv=False)
                     for _ in range(replicates)])
    cut = np.quantile(null,.95,axis=0)
    # Weyl's inequality gives a simultaneous conservative lower bound on
    # singular values from the bootstrap operator-norm sampling error. The
    # complete-independence permutation is a separate descriptive benchmark.
    sampling_error=[]
    for _ in range(replicates):
        ix=rng.integers(len(w),size=len(w))
        boot=zz[ix].T@ww[ix]/len(w)
        sampling_error.append(np.linalg.norm(boot-observed,ord=2))
    error_cut=float(np.quantile(sampling_error,.95))
    lower=np.maximum(sv-error_cut,0.)
    eig,basis = np.linalg.eigh(cov)
    candidates = np.column_stack((wi@vk[lower==0].T,basis[:,eig<=1e-10]))
    u,g,_ = np.linalg.svd(candidates,full_matrices=False)
    weak = np.vstack((np.zeros((1,np.count_nonzero(g>1e-10))),u[:,g>1e-10]))
    return sv,cut,null,lower,error_cut,weak


def independent_j(w,z,y,coef,eligible):
    """Independent C residual diagnostic and two-step efficient GMM J test."""
    n = len(y)
    m = z.T@w/n
    t = z.T@y/n
    wh = invroot(z.T@z/n)
    jac = wh@m
    projector = np.eye(z.shape[1])-jac@np.linalg.pinv(jac)
    mean = projector@wh@(t-m@coef)
    mean[np.abs(mean)<1e-12] = 0.
    z_rank,mrank,pw = int(np.linalg.matrix_rank(z)),int(np.linalg.matrix_rank(jac)),w.shape[1]
    result=dict(orthogonal_residual=mean,j=None,df=None,p=None,z_rank=z_rank,moment_rank=mrank)
    if not eligible or mrank!=pw or z_rank<=pw:
        return result
    # The fixed-ridge deployment coefficient is not a consistent nuisance for
    # the J covariance. Fit both GMM stages on the independent source C rows.
    consistent=np.linalg.lstsq(jac,wh@t,rcond=None)[0]
    cov=np.cov(z*(y-w@consistent)[:,None],rowvar=False)
    omega=invroot(cov)
    weighted=omega@m
    if np.linalg.matrix_rank(omega)!=z_rank or np.linalg.matrix_rank(weighted)!=pw:
        return result
    efficient=np.linalg.lstsq(weighted,omega@t,rcond=None)[0]
    residual=omega@(t-m@efficient)
    stat,df=float(n*(residual@residual)),z_rank-pw
    return dict(result,j=stat,df=df,p=float(chi2.sf(stat,df)))


def fit(roles,y,y_cal,half,cfg,rng,limit):
    s,c,a,h = roles
    args = [proxy_args(row) for row in roles]
    primary,sensitivity = cfg['tau_a']
    mean,maxi = Axes.fit(s.mean,cfg['x_axes']),Axes.fit(s.maximum,cfg['x_axes'])
    xs,xc,xa,xh = [np.column_stack((np.ones(len(r.ids)),mean(r.mean),maxi(r.maximum))) for r in roles]
    cs,ca = xs.T@xs/len(xs),xa.T@xa/len(xa)
    reg = cfg['tau_x']*np.eye(xs.shape[1])
    hc,hs = np.linalg.inv(ca+reg),np.linalg.inv(cs+reg)
    i,j = independent_pairs(len(xa),limit,rng)
    dx = xa[i]-xa[j]
    ba,bs,ba_alt,bs_alt,b_shuffle = (np.zeros(xa.shape[1]) for _ in range(5))
    half_b = [np.zeros_like(ba) for _ in half]
    half_alt = [np.zeros_like(ba) for _ in half]
    half_shuffle = [np.zeros_like(ba) for _ in half]
    prior,half_prior = 0.,np.zeros(len(half))
    w_width = np.zeros(len(dx))
    diff_blocks,coeffs,priors,samples,reports = [],[],[],[],[]
    held_records = []
    fold = StratifiedKFold(cfg['folds'],shuffle=True,random_state=cfg['seed'])

    def shuffled(x,w,v,idx,coef):
        perm = np.arange(len(idx))
        for _,g in size_groups(v[idx]):
            perm[g] = rng.permutation(g)
        return projection(x[idx],w[idx[perm]],cfg['tau_x'],coef)[0]

    for train,held in fold.split(xs,y):
        scale = len(held)/len(y)
        tr,te = subset(args[0],train),subset(args[0],held)
        chart = Proxy.fit(*tr,cfg['w_axes'])
        wt,zt = chart.transform(*te)
        wtrain,ztrain = chart.transform(*tr)
        wc,zc = chart.transform(*args[1])
        ws,wa = chart.transform(*args[0])[0],chart.transform(*args[2])[0]
        coef,_ = moment(wt,zt,y[held],primary)
        alt,_ = moment(wt,zt,y[held],sensitivity)
        # Each estimated a is used in exactly the W chart that defined its
        # held-out source moments. Aggregate predictions, never coordinates.
        k_a,k_s = xa.T@wa/len(xa),xs.T@ws/len(xs)
        ha,hr = hc@k_a,hs@k_s
        ba += scale*(ha@coef)
        bs += scale*(hr@coef)
        ba_alt += scale*(ha@alt)
        bs_alt += scale*(hr@alt)
        b_shuffle += scale*shuffled(xa,wa,a.sizes,np.arange(len(xa)),coef)
        prior += scale*float(wa.mean(0)@coef)
        for q,idx in enumerate(half):
            half_b[q] += scale*projection(xa[idx],wa[idx],cfg['tau_x'],coef)[0]
            half_alt[q] += scale*projection(xa[idx],wa[idx],cfg['tau_x'],alt)[0]
            half_shuffle[q] += scale*shuffled(xa,wa,a.sizes,idx,coef)
            half_prior[q] += scale*float(wa[idx].mean(0)@coef)
        sv,cut,null,lower,error_cut,weak = strength(wt,zt,rng,cfg['permutations'])
        w_width += scale*2*cfg['weak_bound']*np.linalg.norm(dx@np.linalg.pinv(ca)@k_a@weak,axis=1)
        diff_blocks.append(scale*(dx@(ha-hr)))
        coeffs.extend(coef.tolist())
        priors.extend((scale*wa.mean(0)).tolist())
        samples.append((wt,zt,y[held]))
        trained,_ = moment(wtrain,ztrain,y[train],primary)
        moments = zt*(y[held]-wt@trained)[:,None]
        sd = moments.std(0,ddof=1)
        valid = sd>1e-12
        standardized = np.divide(np.sqrt(len(held))*moments.mean(0),sd,where=valid,out=np.zeros_like(sd))
        z_rank,w_rank = np.linalg.matrix_rank(zt),np.linalg.matrix_rank(wt)
        identified = z_rank>wt.shape[1] and w_rank==wt.shape[1] and bool(np.all(lower>0))
        held_records.append(dict(held=held,mean=moments.mean(0),
                                 standardized=[float(v) if ok else None for v,ok in zip(standardized,valid)]))
        reports.append(dict(singular=sv,null_singular_95=cut,null_singular=null,singular_lower=lower,
                            rank_error_95=error_cut,
                            p_w=wt.shape[1],p_z=zt.shape[1],effective_z_rank=int(z_rank),
                            weak_dim=weak.shape[1],eligible=identified,
                            source_holdout=independent_j(wc,zc,y_cal,coef,identified)))

    diffs = np.concatenate(diff_blocks,axis=1)
    original = diffs@np.asarray(coeffs)
    top = np.argsort(-np.abs(original),kind='stable')[:max(1,int(np.ceil(.2*len(original))))]
    top = top[np.abs(original[top])>1e-14]
    draws = []
    for _ in range(cfg['bootstrap']):
        draw = []
        for w,z,labels in samples:
            ix = rng.integers(len(labels),size=len(labels))
            draw.extend(moment(w[ix],z[ix],labels[ix],primary)[0])
        draws.append(draw)
    draws = np.asarray(draws)
    boot_prior = draws@np.asarray(priors)
    interval = np.quantile(boot_prior,[.025,.975])
    agreement = (np.sign(diffs[top]@draws.T)==np.sign(original[top,None])).mean(1) if len(top) else []
    b_label = np.linalg.solve(cs+reg,xs.T@y/len(xs))
    proportion=np.array([len(labels)/len(y) for _,_,labels in samples])
    null=np.average([f['null_singular'] for f in reports],axis=0,weights=proportion)
    diag = dict(p_w=reports[0]['p_w'],p_z=reports[0]['p_z'],
                effective_z_rank=min(f['effective_z_rank'] for f in reports),
                singular=np.average([f['singular'] for f in reports],axis=0,weights=proportion),
                null_singular=null, null_singular_95=np.quantile(null,.95,axis=0),
                folds=reports, held_residuals=held_records,mean_weak_width=float(w_width.mean()),
                prior=prior, prior_interval=interval,prior_width=float(np.ptp(interval)),
                top_sign_stable=float(np.mean(agreement>=.9)) if len(top) else None,top_pairs=len(top),
                bootstrap_scope='conditional on the source-fold charts; independently resample their held rows',
                shuffle_shift=float(np.linalg.norm(b_shuffle-ba)),half_prior=half_prior,
                cov_beta_A=ba,cov_beta_S=bs)
    return (xc,xa,xh),(bs,ba,half_b,b_label,b_shuffle,half_shuffle,bs_alt,ba_alt,half_alt),diag
