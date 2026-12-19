"""V16 scoring on frozen V3 streams. No target labels enter this module."""
import itertools
import numpy as np

PROFILE = "full"
PRIMARY = "r20_u100_l03_c40"
def configs():
    axes = ((0,20,40),(50,100,175),(0,3,8),(20,40))
    if PROFILE == 'quick':
        axes = ((0,20),(50,100),(3,8),(40,))
    return {f"r{a:02}_u{b:03}_l{c:02}_c{d:02}":(a/100,b/100,c/100,d/100)
            for a,b,c,d in itertools.product(*axes)}

GRID = configs()
AUX = ("e6_source", "v3_pre", "r16_zero", "r16_rank")
EXTRA = tuple(n+"/fixed" for n in (*AUX,*GRID))
if PRIMARY not in GRID:
    raise ValueError('Missing primary')

def source_operator(m, members, y, statuses):
    n=len(y)
    # Same feature basis and LR as V3, replacing the target moments by the
    # training moments. Only the C block remains, the transfer block is zero.
    base, corrected = [], []
    for a in members:
        W,C = a["W"],a["C"]
        z = a["x"][n:] @ a["w"][:-1]+a["w"][-1]
        base.append(z)
        if W.shape[1] < 2:
            corrected.append(z)
            continue
        x = m.operator_features(np.concatenate((W,W[:n])),
                                np.concatenate((C,C[:n])),n,n)[:-n]
        w = m.lr(x[:n], y, a["offset"], statuses)
        corrected.append(z+np.clip(x[n:]@w,-1,1))
    return m.e6(np.stack(corrected))-m.e6(np.stack(base))

def design(raw, scales, omitted=False, center=None):
    a,u,local = scales
    A,U,_,D,O,L = raw.T
    b=a*A
    r=np.clip(np.column_stack((local*L-b,D,a*O)),-1,1)
    if omitted:
        r[:,0]=0
    used=r.mean(0) if center is None else np.asarray(center).copy()
    if omitted:
        used[0]=0
    return b,np.column_stack((u*U-b,r-used)),r

def fit_weights(m,b,x,y,folds,status):
    # Equal source mass. Cross-fit the final stacking weights on four folds.
    zeros=np.zeros(4)
    ones=np.ones(len(y))
    groups=[(b[f],(b+x[:,0])[f],x[f],y[f],ones[f]) for f in folds]
    g=np.stack([m.fold_loss(zeros,*group)[1] for group in groups])
    se=g.std(axis=0,ddof=1)/np.sqrt(len(groups))
    def loss(w):
        l,gr=zip(*(m.fold_loss(w,*group) for group in groups))
        return (np.mean(l)+.5*(se@w)+.0001*(w@w),
                np.mean(gr,axis=0)+.5*se+.0002*w)
    return m.optimize(loss,zeros,status,[(0,1)]*4)

def fit(m,raw,y,folds,scales,omit,status):
    m.validate_folds(folds,len(y))
    b=np.empty(len(y)); x=np.empty((len(y),4))
    xs=np.empty_like(x); rs=np.empty((len(y),3))
    for f,o in zip(folds,omit):
        b[f],x[f],_=design(raw[f,:6],scales,o)
        sr=raw[f,:6].copy()
        sr[:,4]=raw[f,6]
        _,xs[f],rs[f]=design(sr,scales,o)
    full=fit_weights(m,b,x,y,folds,status)
    pure=fit_weights(m,b,xs,y,folds,status)
    held=np.stack([fit_weights(m,b,x,y,[f for i,f in enumerate(folds) if i!=j],status)
                   for j in range(len(folds))])
    return dict(full=full,pure=pure,held=held,center=rs.mean(0),b=b,x=x)

def uncertainty(prior):
    # Q is the stabilized U moment, not V3's nonlinear action q.
    if prior.get("Q") is None:
        return None
    d=float(prior["d_eff"])
    t=np.clip(prior["pi"]+np.array(prior["mj"])/d,.02,.98)
    s=max(.025,float(np.sqrt(prior["v"])/d),
          float(1.4826*np.median(np.abs(t-np.median(t)))))
    return float(prior["Q"]),s

def mass(y,z,q,a):
    # Top-a class-1 mass on an empirical ROC, with fractional tied groups.
    j=np.argsort(-z,kind='stable')
    yy=y[j]; zz=z[j]
    pos=int(yy.sum()); neg=len(yy)-pos
    if min(pos,neg)<1:
        raise ValueError("missing class in OOF block")
    end=np.r_[zz[:-1]!=zz[1:],True]
    tp=np.cumsum(yy)[end]*q/pos
    fp=np.cumsum(1-yy)[end]*(1-q)/neg
    return np.interp(a,np.r_[0,tp+fp],np.r_[0,tp])

def source_curve(y, folds, z, q, alpha):
    return np.stack([mass(y[f],z[f],q,alpha) for f in folds])

def moves(a):
    yield "anchor", np.zeros(4)
    if a:
        for i,key in enumerate(("U","L","D","O")):
            for sign in (1,-1):
                step=np.zeros(4); step[i]=sign*a
                yield key+("+" if sign>0 else "-"),step

def source_scores(model,folds,step):
    z=np.empty_like(model["b"])
    for f,w in zip(folds,model["held"]):
        z[f]=model["b"][f]+model["x"][f]@np.clip(w+step,0,1)
    return z

def options(z,ref):
    # Return feasible k, Hamming change rate and the least logit shift to
    # realize k. Do not split ties. A hard cap controls extreme logit motion.
    n=len(z)
    idx=np.argsort(-z,kind="stable")
    zz=z[idx]
    ks=np.r_[0,1+np.flatnonzero(zz[1:]!=zz[:-1]),n]
    hits=np.r_[0,np.cumsum(ref[idx])][ks]
    flips=(ks+int(ref.sum())-2*hits)
    lower=np.r_[-np.inf,-zz][ks]
    upper=np.r_[-zz,np.inf][ks]
    # Zero stays zero whenever feasible. Stay inside half-open endpoints.
    shift=np.maximum(lower,np.minimum(0.,np.nextafter(upper,-np.inf)))
    ok=(np.abs(shift)<=np.log(8.)) & (shift<upper) & (shift>=lower)
    return ks[ok],flips[ok],shift[ok]

def search(y,folds,model,b,x,prior,grid):
    n=len(b)
    z0=b+x@model["full"]
    ref=z0>=0
    a0=ref.mean()
    zero=(0.,0,int(ref.sum()),0.,"anchor",z0)
    best={k:zero for k in grid}
    qi=uncertainty(prior)
    if qi is None:
        return z0,best
    Q,s=qi
    zsrc=source_scores(model,folds,np.zeros(4))
    for a in sorted(set(v[0] for v in grid.values())):
        for name,step in moves(a):
            z=b+x@np.clip(model["full"]+step,0,1)
            ks,flips,shift=options(z,ref)
            if not len(ks):
                continue
            D=flips/n
            alpha=ks/n
            zs=source_scores(model,folds,step)
            for radius in sorted(set(v[1] for v in grid.values() if v[0]==a)):
                robust=np.full(len(ks),np.inf)
                for q in np.unique(np.clip(Q+radius*s*np.array([-1.,0,1]),.02,.98)):
                    h=source_curve(y,folds,zs,q,alpha)
                    h0=source_curve(y,folds,zsrc,q,a0)[:,None]
                    diff=2*(h-h0)-(alpha-a0)
                    # Fold variability is a shrinkage heuristic, not a CI.
                    lo=diff.mean(0)-.5*diff.std(0,ddof=1)/np.sqrt(len(folds))
                    robust=np.minimum(robust,np.clip(lo,-D,D))
                for key,(r,u,l,c) in grid.items():
                    if r!=a or u!=radius:
                        continue
                    gain=np.where(D<=c+1e-12,robust-l*D,-np.inf)
                    hi=gain.max()
                    if hi<=1e-10 or hi<best[key][0]-1e-12:
                        continue
                    take=np.flatnonzero(gain>=hi-1e-12)
                    i=take[np.lexsort((ks[take],np.abs(shift[take]),flips[take]))[0]]
                    old=best[key]
                    if (hi>old[0]+1e-12 or
                        (int(flips[i]),abs(shift[i]))<(old[1],abs(old[3]))):
                        best[key]=(float(gain[i]),int(flips[i]),int(ks[i]),float(shift[i]),name,z)
    return z0,best

def extra(m,model,y,folds,raw,scales,omit,prior,legacy_lam):
    b,x,_=design(raw[:,:6],scales,omit)
    sr=raw[:,:6].copy()
    sr[:,4]=raw[:,6]
    _,sx,_=design(sr,scales,omit,model["center"])
    pure=b+sx@model["pure"]
    av,uv,M=m.design(raw[:,:6],scales,omit)
    legacy=m.pool_logits(av,uv,M[:,m.ACTIVE[m.STACK]],legacy_lam)
    z0,best=search(y,folds,model,b,x,prior,GRID)
    scores=dict(e6_source=pure,v3_pre=legacy,r16_zero=z0,r16_rank=best[PRIMARY][-1])
    trace={}
    for key,(gain,flips,k,shift,move,z) in best.items():
        v=z+shift
        if int((v>=0).sum())!=k or int(((v>=0)!=(z0>=0)).sum())!=flips:
            raise ArithmeticError("tied threshold or flip mismatch")
        scores[key]=v
        trace[key]=dict(gain=gain,flips=flips,k=k,shift=shift,move=move)
    return {name+"/fixed":m.probability(v).tolist() for name,v in scores.items()},trace
