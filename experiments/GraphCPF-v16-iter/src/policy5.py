"""Single source-only fusion policy. No dataset, partition, shift or direction arguments."""
import numpy as np
from scipy.optimize import minimize,minimize_scalar,brentq
from scipy.special import logit,expit

def calibration(z,y):
    # Platt transform with a weak identity prior. The fold-held score is the only predictor.
    def fun(v):
        a,b=v;l=z*a+b
        r=expit(l)-y
        return (np.logaddexp(0,(1.-2*y)*l).mean()+.001*((a-1)**2+b*b),
                np.array([np.mean(r*z)+.002*(a-1),np.mean(r)+.002*b]))
    fit=minimize(fun,[1.,0.],jac=True,bounds=[(.03,4.),(-4.,4.)],options={'ftol':1e-13,'gtol':1e-9})
    if not fit.success:
        print('Platt line search fallback',fit.message,flush=True)
        fit=minimize(fun,fit.x,jac=True,method='SLSQP',bounds=[(.03,4.),(-4.,4.)],
                     options={'ftol':1.e-13,'maxiter':500})
    assert fit.success,fit.message
    return fit.x

def fit_simplex(X,y):
    def obj(w):
        v=X@w
        loss=np.logaddexp(0,(1.-2*y)*v).mean()+.004*w@w
        grad=X.T@(expit(v)-y)/len(y)+.008*w
        return loss,grad
    res=minimize(obj,np.ones(5)*.2,jac=True,method='SLSQP',bounds=[(0,1)]*5,
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(5))],
                 options={'ftol':1e-13,'maxiter':500})
    assert res.success,res.message
    w=res.x.clip(0,1)
    return w/w.sum()

def anchor(z,k):
    # Stable tie break only at the boundary. Preserve the exact number of positives.
    order=np.argsort(-z,kind='stable')
    if k==0:return z-z.max()-.01
    if k==len(z):return z-z.min()+.01
    v=z-.5*(z[order[k-1]]+z[order[k]])
    v[order[k:]]=np.minimum(-1.e-12,v[order[k:]])
    return v
def probability(z):
    p=expit(z)
    return np.where((z<0)&(p==.5),np.nextafter(.5,0.),p)
def centered(z):return z-z.mean()
def policy(y,source,target,ss,tt,xs,xt,d,q,guard):
    # Columns are V3pre, DisGNN-K0, Structural, RingGINE, NormWL.
    assert source.shape==(len(y),5) and target.shape==(5,len(tt),5)
    pars=np.array([calibration(z,y) for z in source.T])
    X=source*pars[:,0]+pars[:,1]
    scores=target*pars[:,0]+pars[:,1]
    w=fit_simplex(X,y)
    losses=np.logaddexp(0,(1.-2*y[:,None])*X).mean(0)
    g=float(np.clip((6.-d*np.sqrt(len(y)))/2.,0.,1.))
    large=np.median(tt)>np.median(ss)
    ratio=np.median(tt)/np.percentile(ss,95)
    shrink=1/(1+(max(0,np.log2(ratio))/.75)**4) if g==0 else 1.
    core=np.array([0,3]);others=np.array([1,2,4])
    # Split returned mass by the core's source OOF support with a small pseudocount.
    adjusted=w.copy()
    adjusted[others]*=shrink
    adjusted[core]+=(1-shrink)*w[others].sum()*(w[core]+.02)/(w[core].sum()+.04)
    proxy=X@adjusted
    def residual(b):return np.logaddexp(0,(1.-2*y)*(proxy+b*centered(xs))).sum()+b*b
    b=minimize_scalar(residual,bounds=(-1.5,1.5),method='bounded').x
    rows=[]
    for j,M in enumerate(scores):
        raw=M@adjusted
        k=int((guard[j]>=.5).sum())
        locked=anchor(raw,k)
        # Round 4 transport: dispersion matching, a source residual slope and the sealed prior.
        scaled=np.stack([centered(col)*np.clip(M[:,0].std()/max(.01,col.std()),.5,2.) for col in M.T],1)
        rank=scaled@adjusted
        scale=np.clip(proxy.std()/max(.05,rank.std()),.60,1.25)
        z=scale*rank+b*centered(xt)
        shift=brentq(lambda v:expit(z+v).mean()-q,-100.,100.)
        mean=z+shift
        if g>0:
            # As in Round 4, interpolate the anchored and mean-matched branches for partial gates.
            primary=raw_control=anchor_control=(1-g)*locked+g*mean
        else:
            raw_control=raw;anchor_control=locked
            primary=locked if large else raw
        rec=dict(Round5=probability(primary),R5_RawClosed=probability(raw_control),
                 R5_AnchorClosed=probability(anchor_control),RingGINE=probability(M[:,3]),
                 NormWL=probability(M[:,4]),Raw5=probability(raw),_g=g,_q=q,_large=int(large),
                 _ratio=ratio,_shrink=shrink,_slope=b,_scale=scale,_shift=shift,_d=d,
                 _guard_rate=k/len(tt),_raw_rate=(raw>=0).mean(),_nll=np.logaddexp(0,(1.-2.*y)*proxy).mean())
        for name,vals in [('w',adjusted),('pre',w),('loss',losses)]:
            rec.update({'_'+name+c:v for c,v in zip('vnsrw',vals)})
        rows.append(rec)
    return rows,dict(parameters=pars,weights=w,adjusted=adjusted)
