"""Bounded low-label updates with paired fold-out safety comparisons."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

from s10_linear import logistic_head,nll


@dataclass
class Margins:
    a: np.ndarray
    h: np.ndarray
    la: np.ndarray
    lh: np.ndarray

    @classmethod
    def logits(cls,a,h):
        return cls(a,h,a,h)


def balanced(y):
    by=np.bincount(y.astype(int),minlength=2)
    if by.min()==0:
        return np.full(len(y),1/len(y))
    return 1/(2*by[y])


def simplex(x,y,tau,fixed):
    m=x.shape[1]
    prior=np.eye(m)[fixed]
    mixed=np.unique(y).size==2
    w=balanced(y)
    def loss(p):
        a,b=p[:m],p[m]
        s=x@a+b
        err=w*(expit(s)-y)
        d=a-prior
        return float(w@nll(y,s)+tau*(d@d)),np.r_[x.T@err+2*tau*d,err.sum()]
    opt=minimize(loss,np.r_[prior,0.],jac=True,method='SLSQP',
                 bounds=[(0.,1.)]*m+[(None,None) if mixed else (0.,0.)],
                 constraints=[dict(type='eq',fun=lambda z:z[:m].sum()-1,jac=lambda z:np.r_[np.ones(m),0.])],
                 options={'ftol':1e-12,'maxiter':200})
    if (not opt.success or not np.isfinite(opt.x).all() or abs(opt.x[:m].sum()-1)>1e-8
            or np.min(opt.x[:m]) < -1e-10):
        return prior,0.,False
    a=np.maximum(opt.x[:m],0.)
    return a/a.sum(),float(opt.x[m]),True


def disambig(hyp,ix,y,cfg):
    weight,b,ok=simplex(hyp['logit_a'][ix],y,cfg['tau'],2)
    frozen=bool(np.array_equal(weight,np.eye(len(weight))[2]) and b==0.)
    return (Margins.logits(hyp['logit_a']@weight+b,hyp['logit_h']@weight+b),
            dict(weights=weight,bias=b,single_class=np.unique(y).size<2,fallback=not ok or frozen))


def dfr(data,ix,y,rho,baseline):
    if np.unique(y).size<2:
        return baseline,dict(fallback=True,single_class=True)
    h=logistic_head(np.asarray(data.x_a[ix],dtype=float),y,rho,weights=balanced(y))
    if not h.converged:
        return baseline,dict(fallback=True,single_class=False)
    return Margins.logits(h(data.x_a),h(data.x_h)),dict(fallback=False,single_class=False)


def naive(hyp,ix,y):
    costs=balanced(y)@nll(y[:,None],hyp['logit_a'][ix])
    j=int(np.argmin(costs))
    return (Margins.logits(hyp['logit_a'][:,j],hyp['logit_h'][:,j]),
            dict(selected_head=j,fallback=False,single_class=np.unique(y).size<2))


def smooth(impact,beta):
    z=beta*np.asarray(impact,dtype=float)
    logw=z-logsumexp(z)
    w=np.exp(logw)
    kl=max(0.,float(w@(logw+np.log(len(w)))))
    return w,kl


def fold_out(y,rng):
    # Round-robin class splits. With one minority observation, that held fold
    # trains with ordinary CE on its single-class subset. All loss balancing
    # used for model selection occurs after collecting every held-out row.
    bins=[[] for _ in range(3)]
    start=0
    for label in (0,1):
        a=rng.permutation(np.flatnonzero(y==label))
        for j,i in enumerate(a):
            bins[(start+j)%3].append(i)
        start=(start+len(a))%3
    full=np.arange(len(y))
    return [(np.setdiff1d(full,held),np.sort(held)) for held in bins if held]


def select_cv(y,baseline,candidates,multiplier):
    w=balanced(y)
    source=nll(y,baseline)
    diag={}
    for key,p in candidates.items():
        d=source-nll(y,p)
        gain=float(w@d)
        se=float(np.sqrt(np.sum(w**2*(d-gain)**2)))
        diag[f'{key:g}']=dict(gain=gain,se=se)
    viable=[k for k in candidates if diag[f'{k:g}']['gain']>multiplier*diag[f'{k:g}']['se']]
    pick=min(viable,key=lambda k:(-diag[f'{k:g}']['gain'],k)) if viable else 0.
    return pick,diag


def design(x):
    return np.column_stack((x,np.ones(len(x))))


class ConditionalFit:
    """Fixed Hessian preconditioner, exact original weighted CE and quadratic."""
    def __init__(self,xs,xa,xh,y,head,rho,penalty=None,center=None):
        self.xs,self.xa,self.xh,self.y=xs,xa,xh,y
        p=xs.shape[1]
        self.start=np.r_[head.coef,head.bias]
        self.base_s,self.base_a,self.base_h=(x@self.start for x in (xs,xa,xh))
        cur=expit(self.base_s)
        q=np.diag(np.r_[np.full(p-1,rho),0.])
        if penalty is not None:
            q[:-1,:-1]+=penalty
        h=xs.T@((cur*(1-cur))[:,None]*xs)/len(xs)+q
        chol=np.linalg.cholesky(h)
        transform=solve_triangular(chol.T,np.eye(p),lower=False)
        self.x,self.a,self.h=(np.ascontiguousarray(x@transform) for x in (xs,xa,xh))
        self.reg=transform.T@q@transform
        move=q@self.start
        if center is not None:
            move[:-1]-=rho*center
        self.linear=transform.T@move
        self.factor=cho_factor(h,lower=True)

    def solve(self,weight,ix=None,yq=None,mu=0.):
        za=self.a[ix] if ix is not None else None
        da=self.base_a[ix] if ix is not None else None
        qw=balanced(yq)*mu if ix is not None else None
        def objective(t):
            z=self.base_s+self.x@t
            reg=self.reg@t
            value=weight@nll(self.y,z)+.5*t@reg+self.linear@t
            g=self.x.T@(weight*(expit(z)-self.y))+reg+self.linear
            if ix is not None:
                a=da+za@t
                value+=qw@nll(yq,a)
                g+=za.T@(qw*(expit(a)-yq))
            return float(value),g
        fit=minimize(objective,np.zeros(len(self.start)),jac=True,method='L-BFGS-B',
                     options={'gtol':1e-7,'ftol':1e-12,'maxiter':150})
        if not fit.success or not np.isfinite(fit.x).all():
            return None
        return fit.x

    def held(self,w,ix):
        return self.base_a[ix]+self.a[ix]@w

    def margins(self,w):
        return Margins.logits(self.base_a+self.a@w,self.base_h+self.h@w)


class ActiveFits:
    def __init__(self,prepared,cfg):
        self.data=prepared
        self.cfg=cfg
        xs,xa,xh=(design(np.asarray(x,dtype=float)) for x in (prepared.x_s,prepared.x_a,prepared.x_h))
        self.rw=ConditionalFit(xs,xa,xh,prepared.y,prepared.base,prepared.rho)
        self.an=ConditionalFit(xs,xa,xh,prepared.y,prepared.iso,prepared.rho,prepared.penalty,prepared.iso.coef)
        self.uniform=np.full(len(xs),1/len(xs))
        zero=self.an.solve(self.uniform)
        if zero is None:
            raise ValueError('The centered source-only objective did not converge')
        self.centered_source=zero
        self.grad=xs*(expit(self.rw.base_s)-prepared.y)[:,None]

    def impact(self,ix,y):
        ps=expit(self.rw.base_a[ix])
        g=self.rw.xa[ix].T@(balanced(y)*(ps-y))
        raw=self.grad@cho_solve(self.rw.factor,g)
        return (raw-raw.mean())/(raw.std()+1e-8)

    def reweight(self,ix,y,folds):
        fallback=Margins.logits(self.rw.base_a,self.rw.base_h)
        mixed=np.unique(y).size==2
        if not mixed:
            influence_sd=float(self.impact(ix,y).std())
            return fallback,dict(beta=0.,kl=0.,fallback=True,single_class=True,cv={},influence_sd=influence_sd)
        source=[self.impact(ix[tr],y[tr]) for tr,_ in folds]
        values={}
        for b in self.cfg['beta']:
            if b<=0:
                continue
            ws=[smooth(v,b) for v in source]
            held=np.empty(len(y))
            for (_,va),(weight,kl) in zip(folds,ws,strict=True):
                fit=self.rw.solve(weight) if kl<=self.cfg['kl'] else None
                held[va]=self.rw.held(fit,ix[va]) if fit is not None else self.rw.base_a[ix[va]]
            values[b]=held
        full=self.impact(ix,y)
        influence_sd=float(full.std())
        proposed,cv=select_cv(y,self.rw.base_a[ix],values,self.cfg['min_gain_se'])
        weights,kl=smooth(full,proposed)
        best=self.rw.solve(weights) if proposed and kl<=self.cfg['kl'] else None
        beta=proposed if best is not None else 0.
        return (self.rw.margins(best) if beta else fallback,
                dict(beta=beta,beta_cv=proposed,kl=kl if beta else 0.,cv=cv,
                     fallback=beta==0.,single_class=False,influence_sd=influence_sd))

    def anchored(self,ix,y,folds):
        fallback=Margins.logits(self.an.base_a,self.an.base_h)
        if np.unique(y).size<2:
            return fallback,dict(mu=0.,fallback=True,single_class=True,cv={})
        values={}
        for mu in self.cfg['mu']:
            if mu<=0:
                continue
            held=np.empty(len(y))
            for tr,va in folds:
                fold_mu=min(mu,.25) if y[tr].sum()<2 else mu
                fit=self.an.solve(self.uniform,ix[tr],y[tr],fold_mu)
                if fit is None:
                    break
                held[va]=self.an.held(fit,ix[va])
            else:
                values[mu]=held
        zero=self.an.held(self.centered_source,ix)
        proposed,cv=select_cv(y,zero,values,self.cfg['min_gain_se'])
        allowed=proposed<=.25 or y.sum()>=2
        best=self.an.solve(self.uniform,ix,y,proposed) if proposed and allowed else None
        mu=proposed if best is not None else 0.
        return (self.an.margins(best) if mu else fallback,
                dict(mu=mu,mu_cv=proposed,cv=cv,fallback=mu==0.,single_class=False))
