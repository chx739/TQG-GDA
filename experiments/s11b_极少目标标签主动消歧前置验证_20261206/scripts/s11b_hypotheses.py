"""Unlabelled A ranks and source-validated same-size DivDis heads."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from s11b_io import ANCHORS,rng_for
from s10_laplacian import feature_counts,neighbors,operator,scale_operator,wl_features
from s10_linear import Head,Scaler,logistic_head,nll,select_ridge


def groups_by_size(size,ids,min_exact,min_merged):
    order=np.lexsort((ids,size))
    homogeneous=np.split(order,np.flatnonzero(np.diff(size[order]))+1)
    groups=[rows for rows in homogeneous if len(rows)>=min_exact]
    rare=[rows for rows in homogeneous if len(rows)<min_exact]
    merged,pending=[],[]
    for rows in rare:
        pending.extend(rows.tolist())
        if len(pending)>=min_merged:
            merged.append(np.asarray(pending))
            pending=[]
    if pending and merged:
        merged[-1]=np.r_[merged[-1],pending]
    elif pending:
        while groups and len(pending)<min_merged:
            enough=[i for i,g in enumerate(groups) if len(g)+len(pending)>=min_merged]
            center=np.median(size[pending])
            near=min(enough or range(len(groups)),key=lambda i:abs(size[groups[i][0]]-center))
            pending.extend(groups.pop(near).tolist())
        merged.append(np.asarray(pending))
    return sorted(groups+merged,key=lambda g:(int(size[g].min()),int(ids[g].min())))

def same_center(x,groups):
    c=np.empty_like(x)
    for i in groups:
        c[i]=x[i]-x[i].mean(0)
    return c


def same_rank_corr(scores,groups):
    r=np.empty_like(scores,dtype=float)
    for rows in groups:
        r[rows]=(rankdata(scores[rows],axis=0)-.5)/len(rows)-.5
    dot=r.T@r
    norms=np.sqrt(np.diag(dot))
    scale=norms[:,None]*norms[None,:]
    out=np.divide(dot,scale,out=np.full_like(dot,np.nan),where=scale>0)
    upper=out[np.triu_indices(out.shape[0],1)]
    valid=np.isfinite(upper)
    return [[float(v) if np.isfinite(v) else None for v in row] for row in out],(
        float(np.abs(upper[valid]).mean()) if valid.any() else None)


def corr_cost(w,gram,old_vectors,old_norm,eps):
    if not len(old_norm):
        return 0.,np.zeros_like(w)
    pw=gram@w
    norm=np.sqrt(max(0.,float(w@pw)))
    denominator=norm*old_norm+eps
    c=old_vectors@w/denominator
    jac=old_vectors/denominator[:,None]
    if norm>0.:
        jac-=((c*old_norm/denominator)/norm)[:,None]*pw
    return float(c@c),2*c@jac


def fit_div(x,y,xcal,ycal,gram,rho,base,seed,cfg):
    rng=seed
    limit=cfg['epsilon']
    previous,notes=[],[]
    old_ce=float(nll(ycal,base(xcal)).mean())
    old_auc=float(roc_auc_score(ycal,base(xcal)))

    def score(head):
        if not head.converged:
            return float("inf"),float("-inf")
        p=head(xcal)
        return float(nll(ycal,p).mean()),float(roc_auc_score(ycal,p))

    def fit(start,d,u,eta):
        def objective(theta):
            w,b=theta[:-1],theta[-1]
            s=x@w+b
            err=expit(s)-y
            val,grad=corr_cost(w,gram,d,u,limit)
            loss=float(nll(y,s).mean()+.5*rho*(w@w)+eta*val)
            return loss,np.r_[x.T@err/len(y)+rho*w+eta*grad,err.mean()]
        found=minimize(objective,start,method='L-BFGS-B',jac=True,
                       options={'gtol':1e-8,'ftol':1e-12,'maxiter':250})
        return Head(found.x[:-1],float(found.x[-1]),bool(found.success and np.isfinite(found.x).all()))

    for count in range(cfg['heads']):
        eta=cfg['eta']
        w=np.stack([h.coef for h in previous]) if previous else np.empty((0,len(base.coef)))
        d=w@gram
        u=np.sqrt(np.maximum(np.sum(w*d,axis=1),0.))
        start=np.r_[base.coef+rng.normal(0,.01/np.sqrt(len(base.coef)),len(base.coef)),base.bias]
        def acceptable(head,ce,auc):
            return head.converged and ce<=old_ce+cfg['ce_tol'] and auc>=old_auc-cfg['auc_tol']
        head=fit(start,d,u,eta)
        ce,auc=score(head)
        retried=not acceptable(head,ce,auc)
        if retried:
            eta*=.5
            head=fit(start,d,u,eta)
            ce,auc=score(head)
        fallback=not acceptable(head,ce,auc)
        if fallback:
            head,ce,auc=base,old_ce,old_auc
        previous.append(head)
        notes.append(dict(index=count+1,eta=eta,ce=ce,auc=auc,retried=retried,fallback=fallback))
    return previous,dict(heads=notes,base_ce=old_ce,base_auc=old_auc)


class Ranks:
    def __init__(self,a):
        self.ref=np.sort(a,axis=0)
    def __call__(self,x):
        return np.column_stack([(np.searchsorted(r,x[:,i],side='left')+
                                np.searchsorted(r,x[:,i],side='right'))/(2*len(r))
                               for i,r in enumerate(self.ref.T)])


@dataclass
class Prepared:
    u: object
    anchor: object
    s: object
    a: object
    h: object
    y: np.ndarray
    x_s: np.ndarray
    x_a: np.ndarray
    x_h: np.ndarray
    y_cal: np.ndarray
    x_cal: np.ndarray
    rho: float
    base: Head
    iso: Head
    penalty: np.ndarray
    geom: object
    scores_a: np.ndarray
    scores_h: np.ndarray
    logits_a: np.ndarray
    logits_h: np.ndarray
    audit: dict


def close(a,b,limit):
    error=float(np.max(np.abs(a-b)))
    if not np.isfinite(error) or error>=limit:
        raise ValueError(f'Frozen baseline parity failed with error {error}')
    return error


def prepare(assets,u,plan):
    data=assets.data(u)
    s,c,a,h=data.roles
    old=assets.frozen_scores(u)
    if not np.array_equal(old['a_ids'],a.ids) or not np.array_equal(old['h_ids'],h.ids):
        raise PermissionError('S10a A/H score rosters differ')
    scale=Scaler.fit(s.mean_max)
    xs,xc,xa,xh=[scale(r.mean_max) for r in data.roles]
    reg=assets.upstream_plan['laplacian']
    rho,base=select_ridge(xs,data.y,xc,data.y_cal,reg['rho'])
    colors=feature_counts(assets.graphs(u,sorted(set(s.ids)|set(a.ids))),plan['wl_depth'])
    empty=np.empty(0,dtype=s.ids.dtype)
    ss,_=wl_features(colors,s.ids,empty,plan['wl_depth'])
    aa,_=wl_features(colors,a.ids,empty,plan['wl_depth'])
    penalty=scale_operator(operator(xs,neighbors(ss,s.ids,reg['k'])),1.,reg['trace_floor'])
    iso=logistic_head(xs,data.y,rho,penalty)
    scores,logits,audit={},{},{}
    for role,x,z in (('A',xa,data.anchor.a),('H',xh,data.anchor.h)):
        iso_prev=old['target_wl_laplacian/1|S|single__'+role]
        exposure=old['exposure_partial_id|S|single__'+role]
        exp_log=old['exposure_partial_id|S|single__'+role+'_logit']
        if not np.isfinite(exposure).all() or np.any((exposure<0)|(exposure>1)):
            raise ValueError('Archived exposure probabilities are invalid')
        audit[role]={'source_wl_laplacian|S':close(iso(x),iso_prev,plan['parity']),
                     'plain_source_ridge':close(base(x),old['excess_covariance|S|single__'+role],plan['parity']),
                     'exposure_hazard|S':close(logit(np.clip(exposure,1e-9,1-1e-9)),exp_log,plan['parity'])}
        scores[role]=np.column_stack((z.gine,z.wl,z.rank,iso_prev,exposure))
        logits[role]=np.column_stack((z.gine,z.wl,z.fusion,iso_prev,exp_log))
    return Prepared(u,data.anchor,s,a,h,data.y,xs,xa,xh,data.y_cal,xc,rho,base,iso,penalty,aa,
                    scores['A'],scores['H'],logits['A'],logits['H'],audit)


def hypothesis_set(data,plan):
    cfg=plan['div']
    xs,xc,xa,xh=[np.asarray(x,dtype=float) for x in (data.x_s,data.x_cal,data.x_a,data.x_h)]
    if xs.shape[1]>cfg['pca']:
        _,vectors=np.linalg.eigh(xs.T@xs/len(xs))
        p=vectors[:,-cfg['pca']:]
        xs,xc,xa,xh=(x@p for x in (xs,xc,xa,xh))
    groups=groups_by_size(data.a.sizes,data.a.ids,cfg['min_exact'],cfg['min_merged'])
    centered=same_center(xa,groups)
    gram=centered.T@centered
    base=logistic_head(xs,data.y,data.rho)
    if not base.converged:
        raise ValueError('The source-only DivDis baseline did not converge')
    result={}
    exact_groups=groups_by_size(data.a.sizes,data.a.ids,1,1)
    for j in (0,*plan['div_seeds']):
        h,receipt=fit_div(xs,data.y,xc,data.y_cal,gram,data.rho,base,rng_for(plan,data.u.name,'div',j),cfg)
        sa=np.column_stack((data.scores_a,*[est(xa) for est in h]))
        sh=np.column_stack((data.scores_h,*[est(xh) for est in h]))
        rank=Ranks(sa)
        r_a,r_h=rank(sa),rank(sh)
        corr,avg=same_rank_corr(sa,groups)
        _,exact=same_rank_corr(sa,exact_groups)
        unique=int(np.unique(r_a,axis=1).shape[1])
        alpha,beta=data.anchor.alpha,data.anchor.intercept
        la,lh=alpha*r_a+beta,alpha*r_h+beta
        la[:,2],lh[:,2]=data.logits_a[:,2],data.logits_h[:,2]
        result[j]=dict(rank_a=r_a,rank_h=r_h,logit_a=la,logit_h=lh,
                       diagnostic=dict(**receipt,corr=corr,mean_abs_rank_corr=avg,exact_abs_rank_corr=exact,
                                       unique_heads=unique))
    return result,dict(group_sizes=[len(g) for g in groups],components=xs.shape[1],
                       wl_zero_rows=int(np.sum(data.geom.getnnz(axis=1)==0)))
