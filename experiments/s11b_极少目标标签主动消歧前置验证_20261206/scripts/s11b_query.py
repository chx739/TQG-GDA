"""Deterministic graph-ID queries on protected subsets of the unlabelled A pool."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from s11b_io import cohorts,rng_for,query_tag


def entropy(logit):
    s=np.abs(logit)
    return np.logaddexp(0.,-s)+s*np.exp(-np.logaddexp(0.,s))


def order(ids,utility,eligible):
    return eligible[np.lexsort((ids[eligible],-utility[eligible]))]


def utility(ranks,weights=None,tail=True):
    if weights is None:
        dis=ranks.std(axis=1)
        highest=ranks.max(axis=1)
    else:
        mean=ranks@weights
        dis=np.sqrt(((ranks-mean[:,None])**2)@weights)
        highest=ranks[:,weights>1e-12].max(axis=1)
    return np.sqrt(dis*(highest if tail else 1.))


def diversity(ids,u,phi,eligible,k,cfg,prior=(),total=None):
    cap=max(cfg['candidate_multiple']*(k if total is None else total),cfg['candidate_floor'])
    pool=order(ids,u,np.asarray(eligible))[:cap]
    if len(pool)<k:
        raise PermissionError('Not enough eligible distinct active query candidates')
    q=list(prior)
    result=[]
    similar=np.zeros(len(pool))
    used=np.zeros(len(pool),dtype=bool)

    def discount(j):
        return np.clip((phi[pool] @ phi[j].T).toarray().ravel(),0.,1.)

    for index in q:
        np.maximum(similar,discount(index),out=similar)
    for _ in range(k):
        value=u[pool]*(1-similar)
        value[used]=-np.inf
        # The pool is already ordered by utility and graph ID. Explicit ID
        # breaking applies to every subsequent equal discounted utility.
        tied=np.flatnonzero(value==value.max())
        best=tied[np.argmin(ids[pool[tied]])] if q else 0
        j=int(pool[best])
        result.append(j)
        q.append(j)
        used[best]=True
        np.maximum(similar,discount(j),out=similar)
    return np.asarray(result)


def plan_queries(data,hyps,grant,plan):
    ids=data.a.ids
    allowed=np.array([i for i,x in enumerate(ids) if int(x) in grant.allowed],dtype=np.int64)
    if len(allowed)<max(plan['budgets']):
        raise PermissionError('Registered active budget exceeds the safe A pool')
    cfg=plan['query']
    ent=entropy(data.logits_a[:,0])
    ranked=order(ids,ent,allowed)
    pool=ranked[:max(max(plan['budgets']),int(np.ceil(len(ranked)*cfg['high_entropy_fraction'])))]
    # KMeans and the Hungarian distinct-nearest assignment are independent of
    # all query labels. Sort by ID for deterministic distance ties.
    pool=pool[np.argsort(ids[pool])]
    xs=np.asarray(data.x_a[pool],dtype=float)
    scores={}
    for strategy,k,seed in cohorts(plan):
        if strategy=='random':
            select=rng_for(plan,data.u.name,'uniform',seed).permutation(allowed)[:k]
        elif strategy=='entropy':
            select=ranked[:k]
        elif strategy=='simatta_style':
            sub=max(k,int(np.ceil(len(ranked)*cfg['high_entropy_fraction'])))
            p=pool if len(pool)==sub else ranked[:sub][np.argsort(ids[ranked[:sub]],kind="stable")]
            x=xs if len(pool)==sub else np.asarray(data.x_a[p],dtype=float)
            rs=int(rng_for(plan,data.u.name,'cluster',seed,k).integers(2**31))
            learner=KMeans(n_clusters=k,random_state=rs,n_init=1,max_iter=cfg['kmeans_iterations'])
            learner.fit(x,sample_weight=np.maximum(ent[p],1e-12))
            _,near=linear_sum_assignment(cdist(learner.cluster_centers_,x,'sqeuclidean'))
            select=p[near]
        else:
            layout=hyps[seed]['rank_a'] if strategy=='ad_composite' else hyps[0]['rank_a']
            if strategy=='naive_divdis':
                select=order(ids,layout.std(1),allowed)[:k]
            else:
                v=utility(layout,tail=strategy!='ad_no_tail')
                select=(order(ids,v,allowed)[:k] if strategy=='ad_no_div' else
                        diversity(ids,v,data.geom,allowed,k//2 if strategy=='ad_2round' else k,cfg,total=k))
        if len(set(select.tolist()))!=len(select) or not set(select).issubset(set(allowed)):
            raise PermissionError('Selector produced duplicate or forbidden graph IDs')
        scores[query_tag(strategy,k,seed)]=select
    return scores,allowed
