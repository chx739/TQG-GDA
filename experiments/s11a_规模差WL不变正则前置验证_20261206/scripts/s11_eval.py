"""Authorized scoring and synchronized graph-cluster paired bootstrap."""
import numpy as np
from scipy.special import expit

from s10_stats import (PairAUC,bootstrap_weights,interval,metrics,sampled_ap,sampled_budget_accuracy)
from s10_linear import nll
from s11_blind import ISO
from s11_io import BASELINES,PLAIN,rng_for,views

MEASURES=('auc','ap','nll','brier','natural_acc','equal_acc','same_v','near_v')


def point_metric(row,key):
    return row[key]['auc'] if key in ('same_v','near_v') else row[key]


def references(name):
    suffix=name.rsplit('|',1)[-1]
    return {'iso':ISO+'|'+suffix,'ridge':PLAIN+'|'+suffix,'fixed_fusion':'fixed_fusion','gine_raw':'gine_raw'}


def pair_sample(y,size,s,w,radius):
    _,den,credit=PairAUC(y,size,s,radius).counts(w)
    return np.divide(credit,den,out=np.full(len(w),np.nan),where=den>0)


def resampled(y,ids,size,s,l,natural,cut,calibrated,tie,w,wf,mut,budget):
    n=w.sum(1)
    if not len(y):
        return {m:np.full(len(w),np.nan) for m in MEASURES}
    empty=np.full(len(w),np.nan)
    return dict(auc=pair_sample(y,np.zeros_like(size),s,w,0),
                ap=sampled_ap(y,s,w),
                nll=(wf@nll(y,l))/n if calibrated else empty,
                brier=(wf@(expit(l)-y)**2)/n if calibrated else empty,
                natural_acc=(wf@(natural==y))/n,
                equal_acc=sampled_budget_accuracy(y,s,w,ids,budget,tie) if mut else (wf@((s>=cut)==y))/n,
                same_v=pair_sample(y,size,s,w,0),
                near_v=pair_sample(y,size,s,w,2))


def score(unit,y,meta,pred,plan):
    ids,size=pred['H_ids'],pred['H_sizes']
    if y.shape!=ids.shape or not np.isin(y,[0,1]).all():
        raise PermissionError('Scoring labels do not match the sealed roster')
    pools={'all':np.arange(len(y))}
    if unit.dataset=='mol' and unit.case=='H3':
        pools['Q5']=pred['H_q5']
    records,draws={},{}
    for sub,ix in pools.items():
        yy,ii,ss=y[ix],ids[ix],size[ix]
        key=(unit.dataset,unit.backbone,unit.case) if unit.dataset=='mut' else (unit.dataset,unit.case)
        inverse=np.argsort(np.argsort(ii,kind='stable'),kind='stable')
        w=bootstrap_weights(len(ix),plan['bootstrap'],rng_for(plan,*key,sub,'paired-bootstrap'))[:,inverse]
        wf=w.astype(float)
        budget=w@(pred['gine_raw__H'][ix]>0)
        point={}
        for name in views(plan):
            s,l,b=[pred[name+'__'+suffix][ix] for suffix in ('H','H_logit','H_natural')]
            t=pred.get(name+'__H_tie')
            tie=t[ix] if t is not None else None
            cfg=meta['methods'][name]
            cut=cfg['cut']
            use=cfg['calibrated']
            point[name]=metrics(yy,ss,s,l if use else None,b,cut,ii,tie)
            if not use:
                # S10a represents the original molhiv WL as a margin.
                point[name]['nll']=point[name]['brier']=None
            for k,v in resampled(yy,ii,ss,s,l,b,cut,use,tie,w,wf,unit.dataset=='mut',budget).items():
                draws[f'{sub}__{name}__{k}']=v
        # Keep raw draws in the scored NPZ, never in a user-facing aggregate.
        records[sub]=dict(n=len(ix),positive=int(yy.sum()),methods=point)
    return dict(unit=vars(unit),pools=records),draws


def paired_blocks(rows,draws,sub,plan):
    out={}
    for name in views(plan):
        if name in BASELINES:
            continue
        ref=references(name)
        out[name]={}
        for kind,base in ref.items():
            block={}
            for metric in MEASURES:
                left=[point_metric(v['pools'][sub]['methods'][name],metric) for v in rows]
                right=[point_metric(v['pools'][sub]['methods'][base],metric) for v in rows]
                delta=[l-r for l,r in zip(left,right,strict=True) if l is not None and r is not None]
                boot=np.stack([v[f'{sub}__{name}__{metric}']-v[f'{sub}__{base}__{metric}'] for v in draws])
                block[metric]=dict(delta=float(np.mean(delta)) if len(delta)==len(rows) else None,
                                   **interval(boot.mean(axis=0)))
            out[name][kind]=block
    return out
