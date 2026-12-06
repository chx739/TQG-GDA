"""Authorized scoring with S8, S8c and exact S10a size-pair conventions."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from phase_a import ranking_metrics
from s10_stats import PairAUC
from s10b_io import methods


def balanced(y,calls):
    positives=y>0
    return float(.5*(calls[positives].mean()+(~calls[~positives]).mean())) if positives.any() and (~positives).any() else None


def metrics(unit,y,ids,sizes,score,logit,natural,cut,calibrated,tie):
    positive=y==1
    both=bool(positive.any() and (~positive).any())
    prob=expit(logit)
    calls=natural.astype(bool)
    nll=float(np.logaddexp(0.,np.where(positive,-logit,logit)).mean()) if calibrated and len(y) else None
    brier=float(np.mean((prob-y)**2)) if calibrated and len(y) else None
    if unit.dataset=='mut':
        secondary=(ids,) if tie is None else (ids,-tie)
        decision=np.zeros_like(positive)
        decision[np.lexsort((*secondary,-score))[:int(cut)]]=True
        out=dict(auc=float(roc_auc_score(y,score)) if both else None,
                 natural_acc=float(np.mean(calls==y)) if len(y) else None,
                 natural_ba=balanced(y,calls),equal_acc=float(np.mean(decision==y)) if len(y) else None,
                 nll=nll,brier=brier)
    else:
        fields=('roc_auc','average_precision','pr_auc_trapezoid')
        ranks=ranking_metrics(y,score) if both else {}
        out={k:ranks.get(k) for k in fields} | dict(nll=nll,brier=brier,equal_rate_ba=balanced(y,score>=cut),
                       pred_pos_rate_mean_p=float(prob.mean()) if calibrated and len(y) else None)
    out.update(same_v=PairAUC(y,sizes,score,0).score(),near_v=PairAUC(y,sizes,score,2).score())
    return out


def summarize(unit,meta,arrays,y,plan):
    def data(key):
        return arrays[unit.name+'__'+key]
    ids=data('ids_H')
    if y.shape!=ids.shape or not np.isin(y,[0,1]).all():
        raise ValueError('Label grant and evaluation roster differ')
    ranges={'all':np.arange(len(y))}
    if unit.dataset=='mol' and unit.case=='H3':
        ranges['Q5']=data('q5_H')
    row={}
    for pool,ix in ranges.items():
        results={}
        for name in methods(plan):
            cfg=meta['methods'][name]
            tie=arrays.get(unit.name+'__'+name+'__tie_H')
            results[name]=metrics(unit,y[ix],ids[ix],data('sizes_H')[ix],data(name+'__H')[ix],
                                  data(name+'__log_H')[ix],data(name+'__call_H')[ix],cfg['threshold'],
                                  cfg['calibrated'],tie[ix] if tie is not None else None)
        row[pool]=dict(n=len(ix),positive=int(y[ix].sum()),metrics=results)
    return row
