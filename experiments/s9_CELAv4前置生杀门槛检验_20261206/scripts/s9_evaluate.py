"""Post-freeze scores, cross-fitted gates and labelled direction audit."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.model_selection import StratifiedKFold

from s9_io import seed_for
from b_score import pair_change
from residual import order_by
from s8c_eval import score as s6_metrics
from s9_math import Partition,cosine,fit_oracle,logistic
from s9_predict import natural

ORACLE='[DIAGNOSTIC-ORACLE]'
ORACLE_METHODS=('oracle_eta_fusion','oracle_eta_gine','oracle_eta_struct_only')


def evaluate_score(unit,anchor,y,method,record,*,pair_audit=False):
    score=np.asarray(record['score'])
    logits=None if record['logit'] is None else np.asarray(record['logit'])
    if unit.dataset=='mol':
        row=s6_metrics(y,score if logits is None else logits,record['threshold'],logits is not None)
        if logits is not None:
            # Scores retain exact continuous ties, e.g. when adding a constant EM logit shift.
            ranks=s6_metrics(y,score,record['threshold'],False)
            row.update({k:ranks[k] for k in ('roc_auc','average_precision','pr_auc_trapezoid',
                                              'equal_rate_ba','top_source_rate_recall')})
        if pair_audit:
            row['pair_change']={name:pair_change(y,base,score) for name,base in (
                ('fixed_fusion',anchor.h.rank),('gine_raw',anchor.h.gine),('wl_raw',anchor.h.wl))}
        return row
    calls=np.asarray(record['natural'])
    if method in ('wl_raw','gine_raw'):
        ranked=order_by(anchor.h.ids,score)
    elif method in ('fixed_fusion','base_plus_em'):
        ranked=order_by(anchor.h.ids,score,gine=anchor.h.gine)
    elif method=='cela_v4_gine_then_wl':
        ranked=order_by(anchor.h.ids,score,gine=record['secondary'])
    else:
        ranked=order_by(anchor.h.ids,score,rank=anchor.h.rank,gine=anchor.h.gine)
    equal=np.zeros_like(y)
    equal[ranked[:int((anchor.h.gine>0).sum())]]=1
    return dict(auc=float(roc_auc_score(y,score)),natural_acc=float(np.mean(calls==y)),
                natural_ba=float(balanced_accuracy_score(y,calls)),equal_acc=float(np.mean(equal==y)),
                nll=float(logistic(y,logits).mean()) if logits is not None else None,
                brier=float(np.mean((expit(logits)-y)**2)) if logits is not None else None)


def inner_audit(unit,name,y,base,delta,oracle_delta,eta,eta_oracle,plan):
    residual=y-expit(base)
    obs=float(residual@delta/len(y))
    rng=np.random.default_rng(seed_for(plan['controls']['salt'],unit.name,name,'graph'))
    null=np.array([residual@rng.permutation(delta)/len(y) for _ in range(plan['controls']['graph_shuffles'])])
    std=float(null.std(ddof=0))
    return dict(cos_eta=cosine(eta,eta_oracle),cos_delta=cosine(delta,oracle_delta),
                inner=obs,perm_mean=float(null.mean()),perm_std=std,
                perm_z=float((obs-null.mean())/std) if std else None,
                perm_p=float((1+np.count_nonzero(null>=obs))/(len(null)+1)))


def oracle_cv(unit,anchor,a,h,source,blind,y,plan):
    cfg=plan['cv']
    if set(y)!={0,1} or min(np.bincount(y.astype(int)))<cfg['folds']:
        raise ValueError('Both H classes must cover all oracle folds')
    folds=list(StratifiedKFold(cfg['folds'],shuffle=True,random_state=cfg['seed']).split(anchor.h.ids,y))
    fit=blind['proofs']['fit']
    H=np.asarray(fit['H'])
    eta=np.asarray(fit['eta'])
    ph,pa=(Partition.from_compact(c,fit['components']) for c in (h,a))
    train_test=[(ph.subset(tr),ph.subset(te)) for tr,te in folds]
    beta,offset,pi=(source[k] for k in ('beta','intercept','pi_s'))
    offsets=((anchor.h.fusion,anchor.a.fusion),(anchor.h.gine_cal,anchor.a.gine_cal),
             (beta*h.zero+offset,beta*a.zero+offset))
    auc_key='auc' if unit.dataset=='mut' else 'roc_auc'
    rows,audits={},{}
    for method,(base_h,base_a) in zip(ORACLE_METHODS,offsets,strict=True):
        result={}
        for rho in cfg['rho']:
            oof=np.empty(len(y))
            threshold=np.empty(len(y))
            states=[]
            for (tr,te),(ptrain,ptest) in zip(folds,train_test,strict=True):
                values,status=fit_oracle(ptrain,H,base_h[tr],y[tr],beta,rho,plan['eta'])
                oof[te]=base_h[te]+beta*ptest.evaluate(values)[0]
                if unit.dataset=='mol':
                    ref=base_a+beta*pa.evaluate(values)[0]
                    threshold[te]=np.quantile(ref,1-pi)
                states.append(status)
            prediction=dict(score=oof,logit=oof,threshold=threshold if unit.dataset=='mol' else None,
                            natural=natural(oof,anchor.h.fixed_calls,unit.dataset))
            result[f'{rho:g}']=dict(metrics=evaluate_score(unit,anchor,y,method,prediction),folds=states)
        valid=[key for key,r in result.items() if all(s['converged'] for s in r['folds'])]
        best=max(valid,key=lambda r:(result[r]['metrics'][auc_key],float(r))) if valid else None
        rows[method]=dict(grid=result,best=best)
        if method!='oracle_eta_struct_only':
            o,s=fit_oracle(ph,H,base_h,y,beta,cfg['direction_rho'],plan['eta'])
            audits[method]=dict(eta_oracle=o,optimizer=s,**inner_audit(
                unit,method,y,base_h,np.asarray(blind['proofs']['h_delta']),ph.evaluate(o)[0],eta,o,plan))
    return dict(label=ORACLE,cv=rows,directions=audits,test_ids=[h.ids[te] for _,te in folds])


def evaluate_unit(unit,anchor,a,h,source,blind,y,plan):
    scores={name:evaluate_score(unit,anchor,y,name,r,pair_audit=unit.dataset=='mol')
            for name,r in blind['methods'].items()}
    shuffles={}
    for key,rows in blind['shuffled'].items():
        draws=[evaluate_score(unit,anchor,y,key,r,pair_audit=unit.dataset=='mol') for r in rows]
        fields=[k for k in draws[0] if k!='pair_change']
        shuffles[key]=dict(draws=draws,mean={k:float(np.mean([d[k] for d in draws])) if draws[0][k] is not None else None
                                            for k in fields},
                           sd={k:float(np.std([d[k] for d in draws])) if draws[0][k] is not None else None
                               for k in fields})
    return dict(unit=vars(unit),scores=scores,shuffles=shuffles,actual_prior=float(y.mean()),
                diagnostic_oracle=oracle_cv(unit,anchor,a,h,source,blind,y,plan))
