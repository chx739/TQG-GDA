"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION."""
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from oracle import HERE, WARNING, A, B, read, seal, target_labels, Panel, BASIS, metrics


def domain(role,dev):
    roster=read(A/'data/roles.json')
    panel=Panel(role,dev)
    if panel.gid!=roster[role]:raise ValueError('Role mismatch')
    grant=target_labels(roster)
    y=np.array([grant[i] for i in panel.gid]); ids=np.arange(len(y))
    hat=np.asarray(read(B/'models/cela/adaptation'/f'{role[:2]}.json')['eta'])
    radius=np.linalg.norm(hat); oof=np.full(len(y),np.nan); records=[]
    for i,(train,test) in enumerate([(ids,ids),*StratifiedKFold(5,shuffle=True,random_state=3405).split(ids,y)]):
        def obj(x):
            s,j=panel.evaluate((x@BASIS.T)*radius)
            g=((expit(s[train])-y[train])@j[train])@BASIS*(radius/len(train))
            return np.logaddexp(0.,np.where(y[train],-s[train],s[train])).mean(),g
        norm_ball=dict(type='ineq',fun=lambda x:1.-x@x,jac=lambda x:-2*x)
        result=minimize(obj,np.zeros(9),jac=True,method='SLSQP',constraints=[norm_ball],
                        options=dict(ftol=1e-12,maxiter=150))
        if np.linalg.norm(result.x)>1+1e-8:
            raise ValueError('Radius constraint violated')
        eta=(result.x@BASIS.T)*radius
        s=panel.evaluate(eta)[0].copy()
        records.append(dict(fold=i,success=bool(result.success),message=str(result.message),eta=eta.tolist(),
                      eta_l2=float(np.linalg.norm(eta)),cos_hat=float(hat@eta/(radius*np.linalg.norm(eta))),
                      objective=float(result.fun),nit=int(result.nit)))
        if i: oof[test]=s[test]
        else: full=metrics(y,s)
    return dict(radius=float(radius),full=full,oof=metrics(y,oof),all_converged=all(r['success'] for r in records),
                fits=records,oof_scores=oof.tolist(),graph_ids=panel.gid)


if __name__=='__main__':
    if read(B/'FROZEN.json')!=seal():raise ValueError('Joint freeze changed')
    then=time.time()
    out=dict(warning=WARNING,setting='BCE; no nu; theta in closed unit ball, eta = radius * Helmert basis times theta; folds same as main oracle')
    for role in ('H0_H','H3_H'):
        out[role]=domain(role,0)
        print(role,out[role]['oof'],out[role]['full'],out[role]['all_converged'],flush=True)
    out['elapsed_seconds']=time.time()-then
    dest=HERE/'radius-control.json'; tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
