"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION.

Full-panel and truly out-of-fold empirical BCE oracles. A nonlinear supervised
fit is a measured attainable score, not a mathematically proven ranking maximum.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import time
import sys

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
from sklearn.model_selection import StratifiedKFold

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from b_score import seal, target_labels
from phase_a import read, RUN as A

B=HERE.parent/'results/b-3405-native'
WARNING='DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION'
BASIS=helmert(10).T
LAMBDAS=(.1,.01,.001,0.)
VOID=C.c_void_p
def ptr(a):
    return a.ctypes.data_as(VOID)


class Panel:
    def __init__(self,domain,device):
        with np.load(HERE/'cache'/f'{domain}.npz') as data:
            rho=np.ascontiguousarray(data['rho'],dtype=np.float64)
            z=np.ascontiguousarray(data['g']+data['ell'],dtype=np.float64)
            self.gid=data['gid'].tolist()
            off=np.asarray(np.r_[0,np.repeat(data['m'],8).cumsum()],dtype=np.int64)
        self.library=C.CDLL(str(HERE/'oracle_kernel.so'))
        self.library.create.argtypes=[C.c_int,C.c_int,C.c_longlong,VOID,VOID,VOID,C.POINTER(VOID)]
        self.library.evaluate.argtypes=[VOID,VOID,VOID]
        self.handle=VOID()
        if (z.shape!=(len(self.gid),8) or rho.shape!=(off[-1],2,10)
                or not np.isfinite(rho).all() or (rho<0).any()
                or not np.allclose(rho.sum(2),1.,atol=1e-12,rtol=0)):
            raise ValueError('Invalid component-conditional probabilities')
        assert self.library.create(device,len(z),len(rho),ptr(rho),ptr(z),ptr(off),C.byref(self.handle))==0
        self.last=None
        self.values=np.empty((len(z),11),dtype=np.float64)

    def evaluate(self,eta):
        eta=np.ascontiguousarray(eta,dtype=np.float64)
        if self.last is None or not np.array_equal(eta,self.last):
            if self.library.evaluate(self.handle,ptr(eta),ptr(self.values)) or not np.isfinite(self.values).all():
                raise FloatingPointError('Invalid CUDA frozen-panel forward/Jacobian')
            self.last=eta.copy()
        return self.values[:,0],self.values[:,1:]


def metrics(y,s):
    prec,rec,_=precision_recall_curve(y,s)
    return dict(roc_auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),
                pr_auc=float(auc(rec,prec)),nll=float(np.logaddexp(0.,np.where(y==1,-s,s)).mean()))


def fit(panel,y,it,initial,biased,balanced,lam,limit):
    labels=y[it]; ratio=(len(it)-labels.sum())/labels.sum() if balanced else 1.
    weights=np.where(labels,ratio,1.)/len(it)
    def fun(x):
        eta=x[:9]@BASIS.T
        s,j=panel.evaluate(eta)
        logits=s[it]+(x[9] if biased else 0.)
        ce=np.logaddexp(0.,np.where(labels==1,-logits,logits))
        val=weights@ce+.5*lam*(x[:9]@x[:9])
        err=weights*(expit(logits)-labels)
        grad=(err@j[it])@BASIS+lam*x[:9]
        return val, np.r_[grad,err.sum()] if biased else grad
    res=minimize(fun,initial,jac=True,method='L-BFGS-B',
                options=dict(maxiter=limit,gtol=1e-6,ftol=1e-10,maxls=30))
    val, grad=fun(res.x)
    eta=res.x[:9]@BASIS.T; nu=float(res.x[9]) if biased else 0.
    scores=panel.evaluate(eta)[0].copy()+nu
    return res.x,scores,dict(eta=eta.tolist(),nu=nu,objective=float(val),success=bool(res.success),
            stop=str(res.message),iterations=int(res.nit),evaluations=int(res.nfev),
            gradient_inf_norm=float(abs(grad).max()),train_pos_weight=float(ratio))


def run(domain,device,limit):
    start=time.time()
    if read(B/'FROZEN.json')!=seal():
        raise RuntimeError('Registered frozen model hashes differ')
    roles=read(A/'data/roles.json')
    panel=Panel(domain,device)
    if panel.gid!=roles[domain]:
        raise RuntimeError('Oracle cache role order mismatch')
    ymap=target_labels(roles)
    y=np.array([ymap[k] for k in panel.gid],dtype=np.int64)
    fitfile=read(B/'models/cela/adaptation'/f'{domain[:2]}.json')
    if len(set(fitfile['components']))!=1:
        raise ValueError('Expected one identifiable component')
    hat=np.array(fitfile['eta'])
    frozen={}
    for name,eta in [('zero',np.zeros(10)),('structural_only',hat)]:
        v=read(B/'models/cela'/name/'predictions.json')['scores'][domain]
        s=panel.evaluate(eta)[0]
        delta=float(np.max(np.abs(np.array(v['score'])-s)))
        if v['ids']!=panel.gid or delta>1e-8:
            raise ArithmeticError(f'Frozen anchor {name} disagreement {delta}')
        frozen[name]=delta
    # Directional finite difference of the analytic graph-logit Jacobian.
    delta=1e-5; u=BASIS[:,0]; eta=hat*.7
    analytic=panel.evaluate(eta)[1]@u
    numerical=(panel.evaluate(eta+delta*u)[0].copy()-panel.evaluate(eta-delta*u)[0].copy())/(2*delta)
    fd_error=float(np.max(np.abs(analytic-numerical)))
    if fd_error>1e-6:
        raise ValueError(f'Analytic gradient differs on finite-difference probe: {fd_error}')
    ids=np.arange(len(y))
    splits=[(ids,ids),*StratifiedKFold(5,shuffle=True,random_state=3405).split(ids,y)]
    which=np.empty(len(y),dtype=int)
    for i,(_,test) in enumerate(splits[1:]): which[test]=i+1
    output=dict(warning=WARNING,domain=domain,fold_seed=3405,fold_ids=which.tolist(),graph_ids=panel.gid,
                ridge='lambda*||eta||^2/2; nu unpenalized; ordinary mean per graph; balanced weights neg/pos on train fold positives, divided by number of train graphs',
                optimizer='L-BFGS in an orthonormal Helmert basis; warm starts follow descending lambda on same training fold only',
                model='log-odds of mean over eight per-order posteriors plus optional global nu',
                frozen_max_errors=frozen,jacobian_finite_difference_max_error=fd_error,eta_hat=hat.tolist(),eta_hat_l2=float(np.linalg.norm(hat)),
                fits=[])
    file=HERE/f'oracle_{domain}.json'
    work={(balanced,biased,i):np.zeros(9+biased) for balanced in (False,True) for biased in (False,True) for i in range(6)}
    # Strong-to-weak continuation keeps every starting point independent of labels in its held-out fold.
    for lam in LAMBDAS:
        for balanced in (False,True):
            for biased in (False,True):
                oof=np.full(len(y),np.nan)
                folds=[]
                for f,(it,test) in enumerate(splits):
                    key=(balanced,biased,f)
                    work[key],s,info=fit(panel,y,it,work[key],biased,balanced,lam,limit)
                    if f==0:
                        full=metrics(y,s); fullfit=info
                    else:
                        oof[test]=s[test]
                        folds.append(dict(fold=f,train_graphs=len(it),validation_graphs=len(test),**info))
                eta=np.array(fullfit['eta'])
                rec=dict(mode='eta_nu' if biased else 'eta',weight='balanced' if balanced else 'ordinary',
                         full=full,oof=metrics(y,oof),folds=folds,full_fit=fullfit,eta=eta.tolist(),nu=fullfit['nu'],
                         eta_l2=float(np.linalg.norm(eta)),cos_hat=float((eta@hat)/(np.linalg.norm(eta)*np.linalg.norm(hat))) if np.any(eta) else None,
                         oof_scores=oof.tolist(),success=fullfit['success'] and all(r['success'] for r in folds)); rec['lambda']=lam
                output['fits'].append(rec)
                output['elapsed_seconds']=time.time()-start
                tmp=file.with_suffix('.tmp')
                tmp.write_text(json.dumps(output,allow_nan=False,ensure_ascii=False))
                tmp.replace(file)
                print(domain,lam,rec['weight'],rec['mode'],rec['oof'],[fullfit['iterations'],*[r['iterations'] for r in folds]],round(output['elapsed_seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('domain',choices=('H0_H','H3_H'));p.add_argument('device',type=int)
    p.add_argument('--limit',default=150,type=int);args=p.parse_args()
    run(args.domain,args.device,args.limit)
