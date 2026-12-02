"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
from b_score import A,B,prediction,read,seal,sha,target_labels
from integrity import WARN,FREEZE,SCORES


def loss(y,z):
    return float(np.mean(np.logaddexp(0, np.where(y==1, -z, z))))


def intercept(y,z,balanced):
    ratio = (len(y)-y.sum())/y.sum() if balanced else 1.
    weight = np.where(y==1,ratio,1.)
    return float(brentq(lambda u: np.mean(weight*(expit(z+u)-y)), -np.max(z)-60., 60.-np.min(z)))


def main():
    assert sha(B/'FROZEN.json')==FREEZE and sha(B/'scores.json')==SCORES and seal()==read(B/'FROZEN.json')
    roles=read(A/'data/roles.json')
    allowed=target_labels(roles)
    raw={m:read(prediction(m))['scores'] for m in ('zero','structural_only','gin','gine_same','wl')}
    with np.load(A/'data/graphs.npz') as z:
        edges=np.diff(z['edge_ptr'])//2
    out=dict(warning=WARN, interpretation="Global bias added to frozen ensemble log-odds. OOF intercepts fitted inside each fold. NLL is ordinary unweighted BCE, in nat/graph.", roles={})
    for role in ('H0_H','H3_H'):
        gids=roles[role]
        y=np.array([allowed[g] for g in gids]); d={}
        folds=list(StratifiedKFold(5,shuffle=True,random_state=3405).split(gids,y))
        for model in ('zero','structural_only'):
            score=np.array(raw[model][role]['score'])
            result=dict(original_nll=loss(y,score))
            for name,balanced in [('BCE',False),('balanced',True)]:
                nu=intercept(y,score,balanced)
                oof=np.empty(len(y)); fs=[]
                for tr,te in folds:
                    v=intercept(y[tr],score[tr],balanced)
                    oof[te]=score[te]+v
                    fs.append(v)
                result[name]=dict(nu=nu, full_nll=loss(y,score+nu),oof_nll=loss(y,oof),fold_nu=fs)
            d[model]=result
        if role=='H3_H':
            buckets=np.array_split(np.lexsort((gids, edges[gids])),5)
            total=y.sum()*(len(y)-y.sum())
            pairs=sum(y[ix].sum()*(len(ix)-y[ix].sum()) for ix in buckets)
            by={}
            for name,scores in raw.items():
                score=np.array(scores[role]['score'])
                within=sum(roc_auc_score(y[ix],score[ix])*y[ix].sum()*(len(ix)-y[ix].sum()) for ix in buckets)
                all_credit=roc_auc_score(y,score)*total
                by[name]=dict(within=float(within/pairs),between=float((all_credit-within)/(total-pairs)))
            d['pair_slices']=dict(within_pairs=int(pairs),between_pairs=int(total-pairs),auc=by)
        out['roles'][role]=d
    (HERE/'fixed_bias.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
