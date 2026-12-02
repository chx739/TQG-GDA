"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

from response_size import ALPHAS, A, B, CELA, HERE, WARNING, pair_change, prediction, read, response, seal, sha, target_labels


def twice_credit(s, pos, neg):
    return (np.sign(s[pos,None] - s[neg][None,:])+1).astype(np.int8)


def frequencies(rng, count, draws):
    # Each row corresponds to 'count' independent draws with replacement.
    chosen = rng.integers(count, size=(draws,count))
    cell = chosen + count*np.arange(draws)[:,None]
    return np.bincount(cell.ravel(),minlength=draws*count).reshape(draws,count)


def boot(y, scores, baseline, repetitions):
    pos,neg = np.flatnonzero(y),np.flatnonzero(y==0)
    denom = 2*len(pos)*len(neg)
    base_credit = twice_credit(baseline,pos,neg)
    matrices={name:csr_matrix(twice_credit(s,pos,neg)-base_credit,dtype=np.float64) for name,s in scores.items()}
    draws = {name:[] for name in scores}
    rng = np.random.default_rng(3405)
    for start in range(0,repetitions,128):
        n=min(128,repetitions-start)
        cp=frequencies(rng,len(pos),n)
        cn=frequencies(rng,len(neg),n)
        for name,mat in matrices.items():
            values=np.einsum('ij,ij->i',cp,(mat@cn.T).T)/denom
            draws[name].extend(values.tolist())
    out={}
    for name, mat in matrices.items():
        point=float(mat.sum()/denom)
        assert abs(point-pair_change(y,baseline,scores[name])["delta_roc_auc"])<1e-14
        out[name]=dict(delta_auc=point,percentile_95_ci=np.quantile(draws[name],[.025,.975]).tolist())
    return out


def main():
    if read(B/'FROZEN.json')!=seal(): raise ValueError("Invalid original joint freeze")
    roles=read(A/"data/roles.json"); lab=target_labels(roles)
    out=dict(notice=WARNING,method='Paired class-stratified graph bootstrap percentile CI; fixed models and fitted eta, conditional on this seed and split, unadjusted for scale multiplicity',repetitions=2000,seed=3405,roles={})
    for role in ("H0_H","H3_H"):
        ids=roles[role]
        y=np.array([lab[i] for i in ids])
        with np.load(HERE/"cache"/(role+".npz")) as c:
            assert np.array_equal(c["gid"],ids)
            hat=read(CELA/"adaptation"/(role.removesuffix("_H")+".json"))['eta']
            ss,*_=response(c['rho'],c['m'],c['g']+c['ell'],hat)
        zero=np.asarray(read(prediction("zero"))['scores'][role]['score'])
        pos=np.asarray(read(prediction("structural_only"))['scores'][role]['score'])
        assert np.max(np.abs(zero-ss[:,ALPHAS.index(0)]))<1e-8 and np.max(np.abs(pos-ss[:,ALPHAS.index(1)]))<1e-8
        out["roles"][role]=boot(y,{"-1":ss[:,ALPHAS.index(-1)],"+1":pos},zero,2000)
    p=HERE/"sign-uncertainty.json"
    p.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
    print(json.dumps(out['roles']))

if __name__=="__main__":
    main()
