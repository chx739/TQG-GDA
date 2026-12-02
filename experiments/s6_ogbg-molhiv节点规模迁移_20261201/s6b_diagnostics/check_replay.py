"""DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
B = D.parent/'results/b-3405-native'
frozen = json.loads((B/'FROZEN.json').read_bytes())['files']
def protected_read(path, key):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==frozen[key]
    return json.loads(raw)

def graph_odds(z):
    return np.logaddexp.reduce(-np.logaddexp(0.,-z),axis=1)-np.logaddexp.reduce(-np.logaddexp(0.,z),axis=1)


def verify(role):
    ar=np.load(D/'cache'/f'{role}.npz')
    m=ar['m']
    rho=ar['rho']
    z0=ar['g']+ar['ell']
    base=graph_odds(z0)
    result={}
    for mode in (('zero',) if role=='val' else ('zero','structural_only')):
        pred=protected_read(B/'models/cela'/mode/'predictions.json',mode)['scores'][role]
        assert pred['ids']==ar['gid'].tolist()
        if mode=='zero':
            v=base
        else:
            domain=role[:2]
            a=protected_read(B/'models/cela/adaptation'/f'{domain}.json','adaptation_'+domain)
            assert len(set(a['components']))==1
            direction=np.exp(np.array(a['eta'])-max(a['eta']))
            norms=(rho*direction).sum(axis=-1)
            step=np.log(norms[:,0])-np.log(norms[:,1])
            lens=np.repeat(m,8)
            shift=np.zeros(len(lens),dtype=np.float64)
            nonzero=lens>0
            offset=np.r_[0,lens.cumsum()[:-1]]
            shift[nonzero]=np.add.reduceat(step,offset[nonzero])
            v=graph_odds(z0+shift.reshape(-1,8))
        result[mode+'_max_absolute_error']=float(np.max(np.abs(v-np.array(pred['score']))))
        assert result[mode+'_max_absolute_error'] < 1e-8
    result['graphs']=len(m)
    result['orders']=int(len(m)*8)
    return result

if __name__=='__main__':
    results={'warning':__doc__,'certified_roles':{r:verify(r) for r in ('val','H0_H','H3_H')}}
    out=D/'replay-check.json'
    with out.open('x') as fp:
        json.dump(results,fp,indent=2)
    print(results)
