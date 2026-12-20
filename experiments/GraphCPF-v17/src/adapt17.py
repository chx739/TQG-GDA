"""V17 adaptation and the unmodified V3 post-training rules."""
import io
import numpy as np
from . import model17 as aux
from . import methods_v3 as m
from .settings17 import GRID,PRIMARY

PRE='v3_pre'
EXTRA=tuple([PRE+'/fixed','v3_direct/fixed']+[name+suffix+'/fixed' for name in GRID for suffix in ('','_pre','_direct')])

def deploy(key,graphs,y,config,device,bank,target,t,load):
    from . import backbone_v3 as bk
    import torch
    # Run V3 once. Additional unshifted scores are calculated inside m.predict.
    base=list(bk.deploy(key,graphs,y,config,device,bank,target,t,load))
    for j,p,d in base:
        d['v17']={}
    for name,recipe in GRID.items():
        print('V17',key,t,name,flush=True)
        ranks={}
        def raw(role,j,statuses):
            group=f"{role}-{j}"
            split=bank['plan'][group].copy()
            R,V=split['R'],split['held']
            rr=bk.subset(graphs,R)
            valid=bk.subset(graphs,V)
            members=[]; ranks[group]=0; cache={}
            for mi in range(6):
                ky=(*key,role,j,mi)
                with np.load(io.BytesIO(load(f"{group}-{mi}.npz")),allow_pickle=False) as npz:
                    init={n:npz[n] for n in npz.files if n.startswith('net.') or n in ('w','scale','stats')}
                net=bk.Backbone(*config)
                net.load_state_dict({n[4:]:torch.from_numpy(z) for n,z in init.items() if n.startswith('net.')})
                net.to(device)
                net=aux.train(bk,net,init,rr,y[R],target,config,device,ky,recipe,cache)
                data=bk.refit(config,device,ky,rr+valid,y[R],net,init['stats'])
                if not all(np.isfinite(z).all() for z in data.values()) or data['solver_status'].any():
                    raise ArithmeticError('invalid adapted parameters')
                ranks[group]+=int(data['P'].shape[1]>=2)
                members.append(bk.replay(config,device,ky,data,target,t))
            offsets=np.stack([a['offset'] for a in members])
            split['theta']=m.answer_weights(m.transform(rr,split['dictionary']),m.expit(m.e6(offsets)),y[R]).tolist()
            result=m.branches(members,valid+target,y[R],len(target),statuses,split)
            if not np.isfinite(result).all():raise ArithmeticError('V17 branch')
            return np.asarray(V,int),result
        statuses=[]; folds=[]; uu=[]
        oof=np.empty((len(y),6))
        for j in range(5):
            V,rows=raw('oof',j,statuses)
            folds.append(V); oof[V]=rows[:len(V)]
            uu.append(rows[len(V):,1])
        m.validate_folds(folds,len(y))
        scales=[m.temperature(oof[:,i],y) for i in (0,1,5)]
        prior=m.bbse(m.expit(oof[:,1]*scales[1]),m.expit(np.stack(uu)*scales[1]),y,folds)
        b,bu=np.empty((2,len(y))); M=np.empty((len(y),5))
        for j,V in enumerate(folds):
            omitted=bank['plan'][f'oof-{j}']['local']['beta'] is None
            b[V],bu[V],M[V]=m.design(oof[V],scales,omitted)
        size=lambda gs:np.array([len(g['x']) for g in gs])
        mass=m.size_weights(size(graphs),size(target),folds,y)
        weights,err={},{}
        for method,cols in m.ACTIVE.items():
            weights[method],err[method]=m.fusion(b,bu,M,y,folds,cols,mass,statuses)
        common=dict(temperatures=scales,weights=weights,standard_errors=err,
                    prior=prior,oof_solvers=statuses)
        for j,p,d in base:
            final=[]
            _,rows=raw('final',j,final)
            omitted=bank['plan'][f'final-{j}']['local']['beta'] is None
            pred,changes=m.predict(rows,scales,weights,prior,omitted)
            p[name+'/fixed']=pred[m.STACK+'/fixed']
            p[name+'_pre/fixed']=pred[PRE+'/fixed']
            p[name+'_direct/fixed']=pred['v3_direct/fixed']
            d['v17'][name]=dict(**common,changes=changes,final_solvers=final,ranks=ranks)
    yield from base
