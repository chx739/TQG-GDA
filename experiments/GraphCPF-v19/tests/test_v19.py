"""Only generated graphs. No benchmark reads. No approval generation."""
import copy
import csv
import io
import math
import tempfile
from pathlib import Path
import numpy as np
import torch
import models
from models import Frozen, Batch, GINE, deterministic
from config import Method, keys, students, FROZEN, FOLDS, WIDTH
from data import Raw
from features import structure,SourceEncoder
from eval_metrics import calculate
from ledger import Job,check_fits
from storage import encode
from diagnostics import validate_fit
from v19 import (adapt,make_episode,profiled,sketch,joint,routing_terms,reference,
                 update,encode as neural_encode, apply_norm)


def synthetic(n,seed):
    rng=np.random.default_rng(seed)
    graphs=[]
    for i in range(n):
        m=int(rng.integers(5,12))
        pairs=[(v,(v+1)%m) for v in range(m)]+[(0,j) for j in range(2,3+i%2)]
        edges=[[x,y] for u,v in pairs for x,y in ((u,v),(v,u))]
        x=rng.choice([-8,3,5,100],m).tolist()
        x[0]=3 if i%2 else 5
        graphs.append(Raw(i,x,edges,np.repeat(rng.choice([4,17],len(pairs)),2).tolist(),
                          rng.normal(size=m).tolist()))
    return graphs


def checked(problem):
    deterministic(3405)
    source,target=([structure(g) for g in problem[k]] for k in (0,1))
    y=np.arange(len(source))%2
    bank,stats=Frozen.fit(source,y,3405,'cpu')
    ep,raw,ix=make_episode(source,target,y,0,bank,3405,'cpu')
    e0=ep.coord(neural_encode(ep.teacher,ep.query),ep.w0,slice(ep.n,None))
    torch.testing.assert_close(e0,ep.coords0[ep.n:],atol=5e-5,rtol=5e-5)
    logits,replay,neural,diag=update(ep,Method('v19',steps=2))
    assert diag['first_target_body_grad']>0 and diag['body_movement']>0
    assert update(ep,Method('stop_body',steps=2))[3]['first_target_body_grad']==0
    assert not np.allclose(update(ep,Method('shuffle_T',steps=2))[0],logits,atol=1.e-7,rtol=1.e-7)
    return bank,stats,ep,(bank.oof,logits,replay,neural,ep.a.cpu().numpy(),raw)


def run(smoke):
    deterministic(3405)
    for name,n in [('quick',6),('main',17),('full',25)]:
        assert len(students(name))==n and students(name)[0]==Method('v19')
        assert len(set(keys(name)))==n+len(FROZEN)
    x=torch.tensor([1.,0.]);y=torch.tensor([0.,1.])
    loss,q=profiled(.3*x+.7*y,x,y,None)
    assert abs(q-.7)<1e-6 and loss<1e-10
    assert profiled(2*x-y,x,y,None)[1]==0.
    assert profiled(2*y-x,x,y,None)[1]==1.
    assert profiled(x,y,y,None)[1]==.5
    a=sketch(torch.randn(10,3));b=sketch(torch.randn(10,4))
    for method in ['marginals','evidence_only']:
        torch.testing.assert_close(joint(a,b,method).mean(0),joint(a.flip(0),b,method).mean(0))
    assert (joint(a,b,'v19').mean(0)-joint(a.flip(0),b,'v19').mean(0)).norm()>.001
    s,t,u=synthetic(40,10),synthetic(22,11),synthetic(6,14)
    for continuous in (False,True):
        for typed in (False,True):
            small=copy.deepcopy(s[:6])
            for k,r in enumerate(small):
                if not continuous:r.attr=None
                if not typed:r.types=None
                if k==0:r.nodes=list(range(len(r.nodes)))
            gs=list(map(structure,small))
            enc=SourceEncoder.fit(gs)
            net=GINE(enc.sizes,WIDTH)
            batch=Batch.pack(list(map(enc.transform,gs)),'cpu')
            assert net(batch).shape==(6,384)
            h=net.node(batch.nodes)+net.attr(batch.attrs)
            for layer in net.layers:
                obs,ref=routing_terms(h,net.edge(batch.types),batch)
                from v19 import pool
                torch.testing.assert_close(pool(obs,batch),pool(ref,batch),rtol=1.e-5,atol=1.e-4)
                h=layer(h+obs)
            assert torch.isfinite(reference(net,batch)).all()
            unknown=structure(Raw(90001,[-4444],[],None,None))
            assert enc.transform(unknown).nodes[0]==0
            assert torch.equal(reference(net,Batch.pack([enc.transform(unknown)],'cpu')),torch.zeros(1,384))
    # Reduce base epochs only in this synthetic process.
    models.EPOCHS=2
    bank,stats,ep,old=checked([s,t,u])
    u[0].nodes[0]=999999
    rec=copy.deepcopy([s,t])
    for graph in rec[0]+rec[1]:
        graph.nodes=[100003-7*v for v in graph.nodes]
        graph.types=[-8*v+1 for v in graph.types]
    for data in ([s,t,u],[s,t],rec):
        new=checked(data)[-1]
        for x,y in zip(old,new,strict=True):
            np.testing.assert_array_equal(x,y)
    print('Synthetic PASS: routing conservation, rotation, categorical relabeling, missing inputs, third domain, OOV, objective, gradient.')
    if not smoke:return
    source,target=list(map(structure,s)),list(map(structure,t))
    y=np.arange(len(s))%2
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'model.npz'
        bank=Frozen.load(path,bank.save(path))
    pred=adapt(bank,source,target,y,3405,'full','cpu')
    expected=bank.predict(source,target,'cpu')[1][:,2]
    np.testing.assert_allclose(pred['methods']['anchor']['z'],expected,rtol=1.e-8,atol=1.e-8)
    np.testing.assert_array_equal(pred['methods']['anchor']['neural'],pred['methods']['raw_gine']['z'])
    from types import SimpleNamespace
    job=Job(SimpleNamespace(profile='full'),'NCI1_edge','adapt',0,1)
    data={}
    for k,row in pred['methods'].items():
        data[k]=row['diagnostics']
        data[k].update(role='adapt',fit_id=job.fit_id(3405,k))
        assert row['z']==row['evidence']
    check_fits(job,3405,data,set(),dict(folds=stats),len(t))
    assert len(encode(pred))>0
    groups=[list(range(len(t))) for i in range(4)]
    truth=[np.arange(len(t))%2 for i in range(4)]
    def read(s,t,k):
        return dict(**pred,unit='NCI1_edge',source=s,target=t) | dict(seed=k)
    # Synthetic checks for all 12 directions and independent recomputation.
    def frame(verify):
        return calculate('NCI1_edge','quick',groups,truth,lambda s,t,k:read(s,t,k) | dict(
            methods={j:pred['methods'][j] for j in keys('quick')}),verify)
    reports=frame(False)
    assert reports==frame(True)
    assert len(list(csv.DictReader(io.StringIO(reports['summary.csv'].decode()))))==len(keys('quick'))
    first=pred['methods']['v19']['diagnostics']['updates']
    print('Synthetic SMOKE PASS:',len(data),'arms',len(first),'folds; mean first target gradient',
          np.mean([z['first_target_body_grad'] for z in first]),'no benchmark results')
