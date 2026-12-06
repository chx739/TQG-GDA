"""bfn4jet CPU assertions exercised by base pytest subprocess tests."""
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from s10b_coarse import contract,contract_undirected,mmd2
from s10b_graphs import Graphs,coarse_arrays,embeddings,encode,initial,logits,pack
from s10b_io import PLAN,load
from s10b_models import configure,new_model
from s10b_tta import (Recovery,adapt,assert_frozen,eata_filter,entropy,fisher_penalty,norm_modules,restrict,
                     sam_step,same_bits,snapshot,source_fisher)


def graph(gid,kind):
    n=4+gid%3
    edges=np.array([np.arange(n-1),np.arange(1,n)])
    if gid%2:
        edges=np.column_stack((edges,[0,n-1]))
    if kind=='mut':
        x=np.eye(4,dtype=np.float32)[(np.arange(n)+gid)%4]
        b=(np.arange(edges.shape[1])%3)[:,None]
    else:
        edges=np.column_stack((edges,edges[::-1]))
        if kind=='full_gine':
            x=np.zeros((n,9),dtype=np.int64)
            b=np.zeros((edges.shape[1],3),dtype=np.int64)
        else:
            x=np.zeros((n,1),dtype=np.int64)
            b=np.zeros((edges.shape[1],1),dtype=np.int64)
        x[:,0]=(np.arange(n)+gid)%6+5
        b[:,0]=np.tile(np.arange(edges.shape[1]//2)%3,2)
    return x,edges,b.astype(np.int64)


def meta(kind):
    return dict(kind=kind,seed=3405,width=64 if kind=='mut' else 128,backbone='pyg_gin_layernorm',
                readout='mean_max_concat',preprocessing=dict(input_dim=4,num_edge_types=3,
                                                            typed_edges=True,num_classes=2))


def fixtures(kind,ids=np.arange(4)):
    model=new_model(meta(kind),'cpu')
    raw=pack(ids,(graph(i,kind) for i in ids))
    return model,Graphs(raw,'cpu')


def test_affine():
    cfg=load(PLAN)['adapt']|dict(entropy_multiple=1.1,epochs=[1],batch_size=4,collapse_batches=99,sar_floor=0.)
    for kind in ('mut','full_gine','strict_gine'):
        model,graphs=fixtures(kind)
        before=snapshot(model)
        batch,_=graphs.batch(np.arange(4))
        for method in ('tent','eata','sar'):
            m=deepcopy(model)
            fisher={k:torch.ones_like(v) for k,v in restrict(m,kind).items()} if method=='eata' else None
            state,diag=adapt(m,kind,graphs,np.arange(4),method,cfg,42,fisher)[1]
            assert len(diag['affine_names'])==8 and len(norm_modules(m,kind))==4
            assert diag['ln_delta_norm']>0
            assert all(same_bits(v,before[k]) for k,v in state.items() if k not in diag['affine_names'])
        m=deepcopy(model)
        p=restrict(m,kind)
        with torch.no_grad():
            m.head.bias[0].add_(1.)
        try:
            assert_frozen(m,before,p)
        except ValueError:
            pass
        else:
            raise AssertionError('Frozen head mutation accepted')


def test_fisher():
    for kind in ('mut','full_gine','strict_gine'):
        model,graphs=fixtures(kind)
        batch,_=graphs.batch(np.arange(4))
        y=torch.tensor([0,1,0,1])
        bound,num=source_fisher(model,kind,[(batch,y)])
        assert num==len(y)
        p=restrict(model,kind)
        expected={k:torch.zeros_like(v,dtype=torch.float64) for k,v in p.items()}
        ce=F.cross_entropy(logits(model,batch,kind),y,reduction='none')
        for loss in ce:
            grads=torch.autograd.grad(loss,list(p.values()),retain_graph=True)
            for k,g in zip(p,grads,strict=True):
                expected[k]+=g.double().square()/len(y)
        for k in expected:
            torch.testing.assert_close(expected[k],bound[k],rtol=3e-5,atol=2e-8)
        st=snapshot(model)
        assert fisher_penalty(p,st,bound)==0
        k=max(p,key=lambda k:bound[k].sum())
        with torch.no_grad():
            p[k].add_(.5)
        torch.testing.assert_close(fisher_penalty(p,st,bound),bound[k].sum()/4,rtol=1e-6,atol=1e-10)


def test_eata():
    z=torch.tensor([[10.,-10.],[.01,0.],[-10.,10.],[8.,-8.]])
    h=entropy(z)
    cut=.4*np.log(2)
    keep,s,num=eata_filter(z,h,torch.tensor([1.,0.]),cut,.99,.9)
    assert num==3 and keep.tolist()==[False,False,True,False]
    torch.testing.assert_close(s,torch.tensor([.9,.1]))
    no,empty,nn=eata_filter(z[[1]],h[[1]],None,cut,.99,.9)
    assert nn==0 and not no.any() and empty is None


def test_sar():
    p=torch.nn.Parameter(torch.tensor(1.))
    opt=torch.optim.SGD([p],lr=.1,momentum=.9)
    seen=[]
    def fwd():
        seen.append(float(p.detach()))
        return torch.stack((p,p.new_tensor(0.)))[None,:]
    h=entropy(fwd())
    cfg=load(PLAN)['adapt']
    count,val,norm=sam_step(fwd,h,torch.tensor([True]),{'p':p},opt,cfg,1.)
    assert count==1 and 0<val<1 and norm>0
    assert abs(abs(seen[1]-seen[0])-cfg['sam_rho'])<1e-6
    reference=torch.nn.Parameter(torch.tensor(seen[1]))
    loss=entropy(torch.stack((reference,reference.new_tensor(0.)))[None,:]).mean()
    g=torch.autograd.grad(loss,reference)[0]
    torch.testing.assert_close(p.detach(),torch.tensor(1.)-.1*g)
    model,_=fixtures('mut')
    step=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9)
    before=snapshot(model)
    affine=restrict(model,'mut')
    param=next(iter(affine.values()))
    param.sum().backward()
    step.step()
    r=Recovery()
    assert not r.track(1e-8,None,cfg)
    assert not r.track(1e-8,None,cfg)
    assert r.track(1e-8,None,cfg)
    r.reset(model,step,before)
    assert not step.state and r.resets==1
    assert all(same_bits(v,before[k]) for k,v in model.state_dict().items())
    assert r.track(.4,.03,cfg)
    # At the second pass the mask can be empty. Origin is restored bitwise.
    before_p=p.detach().clone()
    result=sam_step(fwd,entropy(fwd()),torch.tensor([True]),{'p':p},opt,cfg,0.)
    assert result[0]==0 and same_bits(p,before_p)


def test_coarse():
    e=np.array([[0,1,2,3,4,0],[1,2,3,4,5,5]])
    for fn in (contract,contract_undirected):
        a,b=fn(6,e,.5),fn(6,e[:,::-1],.5)
        assert a.count==3 and np.array_equal(a.membership,b.membership)
        assert set(a.membership)==set(range(3)) and (a.edges[0]!=a.edges[1]).all()
        seen={0}
        for _ in range(a.count):
            for i,j in a.edges.T:
                if i in seen or j in seen:
                    seen.update((i,j))
        assert len(seen)==a.count
        single=fn(3,np.array([[1,0],[2,1]]),.5)
        assert np.array_equal(single.edges,np.array([[1,0],[2,1]]))
    for kind in ('mut','full_gine','strict_gine'):
        model,orig=fixtures(kind)
        ids=np.arange(4)
        d=orig.d|dict(train_ids=ids)
        d.update(coarse_arrays(d,ids,[.5,.7],kind=='mut'))
        raw,coarse=Graphs(d,'cpu').batch(ids,2)
        z,small=embeddings(model,raw,kind,coarse)
        x,bonds=initial(model,raw,kind)
        canonical=encode(model,x,bonds,raw.edges,raw.counts,raw.graph,kind)
        torch.testing.assert_close(canonical,z,atol=1e-6,rtol=1e-5)
        total=sum(mmd2(z,h,[.25,.5,1.,2.,4.],1e-6) for h in small)
        assert total>0
        total.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    rng=torch.Generator().manual_seed(9)
    x=torch.randn((16,8),generator=rng,dtype=torch.float64).requires_grad_()
    assert mmd2(x,x.clone(),[.25,.5,1.,2.,4.],1e-6)==0.
    diff=mmd2(x,x.detach()+1,[.25,.5,1.,2.,4.],1e-6)
    diff.backward()
    assert diff>0 and torch.isfinite(x.grad).all()


if __name__=='__main__':
    import sys
    configure('cpu')
    actions={'affine':test_affine,'fisher':test_fisher,'eata':test_eata,'sar':test_sar,'coarse':test_coarse}
    for name in (sys.argv[1:] or list(actions)):
        actions[name]()
        print('CHECK',name,flush=True)
