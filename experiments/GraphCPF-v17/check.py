"""CPU smoke tests; only synthetic graphs. No real datasets/targets."""
import numpy as np,torch
from src import model17 as a, backbone_v3 as b, methods_v3 as m, pipeline_v3 as p, adapt17
from src.settings17 import GRID,PRIMARY,recipe
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng(781)
def graphs(n,config):
    out=[]
    for i in range(n):
        size=5+i%7
        u=np.arange(size); v=np.roll(u,1)
        if i%2==0:
            u=np.r_[u,0]; v=np.r_[v,2]
        g=dict(x=rng.integers(config[0],size=size),edges=np.stack((np.r_[u,v],np.r_[v,u])))
        if config[2]: g['cont']=rng.standard_normal((size,1))
        if config[1]: g['edge_type']=np.tile(rng.integers(config[1],size=len(u)),2)
        out.append(g)
    return out
def features(g):
    a1={k:v.tolist() for k,v in g.items()}
    g['summary']=np.array(m.summary(a1))
    g['motifs']=m.motifs(a1); g['local']=m.local_counts(a1)
    return g
def test(cfg):
    gs=graphs(30,cfg); tt=graphs(27,cfg)
    y=np.arange(len(gs))%2
    key=('fixture',0,'oof',1,0)
    for kind in ('target','source','perm'):
        pa=a.problem(b,gs,y,tt,cfg,key[:4],.35,kind)
        assert pa[0][2].shape[0]==(len(gs) if kind=='source' else len(tt))
    pack=torch.tensor(pa[0][2])
    z0=torch.zeros(len(tt),requires_grad=True)
    eq=pack.clone(); eq[:,2]=eq[:,1]
    assert torch.autograd.grad(a.loss(z0,eq),z0)[0].abs().max()==0
    assert torch.autograd.grad(a.loss(z0,pack),z0)[0].abs().max()>1e-9
    # Modifying hidden categories must leave visible context untouched.
    cuts=np.array([-.5,0.,.5]) if cfg[2] else None
    def get(v):return a.view(v,list(a.tokens(v,cfg,cuts)),.35,np.random.default_rng(1))
    view=get(tt)
    other=[]
    for g,mask in zip(tt,view.masks):
        g={k:v.copy() for k,v in g.items()};g['x'][mask]=(g['x'][mask]+1)%cfg[0]
        if cfg[2]:g['cont'][mask]+=12.
        other.append(g)
    assert np.allclose(get(other).context,view.context) and not np.allclose(get(other).answer,view.answer)
    net,stats=b.train(gs,y,cfg,'cpu',1,51)
    x=b.encode(net,gs,stats,'cpu')[0]
    scale,w=b.head(x,y)
    snap={k:t.clone() for k,t in net.state_dict().items()}
    def adapt(dest,kind):
        net.load_state_dict(snap)
        a.train(b,net,dict(w=w,stats=stats,scale=scale),gs,y,dest,cfg,'cpu',key,recipe(e=2,kind=kind),{})
        return b.encode(net,gs,stats,'cpu')[0].copy()
    clean=adapt(tt,'target')
    assert all(torch.equal(v,snap[k]) for k,v in net.state_dict().items() if not k.startswith(('layers.1.','layers.2.')))
    assert np.isfinite(clean).all() and np.max(abs(x-clean))>1e-7
    assert np.array_equal(clean,adapt(tt,'target'))
    alt=graphs(len(tt),cfg)
    assert not np.allclose(clean,adapt(alt,'target'))
    assert np.array_equal(adapt(tt,'source'),adapt(alt,'source'))
    print('CPU feature, target dependence, source control, reproducibility OK',cfg)
if __name__=='__main__':
    for cfg in [(3,0,True),(14,3,False),(37,0,False)]: test(cfg)
    assert PRIMARY in GRID and len(p.METHODS)==4+3*len(GRID)
    assert len(p.DATA) in (1,3)
    print('CPU synthetic checks OK')
