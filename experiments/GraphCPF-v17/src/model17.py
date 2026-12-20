"""Training-only graph attribute completion with a frozen class-conditional source model."""
import numpy as np
from dataclasses import dataclass
from scipy.linalg import cho_factor, cho_solve

@dataclass
class View:
    graphs:list
    masks:list
    context:np.ndarray
    answer:np.ndarray

def tokens(gs, cfg, cuts):
    # Node codes are outcomes, never supplied for masked nodes to the GNN.
    for g in gs:
        n=len(g['x'])
        code=np.eye(cfg[0])[g['x']]
        if cfg[2]:
            code=np.column_stack((code,np.eye(4)[np.searchsorted(cuts,g['cont'][:,0],side='right')]))/np.sqrt(2.)
        degree=np.bincount(g['edges'][1],minlength=n).astype(float)
        u=np.tanh((degree-degree.mean())/max(1.,degree.std()))
        a=np.column_stack((code,code*u[:,None]))/np.sqrt(2.)
        topo=[(degree/(degree+3.)).mean(),u.std()]
        if cfg[1]:
            topo.extend(np.bincount(g['edge_type'],minlength=cfg[1])/max(1,len(g['edge_type'])))
        yield a,np.asarray(topo)

def view(gs,feats,rate,rng):
    masks=[]; ctx=[]; ans=[]
    for a,topo in feats:
        n=len(a)
        mask=np.zeros(n,bool)
        mask[rng.permutation(n)[:max(1,min(n-1,int(np.floor(n*rate+.5))))]]=True
        visible=a[~mask].mean(0) if not mask.all() else np.zeros(a.shape[1])
        # Center topology is known. No hidden labels or withheld attributes in ctx.
        masks.append(mask)
        ctx.append(np.r_[visible,topo])
        ans.append(a[mask].mean(0))
    return View(gs,masks,np.stack(ctx),np.stack(ans))

def experts(a,b,y,loo=False):
    # Shared and signed interaction ridge; exact row-deletion for a source control
    # conditional on the label-free normalization and the original ridge penalties.
    if loo and b is not a:
        raise ValueError("LOO expects the same ordered source view")
    n=len(y)
    mu=a.context.mean(0)
    sd=np.maximum(.1,a.context.std(0))
    def design(v):
        z=np.clip((v.context-mu)/sd,-3,3)/np.sqrt(len(sd))
        return np.column_stack((np.ones(len(z)),z))
    x=design(a); t=design(b); d=x.shape[1]
    Z=np.column_stack((x,x*(2*y[:,None]-1)))
    reg=np.r_[.0001,np.full(d-1,.025),.025,np.full(d-1,.10)]
    inv=cho_solve(cho_factor(Z.T@Z+n*np.diag(reg)), Z.T)
    w=inv@a.answer
    if loo:
        resid=(a.answer-Z@w)/np.maximum(1.e-10,1.-np.einsum('nd,dn->n',Z,inv))[:,None]
    def evaluate(sign):
        g=np.column_stack((t,sign*t))
        q=g@w
        if loo:
            q-=np.einsum('nd,dn->n',g,inv)[:,None]*resid
        return q
    return evaluate(-1),evaluate(1)

def problem(bk,gs,y,target,cfg,key,mask,kind):
    # One pack per source fold. No source held-out graphs, no target labels.
    src=(kind=='source')
    dst=gs if src else target
    cuts=np.quantile(np.concatenate([g['cont'][:,0] for g in gs]),[.25,.5,.75]) if cfg[2] else None
    fs=list(tokens(gs,cfg,cuts))
    ft=fs if src else list(tokens(dst,cfg,cuts))
    yy=np.random.default_rng(bk.seed(*key,0,'permute')).permutation(y) if kind=='perm' else y
    data=[]
    for j in range(4):
        rng=np.random.default_rng(bk.seed(*key,0,f'mask-{j}'))
        a=view(gs,fs,mask,rng)
        b=a if src else view(dst,ft,mask,rng)
        lo,hi=experts(a,b,yy,loo=src)
        pack=np.stack((b.answer,lo,hi),axis=1).astype('f4')
        if not np.isfinite(pack).all(): raise ArithmeticError('invalid expert')
        data.append((a.masks,b.masks,pack))
    return data

def loss(logits,pack):
    hidden,q0,q1=pack.unbind(1)
    d=q1-q0
    p=logits.sigmoid()[:,None]
    return .5*((q0+p*d-hidden).square().sum(1)/(.04+d.square().sum(1))).mean()

def train(bk,net,init,gs,y,target,cfg,device,key,recipe,cache):
    import torch
    from torch.nn import functional as F
    kind=recipe['kind']; rate=recipe['mask']; steps=recipe['epochs']
    dst=gs if kind=='source' else target
    # Same steps across arms. Only target cardinality sets the common budget.
    count=max((len(gs)+63)//64,(len(target)+63)//64)
    group=(key[2],key[3])
    ck=(group,rate,kind)
    if ck not in cache:
        cache[ck]=problem(bk,gs,y,dst,cfg,key[:4],rate,kind)
    pools=cache[ck]
    net.requires_grad_(False).eval()
    for layer in net.layers[1:]:
        layer.requires_grad_(True)
    ws=[v for v in net.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW(ws,lr=recipe['lr'],weight_decay=1e-4)
    ref=torch.as_tensor(init['w'],device=device,dtype=torch.float32)
    scale=float(init['scale'])
    def score(b,mask=None):
        h=net.nodes(b.x)
        if net.cont is not None:
            h=h+net.cont(b.cont)
        if mask is not None:
            h=h.masked_fill(mask[:,None],0.)
        edge=net.edge(b.edge_type) if net.edge is not None else None
        blocks=[]
        for layer in net.layers:
            h=bk.block(layer,h,b.edges,edge)
            blocks.append(bk.pool(h,b.graph,b.sizes))
        return torch.cat(blocks,1)@ref[:-1]/scale+ref[-1]
    rngS=np.random.default_rng(bk.seed(*key,'v17-source'))
    rngT=np.random.default_rng(bk.seed(*key,'v17-aux'))
    def indices(rng,n):
        if n<count: raise ValueError("too few graphs for matched batches")
        while True:
            yield from np.array_split(rng.permutation(n),count)
    sidx=indices(rngS,len(gs)); tidx=indices(rngT,len(dst))
    total=steps*count
    for it in range(total):
        I=next(sidx); J=next(tidx)
        a,b,pack=pools[(it//count)%len(pools)]
        src=bk.batch(bk.subset(gs,I),init['stats'],device)
        labels=torch.as_tensor(y[I],device=device,dtype=torch.float32)
        def hidden(m,idx):
            return torch.as_tensor(np.concatenate(bk.subset(m,idx)),device=device)
        s0=score(src)
        sm=score(src,hidden(a,I))
        ce=.5*(F.binary_cross_entropy_with_logits(s0,labels)+F.binary_cross_entropy_with_logits(sm,labels))
        dest=bk.batch(bk.subset(dst,J),init['stats'],device)
        tm=score(dest,hidden(b,J))/2.
        aux=loss(tm,torch.as_tensor(pack[J],device=device))
        optimizer.zero_grad(set_to_none=True)
        (ce+recipe['weight']*aux).backward()
        torch.nn.utils.clip_grad_norm_(ws,1.,error_if_nonfinite=True)
        optimizer.step()
    return net.eval().requires_grad_(False)
