"""Paired routing responses. The evaluation path is the ordinary adapted GINE and kernel."""
from dataclasses import dataclass
from copy import deepcopy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config import (CLIP, BATCH, DEPTH, WIDTH, FOLDS, FROZEN, PLAN, require, students)
from diagnostics import inputs, Usage, architecture
from features import SourceEncoder
from kernel import Kernel
from models import Batch, GINE, weights, deterministic, embedding


def pool(x, b):
    return x.new_zeros((len(b.root_size), x.shape[-1])).index_add(0, b.owner, x)


def routing_terms(h, edges, b):
    src,dst=b.edge_index
    messages=F.relu(h.index_select(0,src)+edges)
    observed=h.new_zeros(h.shape).index_add(0,dst,messages)
    degree=h.new_zeros((len(h),1)).index_add(0,dst,h.new_ones((len(dst),1)))
    mean=pool(observed,b)/pool(degree,b).clamp_min(1.)
    expected=degree*mean.index_select(0,b.owner)
    return observed,expected


@torch.no_grad()
def reference(net, b):
    """Teacher uses the real history at EVERY layer. Only compare the current update."""
    h=net.node(b.nodes)+net.attr(b.attrs)
    edges=net.edge(b.types)
    blocks=[]
    for layer in net.layers:
        observed,expected=routing_terms(h,edges,b)
        actual=layer(h+observed)
        null=layer(h+expected)
        blocks.append(pool(actual-null,b)/b.root_size.square())
        h=actual
    return torch.cat(blocks,1)


def sketch(x):
    """Finite characteristic-function coordinates plus a nonperiodic first component."""
    u=torch.asinh(x)
    return torch.cat((u,torch.sin(.5*u),torch.cos(.5*u),torch.sin(1.5*u),
                      torch.cos(1.5*u)),dim=1)/math.sqrt(5*x.shape[1])


def joint(a,b,key):
    if key=='marginals':
        return torch.cat((a,b),1)
    if key=='evidence_only':
        return b
    return torch.cat((a,b,2.*(a[:,:,None]*b[:,None,:]).flatten(1)),dim=1)


def profiled(x, c0, c1, fixed):
    """Eliminate the common mixture coordinate of a distribution; never a logit offset."""
    v=c1-c0
    length=v.square().sum()
    if fixed is None:
        ratio=(x-c0).dot(v)/length.clamp_min(1e-10)
        q=torch.where(length>1e-10,ratio.clamp(0,1),x.new_tensor(.5)).detach()
    else:
        q=x.new_tensor(fixed)
    return (x-c0-q*v).square().sum(),q


def chunks(graphs,device):
    return tuple(Batch.pack(graphs[i:i+PLAN['chunk']],device) for i in range(0,len(graphs),PLAN['chunk']))


def encode(net,bs):
    return torch.cat([net(b) for b in bs])


def linear_layers(h,coef):
    return (h*coef).view(len(h),DEPTH,WIDTH).sum(-1)


def norm_on(x, floor):
    return x.mean(0),x.std(0,unbiased=False).clamp_min(floor)


def apply_norm(x,stats):
    return (x-stats[0])/stats[1]


@dataclass
class Episode:
    teacher: object
    hold: tuple
    query: tuple
    y: torch.Tensor
    wt: torch.Tensor
    raw_bias: float
    w0: torch.Tensor
    scale: torch.Tensor
    mu: torch.Tensor
    coef: torch.Tensor
    logit_base: torch.Tensor
    coords0: torch.Tensor
    scale_e: tuple
    a: torch.Tensor
    plain: torch.Tensor
    permutation: torch.Tensor
    stats: dict
    pi: float

    @property
    def n(self):
        return len(self.y)

    def coord(self, h, w, ix):
        x=(h-self.mu)/self.scale
        z=x@w+self.logit_base[ix]
        layers=linear_layers(x,self.coef)
        return torch.cat((z[:,None],layers),1)

    def sketches(self, method):
        key=method.key
        a=self.plain if key=='plain_view' else self.a
        source,target=a[:self.n],a[self.n:]
        if key=='shuffle_T':
            target=target[self.permutation]
        j=joint(source,sketch(apply_norm(self.coords0[:self.n],self.scale_e)),key)
        c0,c1=(j[self.y==i].mean(0) for i in (0,1))
        return target,c0,c1


def make_episode(source, target, y, fold, frozen, seed, device):
    params=frozen.folds[fold]
    ix=np.asarray(params['train'],dtype=int)
    keep=np.setdiff1d(np.arange(len(y)),ix)
    require(len(np.unique(ix))==len(ix) and len(ix)+len(keep)==len(y),'invalid fold')
    source_fit=[source[j] for j in ix]
    enc=SourceEncoder.fit(source_fit)
    s=list(map(enc.transform,[source[i] for i in keep]))
    t=list(map(enc.transform,target))
    ng=len(s)
    net=GINE(enc.sizes,WIDTH)
    net.load_state_dict({k:torch.from_numpy(params[k]) for k in net.state_dict()})
    net.to(device).eval().requires_grad_(False)
    kernel=Kernel.fit(list(map(enc.transform,source_fit)))
    queries=[kernel.transform(domain) for domain in (s,t)]
    diag=[inputs(g,enc.sizes,view[1]) for g,view in zip((s,t),queries)]
    kscore=np.concatenate([out[0]@params['dual']+params['intercept'] for out in queries])
    # Match the archived V18 evaluation batching for the immutable comparison.
    H=np.concatenate([embedding(net,g,device) for g in (s,t)])
    raw_gine=((H-params['mu'])/params['scale'])@params['coef']+params['bias']
    raw=np.column_stack((raw_gine,kscore))
    np.testing.assert_allclose(raw[:ng],frozen.oof[keep],atol=2e-5,rtol=2e-5)
    scores=raw@frozen.beta[:,:2].T+frozen.beta[:,2]
    rows=np.column_stack((scores,raw.mean(1),raw))
    hold,query=(chunks(g,device) for g in (s,t))
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    a,b,c=frozen.beta[2]
    w=tensor(a*params['coef'])
    floor=tensor(b*kscore+c+a*params['bias'])
    coef=tensor(params['coef'])
    hs=(tensor(H)-tensor(params['mu']))/tensor(params['scale'])
    e=torch.cat((tensor(scores[:,2])[:,None],linear_layers(hs,coef)),1)
    re=torch.cat([reference(net,u) for u in (*hold,*query)])
    # Per-node routing contrasts share the source linear discriminant. No label at target.
    dirs=F.normalize(coef.reshape(DEPTH,WIDTH),dim=1,eps=1e-6).flatten()
    r=linear_layers(re,dirs)
    size=torch.cat([q.root_size for q in (*hold,*query)])
    plain=linear_layers(tensor(H)/size,dirs)
    def prepared(z):
        return sketch(apply_norm(z,norm_on(z[:ng],.001)))
    perm=np.random.default_rng([seed,fold,190]).permutation(len(t))
    obs=dict(fold=fold,held=diag[0],query=diag[1])
    ep=Episode(net,hold,query,tensor(y[keep]),tensor(weights(y[keep])),float(params["bias"]),w,
               tensor(params['scale']),tensor(params['mu']),coef,floor,e,norm_on(e[:ng],.25),
               prepared(r),prepared(plain),torch.as_tensor(perm,device=device),obs,float(y.mean()))
    return ep,rows[ng:],keep


def update(ep, method):
    key=method.key
    net=deepcopy(ep.teacher).requires_grad_(True).train()
    w=nn.Parameter(ep.w0.clone())
    group=list(net.parameters())
    usage=Usage([*group,w])
    opt=torch.optim.AdamW([dict(params=group,lr=method.lr),dict(params=[w],lr=PLAN['head_lr'])],
                          weight_decay=0.)
    a,c0,c1=ep.sketches(method)
    n=ep.n
    fixed=ep.pi if key=='fixed_mix' else None
    start_grad=0.
    def target_term(h):
        co=ep.coord(h,w,slice(n,None))
        b=sketch(apply_norm(co,ep.scale_e))
        return profiled(joint(a,b,key).mean(0),c0,c1,fixed)
    for step in range(method.steps):
        opt.zero_grad(set_to_none=True)
        src=ep.coord(encode(net,ep.hold),w,slice(0,n))
        ce=F.binary_cross_entropy_with_logits(src[:,0],ep.y,weight=ep.wt)
        keep=((src-ep.coords0[:n])/ep.scale_e[1]).square().mean()
        if key=='source_ce':
            align=ce.new_zeros(())
        else:
            ht=encode(net,ep.query)
            if key=='stop_body':
                ht=ht.detach()
            align,_=target_term(ht)
            if step==0 and ht.requires_grad:
                g=torch.autograd.grad(align,group,retain_graph=True,allow_unused=True)
                start_grad=float(torch.stack([x.square().sum() for x in g if x is not None]).sum().sqrt())
        loss=ce+method.keep*keep+method.strength*align
        loss.backward()
        usage.observe()
        nn.utils.clip_grad_norm_([*group,w],CLIP,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        ht=encode(net.eval(),ep.query)
        z=ep.coord(ht,w,slice(n,None))[:,0]
        replay=ep.coord(ht,ep.w0,slice(n,None))[:,0]
        e,_q=target_term(ht)
        # For source_ce, the post-training fit is a diagnostic only.
        obs=dict(**ep.stats,**usage.stats(net),steps=method.steps,loss=float(loss),
                 first_target_body_grad=start_grad,mix=float(_q),profile_gap=float(e),
                 mix_used=key!='source_ce',n_target_steps=method.steps if key!='source_ce' else 0,
                 body_movement=float(torch.stack([(p-q).square().sum() for p,q in
                     zip(net.parameters(),ep.teacher.parameters())]).sum().sqrt()))
        neural=((ht-ep.mu)/ep.scale)@ep.coef+ep.raw_bias
        return (z.cpu().numpy().astype(float),replay.cpu().numpy().astype(float),
                neural.cpu().numpy().astype(float),obs)


def output(z,replay,neural,diag):
    require(np.isfinite(z).all() and np.isfinite(replay).all() and np.isfinite(neural).all(),'nonfinite deployment')
    return dict(z=z.tolist(),evidence=z.tolist(),probe=replay.tolist(),neural=neural.tolist(),diagnostics=diag)


def adapt(frozen,source,target,y,seed,profile,device):
    deterministic(seed)
    grid=students(profile)
    cache={m.key:[] for m in grid}
    seen=[];raw=[];fold_inputs=[]
    for k in range(FOLDS):
        ep,values,ix=make_episode(source,target,y,k,frozen,seed,device)
        seen.extend(ix.tolist())
        raw.append(values)
        fold_inputs.append(dict(**ep.stats['query'],backbone_shape=architecture(ep.teacher)))
        for m in grid:
            cache[m.key].append(update(ep,m))
        del ep
    require(sorted(seen)==list(range(len(y))),'incomplete rotations')
    base=np.mean(raw,0)
    pred={}
    common=dict(map_source='none',gating='none',bound_hit_rate=None)
    for j,name in enumerate(FROZEN):
        consumed={'gine':['gine'],'raw_gine':['gine'],'kernel':['kernel'],
                  'raw_kernel':['kernel']}.get(name,['gine','kernel'])
        stats=dict(**common,folds=fold_inputs,shared_replay=['gine','kernel'],consumed_views=consumed,
                   views=len(consumed),task_gradient_enabled=False,parameters=0,
                   non_padding_parameters=0,effective_parameters=0)
        for field in ('backbone_shape','input_table_rows','missing_rate','oov_rate','kernel_views'):
            stats[field]=[f[field] for f in fold_inputs]
        pred[name]=output(base[:,j],base[:,j],base[:,4],stats)
    for m in grid:
        z,h,g,rows=zip(*cache[m.key])
        stats=dict(**common,steps=m.steps,updates=rows,consumed_views=['gine','kernel'],views=2,
                   task_gradient_enabled=m.key not in ('source_ce','stop_body'))
        for field in ('parameters','non_padding_parameters','effective_parameters'):
            stats[field]=sum(r[field] for r in rows)
        for field in ('backbone_shape','input_table_rows','missing_rate','oov_rate','kernel_views'):
            stats[field]=[r[field] if field=='backbone_shape' else r['query'][field] for r in rows]
        pred[m.key]=output(np.mean(z,0),np.mean(h,0),np.mean(g,0),stats)
    # The old receipt schema reserves 'prior'. 0.5 is a sentinel: logit(.5) = 0.
    return dict(seed=seed,ids=[x.graph.gid for x in target],prior=.5,methods=pred)
