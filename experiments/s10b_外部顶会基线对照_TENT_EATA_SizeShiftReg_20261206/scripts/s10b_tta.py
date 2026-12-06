"""LayerNorm-only episodic TENT, EATA and SAR with exact source Fisher."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from s10b_graphs import logits


def norm_modules(model,kind):
    if kind=='mut':
        names={f'encoder.convs.{i}.nn.1' for i in range(2)}|{f'encoder.norms.{i}' for i in range(2)}
    else:
        names={f'layers.{i}.nn.1' for i in range(2)}|{f'norms.{i}' for i in range(2)}
    norms={name:m for name,m in model.named_modules() if isinstance(m,nn.LayerNorm)}
    if set(norms)!=names or any(not m.elementwise_affine or m.weight is None or m.bias is None for m in norms.values()):
        raise ValueError('Expected exactly the four registered affine LayerNorms')
    return norms


def restrict(model,kind):
    model.eval().requires_grad_(False)
    out={}
    for name,m in norm_modules(model,kind).items():
        m.requires_grad_(True)
        out[name+'.weight']=m.weight
        out[name+'.bias']=m.bias
    if len(out)!=8 or set(out)!={k for k,v in model.named_parameters() if v.requires_grad}:
        raise ValueError('Unexpected trainable parameter or alias')
    return out


def snapshot(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items()}


def same_bits(a,b):
    return a.dtype==b.dtype and tuple(a.shape)==tuple(b.shape) and torch.equal(
        a.detach().contiguous().reshape(-1).view(torch.uint8),b.detach().contiguous().reshape(-1).view(torch.uint8))


def assert_frozen(model,before,affine):
    now=model.state_dict()
    if (now.keys()!=before.keys() or not set(affine)<=set(now)
            or any(not same_bits(now[k],v) for k,v in before.items() if k not in affine)
            or any(not torch.isfinite(now[k]).all() for k in affine)):
        raise ValueError('TTA changed a frozen parameter or buffer, or created nonfinite affine weights')


def entropy(z):
    logp=z.log_softmax(1)
    return -(logp.exp()*logp).sum(1)


def entropy_stats(scores):
    v=np.asarray(scores,dtype=float)
    p=np.exp(-np.logaddexp(0.,-v))
    h=np.logaddexp(0.,-np.abs(v))+np.abs(v)*np.exp(-np.logaddexp(0.,np.abs(v)))
    return dict(entropy=float(h.mean()),mean_positive_probability=float(p.mean()))


def source_fisher(model,kind,batches):
    """Compute the exact mean of graphwise squared CE gradients.

    For disjoint graphs with node-wise LayerNorm, a backward of the sum of
    CEs supplies independent node adjoints. Summing dL/dout and
    dL/dout * normalized_input within each graph recovers the exact two
    affine gradients before squaring. No batch-gradient squaring is used.
    """
    before=snapshot(model)
    affine=restrict(model,kind)
    norms=norm_modules(model,kind)
    captured={}
    def recorder(name):
        def hook(_m,args,out):
            if name in captured:
                raise ValueError('LayerNorm was reused in one source forward')
            captured[name]=(args[0],out)
        return hook
    handles=[m.register_forward_hook(recorder(k)) for k,m in norms.items()]
    result={k:torch.zeros_like(v,dtype=torch.float64) for k,v in affine.items()}
    total=0
    try:
        for raw,y in batches:
            captured.clear()
            val=F.cross_entropy(logits(model,raw,kind),y,reduction='sum')
            if captured.keys()!=norms.keys():
                raise ValueError('The source forward missed a registered LayerNorm')
            grads=torch.autograd.grad(val,[captured[k][1] for k in norms])
            with torch.no_grad():
                for (name,m),g in zip(norms.items(),grads,strict=True):
                    x=captured[name][0]
                    xhat=F.layer_norm(x,m.normalized_shape,None,None,m.eps)
                    for term,node in (('weight',g*xhat),('bias',g)):
                        graph_gradient= torch.segment_reduce(node.double(),'sum',lengths=raw.counts)
                        result[name+'.'+term]+=graph_gradient.square().sum(0)
            total+=len(y)
    finally:
        for h in handles:
            h.remove()
    if total==0:
        raise ValueError('Source Fisher needs labelled training graphs')
    assert_frozen(model,before,{})
    if any(not v.isfinite().all() for v in result.values()):
        raise FloatingPointError('Nonfinite diagonal Fisher')
    return {k:v/total for k,v in result.items()},total


def eata_filter(z,h,mean,limit,cosine,decay):
    p=z.detach().softmax(1)
    reliable=h.detach()<limit
    retained=reliable if mean is None else reliable & (F.cosine_similarity(p,mean[None,:],dim=1)<cosine)
    if retained.any():
        batch_mean=p[retained].mean(0)
        mean=batch_mean if mean is None else decay*mean+(1-decay)*batch_mean
    return retained,mean,int(reliable.sum())


def fisher_penalty(params,base,fisher):
    return torch.stack([(fisher[k]*(v-base[k]).double().square()).sum() for k,v in params.items()]).sum()


def sam_step(forward,h,reliable,params,optimizer,cfg,limit):
    optimizer.zero_grad(set_to_none=True)
    if not reliable.any():
        return 0,None,0.
    values=list(params.values())
    h[reliable].mean().backward()
    norm=torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in values]))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite SAM gradient')
    origin=[p.detach().clone() for p in values]
    with torch.no_grad():
        for p in values:
            p.add_(p.grad.detach()*(cfg['sam_rho']/(norm+1e-12)))
    optimizer.zero_grad(set_to_none=True)
    count,second_loss=0,None
    try:
        other=entropy(forward())
        retained=reliable & (other.detach()<limit)
        count=int(retained.sum())
        if count:
            loss=other[retained].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite perturbed SAR entropy')
            second_loss=float(loss.detach())
            loss.backward()
    finally:
        # Exact copies undo the perturbation even if the second filter is empty.
        with torch.no_grad():
            for p,v in zip(values,origin,strict=True):
                p.copy_(v)
    if count:
        if any(not p.grad.isfinite().all() for p in values):
            raise FloatingPointError('Nonfinite perturbed SAR gradient')
        optimizer.step()
    return count,second_loss,float(norm)


@dataclass
class Recovery:
    ema: float | None = None
    streak: int = 0
    direction: int = 0
    resets: int = 0

    def track(self,probability,loss,cfg):
        if loss is not None:
            self.ema=loss if self.ema is None else cfg['sar_ema_decay']*self.ema+(1-cfg['sar_ema_decay'])*loss
        cut=cfg['collapse_rate']
        sign=-1 if probability<cut else 1 if probability>1-cut else 0
        self.streak=(self.streak+1 if sign==self.direction else 1) if sign else 0
        self.direction=sign
        return (self.ema is not None and self.ema<cfg['sar_floor']) or self.streak>=cfg['collapse_batches']

    def reset(self,model,optimizer,before):
        model.load_state_dict(before,strict=True)
        optimizer.state.clear()
        self.ema=None
        self.streak=self.direction=0
        self.resets+=1


def adapt(model,kind,store,ids,method,cfg,seed,fisher=None,epoch_cap=None):
    """Fit only A. The supplied store must contain exactly this blind pool."""
    if set(store.index)!=set(map(int,ids)) or len(ids)!=len(store.index):
        raise PermissionError('A TTA fitter cannot receive evaluation or source graphs')
    before=snapshot(model)
    params=restrict(model,kind)
    if method=='sar':
        optim=torch.optim.SGD(params.values(),lr=cfg['sgd_lr'],momentum=cfg['sgd_momentum'])
    else:
        optim=torch.optim.Adam(params.values(),lr=cfg['adam_lr'])
    if method=='eata' and (fisher is None or fisher.keys()!=params.keys()):
        raise ValueError('EATA requires every source-only Fisher tensor')
    limit=cfg['entropy_multiple']*np.log(2.)
    rng=np.random.default_rng(seed)
    mean=None
    recovery=Recovery()
    outputs,history={},[]
    epochs=cfg['epochs'] if epoch_cap is None else [epoch_cap]
    ids=np.sort(ids)
    for epoch in range(1,max(epochs)+1):
        order=rng.permutation(ids)
        reliable_total,kept,updates=0,0,0
        reset_start=recovery.resets
        for start in range(0,len(order),cfg['batch_size']):
            raw,_=store.batch(order[start:start+cfg['batch_size']])
            forward=lambda:logits(model,raw,kind)
            z=forward()
            if not z.detach().isfinite().all():
                raise FloatingPointError('Nonfinite TTA logits')
            h=entropy(z)
            if method=='sar':
                reliable=h.detach()<limit
                reliable_total+=int(reliable.sum())
                count,loss,_=sam_step(forward,h,reliable,params,optim,cfg,limit)
                kept+=count
                updates+=int(count>0)
                p=float(z.detach().softmax(1)[:,1].mean())
                if recovery.track(p,loss,cfg):
                    recovery.reset(model,optim,before)
                continue
            if method=='eata':
                retained,mean,reliable=eata_filter(z,h,mean,limit,cfg['eata_cosine'],cfg['eata_ema_decay'])
                reliable_total+=reliable
                count=int(retained.sum())
                if not count:
                    continue
                weight=torch.exp(limit-h[retained].detach())
                loss=(weight*h[retained]).mean()+cfg['fisher']*fisher_penalty(params,before,fisher)
            else:
                count=len(h)
                reliable_total+=count
                loss=h.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is None or not p.grad.isfinite().all() for p in params.values()):
                raise FloatingPointError('Nonfinite LayerNorm adaptation gradient')
            optim.step()
            kept+=count
            updates+=1
        assert_frozen(model,before,params)
        history.append(dict(epoch=epoch,reliable_fraction=reliable_total/len(ids),retained_fraction=kept/len(ids),
                            updates=updates,resets=recovery.resets-reset_start))
        if epoch in epochs:
            delta=torch.linalg.vector_norm(torch.cat([(p.detach()-before[k]).double().reshape(-1)
                                                      for k,p in params.items()]))
            outputs[epoch]=(snapshot(model),dict(history=list(history),reset_count=recovery.resets,
                                               ln_delta_norm=float(delta),affine_names=sorted(params)))
    return outputs
