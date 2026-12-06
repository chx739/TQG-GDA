"""Independent two-head structure model, trained only on registered source folds."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

from s9_assets import Assets
from s9_features import Raw, encode_graphs, extract_raw, fit_vocabulary
from s9_io import EXP, load, model_units, publish, save, units
from s9_math import Compact, logistic


def raw_path(folder,key):
    return folder/'results/cache'/f'{key}.npz'


def model_path(folder,key,name):
    return folder/'results/models'/key/name


def compact_path(folder,unit,role):
    return model_path(folder,unit.source_key,f'{unit.case}-{role}.npz')


def prepare_raw(folder,assets,plan):
    groups={}
    for u in units(plan):
        g=groups.setdefault(u.graph_key,(u,set()))[1]
        a=assets.graph_roles(u)
        g.update(a.train+a.cal+a.adaptation+a.held)
    for key,(u,ids) in groups.items():
        raw=extract_raw(assets.graphs(u,sorted(ids)))
        raw.save(raw_path(folder,key))
        print('GRAPH CACHE',key,len(raw.ids),len(raw.atoms),flush=True)


def make_model(width,k,j,d):
    import torch
    from torch import nn

    class Structure(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(d,width),nn.LayerNorm(width),nn.ReLU(),
                                      nn.Linear(width,width),nn.LayerNorm(width),nn.ReLU())
            self.u_head = nn.Linear(width,k*j)
            self.a_head = nn.Linear(width,k)

        def forward(self,ctx):
            h = self.body(ctx)
            return self.u_head(h).reshape(-1,k,j),self.a_head(h)/2

    return Structure()


class Batches:
    def __init__(self,features,support):
        import torch

        self.f = features
        self.mask = torch.as_tensor(support)
        self.x = torch.as_tensor(features.context,dtype=torch.float32)
        self.ptr = np.r_[0,np.cumsum(features.sizes)]
        self.context_atoms = np.argmax(features.context[:,:support.shape[0]],axis=1)

    def rows(self,graphs):
        f = self.f
        sizes = f.sizes[graphs]
        node = np.arange(sizes.sum())+np.repeat(self.ptr[graphs]-(np.cumsum(sizes)-sizes),sizes)
        local = np.repeat(np.arange(len(graphs)),sizes)
        supported = f.in_support[node]
        valid = node[supported]
        ids,ctx = np.unique(f.node_context[valid],return_inverse=True)
        return node,supported,valid,ids,ctx,local[supported],sizes

    def logits(self,model,ids):
        u,a = model(self.x[ids])
        legal = self.mask[self.context_atoms[ids]]
        return u.masked_fill(~legal,-np.inf),a


def batch_loss(model,batches,indices,labels,prior,mu):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    _,_,valid,ids,ctx,g,sizes = batches.rows(indices)
    y = torch.as_tensor(labels[indices],dtype=torch.float32)
    if not len(valid):
        return mu*binary_cross_entropy_with_logits(torch.full_like(y,prior),y)
    f = batches.f
    u,a = batches.logits(model,ids)
    z0 = torch.logsumexp((u-a[:,:,None]).flatten(1),dim=1)[ctx]
    z1 = torch.logsumexp((u+a[:,:,None]).flatten(1),dim=1)[ctx]
    sg = a[ctx,f.k[valid]]
    obs = u[ctx,f.k[valid],f.j[valid]]
    ll0,ll1 = obs-sg-z0,obs+sg-z1
    g = torch.as_tensor(g,dtype=torch.long)
    n = torch.as_tensor(np.bincount(g.numpy(),minlength=len(y))).clamp(min=1)
    selected = torch.where(y[g]>0,ll1,ll0)
    node_nll = -torch.zeros_like(y).index_add(0,g,selected)/n
    ratio = torch.zeros_like(y).index_add(0,g,ll1-ll0)/torch.as_tensor(sizes)
    return node_nll.mean()+mu*binary_cross_entropy_with_logits(ratio+prior,y)


def train_model(train,cal,vocab,y,y_cal,seed,cfg):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = make_model(cfg['width'],vocab.k_count,len(vocab.shells),train.context.shape[1])
    source,validation = Batches(train,vocab.support),Batches(cal,vocab.support)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    pi = float(np.mean(y))
    if not 0<pi<1 or set(y_cal)!={0,1}:
        raise ValueError('Both source folds must contain both labels')
    prior = float(logit(pi))
    history,best,best_epoch,state = [],np.inf,0,None
    for epoch in range(1,cfg['epochs']+1):
        order = rng.permutation(len(y))
        for start in range(0,len(y),cfg['batch']):
            indices = order[start:start+cfg['batch']]
            loss = batch_loss(model,source,indices,y,prior,cfg['mu_cls'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite source training objective')
            if loss.requires_grad:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            losses = []
            for start in range(0,len(y_cal),cfg['batch']):
                indices = np.arange(start,min(start+cfg['batch'],len(y_cal)))
                val = batch_loss(model,validation,indices,y_cal,prior,cfg['mu_cls'])
                losses.append(len(indices)*float(val))
        value = sum(losses)/len(y_cal)
        if not np.isfinite(value):
            raise ValueError('Nonfinite source calibration fold loss')
        history.append(value)
        if value<best:
            best,best_epoch = value,epoch
            state = {name:v.detach().clone() for name,v in model.state_dict().items()}
        if epoch-best_epoch>=cfg['patience']:
            break
    model.load_state_dict(state)
    return model.eval(),dict(epoch=best_epoch,validation_losses=history,validation_loss=best,pi_s=pi)


def compact_export(model,f,vocab,batch):
    """Never materialize all-node (N,K,J). Reuse identical graph/atom contexts."""
    import torch

    J = len(vocab.shells)
    u_obs,m0,m1 = (np.full((len(f.j),J),-np.inf) for _ in range(3))
    zero = np.zeros(len(f.ids))
    total_abs = 0.
    batches = Batches(f,vocab.support)
    with torch.inference_mode():
        for start in range(0,len(f.ids),batch):
            graphs = np.arange(start,min(start+batch,len(f.ids)))
            _,_,rows,ids,ctx,g,sizes = batches.rows(graphs)
            if not len(rows):
                continue
            u,a = batches.logits(model,ids)
            u,a = u.double(),a.double()
            u_obs[rows] = u[ctx,f.k[rows]].numpy()
            z0,z1 = (torch.logsumexp(u+sign*a[:,:,None],dim=1) for sign in (-1,1))
            m0[rows],m1[rows] = z0[ctx].numpy(),z1[ctx].numpy()
            llr = 2*a[ctx,f.k[rows]]+torch.logsumexp(z0,dim=1)[ctx]-torch.logsumexp(z1,dim=1)[ctx]
            llr = llr.numpy()
            zero[graphs] = np.bincount(g,llr,minlength=len(graphs))/sizes
            total_abs += np.abs(llr).sum()
    return Compact(f.ids,f.sizes,f.node_context,f.k,f.j,f.in_support,u_obs,m0,m1,zero),float(total_abs/len(f.j))


def calibration(score,y,ridge):
    def objective(x):
        theta,offset=x
        s=theta*score+offset
        err=expit(s)-y
        return float(logistic(y,s).mean()+ridge*theta**2),np.array([
            np.mean(err*score)+2*ridge*theta,float(err.mean())])
    opt=minimize(objective,[1.,logit(y.mean())],method='L-BFGS-B',jac=True,bounds=[(0.,None),(None,None)],
                 options={'ftol':0.,'gtol':1e-9,'maxiter':200})
    if not opt.success:
        raise ValueError(f'Source structural calibration failed: {opt.message}')
    return float(opt.x[0]),float(opt.x[1])


def source_job(folder,assets,plan,key):
    import torch

    roster=model_units(plan,key)
    first=roster[0]
    anchor=assets.graph_roles(first)
    y,y_cal=assets.source_labels(first,anchor)
    raw=Raw.load(raw_path(folder,first.graph_key))
    vocabulary=fit_vocabulary(raw,anchor.train,plan['geometry'])
    s=encode_graphs(raw,anchor.train,vocabulary)
    c=encode_graphs(raw,anchor.cal,vocabulary)
    model,state=train_model(s,c,vocabulary,y,y_cal,first.seed,plan['training'])
    cal,info=compact_export(model,c,vocabulary,plan['training']['batch'])
    beta,intercept=calibration(cal.zero,y_cal,plan['training']['calibration_ridge'])
    scores=cal.zero
    order=np.argsort(-scores,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(scores[order])!=0.),len(scores)-1]
    true_positives=np.cumsum(y_cal[order])[ends]
    positives=int(y_cal.sum())
    auc=(rankdata(scores)[y_cal==1].sum()-positives*(positives+1)/2)/(positives*(len(y_cal)-positives))
    ap=np.diff(np.r_[0,true_positives]) @ (true_positives/(ends+1))/positives
    metrics=dict(auc=float(auc),ap=float(ap),mean_abs_node_llr=info)
    cp=BytesIO()
    torch.save(model.state_dict(),cp)
    publish(model_path(folder,key,'weights.pt'),cp.getvalue())
    save(model_path(folder,key,'source.json'),dict(key=key,train=anchor.train,cal=anchor.cal,
         beta=beta,intercept=intercept,vocabulary=vars(vocabulary),source_metrics=metrics,**state))
    for target in sorted(set(u.case for u in roster)):
        u=next(u for u in roster if u.case==target)
        other=assets.graph_roles(u)
        if (other.train,other.cal)!=(anchor.train,anchor.cal):
            raise ValueError('A shared source worker received differing source rosters')
        for name,ids in (('A',other.adaptation),('H',other.held)):
            f=encode_graphs(raw,ids,vocabulary)
            out,_=compact_export(model,f,vocabulary,plan['training']['batch'])
            out.save(compact_path(folder,u,name))
    print('SOURCE MODEL',key,state['epoch'],flush=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--output',required=True,type=Path)
    stage=cli.add_mutually_exclusive_group(required=True)
    stage.add_argument('--source')
    stage.add_argument('--prepare-raw',action='store_true')
    args=cli.parse_args()
    cfg=load(EXP/'configs/plan.json')
    assets=Assets.open(cfg,verify_all=False)
    if args.prepare_raw:
        prepare_raw(args.output,assets,cfg)
    else:
        source_job(args.output,assets,cfg,args.source)


if __name__=='__main__':
    main()
