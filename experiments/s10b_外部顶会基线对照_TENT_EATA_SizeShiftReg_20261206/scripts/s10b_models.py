"""bfn4jet frozen model preparation, CPU parity and source-only training."""
from io import BytesIO
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from s10b_graphs import Graphs, coarse_arrays, embeddings, logits, pack, predict
from s10b_coarse import mmd2
from s10b_io import checkpoint, load, prepared, publish, read_npz, save, save_npz, source_receipt
from s8c_io import max_error
from access import S7_RUN


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('A scheduled CUDA slot is unavailable')


def kind_for(u):
    return u.dataset if u.dataset=='mut' else u.backbone


def new_model(meta,device):
    import neural
    torch.manual_seed(meta['seed'])
    if meta['kind']=='mut':
        from cela.warmup import SourceClassifier
        model=SourceClassifier(meta['preprocessing'],meta['width'],meta['backbone'],meta['readout'])
    elif meta['kind']=='full_gine':
        model=neural.Classifier('gine')
    else:
        from b_gine import GINE
        model=GINE()
    return model.to(device)


def frozen_checkpoint(assets,u,plan):
    kind=kind_for(u)
    profile=plan['source_protocol'][u.dataset]
    if kind=='mut':
        path=S7_RUN/'models'/u.backbone/str(u.seed)/'B-models/gine_meanmax/source.pt'
        cp=torch.load(assets.member(path),map_location='cpu',weights_only=True)
        cfg=cp['settings']
        archive=assets.frozen.mut.archive
        _,frozen=archive.s7_model('B',u.backbone,u.seed)
        roles=frozen['roles']
        identity=(cp['method'],cp['readout'],cfg['seed'],cfg['hidden'],cfg['backbone'])
        if identity!=('gine_meanmax','mean_max_concat',u.seed,64,'pyg_gin_layernorm'):
            raise ValueError('Unexpected S7 model identity')
        if (cp['source_ids']!=list(map(str,roles['train']+roles['val'])) or
                cp['preprocessing']['fit_ids']!=roles['train'] or cp['preprocessing']['class_values']!=[0,1]
                or cp['gin_ce_epochs']!=profile['epochs'] or cfg['batch_size']!=profile['batch_size']
                or len(cp['validation_ce'])!=profile['epochs']):
            raise ValueError('S7 checkpoint protocol or roster differs')
        config=dict(preprocessing=cp['preprocessing'],width=cfg['hidden'],backbone=cfg['backbone'],
                    readout=cp['readout'],lr=cfg['learning_rate'],frozen_epoch=cp['best_epoch'],
                    frozen_validation=min(cp['validation_ce']),validation_metric='ce')
    else:
        path=assets.frozen.mol.checkpoints[u.backbone]
        cp=torch.load(assets.member(path),map_location='cpu',weights_only=True)
        cfg=cp['identity']
        if (cfg['seed']!=u.seed or cfg['model']!=('gine' if kind=='full_gine' else 'gine_same') or
                any(cfg[k]!=profile[k] for k in ('batch_size','lr','patience','weight_decay'))
                or cfg['max_epochs']!=profile['epochs']):
            raise ValueError('Unexpected S6 checkpoint identity')
        config=dict(width=128,lr=cfg['lr'],frozen_epoch=cp['selected_epoch'],
                    frozen_validation=cp['validation_roc_auc'],validation_metric='roc_auc')
    return dict(**profile,**{k:v for k,v in config.items() if k not in profile},
                seed=u.seed,kind=kind,checkpoint=path.name),cp['model']


def make_raw(assets,u,ids,meta):
    if meta['kind']=='mut':
        from cela.data import _encode
        from features import Inputs,raw_graphs
        archive=assets.frozen.mut.archive
        raw=raw_graphs(archive,Inputs(archive),u.backbone,u.seed,ids)
        for g in ids:
            row=_encode(g,raw[g],meta['preprocessing'])
            yield row.x.numpy(),row.edges.T.numpy(),row.edge_type.numpy()[:,None]
    else:
        with np.load(assets.frozen.mol.graph_path,allow_pickle=False) as f:
            x,e,b,n,ptr=(f[key] for key in ('x','edge_index','edge_attr','node_ptr','edge_ptr'))
        atom,bond=(slice(None),slice(None)) if meta['kind']=='full_gine' else (slice(0,1),slice(0,1))
        for g in ids:
            yield (x[n[g]:n[g+1],atom].astype(np.int64,copy=False),e[:,ptr[g]:ptr[g+1]].astype(np.int64,copy=False),
                   b[ptr[g]:ptr[g+1],bond].astype(np.int64,copy=False))


def subset_store(raw,ids):
    lut={int(g):i for i,g in enumerate(raw['ids'])}
    def rows():
        for g in ids:
            i=lut[g]
            a,b=raw['n_ptr'][i:i+2]
            c,d=raw['e_ptr'][i:i+2]
            yield raw['x'][a:b],raw['edges'][:,c:d],raw['bonds'][c:d]
    return pack(ids,rows())


def save_torch(path,state):
    data=BytesIO()
    torch.save(state,data)
    publish(path,data.getvalue())


def prepare(folder,key,assets,roster,plan):
    first=roster[0]
    configure('cpu')
    meta,state=frozen_checkpoint(assets,first,plan)
    raw_roles,labels=assets.source_info(first)
    s_ids=sum(raw_roles.values(),[])
    if len(s_ids)!=len(set(s_ids)):
        raise PermissionError('Frozen source roles overlap')
    targets={}
    for u in roster:
        a=assets.anchor(u)
        targets[u.case+'_A']=a.a.ids.tolist()
        targets[u.case+'_H']=a.h.ids.tolist()
    target_ids=list(dict.fromkeys(sum(targets.values(),[])))
    if set(s_ids)&set(target_ids):
        raise PermissionError('Target graph in source pack')
    model=new_model(meta,'cpu')
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False)
    kind=meta['kind']
    batch=meta['batch_size']
    errors={}
    if kind=='mut':
        # Preserve the exact S8 frozen minibatch boundaries including sibling
        # rows needed by selected batches. Sibling graph structures have no labels.
        wanted=set(target_ids+raw_roles['val']+raw_roles['cal'])
        archived=assets.mut_reference(first)
        full=archived['ids'].tolist()
        slots=[full[i:i+batch] for i in range(0,len(full),batch)]
        replay_ids=[g for block in slots if wanted.intersection(block) for g in block]
        joined=list(dict.fromkeys(replay_ids+s_ids))
        raw=pack(joined,make_raw(assets,first,joined,meta))
        store=Graphs(raw,'cpu')
        out=predict(model,store,replay_ids,kind,batch)
        scores=dict(zip(replay_ids,out,strict=True))
        references=dict(zip(full,archived['gine'],strict=True))
        for role,ids in (targets | {r:raw_roles[r] for r in ('val','cal')}).items():
            errors[role]=max_error(role,[scores[i] for i in ids],[references[i] for i in ids],
                                   plan['replay']['cpu'])
    else:
        all_ids=s_ids+target_ids
        raw=pack(all_ids,make_raw(assets,first,all_ids,meta))
        store=Graphs(raw,'cpu')
        scores={}
        native=assets.frozen.mol.predictions[first.backbone]['scores']
        for role,ids in (targets | {'val':raw_roles['val']}).items():
            out=predict(model,store,ids,kind,batch)
            scores.update(zip(ids,out,strict=True))
            if role in native:
                errors[role]=max_error(role,out,native[role]['score'],plan['replay']['cpu'])
            else:
                u=next(u for u in roster if u.case==role[:2])
                errors[role]=max_error(role,out,assets.anchor(u).a.gine,plan['replay']['cpu'])
    src=subset_store(raw,s_ids)
    tar=subset_store(raw,target_ids)
    for r,ids in raw_roles.items():
        src[r+'_ids']=np.asarray(ids,dtype=np.int64)
        src[r+'_y']=labels[r]
    src.update(coarse_arrays(src,raw_roles['train'],plan['regularize']['ratios'],kind=='mut'))
    tar.update({role:np.asarray(ids,dtype=np.int64) for role,ids in targets.items()})
    tar['cpu_replay']=np.array([scores[g] for g in target_ids])
    tar['frozen_scores']=np.array([references[g] for g in target_ids]) if kind=='mut' else tar['cpu_replay']
    root=prepared(folder,key,'source')
    save_npz(root,src)
    save_npz(prepared(folder,key,'target'),tar)
    source_cpu=predict(model,Graphs(src,'cpu'),raw_roles['val'],kind,batch)
    metric=source_metric(labels['val'],source_cpu,kind)
    if abs(metric-meta['frozen_validation'])>=plan['replay']['cpu']:
        raise ValueError('Frozen model source validation metric does not replay')
    save(root.with_suffix('.json'),dict(meta=meta,errors=errors,case_roster=[u.case for u in roster],
                                      val_cpu=source_cpu,val_frozen=meta['frozen_validation']))
    save_torch(root.with_suffix('.pt'),state)
    print('CPU REPLAY',key,errors,flush=True)


def source_metric(y,score,kind):
    if kind=='mut':
        return float(np.mean(np.logaddexp(0,np.where(y>0,-score,score))))
    from neural import auc
    return auc(y,score)


def train(folder,key,lam,plan,device,epoch_cap=None):
    """Train in a process that opens only the prepared source asset."""
    t=perf_counter()
    configure(device)
    root=prepared(folder,key,'source')
    info=load(root.with_suffix('.json'))
    cfg=info['meta']
    kind=cfg['kind']
    data=read_npz(root)
    store=Graphs(data,device)
    model=new_model(cfg,device)
    optim=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    shuffle=torch.Generator().manual_seed(cfg['seed'])
    max_epoch=cfg['epochs'] if epoch_cap is None else min(cfg['epochs'],epoch_cap)
    train_y=torch.from_numpy(data['train_y']).long().to(device)
    train_ids,val_ids=data['train_ids'],data['val_ids']
    y_val=data['val_y']
    hist=[]
    best_key,best=-np.inf,None
    best_epoch=0
    cfg_r=plan['regularize']
    for ep in range(1,max_epoch+1):
        if cfg['patience'] is not None and ep-best_epoch>cfg['patience'] and best_epoch:
            break
        epoch_started=perf_counter()
        model.train()
        sums=torch.zeros(3,device=device,dtype=torch.float64)
        for indices in torch.randperm(len(train_ids),generator=shuffle).split(cfg['batch_size']):
            raw,maps=store.batch(train_ids[indices.numpy()],len(cfg_r['ratios']) if lam else 0)
            optim.zero_grad(set_to_none=True)
            z,small=embeddings(model,raw,kind,maps)
            ce=F.cross_entropy(model.head(z),train_y.index_select(0,indices.to(device)))
            if small:
                reg=torch.stack([mmd2(z,h,cfg_r['bandwidths'],cfg_r['bandwidth_floor']) for h in small]).mean()
            else:
                reg=ce.new_zeros(())
            total=ce+lam*reg
            total.backward()
            # Clip nothing. Checking loss and total gradient norm below keeps
            # source settings identical and catches nonfinite optimization.
            norm=torch.linalg.vector_norm(torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()
                                                     if p.grad is not None]))
            sums+=torch.stack((ce.detach(),reg.detach(),norm))*len(indices)
            optim.step()
        values=(sums/len(train_ids)).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite SizeShiftReg loss or gradient')
        scores=predict(model,store,val_ids,kind,cfg['batch_size'])
        metric=source_metric(y_val,scores,kind)
        criterion=-metric if kind=='mut' else metric
        if criterion>best_key:
            best_key,best_epoch=criterion,ep
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        hist.append(dict(epoch=ep,ce=float(values[0]),mmd=float(values[1]),gradient_norm=float(values[2]),
                         validation=float(metric)))
        if epoch_cap is not None:
            print('SOURCE EPOCH SECONDS',key,lam,ep,f'{perf_counter()-epoch_started:.3f}',flush=True)
    if best is None:
        raise ValueError('Source selection produced no checkpoint')
    model.load_state_dict(best)
    selection=source_metric(data['cal_y'],predict(model,store,data['cal_ids'],kind,cfg['batch_size']),kind) if kind=='mut'         else float(best_key)
    receipt=dict(key=key,lambda_value=lam,history=hist,epoch=best_epoch,val_metric=cfg['validation_metric'],
                 val_value=float(-best_key if kind=='mut' else best_key),cal_selection=float(selection),
                 frozen_validation=cfg['frozen_validation'],device=device,inputs=list(train_ids))
    if epoch_cap is None:
        save_torch(checkpoint(folder,key,lam),best)
        save(source_receipt(folder,key,lam),receipt)
    print('SOURCE TRAIN',key,lam,device,len(hist),f'{perf_counter()-t:.3f}',hist[-1],flush=True)
    return receipt
