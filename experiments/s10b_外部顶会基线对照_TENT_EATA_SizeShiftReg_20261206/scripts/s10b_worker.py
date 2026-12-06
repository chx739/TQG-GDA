"""bfn4jet worker entrypoints for preparation, source-only fit and blind TTA."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from s10b_assets import Assets
from s10b_graphs import Graphs,predict
from s10b_io import (PLAN,TTA_KINDS,checkpoint,groups,key_for,load,prediction,prepared,
                      read_npz,save,save_npz,seed_for,source_receipt,train_name)
from s10b_models import configure,new_model,prepare,subset_store,train
from s10b_tta import adapt,entropy_stats,source_fisher
from s8c_io import max_error


def source_batches(source,meta):
    ids=source.d['train_ids']
    size=meta['batch_size']
    y=torch.from_numpy(source.d['train_y']).long().to(source.device)
    for start in range(0,len(ids),size):
        batch,_=source.batch(ids[start:start+size])
        yield batch,y[start:start+size]


def adapt_predict(folder,key,roster,plan,device,epoch_cap=None):
    started=perf_counter()
    configure(device)
    root=prepared(folder,key,'source')
    source=Graphs(read_npz(root),device)
    target=Graphs(read_npz(prepared(folder,key,'target')),device)
    receipt=load(root.with_suffix('.json'))
    meta=receipt['meta']
    kind=meta['kind']
    state=torch.load(root.with_suffix('.pt'),map_location=device,weights_only=True)
    model=new_model(meta,device)
    model.load_state_dict(state,strict=True)
    batch_size=meta['batch_size']
    scores,notes={},{}
    fisher,count=source_fisher(model,kind,source_batches(source,meta))
    fish_sum=sum(float(f.sum()) for f in fisher.values())
    cuda_replay={}
    cfg=plan['adapt']
    for u in roster:
        role_notes={}
        a,h=(target.d[f'{u.case}_{r}'] for r in ('A','H'))
        batches=Graphs(subset_store(target.d,a),device)
        frozen_values={}
        for role,ids in (('A',a),('H',h)):
            model.load_state_dict(state,strict=True)
            frozen=predict(model,target,ids,kind,batch_size)
            oracle=target.d['frozen_scores'][[target.index[g] for g in ids]]
            limit=plan['replay']['cuda' if device=='cuda' else 'cpu']
            cuda_replay[f'{u.case}_{role}']=max_error(f'{u.name}/{role} {device}',frozen,oracle,limit)
            frozen_values[role]=frozen
            scores[key_for(u,'worker_ids',role)]=ids
            scores[key_for(u,'device_replay',role)]=frozen
        before=entropy_stats(frozen_values['A'])
        for method in TTA_KINDS:
            tick=perf_counter()
            model.load_state_dict(state,strict=True)
            fit=adapt(model,kind,batches,a,method,cfg,seed_for('s10b-adaptation',u.name),fisher,epoch_cap)
            for epoch,(snap,diag) in fit.items():
                name=f'{method}_ep{epoch}'
                model.load_state_dict(snap,strict=True)
                pred_a=predict(model,target,a,kind,batch_size)
                pred_h=predict(model,target,h,kind,batch_size)
                scores[key_for(u,name,'A')]=pred_a
                scores[key_for(u,name,'H')]=pred_h
                role_notes[name]=dict(**diag,before=before,after=entropy_stats(pred_a))
            print('TTA',u.name,method,device,f'{perf_counter()-tick:.3f}',role_notes[name]['history'][-1],flush=True)
        notes[u.name]=role_notes
    if epoch_cap is None:
        cfg_r=plan['regularize']
        grid={lam:load(source_receipt(folder,key,lam)) for lam in cfg_r['lambda']}
        selection=min((lam for lam in grid if lam>0),key=lambda lam:(
            grid[lam]['cal_selection']*(1 if kind=='mut' else -1),lam))
        for lam in grid:
            model.load_state_dict(torch.load(checkpoint(folder,key,lam),map_location=device,weights_only=True),strict=True)
            for u in roster:
                for role in ('A','H'):
                    ids=target.d[f'{u.case}_{role}']
                    scores[key_for(u,train_name(lam),role)]=predict(model,target,ids,kind,batch_size)
                    if selection==lam:
                        scores[key_for(u,'sizeshiftreg_selected',role)]=scores[key_for(u,train_name(lam),role)]
        pred=prediction(folder,key,'all')
        save_npz(pred,scores)
        save(pred.with_suffix('.json'),dict(units=notes,device=device,cpu_replay=receipt['errors'],
                                           device_replay=cuda_replay,source_fisher=dict(count=count,total=fish_sum),
                                           selected=selection))
    print('ADAPT DONE',key,device,f'{perf_counter()-started:.3f}',cuda_replay,
          'fisher_count',count,'fisher_trace',fish_sum,flush=True)
    return scores


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','train','adapt','smoke'))
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--key',required=True)
    cli.add_argument('--lambda-value',type=float)
    cli.add_argument('--case')
    cli.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=cli.parse_args()
    plan=load(PLAN)
    pool=groups(plan)
    if args.key not in pool:
        cli.error('Unknown source model')
    roster=pool[args.key]
    if args.phase=='smoke':
        roster=[u for u in roster if u.case==args.case]
        if len(roster)!=1:
            cli.error('Smoke requires exactly one registered target case')
    elif args.case is not None:
        cli.error('A target case can be selected only for the smoke check')
    if args.phase in ('prepare','smoke'):
        t=perf_counter()
        prepare(args.folder,args.key,Assets.open(plan),roster,plan)
        print('PREPARE SECONDS',args.key,f'{perf_counter()-t:.3f}',flush=True)
    if args.phase=='train':
        if args.lambda_value not in plan['regularize']['lambda']:
            cli.error('A registered source regularization coefficient is required')
        train(args.folder,args.key,args.lambda_value,plan,args.device)
    elif args.phase=='adapt':
        adapt_predict(args.folder,args.key,roster,plan,args.device)
    elif args.phase=='smoke':
        t=perf_counter()
        adapt_predict(args.folder,args.key,roster,plan,args.device,epoch_cap=1)
        train(args.folder,args.key,1.,plan,args.device,epoch_cap=1)
        print('SMOKE DEVICE SECONDS',args.key,f'{perf_counter()-t:.3f}',flush=True)


if __name__=='__main__':
    main()
