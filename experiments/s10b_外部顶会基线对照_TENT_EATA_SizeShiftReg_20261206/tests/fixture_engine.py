"""Actual bfn4jet source/TTA worker paths using synthetic graph packs."""
from pathlib import Path
import sys

import numpy as np

from method_cases import graph,meta
from s10b_graphs import Graphs,coarse_arrays,pack,predict
from s10b_io import groups,load,prepared,save,save_npz
from s10b_models import configure,new_model,save_torch,source_metric,train
from s10b_worker import adapt_predict


def main(folder,plan):
    configure('cpu')
    for key,roster in groups(plan).items():
        u=roster[0]
        kind='mut' if u.dataset=='mut' else u.backbone
        cfg=meta(kind)|plan['source_protocol'][u.dataset]
        roles={'train':np.arange(12),'val':np.arange(12,20)}
        if kind=='mut':
            roles['cal']=np.arange(20,28)
        source=np.concatenate(list(roles.values()))
        s=pack(source,(graph(int(i),kind) for i in source))
        cases={u.case+'_A':np.arange(30,40),u.case+'_H':np.arange(40,55)}
        target=np.concatenate(list(cases.values()))
        a=pack(target,(graph(int(i),kind) for i in target))
        tta_store=Graphs(a,'cpu')
        model=new_model(cfg,'cpu')
        for r,ids in roles.items():
            s[r+'_ids']=ids
            s[r+'_y']=(ids%2).astype(np.int64)
        s.update(coarse_arrays(s,roles['train'],plan['regularize']['ratios'],kind=='mut'))
        val=predict(model,Graphs(s,'cpu'),roles['val'],kind,cfg['batch_size'])
        metric=source_metric(s['val_y'],val,kind)
        cfg.update(validation_metric='ce' if kind=='mut' else 'roc_auc',frozen_validation=metric)
        a.update(cases)
        for r,ids in cases.items():
            a[r+'_scores']=predict(model,tta_store,ids,kind,cfg['batch_size'])
        a['frozen_scores']=a['cpu_replay']=np.concatenate([a[r+'_scores'] for r in cases])
        root=prepared(folder,key,'source')
        save_npz(root,s)
        save_npz(prepared(folder,key,'target'),a)
        errors={r:0. for r in cases|{'val':[]} | ({'cal':[]} if kind=='mut' else {})}
        save(root.with_suffix('.json'),dict(meta=cfg,errors=errors,case_roster=[u.case],val_cpu=val,val_frozen=metric))
        save_torch(root.with_suffix('.pt'),model.state_dict())
        for lam in plan['regularize']['lambda']:
            train(folder,key,lam,plan,'cpu')
        adapt_predict(folder,key,roster,plan,'cpu')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    main(folder,load(folder/'configs/plan.json'))
