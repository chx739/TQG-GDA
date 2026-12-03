"""Materialize every held-out action and matched-budget ranking before labels are available."""
import numpy as np
from decisions import FIXED, LAM
import ranking
from seal import RUN, load, save, unit_paths

METHODS=('gine','wl','mid','source','ce','structure','oracle')
SCALES=('0','0.5','1','2')

def deployed(d,o):
    select=d['structure']
    choices={'gine':'gine','wl':'wl','mid':'mid','source':FIXED[LAM.index(d['source_fixed']['selected_lambda'])],
             'ce':'ce','structure':FIXED[LAM.index(select['selected_lambda'])],'oracle':FIXED[LAM.index(o['selected_lambda'])]}
    choices.update({f'eps_{k}':FIXED[LAM.index(select['by_scale'][k]['selected_lambda'])] for k in SCALES})
    k=sum(d['actions']['gine'])
    if sum(d['actions']['gine'])!=d['actions']['gine'].count(1):
        raise ValueError('Invalid GINE positives')
    budget={key:ranking.topk(d['H'],scores,k,d['H_raw']['s'] if key=='mid' else None).tolist() for key,scores in d['scores'].items()}
    return dict(ids=d['H'],k=k,choices=choices, methods={m:dict(candidate=key,score=d['scores'][key],
        natural=d['actions'][key],equal=budget[key]) for m,key in choices.items()})

def deploy():
    for *_,path in unit_paths():
        obj=deployed(load(path),load(path.with_suffix('.oracle.json')))
        save(RUN/'predictions'/path.name,obj)

