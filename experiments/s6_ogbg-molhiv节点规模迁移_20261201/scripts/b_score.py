"""Freeze six model outputs before opening any held-out OGB labels."""
import argparse
import gzip
import math
from pathlib import Path

import numpy as np

from phase_a import EXP, RUN as A, SPLITS, publish, ranking_metrics, read, sha

B = EXP / 'results/b-3405-native'
PLAN = EXP / 'configs/phase_b.json'
CELA = B / 'models/cela'
NAMES = ('gin','gine','wl','gine_same','zero','structural_only')


def prediction(name):
    if name in ('gin','gine','wl'):
        return A/'models'/name/'predictions.json'
    if name=='gine_same':
        return B/'models/gine_same_exact/predictions.json'
    return CELA/name/'predictions.json'


def seal():
    plan=read(PLAN)
    if sha(A/'FROZEN.json')!=plan['stage_a_freeze_sha256']:
        raise ValueError('Wrong phase A freeze')
    registration=read(A/'FROZEN.json')
    if sha(A/'INPUTS.json')!=registration['inputs_sha256']:
        raise ValueError('Wrong phase A data')
    for name,h in read(A/'INPUTS.json').items():
        if sha(A/name)!=h:
            raise ValueError(f'Changed input: {name}')
    roles=read(A/'data/roles.json')
    all_ids=sum((roles[r] for r in ('train','val','H0_A','H3_A','H0_H','H3_H')),[])
    if len(set(all_ids))!=len(all_ids) or any(len(roles[k])!=v for k,v in plan['target_counts'].items()):
        raise ValueError('Split overlap or wrong roster counts')
    if (len(roles['train']),len(roles['val']))!=(8225,2056):
        raise ValueError('Wrong source split')
    files={}
    sources=read(A/'data/source_labels.json')
    src_labels=[sources[str(i)] for i in roles['val']]
    for name in NAMES:
        path=prediction(name)
        h=sha(path)
        if name in registration['predictions'] and h!=registration['predictions'][name]:
            raise ValueError(f'Changed phase A predictions: {name}')
        obj=read(path)
        if obj['model']!=name or set(obj['scores'])!=set(SPLITS):
            raise ValueError(f'Wrong score roles: {name}')
        for r in SPLITS:
            s=obj['scores'][r]
            if s['ids']!=roles[r] or len(s['score'])!=len(roles[r]) or not np.isfinite(s['score']).all():
                raise ValueError(f'Incomplete frozen scores: {name}/{r}')
        val_auc=ranking_metrics(src_labels,obj['scores']['val']['score'])['roc_auc']
        if 'validation_roc_auc' in obj and not math.isclose(val_auc,obj['validation_roc_auc'],abs_tol=1e-10):
            raise ValueError(f'Wrong source ranking: {name}')
        if name == 'gine_same' and obj['checkpoint_sha256'] != sha(B/'models/gine_same_exact/selected.pt'):
            raise ValueError('Same-feature GINE predictions and checkpoint differ')
        if name in ('zero', 'structural_only') and obj['checkpoint_sha256'] != sha(CELA/'selected.pt'):
            raise ValueError(f'Wrong frozen source checkpoint: {name}')
        files[name]=h
    if read(prediction('zero'))['scores']['val']!=read(prediction('structural_only'))['scores']['val']:
        raise ValueError('Adaptation must share the original source validation endpoint')
    for name in ('H0','H3'):
        p=CELA/'adaptation'/f'{name}.json'
        diag=read(p)
        if not diag['success'] or diag['ids']!=roles[name+'_A'] or diag['graphs']!=len(roles[name+'_A']):
            raise ValueError(f'Incomplete structural fit: {name}')
        files['adaptation_'+name]=sha(p)
    for name,p in [('strict_gine_checkpoint',B/'models/gine_same_exact/selected.pt'),
                   ('cela_checkpoint',CELA/'selected.pt'),('cela_source_receipt',CELA/'source.json'),
                   ('profile',B/'profile/profile.json'),('phase_b_plan',PLAN),('phase_a_freeze',A/'FROZEN.json')]:
        files[name]=sha(p)
    return dict(methods=list(NAMES),label_roles=['H0_H','H3_H'],files=files)


def target_labels(roles):
    allow=set(roles['H0_H']+roles['H3_H'])
    if allow.intersection(roles['train']+roles['val']+roles['H0_A']+roles['H3_A']):
        raise ValueError('Heldout label access overlaps another role')
    cfg=read(EXP/'configs/phase_a.json')
    p=Path(cfg['raw_dir'])/'graph-label.csv.gz'
    if sha(p)!=cfg['raw_label_sha256']:
        raise ValueError('Raw labels checksum differs')
    y={}
    with gzip.open(p,'rb') as src:
        for i,line in enumerate(src):
            if i in allow:
                value=line.strip()
                if value not in (b'0',b'1'):
                    raise ValueError('Malformed heldout label')
                y[i]=int(value)
    if set(y)!=allow:
        raise ValueError('Incomplete heldout labels')
    return y


def pair_change(y,base,new):
    labels=np.asarray(y)
    positive=labels==1
    negative=labels==0
    total=len(y)
    if (not positive.any() or not negative.any() or int(positive.sum()+negative.sum())!=total):
        raise ValueError('Both classes required')
    old,new=np.asarray(base),np.asarray(new)
    # Twice the concordance credit: reversed=0, tie=1, correct=2.
    transition=np.zeros((3,3),dtype=np.int64)
    for i in np.flatnonzero(positive):
        a=np.sign(old[i]-old[negative]).astype(np.int8)+1
        b=np.sign(new[i]-new[negative]).astype(np.int8)+1
        transition+=np.bincount(a*3+b,minlength=9).reshape(3,3)
    change=(np.arange(3)[None,:]-np.arange(3)[:,None])/2
    gain=float((transition*change.clip(0)).sum())
    loss=float((transition*(-change).clip(0)).sum())
    pairs=int(transition.sum())
    return dict(positive_negative_pairs=pairs,improved_pair_count=int(np.triu(transition,1).sum()),
                worsened_pair_count=int(np.tril(transition,-1).sum()),gained_credit=gain,lost_credit=loss,
                net_credit=gain-loss,delta_roc_auc=(gain-loss)/pairs,transition=transition.tolist())


def nll(y,score):
    odds=np.asarray(score,dtype=np.float64)
    return float(np.logaddexp(0.,np.where(np.asarray(y)==1,-odds,odds)).mean())


def evaluate():
    # This test precedes the only call that reads target labels.
    if not (B/'FROZEN.json').is_file() or read(B/'FROZEN.json')!=seal():
        raise PermissionError('Complete six-method joint freeze required')
    roles=read(A/'data/roles.json')
    labels=target_labels(roles)
    source_labels=read(A/'data/source_labels.json')
    data={n:read(prediction(n)) for n in NAMES}
    rows=[]
    ranking={}
    for role in SPLITS:
        y=[source_labels[str(i)] if role=='val' else labels[i] for i in roles[role]]
        for name,obj in data.items():
            s=obj['scores'][role]['score']
            m=ranking_metrics(y,s)
            rows.append(dict(role=role,method=name,**m,classification_nll=None if name=='wl' else nll(y,s)))
        if role!='val':
            ranking[role]=pair_change(y,data['zero']['scores'][role]['score'],data['structural_only']['scores'][role]['score'])
            by_name={r['method']:r for r in rows if r['role']==role}
            delta=by_name['structural_only']['roc_auc']-by_name['zero']['roc_auc']
            if not math.isclose(delta,ranking[role]['delta_roc_auc'],abs_tol=1e-12):
                raise ValueError('Pair transition counts disagree with ROC-AUC difference')
    return dict(freeze_sha256=sha(B/'FROZEN.json'),classification=rows,ranking=ranking,
                source=read(CELA/'source.json'),
                adaptation={d:read(CELA/'adaptation'/f'{d}.json')['metrics'] for d in ('H0','H3')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['freeze','score','verify'])
    args=parser.parse_args()
    if args.phase=='freeze':
        publish(B/'FROZEN.json',seal())
    elif args.phase=='score':
        publish(B/'scores.json',evaluate())
    elif read(B/'scores.json')!=evaluate():
        raise ValueError('Unified score replay differs')
