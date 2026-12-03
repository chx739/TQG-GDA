"""Post-freeze development metrics, graph-cluster intervals and mechanism audit."""
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from access import EXP, read_evaluation
from seal import RUN, load, save, unit_paths, verify_seal
from deploy import METHODS, deployed
import selector

def metrics(y, pred, baseline):
    action=np.asarray(pred['natural'])
    equal=np.asarray(pred['equal'],bool)
    base=np.asarray(baseline['equal'],bool)
    U=equal & ~base
    D=base & ~equal
    return dict(n=len(y),n_positive=int(action.sum()),positive_truth=int(y.sum()),
                natural_acc=float(np.mean(y==action)),natural_ba=float(balanced_accuracy_score(y,action)),
                equal_acc=float(np.mean(y==equal)),auc=float(roc_auc_score(y,pred['score'])),
                k=int(equal.sum()),n_U=int(U.sum()),n_D=int(D.sum()),tp_U=int(y[U].sum()),
                tp_D=int(y[D].sum()),delta_tp=int(y[U].sum()-y[D].sum()))

def summarize_unit(split,seed,track,case,path,freeze):
    d=load(path)
    o=load(path.with_suffix('.oracle.json'))
    p=load(RUN/'predictions'/path.name)
    if p!=deployed(d,o):
        raise PermissionError('Deployed predictions disagree with frozen rules')
    label=read_evaluation(split,case,p['ids'],freeze)
    y=np.array([label[i] for i in p['ids']])
    rows={m:metrics(y,item,p['methods']['gine']) for m,item in p['methods'].items()}
    data=dict(ids=p['ids'],s=d['H_raw']['s'],t=d['H_raw']['t'],w=d['W'],size=d['size'],y=y)
    audit={}
    for k,src in d['structure']['candidates'].items():
        truth=selector.audit(d['reference'],data,float(k),orientation=src['orientation'])
        default=d['structure']['by_scale']['1']['candidates'][k]
        outcome=truth['pi_diff']
        classification=('unknown' if outcome is None else
                        ('hit' if default['accepted'] else 'miss') if outcome>0 else
                        ('false_positive' if default['accepted'] else 'true_nonpositive'))
        audit[k]=dict(source=src['source'],source_ci=src['source_ci'],target_J_unlabeled=src['target'],
            target_ci=src['target_ci'],size_strata=src['size_strata'],epsilon_work=src['epsilon_work'],
            max_extra_drift=src['max_extra_drift'],orientation=src['orientation'],direction_supported=src['direction_supported'],
            target_labeled=truth,drift_exceeded=[None if a is None or b is None else a>b for a,b in
                zip((truth['d_0'],truth['d_1']),default['D'])],default=default,sign_assessment=classification)
    return dict(split=split,seed=seed,track=track,case=case,metrics=rows,choices=p['choices'],audit=audit,
        sensitivity=d['structure']['by_scale'],ce=d['ce'],source_fixed=d['source_fixed'],
        oracle_fit={k:v for k,v in o.items() if k not in ('ids','frozen_holdout_score','frozen_holdout_action')},
        n_reference=len(d['reference_ids']),n_judge=len(d['judge_ids'])),(y,p)

def clustered_intervals(observations, reps=2000):
    # Fixed strata of overlapping pool membership, synchronized across all seeds and methods.
    # A multinomial draw may repeat a graph -> cut through its copies only at the k-th boundary.
    pools={k[0:2]:set(p['ids']) for k,(y,p) in observations.items()}
    universe=sorted(set.union(*pools.values()))
    positions={i:j for j,i in enumerate(universe)}
    strata=defaultdict(list)
    for i in universe:
        strata[tuple(key for key,v in pools.items() if i in v)].append(positions[i])
    rng=np.random.default_rng(87301)
    weights=np.zeros((reps,len(universe)),np.int16)
    for members in strata.values():
        weights[:,members]=rng.multinomial(len(members),np.full(len(members),1/len(members)),size=reps)
    calc=defaultdict(list)
    for (split,case,seed),(y,p) in observations.items():
        ids=np.array(p['ids'])
        w=weights[:,[positions[i] for i in ids]]
        count=w.sum(1)
        base=np.asarray(p['methods']['gine']['natural'],int)
        k=w[:,base.astype(bool)].sum(1)
        by_key={}
        for name in ('gine','wl','mid','ce'):
            pred=p['methods'][name]
            scores=np.asarray(pred['score'])
            secondary=p['methods']['gine']['score'] if name=='mid' else np.zeros(len(y))
            order=np.lexsort((ids,-np.asarray(secondary),-scores))
            ordered=w[:,order]
            before=np.cumsum(ordered,axis=1,dtype=np.int32)-ordered
            included=np.clip(k[:,None]-before,0,ordered)
            by_key[name]=(included[:,y[order]==1].sum(1), (w[:,np.asarray(pred['natural'])==y].sum(1))/count)
        for m in METHODS:
            tp,acc=by_key[p['choices'][m]]
            tp0,acc0=by_key['gine']
            calc[(split,case,m)].append(np.stack([2*(tp-tp0)/count,acc-acc0]))
    units={key:np.mean(value,axis=0) for key,value in calc.items()}
    def interval(a):
        q=np.quantile(a,[.025,.975],axis=1)
        return dict(equal_acc_delta=q[:,0].tolist(),natural_acc_delta=q[:,1].tolist())
    per={f'{s}/{c}/{m}':interval(v) for (s,c,m),v in units.items()}
    pooled={m:interval(np.mean([v for (s,c,name),v in units.items() if name==m],axis=0)) for m in METHODS}
    contrasts={}
    for left,right in [('oracle','mid'),('oracle','wl'),('structure','source'),('mid','wl')]:
        diffs={(s,c):units[(s,c,left)]-units[(s,c,right)] for s,c in pools}
        contrasts[f'{left}-{right}']=dict(per_group={f'{s}/{c}':interval(v) for (s,c),v in diffs.items()},
                                           pooled=interval(np.mean(list(diffs.values()),axis=0)))
    return dict(per_group=per,pooled=pooled,paired=contrasts,unique_graphs=len(universe),resamples=reps)

def score():
    freeze=verify_seal()
    units=[]
    clusters=defaultdict(dict)
    for split,seed,track,case,path in unit_paths():
        row,pair=summarize_unit(split,seed,track,case,path,freeze)
        units.append(row)
        family=case if case.startswith('S3') else 'six'
        clusters[track,family][split,case,seed]=pair
    intervals={f'{t}/{fam}':clustered_intervals(obs) for (t,fam),obs in clusters.items()}
    group=defaultdict(list)
    for r in units:
        group[r['track'],r['split'],r['case']].append(r)
    summary={}
    for (tr,sp,c),members in group.items():
        base={m:{metric:float(np.mean([x['metrics'][m][metric] for x in members])) for metric in members[0]['metrics'][m]} for m in members[0]['metrics']}
        for m in base:
            base[m]['net_tp_sum_positions']=sum(x['metrics'][m]['delta_tp'] for x in members)
            base[m]['equal_acc_delta']=base[m]['equal_acc']-base['gine']['equal_acc']
        summary[f'{tr}/{sp}/{c}']=dict(methods=base,structure_choices=dict(Counter(x['choices']['structure'] for x in members)),
            sign_confusion=dict(Counter(a['sign_assessment'] for x in members for a in x['audit'].values())),
            fallback_rate=float(np.mean([x['choices']['structure']=='gine' for x in members])))
    save(EXP/'results_summary.json',dict(frozen_sha256=freeze,units=units,groups=summary,intervals=intervals,
        development_only=True,track_A='源选模折非独立参考',track_B='独立源校准',method_names=list(METHODS)))

