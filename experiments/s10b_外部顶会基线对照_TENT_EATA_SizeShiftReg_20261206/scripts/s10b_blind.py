"""Assemble all blind predictions with authenticated baselines and reference cuts."""
import numpy as np
from scipy.stats import rankdata

from s10b_io import (BASELINES,TTA_KINDS,groups,key_for,load,methods,prediction,prepared,read_npz,source_receipt,
                      train_name)
from s9_math import fusion
from s10_stats import q5


def boundary(r,candidate,ids,baseline):
    k=int((baseline>0).sum())
    if k==0:
        return 2.,0.,-1
    if k==len(ids):
        return -1.,0.,-1
    ix=np.lexsort((ids,-candidate,-r))[k-1]
    return float(r[ix]),float(candidate[ix]),int(ids[ix])


def tied_calls(score,secondary,ids,cut):
    r,s,i=cut
    return (score>r)|((score==r)&((secondary>s)|((secondary==s)&(ids<=i))))


def affiliation(dataset):
    norms=set()
    for i in (0,1):
        if dataset=='mut':
            norms.update((f'encoder.convs.{i}.nn.1',f'encoder.norms.{i}'))
        else:
            norms.update((f'layers.{i}.nn.1',f'norms.{i}'))
    return sorted(f'{name}.{p}' for name in norms for p in ('weight','bias'))


def fusion_variant(u,anchor,a,h):
    ref=anchor.refs
    ar,hr=[fusion(x,w,a[ref],anchor.a.wl[ref]) for x,w in ((a,anchor.a.wl),(h,anchor.h.wl))]
    if u.dataset=='mut':
        cut=boundary(ar[ref],a[ref],anchor.a.ids[ref],anchor.a.gine[ref])
        al,hl=(anchor.alpha*(x-cut[0]) for x in (ar,hr))
        calls=tied_calls(hr,h,anchor.h.ids,cut)
    else:
        al,hl=[anchor.alpha*x+anchor.intercept for x in (ar,hr)]
        calls=hl>=0
    return ar,hr,al,hl,calls


def rank_agreement(a,b):
    x,y=rankdata(a),rankdata(b)
    return float(np.corrcoef(x,y)[0,1]) if np.ptp(x) and np.ptp(y) else None


def assembled_unit(u,anchor,sizes,worker_data,pi,plan,device):
    pairs={}
    a_size,h_size=sizes
    out={'ids_A':anchor.a.ids,'ids_H':anchor.h.ids,'sizes_A':a_size,'sizes_H':h_size,
         'reference':anchor.refs}
    if u.dataset=='mol' and u.case=='H3':
        out['q5_H']=q5(anchor.h.ids,h_size)
    else:
        out['q5_H']=np.empty(0,dtype=np.int64)

    def register(name,a,h,la=None,lh=None,calls=None,secondary=None,calibrated=True):
        if la is None:
            la,lh=a,h
        if calls is None:
            calls=lh>=0 if u.dataset=='mol' else lh>0
        for key,value,ids in (('A',a,anchor.a.ids),('H',h,anchor.h.ids),('log_A',la,anchor.a.ids),
                              ('log_H',lh,anchor.h.ids),('call_H',calls,anchor.h.ids)):
            if value.shape!=ids.shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid blind prediction {u.name}/{name}/{key}')
            out[f'{name}__{key}']=value
        if secondary is not None:
            out[name+'__tie_H']=secondary
        cut=float(np.quantile(a[anchor.refs],1-pi)) if u.dataset=='mol' else int((anchor.h.gine>0).sum())
        pairs[name]=dict(calibrated=calibrated,threshold=cut)

    register('gine_raw',anchor.a.gine,anchor.h.gine)
    register('wl_raw',anchor.a.wl,anchor.h.wl,calibrated=u.dataset=='mut')
    register('fixed_fusion',anchor.a.rank,anchor.h.rank,anchor.a.fusion,anchor.h.fusion,
             anchor.h.fixed_calls,anchor.h.gine)
    all_methods=methods(plan)
    for name in all_methods:
        if name in BASELINES or name.endswith('_wl'):
            continue
        a,h=(worker_data[key_for(u,name,r)] for r in ('A','H'))
        register(name,a,h)
        register(name+'_wl',*fusion_variant(u,anchor,a,h),secondary=h)
    if set(pairs)!=set(all_methods):
        raise ValueError('Incomplete blind result matrix')
    gz=out['gine_repro__H']
    gap=float(np.max(np.abs(gz-anchor.h.gine)))
    comparison=dict(max_abs=gap,score_parity=gap<plan['replay'][device],
                    mean_abs=float(np.mean(np.abs(gz-anchor.h.gine))),
                    spearman=rank_agreement(gz,anchor.h.gine),
                    natural_agreement=float(np.mean(out['gine_repro__call_H']==out['gine_raw__call_H'])))
    return dict(methods=pairs,source_prior=pi,repro_H_blind=comparison),out


def validate_history(fit,expected,limit,kind):
    rows=fit['history']
    if (fit['affine_names']!=affiliation(kind) or len(rows)!=expected or
            fit['reset_count']!=sum(r['resets'] for r in rows) or
            [(r['epoch']) for r in rows]!=list(range(1,expected+1)) or
            not np.isfinite(fit['ln_delta_norm']) or fit['ln_delta_norm']<0 or
            any(not 0<=r['retained_fraction']<=r['reliable_fraction']<=1 for r in rows)):
        raise PermissionError('Invalid frozen TTA adaptation receipt')
    for role in ('before','after'):
        h,p=fit[role]['entropy'],fit[role]['mean_positive_probability']
        if not 0<=h<=limit+1e-12 or not 0<=p<=1:
            raise PermissionError('Invalid blind collapse diagnostics')


def assemble(folder,assets,plan):
    rows,arrays,sources={},{},{}
    for key,roster in groups(plan).items():
        first=roster[0]
        p=prediction(folder,key,'all')
        pred,note=read_npz(p),load(p.with_suffix('.json'))
        info=load(prepared(folder,key,'source').with_suffix('.json'))
        known_ids,known_labels=assets.source_info(first)
        src=read_npz(prepared(folder,key,'source'),[r+s for r in known_ids for s in ('_ids','_y')])
        target=read_npz(prepared(folder,key,'target'),('ids','n_ptr','cpu_replay','frozen_scores',
                                                       *(f'{u.case}_{r}' for u in roster for r in ('A','H'))))
        lookup={gid:i for i,gid in enumerate(target['ids'])}
        if len(lookup)!=len(target['ids']) or set(lookup)!=set(np.concatenate(
                [target[f'{u.case}_{r}'] for u in roster for r in ('A','H')])):
            raise PermissionError('Prepared target graph IDs differ from the role union')
        if (note['cpu_replay']!=info['errors'] or note['source_fisher']['count']!=len(src['train_ids'])
                or any(not np.array_equal(src[r+'_ids'],known_ids[r]) or
                       not np.array_equal(src[r+'_y'],known_labels[r]) for r in known_ids)
                or not np.isfinite(note['source_fisher']['total']) or note['source_fisher']['total']<0
                or note['device'] not in ('cpu','cuda')):
            raise PermissionError('Unexpected source Fisher or replay identity')
        needed={f'{u.case}_{r}' for u in roster for r in ('A','H')}
        cpu_extra={'val','cal'} if first.dataset=='mut' else {'val'}
        if (set(note['cpu_replay'])!=needed|cpu_extra or set(note['device_replay'])!=needed
                or any(not 0<=e<plan['replay']['cpu'] for e in note['cpu_replay'].values())
                or any(not 0<=e<plan['replay'][note['device']] for e in note['device_replay'].values())):
            raise PermissionError('Frozen replay coverage or error differs')
        grid={}
        for lam in plan['regularize']['lambda']:
            trial=load(source_receipt(folder,key,lam))
            if (trial['key']!=key or trial['lambda_value']!=lam or trial['inputs']!=src['train_ids'].tolist()
                    or trial['val_metric']!=info['meta']['validation_metric']
                    or trial['device']!=note['device'] or trial['frozen_validation']!=info['val_frozen']):
                raise PermissionError('Source training receipt identity differs')
            values=[x['validation'] for x in trial['history']]
            best=(min if first.dataset=='mut' else max)(values)
            protocol=plan['source_protocol'][first.dataset]
            epochs=list(range(1,len(values)+1))
            if (trial['val_value']!=best or trial['epoch']!=1+values.index(best)
                    or not np.isfinite(trial['cal_selection']) or not np.isfinite(values).all()
                    or [e['epoch'] for e in trial['history']]!=epochs
                    or any(not np.isfinite([e['ce'],e['mmd'],e['gradient_norm']]).all() or e['mmd']<0
                           or e['gradient_norm']<0 or (lam==0 and e['mmd']!=0) for e in trial['history'])
                    or (first.dataset=='mut' and len(values)!=protocol['epochs'])
                    or (first.dataset=='mol' and trial['cal_selection']!=best)
                    or (first.dataset=='mol' and (len(values)>protocol['epochs'] or
                         (len(values)<protocol['epochs'] and len(values)-trial['epoch']!=protocol['patience'])))):
                raise PermissionError('Source checkpoint does not follow registered selection')
            grid[lam]=trial
        sign=1 if first.dataset=='mut' else -1
        selected=min((x for x in grid if x>0),key=lambda lam:(sign*grid[lam]['cal_selection'],lam))
        if selected!=note['selected']:
            raise PermissionError('SizeShiftReg lambda selection used a different source criterion')
        a_fits={f'{kind}_ep{ep}':ep for kind in TTA_KINDS for ep in plan['adapt']['epochs']}
        if set(note['units'])!={u.name for u in roster}:
            raise PermissionError('Missing adaptation units')
        pk={key_for(u,name,r) for u in roster for r in ('A','H') for name in (
            *a_fits,*(train_name(x) for x in grid),'sizeshiftreg_selected','worker_ids','device_replay')}
        if set(pred)!=pk:
            raise PermissionError('Incomplete or extraneous worker predictions')
        for u in roster:
            anchor=assets.anchor(u)
            sizes=assets.role_sizes(u,anchor.a.ids,anchor.h.ids)
            histories=note['units'][u.name]
            if set(histories)!=set(a_fits):
                raise PermissionError('Missing adaptation history')
            for kind,ep in a_fits.items():
                validate_history(histories[kind],ep,np.log(2.),u.dataset)
            for role,row,size in zip(('A','H'),(anchor.a,anchor.h),sizes,strict=True):
                actual=pred[key_for(u,'worker_ids',role)]
                tag=f'{u.case}_{role}'
                if not np.array_equal(actual,row.ids) or not np.array_equal(target[tag],row.ids):
                    raise PermissionError('Worker predictions have a different target graph order')
                ix=[lookup[g] for g in row.ids]
                if not np.array_equal(np.diff(target['n_ptr'])[ix],size):
                    raise PermissionError('Prepared target graph sizes differ from the frozen geometry')
                cpu=target['cpu_replay'][ix]
                frozen=target['frozen_scores'][ix]
                gpu=pred[key_for(u,'device_replay',role)]
                observed=float(np.max(np.abs(gpu-frozen))) if gpu.shape==row.gine.shape else np.inf
                if (not np.isfinite(cpu).all() or not np.isfinite(frozen).all()
                        or np.max(np.abs(cpu-row.gine))>=plan['replay']['cpu']
                        or np.max(np.abs(frozen-row.gine))>=plan['replay']['cpu']
                        or observed!=note['device_replay'][tag]
                        or np.max(np.abs(gpu-row.gine))>=plan['replay'][note['device']]):
                    raise PermissionError('Worker replay differs from the authenticated frozen scores')
                if not np.array_equal(pred[key_for(u,'sizeshiftreg_selected',role)],
                                      pred[key_for(u,train_name(selected),role)]):
                    raise PermissionError('Selected SizeShiftReg predictions differ from source-selected grid row')
            scores,block=assembled_unit(u,anchor,sizes,pred,float(src['train_y'].mean()),plan,note['device'])
            rows[u.name]=dict(unit=vars(u),**scores,tta=histories,selected_lambda=selected)
            arrays.update({u.name+'__'+k:v for k,v in block.items()})
        repro=grid[0]['val_value']-info['val_frozen']
        sources[key]=dict(device=note['device'],selection=selected,source_fisher=note['source_fisher'],
                          repro_validation_delta=repro,repro_validation_parity=abs(repro)<plan['replay'][note['device']],
                          cpu_replay=note['cpu_replay'],device_replay=note['device_replay'],
                          trials={f'{x:g}':record for x,record in grid.items()})
    return dict(units=rows,sources=sources),arrays
