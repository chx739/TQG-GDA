"""Apply frozen source parameters and A's scoring-only rank reference."""
import numpy as np

from s10_blind import fusion_calls, fusion_cut
from s10_stats import q5
from s9_math import fusion

from s11_fit import predict_source
from s11_io import PLAIN,views

ISO='iso_wl_lap/1'


def make_blind(unit,model,target,old,plan):
    anchor,a,h,chemical=target
    if (model['train_ids']!=anchor.train or model['cal_ids']!=anchor.cal
            or not np.array_equal(a.ids,anchor.a.ids) or not np.array_equal(h.ids,anchor.h.ids)
            or set(a.ids)&set(h.ids) or
            (set(a.ids)|set(h.ids)) & (set(model['train_ids'])|set(model['cal_ids']))):
        raise PermissionError('Source model is bound to a different roster or target roles overlap')
    pa,ph=[predict_source(model,r,chemical) for r in (a,h)]
    pairs=(('excess_covariance|S|single',PLAIN),('target_wl_laplacian/1|S|single',ISO))
    errors={}
    for tag,ids,vals in (('A',a.ids,pa),('H',h.ids,ph)):
        if not np.array_equal(ids,old[tag.lower()+'_ids']):
            raise PermissionError('Frozen S10a parity roster disagrees')
        for old_name,key in pairs:
            previous=old[old_name+'__'+tag]
            error=float(np.max(np.abs(vals[key][0]-previous)))
            if not np.isfinite(error) or error>=plan['parity_tolerance']:
                raise ValueError(f'S10a source score parity failed for {unit.name}/{key}/{tag}: {error}')
            errors[tag+'/'+key]=error
    proof={}
    arrays=dict(A_ids=a.ids,H_ids=h.ids,A_sizes=a.sizes,H_sizes=h.sizes,reference=anchor.refs,
                H_q5=q5(h.ids,h.sizes) if unit.dataset=='mol' and unit.case=='H3' else np.empty(0,dtype=int))
    ref=anchor.refs
    budget=int(np.count_nonzero(anchor.h.gine>0))
    pi=model['source_prior']

    def record(name,aa,hh,la,lh,call=None,tie=None,calibrated=True):
        if call is None:
            call=lh>=0 if unit.dataset=='mol' else lh>0
        for suffix,value,ids in (('A',aa,a.ids),('H',hh,h.ids),('A_logit',la,a.ids),
                                 ('H_logit',lh,h.ids),('H_natural',call,h.ids)):
            if value.shape!=ids.shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid blind prediction {unit.name}/{name}/{suffix}')
            arrays[name+'__'+suffix]=value
        if tie is not None:
            arrays[name+'__H_tie']=tie
        proof[name]=dict(cut=float(np.quantile(aa[ref],1-pi)) if unit.dataset=='mol' else budget,
                         calibrated=calibrated)

    aa,hh=anchor.a,anchor.h
    record('gine_raw',aa.gine,hh.gine,aa.gine,hh.gine)
    record('wl_raw',aa.wl,hh.wl,aa.wl,hh.wl,calibrated=unit.dataset=='mut')
    record('fixed_fusion',aa.rank,hh.rank,aa.fusion,hh.fusion,hh.fixed_calls,hh.gine)
    for key,(sa,la) in pa.items():
        sh,lh=ph[key]
        record(key+'|single',sa,sh,la,lh)
        ra,rh=(fusion(s,w,sa[ref],aa.wl[ref]) for s,w in ((sa,aa.wl),(sh,hh.wl)))
        if unit.dataset=='mut':
            boundary=fusion_cut(ra[ref],sa[ref],a.ids[ref],aa.gine[ref])
            al,hl=(anchor.alpha*(r-boundary[0]) for r in (ra,rh))
            calls=fusion_calls(rh,sh,h.ids,boundary)
        else:
            al,hl=(anchor.alpha*r+anchor.intercept for r in (ra,rh))
            calls=hl>=0
        record(key+'|wl',ra,rh,al,hl,calls,sh)
    if set(proof)!=set(views(plan)):
        raise PermissionError('Incomplete registered prediction grid')
    return dict(unit=vars(unit),anchor=anchor.errors,source_key=model['key'],source_prior=pi,
                parity=errors,methods=proof),arrays
