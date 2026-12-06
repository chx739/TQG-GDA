"""Phase 1 adaptations. These entry points have no access to target labels."""
import numpy as np

from residual import ranking, reference_values
from s9_io import seed_for
from s9_math import Partition, fit_eta, fusion, regularized_em

SINGLES = ('fixed_fusion','gine_raw','wl_raw','cela_v4_struct','cela_v4_struct_beta1','cela_v4_gine_only',
           'cela_v4_gine_then_wl','cela_v4_flipped_eta','gine_flipped_eta',
           'struct_only_zero','struct_only_tilted','base_plus_em','cela_v4_full')
SHUFFLES = ('cela_v4_shuffled_eta','gine_shuffled_eta')


def natural(scores,default,dataset):
    if dataset=='mut':
        return np.where(scores==0.,default,scores>0.).astype(np.int8)
    return (scores>=0.).astype(np.int8)


def row(a,h,pi,dataset,*,logit=None,calls=None):
    is_logit = logit is not None
    cut = float(np.quantile(a,1-pi)) if dataset=='mol' else None
    return dict(reference_role='A',threshold=cut,reference_score=a,score=h,
                logit=logit,natural=calls if is_logit else None)


def prediction_for(anchor,dataset,pi,a,h,*,sort_a=None,sort_h=None,calls=None):
    default=anchor.h.fixed_calls
    return row(a if sort_a is None else sort_a,h if sort_h is None else sort_h,pi,dataset,
               logit=h,calls=natural(h,default,dataset) if calls is None else calls)


def blind_unit(unit,anchor,source,a,h,plan):
    beta,bias,pi = (source[k] for k in ('beta','intercept','pi_s'))
    if (a.ids.tolist(),h.ids.tolist()) != (anchor.a.ids.tolist(),anchor.h.ids.tolist()):
        raise ValueError('Compact target roles differ from their frozen rosters')
    adapt=fit_eta(a,plan['eta'])
    eta=np.asarray(adapt['eta'])
    comps=adapt['components']
    pa,ph=(Partition.from_compact(p,comps) for p in (a,h))
    da,dh=(p.evaluate(eta)[0] for p in (pa,ph))
    sa,sh=anchor.a,anchor.h
    zero_a,zero_h=beta*a.zero+bias,beta*h.zero+bias
    tilted_a,tilted_h=zero_a+beta*da,zero_h+beta*dh
    em=regularized_em(tilted_a,pi,plan['em'])
    em_base=regularized_em(sa.fusion,pi,plan['em'])
    proofs=dict(anchors=anchor.errors,fit=adapt,em=em,em_base=em_base,h_delta=dh,
                a_delta_norm=float(np.linalg.norm(da)),h_support_fraction=float(h.supported.mean()))
    dset=unit.dataset

    def pred(a,h,**kwargs):
        return prediction_for(anchor,dset,pi,a,h,**kwargs)

    sign=(sh.gine>0 if dset=='mut' else sh.gine>=0).astype(np.int8)
    wl_row=(pred(sa.wl,sh.wl,calls=(sh.wl>0.).astype(np.int8)) if dset=='mut'
            else row(sa.wl,sh.wl,pi,dset))
    methods=dict(fixed_fusion=pred(sa.fusion,sh.fusion,sort_a=sa.rank,sort_h=sh.rank,calls=sh.fixed_calls),
                 gine_raw=pred(sa.gine,sh.gine,calls=sign),wl_raw=wl_row,
                 cela_v4_struct=pred(sa.fusion+beta*da,sh.fusion+beta*dh),
                 cela_v4_struct_beta1=pred(sa.fusion+da,sh.fusion+dh),
                 cela_v4_gine_only=pred(sa.gine_cal+beta*da,sh.gine_cal+beta*dh),
                 struct_only_zero=pred(zero_a,zero_h),struct_only_tilted=pred(tilted_a,tilted_h))
    if dset=='mol':
        methods['fixed_fusion']['threshold']=float(np.quantile(sa.rank,1-pi))
    methods['base_plus_em']=pred(sa.fusion+em_base['nu'],sh.fusion+em_base['nu'],sort_a=sa.rank,sort_h=sh.rank)
    methods['cela_v4_full']=pred(sa.fusion+beta*da+em['nu'],sh.fusion+beta*dh+em['nu'],
                                 sort_a=sa.fusion+beta*da,sort_h=sh.fusion+beta*dh)
    ga,gh=sa.gine_cal+beta*da,sh.gine_cal+beta*dh
    ref=anchor.refs
    if dset=='mut':
        refit=ranking.fit_reference(a.ids[ref],ga[ref],sa.wl[ref])
        ra,_,cut=reference_values(refit,a.ids,ga,sa.wl)
        rh,bh,_=reference_values(refit,h.ids,gh,sh.wl)
        af,hf=anchor.alpha*(ra-cut),anchor.alpha*(rh-cut)
    else:
        ra,rh=(fusion(g,s.wl,ga[ref],sa.wl[ref]) for g,s in ((ga,sa),(gh,sh)))
        af,hf=anchor.alpha*ra+anchor.intercept,anchor.alpha*rh+anchor.intercept
        bh=(hf>=0.).astype(np.int8)
    methods['cela_v4_gine_then_wl']=pred(af,hf,sort_a=ra,sort_h=rh,calls=bh)
    if dset=='mut':
        methods['cela_v4_gine_then_wl']['secondary']=gh
    flip_a,flip_h=(p.evaluate(-eta)[0] for p in (pa,ph))
    methods['cela_v4_flipped_eta']=pred(sa.fusion+beta*flip_a,sh.fusion+beta*flip_h)
    methods['gine_flipped_eta']=pred(sa.gine_cal+beta*flip_a,sh.gine_cal+beta*flip_h)
    shuffled={name:[] for name in SHUFFLES}
    rng=np.random.default_rng(seed_for(plan['controls']['salt'],unit.name,'eta'))
    for _ in range(plan['controls']['eta_shuffles']):
        values=eta.copy()
        for group in comps:
            values[group]=rng.permutation(eta[group])
        x,z=(p.evaluate(values)[0] for p in (pa,ph))
        shuffled['cela_v4_shuffled_eta'].append(pred(sa.fusion+beta*x,sh.fusion+beta*z))
        shuffled['gine_shuffled_eta'].append(pred(sa.gine_cal+beta*x,sh.gine_cal+beta*z))
    return dict(unit=vars(unit),ids=h.ids,target_ids=a.ids,source_prior=pi,beta=beta,proofs=proofs,
                methods=methods,shuffled=shuffled)
