"""Complete label-free prediction matrix with source-matched controls."""
import numpy as np
from scipy.special import logit

from s10_exposure import analyze as exposure
from s10_bridge import fit as bridge
from s10_laplacian import fit as laplacian
from s10_linear import Scaler, select_ridge
from s10_io import BASELINES, rng_for
from s10_stats import bounds_report, halves, q5, reorder, same_size_pairs, spearman
from s9_math import fusion


def families(plan):
    return ['exposure_partial_id','dual_proxy_bridge','bridge_ridge_sensitivity',
            'bridge_size_shuffle',
            *(f'target_wl_laplacian/{v:g}' for v in plan['laplacian']['lambda']),
            'excess_covariance','node_dr_all/head','node_dr_neg/head','node_dr_all/source','node_dr_neg/source']


def variants(family):
    return ('single','wl','gine') if family == 'exposure_partial_id' else ('single','wl')


def method_name(family,role,view):
    return f'{family}|{role}|{view}'


def methods(plan):
    return list(BASELINES)+[method_name('bridge_label_ridge','S',view) for view in ('single','wl')]+[
                            method_name(family,role,view) for family in families(plan)
                            for view in variants(family) for role in ('A','S')]


def rank_pairs(plan):
    return [(f,v,method_name(f,'A',v),method_name(f,'S',v)) for f in families(plan) for v in variants(f)]


def clipped_logit(p):
    return logit(np.clip(p,1e-9,1-1e-9))


def linear_cube(xa,xh,weights):
    return [(xa @ w,xh @ w) for w in weights]


def fusion_cut(reference_score,reference_secondary,reference_ids,gine):
    k=int(np.count_nonzero(gine>0))
    if k==0 or k==len(gine):
        return (2.,0.,-1) if k==0 else (-1.,0.,-1)
    ix=np.lexsort((reference_ids,-reference_secondary,-reference_score))[k-1]
    return float(reference_score[ix]),float(reference_secondary[ix]),int(reference_ids[ix])


def fusion_calls(score,secondary,ids,boundary):
    rank,tie,id_cut=boundary
    return (score>rank) | ((score==rank) & ((secondary>tie) | ((secondary==tie) & (ids<=id_cut))))


def blind_unit(unit,data,geometry,node,plan):
    s,c,a,h = data.roles
    y,yc,anchor = data.y,data.y_cal,data.anchor
    a_parts = halves(len(a.ids),rng_for(plan,unit.name,'half'))
    q = unit.dataset == 'mol' and unit.case == 'H3'
    aq = q5(a.ids,a.sizes) if q else np.arange(len(a.ids))
    hq = q5(h.ids,h.sizes) if q else np.arange(len(h.ids))
    target_refs = [np.arange(len(a.ids)),aq] if q else [np.arange(len(a.ids))]
    pi = float(y.mean())
    budget = int(np.count_nonzero(h.gine > 0))
    payload = dict(h_ids=h.ids,a_ids=a.ids,h_sizes=h.sizes,a_sizes=a.sizes,
                   h_q5=hq,a_q5=aq,ref=anchor.refs,oracle_sy=y,oracle_source=s.mean_max,
                   oracle_h=h.mean_max)
    rows, families_diag = {}, {}
    def record(name,sa,sh,la=None,lh=None,decision=None,secondary=None,secondary_a=None,
               calibrated=True,boundary=None):
        la,lh = (sa,sh) if la is None else (la,lh)
        decision = (lh>=0 if unit.dataset=='mol' else lh>0) if decision is None else decision
        for k,arr,length in (('A',sa,len(a.ids)),('H',sh,len(h.ids)),('A_logit',la,len(a.ids)),
                             ('H_logit',lh,len(h.ids)),('H_call',decision,len(h.ids))):
            if np.shape(arr)!=(length,) or not np.isfinite(arr).all():
                raise ValueError(f'Non-finite or missing {name}/{k}')
            payload[name+'__'+k] = arr
        if secondary is not None:
            payload[name+'__tie'] = secondary
        if secondary_a is not None:
            payload[name+'__tie_a'] = secondary_a
        rows[name] = dict(cut=float(np.quantile(sa[anchor.refs],1-pi)) if unit.dataset=='mol' else budget,
                          calibrated=calibrated,natural_boundary=boundary)

    record('gine_raw',a.gine,h.gine)
    record('wl_raw',a.wl,h.wl,calibrated=unit.dataset=='mut')
    record('fixed_fusion',anchor.a.rank,anchor.h.rank,anchor.a.fusion,anchor.h.fusion,
           anchor.h.fixed_calls,secondary=h.gine)

    def transformed(aa,hh,view,prob):
        if view=='single':
            return (aa,hh,clipped_logit(aa) if prob else aa,clipped_logit(hh) if prob else hh),None,None
        reference=anchor.refs
        va,vh=(a.wl,h.wl) if view=='wl' else (a.gine,h.gine)
        ra,rh=[fusion(v,w,aa[reference],va[reference]) for v,w in ((aa,va),(hh,vh))]
        boundary=None
        intercept=anchor.intercept
        if unit.dataset=='mut':
            boundary=fusion_cut(ra[reference],aa[reference],a.ids[reference],a.gine[reference])
            intercept=-anchor.alpha*boundary[0]
        calls=fusion_calls(rh,hh,h.ids,boundary) if boundary is not None else None
        return (ra,rh,anchor.alpha*ra+intercept,anchor.alpha*rh+intercept),calls,boundary

    def register(family,target,control,part_scores,*,prob=False):
        for view in variants(family):
            for role,score in (('A',target),('S',control)):
                values,calls,boundary=transformed(*score,view,prob)
                record(method_name(family,role,view),*values,decision=calls,
                       secondary=score[1] if view!='single' else None,
                       secondary_a=score[0] if view!='single' else None,boundary=boundary)
            different = [transformed(*scores,view,prob)[0][:2] for scores in part_scores]
            checks = dict(a_spearman=spearman(different[0][0],different[1][0]),
                          h_spearman=spearman(different[0][1],different[1][1]))
            families_diag.setdefault(family,{})[view] = checks

    probs, ai, si, hi, diag_e, oracle_e = exposure(data.roles,y,yc,unit.dataset,a_parts,target_refs,
                                                   plan['exposure'],plan['pairs'],rng_for(plan,unit.name,'exposure'))
    exposure_score = lambda ix: (probs[2][:,ix],probs[3][:,ix])
    register('exposure_partial_id',exposure_score(ai),exposure_score(si),[exposure_score(i) for i in hi],prob=True)
    payload['oracle_exposure'] = oracle_e

    designs, coeffs, diag_b = bridge(data.roles,y,yc,a_parts,plan['bridge'],rng_for(plan,unit.name,'bridge'),plan['pairs'])
    xc,xa,xh = designs
    bs,ba,bh,b_label,b_shuffle,half_shuffle,bs_alt,ba_alt,half_alt = coeffs
    register('dual_proxy_bridge',*linear_cube(xa,xh,(ba,bs)),linear_cube(xa,xh,bh),prob=True)
    # For additional source baselines and ablations, expose paired ranks on the same frozen chart.
    register('bridge_ridge_sensitivity',*linear_cube(xa,xh,(ba_alt,bs_alt)),
             linear_cube(xa,xh,half_alt),prob=True)
    register('bridge_size_shuffle',*linear_cube(xa,xh,(b_shuffle,bs)),
             linear_cube(xa,xh,half_shuffle),prob=True)
    for view in ('single','wl'):
        values,calls,boundary=transformed(xa@b_label,xh@b_label,view,True)
        record(method_name('bridge_label_ridge','S',view),*values,decision=calls,
               secondary=xh@b_label if view=='wl' else None,
               secondary_a=xa@b_label if view=='wl' else None,boundary=boundary)
    payload['oracle_bridge'] = xh
    zs, heads, diag_l = laplacian(data.roles,y,yc,a_parts,geometry,plan['laplacian'])
    za,zh = zs[2:]
    diag_l['optimizer'] = {}
    for name,(at,st,half_heads) in heads.items():
        register(name,(at(za),at(zh)),(st(za),st(zh)),[(p(za),p(zh)) for p in half_heads])
        diag_l['optimizer'][name] = [at.converged,st.converged,*[p.converged for p in half_heads]]

    scaler = Scaler.fit(s.mean)
    rho, mean_head = select_ridge(scaler(s.mean),y,scaler(c.mean),yc,plan['node']['rho'])
    diag_n = dict(rho=rho,source_sample_n=node['source_sample_n'],target_sample_n=node['target_sample_n'],
                  replay={key:float(value) for key,value in node.items() if key.startswith('error_')},fit={})
    for tag,r in zip(('source','cal','A','H'),data.roles,strict=True):
        if (not np.array_equal(node['ids_'+tag],r.ids)
                or np.max(np.abs(node['replay_'+tag]-r.gine))>=1e-5):
            raise ValueError('Node stream does not match the frozen role')
    for mode in ('node_dr_all','node_dr_neg'):
        diag_n['fit'][mode] = [bool(node[f'{mode}_{i}_converged']) for i in range(3)]
        for head in ('head','source'):
            def values(ix):
                aa,hh = node[f'{mode}_{ix}_A'],node[f'{mode}_{ix}_H']
                if head == 'head':
                    return a.gine+(aa-a.mean)@data.head_mean,h.gine+(hh-h.mean)@data.head_mean
                return mean_head(scaler(aa)),mean_head(scaler(hh))
            control = (a.gine,h.gine) if head == 'head' else (mean_head(scaler(a.mean)),mean_head(scaler(h.mean)))
            register(f'{mode}/{head}',values(0),control,[values(1),values(2)])

    for label, ix in (('all',np.arange(len(a.ids))),('Q5',aq)) if q else (('all',np.arange(len(a.ids))),):
        pairs = same_size_pairs(a.sizes[ix],plan['pairs'],rng_for(plan,unit.name,label,'reorder'))
        refs = [payload[n+'__A'][ix] for n in ('gine_raw','fixed_fusion')]
        for family,view,at,st in rank_pairs(plan):
            new, old = (payload[name+'__A'][ix] for name in (at,st))
            ctrl = dict(zip(('gine_raw','fixed_fusion','source'),(*refs,old),strict=True))
            families_diag[family][view][label] = dict(
                bounds={name:bounds_report(v,new,plan['priors'][unit.dataset]) for name,v in ctrl.items()},
                reorder={name:reorder(ctrl[name],new,pairs) for name in ('gine_raw','source')},
                pairs=pairs.shape[1])
    if set(rows) != set(methods(plan)):
        raise ValueError('Incomplete carrier predictions')
    return dict(unit=vars(unit),anchor=anchor.errors,pi_s=pi,notes=families_diag,methods=rows,
                vocab=data.vocabulary,carrier=dict(exposure=diag_e,bridge=diag_b,laplacian=diag_l,node=diag_n)),payload
