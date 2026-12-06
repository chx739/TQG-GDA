"""Fit and tune once per source model, before any target transforms."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit

from s10_assets import rooted_counts
from s10_exposure import fit_template
from s10_linear import Axes,Head,Scaler,logistic_head,nll,select_ridge
from s10_stats import auc
from s9_math import fusion

from s11_assets import trim_raw
from s11_exposure import Exposure,fitted,scaler_dict,scaler_from
from s11_io import PLAIN,PRIMARY,PROTOCOLS,model_rows,rng_for
from s11_operators import operators


def binary(y):
    return len(y)>1 and np.unique(y).size==2


def nested_indices(y,fraction,rng):
    """Class-stratified calibration carved only from the outer training fold."""
    parts=[rng.permutation(np.flatnonzero(y==label)) for label in (0,1)]
    if min(map(len,parts))<2:
        return None
    cut=[max(1,min(len(x)-1,int(len(x)*fraction))) for x in parts]
    return (np.sort(np.concatenate([x[:k] for x,k in zip(parts,cut,strict=True)])),
            np.sort(np.concatenate([x[k:] for x,k in zip(parts,cut,strict=True)])))


def quality(dataset,y,scores):
    return float(nll(y,scores).mean()) if dataset=='mut' else -auc(y,scores)


def head_dict(head):
    return dict(coef=head.coef,bias=head.bias,converged=head.converged)


def from_head(head,z):
    return z@np.asarray(head['coef'])+head['bias']


def candidate_heads(z,y,rho,mats,grid,base,*,exact_iso=False):
    out={}
    bases={}
    for name,(family,lam,gamma) in grid.items():
        if family==PLAIN:
            out[name]=base
            continue
        key=f'{family}/{gamma:g}' if family=='contrastive_wl_debias' else family
        op=mats[key]
        if not np.any(op):
            out[name]=base
            continue
        if exact_iso and name=='iso_wl_lap/1':
            out[name]=logistic_head(z,y,rho,lam*op)
            continue
        if key not in bases:
            eig,basis=np.linalg.eigh(op)
            bases[key]=(np.maximum(eig,0.),basis,z@basis)
        eig,basis,rotated=bases[key]
        # Whiten the fixed SPD penalty, preserving the unregularized bias.
        # The transformed objective has exactly the same minimum in w.
        inv=np.reciprocal(np.sqrt(rho+lam*eig))
        fit=logistic_head(rotated*inv,y,1.)
        out[name]=Head(basis@(fit.coef*inv),fit.bias,fit.converged)
    return out


def fit_fold(source,split,geom,dataset,grid,plan,key,nm):
    s,sv=source.train.take(split.train),source.train.take(split.val)
    y,yv=source.y[split.train],source.y[split.val]
    if not binary(y) or not binary(yv):
        return None
    # Inner ridge selection and outer geometry see distinct sanctioned inputs.
    ix=nested_indices(y,plan['cv']['nested_fraction'],rng_for(plan,key,nm,'inner'))
    rho=plan['cv']['fallback_rho']
    if ix is not None:
        fit,cal=ix
        sc=Scaler.fit(s.mean_max[fit])
        rho,_=select_ridge(sc(s.mean_max[fit]),y[fit],sc(s.mean_max[cal]),y[cal],plan['rho'])
    scale=Scaler.fit(s.mean_max)
    z,zv=scale(s.mean_max),scale(sv.mean_max)
    mat,_,geo_diag=operators(z,geom,plan)
    base=logistic_head(z,y,rho)
    heads=candidate_heads(z,y,rho,mat,grid,base)
    return dict(train=s,val=sv,labels=y,truth=yv,heads=heads,score={k:quality(dataset,yv,h(zv))
                 for k,h in heads.items()},scaler=scale,nested=ix,rho=rho,geometry=geo_diag)


def choose(grid,scores):
    # Source criteria are minimized. All ties use smaller lambda then gamma.
    return min(scores,key=lambda key:(scores[key],*grid[key][1:]))


def rank_calibration(scores,labels,rho):
    mean,std=float(scores.mean()),float(scores.std())
    if std<1e-12:
        return 0.,float(logit(labels.mean()))
    x=(scores-mean)/std
    def loss(p):
        s=p[0]*x+p[1]
        err=expit(s)-labels
        return float(nll(labels,s).mean()+.5*rho*p[0]**2),np.array([
            np.mean(err*x)+rho*p[0],np.mean(err)])
    opt=minimize(loss,(1.,logit(labels.mean())),jac=True,method='L-BFGS-B',bounds=[(0.,None),(None,None)],
                 options={'gtol':1e-9,'ftol':1e-13})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError('Source rank calibration did not converge')
    a=float(opt.x[0]/std)
    return a,float(opt.x[1]-a*mean)


def refit_exposure(est,raw,fold,dataset,cfg):
    s,y=fold['train'],fold['labels']
    vocab,[(v,tab)]=rooted_counts(raw,(s.ids,),s.ids)
    axes=Axes.fit(s.mean,cfg['background_axes'])
    xe=axes(s.mean)
    pos=dataset=='mol'
    members=tuple(fit_template(tab,v,xe,y if pos else 1-y,m.alpha,m.background,cfg['ridge'])
                  for m in est.models)
    return Exposure(axes,vocab,members,pos,est.index)


def exposure_gate(dataset,source,fold,key,chosen,full_scale,head,exposure,cfg,plan):
    opt=plan['gate_exposure']
    if fold is None or fold['nested'] is None:
        return dict(on=False,reason='single_class_or_short_fold',auc_gain=None,nll_change=None,
                    contrastive=chosen,reference=None)
    s,v=fold['train'],fold['val']
    y,yv=fold['labels'],fold['truth']
    fit,cal=fold['nested']
    # The outer held-out 30% is used only at the two metrics below. In
    # particular it is absent from the chemical vocabulary and template filtering.
    local=trim_raw(source.chemical,s.ids)
    est,_=fitted(local,s.take(fit),s.take(cal),y[fit],y[cal],dataset,cfg,opt['pairs'],
                 rng_for(plan,key,'gate-template'))
    est=refit_exposure(est,local,fold,dataset,cfg)
    gate_head=fold['heads'][chosen]
    scale=fold['scaler']
    raw_s,raw_v=gate_head(scale(s.mean_max)),gate_head(scale(v.mean_max))
    chem_s,chem_v=est.predict(local,s),est.predict(source.chemical,v)
    rank_s=fusion(raw_s,chem_s,raw_s,chem_s)
    rank_v=fusion(raw_v,chem_v,raw_s,chem_s)
    a,b=rank_calibration(rank_s,y,opt['calibration_rho'])
    gain=float(auc(yv,rank_v)-auc(yv,raw_v))
    nll_gain=float(nll(yv,a*rank_v+b).mean()-nll(yv,raw_v).mean())
    active=gain>=opt['min_auc_gain'] and nll_gain<=0.
    ref=None
    if active:
        sx,cx=(head(full_scale(r.mean_max)) for r in (source.train,source.cal))
        sy,cy=(exposure.predict(source.chemical,r) for r in (source.train,source.cal))
        calibration=fusion(cx,cy,sx,sy)
        al,be=rank_calibration(calibration,source.yc,opt['calibration_rho'])
        ref=dict(linear=sx,exposure=sy,alpha=al,beta=be)
    return dict(on=active,reason='thresholds',auc_gain=gain,nll_change=nll_gain,contrastive=chosen,
                validation_ids=v.ids,template_train_ids=s.ids[fit],template_cal_ids=s.ids[cal],
                reference=ref)


def fit_source(dataset,key,source,geometry,plan,upstream_plan):
    s,c=source.train,source.cal
    if (not np.array_equal(geometry['ids'],s.ids) or not np.array_equal(geometry['sizes'],s.sizes) or
            len(set(s.ids)&set(c.ids)) or not binary(source.y) or not binary(source.yc)):
        raise PermissionError('Source and geometry rosters or source classes differ')
    if set(source.chemical.ids)!=set(s.ids)|set(c.ids):
        raise PermissionError('Source fitting received chemistry outside S and C')
    models=model_rows(plan)
    scale=Scaler.fit(s.mean_max)
    z,zc=scale(s.mean_max),scale(c.mean_max)
    rho,base=select_ridge(z,source.y,zc,source.yc,plan['rho'])
    mat,same,diag=operators(z,geometry['full'],plan)
    heads=candidate_heads(z,source.y,rho,mat,models,base,exact_iso=True)
    grid={k:v for k,v in models.items() if v[0] in PRIMARY}
    score={k:quality(dataset,source.yc,heads[k](zc)) for k in grid}
    folds={name:fit_fold(source,geometry['splits'][name],geom,dataset,grid,plan,key,name)
           for name,geom in geometry['folds'].items()}
    cv_up,cv_down=folds.get('up'),folds.get('down')
    score_tables={
        'iid_val':score,
        'size_cv_up':cv_up['score'] if cv_up else score,
        'size_cv_bi':{k:(cv_up['score'][k]+cv_down['score'][k])/2 for k in grid} if cv_up and cv_down else score,
    }
    fallback={'iid_val':False,'size_cv_up':cv_up is None,'size_cv_bi':cv_up is None or cv_down is None}
    selection={}
    for family in PRIMARY:
        for proto in PROTOCOLS:
            selected=choose(grid,{k:v for k,v in score_tables[proto].items() if grid[k][0]==family})
            _,lam,gamma=grid[selected]
            opkey=f'{family}/{gamma:g}' if family=='contrastive_wl_debias' else family
            selection[f'{family}/{proto}']=dict(model=selected,lam=lam,gamma=gamma,
                      effective_lambda=lam if np.any(mat[opkey]) else 0.,
                      score=score_tables[proto][selected],fallback=fallback[proto])
    exp_cfg=upstream_plan['exposure']
    exposure,expo_diag=fitted(source.chemical,s,c,source.y,source.yc,dataset,exp_cfg,
                              plan['gate_exposure']['pairs'],rng_for(plan,key,'full-exposure'))
    opt=plan['gate_exposure']
    # The 30% gate holdout must not have selected its contrastive comparator.
    chosen=f'contrastive_wl_debias/{opt["lambda"]:g}/gamma={opt["gamma"]:g}'
    gate=exposure_gate(dataset,source,cv_up,key,chosen,scale,heads[chosen],exposure,exp_cfg,plan)
    size=mat['size_weighted_wl']
    rayleigh={}
    for name,h in heads.items():
        w=h.coef
        rayleigh[name]=float(max(w@size@w,0.)/(max(w@same@w,0.)+1e-12))
    folds_diag={}
    for name,split in geometry['splits'].items():
        f=folds.get(name)
        folds_diag[name]=dict(train_ids=s.ids[split.train],val_ids=s.ids[split.val],
                              rho=f['rho'] if f else None,geometry=f['geometry'] if f else None)
    return dict(key=key,train_ids=s.ids,cal_ids=c.ids,source_prior=float(source.y.mean()),rho=rho,
                scaler=scaler_dict(scale),heads={k:head_dict(h) for k,h in heads.items()},
                operators=diag,rayleigh=rayleigh,selection=selection,source_criteria=score_tables,
                folds=folds_diag,exposure=exposure.to_dict(),exposure_diagnostic=expo_diag,gate=gate)


def predict_source(model,row,chemical):
    z=scaler_from(model['scaler'])(row.mean_max)
    values={k:from_head(h,z) for k,h in model['heads'].items()}
    values.update({key:values[sel['model']] for key,sel in model['selection'].items()})
    out={k:(v,v) for k,v in values.items()}
    p=Exposure.from_dict(model['exposure']).predict(chemical,row)
    out['exposure_source']=(p,logit(np.clip(p,1e-9,1-1e-9)))
    g=model['gate']
    if g['on']:
        ref=g['reference']
        rank=fusion(values[g['contrastive']],p,ref['linear'],ref['exposure'])
        out['gated_exposure']=(rank,rank*ref['alpha']+ref['beta'])
    else:
        out['gated_exposure']=out[g['contrastive']]
    return out
