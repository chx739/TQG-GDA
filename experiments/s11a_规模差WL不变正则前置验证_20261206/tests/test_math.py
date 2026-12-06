import numpy as np
import pytest
from scipy.sparse import csr_matrix

import s11_operators
from fake_s11 import ToyAssets,toy_plan
from s10_laplacian import operator,scale_operator
from s10_linear import logistic_head
import s11_fit
from s11_fit import candidate_heads,fit_fold
from s11_io import PLAN,load,model_rows,source_key,units
from s11_operators import contrastive,geometry,supported_operator,weighted_affinities
from s11_report import evaluate_gates


def test_equal_size_edges_psd_translation_and_hard_gap():
    v=np.array([10,10,11,11,11])
    w=csr_matrix(np.ones((5,5))-np.eye(5))
    cfg=load(PLAN)['wl']
    size,same,hard,diag=weighted_affinities(w,v,cfg)
    assert np.all(size.toarray()[v[:,None]==v]==0.)
    assert diag['delta']==1 and hard.nnz==12
    z=np.random.default_rng(1).normal(size=(len(v),3))
    a,b=[supported_operator(z,x) for x in (size,same)]
    plus=contrastive(a,b,.5,cfg['trace_floor'])
    for d in (a,plus):
        assert np.max(np.abs(d-d.T))<1e-13
        assert np.linalg.eigvalsh(d).min()>=-1e-13
    k,l=[supported_operator(z+np.array([13,2,5]),x) for x in (size,same)]
    np.testing.assert_allclose(a,k,atol=1e-13,rtol=0)
    np.testing.assert_allclose(plus,contrastive(k,l,.5,cfg['trace_floor']),atol=1e-13,rtol=0)
    empty,_,empty_gap,_=weighted_affinities(w,np.full(5,10),cfg)
    line=np.arange(5.,dtype=float)[:,None]
    assert operator(line,empty)[0,0]==2.0  # S10a's iso convention stays available.
    assert not supported_operator(line,empty).any() and not supported_operator(line,empty_gap).any()
    partial=csr_matrix(([1.,1.],([0,1],[1,0])),shape=(5,5))
    expected=np.array([[.2]])
    np.testing.assert_allclose(supported_operator(line,partial),expected,atol=1e-13,rtol=0)


def test_contrast_zero_gamma_identity_and_degenerate_fit():
    d=np.diag([1.,2.,3.])
    assert np.array_equal(contrastive(d,d,0.,1e-8),d)
    dead=contrastive(d,d,100.,1e-8)
    assert np.array_equal(dead,np.zeros_like(d))
    z=np.random.default_rng(9).normal(size=(20,3))
    y=np.arange(len(z))%2
    plain=logistic_head(z,y,.01)
    held=candidate_heads(z,y,.01,{'contrastive_wl_debias/1':dead},
                         {'one':('contrastive_wl_debias',10.,1.)},plain)
    assert held['one'] is plain and np.isfinite(held['one'](z)).all()
    fast=candidate_heads(z,y,.01,{'contrastive_wl_debias/1':d},
                         {'one':('contrastive_wl_debias',3.,1.)},plain)['one']
    ref=logistic_head(z,y,.01,3*d)
    assert np.max(np.abs(fast(z)-ref(z)))<1e-6


def test_wl_cv_train_ids_and_independent_scaling(tmp_path,monkeypatch):
    plan=toy_plan(load(PLAN))
    assets=ToyAssets(tmp_path,plan)
    u=units(plan)[0]
    src=assets.source(u)
    observed=[]
    old=s11_operators.feature_counts
    def check_counts(pairs,depth):
        pairs=list(pairs)
        observed.append([gid for gid,_ in pairs])
        return old(iter(pairs),depth)
    monkeypatch.setattr(s11_operators,'feature_counts',check_counts)
    rows=dict(assets.source_graphs(u,src.train.ids))
    with pytest.raises(PermissionError):
        geometry(rows|{999:rows[0]},src.train,plan)
    g=geometry(rows,src.train,plan)
    assert observed[0]==sorted(src.train.ids.tolist())
    for ii,name in enumerate(('up','down'),start=1):
        fold=g['splits'][name]
        assert set(observed[ii])==set(src.train.ids[fold.train])
        assert set(observed[ii]).isdisjoint(src.train.ids[fold.val])
        grid={k:v for k,v in model_rows(plan).items() if v[0]=='contrastive_wl_debias'}
        original=fit_fold(src,fold,g['folds'][name],u.dataset,grid,plan,source_key(u),name)
        from dataclasses import replace
        x=src.train.mean_max.copy()
        x[fold.val]+=500
        changed=replace(src,train=replace(src.train,mean_max=x),yc=1-src.yc)
        perturb=fit_fold(changed,fold,g['folds'][name],u.dataset,grid,plan,source_key(u),name)
        assert perturb['rho']==original['rho']
        for k,head in original['heads'].items():
            assert np.array_equal(head.coef,perturb['heads'][k].coef)
        assert np.array_equal(perturb['scaler'].mean,x[fold.train].mean(0))


def test_p0_requires_same_candidate_and_paired_limits():
    plan=toy_plan(load(PLAN))
    a='size_weighted_wl/1'
    single,wl=a+'|single',a+'|wl'
    stat={'delta':.022,'low':.009}
    pass_row=lambda r:{'auc':r}
    strong={'methods':{single:{'auc':.71,'same_v':{'auc':.69}}}}
    mut={'paired':{wl:{'iso':pass_row(stat),'fixed_fusion':pass_row({'delta':0.,'low':-.004})}}}
    mol={'paired':{single:{'gine_raw':pass_row({'delta':0.,'low':-.009})},
                   wl:{'fixed_fusion':pass_row({'delta':0.,'low':-.009})}}}
    scopes={'mol/full_gine/H3':{'Q5':strong},'mol/strict_gine/H3':{'all':strong},
            'mut/node/P3':{'all':mut},'mut/edge/P3':{'all':mut},
            'mol/full_gine/H0':{'all':mol},'mol/strict_gine/H0':{'all':mol}}
    table=evaluate_gates(scopes,plan)
    assert table['status']=='PASS' and table['candidates'][a]['conditions']==[True,True,True]
    stat['low']=-.001
    assert evaluate_gates(scopes,plan)['status']=='FAIL'


def test_exposure_gate_calibrates_only_inside_source_training(tmp_path,monkeypatch):
    plan=toy_plan(load(PLAN))
    assets=ToyAssets(tmp_path,plan)
    u=units(plan)[0]
    src=assets.source(u)
    f=s11_operators.size_folds(src.train.ids,src.train.sizes,.7)['up']
    train,held=src.train.take(f.train),src.train.take(f.val)
    y,yv=src.y[f.train],src.y[f.val]
    inner=s11_fit.nested_indices(y,.8,np.random.default_rng(33))
    class Known:
        def predict(self,raw,row):
            assert set(row.ids)<=set(raw.ids)
            return .1+.8*(row.ids%2)
    class Inverted(Known):
        def predict(self,raw,row):
            return 1.-super().predict(raw,row)
    est=Known()
    calls=[]
    def fitted(raw,s,c,*args):
        assert set(raw.ids)==set(train.ids)
        assert set(s.ids)|set(c.ids)==set(train.ids) and not set(s.ids)&set(c.ids)
        assert not set(held.ids)&set(raw.ids)
        calls.append(1)
        return est,{}
    monkeypatch.setattr(s11_fit,'fitted',fitted)
    monkeypatch.setattr(s11_fit,'refit_exposure',lambda fitted,*_:fitted)
    plain=lambda z:np.zeros(len(z))
    x=lambda z:z
    fold=dict(train=train,val=held,labels=y,truth=yv,nested=inner,heads={'picked':plain},scaler=x)
    cfg=assets.old_plan['exposure']
    result=s11_fit.exposure_gate(u.dataset,src,fold,'source','picked',x,plain,est,cfg,plan)
    assert result['on'] and result['auc_gain']==.5 and result['nll_change']<0
    assert np.array_equal(result['validation_ids'],held.ids)
    est=Inverted()
    result=s11_fit.exposure_gate(u.dataset,src,fold,'source','picked',x,plain,est,cfg,plan)
    assert not result['on'] and result['reference'] is None and calls==[1,1]
