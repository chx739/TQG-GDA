from itertools import combinations, product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from s10_assets import rooted_counts, tu_edges
from s10_blind import fusion_calls, fusion_cut
from s10_bridge import fit as fit_bridge, independent_j, moment, projection, strength
from s10_eval import normalized_influence
from s10_exposure import event_loss, fit_template, probability, regret
from s10_laplacian import neighbors, operator, wl_features
from s10_linear import logistic_head, nll
from s10_node_math import density_fit, pooled, weights
from s10_stats import PairAUC, auc, bootstrap_delta, independent_pairs, rank_gain_bounds, same_size_pairs, sampled_ap
from s9_features import Raw


def test_rank_gain_bounds_attained_with_ties():
    old = np.array([1.,2.,1.,2.,5.])
    new = np.array([5.,1.,1.,3.,3.])
    for k in range(1,len(old)):
        differences = []
        for positive in combinations(range(len(old)),k):
            labels = np.isin(np.arange(len(old)), positive)
            differences.append(auc(labels,new)-auc(labels,old))
        assert rank_gain_bounds(old,new,k)==pytest.approx((min(differences),max(differences)),abs=1e-14)
        assert rank_gain_bounds(old,old,k)==(0,0)


def test_vocab_ties_independent_of_held_cache_numbering():
    atom = np.array([1,2,2,2,3])
    ids = np.array([42,55,21])
    ptr = np.array([0,2,4,5])
    sig = np.array([0,1,1,1,2])
    ring = np.array([0,0,0,1,0])
    numeric = Raw(ids,ptr,atom,sig,ring,np.zeros(5),np.zeros(5),[(1,[]),(2,[]),(3,[])])
    perm = Raw(ids,ptr,atom,2-sig,ring,np.zeros(5),np.zeros(5),[(3,[]),(2,[]),(1,[])])
    roles = ([42],[55],[21])
    a,ac = rooted_counts(numeric,roles,[42])
    b,bc = rooted_counts(perm,roles,[42])
    assert a==b==((1,(),0),(2,(),0),'OTHER')
    assert all(np.array_equal(x,y) for (_,x),(_,y) in zip(ac,bc,strict=True))
    assert ac[2][1].tolist()==[[0,0,1]]


def test_same_and_near_size_auc_ties_and_coverage():
    v,y,s = np.array([1,1,2,2,3,4,6]), np.array([1,0,1,0,1,0,1]), np.array([4,4,3,1,2,5,8.])
    eq = PairAUC(y,v,s,0).score()
    assert eq == dict(auc=.75,pairs=2,positives=2,coverage=2/12)
    assert PairAUC(y,v,s + 129. * v,0).score() == eq
    for radius in (0,2):
        pairs = [(i,j) for i,j in product(np.flatnonzero(y==1),np.flatnonzero(y==0)) if abs(v[i]-v[j])<=radius]
        expected = np.mean([(1+np.sign(s[i]-s[j]))/2 for i,j in pairs])
        assert PairAUC(y,v,s,radius).score()['auc']==expected
    only = same_size_pairs(v,100,np.random.default_rng(8))
    assert set(map(tuple,only.T)) == {(0,1),(2,3)}
    order = np.array([4,2,6,3,5,1,0])
    w = np.ones((2,len(s)),dtype=int)
    assert np.all(bootstrap_delta(y[order],v[order],s[order],-s[order],w,0)==.5)
    from sklearn.metrics import average_precision_score
    weight = np.array([[1,0,3,2,3,0,2],[1,2,0,0,1,1,1]])
    assert sampled_ap(y,s,weight)==pytest.approx([average_precision_score(y,s,sample_weight=r) for r in weight])


def test_hazard_numerics_simplex_and_exact_population_regret():
    z = np.array([-1000.,-1.,0.,30.])
    y = np.array([1,1,0,1])
    p,n = event_loss(y,z)
    assert np.isfinite(p).all() and np.isfinite(n).all() and p[0]==1000
    assert probability(z,True)[[0,-1]].tolist()==[0.,1.]
    assert probability(z,False)[[0,-1]].tolist()==[1.,0.]
    counts = np.array([[1,2],[3,1],[1,3],[3,3],[0,2],[2,0]])
    model = fit_template(counts, counts.sum(1),np.zeros((6,1)),np.array([0,1,0,1,0,1]),.5,False,.0001)
    assert np.all(model.theta>0) and model.theta.sum()==pytest.approx(1.,abs=1e-14)
    p = np.array([.2,.5,.5,.6,.05])
    score = np.array([.1,.3,.4,.3,.6])
    def soft_auc(s):
        return sum(p[i]*(1-p[j])*(1+np.sign(s[i]-s[j]))/2 for i,j in product(range(len(p)),repeat=2)) / (
            p.sum()*(1-p).sum())
    rng = np.random.default_rng(5)
    pairs = independent_pairs(len(p),100,rng)
    assert regret(p,score,pairs)==pytest.approx(soft_auc(p)-soft_auc(score),abs=1e-12)
    assert regret(np.zeros_like(p), score,pairs) is None


@pytest.mark.parametrize('sign',[1.,-1.])
def test_proxy_bridge_exact_rotated_population(sign):
    # Instrument cells observe an exogenous binary environment, repeated with
    # balanced errors conditional on the cell. Both signs describe the same law.
    z = np.eye(4).repeat(2,axis=0)
    latent = np.repeat([-1.,-.5,.5,1.],2)
    eps = np.tile([-.25,.25],4)
    y = .45 + .3*latent + .1*eps
    w = np.column_stack((np.ones(len(y)),sign*(latent+eps)))
    a,m = moment(w,z,y,0.)
    assert np.max(np.abs(z.T @ (y-w@a))) < 1e-13
    xt = np.column_stack((np.ones(5),np.linspace(-.5,.7,5)))
    wt = np.column_stack((np.ones(5),sign*xt[:,1]))
    b,_,_ = projection(xt,wt,0.,a)
    assert np.max(np.abs(xt @ b-(.45+.3*xt[:,1]))) < 1e-13


def test_fold_local_bridge_keeps_deployment_coordinates_and_null_basis():
    seed = np.random.default_rng(132)
    def role(v):
        v=np.asarray(v)
        return SimpleNamespace(ids=np.arange(len(v)),sizes=np.full(len(v),20),
                               counts=np.column_stack((v,20-v)),wl=v+seed.uniform(-1,1,len(v)),
                               q90=seed.normal(size=(len(v),2)),mean=v[:,None],maximum=np.zeros((len(v),1)))
    labels=np.repeat([0.,1.],[57,44])
    s=role(20*labels)
    c=role(20*labels[:])
    a=role(np.tile(np.arange(1,20),4))
    h=role(np.arange(1,20))
    cfg=dict(w_axes=1,x_axes=1,folds=5,seed=42,tau_a=[0.,0.],tau_x=1e-12,
             weak_bound=1,permutations=7,bootstrap=5)
    x,coeffs,_=fit_bridge((s,c,a,h),labels,labels,(np.arange(38),np.arange(38,76)),cfg,seed,200)
    assert np.max(np.abs(x[2]@coeffs[1]-h.mean[:,0]/20))<1e-10
    w=np.column_stack((np.ones(12),np.zeros((12,2))))
    z=np.eye(4).repeat(3,axis=0)
    assert strength(w,z,seed,5)[-1].shape==(3,2)
    yy=np.repeat([0,0,1,1],3)
    ww=np.column_stack((np.ones(12),yy))
    aa,_=moment(ww,z,yy,.01)
    audit=independent_j(ww,z,yy,aa,True)
    assert audit['p'] is None or audit['p']>.9
    assert np.max(np.abs(audit['orthogonal_residual']))<1e-13


def test_rank_bound_keeps_weak_axis_when_other_axes_are_strong():
    rng=np.random.default_rng(2)
    cells=np.resize(np.arange(8),1200)
    z=np.eye(8)[cells]
    signal=rng.normal(size=(8,4))[cells]+.5*rng.normal(size=(1200,4))
    w=np.column_stack((np.ones(1200),signal,rng.normal(size=1200)))
    observed,benchmark,_,lower,_,weak=strength(w,z,rng,200)
    assert np.all(observed>benchmark)
    assert np.count_nonzero(lower>0)==4 and weak.shape==(6,1)
    assert abs(weak[-1,0])>.9


def test_independent_gmm_j_ignores_ridge_and_rejects_rank_loss():
    rng=np.random.default_rng(23)
    cells=np.resize(np.arange(8),2048)
    z=np.eye(8)[cells]
    m=np.linspace(-.15,.15,8)[cells]
    w=np.column_stack((np.ones(len(m)),m+rng.choice([-.8,.8],size=len(m))))
    y=(rng.random(len(m))<.5+.5*m).astype(float)
    a=independent_j(w,z,y,np.array([.5,.5]),True)
    b=independent_j(w,z,y,np.array([.4,5.]),True)
    assert a['df']==6 and a['p']==b['p']
    assert a['orthogonal_residual']==pytest.approx(b['orthogonal_residual'],abs=1e-13)
    weak=independent_j(np.column_stack((w,np.zeros(len(w)))),z,y,np.array([.4,5.,8.]),True)
    assert weak['moment_rank']==2 and weak['p'] is None and weak['j'] is None


def test_normalized_influence_matches_finite_difference():
    from scipy.special import expit

    rng=np.random.default_rng(37)
    s,h=rng.normal(size=(40,3)),rng.normal(size=(15,3))
    y,yh=np.repeat([0.,1.],[30,10]),np.repeat([0.,1.],[3,12])
    ridge=.2
    base=logistic_head(s,y,ridge)
    xs,xh=np.column_stack((s,np.ones(len(s)))),np.column_stack((h,np.ones(len(h))))
    ps=expit(base(s))
    hess=xs.T@(xs*(ps*(1-ps))[:,None])/len(s)+np.diag([ridge]*3+[0])
    tg=xh.T@(expit(base(h))-yh)/len(h)
    given=-normalized_influence(xs*(ps-y)[:,None],hess,tg)/len(s)
    plus,minus=np.ones(len(s)),np.ones(len(s))
    plus[2]+=.01
    minus[2]-=.01
    fd=(nll(yh,logistic_head(s,y,ridge,weights=plus)(h)).mean() -
        nll(yh,logistic_head(s,y,ridge,weights=minus)(h)).mean())/.02
    assert given[2]==pytest.approx(fd,abs=1e-6)


def test_tu_orientations_and_lexicographic_fusion_ties():
    a=tu_edges(np.array([[0,1]]),np.array([2]),2)
    b=tu_edges(np.array([[1,0],[0,1]]),np.array([2,2]),2)
    assert a==b==([(0,1)],[2])
    score,secondary,ids=np.full(4,.5),np.array([3.,2.,2.,2.]),np.array([4,3,2,1])
    cut=fusion_cut(score,secondary,ids,np.array([1.,1.,-1.,-1.]))
    assert cut==(.5,2.,1)
    assert fusion_calls(score,secondary,ids,cut).tolist()==[True,False,False,True]


def test_knn_tie_source_projection_psd_and_translation():
    n = 7
    phi = sparse.csr_matrix(np.ones((n,3))/np.sqrt(3))
    ids = np.arange(n)[::-1]
    w = neighbors(phi,ids,2)
    assert np.array_equal(w.toarray(),w.T.toarray())
    assert np.array_equal(np.flatnonzero(w.toarray()[0]),[5,6])
    z = np.random.default_rng(2).normal(size=(n,4))
    matrix = operator(z,w)
    assert np.linalg.eigvalsh(matrix).min() >= -1e-13
    assert np.max(np.abs(matrix-operator(z+np.arange(4),w))) < 1e-13
    # Target-only colors are absent from the normalization denominator.
    _, target = wl_features({0:[{0:3},{8:3}],1:[{0:1,1:99},{9:12}]},
                            np.array([0]),np.array([1]),1)
    assert target.toarray().tolist()==[[1.,0.]]


def test_density_ratio_removes_background_and_keeps_measures_balanced():
    source = np.r_[np.zeros(50),np.ones(50)][:,None]
    target = np.r_[np.zeros(150),np.ones(50)][:,None]
    model = density_fit(source,target,1e-10)
    w = weights(target,model,(.2,5.))
    assert pooled(target,np.array([len(target)]),w)[0,0]==pytest.approx(.5,abs=1e-6)
    assert np.isclose(w[:150],2/3,atol=1e-6).all()
    assert np.isclose(w[150:],2,atol=1e-6).all()
    assert weights(np.array([[-100.],[100.]]),model,(.2,5.)).tolist()==[.2,pytest.approx(5.)]
