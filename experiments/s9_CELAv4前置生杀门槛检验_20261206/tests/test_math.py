from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose,assert_array_equal
from scipy.special import expit,logit,logsumexp,softmax

from s9_features import encode_graphs,extract_raw,fit_vocabulary,graph_values
from s9_math import (Compact,Conditional,Partition,_minimize,basis,conditional,
                     fit_eta,oracle_objective,regularized_em)

CFG=dict(ridge=.01,maxiter=200,gtol=1e-10,ftol=0.)


def cycle(n,start=0):
    return [(start+i,start+(i+1)%n) for i in range(n)]


def graph(n,edges):
    return np.arange(n)%3,sorted(tuple(sorted(e)) for e in edges),[1]*len(edges)


@pytest.mark.parametrize(('n','edges','wanted'),[
    (6,cycle(6),[1]*6),
    (7,cycle(6)+[(0,6)],[1]*6+[0]),
    (10,cycle(6)+[(0,6),(6,7),(7,8),(8,9),(9,1)],[2,2]+[1]*8),
    (12,cycle(6)+cycle(6,6)+[(0,6)],[1]*12),
    (9,cycle(5)+[(0,5),(5,6),(6,7),(7,8),(8,0)],[2]+[1]*8),
    (9,cycle(9),[0]*9),
])
def test_ring_role(n,edges,wanted):
    atoms,edges,bonds=graph(n,edges)
    assert graph_values(atoms,edges,bonds)[1]==wanted


def test_permutation_and_fivefold_copy():
    g=graph(7,cycle(6)+[(0,6)])
    a,e,b=g
    copies= (np.tile(a,5),[tuple(np.asarray(edge)+7*i) for i in range(5) for edge in e],b*5)
    ids=np.random.default_rng(281).permutation(7)
    inverse=np.argsort(ids)
    shuffled=(a[ids],[tuple(sorted((inverse[u],inverse[v]))) for u,v in e],b)
    raw=extract_raw(enumerate([g,copies,shuffled]))
    vocab=fit_vocabulary(raw,[0],dict(max_k=32,min_j=1))
    f,p,q=[encode_graphs(raw,[i],vocab) for i in range(3)]
    for name in ('a','k','j','in_support'):
        assert_array_equal(getattr(f,name),getattr(q,name)[inverse])
        assert_array_equal(np.tile(getattr(f,name),5),getattr(p,name))
    ctx=lambda row: row.context[row.node_context]
    assert_allclose(ctx(f),ctx(q)[inverse],atol=1e-13,rtol=0)
    assert_allclose(ctx(p),np.tile(ctx(f),(5,1)),atol=1e-13,rtol=0)
    c=compact()
    single=replace(c,ids=np.array([0]),sizes=np.array([4]),zero=np.array([0.]),
                   **{k:getattr(c,k)[:4] for k in ('context','k','j','supported','U_obs','M0','M1')})
    repeated=replace(single,sizes=np.array([20]),**{
        k:np.concatenate([getattr(single,k)]*5,axis=0) for k in ('context','k','j','supported','U_obs','M0','M1')})
    eta=np.array([.25,-.2,.1,-.42])
    v,w=[Partition.from_compact(x,[[0,1],[2,3]]).evaluate(eta)[0] for x in (single,repeated)]
    assert_allclose(v,w,atol=1e-13,rtol=0)


def compact():
    rng=np.random.default_rng(16)
    n,K,J=12,3,4
    raw=rng.normal(size=(n,K,J))
    a=rng.normal(size=(n,K))/2
    j=np.tile([0,1,2,3],3)
    k=np.zeros(n,dtype=np.int64)
    U=raw[:,0].copy()
    group=j//2
    U[(np.arange(J)//2)[None,:]!=group[:,None]]=-np.inf
    m0=logsumexp(raw-a[:,:,None],axis=1)
    m1=logsumexp(raw+a[:,:,None],axis=1)
    return Compact(np.arange(3),np.array([4,4,4]),np.arange(n),k,j,np.ones(n,bool),U,m0,m1,np.zeros(3))


def test_full_compact_algebra_and_class_cancellation():
    rng=np.random.default_rng(51)
    u=rng.normal(size=(4,3,5))
    a=rng.normal(size=(4,3))/2
    mask=rng.uniform(size=u.shape)>.35
    mask[:,0,:]=True
    u=np.where(mask,u,-np.inf)
    eta=rng.normal(size=5)
    m0,m1=(logsumexp(u+s*a[:,:,None],axis=1) for s in (-1,1))
    for s,M in ((-1,m0),(1,m1)):
        dense=u+s*a[:,:,None]+eta
        assert_allclose(logsumexp(dense,axis=(1,2)),logsumexp(M+eta,axis=1),atol=1e-13,rtol=0)
        assert_allclose(softmax(dense.reshape(4,-1),axis=1).reshape(4,3,5).sum(1),
                        softmax(M+eta,axis=1),atol=1e-13,rtol=0)
        assert_allclose(softmax(dense[:,0],axis=1),softmax(u[:,0]+eta,axis=1),atol=1e-13,rtol=0)


def test_helmert_gauge_nested_and_gradient():
    c=compact()
    comps,H,eff=basis(c)
    assert comps==[[0,1],[2,3]]
    assert_allclose(H.T@H,np.eye(2),atol=1e-13,rtol=0)
    assert_allclose(H.sum(0),0.,atol=1e-13)
    part=Partition.from_compact(c,comps)
    z=np.array([.34,.12])
    eta=H@z
    score,cache=part.evaluate(eta,cache=True)
    assert_allclose(part.evaluate(eta+np.array([43,43,-27,-27]))[0],score,atol=1e-13,rtol=0)
    assert_allclose(Partition.from_compact(c,[[0],[1],[2],[3]]).evaluate(eta)[0],0,atol=1e-13,rtol=0)
    one=Partition.from_compact(c,[[0,1,2,3]])
    assert_allclose(one.evaluate(eta+50)[0],one.evaluate(eta)[0],atol=1e-13,rtol=0)
    eps=np.eye(2)*1e-5
    for i in range(part.n):
        grad=H.T@part.gradient(cache,np.eye(part.n)[i])
        diff=[(part.evaluate(H@(z+d))[0][i]-part.evaluate(H@(z-d))[0][i])/2e-5 for d in eps]
        assert_allclose(grad,diff,atol=1e-8,rtol=0)

    def check(fun):
        val,g=fun(z)
        numerical=[(fun(z+d)[0]-fun(z-d)[0])/2e-5 for d in eps]
        assert_allclose(g,numerical,atol=1e-8,rtol=0)
    check(conditional(c,H,eff,.01))
    check(lambda beta:oracle_objective(part,H,np.array([-1.,0.,2.]),np.array([0,1,0]),2.,.1,beta))
    fit=fit_eta(c,CFG)
    assert fit['optimizer']['converged'] and fit['nll_drop']>=0.


def test_unregularized_population_recovers_eta():
    H=np.array([[1.],[-1.]])/np.sqrt(2)
    u=np.array([[.1,-.26],[.37,-.8]])
    true_z=np.array([.8])
    mass=np.array([.4,.6])
    observed=mass@softmax(u+H@true_z,axis=1)
    f=Conditional(u,mass,observed,0.,H,0.)
    z,_=_minimize(f,np.zeros(1),CFG)
    assert_allclose(H@z,H@true_z,atol=1e-6,rtol=0)


def test_nested_single_parent_cancels_with_nontrivial_helmert():
    c=compact()
    rng=np.random.default_rng(137)
    u=rng.normal(size=(len(c.j),2,4))
    u[:,0,2:]=-np.inf
    u[:,1,:2]=-np.inf
    a=rng.normal(size=(len(c.j),2,1))
    k=c.j//2
    obs=u[np.arange(len(k)),k]
    m0,m1=(logsumexp(u+s*a,axis=1) for s in (-1,1))
    nested=replace(c,k=k,U_obs=obs,M0=m0,M1=m1)
    comps,H,_=basis(nested)
    assert H.shape==(4,2)
    p=Partition.from_compact(nested,comps)
    delta,cache=p.evaluate(H@np.array([.3,-.8]),cache=True)
    assert_allclose(delta,0.,atol=1e-13,rtol=0)
    assert_allclose(p.gradient(cache,np.array([.1,.3,.9])),0.,atol=1e-13,rtol=0)


def test_em_recovery_regularization_and_limits():
    pi=.2
    a=logit(np.r_[np.full(440,.5),np.full(560,.04/.68)])
    cfg=dict(kappa=0.,odds_cap=5,tol=1e-10,maxiter=500)
    assert abs(regularized_em(a,pi,cfg)['pi']-.4)<1e-4
    fit=regularized_em(a,pi,dict(cfg,kappa=.05))
    fixed=(expit(a+fit['nu']).mean()+.05*pi)/1.05
    assert abs(fixed-fit['pi'])<1e-10 and pi<fit['pi']<.4
    for sign in (-1,1):
        s=regularized_em(np.full(30,sign*100.),pi,dict(cfg,kappa=.05))
        assert abs(s['nu']-sign*np.log(5))<1e-12


def test_partition_logspace_handles_extreme_tilt_with_partial_row_support():
    m0=np.array([[0.,1.,-np.inf],[-np.inf,0.,1.]])
    m1=np.array([[1.,0.,-np.inf],[-np.inf,1.,0.]])
    c=Compact(np.array([0]),np.array([2]),np.array([0,1]),np.array([0,0]),np.array([0,2]),
              np.array([True,True]),m0.copy(),m0,m1,np.array([0.]))
    part=Partition.from_compact(c,[[0,1,2]])
    out,cache=part.evaluate(np.array([0.,0.,1000.]),cache=True)
    grad=part.gradient(cache,np.array([1.]))
    assert np.isfinite(out).all() and np.isfinite(grad).all()
    assert abs(out[0]-0.5*(0.+1.))<1e-12
