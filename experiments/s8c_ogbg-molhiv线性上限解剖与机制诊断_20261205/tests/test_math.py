import subprocess
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from s8c_eval import best_ridges, cv_probe, folds_for, quintiles, score
import s8c_eval
from s8c_extract import node_pools, pool_view
from s8c_io import EXP, TORCH_PYTHON, load
from s8c_probes import fit_alignment, fusion, midrank, sld_em, threshold
from b_score import nll, pair_change
from phase_a import ranking_metrics

PLAN = load(EXP/'configs/plan.json')


def test_both_source_classifiers(tmp_path):
    subprocess.run([TORCH_PYTHON,'-B', str(Path(__file__).with_name('torch_fixture.py'))], cwd=tmp_path, check=True)


def test_pool_replication_and_quantile_boundary():
    x = np.arange(30., dtype=float).reshape(10, 3)
    x[-3:] = 99.
    a, b = node_pools(x), node_pools(np.repeat(x, 3, axis=0))
    for key in ('mean','max','q90','std'):
        assert_allclose(a[key], b[key], rtol=0, atol=1e-13)
    for name in ('mean_q90','mean_std'):
        assert_allclose(pool_view(a,name), pool_view(b,name), rtol=0, atol=1e-13)
    assert_allclose(a['sum']*3,b['sum'])
    assert_allclose(a['logsumexp'] + np.log(3),b['logsumexp'])
    boundary = np.array([[0.], [1.]])
    for m in (1,3):
        graph = np.repeat(boundary,m,axis=0)
        assert_array_equal(node_pools(graph)['q90'], np.quantile(graph, .9, axis=0))
    assert node_pools(boundary)['q90'][0] != node_pools(np.repeat(boundary,3,axis=0))['q90'][0]


def test_alignment_moments_and_h_exclusion():
    rng = np.random.default_rng(2)
    s = rng.normal(size=(100, 6)) + 2
    a = rng.normal(size=(150, 6)) @ rng.normal(size=(6, 6)) - 1
    h = rng.normal(size=(12, 6))
    stats = [fit_alignment(v[:len(s)], v[len(s):len(s)+len(a)], PLAN)
             for v in (np.vstack((s,a,h)), np.vstack((s,a,h*10000)))]
    for name in vars(stats[0]):
        assert_array_equal(getattr(stats[0], name), getattr(stats[1], name))
    align = stats[0]
    for method in ('center','zscore','coral'):
        assert_allclose(align.apply(a,method).mean(0),s.mean(0),atol=1e-12)
    assert_allclose(align.apply(a,'zscore').std(0),s.std(0),atol=1e-12)
    epsilon = PLAN['coral_epsilon'] * np.eye(s.shape[1])
    covariance = np.cov(align.apply(a,'coral'),rowvar=False) + align.coral.T @ epsilon @ align.coral
    assert_allclose(covariance,np.cov(s,rowvar=False)+epsilon,atol=1e-10)
    blocks = fit_alignment(s[:, :4], a[:, :4], PLAN, with_coral=False)
    assert_allclose(blocks.apply(a[:, :4], 'zscore').std(0), s[:, :4].std(0), atol=1e-12)


def test_sld_em_recovers_pure_prior_and_clips_odds():
    src = .2
    # P(X=1|Y=1)=.8 and P(X=1|Y=0)=.2: target prior .4 gives .44 high-score mass.
    p_hi, p_lo = .8*src/(.8*src+.2*(1-src)), .2*src/(.2*src+.8*(1-src))
    a = logit(np.r_[np.full(440,p_hi), np.full(560,p_lo)])
    cfg = PLAN['em']
    state = sld_em(a,src,cfg)
    assert state['converged'] and abs(state['pi_target']-.4) < 1e-4
    for sign in (-1,1):
        state = sld_em(np.full(12, sign*50.),src,cfg)
        assert state['boundary']
        assert abs(state['delta']-sign*np.log(5)) < 1e-14
        y = np.array([0,1,0,1])
        s = np.array([.1,.2,.4,.3])
        assert roc_auc_score(y,s) == roc_auc_score(y,s+state['delta'])


def test_s6_metrics_and_single_class_quintiles():
    y = np.array([0,0,1,1,0,1,0,1,0,1])
    s = np.linspace(-3,2,10)
    baseline = ranking_metrics(y,s)
    measurements = score(y,s,.3,True)
    for key in ('roc_auc','average_precision','pr_auc_trapezoid'):
        assert abs(measurements[key]-baseline[key]) < 1e-12
    assert abs(measurements['nll']-nll(y,s)) < 1e-12
    assert abs(pair_change(y,s,-s)['delta_roc_auc'] - (roc_auc_score(y,-s)-roc_auc_score(y,s))) < 1e-12
    rows = quintiles(np.arange(10),np.arange(10),y,{'one':s})
    assert rows[0]['metrics']['one'] == {'roc_auc':None,'average_precision':None}
    assert rows[1]['metrics']['one'] == {'roc_auc':None,'average_precision':None}


def test_fusion_keeps_mathematical_ties_for_auc_and_pair_change():
    ref = np.asarray([0.,1.,2.])
    ranks = fusion([-1.,0.],[2.,1.5],ref,ref)
    assert_array_equal(ranks, [5/12,5/12])
    assert roc_auc_score([0,1],ranks) == .5
    assert pair_change([0,1], ranks[::-1], ranks)['net_credit'] == 0.


def test_fold_fit_and_threshold_do_not_use_holdout(monkeypatch):
    y = np.arange(20)%2
    folds = folds_for(y, PLAN['cv'])
    x = np.arange(20.).reshape(-1,1)
    r = np.array([[-5.], [-3.], [-2.]])
    visited = []
    def fake(features, offset, used_y, rho, bias, cfg):
        visited.append(features[:, 0].astype(int).tolist())
        assert_array_equal(used_y,y[features[:,0].astype(int)])
        return np.ones(1), 0., {}
    monkeypatch.setattr(s8c_eval,'fit_linear',fake)
    out, pred = cv_probe(x,r,np.zeros(len(x)),np.zeros(len(r)),y,folds,.1,True,.2,PLAN['optimizer'])
    assert visited == [tr.tolist() for tr, _ in folds]
    assert_array_equal(pred,x[:,0])
    assert out['metrics']['top_source_rate_recall'] == 1.
    assert threshold(r[:,0],.2) < 0.
    assert_array_equal(midrank([0,1,2],[0,0,2]),[1/3,2/3,5/6])


def test_unconverged_cv_cannot_select_ridge():
    trials = {'0.1': dict(metrics=dict(roc_auc=.5,average_precision=.2,nll=.4),
                         fits=[dict(converged=True)]),
              '0.01': dict(metrics=dict(roc_auc=.99,average_precision=.98,nll=.01),
                          fits=[dict(converged=False)])}
    assert set(best_ridges(trials).values()) == {'0.1'}
