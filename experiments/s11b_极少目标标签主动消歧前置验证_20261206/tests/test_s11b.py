import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/'scripts'))
from s11b_io import PLAN, blind_files, encode, load, oracle_files, save, save_npz, units
from s10_linear import logistic_head
from s11b_assets import Assets
from s11b_blind import adapt, anchors, registration
from s11b_hypotheses import Prepared, corr_cost, fit_div, groups_by_size, hypothesis_set, same_center, same_rank_corr
from s11b_oracle import ActiveOracle, Grant, LabelFile, LabelSpec, OracleClient
from s11b_query import plan_queries, utility
from s11b_report import enrichment_p
from s11b_run import score_batch
from s11b_seal import blind_seal, diagnostic_seal
from s11b_update import ActiveFits, dfr, disambig, fold_out, smooth
from s10_seal import receipt


@pytest.fixture
def plan():
    p = load(PLAN)
    p.update(budgets=[5,10],bootstrap=12,bootstrap_budgets=[10],query_seeds=[0,1],div_seeds=[1],ablation_budget=10)
    p['mutagenicity'].update(cases=['P3'],splits=['node'],seeds=[3405])
    p['molhiv'].update(cases=['H3'],backbones=['full_gine'])
    p['p0'].update(budget=10,active_budgets=[10])
    return p


class SyntheticAssets:
    pins = {'synthetic upstream':'a'*64}
    evaluation_labels = Assets.evaluation_labels

    def __init__(self, folder, plan):
        self.folder = Path(folder)
        self.plan = plan
        for dataset in ('mut','mol'):
            raw = b''.join(b'1\n' if self.truth(i) else b'0\n' for i in range(256))
            if dataset == 'mol':
                raw = gzip.compress(raw,mtime=0)
            self.path(dataset).write_bytes(raw)

    @staticmethod
    def truth(gid):
        return ((gid*69621+13)&63) < 23

    def path(self,dataset):
        return self.folder/(dataset+'-labels')

    def label_spec(self,dataset):
        p = self.path(dataset)
        return LabelSpec(p,sha256(p.read_bytes()).hexdigest(),256,dataset=='mol')

    def label_digests(self):
        return {name:self.label_spec(name).sha256 for name in ('mut','mol')}

    def verify_inputs(self):
        pass

    def rosters(self,u):
        a, h, s = list(range(90,143)), list(range(170,206)), list(range(80))
        # Some current A IDs are held on other directions.
        return a,h,Grant(frozenset(a),frozenset([97,98,*h]),frozenset([99,*s]))

    def role_sizes(self,u,a,h):
        return tuple(3+np.asarray(v)//6 for v in (a,h))

    def prepared(self,u):
        a,h,_ = self.rosters(u)
        aa,hh = np.array(a),np.array(h)
        sa,sh = self.role_sizes(u,a,h)
        rng = np.random.default_rng(124 if u.dataset=='mut' else 345)
        xs,xa,xh,xc = (rng.normal(size=(n,6)) for n in (60,len(aa),len(hh),20))
        y = (xs[:,0]+.55*xs[:,1]+rng.normal(0,.3,len(xs))>.1).astype(np.int8)
        yc = (xc[:,0]+.55*xc[:,1]>.1).astype(np.int8)
        base = logistic_head(xs,y,.07)
        D = np.eye(xs.shape[1])*.015
        iso = logistic_head(xs,y,.07,D)
        def targets(x,ids,sizes):
            g = x[:,0]+x[:,2]
            wl = x[:,1]+.3*x[:,2]
            fx = (g+wl)*.5
            return SimpleNamespace(ids=ids,sizes=sizes,gine=g,wl=wl,rank=fx,fusion=2*fx-.1,fixed_calls=fx>.05)
        a,h = targets(xa,aa,sa),targets(xh,hh,sh)
        ank = SimpleNamespace(a=a,h=h,refs=np.arange(len(aa)),alpha=2.,intercept=-.1)
        def score(z,x):
            exposure = 1/(1+np.exp(-x[:,3]))
            return (np.c_[z.gine,z.wl,z.rank,iso(x),exposure],
                    np.c_[z.gine,z.wl,z.fusion,iso(x),x[:,3]])
        saa,la = score(a,xa)
        shh,lh = score(h,xh)
        geom = np.abs(rng.normal(size=(len(a.ids),12)))
        geom /= np.linalg.norm(geom,axis=1)[:,None]
        parity = {r:{key:0. for key in ('source_wl_laplacian|S','plain_source_ridge','exposure_hazard|S')}
                  for r in ('A','H')}
        return Prepared(u,ank,None,a,h,y,xs,xa,xh,yc,xc,.07,base,iso,D,csr_matrix(geom),saa,shh,la,lh,parity)

    def anchor(self,u):
        return self.prepared(u).anchor

    def source_prior(self,u):
        return float(self.prepared(u).y.mean())

    def frozen_scores(self,u):
        d = self.prepared(u)
        stats = {}
        for r,scores,logits in (('A',d.scores_a,d.logits_a),('H',d.scores_h,d.logits_h)):
            stats['excess_covariance|S|single__'+r]=d.base(d.x_a if r=='A' else d.x_h)
            for name,i in (('target_wl_laplacian/1',3),('exposure_partial_id',4)):
                stats[name+'|S|single__'+r] = scores[:,i]
                stats[name+'|S|single__'+r+'_logit'] = logits[:,i]
        return stats


@pytest.mark.parametrize('compressed',[False,True])
def test_physical_grant_and_exact_budget(tmp_path,compressed):
    p = tmp_path/'labels'
    raw = b'0\n1\n0\n!\n1\n0\n'
    body = gzip.compress(raw) if compressed else raw
    p.write_bytes(body)
    spec = LabelSpec(p,sha256(body).hexdigest(),6,compressed)
    grant = Grant(frozenset([1,2,3,4,5]),frozenset([3]),frozenset([5]))
    with LabelFile(spec,grant.allowed) as reader:
        oracle = ActiveOracle(grant,reader,2)
        for invalid in ([0,1],[1,3],[1,5],[1,1],[1],[1,2,4],[1,True]):
            with pytest.raises(PermissionError):
                oracle.query(invalid)
        assert oracle.audit == []
        np.testing.assert_array_equal(oracle.query([4,2]),[1,0])
        assert oracle.audit == [{'ids':[4,2],'positives':1}]
        with pytest.raises(PermissionError):
            oracle.query([1,2])
        multi = ActiveOracle(grant,reader,3,[1,2])
        multi.query([1])
        with pytest.raises(PermissionError):
            multi.query([2,1])
        np.testing.assert_array_equal(multi.query([4,2]),[1,0])
        with pytest.raises(PermissionError):
            reader.read([3])
        with pytest.raises(PermissionError):
            reader.read([[2]])
    p.write_bytes(body+b'modified')
    with pytest.raises(PermissionError,match='SHA-256'):
        with LabelFile(spec,grant.allowed):
            pytest.fail('Archive with changed SHA opened')


def test_divdis_gradient_and_same_size_effect(plan):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(240,8))
    group = [np.arange(0,120),np.arange(120,240)]
    x[120:,3] += 5.
    c = same_center(x,group)
    gram = c.T@c
    prev,w = rng.normal(size=(4,8)),rng.normal(size=8)
    vectors = prev@gram
    norm = np.sqrt(np.sum(prev*vectors,axis=1))
    val,grad = corr_cost(w,gram,vectors,norm,1e-8)
    probe = np.eye(len(w))*1e-5
    numeric = [(corr_cost(w+d,gram,vectors,norm,1e-8)[0]-corr_cost(w-d,gram,vectors,norm,1e-8)[0])/2e-5
               for d in probe]
    assert np.isfinite(val)
    np.testing.assert_allclose(grad,numeric,atol=2e-8)
    y = (x[:,0]+rng.normal(size=len(x))>.3).astype(int)
    base = logistic_head(x[:168],y[:168],.04)
    cfg = dict(plan['div'],heads=3,ce_tol=2.,auc_tol=1.)
    heads,_ = fit_div(x[:168],y[:168],x[168:],y[168:],gram,.04,base,rng,cfg)
    _, abs_corr = same_rank_corr(np.column_stack([h(x) for h in heads]),group)
    assert abs_corr < .95
    groups = groups_by_size(np.repeat([3,4,5,6],[6,5,1,1]),np.arange(13),5,10)
    assert [len(x) for x in groups] == [13]
    preserved=groups_by_size(np.repeat([3,4,5,6],[12,5,1,1]),np.arange(19),5,10)
    assert [len(x) for x in preserved]==[14,5]


def test_query_utility_and_quadratic_single_class(tmp_path,plan):
    assets = SyntheticAssets(tmp_path,plan)
    u = units(plan)[0]
    d = assets.prepared(u)
    h,_ = hypothesis_set(d,plan)
    for model in h.values():
        audit=model['diagnostic']
        assert all(row['ce']<=audit['base_ce']+plan['div']['ce_tol'] and
                   row['auc']>=audit['base_auc']-plan['div']['auc_tol'] for row in audit['heads'])
    _,_,grant = assets.rosters(u)
    selected,allowed = plan_queries(d,h,grant,plan)
    k = 10
    query = selected[f'ad_composite__K{k}__R0']
    assert len(set(query)) == k
    assert set(d.a.ids[query]) <= grant.allowed
    assert set(query) <= set(allowed)
    v = utility(h[0]['rank_a'])
    assert v[query].mean() > np.mean([v[selected[f'random__K{k}__R{i}']].mean() for i in plan['query_seeds']])
    up = ActiveFits(d,plan['updates'])
    b = anchors(d)['fixed_fusion']
    for y in (np.zeros(k,dtype=int),np.ones(k,dtype=int)):
        fit,status = dfr(d,query,y,1.,b)
        assert fit is b and status['fallback']
        fit,status = disambig(h[0],query,y,plan['updates'])
        assert np.all(np.isfinite(fit.h))
        assert np.isclose(status['weights'].sum(),1.) and status['bias'] == 0.
        for model, key in ((up.reweight,'beta'),(up.anchored,'mu')):
            fit,status = model(query,y,None)
            assert np.all(np.isfinite(fit.h)) and status['fallback'] and status[key] == 0.
    one = np.r_[1,np.zeros(k-1,dtype=int)]
    _,state = up.anchored(query,one,fold_out(one,np.random.default_rng(21)))
    assert state['mu'] in (0.,.25)


def test_smooth_kl_and_enrichment(tmp_path,plan):
    rng = np.random.default_rng(55)
    impact = rng.normal(size=100)
    b = plan['updates']['beta']
    vectors = [smooth(impact,i) for i in b]
    assert all(w.min()>0 and np.isclose(w.sum(),1.) for w,_ in vectors)
    assert np.all(np.diff([kl for _,kl in vectors])>0)
    assets = SyntheticAssets(tmp_path,plan)
    d = assets.prepared(units(plan)[0])
    active = ActiveFits(d,dict(plan['updates'],kl=.001))
    y = np.arange(10)%2
    _,stat = active.reweight(np.arange(10),y,fold_out(y,rng))
    assert stat['kl'] <= .001 and set(stat['cv']) == {'0.25','0.5','1','2'}
    assert enrichment_p(1000,100,5,20,0) == 1.
    assert enrichment_p(1000,100,5,20,18) < .05


def write_fixture(tmp_path,plan):
    assets = SyntheticAssets(tmp_path,plan)
    (tmp_path/'configs').mkdir()
    save(tmp_path/'configs/plan.json',plan)
    for name in ('README.md','EXPERIMENT_DESIGN.md','run.sh','.gitignore'):
        (tmp_path/name).write_text('synthetic fixture\n')
    save(tmp_path/'unit_tests.log',receipt(tmp_path,1,'1 passed\n'))
    for u in units(plan):
        d = assets.prepared(u)
        hyps,groups = hypothesis_set(d,plan)
        _,_,grant = assets.rosters(u)
        pre = plan_queries(d,hyps,grant,plan)
        schedule=registration(d,plan,pre)
        reg,journal = oracle_files(tmp_path,u)
        save(reg,schedule)
        with OracleClient(assets.label_spec(u.dataset),grant,schedule,journal,root=tmp_path) as reader:
            m,f = adapt(d,hyps,groups,grant,reader,plan,preplanned=pre)
        j,n = blind_files(tmp_path,u)
        save(j,m)
        save_npz(n,f)
    return assets


def test_dual_seal_and_independent_synthetic_verifier(tmp_path,plan,monkeypatch):
    assets = write_fixture(tmp_path,plan)
    from s11b_run import verify
    def refuse_enter(*args):
        pytest.fail('H label channel opened before both expected seals')
    entry = LabelFile.__enter__
    monkeypatch.setattr(LabelFile,'__enter__',refuse_enter)
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path,plan,'0'*64)
    token = blind_seal(tmp_path,plan,assets)
    assert len(token) == 64
    _,journal=oracle_files(tmp_path,units(plan)[0])
    journal.chmod(0o644)
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path,plan,token)
    journal.chmod(0o600)
    manifest = load(tmp_path/'blind_manifest.json')
    assert len(manifest['query_audit']) == 2
    u = units(plan)[0]
    jp,_ = blind_files(tmp_path,u)
    original = jp.read_bytes()
    m = load(jp)
    m['queries']['random__K5__R0']['rounds'][0]['ids'][0] = assets.rosters(u)[1][0]
    jp.write_bytes(encode(m))
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path,plan,token)
    with pytest.raises(PermissionError):
        blind_seal(tmp_path,plan,assets)
    jp.write_bytes(original)
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path,plan,'0'*64)
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan,1)
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan,1,token)
    monkeypatch.setattr(LabelFile,'__enter__',entry)
    truth,snapshot = assets.evaluation_labels(tmp_path,plan,token)
    assert set(truth) == {('mut','node','P3'),('mol','full_gine','H3')}
    score_batch(tmp_path,plan,truth,snapshot,token,1)
    diagnostic_seal(tmp_path,plan,token)
    assert 'P0 总判定' in (tmp_path/'REPORT.md').read_text()
    command = (
        'from pathlib import Path; from test_s11b import SyntheticAssets; '
        'from s11b_io import load; from s11b_run import verify; '
        'p=Path.cwd(); plan=load(p/"configs/plan.json"); '
        'print("INDEPENDENT VERIFY",verify(p,SyntheticAssets(p,plan),plan,1,'+repr(token)+'))')
    result = subprocess.run([sys.executable,'-B','-c','import sys; sys.path.insert(0,'+
                             repr(str(EXP/'tests'))+'); '+command],cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert 'INDEPENDENT VERIFY' in result.stdout
    (tmp_path/'REPORT.md').write_text('changed')
    monkeypatch.setattr(LabelFile,'__enter__',refuse_enter)
    with pytest.raises(PermissionError):
        verify(tmp_path,assets,plan,1,token)


def test_exact_registration_and_crash_resume(tmp_path):
    assets=SyntheticAssets(tmp_path,{})
    grant=Grant(frozenset([4,5,6,7,8]),frozenset([8]),frozenset([7]))
    journal=tmp_path/'replay.jsonl'
    registration=[dict(key='ad_2round__K2__R0',rounds=[1,1],first=[4])]
    with pytest.raises(PermissionError):
        with OracleClient(assets.label_spec('mut'),grant,registration,journal) as reader:
            reader.query('ad_2round__K2__R0',0,[5])
    assert journal.read_bytes()==b''
    with pytest.raises(PermissionError):
        with OracleClient(assets.label_spec('mut'),grant,registration,journal) as reader:
            reader.query('ad_2round__K2__R0',0,[4])
            reader.query('ad_2round__K2__R0',1,[8])
    first=journal.read_bytes()
    assert len(first.splitlines())==2 and journal.stat().st_mode&0o777==0o600
    for _ in range(2):
        with OracleClient(assets.label_spec('mut'),grant,registration,journal) as reader:
            a=reader.query('ad_2round__K2__R0',0,[4])
            b=reader.query('ad_2round__K2__R0',1,[5])
        assert a.tolist()==[int(assets.truth(4))] and b.tolist()==[int(assets.truth(5))]
        assert journal.read_bytes().startswith(first) and len(journal.read_bytes().splitlines())==4
    uncertain=journal.read_bytes().splitlines(keepends=True)[:3]
    journal.write_bytes(b''.join(uncertain))
    with pytest.raises(PermissionError):
        with OracleClient(assets.label_spec('mut'),grant,registration,journal):
            pytest.fail('Uncertain second-round release was retried')
    assert journal.read_bytes()==b''.join(uncertain)


def test_live_broker_excludes_a_second_recovery_process(tmp_path):
    assets=SyntheticAssets(tmp_path,{})
    grant=Grant(frozenset([4,5]),frozenset(),frozenset())
    folder=tmp_path/'runs'/'unit'
    folder.mkdir(parents=True)
    journal=folder/'exclusive.jsonl'
    spec=assets.label_spec('mut')
    schedule=[dict(key='random__K1__R0',rounds=[1],first=[4])]
    with OracleClient(spec,grant,schedule,journal,root=tmp_path) as first:
        with pytest.raises(PermissionError):
            with OracleClient(spec,grant,schedule,journal,root=tmp_path):
                pytest.fail('Another broker recovered a journal with a live owner')
        assert first.query('random__K1__R0',0,[4]).tolist()==[int(assets.truth(4))]
    raw=journal.read_bytes()
    with OracleClient(spec,grant,schedule,journal,root=tmp_path) as recover:
        assert recover.query('random__K1__R0',0,[4]).tolist()==[int(assets.truth(4))]
    assert journal.read_bytes()==raw and len(raw.splitlines())==2


def test_resealed_batch_cannot_mint_external_grant(tmp_path,plan,monkeypatch):
    from s11b_run import verify
    assets=write_fixture(tmp_path,plan)
    original=blind_seal(tmp_path,plan,assets)
    truth,snapshot=assets.evaluation_labels(tmp_path,plan,original)
    score_batch(tmp_path,plan,truth,snapshot,original,1)
    diagnostic_seal(tmp_path,plan,original)
    j,_=blind_files(tmp_path,units(plan)[0])
    m=load(j)
    m['groups']['components']+=1
    j.write_bytes(encode(m))
    (tmp_path/'blind_manifest.json').unlink()
    forged=blind_seal(tmp_path,plan,assets)
    assert forged!=original
    (tmp_path/'diagnostic_manifest.json').unlink()
    diagnostic_seal(tmp_path,plan,forged)
    def refuse(*args):
        pytest.fail('Self-resealed batch opened H')
    monkeypatch.setattr(LabelFile,'__enter__',refuse)
    for claimed in (None,original):
        with pytest.raises(PermissionError):
            verify(tmp_path,assets,plan,1,claimed)


def test_centered_zero_has_exact_objective_gradient(tmp_path,plan):
    from scipy.special import expit
    assets=SyntheticAssets(tmp_path,plan)
    d=assets.prepared(units(plan)[0])
    active=ActiveFits(d,plan['updates'])
    resid=expit(active.an.base_s+active.an.x@active.centered_source)-d.y
    gradient=(active.an.x.T@resid)/len(d.y)+active.an.reg@active.centered_source+active.an.linear
    assert np.max(np.abs(gradient))<1e-6
    # The derivative at the original source-WL point is not zero in the
    # centered family. Only the explicitly declared fallback uses that point.
    anchor_gradient=(active.an.x.T@(expit(active.an.base_s)-d.y))/len(d.y)+active.an.linear
    assert np.linalg.norm(anchor_gradient)>1e-3
