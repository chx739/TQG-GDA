import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from scipy.sparse import csr_matrix

EXP = Path(__file__).resolve().parents[1]
if str(EXP / 'scripts') not in sys.path:
    sys.path.insert(0, str(EXP / 'scripts'))

from s11b_v2_io import PLAN, blind_files, encode, load, oracle_files, save, save_npz, units
from s10_linear import Head, logistic_head
from s11b_v2_assets import Assets
from s11b_v2_blind import adapt, anchors, registration
from s11b_v2_hypotheses import (
    Prepared,
    corr_cost,
    dedup_weights,
    fit_div_v1,
    fit_div_v2,
    fit_penalized_head,
    groups_by_size,
    hypothesis_set,
    prepare,
    prepare_source,
    same_center,
    same_rank_corr,
)
from s11b_v2_oracle import ActiveOracle, Grant, LabelFile, LabelSpec, OracleClient
from s11b_v2_preflight import check_code
from s11b_v2_query import order, plan_queries, utility_v2, v1_utility, weighted_kmeans_select
from s11b_v2_report import enrichment_p
from s11b_v2_run import score_batch, verify
from s11b_v2_seal import blind_seal, diagnostic_seal
from s11b_v2_update import ActiveFits, dfr, disambig, fold_out, max_allowed_mu, simplex, smooth
from s10_seal import receipt


@pytest.fixture
def plan():
    p = load(PLAN)
    p.update(
        budgets=[5, 10],
        bootstrap=16,
        bootstrap_budgets=[5, 10],
        query_seeds=[0, 1],
        div_seeds=[1],
        ablation_budget=10,
    )
    p['mutagenicity'].update(cases=['P3'], splits=['node'], seeds=[3405])
    p['molhiv'].update(cases=['H3'], backbones=['full_gine'])
    p['p1'].update(budget=10, macro_budgets=[5, 10])
    return p


class SyntheticAssets:
    pins = {'synthetic upstream': 'a' * 64}
    evaluation_labels = Assets.evaluation_labels

    def __init__(self, folder, plan):
        self.folder = Path(folder)
        self.plan = plan
        for dataset in ('mut', 'mol'):
            raw = b''.join(b'1\n' if self.truth(i) else b'0\n' for i in range(256))
            if dataset == 'mol':
                raw = gzip.compress(raw, mtime=0)
            self.path(dataset).write_bytes(raw)

    @staticmethod
    def truth(gid):
        return ((gid * 69621 + 13) & 63) < 23

    def path(self, dataset):
        return self.folder / (dataset + '-labels')

    def label_spec(self, dataset):
        p = self.path(dataset)
        return LabelSpec(p, sha256(p.read_bytes()).hexdigest(), 256, dataset == 'mol')

    def label_digests(self):
        return {name: self.label_spec(name).sha256 for name in ('mut', 'mol')}

    def verify_inputs(self):
        pass

    def rosters(self, u):
        a, h, s = list(range(90, 146)), list(range(170, 206)), list(range(80))
        return a, h, Grant(frozenset(a), frozenset([97, 98, *h]), frozenset([99, *s]))

    def source_train_sizes(self, u):
        # mut P3 is down-scale (source larger than A); mol H3 is up-scale (source smaller than A).
        return np.full(60, 30 if u.dataset == 'mut' else 10, dtype=np.int64)

    def role_sizes(self, u, a, h):
        return tuple(3 + np.asarray(v) // 6 for v in (a, h))

    def prepared(self, u):
        a_list, h_list, _ = self.rosters(u)
        aa, hh = np.array(a_list), np.array(h_list)
        sa, sh = self.role_sizes(u, a_list, h_list)
        ss = self.source_train_sizes(u)
        rng = np.random.default_rng(124 if u.dataset == 'mut' else 345)
        xs, xa, xh, xc = (rng.normal(size=(n, 8)) for n in (60, len(aa), len(hh), 24))
        y = (xs[:, 0] + .55 * xs[:, 1] + rng.normal(0, .3, len(xs)) > .1).astype(np.int8)
        yc = (xc[:, 0] + .55 * xc[:, 1] > .1).astype(np.int8)
        rho = .07
        base = logistic_head(xs, y, rho)
        sw_pen = np.diag([.05, .02, .08, .01, .03, .04, .02, .06])
        sw_wl = fit_penalized_head(xs, y, rho, sw_pen, 1., base)
        delta_size = float(np.median(sa) - np.median(ss))
        up_scale = bool(delta_size > 0.)
        dir_head = sw_wl if up_scale else base
        dir_pen = sw_pen if up_scale else None

        def targets(x, ids, sizes):
            g = x[:, 0] + x[:, 2]
            wl = x[:, 1] + .3 * x[:, 2]
            fx = (g + wl) * .5
            return SimpleNamespace(
                ids=ids, sizes=sizes, gine=g, wl=wl, rank=fx, fusion=2. * fx - .1, fixed_calls=fx > .05,
            )

        a_obj, h_obj = targets(xa, aa, sa), targets(xh, hh, sh)
        ank = SimpleNamespace(a=a_obj, h=h_obj, refs=np.arange(len(aa)), alpha=2., intercept=-.1)

        def build_anchors(z, x):
            exp_log = x[:, 3]
            exposure = expit(exp_log)
            p_base = base(x)
            p_sw = sw_wl(x)
            p_dir = p_sw if up_scale else p_base
            sc = np.c_[z.gine, z.wl, z.rank, p_base, p_sw, p_dir, exposure]
            lg = np.c_[z.gine, z.wl, z.fusion, p_base, p_sw, p_dir, exp_log]
            return sc, lg

        saa, la = build_anchors(a_obj, xa)
        shh, lh = build_anchors(h_obj, xh)
        geom = np.abs(rng.normal(size=(len(a_obj.ids), 12)))
        geom /= np.linalg.norm(geom, axis=1)[:, None]
        parity_keys = (
            'plain_source_ridge_s10a',
            'plain_source_ridge',
            'size_weighted_wl/1|S',
            'dir_source_anchor|S',
            'exposure_hazard|S',
        )
        parity = {r: {key: 0. for key in parity_keys} for r in ('A', 'H')}
        s_obj = SimpleNamespace(ids=np.arange(60), sizes=ss)
        return Prepared(
            u=u,
            anchor=ank,
            s=s_obj,
            a=a_obj,
            h=h_obj,
            y=y,
            x_s=xs,
            x_a=xa,
            x_h=xh,
            y_cal=yc,
            x_cal=xc,
            x_s_pca=xs,
            x_cal_pca=xc,
            x_a_pca=xa,
            x_h_pca=xh,
            base_pca=base,
            rho=rho,
            base=base,
            sw_wl=sw_wl,
            sw_penalty=sw_pen,
            dir_head=dir_head,
            dir_penalty=dir_pen,
            delta_size=delta_size,
            up_scale=up_scale,
            geom=csr_matrix(geom),
            scores_a=saa,
            scores_h=shh,
            logits_a=la,
            logits_h=lh,
            v1_iso_a=sw_wl(xa),
            v1_iso_h=sw_wl(xh),
            audit=parity,
        )

    def anchor(self, u):
        return self.prepared(u).anchor

    def source_prior(self, u):
        return float(self.prepared(u).y.mean())

    def frozen_scores(self, u):
        d = self.prepared(u)
        stats = {'a_ids': d.a.ids, 'h_ids': d.h.ids}
        for r, sc, lg, iso in (('A', d.scores_a, d.logits_a, d.v1_iso_a),
                               ('H', d.scores_h, d.logits_h, d.v1_iso_h)):
            stats['excess_covariance|S|single__' + r] = sc[:, 3]
            stats['excess_covariance|S|single__' + r + '_logit'] = lg[:, 3]
            stats['target_wl_laplacian/1|S|single__' + r] = iso
            stats['target_wl_laplacian/1|S|single__' + r + '_logit'] = iso
            stats['exposure_partial_id|S|single__' + r] = sc[:, 6]
            stats['exposure_partial_id|S|single__' + r + '_logit'] = lg[:, 6]
        return stats

    def s11a_scores(self, u):
        d = self.prepared(u)
        return {
            'A_ids': d.a.ids,
            'H_ids': d.h.ids,
            'plain_source_ridge|single__A': d.scores_a[:, 3],
            'plain_source_ridge|single__H': d.scores_h[:, 3],
            'size_weighted_wl/1|single__A': d.scores_a[:, 4],
            'size_weighted_wl/1|single__H': d.scores_h[:, 4],
        }


@pytest.mark.parametrize('compressed', [False, True])
def test_physical_grant_and_exact_budget(tmp_path, compressed):
    p = tmp_path / 'labels'
    raw = b'0\n1\n0\n!\n1\n0\n'
    body = gzip.compress(raw) if compressed else raw
    p.write_bytes(body)
    spec = LabelSpec(p, sha256(body).hexdigest(), 6, compressed)
    grant = Grant(frozenset([1, 2, 3, 4, 5]), frozenset([3]), frozenset([5]))
    with LabelFile(spec, grant.allowed) as reader:
        oracle = ActiveOracle(grant, reader, 2)
        for invalid in ([0, 1], [1, 3], [1, 5], [1, 1], [1], [1, 2, 4], [1, True]):
            with pytest.raises(PermissionError):
                oracle.query(invalid)
        assert oracle.audit == []
        np.testing.assert_array_equal(oracle.query([4, 2]), [1, 0])
        assert oracle.audit == [{'ids': [4, 2], 'positives': 1}]
        with pytest.raises(PermissionError):
            oracle.query([1, 2])
        multi = ActiveOracle(grant, reader, 3, [1, 2])
        multi.query([1])
        with pytest.raises(PermissionError):
            multi.query([2, 1])
        np.testing.assert_array_equal(multi.query([4, 2]), [1, 0])
        with pytest.raises(PermissionError):
            reader.read([3])
    p.write_bytes(body + b'modified')
    with pytest.raises(PermissionError, match='SHA-256'):
        with LabelFile(spec, grant.allowed):
            pytest.fail('Archive with changed SHA opened')


def test_exact_registration_and_crash_resume(tmp_path):
    assets = SyntheticAssets(tmp_path, {})
    grant = Grant(frozenset([4, 5, 6, 7, 8]), frozenset([8]), frozenset([7]))
    journal = tmp_path / 'replay.jsonl'
    reg = [dict(key='ad_2round__K2__R0', rounds=[1, 1], first=[4])]
    with pytest.raises(PermissionError):
        with OracleClient(assets.label_spec('mut'), grant, reg, journal) as reader:
            reader.query('ad_2round__K2__R0', 0, [5])
    assert journal.read_bytes() == b''
    with pytest.raises(PermissionError):
        with OracleClient(assets.label_spec('mut'), grant, reg, journal) as reader:
            reader.query('ad_2round__K2__R0', 0, [4])
            reader.query('ad_2round__K2__R0', 1, [8])
    first = journal.read_bytes()
    assert len(first.splitlines()) == 2 and journal.stat().st_mode & 0o777 == 0o600
    for _ in range(2):
        with OracleClient(assets.label_spec('mut'), grant, reg, journal) as reader:
            a = reader.query('ad_2round__K2__R0', 0, [4])
            b = reader.query('ad_2round__K2__R0', 1, [5])
        assert a.tolist() == [int(assets.truth(4))] and b.tolist() == [int(assets.truth(5))]
        assert journal.read_bytes().startswith(first) and len(journal.read_bytes().splitlines()) == 4
    uncertain = journal.read_bytes().splitlines(keepends=True)[:3]
    journal.write_bytes(b''.join(uncertain))
    with pytest.raises(PermissionError):
        with OracleClient(assets.label_spec('mut'), grant, reg, journal):
            pytest.fail('Uncertain second-round release was retried')
    assert journal.read_bytes() == b''.join(uncertain)


def test_live_broker_excludes_second_process(tmp_path):
    assets = SyntheticAssets(tmp_path, {})
    grant = Grant(frozenset([4, 5]), frozenset(), frozenset())
    folder = tmp_path / 'runs' / 'unit'
    folder.mkdir(parents=True)
    journal = folder / 'exclusive.jsonl'
    spec = assets.label_spec('mut')
    schedule = [dict(key='random__K1__R0', rounds=[1], first=[4])]
    with OracleClient(spec, grant, schedule, journal, root=tmp_path) as first:
        with pytest.raises(PermissionError):
            with OracleClient(spec, grant, schedule, journal, root=tmp_path):
                pytest.fail('Another broker recovered a journal with a live owner')
        assert first.query('random__K1__R0', 0, [4]).tolist() == [int(assets.truth(4))]


def test_divdis_v2_annealing_and_dedup_weights(plan):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(360, 8))
    group = [np.arange(0, 180), np.arange(180, 360)]
    c = same_center(x, group)
    gram = c.T @ c
    prev, w = rng.normal(size=(3, 8)), rng.normal(size=8)
    vectors = prev @ gram
    norm = np.sqrt(np.sum(prev * vectors, axis=1))
    val, grad = corr_cost(w, gram, vectors, norm, 1e-8)
    probe = np.eye(len(w)) * 1e-5
    numeric = [(corr_cost(w + d, gram, vectors, norm, 1e-8)[0]
                - corr_cost(w - d, gram, vectors, norm, 1e-8)[0]) / 2e-5 for d in probe]
    assert np.isfinite(val)
    np.testing.assert_allclose(grad, numeric, atol=2e-8)

    # Sharp Rashomon geometry where eta >= 0.25 breaks source CE/AUC tolerance (causing v1 collapse),
    # while v2 anneals to smaller eta in {0.08, 0.03, 0.01} and produces valid diverse heads.
    z0 = rng.normal(size=400)
    xs_r = np.column_stack([z0, *[0.90 * z0 + 0.43 * rng.normal(size=400) for _ in range(7)]])
    yr = (3.0 * z0 + rng.normal(0., 0.55, 400) > 0.).astype(int)
    xs, xc = xs_r[:280], xs_r[280:]
    ys, yc = yr[:280], yr[280:]
    xa_r = rng.normal(size=(240, 8))
    gram_sharp = same_center(xa_r, [np.arange(0, 120), np.arange(120, 240)])
    gram_sharp = gram_sharp.T @ gram_sharp

    base = logistic_head(xs, ys, .02)
    cfg = dict(plan['div'], heads=5, ce_tol=0.05, auc_tol=0.03)
    v1_heads = fit_div_v1(xs, ys, xc, yc, gram_sharp, .02, base, np.random.default_rng(7), cfg)
    v1_copies = sum(np.allclose(h.coef, base.coef, atol=1e-3) for h in v1_heads)
    v2_heads, receipt_v2 = fit_div_v2(xs, ys, xc, yc, gram_sharp, .02, base, np.random.default_rng(7), cfg)
    assert v1_copies >= 4
    assert receipt_v2['fallback_count'] <= 2 and receipt_v2['fallback_count'] < v1_copies
    valid_v2 = [
        (h, r) for h, r in zip(v2_heads, receipt_v2['heads'], strict=True) if not r['fallback']
    ]
    assert len(valid_v2) >= 3
    assert any(0. < r['eta'] < 0.25 for _, r in valid_v2)
    assert all(not np.allclose(h.coef, base.coef, atol=1e-3) for h, _ in valid_v2)
    assert all(r['max_same_v_corr'] < cfg['max_same_v_corr'] for _, r in valid_v2)

    # Equivalence-class deduplication: 4 identical fallback copies share 1 class vote.
    z1, z2, z3 = rng.normal(size=200), rng.normal(size=200), rng.normal(size=200)
    dup_mat = np.column_stack([z1, z2, z3, z3 + 1e-5 * rng.normal(size=200), z3, z3])
    pi, cls_sizes = dedup_weights(dup_mat, 0.995)
    assert sorted(cls_sizes) == [1, 1, 4]
    assert np.isclose(pi.sum(), 1.0)
    np.testing.assert_allclose(pi[:2], [1. / 3., 1. / 3.], atol=1e-12)
    np.testing.assert_allclose(pi[2:].sum(), 1. / 3., atol=1e-12)


def test_ad_v2_query_rare_positive_enrichment_and_clustering(plan):
    rng = np.random.default_rng(42)
    n = 600
    ids = np.arange(1000, 1000 + n)
    allowed = np.arange(10, n - 10, dtype=np.int64)  # 580 eligible graphs
    y_true = np.zeros(n, dtype=int)
    pos_ix = allowed[:30]  # ~5.17% rare positives inside eligible pool
    y_true[pos_ix] = 1

    # 10 calibrated committee heads:
    # Negatives sit deep in [0.002, 0.03] with noisy relative rank order across heads;
    # Positives sit near the decision boundary [0.12, 0.72] with strong probability BALD disagreement.
    logits = rng.uniform(-6.2, -3.5, size=(n, 10))
    for i in pos_ix:
        half = rng.permutation(10)
        logits[i, half[:5]] = rng.uniform(0.1, 1.1, size=5)
        logits[i, half[5:]] = rng.uniform(-2.1, -0.9, size=5)
    probs = expit(logits)
    ranks = np.argsort(np.argsort(logits, axis=0), axis=0) / float(n)
    pi, _ = dedup_weights(logits, 0.995)

    u_v2, h_bar, jsd = utility_v2(probs, pi, gamma_jsd=1.0)
    assert np.all(jsd >= 0.)
    z_pca = rng.normal(size=(n, 16))
    # Embed positives across distinct clusters so diversity + utility both operate.
    z_pca[pos_ix] += rng.normal(scale=2.5, size=(len(pos_ix), 16))

    k = 20
    sel_v2 = weighted_kmeans_select(ids, z_pca, u_v2, allowed, k, plan['query'])
    sel_v2_repeat = weighted_kmeans_select(ids, z_pca, u_v2, allowed, k, plan['query'])
    np.testing.assert_array_equal(sel_v2, sel_v2_repeat)
    assert len(sel_v2) == k and len(set(sel_v2.tolist())) == k
    assert set(sel_v2.tolist()).issubset(set(allowed.tolist()))

    sel_v1_rank = order(ids, v1_utility(ranks, tail=False), allowed)[:k]
    hits_v2 = int(y_true[sel_v2].sum())
    hits_v1 = int(y_true[sel_v1_rank].sum())
    assert hits_v2 > hits_v1 and hits_v2 >= 8

    # Degenerate duplicate-coordinate stress test for empty-cluster deterministic splitting.
    z_dup = np.zeros((100, 4))
    z_dup[:3] = [[10., 0., 0., 0.], [0., 10., 0., 0.], [0., 0., 10., 0.]]
    sel_dup = weighted_kmeans_select(np.arange(100), z_dup, np.ones(100), np.arange(100), 10, plan['query'])
    assert len(sel_dup) == 10 and len(set(sel_dup.tolist())) == 10


def test_directional_anchor_gating_and_no_dir_ablation(tmp_path, plan):
    assets = SyntheticAssets(tmp_path, plan)
    mut_u, mol_u = units(plan)  # mut/node/P3 (down-scale) and mol/full_gine/H3 (up-scale)
    d_down = assets.prepared(mut_u)
    d_up = assets.prepared(mol_u)
    assert d_down.delta_size <= 0. and d_down.up_scale is False
    assert d_up.delta_size > 0. and d_up.up_scale is True
    np.testing.assert_allclose(d_down.dir_head(d_down.x_a), d_down.base(d_down.x_a))
    np.testing.assert_allclose(d_up.dir_head(d_up.x_a), d_up.sw_wl(d_up.x_a))

    fits_down = ActiveFits(d_down, plan['updates'])
    fits_up = ActiveFits(d_up, plan['updates'])
    y_zero = np.zeros(10, dtype=int)
    ix = np.arange(10)
    m_down, _, _ = fits_down.dir_anchored(ix, y_zero, None)
    m_forced, _, _ = fits_down.dir_anchored(ix, y_zero, None, force_up=True)
    m_up, _, _ = fits_up.dir_anchored(ix, y_zero, None)
    np.testing.assert_allclose(m_down.h, d_down.base(d_down.x_h))
    np.testing.assert_allclose(m_forced.h, d_down.sw_wl(d_down.x_h))
    np.testing.assert_allclose(m_up.h, d_up.sw_wl(d_up.x_h))


def test_minority_class_mu_guardrails_and_single_class_safety(tmp_path, plan):
    assets = SyntheticAssets(tmp_path, plan)
    d = assets.prepared(units(plan)[1])
    # Inject a strong target direction flip on A so large mu would win CV whenever unlocked.
    rng = np.random.default_rng(99)
    d.x_a[:30, 0] = -3.0
    d.x_a[30:56, 0] = 3.0
    hyps, _, _ = hypothesis_set(d, plan)
    up = ActiveFits(d, dict(plan['updates'], min_gain_se=0.0))
    b = anchors(d)['fixed_fusion']
    k = 20
    q = np.arange(k)

    # n_min == 0 (all-0 and all-1)
    for y0 in (np.zeros(k, dtype=int), np.ones(k, dtype=int)):
        assert max_allowed_mu(y0) == 0.
        fit_dfr, st_dfr = dfr(d, q, y0, 1., b)
        assert fit_dfr is b and st_dfr['fallback']
        fit_dis, st_dis = disambig(hyps[0], q, y0, plan['updates'])
        assert np.all(np.isfinite(fit_dis.h)) and st_dis['bias'] == 0.
        m_dir, st_dir, oof_dir = up.dir_anchored(q, y0, None)
        m_rw, st_rw, oof_rw = up.reweight(q, y0, None)
        m_uni, st_uni = up.unified(hyps[0], q, y0, (m_dir, st_dir, oof_dir), (m_rw, st_rw, oof_rw))
        assert st_dir['mu'] == 0. and st_dir['fallback']
        assert st_rw['beta'] == 0. and st_rw['fallback']
        assert st_uni['bias'] == 0. and st_uni['oof_reverted'] and np.all(np.isfinite(m_uni.h))

    # n_min == 1 -> mu strictly in {0, 0.25}, reweight beta == 0, unified oof_reverted == True
    y1 = np.r_[1, np.zeros(k - 1, dtype=int)]
    assert max_allowed_mu(y1) == 0.25
    f1 = fold_out(y1, rng)
    r_dir1 = up.dir_anchored(q, y1, f1)
    r_rw1 = up.reweight(q, y1, f1)
    _, st_uni1 = up.unified(hyps[0], q, y1, r_dir1, r_rw1)
    assert r_dir1[1]['mu'] in (0., 0.25)
    assert set(r_dir1[1]['cv']).issubset({'0.25'})
    assert r_rw1[1]['beta'] == 0. and r_rw1[1]['fallback']
    assert st_uni1['oof_reverted'] is True

    # n_min == 2 -> mu strictly in {0, 0.25, 1}
    y2 = np.r_[1, 1, np.zeros(k - 2, dtype=int)]
    assert max_allowed_mu(y2) == 1.0
    f2 = fold_out(y2, rng)
    _, st_dir2, _ = up.dir_anchored(q, y2, f2)
    assert st_dir2['mu'] in (0., 0.25, 1.0)
    assert set(st_dir2['cv']).issubset({'0.25', '1'})

    # n_min >= 3 -> full grid {0, 0.25, 1, 4, 16, 64} unlocked!
    q_flip = np.r_[np.arange(10), np.arange(30, 40)]
    y3 = np.r_[np.ones(10, dtype=int), np.zeros(10, dtype=int)]
    assert np.isinf(max_allowed_mu(y3))
    f3 = fold_out(y3, rng)
    _, st_dir3, _ = up.dir_anchored(q_flip, y3, f3)
    assert set(st_dir3['cv']) == {'0.25', '1', '4', '16', '64'}
    assert st_dir3['mu'] >= 4.0


def test_smooth_kl_monotonicity_and_cap(tmp_path, plan):
    rng = np.random.default_rng(55)
    impact = rng.normal(size=120)
    betas = plan['updates']['beta']
    vectors = [smooth(impact, b) for b in betas]
    assert all(w.min() > 0 and np.isclose(w.sum(), 1.) for w, _ in vectors)
    assert np.all(np.diff([kl for _, kl in vectors]) > 0)

    assets = SyntheticAssets(tmp_path, plan)
    d = assets.prepared(units(plan)[0])
    active = ActiveFits(d, dict(plan['updates'], kl=.08, min_gain_se=0.0))
    y = np.arange(12) % 2
    _, stat, _ = active.reweight(np.arange(12), y, fold_out(y, rng))
    assert stat['kl'] <= .08
    assert set(stat['cv']) == {'0.25', '0.5', '1', '2', '4'}
    assert enrichment_p(1000, 100, 5, 20, 0) == 1.
    assert enrichment_p(1000, 100, 5, 20, 18) < .05


def test_ad_v2_unified_strict_oof_zero_leakage(tmp_path, plan):
    rng = np.random.default_rng(77)
    assets = SyntheticAssets(tmp_path, plan)
    d = assets.prepared(units(plan)[1])
    # Construct a target pattern where both dynamic heads select non-zero hyperparameters.
    ix = np.arange(24)
    y = (d.x_a[ix, 1] - 0.8 * d.x_a[ix, 0] > 0.).astype(int)
    if np.bincount(y, minlength=2).min() < 4:
        y[:6] = 1
        y[6:12] = 0
    hyps, _, _ = hypothesis_set(d, plan)
    cfg = dict(plan['updates'], min_gain_se=-10.0)  # Force non-zero mu* and beta* selection to audit OOF vs in-fold!
    active = ActiveFits(d, cfg, clip=float(plan['logit_clip']))
    folds = fold_out(y, rng)

    dir_res = active.dir_anchored(ix, y, folds)
    rw_res = active.reweight(ix, y, folds)
    assert dir_res[1]['mu'] > 0. and rw_res[1]['beta'] > 0.

    L_q, L_a, L_h, prior = active.unified_matrices(hyps[0], ix, y, dir_res, rw_res)
    pred, stat = active.unified(hyps[0], ix, y, dir_res, rw_res)
    assert L_q.shape == (len(ix), 12) and L_a.shape[1] == 12 and L_h.shape[1] == 12
    np.testing.assert_allclose(prior[:4], [0., 0., 0.5, 0.5])

    # Manual fold-by-fold OOF check: parameters for va are fitted strictly on tr without va!
    mu_star = dir_res[1]['mu']
    beta_star = rw_res[1]['beta']
    manual_dir_oof = np.empty(len(ix), dtype=float)
    manual_rw_oof = np.empty(len(ix), dtype=float)
    for tr, va in folds:
        fit_d = active.an.solve(active.uniform, ix[tr], y[tr], mu_star)
        manual_dir_oof[va] = active.an.held(fit_d, ix[va])
        imp_tr = active.impact(ix[tr], y[tr])
        w_tr, _ = smooth(imp_tr, beta_star)
        fit_r = active.rw.solve(w_tr)
        manual_rw_oof[va] = active.rw.held(fit_r, ix[va])

    clip = float(plan['logit_clip'])
    np.testing.assert_allclose(L_q[:, 10], np.clip(manual_dir_oof, -clip, clip), atol=1e-12)
    np.testing.assert_allclose(L_q[:, 11], np.clip(manual_rw_oof, -clip, clip), atol=1e-12)
    # In-fold full-Q_K predictions strictly differ from OOF predictions!
    assert not np.allclose(L_q[:, 10], L_a[ix, 10], atol=1e-4)
    assert not np.allclose(L_q[:, 11], L_a[ix, 11], atol=1e-5)

    # Simplex in unified() was optimized strictly on L_q (OOF), NOT L_a[ix] (in-fold)!
    w_check, b_check, ok = simplex(L_q, y, float(cfg['tau_uni']), prior)
    assert ok
    np.testing.assert_allclose(stat['weights'], w_check, atol=1e-12)
    assert np.isclose(stat['bias'], b_check, atol=1e-12)
    np.testing.assert_allclose(pred.h, L_h @ w_check + b_check, atol=1e-12)


def write_fixture(tmp_path, plan):
    assets = SyntheticAssets(tmp_path, plan)
    (tmp_path / 'configs').mkdir()
    save(tmp_path / 'configs/plan.json', plan)
    for name in ('README.md', 'EXPERIMENT_DESIGN.md', 'run.sh', '.gitignore'):
        (tmp_path / name).write_text('synthetic fixture\n')
    save(tmp_path / 'unit_tests.log', receipt(tmp_path, 1, '1 passed\n'))
    for u in units(plan):
        d = assets.prepared(u)
        hyps, aux_hyps, group_meta = hypothesis_set(d, plan)
        _, _, grant = assets.rosters(u)
        pre = plan_queries(d, hyps, aux_hyps, grant, plan)
        schedule = registration(d, plan, pre)
        reg, journal = oracle_files(tmp_path, u)
        save(reg, schedule)
        with OracleClient(assets.label_spec(u.dataset), grant, schedule, journal, root=tmp_path) as reader:
            m, f = adapt(d, hyps, aux_hyps, group_meta, grant, reader, plan, preplanned=pre)
        j, n = blind_files(tmp_path, u)
        save(j, m)
        save_npz(n, f)
    return assets


def test_dual_seal_and_independent_synthetic_verifier(tmp_path, plan, monkeypatch):
    assets = write_fixture(tmp_path, plan)

    def refuse_enter(*args):
        pytest.fail('H label channel opened before both expected seals')

    entry = LabelFile.__enter__
    monkeypatch.setattr(LabelFile, '__enter__', refuse_enter)
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path, plan, '0' * 64)
    token = blind_seal(tmp_path, plan, assets)
    assert len(token) == 64

    _, journal = oracle_files(tmp_path, units(plan)[0])
    journal.chmod(0o644)
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path, plan, token)
    journal.chmod(0o600)

    u = units(plan)[0]
    jp, _ = blind_files(tmp_path, u)
    original = jp.read_bytes()
    m = load(jp)
    m['queries']['random__K5__R0']['rounds'][0]['ids'][0] = assets.rosters(u)[1][0]
    jp.write_bytes(encode(m))
    with pytest.raises(PermissionError):
        assets.evaluation_labels(tmp_path, plan, token)
    with pytest.raises(PermissionError):
        blind_seal(tmp_path, plan, assets)
    jp.write_bytes(original)

    with pytest.raises(PermissionError):
        verify(tmp_path, assets, plan, 1)
    with pytest.raises(PermissionError):
        verify(tmp_path, assets, plan, 1, token)

    monkeypatch.setattr(LabelFile, '__enter__', entry)
    truth, snapshot = assets.evaluation_labels(tmp_path, plan, token)
    assert set(truth) == {('mut', 'node', 'P3'), ('mol', 'full_gine', 'H3')}
    score_batch(tmp_path, plan, truth, snapshot, token, 1)
    diagnostic_seal(tmp_path, plan, token)
    report_text = (tmp_path / 'REPORT.md').read_text()
    assert 'P1 总判定' in report_text and 'ad_v2_unified' in report_text

    command = (
        'from pathlib import Path; from test_s11b_v2 import SyntheticAssets; '
        'from s11b_v2_io import load; from s11b_v2_run import verify; '
        'p=Path.cwd(); plan=load(p/"configs/plan.json"); '
        'print("INDEPENDENT VERIFY",verify(p,SyntheticAssets(p,plan),plan,1,' + repr(token) + '))'
    )
    result = subprocess.run(
        [sys.executable, '-B', '-c', 'import sys; sys.path.insert(0,' + repr(str(EXP / 'tests')) + '); ' + command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert 'INDEPENDENT VERIFY' in result.stdout

    (tmp_path / 'REPORT.md').write_text('changed')
    monkeypatch.setattr(LabelFile, '__enter__', refuse_enter)
    with pytest.raises(PermissionError):
        verify(tmp_path, assets, plan, 1, token)


def test_resealed_batch_cannot_mint_external_grant(tmp_path, plan, monkeypatch):
    assets = write_fixture(tmp_path, plan)
    original = blind_seal(tmp_path, plan, assets)
    truth, snapshot = assets.evaluation_labels(tmp_path, plan, original)
    score_batch(tmp_path, plan, truth, snapshot, original, 1)
    diagnostic_seal(tmp_path, plan, original)

    j, _ = blind_files(tmp_path, units(plan)[0])
    m = load(j)
    m['groups']['components'] += 1
    j.write_bytes(encode(m))
    (tmp_path / 'blind_manifest.json').unlink()
    forged = blind_seal(tmp_path, plan, assets)
    assert forged != original
    (tmp_path / 'diagnostic_manifest.json').unlink()
    diagnostic_seal(tmp_path, plan, forged)

    def refuse(*args):
        pytest.fail('Self-resealed batch opened H')

    monkeypatch.setattr(LabelFile, '__enter__', refuse)
    for claimed in (None, original):
        with pytest.raises(PermissionError):
            verify(tmp_path, assets, plan, 1, claimed)


def test_preflight_upstream_pins_and_label_free_anchor_parity(monkeypatch):
    check_code()

    def forbid_target_labels(*args, **kwargs):
        pytest.fail('Target A/H label channel must never open during preflight/anchor parity test')

    monkeypatch.setattr(LabelFile, '__enter__', forbid_target_labels)
    monkeypatch.setattr(OracleClient, '__enter__', forbid_target_labels)

    full_plan = load(PLAN)
    assets = Assets.open(full_plan)
    by_name = {u.name: u for u in units(full_plan)}
    u_up = by_name['mut-node-P0-3405']
    u_down = by_name['mut-node-P3-3405']
    src_cache = prepare_source(assets, u_up, full_plan)
    d_up = prepare(assets, u_up, full_plan, source_cache=src_cache)
    d_down = prepare(assets, u_down, full_plan, source_cache=src_cache)
    assert d_up.up_scale is True and d_down.up_scale is False
    for d in (d_up, d_down):
        for role in ('A', 'H'):
            assert all(err < full_plan['parity'] for err in d.audit[role].values())
