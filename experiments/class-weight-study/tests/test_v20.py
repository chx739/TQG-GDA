"""Synthetic tests for the class-weight study, SOP §3.5 and blind execution."""
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

V20_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V20_ROOT.parents[1]
sys.path.insert(0, str(V20_ROOT / 'src'))

import v20_operators as operators
from v20_adapt import adapt20, fit20, fit_source20
from v20_approval import verify_approval
from v20_config import (
    BASE_CE_STEPS,
    PLAN,
    PRIMARY,
    RunConfig,
    ARM, BAL_NEURAL, BAL_HEAD, BAL_CAL, SEEDS,
    code_sha256,
    cuts20,
    encode,
    get_np,
    grid20,
    methods,
    put_np,
    require_v19_repo,
    resolve_units,
    sha,
)
from v20_metrics import _aggregate_source_diagnostics, metrics20
from v20_operators import _pivot20, _solve20, embed_health, ops20, stats20, v19fit

require_v19_repo(REPO_ROOT)
import data as vd
import models
from features import SourceEncoder, structure


def make_synthetic_raw(n, seed_offset=101, attr=True, typed=True, isolated_last=False):
    graphs = []
    for i in range(n):
        rng = np.random.default_rng(seed_offset + i)
        k = 5 + (i % 6)
        if isolated_last and i == n - 1:
            edges = []
            bonds = None
        else:
            pairs = [(j, (j + 1) % k) for j in range(k)]
            if i % 3 == 1:
                pairs.append((1, 3))
            edges = [[u, v] for u, v in pairs for u, v in ((u, v), (v, u))]
            bonds = (
                np.repeat(rng.integers(1, 4, len(pairs)), 2).tolist()
                if typed else None
            )
        x = rng.integers(1, 6, k).tolist()
        x[0] = 1 + (i % 2) if i < n else 42
        a = rng.normal(size=k).tolist() if attr else None
        graphs.append(vd.Raw(i, x, edges, bonds, a))
    return graphs


def to_structured(raws):
    return [structure(g) for g in raws]


ARMS = {
    'A': [True, True, True],
    'B': [False, True, True],
    'C': [True, False, True],
    'D': [True, True, False],
    'E': [False, False, False],
}


def test_study_plan(tmp_path, monkeypatch):
    assert PLAN['arms'] == ARMS
    assert SEEDS == (3405, 3406, 3407)
    assert PRIMARY == 'd00_M_TT_16' and BASE_CE_STEPS == 16
    assert (V20_ROOT / 'run_study.sh').is_file()
    assert set(resolve_units('all', 'both')) == {
        f'{ds}_{axis}' for ds in ('PROTEINS', 'Mutagenicity', 'NCI1') for axis in ('edge', 'node')
    }
    monkeypatch.delenv('PROFILE', raising=False)
    for key, value in dict(REPO=REPO_ROOT, DATA=tmp_path, OUT=tmp_path, RUN_ID='custom_run-17',
                           SCOPE='PROTEINS', SHIFT='edge', DEVICE='cpu').items():
        monkeypatch.setenv(key, str(value))
    cfg = RunConfig.from_env()
    assert cfg.profile == 'study' and cfg.run_id == 'custom_run-17'
    assert cfg.units == ('PROTEINS_edge',)
    monkeypatch.setenv('PROFILE', 'unknown')
    with pytest.raises(RuntimeError, match='PROFILE'):
        RunConfig.from_env()
    assert list(cfg.grid) == ['d00'] and cfg.grid['d00']['modes'] == ['SS', 'M', 'TT']
    assert cfg.cuts == [16]
    assert len(cfg.keys) == 8 and set(cfg.keys) == {
        'anchor', 'source_ce', 'ce_plus_16', 'd00_SS_SS_16', 'd00_SS_TT_16',
        'd00_M_SS_16', PRIMARY, 'd00_TT_TT_16',
    }
    spec = cfg.specification()
    assert spec['primary_arm'] == 'A' and spec['arm'] == ARM
    assert spec['balance'] == dict(neural=BAL_NEURAL, head=BAL_HEAD, calibration=BAL_CAL)
    budget = spec['budget']
    assert budget['source_packs'] == budget['calibrations'] == 12
    assert budget['outer_lr_fits'] == budget['outer_svc_fits'] == 48
    assert budget['base_fits'] == 48 and budget['inner_fits'] == 144
    assert budget['inner_lr_fits'] == 1008 and budget['paired_cells'] == 36


@pytest.mark.parametrize('arm', ARMS)
def test_arm_in_fresh_process(arm):
    # Configuration and V19's imported weights are bound at module import.
    env = dict(os.environ, ARM=arm, PROFILE='study', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE', None)
    subprocess.run([sys.executable, '-B', '-c',
                    "import runpy, sys; runpy.run_path(sys.argv[1])['_check_arm'](sys.argv[2])",
                    str(Path(__file__).resolve()), arm], env=env, check=True)


def _check_arm(arm):
    from unittest.mock import patch
    import v19

    assert Path(models.__file__).resolve() == V20_ROOT / 'src' / 'models.py'
    assert ARM == arm and [BAL_NEURAL, BAL_HEAD, BAL_CAL] == ARMS[arm]
    neural, head, cal = ARMS[arm]
    y = np.array([0, 0, 0, 1] * 4)
    for labels in (y, y[2:]):
        balanced = len(labels) / (2. * np.bincount(labels)[labels])
        expected = balanced if neural else np.ones_like(balanced)
        np.testing.assert_allclose(models.balanced_weights(labels), balanced)
        np.testing.assert_allclose(models.weights(labels), expected)
        np.testing.assert_allclose(v19.weights(labels), expected)

    # Constant OOF logits isolate the intercept. B must stay centered and D must
    # shift toward the majority, even though their neural switches do the opposite.
    for cols in (1, 2):
        beta = models.calibrate(np.zeros((len(y), cols)), y)
        np.testing.assert_allclose(beta[:-1], 0., atol=1e-9)
        p = 1. / (1. + np.exp(-beta[-1]))
        assert abs(p - (.5 if cal else y.mean()) + 2 * models.REG * beta[-1]) < 1e-7
        if cal:
            assert abs(beta[-1]) < 1e-7
        else:
            assert -4. < beta[-1] < 0.

    cw = 'balanced' if head else None
    probe = models.logistic(np.zeros((len(y), 2)), y, 8.)
    assert probe.class_weight == cw and probe.C == 8.
    assert abs(probe.intercept_[0] - (0. if head else -np.log(3.))) < 1e-5
    source = to_structured(make_synthetic_raw(len(y)))
    with patch.object(models, 'EPOCHS', 3), \
            patch.object(models, 'SVC', wraps=models.SVC) as svc, \
            patch.object(models, 'LogisticRegression', wraps=models.LogisticRegression) as lr, \
            patch.object(models.F, 'binary_cross_entropy_with_logits',
                         wraps=models.F.binary_cross_entropy_with_logits) as bce:
        with patch.object(operators, 'CANDIDATE_EPOCHS', (3,)):
            valid = to_structured(make_synthetic_raw(4, seed_offset=900))
            operators.inner_trajectory(source, valid, y, y[:4], 3405, 0, 'cpu')
        inner_calls = bce.call_count
        assert inner_calls > 0 and lr.call_count == 1
        models.fit_fold(source, y, 3405, 'cpu')
    assert svc.call_count == 1 and lr.call_count == 2
    assert svc.call_args.kwargs['class_weight'] == cw and svc.call_args.kwargs['C'] == 4.
    assert all(c.kwargs['class_weight'] == cw and c.kwargs['C'] == 8. for c in lr.call_args_list)
    assert bce.call_count > inner_calls
    for call in bce.call_args_list:
        labels = call.args[1].long().numpy()
        weight = call.args[2] if len(call.args) > 2 else call.kwargs['weight']
        np.testing.assert_allclose(weight.numpy(), np.where(labels, 2., 2. / 3.) if neural else 1.)


def test_rule_e_unrounded_auc_mean_round9_nll_and_earliest_tie():
    """GraphCPF-v20-cv/curves.py rule E, without importing the diagnostic project."""
    epochs = (10, 20, 30, 45, 60, 75, 90)
    assert operators.CANDIDATE_EPOCHS == epochs
    assert [operators.trajectory_epochs(t) for t in epochs] == [
        (3, 7, 10), (7, 13, 20), (10, 20, 30), (15, 30, 45),
        (20, 40, 60), (25, 50, 75), (30, 60, 90),
    ]
    # 20 is just outside the window. 30 is exactly on its edge, with higher raw
    # NLL than 60 but the same rounded NLL. Reverse order must not change ties.
    rows = [dict(epoch=e, fold=j, auroc=70., nll=.01) for j in range(3) for e in reversed(epochs)]
    for r in rows:
        j = r['fold']
        if r['epoch'] == 20:
            r.update(auroc=79.4999999999)
        if r['epoch'] == 30:
            r.update(auroc=(60., 80., 98.5)[j], nll=(.7100000012, .11, .08)[j])
        if r['epoch'] == 45:
            r.update(auroc=80., nll=.4)
        if r['epoch'] == 60:
            r.update(auroc=79.75, nll=.3)
    t, means = operators.choose_epoch(rows)
    assert t == 30 and [r['epoch'] for r in means] == list(epochs)
    assert means[2]['auroc'] == 79.5 and means[2]['nll'] > means[4]['nll']
    next(r for r in rows if r['epoch'] == 30 and r['fold'] == 0)['nll'] += 2e-9
    assert operators.choose_epoch(rows)[0] == 60
    for invalid in (rows[:-1], rows + [rows[0]], [dict(rows[0], fold=-1), *rows[1:]],
                    [dict(rows[0], auroc=np.nan), *rows[1:]], [dict(rows[0], nll=np.inf), *rows[1:]]):
        with pytest.raises(ValueError):
            operators.choose_epoch(invalid)


def test_inner_lr_checkpoints_share_one_optimizer(monkeypatch):
    """Compare one inner trajectory with V19 prefix fits and a fold-local LR probe."""
    raw = make_synthetic_raw(18)
    raw[-1].nodes[0] = 99999
    raw[-1].types[:2] = [88888, 88888]
    train, valid = to_structured(raw[:12]), to_structured(raw[12:])
    y, v = np.array([0, 0, 1] * 4), np.array([0, 0, 1, 0, 0, 1])
    optimizers = []
    init = torch.optim.AdamW.__init__

    def watched(opt, *args, **kw):
        init(opt, *args, **kw)
        optimizers.append(opt)

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, '__init__', watched)
        rows = operators.inner_trajectory(train, valid, y, v, 3422, 1, 'cpu')
    assert len(optimizers) == 1
    assert {int(s['step']) for s in optimizers[0].state.values()} == {90}
    assert [(r['fold'], r['epoch']) for r in rows] == [(1, t) for t in operators.CANDIDATE_EPOCHS]
    enc = SourceEncoder.fit(train)
    tr, va = list(map(enc.transform, train)), list(map(enc.transform, valid))
    assert va[-1].nodes[0] == va[-1].types[0] == 0
    for r in rows:
        monkeypatch.setattr(models, 'EPOCHS', r['epoch'])
        net, _ = models.train_base(tr, enc.sizes, y, 3422, 'cpu')
        h, hv = models.embedding(net, tr, 'cpu'), models.embedding(net, va, 'cpu')
        mu = h.mean(0)
        scale = models.row_scale(h, mu)
        lr = models.logistic((h - mu) / scale, y, 8.)
        z = ((hv - mu) / scale) @ lr.coef_[0] + lr.intercept_[0]
        assert r['auroc'] == 100. * roc_auc_score(v, z)
        assert r['nll'] == pytest.approx((np.logaddexp(0., z) - v * z).mean(), abs=1e-12)


def test_pivot_and_completion_algebra():
    rng = np.random.default_rng(7)
    d = 16
    B = rng.normal(size=(40, d))
    K = (B.T @ B) / len(B)
    pick = _pivot20(K)[:4]
    assert len(pick) == 4 and len(set(pick.tolist())) == 4
    P = np.eye(d)[:, pick]
    np.testing.assert_allclose(P.T @ P, np.eye(4), atol=1e-12)

    # Synthetic moments for 2 groups, 4 phases
    first = np.zeros((2, 4, d))
    second = np.zeros((2, 4, d, d))
    for g in range(2):
        for p in range(4):
            X = rng.normal(loc=0.2 * p, size=(30, d))
            first[g, p] = X.mean(0)
            second[g, p] = (X.T @ X) / len(X)
    m = dict(mass=np.array([0.5, 0.5]), first=first, second=second)
    gamma = np.sqrt(np.trace(second.sum(0), axis1=1, axis2=2))
    cfg = dict(ridge=0.1, cap=2.0)

    c_norm = _solve20(m, gamma, pick, cfg, 'normal', 0, seed=3405)
    c_stat = _solve20(m, gamma, pick, cfg, 'static', 0, seed=3405)
    c_ind = _solve20(m, gamma, pick, cfg, 'ind', 0, seed=3405)
    c_sign = _solve20(m, gamma, pick, cfg, 'sign', 0, seed=3405)

    for c in (c_norm, c_stat, c_ind, c_sign):
        assert c.shape == (2, d, 4)
        np.testing.assert_allclose(np.einsum('dr,gds->grs', P, c), 0.0, atol=1e-12)
        for g in range(2):
            assert np.linalg.norm(c[g], ord=2) <= 2.0 + 1e-10
            # Task coordinate invariance: P^T (P + C) a == a
            a = rng.normal(size=4)
            np.testing.assert_allclose(P.T @ ((P + c[g]) @ a), a, atol=1e-12)

    # Sign flip preserves L^T L for every group while changing non-P entries
    for g in range(2):
        L0 = P + c_norm[g]
        L1 = P + c_sign[g]
        np.testing.assert_allclose(L0.T @ L0, L1.T @ L1, atol=1e-10)
    assert not np.allclose(c_norm, c_ind)
    assert not np.allclose(c_norm, c_stat)


def test_metrics_and_ece_verification():
    rng = np.random.default_rng(123)
    y = np.array([0, 1] * 25, dtype=np.int64)
    z = rng.normal(size=(7, len(y)))
    # Include ties and exact 0.1 bin boundaries (logit(0.3), logit(0.5), logit(0.7))
    z[0, :5] = 0.25
    z[1, 0] = 0.0
    z[1, 1] = np.log(0.3 / 0.7)
    z[1, 2] = np.log(0.7 / 0.3)
    vals = metrics20(z, y, expected_rows=7, verify=True)
    assert vals.shape == (7, 6)
    assert np.all((vals[:, 4] >= 0.0) & (vals[:, 4] <= 1.0))  # ECE in [0, 1]


def test_embed_health_bounds():
    rng = np.random.default_rng(9)
    h = rng.normal(size=(40, 32))
    er, t1, cos = embed_health(h)
    assert 1.0 < er <= 32.0
    assert 0.0 < t1 <= 1.0
    assert -1.0 <= cos <= 1.0
    # Rank-1 collapsed embeddings should yield eff_rank ~= 1 and cos ~= 1
    ones = np.ones((20, 32))
    er1, _, cos1 = embed_health(ones)
    assert er1 == 0.0 and abs(cos1 - 1.0) < 1e-9


def test_local_frozen_bit_parity_and_curves_inert(monkeypatch):
    monkeypatch.setattr(operators, 'CANDIDATE_EPOCHS', (4,))
    monkeypatch.setattr(models, 'EPOCHS', 4)
    src = to_structured(make_synthetic_raw(24, seed_offset=200))
    y = np.arange(len(src)) % 2

    frozen_ref, _ = models.Frozen.fit(src, y, 3405, 'cpu')
    frozen_v20, traces, curves, profile = v19fit(src, y, 3405, 'cpu', record_curves=True)

    np.testing.assert_array_equal(frozen_ref.oof, frozen_v20.oof)
    np.testing.assert_array_equal(frozen_ref.beta, frozen_v20.beta)
    for f0, f1 in zip(frozen_ref.folds, frozen_v20.folds):
        for k in f0:
            np.testing.assert_array_equal(f0[k], f1[k])
    assert len(traces) == 4 and len(curves) >= 2
    assert '1' in curves and '4' in curves
    assert profile['n_total'] == 24 and profile['min_val_cls'] == 3


def test_selection_excludes_outer_holdout():
    raw = make_synthetic_raw(24)
    y = np.arange(len(raw)) % 2
    _, hold = next(StratifiedKFold(4, shuffle=True, random_state=3405).split(y, y))
    original, _, _, profile = v19fit(to_structured(raw), y, 3405, 'cpu')
    for i in hold:
        raw[i].nodes = [100000 + int(i)] * len(raw[i].nodes)
        raw[i].attr = [1e5] * len(raw[i].nodes)
    changed, _, curves, after = v19fit(to_structured(raw), y, 3405, 'cpu', record_curves=False)
    # Only H_0 changed. Compare all seven candidate metrics as well as the winner.
    assert curves == {}
    assert len(profile['epoch_selection'][0]['candidates']) == 7
    assert profile['epoch_selection'][0] == after['epoch_selection'][0]
    for key, value in original.folds[0].items():
        np.testing.assert_array_equal(value, changed.folds[0][key])


def test_nested_splits_dynamic_checkpoints_and_replay(monkeypatch):
    source = to_structured(make_synthetic_raw(24))
    y = np.arange(len(source)) % 2
    seed = 3405
    stops = (10, 20, 30, 45)
    outer = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(y, y))
    expected = {}
    for k, (train, _) in enumerate(outer):
        base = seed + 100 * k
        inner = StratifiedKFold(3, shuffle=True, random_state=base + 777)
        for j, (a, b) in enumerate(inner.split(train, y[train])):
            expected[base + 17 * j, j] = (train[a], train[b], stops[k])

    # Stub only the inner probe observations to force four distinct T values.
    def observations(train, valid, labels, held, seed, fold, device):
        a, b, t = expected.pop((seed, fold))
        np.testing.assert_array_equal([g.graph.gid for g in train], a)
        np.testing.assert_array_equal([g.graph.gid for g in valid], b)
        np.testing.assert_array_equal(labels, y[a])
        np.testing.assert_array_equal(held, y[b])
        return [dict(fold=fold, epoch=e, auroc=80. + fold, nll=.2 if e == t else .6)
                for e in operators.CANDIDATE_EPOCHS]

    monkeypatch.setattr(operators, 'inner_trajectory', observations)
    grid = grid20('study')
    bundle = fit_source20(source, y, seed, 'cpu', grid, [16], record_curves=True)
    assert not expected
    selections = json.loads(bundle['source_profile'].tobytes())['epoch_selection']
    assert [r['T'] for r in selections] == list(stops)
    curves = json.loads(bundle['source_curves'].tobytes())
    assert {int(e): r['n_folds'] for e, r in curves.items()} == {
        e: sum(t >= e for t in stops) for e in PLAN['source_curve_epochs'] if e <= max(stops)
    }
    for k, (train, _) in enumerate(outer):
        t = stops[k]
        points = [round(t / 3), round(2 * t / 3), t]
        assert selections[k]['fold'] == k and selections[k]['checkpoints'] == points
        np.testing.assert_array_equal(bundle[f'{k}/base/train'], train)
        tr = [source[i] for i in train]
        enc = SourceEncoder.fit(tr)
        for prefix, epoch in zip(('ck0', 'ck1', 'base'), points):
            monkeypatch.setattr(models, 'EPOCHS', epoch)
            ref, _ = models.train_base(list(map(enc.transform, tr)), enc.sizes, y[train], seed + 100 * k, 'cpu')
            for name, tensor in ref.state_dict().items():
                np.testing.assert_array_equal(bundle[f'{k}/{prefix}/{name}'], tensor.numpy())

    # audit=True compares each fold's B logits with the original V19 source_ce update.
    target = to_structured(make_synthetic_raw(8, seed_offset=701))
    pred, _, _ = adapt20(bundle, source, target, y, seed, 'cpu', grid, [16], audit=True)
    assert np.isfinite(pred).all()

    _, profiles, rows = _aggregate_source_diagnostics(None, 'synthetic', lambda *args: bundle)
    assert len(profiles) == 4 and len(rows) == 4 * 3 * 4 * 7
    assert len({(r['source'], r['seed'], r['fold'], r['epoch']) for r in rows}) == len(rows)
    for r in rows:
        t = stops[r['fold']]
        assert r['T'] == t and (r['ck1'], r['ck2'], r['ck3']) == operators.trajectory_epochs(t)
        assert r['mean_auroc'] == 81.
        assert r['mean_nll'] == pytest.approx(.2 if r['epoch'] == t else .6)


def test_source_curves_weight_only_folds_reaching_epoch():
    def load(unit, source, seed):
        n = seed - 3405
        curves = {'10': dict(n_folds=4, va_nll=1.)}
        if n:
            curves['20'] = dict(n_folds=n, va_nll=float(n))
        return dict(source_curves=np.frombuffer(encode(curves), np.uint8))

    curves, _, _ = _aggregate_source_diagnostics(None, 'synthetic', load)
    assert len(curves) == 8
    for r in curves:
        expected = (3, 12, 1.) if r['epoch'] == 10 else (2, 3, 5. / 3.)
        assert (r['n_seeds'], r['n_folds'], r['va_nll']) == pytest.approx(expected)


def test_sop35_universality_third_domain_relabel_and_boundary(monkeypatch):
    """SOP §3.5: non-current-domain irrelevance, ID permutation equivariance, missing-attr invariance."""
    monkeypatch.setattr(operators, 'CANDIDATE_EPOCHS', (3,))
    monkeypatch.setattr(models, 'EPOCHS', 3)
    s_raw = make_synthetic_raw(24, seed_offset=300, attr=True, typed=True)
    t_raw = make_synthetic_raw(12, seed_offset=400, attr=True, typed=True, isolated_last=True)
    y = np.arange(len(s_raw)) % 2

    g_small, cuts = grid20('study'), cuts20('study')

    def run_pair(sr, tr):
        s_g = to_structured(sr)
        t_g = to_structured(tr)
        b = fit_source20(s_g, y, 3405, 'cpu', g_small, cuts, record_curves=True)
        z, det, ac = adapt20(b, s_g, t_g, y, 3405, 'cpu', g_small, cuts, audit=True)
        return b, z, det, ac

    # 1. Baseline run
    _, z0, det0, ac0 = run_pair(s_raw, t_raw)

    assert {'1', '16'} <= set(ac0['d00_M_TT'])
    assert len(det0[0]['d00']) == 2 and all(layer['active'] for layer in det0[0]['d00'])

    # 2. Genuine 3-domain split-chain irrelevance: mutate third domain U in a shared graph pool
    # and pass through vd.split -> structure -> fit_source20 -> adapt20; source vocab, bundle, and target logits must match bit-for-bit
    def run_three_domain_chain(extra_node_id):
        u_raw = make_synthetic_raw(10, seed_offset=500, attr=True, typed=True)
        u_raw[0].nodes[0] = extra_node_id
        u_raw[0].types[:2] = [extra_node_id] * 2
        pool = []
        for idx, g in enumerate(copy.deepcopy(s_raw) + copy.deepcopy(t_raw) + u_raw):
            g.gid = idx
            pool.append(g)
        s_ids = list(range(len(s_raw)))
        t_ids = list(range(len(s_raw), len(s_raw) + len(t_raw)))
        s_split = [vd.Raw(**r) for r in vd.split(pool, s_ids)]
        t_split = [vd.Raw(**r) for r in vd.split(pool, t_ids)]
        s_g = to_structured(s_split)
        t_g = to_structured(t_split)
        enc_sizes = SourceEncoder.fit(s_g).sizes
        b = fit_source20(s_g, y, 3405, 'cpu', g_small, cuts, record_curves=True)
        z, _, _ = adapt20(b, s_g, t_g, y, 3405, 'cpu', g_small, cuts, audit=False)
        return enc_sizes, b, z

    sz_a, b_a, z_a = run_three_domain_chain(3)
    sz_b, b_b, z_b = run_three_domain_chain(999999)
    assert sz_a == sz_b
    np.testing.assert_array_equal(b_a['0/base/node.weight'], b_b['0/base/node.weight'])
    np.testing.assert_array_equal(b_a['source_profile'], b_b['source_profile'])
    np.testing.assert_array_equal(z_a, z_b)
    np.testing.assert_array_equal(z0, z_a)

    # 3. Bijective categorical ID relabeling (node & edge labels) -> bit-for-bit identical
    s_rel = copy.deepcopy(s_raw)
    t_rel = copy.deepcopy(t_raw)
    for g in s_rel + t_rel:
        g.nodes = [70001 - 13 * v for v in g.nodes]
        if g.types is not None:
            g.types = [5003 - 7 * v for v in g.types]
    _, z_rel, _, _ = run_pair(s_rel, t_rel)
    np.testing.assert_array_equal(z0, z_rel)

    # 4. Missing attributes / untyped edges -> uniform 3x128 backbone & same operator architecture
    for attr_flag in (False, True):
        for typed_flag in (False, True):
            s_m = make_synthetic_raw(24, seed_offset=600, attr=attr_flag, typed=typed_flag)
            t_m = make_synthetic_raw(10, seed_offset=700, attr=False, typed=False)
            b_m, z_m, det_m, _ = run_pair(s_m, t_m)
            assert np.isfinite(z_m).all()
            for i in range(3):
                assert b_m[f'0/base/layers.{i}.0.weight'].shape == (128, 128)
            assert '0/base/layers.3.0.weight' not in b_m
            assert [layer['active'] for layer in det_m[0]['d00']] == [True, True]
            # Unseen OOV node maps to padding index 0
            enc = SourceEncoder.fit(to_structured(s_m))
            unk = structure(vd.Raw(9999, [-99999], [], None, None))
            assert enc.transform(unk).nodes[0] == 0


def test_approval_gate_enforces_rules(monkeypatch, tmp_path):
    fake_data = tmp_path / 'datasets'
    fake_out = tmp_path / 'out'
    fake_out.mkdir()
    appr_dir = tmp_path / 'etc_appr'
    appr_dir.mkdir()
    appr_file = appr_dir / 'approval.json'

    cfg = RunConfig(
        repo=REPO_ROOT,
        data=fake_data,
        out=fake_out,
        run_id='v20_test_01',
        profile='study',
        scope='molecules',
        shift='both',
        device='cpu',
        units=('Mutagenicity_edge',),
    )
    fake_data_digest = sha(encode({'Mutagenicity_edge': 'dummy'}))
    monkeypatch.setattr('v20_approval.data_index_manifest', lambda r, d, u: {'Mutagenicity_edge': 'dummy'})

    valid = dict(
        approval_id='appr_v20_test',
        run_id='v20_test_01',
        primary_key=PRIMARY, arm=ARM,
        verdict='PASS',
        allowed_actions=['formal', 'score', 'verify'],
        dataset_shifts=['Mutagenicity_edge', 'Mutagenicity_node'],
        code_sha256=code_sha256(),
        data_index_sha256=fake_data_digest,
        author_session='author_01',
        reviewer_session='codex_reviewer_01',
        coordinator_signoff='coord_01',
        user_run_auth='user_auth_01',
    )
    appr_file.write_bytes(encode(valid))
    res = verify_approval(cfg, 'all', approval_path=str(appr_file))
    assert res['approval_id'] == 'appr_v20_test' and res['arm'] == ARM

    missing = valid.copy()
    del missing['arm']
    appr_file.write_bytes(encode(missing))
    with pytest.raises(RuntimeError):
        verify_approval(cfg, 'run', approval_path=str(appr_file), check_data=False)

    # Reject mismatched arms even if run ID, hashes and all other fields match.
    for bad_patch in (
        dict(arm='B' if ARM == 'A' else 'A'),
        dict(arm=None),
        dict(verdict='HOLD'),
        dict(reviewer_session='author_01'),
        dict(code_sha256='0' * 64),
        dict(run_id='other_run'),
        dict(primary_key='wrong_key'),
        dict(allowed_actions=['formal']),
    ):
        bad = dict(valid, **bad_patch)
        appr_file.write_bytes(encode(bad))
        with pytest.raises(RuntimeError, match='arm' if 'arm' in bad_patch else None):
            verify_approval(cfg, 'all', approval_path=str(appr_file))
        if 'arm' in bad_patch:
            with pytest.raises(RuntimeError, match='arm'):
                verify_approval(cfg, 'run', approval_path=str(appr_file), check_data=False)

    inside_out = fake_out / 'approval.json'
    inside_out.write_bytes(encode(valid))
    with pytest.raises(RuntimeError):
        verify_approval(cfg, 'all', approval_path=str(inside_out))

    # Internal live entrypoints must also reject missing/bad APPROVAL_JSON before reading any data
    from v20_pipeline import prepare_graphs_worker, prepare_source_worker, seal_worker, verify_data_worker, worker20
    monkeypatch.delenv('APPROVAL_JSON', raising=False)
    with pytest.raises(RuntimeError, match='APPROVAL_JSON'):
        verify_data_worker(cfg)
    with pytest.raises(RuntimeError, match='APPROVAL_JSON'):
        prepare_graphs_worker(cfg, 'Mutagenicity_edge')
    with pytest.raises(RuntimeError, match='APPROVAL_JSON'):
        prepare_source_worker(cfg, 'Mutagenicity_edge', 0)
    with pytest.raises(RuntimeError, match='APPROVAL_JSON'):
        worker20(cfg, 'Mutagenicity_edge', 0, -1, None)
    with pytest.raises(RuntimeError, match='APPROVAL_JSON'):
        seal_worker(cfg)

    # Worker & prep must enforce scope/job bounds BEFORE approval and never call cross-domain data_index_manifest
    def _forbid_cross_domain(*a, **kw):
        raise AssertionError('unexpected cross-domain data_index_manifest call')

    monkeypatch.setattr('v20_approval.data_index_manifest', _forbid_cross_domain)
    appr_file.write_bytes(encode(valid))
    res_no_data = verify_approval(cfg, 'run', approval_path=str(appr_file), check_data=False)
    assert res_no_data['data_index_sha256'] == fake_data_digest

    with pytest.raises(RuntimeError, match='unknown job'):
        worker20(cfg, 'PROTEINS_edge', 0, -1, None)

    monkeypatch.setenv('APPROVAL_JSON', str(appr_file))
    with pytest.raises(RuntimeError, match='unauthorized'):
        prepare_graphs_worker(cfg, 'PROTEINS_edge')
    with pytest.raises(RuntimeError, match='unauthorized'):
        prepare_source_worker(cfg, 'PROTEINS_edge', 0)


def test_blind_manifest_and_verify_receipt_chain(monkeypatch, tmp_path):
    """Verify full score->verify approval_id chain, pre-results20 rejection, report tamper & first-source prep."""
    import v20_metrics as vm20
    import v20_pipeline as vp20
    from v20_config import SEEDS, digest as sha_file

    cfg = RunConfig(
        repo=REPO_ROOT,
        data=tmp_path / 'datasets',
        out=tmp_path / 'out',
        run_id='v20_rec_test',
        profile='study',
        scope='molecules',
        shift='edge',
        device='cpu',
        units=('Mutagenicity_edge',),
    )
    cfg.root.mkdir(parents=True)
    snap = encode(cfg.snapshot())
    (cfg.root / 'plan.json').write_bytes(snap)
    dim = {'Mutagenicity_edge/0/dummy': '0' * 64}
    vp20.data_index_file(cfg).parent.mkdir(parents=True, exist_ok=True)
    vp20.data_index_file(cfg).write_bytes(encode(dim))
    for i in range(4):
        gp = vp20.graphfile(cfg, 'Mutagenicity_edge', i)
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_bytes(f'[{i}]\n'.encode())
        rp = vp20.receiptfile(cfg, 'Mutagenicity_edge', i)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_bytes(encode(dict(unit='Mutagenicity_edge', source=i, shard_sha256='abc')))
    # Notice private_shards/y*.json does NOT exist yet -> manifest20 must succeed without touching private_shards
    for is_src in (True, False):
        for u, s, t in vp20.jobs(cfg, is_src):
            for sd in SEEDS:
                put_np(vp20.pred_path(cfg, u, s, t, sd), ok=np.array([1]))
    appr_id = 'appr_chain_01'
    m = vp20.manifest20(cfg, approval_id=appr_id)
    assert m['approval_id'] == appr_id
    assert all('private_shards' not in k for k in m)
    assert any('/source/s0/' in k for k in m)
    assert any('/inputs/receipts/s0/' in k for k in m)
    vp20.seal_file(cfg).parent.mkdir(parents=True, exist_ok=True)
    vp20.seal_file(cfg).write_bytes(encode(m))

    # Stub results20 to test full positive score -> verify AND negative tampered approval_id / report checks
    calls = {'n': 0}

    def fake_results(c, u, verify, *a, **kw):
        calls['n'] += 1
        tune_map = {}
        for k in c.candidates:
            tune_map[k] = dict(
                method=k, ACC=75.0, delta_source_ce=1.0, delta_AUROC=0.5, ECE=0.05,
                delta_ce_plus=0.5, delta_SS_SS=0.5, delta_SS_TT=0.5, delta_H=1.0,
                win=8, loss=4, seed_wins=3, stable=1, beats_controls=1, worst_delta=-0.5,
            )
        return {'summary.csv': b'unit,method,ACC\nMutagenicity_edge,d00_M_TT_16,75.0\n'}, tune_map, []

    monkeypatch.setattr(vm20, 'results20', fake_results)

    # 1. Missing score_receipt rejected BEFORE results20
    with pytest.raises(RuntimeError, match='score_receipt'):
        vm20.score20_all(
            cfg, verify=True, manifest_fn=vp20.manifest20,
            pred_loader=lambda *a: None, src_loader=lambda *a: None,
            labelfile_fn=lambda u, i: vp20.labelfile(cfg, u, i),
            receiptfile_fn=lambda u, i: vp20.receiptfile(cfg, u, i),
            approval_id=appr_id, seal_path=vp20.seal_file(cfg),
        )
    assert calls['n'] == 0

    # 2. Positive score -> verify succeeds end-to-end
    vm20.score20_all(
        cfg, verify=False, manifest_fn=vp20.manifest20,
        pred_loader=lambda *a: None, src_loader=lambda *a: None,
        labelfile_fn=lambda u, i: vp20.labelfile(cfg, u, i),
        receiptfile_fn=lambda u, i: vp20.receiptfile(cfg, u, i),
        approval_id=appr_id, seal_path=vp20.seal_file(cfg),
    )
    assert (cfg.root / 'score_receipt.json').is_file()
    vm20.score20_all(
        cfg, verify=True, manifest_fn=vp20.manifest20,
        pred_loader=lambda *a: None, src_loader=lambda *a: None,
        labelfile_fn=lambda u, i: vp20.labelfile(cfg, u, i),
        receiptfile_fn=lambda u, i: vp20.receiptfile(cfg, u, i),
        approval_id=appr_id, seal_path=vp20.seal_file(cfg),
    )
    assert (cfg.root / 'verify_receipt.json').is_file()

    # 3. Mutate ONLY score_receipt.json approval_id -> rejected BEFORE results20!
    calls['n'] = 0
    orig_score = json.loads((cfg.root / 'score_receipt.json').read_bytes())
    bad_score = dict(orig_score, approval_id='wrong_appr_id')
    (cfg.root / 'score_receipt.json').write_bytes(encode(bad_score))
    with pytest.raises(RuntimeError, match='score_receipt'):
        vm20.score20_all(
            cfg, verify=True, manifest_fn=vp20.manifest20,
            pred_loader=lambda *a: None, src_loader=lambda *a: None,
            labelfile_fn=lambda u, i: vp20.labelfile(cfg, u, i),
            receiptfile_fn=lambda u, i: vp20.receiptfile(cfg, u, i),
            approval_id=appr_id, seal_path=vp20.seal_file(cfg),
        )
    assert calls['n'] == 0

    # 4. Restore score_receipt, tamper summary.csv digest -> rejected by verify
    (cfg.root / 'score_receipt.json').write_bytes(encode(orig_score))
    sum_csv = cfg.root / 'Mutagenicity_edge' / 'reports' / 'summary.csv'
    orig_csv = sum_csv.read_bytes()
    sum_csv.write_bytes(orig_csv + b'#tamper\n')
    with pytest.raises(RuntimeError, match='report differs'):
        vm20.score20_all(
            cfg, verify=True, manifest_fn=vp20.manifest20,
            pred_loader=lambda *a: None, src_loader=lambda *a: None,
            labelfile_fn=lambda u, i: vp20.labelfile(cfg, u, i),
            receiptfile_fn=lambda u, i: vp20.receiptfile(cfg, u, i),
            approval_id=appr_id, seal_path=vp20.seal_file(cfg),
        )
    sum_csv.write_bytes(orig_csv)

    # 5. Mismatched approval_id against sealed blind_manifest -> rejected BEFORE results20
    calls['n'] = 0
    with pytest.raises(RuntimeError, match='approval_id'):
        vm20.score20_all(
            cfg, verify=False, manifest_fn=vp20.manifest20,
            pred_loader=lambda *a: None, src_loader=lambda *a: None,
            labelfile_fn=lambda u, i: vp20.labelfile(cfg, u, i),
            receiptfile_fn=lambda u, i: vp20.receiptfile(cfg, u, i),
            approval_id='different_id', seal_path=vp20.seal_file(cfg),
        )
    assert calls['n'] == 0

    # 6. Real Linux Landlock __seal subprocess test: private shards + raw label exist -> EACCES proven!
    if sys.platform == 'linux':
        fake_lbl = cfg.data / 'Mutagenicity' / 'Mutagenicity_graph_labels.txt'
        fake_lbl.parent.mkdir(parents=True, exist_ok=True)
        fake_lbl.write_bytes(b'0\n1\n')
        sent = vp20.sentinel_file(cfg, 'Mutagenicity_edge')
        sent.parent.mkdir(parents=True, exist_ok=True)
        sent.write_bytes(b'sentinel\n')
        for i in range(4):
            lf = vp20.labelfile(cfg, 'Mutagenicity_edge', i)
            lf.parent.mkdir(parents=True, exist_ok=True)
            lf.write_bytes(encode(dict(ids=[i], y=[i % 2])))
        vp20.seal_file(cfg).unlink()
        appr_path = tmp_path / 'ext_appr' / 'appr.json'
        appr_path.parent.mkdir(parents=True, exist_ok=True)
        appr_path.write_bytes(encode(dict(
            approval_id=appr_id,
            run_id=cfg.run_id,
            primary_key=PRIMARY, arm=ARM,
            verdict='PASS',
            allowed_actions=['formal', 'score', 'verify'],
            dataset_shifts=['Mutagenicity_edge'],
            code_sha256=code_sha256(),
            data_index_sha256=sha(encode(dim)),
            author_session='author_01',
            reviewer_session='codex_01',
            coordinator_signoff='coord_01',
            user_run_auth='user_01',
        )))
        env = dict(os.environ)
        env.update(
            REPO=str(REPO_ROOT.resolve()), DATA=str(cfg.data.resolve()), OUT=str(cfg.out.resolve()),
            RUN_ID=cfg.run_id, PROFILE='study', ARM=ARM, SCOPE='Mutagenicity', SHIFT='edge',
            DEVICE='cpu', APPROVAL_JSON=str(appr_path.resolve()),
            DEPS=os.environ.get('DEPS', sys.prefix),
            OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        )
        r = subprocess.run(
            [sys.executable, '-B', str(V20_ROOT / 'src' / 'v20_cli.py'), '__seal'],
            env=env, capture_output=True, text=True, check=False,
        )
        assert r.returncode == 0, f'__seal failed: {r.stdout}\n{r.stderr}'
        assert 'denials=6' in r.stdout and 'BLIND FREEZE' in r.stdout
        assert vp20.seal_file(cfg).is_file()
        assert json.loads(vp20.seal_file(cfg).read_bytes())['approval_id'] == appr_id


def test_first_source_prep_forbidden_set_has_no_enoent(monkeypatch, tmp_path):
    """Verify first prepare-source (s0) probes only existing paths (zero ENOENT) and emits 0600 shard + label-free receipt."""
    import stat as st_mod
    import v20_pipeline as vp20
    import config as vcfg
    import data as vd

    ds = 'Mutagenicity'
    unit = 'Mutagenicity_edge'
    fake_repo = tmp_path / 'repo'
    fake_data = tmp_path / 'data'
    fake_out = tmp_path / 'out'
    (fake_repo / 'data').mkdir(parents=True)
    (fake_data / ds).mkdir(parents=True)
    fake_out.mkdir()

    # Create synthetic split files & label file for 4 small graphs
    split_files = {}
    for s in range(4):
        sp = fake_repo / 'data' / f"{vcfg.PREFIX['edge']}_{ds}_{s}.npy"
        np.save(sp, np.array([2 * s, 2 * s + 1], dtype=np.int64))
        split_files[s] = sp
    lbl = fake_data / ds / f'{ds}_graph_labels.txt'
    lbl.write_text('0\n1\n0\n1\n0\n1\n0\n1\n', encoding='utf-8')

    cfg = RunConfig(
        repo=fake_repo, data=fake_data, out=fake_out, run_id='v20_s0_test',
        profile='study', scope='Mutagenicity', shift='edge', device='cpu', units=(unit,),
    )
    dim = {f'{unit}/{s}/{split_files[s].name}': sha(split_files[s].read_bytes()) for s in range(4)}
    vp20.data_index_file(cfg).parent.mkdir(parents=True, exist_ok=True)
    vp20.data_index_file(cfg).write_bytes(encode(dim))
    for i in range(4):
        gp = vp20.graphfile(cfg, unit, i)
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_bytes(encode([dict(gid=2 * i), dict(gid=2 * i + 1)]))
    sent = vp20.sentinel_file(cfg, unit)
    sent.parent.mkdir(parents=True, exist_ok=True)
    sent.write_bytes(b'sentinel\n')

    appr_path = tmp_path / 'ext_appr' / 'appr.json'
    appr_path.parent.mkdir(parents=True)
    appr_path.write_bytes(encode(dict(
        approval_id='appr_s0_01', run_id=cfg.run_id, primary_key=PRIMARY, arm=ARM, verdict='PASS',
        allowed_actions=['formal', 'score', 'verify'], dataset_shifts=[unit],
        code_sha256=code_sha256(), data_index_sha256=sha(encode(dim)),
        author_session='a1', reviewer_session='r1', coordinator_signoff='c1', user_run_auth='u1',
    )))
    monkeypatch.setenv('APPROVAL_JSON', str(appr_path))
    monkeypatch.setattr(vp20, 'require_v19_repo', lambda r: REPO_ROOT / 'experiments' / 'GraphCPF-v19')
    monkeypatch.setitem(vcfg.COUNTS, ds, 8)
    monkeypatch.setattr(vd, 'pinned', lambda p: open(p, 'rb'))

    seen_forb = []

    def fake_protect(c, out, allowed, forbidden, write=()):
        assert all(Path(p).exists() for p in forbidden), f'nonexistent forbidden path: {forbidden}'
        seen_forb.append(list(forbidden))
        return 1, len(forbidden)

    monkeypatch.setattr(vp20, 'protect_cpu', fake_protect)
    vp20.prepare_source_worker(cfg, unit, 0)
    vp20.prepare_source_worker(cfg, unit, 1)

    # s0 forbids g1,g2,g3 + sentinel (4 paths); s1 adds existing y0 + r0 (6 paths)
    assert len(seen_forb[0]) == 4
    assert len(seen_forb[1]) == 6
    assert vp20.labelfile(cfg, unit, 0) in seen_forb[1]
    assert vp20.receiptfile(cfg, unit, 0) in seen_forb[1]
    rec0 = json.loads(vp20.receiptfile(cfg, unit, 0).read_bytes())
    assert 'y' not in rec0 and rec0['count'] == 2
    if sys.platform == 'linux':
        assert st_mod.S_IMODE(vp20.labelfile(cfg, unit, 0).stat().st_mode) == 0o600


def test_full_synthetic_smoke(monkeypatch):
    """End-to-end CPU synthetic smoke matching original script: full 90 epochs, local frozen-model parity, M/TT vs SS/TT."""
    monkeypatch.setattr(operators, 'CANDIDATE_EPOCHS', (90,))
    n = 32
    seed = 3405
    models.deterministic(seed)
    source = to_structured(make_synthetic_raw(n, seed_offset=101, attr=True, typed=True))
    y = np.array([0, 0, 0, 1] * (n // 4))
    target = to_structured(make_synthetic_raw(13, seed_offset=101 + n, attr=False, typed=False))
    target[0].graph.nodes[0] = 42
    assert SourceEncoder.fit(source).transform(target[0]).nodes[0] == 0

    grid, cuts = grid20('study'), cuts20('study')

    with tempfile.TemporaryDirectory() as td:
        cache = Path(td) / 'src.npz'
        bundle = fit_source20(source, y, seed, 'cpu', grid, cuts, record_curves=True)
        put_np(cache, **bundle)

        frozen, _ = models.Frozen.fit(source, y, seed, 'cpu')
        for name in ('oof', 'beta'):
            np.testing.assert_array_equal(bundle[name], getattr(frozen, name))
        for k, fold in enumerate(frozen.folds):
            for name, x in fold.items():
                np.testing.assert_array_equal(x, bundle[f'{k}/base/{name}'])

        pred, details, ac = adapt20(get_np(cache), source, target, y, seed, 'cpu', grid, cuts, audit=True)
        again, _, _ = adapt20(get_np(cache), source, target, y, seed, 'cpu', grid, cuts, audit=False)
        np.testing.assert_array_equal(pred, again)

        keys = methods(grid, cuts)
        gap = float(np.max(np.abs(pred[keys.index(PRIMARY)] - pred[keys.index('d00_SS_TT_16')])))
        assert gap > 1e-8, 'M/TT and SS/TT produced identical logits'
        assert pred.shape == (8, len(target)) and np.isfinite(pred).all()
        assert '16' in ac['d00_M_TT']

        # Verify independent metric & ECE recomputation
        y_t = np.arange(len(target)) % 2
        vals = metrics20(pred, y_t, expected_rows=len(keys), verify=True)
        assert vals.shape == (len(keys), 6)
