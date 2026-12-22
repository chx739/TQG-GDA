"""Synthetic-only unit tests for GraphCPF V20 (operators, ablations, SOP §3.5 universality, ECE, approval)."""
import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

V20_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V20_ROOT.parents[1]
sys.path.insert(0, str(V20_ROOT / 'src'))

from v20_adapt import adapt20, fit20, fit_source20
from v20_approval import verify_approval
from v20_config import (
    PRIMARY,
    RunConfig,
    ablation_keys_at,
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
from v20_metrics import metrics20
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


def test_grid_and_ablations_completeness():
    for profile in ('quick', 'main', 'full'):
        g = grid20(profile)
        cuts = cuts20(profile)
        keys = methods(g, cuts)
        assert len(keys) == len(set(keys)), f'duplicate keys in {profile}'
        assert PRIMARY in keys
        for ab in ('a_lora', 'a_nogrp', 'a_static', 'a_ind', 'a_sign'):
            assert ab in g, f'missing mandatory §3.8 ablation {ab} in {profile}'
        for ak in ablation_keys_at(16):
            assert ak in keys, f'missing ablation key {ak} in {profile}'
        assert g['a_lora']['modes'] == ['SS']
        assert g['a_lora']['cfg']['variant'] == 'free_lora'
        assert g['a_lora']['cfg']['width'] == 11
    assert resolve_units('molecules', 'both') == (
        'Mutagenicity_edge', 'Mutagenicity_node', 'NCI1_edge', 'NCI1_node'
    )
    assert len(resolve_units('all', 'both')) == 6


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


def test_v19_bit_parity_and_curves_inert(monkeypatch):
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


def test_sop35_universality_third_domain_relabel_and_boundary(monkeypatch):
    """SOP §3.5: non-current-domain irrelevance, ID permutation equivariance, missing-attr invariance."""
    monkeypatch.setattr(models, 'EPOCHS', 3)
    s_raw = make_synthetic_raw(24, seed_offset=300, attr=True, typed=True)
    t_raw = make_synthetic_raw(12, seed_offset=400, attr=True, typed=True, isolated_last=True)
    y = np.arange(len(s_raw)) % 2

    g_small = {k: grid20('quick')[k] for k in ('d00', 'a_lora', 'a_nogrp', 'a_static', 'a_ind', 'a_sign')}
    cuts = [4]

    def run_pair(sr, tr):
        s_g = to_structured(sr)
        t_g = to_structured(tr)
        b = fit_source20(s_g, y, 3405, 'cpu', g_small, cuts, record_curves=True)
        z, det, ac = adapt20(b, s_g, t_g, y, 3405, 'cpu', g_small, cuts, audit=True)
        return b, z, det, ac

    # 1. Baseline run
    b0, z0, det0, ac0 = run_pair(s_raw, t_raw)

    # Verify free_lora exact parameter count (11 * (256 + 128) = 4,224 per layer) & unused-group clean stats
    assert det0[0]['a_lora'][0]['params_layer'] == 4224
    assert det0[0]['a_lora'][1]['params_layer'] == 4224
    assert det0[0]['a_lora'][0]['groups'] == 1
    assert det0[0]['a_lora'][0]['share'] == [sum(len(g.nodes) for g in t_raw)]
    assert 'd00_M_TT' in ac0 and 'a_lora_SS_SS' in ac0 and 'a_ind_M_TT' in ac0
    assert '1' in ac0['a_lora_SS_SS'] and '4' in ac0['a_lora_SS_SS']

    # 2. Genuine 3-domain split-chain irrelevance: mutate third domain U in a shared graph pool
    # and pass through vd.split -> structure -> fit_source20 -> adapt20; source vocab, bundle, and target logits must match bit-for-bit
    def run_three_domain_chain(extra_node_id):
        u_raw = make_synthetic_raw(10, seed_offset=500, attr=True, typed=True)
        u_raw[0].nodes[0] = extra_node_id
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
    np.testing.assert_array_equal(z_a, z_b)
    np.testing.assert_array_equal(z0, z_a)

    # Verify disabled-layer parameter accounting (d10 layers='2' -> layer 3 has 0 params)
    g_l2 = {'d10': grid20('main')['d10']}
    b_l2 = fit_source20(to_structured(s_raw), y, 3405, 'cpu', g_l2, cuts, record_curves=False)
    _, det_l2, _ = adapt20(b_l2, to_structured(s_raw), to_structured(t_raw), y, 3405, 'cpu', g_l2, cuts, audit=False)
    assert det_l2[0]['d10'][0]['active'] is True and det_l2[0]['d10'][0]['params_layer'] > 0
    assert det_l2[0]['d10'][1]['active'] is False and det_l2[0]['d10'][1]['params_layer'] == 0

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
            assert b_m['0/base/layers.0.0.weight'].shape == (128, 128)
            assert det_m[0]['a_lora'][0]['params_layer'] == 4224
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
        profile='quick',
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
        primary_key=PRIMARY,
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
    assert res['approval_id'] == 'appr_v20_test'

    # Negative checks: HOLD verdict, self-review, wrong code_sha256, inside OUT
    for bad_patch in (
        dict(verdict='HOLD'),
        dict(reviewer_session='author_01'),
        dict(code_sha256='0' * 64),
        dict(run_id='other_run'),
        dict(primary_key='wrong_key'),
        dict(allowed_actions=['formal']),
    ):
        bad = dict(valid, **bad_patch)
        appr_file.write_bytes(encode(bad))
        with pytest.raises(RuntimeError):
            verify_approval(cfg, 'all', approval_path=str(appr_file))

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
    import os
    import subprocess
    import v20_metrics as vm20
    import v20_pipeline as vp20
    from v20_config import SEEDS, digest as sha_file

    cfg = RunConfig(
        repo=REPO_ROOT,
        data=tmp_path / 'datasets',
        out=tmp_path / 'out',
        run_id='v20_rec_test',
        profile='quick',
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
                win=8, loss=4, seed_wins=4, stable=1, beats_controls=1, worst_delta=-0.5,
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
            primary_key=PRIMARY,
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
            RUN_ID=cfg.run_id, PROFILE='quick', SCOPE='Mutagenicity', SHIFT='edge',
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
        profile='quick', scope='Mutagenicity', shift='edge', device='cpu', units=(unit,),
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
        approval_id='appr_s0_01', run_id=cfg.run_id, primary_key=PRIMARY, verdict='PASS',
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


def test_full_synthetic_smoke():
    """End-to-end CPU synthetic smoke matching original script: full 90 epochs, V19 parity, M/TT vs SS/TT."""
    n = 32
    seed = 3405
    models.deterministic(seed)
    source = to_structured(make_synthetic_raw(n, seed_offset=101, attr=True, typed=True))
    y = np.arange(n) % 2
    target = to_structured(make_synthetic_raw(13, seed_offset=101 + n, attr=False, typed=False))
    target[0].graph.nodes[0] = 42
    assert SourceEncoder.fit(source).transform(target[0]).nodes[0] == 0

    g_base = grid20('quick')
    grid = {k: g_base[k] for k in ('d00', 'a_lora', 'a_nogrp', 'a_static', 'a_ind', 'a_sign', 'd02')}
    cuts = [4, 16]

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
        # Verify target-matrix ablations differ from primary on synthetic data
        gap_sign = float(np.max(np.abs(pred[keys.index(PRIMARY)] - pred[keys.index('a_sign_M_TT_16')])))
        assert gap_sign > 1e-8, 'a_sign ablation did not change logits'
        assert 'd00_M_TT' in ac and '16' in ac['d00_M_TT']
        assert 'a_lora_SS_SS' in ac and '16' in ac['a_lora_SS_SS']

        # Verify independent metric & ECE recomputation
        y_t = np.arange(len(target)) % 2
        vals = metrics20(pred, y_t, expected_rows=len(keys), verify=True)
        assert vals.shape == (len(keys), 6)
