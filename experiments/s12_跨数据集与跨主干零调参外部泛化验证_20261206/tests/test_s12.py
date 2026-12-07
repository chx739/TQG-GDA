"""Unit and synthetic end-to-end tests for S12 zero-tuning cross-dataset & cross-backbone suite."""
from __future__ import annotations

import copy
import gzip
from io import BytesIO
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace
from zipfile import Path as ZipPath, ZipFile

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'scripts'))

import s12_io
import s12_datasets
import s12_engine
import s11b_v2_query
from s11b_v2_update import ActiveFits, Margins, dfr, fold_out
from s12_datasets import _load_ogb_csv_pack, _load_s6_graph_pack, _load_tu_graph_pack
from s12_datasets import _read_raw_label_subset
from s12_engine import NpzActiveOracle, build_committees, plan_unit_queries, prepare_unit, run_blind_unit
from s12_io import TORCH_PYTHON, digest_file, load_json, query_tag, save_json, save_npz, units, verify_upstream_pins
from s12_seal import _raw_h_label, _same_size_auc, blind_seal, score_all, verify_independent
from s12_stage_a import run_stage_a
from s12_wl import prepare_all_wl


def _make_synthetic_experiment(tmp_path: Path, *, is_ogb: bool):
    """Build a self-contained synthetic mini-experiment (up + down, GCN/GIN/GINE) without touching real labels."""
    plan = load_json(EXP / 'configs/plan.json')
    mini = copy.deepcopy(plan)
    dataset = 'molhiv' if is_ogb else 'SYN'
    mini['datasets'] = {
        dataset: {
            'kind': 'ogb' if is_ogb else 'tu',
            'directions': ['up', 'down'],
            'backbones': ['gcn', 'gin', 'gine'],
            'seeds': [3405],
            'epochs': 2,
            'batch_size': 16,
        }
    }
    mini['budgets'] = [6, 10]
    mini['query_seeds'] = [0, 1]
    mini['div_seeds'] = [1]
    mini['div_seed_budget'] = 10
    mini['bootstrap'] = 20
    mini['bootstrap_budget'] = 10
    mini['gnn']['width'] = 24
    mini['gnn']['max_batch_nodes'] = 42
    mini['div']['pca'] = 16
    mini['p2']['budget'] = 10
    mini['p2']['new_datasets'] = [dataset]

    # Freeze the synthetic plan and a copy of the experiment scripts.
    exp_dir = tmp_path / 'exp'
    (exp_dir / 'configs').mkdir(parents=True)
    plan_path = save_json(exp_dir / 'configs/plan.json', mini)
    shutil.copytree(EXP / 'scripts', exp_dir / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    io_copy = exp_dir / 'scripts/s12_io.py'
    io_copy.write_text(
        io_copy.read_text(encoding='utf-8').replace(
            f"REGISTERED_PLAN_SHA256 = '{s12_io.REGISTERED_PLAN_SHA256}'",
            f"REGISTERED_PLAN_SHA256 = '{digest_file(plan_path)}'",
        ),
        encoding='utf-8',
    )
    assets_dir = exp_dir / 'results/assets'
    (assets_dir / 'graphs').mkdir(parents=True)
    (assets_dir / 'splits').mkdir(parents=True)
    (assets_dir / 'labels').mkdir(parents=True)
    (assets_dir / 'units').mkdir(parents=True)

    rng = np.random.default_rng(12345)
    # 120 synthetic graphs: 60 small (5..8 nodes, including one 0-edge isolated graph!) + 60 large (14..20 nodes)
    n_graphs = 120
    x_list, src_list, dst_list, ea_list = [], [], [], []
    node_ptr = [0]
    edge_ptr = [0]
    sizes = []
    y_all = np.zeros(n_graphs, dtype=np.int64)
    for g in range(n_graphs):
        n = int(rng.integers(5, 9)) if g < 60 else int(rng.integers(14, 21))
        label = int(g % 2)
        y_all[g] = label
        # Signal encoded in node types
        if label == 1:
            nl = rng.choice([1, 2, 3], size=n, p=[0.6, 0.25, 0.15])
        else:
            nl = rng.choice([1, 2, 3], size=n, p=[0.15, 0.25, 0.6])
        if is_ogb:
            atoms = rng.integers(0, [5, 12, 12, 10, 6, 6, 2, 2], size=(n, 8))
            x_list.append(np.column_stack((nl, atoms)))
        else:
            x_list.append(nl[:, None])
        sizes.append(n)
        node_ptr.append(node_ptr[-1] + n)
        if g == 0:
            # Isolated graph with 0 edges to verify GCN/GIN/GINE empty-edge robustness
            edge_ptr.append(edge_ptr[-1])
        else:
            us = np.arange(n - 1, dtype=np.int64)
            vs = np.arange(1, n, dtype=np.int64)
            src = np.r_[us, vs]
            dst = np.r_[vs, us]
            src_list.append(src)
            dst_list.append(dst)
            if is_ogb:
                bond_types = rng.integers(0, [5, 6, 2], size=(len(us), 3))
                ea_list.append(np.vstack((bond_types, bond_types)))
            else:
                ea_list.append(np.zeros((len(src), 1), dtype=np.int64))
            edge_ptr.append(edge_ptr[-1] + len(src))

    g_path = save_npz(
        assets_dir / f'graphs/{dataset}.npz',
        dict(
            x=np.concatenate(x_list, axis=0).astype(np.int64),
            edge_index=np.vstack([np.concatenate(src_list), np.concatenate(dst_list)]).astype(np.int64),
            edge_attr=np.concatenate(ea_list, axis=0).astype(np.int64),
            node_ptr=np.asarray(node_ptr, dtype=np.int64),
            edge_ptr=np.asarray(edge_ptr, dtype=np.int64),
            sizes=np.asarray(sizes, dtype=np.int64),
            is_ogb=np.asarray(is_ogb),
        ),
    )

    splits_rec = {}
    labels_rec = {}
    global_h = np.r_[np.arange(105, 120), np.arange(15, 30)]
    for direction, (s_pool, t_pool) in (
        ('up', (np.arange(30, 90), np.arange(90, 120))),
        ('down', (np.arange(30, 90), np.arange(0, 30))),
    ):
        tr_ids = s_pool[:42]
        va_ids = s_pool[42:51]
        ca_ids = s_pool[51:60]
        a_ids = t_pool[:15]
        h_ids = t_pool[15:]
        sk = f'{dataset}_{direction}'
        sp = save_json(
            assets_dir / f'splits/{sk}.json',
            dict(
                dataset=dataset,
                direction=direction,
                protocol_scope=f'{dataset}/{direction}',
                n_graphs=n_graphs,
                train_ids=tr_ids.tolist(),
                val_ids=va_ids.tolist(),
                cal_ids=ca_ids.tolist(),
                a_ids=a_ids.tolist(),
                h_ids=h_ids.tolist(),
                veto_h_ids=global_h.tolist(),
                global_h_ids=global_h.tolist(),
                positive_label=1,
                train_y=y_all[tr_ids].tolist(),
                val_y=y_all[va_ids].tolist(),
                cal_y=y_all[ca_ids].tolist(),
                median_size_s=float(np.median(np.asarray(sizes)[tr_ids])),
                median_size_a=float(np.median(np.asarray(sizes)[a_ids])),
                median_size_h=float(np.median(np.asarray(sizes)[h_ids])),
            ),
        )
        la = save_npz(assets_dir / f'labels/{sk}_A.npz', dict(ids=a_ids, y=y_all[a_ids]), mode=0o600)
        h_y = np.zeros(len(h_ids), dtype=np.int64) if is_ogb and direction == 'up' else y_all[h_ids]
        lh = save_npz(assets_dir / f'labels/{sk}_H.npz', dict(ids=h_ids, y=h_y), mode=0o600)
        splits_rec[sk] = dict(path=sp.relative_to(assets_dir).as_posix(), sha256=digest_file(sp))
        labels_rec[f'{sk}_A'] = dict(path=la.relative_to(assets_dir).as_posix(), sha256=digest_file(la))
        labels_rec[f'{sk}_H'] = dict(path=lh.relative_to(assets_dir).as_posix(), sha256=digest_file(lh))

    # Run real PyG GCN/GIN/GINE + TENT training on CPU in bfn4jet subprocess
    input_manifest = save_json(assets_dir / 'dataset_manifest.json', dict(
        datasets={dataset: dict(path=g_path.relative_to(assets_dir).as_posix(), sha256=digest_file(g_path))},
        splits=splits_rec,
    ))
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    subprocess.run(
        [
            str(TORCH_PYTHON), '-B', str(exp_dir / 'scripts/s12_gnn.py'),
            '--plan', str(exp_dir / 'configs/plan.json'),
            '--assets-dir', str(assets_dir),
            '--dataset-manifest', str(input_manifest),
            '--dataset-manifest-sha256', digest_file(input_manifest),
            '--device', 'cpu',
        ],
        env=env,
        check=True,
    )
    wl_rec = prepare_all_wl(mini, assets_dir, dict(
        datasets={dataset: dict(path='graphs/' + dataset + '.npz', sha256=digest_file(g_path))},
        splits=splits_rec,
    ))

    unit_rec = {}
    for u in units(mini):
        p = assets_dir / f'units/{u.name}_gnn.npz'
        unit_rec[u.name] = dict(path=p.relative_to(assets_dir).as_posix(), sha256=digest_file(p))

    sa = dict(
        datasets={dataset: dict(path=g_path.relative_to(assets_dir).as_posix(), sha256=digest_file(g_path))},
        dataset_manifest=dict(path='dataset_manifest.json', sha256=digest_file(input_manifest)),
        splits=splits_rec,
        labels=labels_rec,
        wl=wl_rec,
        units=unit_rec,
    )
    save_json(assets_dir / 'stage_a_manifest.json', sa)
    return mini, sa, exp_dir


def test_upstream_frozen_pins():
    plan = load_json(EXP / 'configs/plan.json')
    pins = verify_upstream_pins(plan)
    assert len(pins) == len(s12_io.UPSTREAM_PIN_PATHS)
    assert len(units(plan)) == 60


def test_tampered_upstream_pin_fails(tmp_path, monkeypatch):
    plan = load_json(EXP / 'configs/plan.json')
    for rel in plan['pinned_upstream_scripts']:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s12_io.ROOT / rel, dest)
    monkeypatch.setattr(s12_io, 'ROOT', tmp_path)
    assert len(verify_upstream_pins(plan)) == len(s12_io.UPSTREAM_PIN_PATHS)
    for rel in plan['pinned_upstream_scripts']:
        path = tmp_path / rel
        original = path.read_bytes()
        try:
            path.write_bytes(original + b'\n# tampered\n')
            with pytest.raises(PermissionError, match='SHA-256 mismatch'):
                verify_upstream_pins(plan)
        finally:
            path.write_bytes(original)
    plan['pinned_upstream_scripts'].pop(rel)
    with pytest.raises(PermissionError, match='roster of frozen'):
        verify_upstream_pins(plan)


@pytest.fixture(scope='module', params=[False, True], ids=['TU', 'OGB'])
def synthetic_experiment(request, tmp_path_factory):
    return _make_synthetic_experiment(tmp_path_factory.mktemp('synthetic'), is_ogb=request.param)


def test_end_to_end_synthetic_all_backbones_and_oracle_veto(synthetic_experiment, tmp_path, monkeypatch):
    mini, sa, exp_dir = synthetic_experiment
    all_u = list(units(mini))
    assert len(all_u) == 6  # 2 directions x 3 backbones

    load_npz = np.load
    read_pinned = s12_engine.read_pinned

    def no_h_label_load(path, *args, **kwargs):
        assert not str(path).endswith(('_H.npz', '_A.npz')), f'A/H label decoded in the blind parent: {path}'
        return load_npz(path, *args, **kwargs)

    def no_blind_h_payload(path, expected):
        assert not str(path).endswith('_H.npz'), f'H label read by blind engine: {path}'
        return read_pinned(path, expected)

    with monkeypatch.context() as guard:
        guard.setattr(np, 'load', no_h_label_load)
        guard.setattr(s12_engine, 'read_pinned', no_blind_h_payload)
        for u in all_u:
            rec = run_blind_unit(u, mini, sa, exp_dir)
            assert rec['transactions'] == len(s12_io.cohorts(mini))
            receipt_path = exp_dir / f'results/receipts/{u.name}.jsonl'
            assert stat.S_IMODE(receipt_path.stat().st_mode) == 0o600
            meta = load_json(exp_dir / f'results/blind/{u.name}.json')
            assert meta['up_scale'] is (u.direction == 'up')
            with np.load(rec['npz']) as pred:
                assert np.isfinite(pred['logit']).all()
                assert (pred['Q5'].size > 0) if u.dataset == 'molhiv' else (pred['Q5'].size == 0)
        u0 = all_u[0]
        first_receipt = exp_dir / f'results/receipts/{u0.name}.jsonl'
        previous = first_receipt.read_bytes()
        run_blind_unit(u0, mini, sa, exp_dir)
        assert first_receipt.read_bytes() == previous

        # BLIND FREEZE may authenticate H label bytes but may not decode their contents.
        _, blind_sha = blind_seal(mini, exp_dir)
        with pytest.raises(PermissionError, match='immutable after BLIND FREEZE'):
            run_blind_unit(u0, mini, sa, exp_dir)
        with pytest.raises(PermissionError, match='immutable after BLIND FREEZE'):
            run_stage_a(mini, exp_dir)
        with pytest.raises(FileExistsError):
            blind_seal(mini, exp_dir)
        # An invalid prediction slot matrix must fail the seal before any H scoring path.
        corrupt_path = exp_dir / f'results/blind/{all_u[-1].name}.npz'
        original_npz = corrupt_path.read_bytes()
        with np.load(corrupt_path, allow_pickle=False) as packed:
            corrupt = {k: packed[k] for k in packed.files}
        corrupt['score'] = corrupt['score'][:-1]
        with corrupt_path.open('wb') as target:
            np.savez(target, **corrupt)
        try:
            with pytest.raises(PermissionError, match='Invalid blind prediction matrix'):
                blind_seal(mini, exp_dir)
        finally:
            corrupt_path.write_bytes(original_npz)

    # Physical oracle veto tests on H IDs, S IDs, duplicate IDs, and budget overflow
    data0 = prepare_unit(u0, mini, sa, exp_dir / 'results/assets')
    bad_manifest = copy.deepcopy(sa)
    bad_manifest['labels'][f'{u0.split_key}_A'] = sa['labels'][f'{u0.split_key}_H']
    with pytest.raises(PermissionError, match='Unexpected A-only label path'):
        NpzActiveOracle(
            u0, data0, bad_manifest, exp_dir / 'results/assets', tmp_path / 'bad_receipts', [], {},
        )
    oracle = NpzActiveOracle(
        u0, data0, sa, exp_dir / 'results/assets', tmp_path / 'veto_receipts',
        [dict(key='c1', budget=3)], {'c1': np.asarray([0, 1, 2])},
    )
    for gid in data0.heldout_ids:
        with pytest.raises(PermissionError, match='VETO'):
            oracle.query('c1', [gid])
    for gid in data0.source_ids:
        with pytest.raises(PermissionError, match='VETO'):
            oracle.query('c1', [gid])
    with pytest.raises(PermissionError, match='Invalid graph ID'):
        oracle.query('c1', [float(data0.a.ids[0])])
    with pytest.raises(PermissionError):
        oracle.query('c1', [int(data0.a.ids[0]), int(data0.a.ids[0])])
    with pytest.raises(PermissionError):
        oracle.query('c1', [int(data0.a.ids[3]), int(data0.a.ids[4]), int(data0.a.ids[5])])  # unregistered IDs
    ans = oracle.query('c1', data0.a.ids[:3].tolist())
    assert len(ans) == 3
    oracle.finish()
    assert oracle.transactions == 1
    assert len((tmp_path / 'veto_receipts' / f'{u0.name}.jsonl').read_text().splitlines()) == 2

    # Dual-stage blind seal -> score -> independent verify
    with pytest.raises(PermissionError, match='external BLIND FREEZE'):
        score_all(mini, exp_dir, jobs=1)
    with pytest.raises(PermissionError, match='SHA-256 mismatch'):
        score_all(mini, exp_dir, jobs=1, expected_blind_sha='0' * 64)
    agg, b_sha, _ = score_all(mini, exp_dir, jobs=2, expected_blind_sha=blind_sha)
    assert b_sha == blind_sha
    assert agg['n_units'] == 6
    ci = agg['summary']['new_3_datasets']['synchronized_graph_bootstrap']
    assert any(key.startswith('single__K6__vs__') for key in ci)
    assert any(key.startswith('wl__K10__vs__') for key in ci)
    assert ci['single__K10__vs__gnn_raw']['scopes']
    ver = verify_independent(mini, exp_dir, blind_sha256=blind_sha, jobs=2)
    assert ver['rescored'] is True
    assert ver['units'] == 6
    first_receipt.chmod(0o644)
    try:
        with pytest.raises(PermissionError, match='active receipt permissions'):
            verify_independent(mini, exp_dir, blind_sha256=blind_sha, jobs=1)
    finally:
        first_receipt.chmod(0o600)
    if u0.dataset == 'molhiv':
        assert np.isnan(agg['units'][u0.name]['metrics']['gnn_raw__K0__R0__single']['auc'])

    wrong_plan = copy.deepcopy(mini)
    wrong_plan['bootstrap'] += 1
    with pytest.raises(PermissionError, match='Run plan differs'):
        verify_independent(wrong_plan, exp_dir, blind_sha256=blind_sha, jobs=1)

    for changed in (
        exp_dir / f'results/blind/{u0.name}.npz',
        exp_dir / 'results/assets' / sa['units'][u0.name]['path'],
        exp_dir / 'results/assets' / sa['labels'][f'{u0.split_key}_H']['path'],
        exp_dir / 'scripts/s12_engine.py',
        exp_dir / 'REPORT.md',
        exp_dir / 'results_aggregate.json',
        exp_dir / 'diagnostic_manifest.json',
    ):
        raw = changed.read_bytes()
        tampered = raw + b' '
        changed.write_bytes(tampered)
        try:
            with pytest.raises(PermissionError):
                verify_independent(mini, exp_dir, blind_sha256=blind_sha, jobs=1)
            assert changed.read_bytes() == tampered
        finally:
            changed.write_bytes(raw)


@pytest.mark.parametrize('fraction', [0.25, 0.75])
def test_simatta_matches_frozen_query_planner(monkeypatch, fraction):
    plan = load_json(EXP / 'configs/plan.json')
    plan.update(budgets=[2, 5], query_seeds=[0, 1], div_seeds=[])
    plan['query']['high_entropy_fraction'] = fraction
    rng = np.random.default_rng(19)
    ids = rng.permutation(np.arange(50, 63))
    data = SimpleNamespace(
        a=SimpleNamespace(ids=ids),
        u=SimpleNamespace(name='synthetic-unit'),
        gnn_a=np.tile([0., 0.25, -0.25, 1., -1.], 3)[:len(ids)],
        x_a=rng.normal(size=(len(ids), 9)).astype(np.float32),
        x_a_pca=rng.normal(size=(len(ids), 3)),
    )
    data.anchor = SimpleNamespace(a=SimpleNamespace(gine=data.gnn_a))
    hyp = dict(prob_a=rng.uniform(size=(len(ids), 3)), weights=np.full(3, 1 / 3))
    aux = dict(
        no_divdis=hyp,
        no_dir_anchor=hyp,
        v1=dict(rank_a=rng.uniform(size=(len(ids), 3))),
    )
    simatta = [('simatta_style', k, seed) for k in plan['budgets'] for seed in plan['query_seeds']]
    monkeypatch.setattr(s11b_v2_query, 'cohorts', lambda _: simatta)
    grant = SimpleNamespace(allowed=set(ids))
    expected, _ = s11b_v2_query.plan_queries(data, {0: hyp}, aux, grant, plan)
    actual = plan_unit_queries(data, {0: hyp}, plan)
    for strategy, k, seed in simatta:
        selected = actual[query_tag('simatta', k, seed)]
        np.testing.assert_array_equal(selected, expected[query_tag(strategy, k, seed)])
        assert len(set(selected)) == k


@pytest.mark.parametrize('n_min,cap', [(0, 0.), (1, 0.25), (2, 1.)])
def test_minority_guardrails(synthetic_experiment, n_min, cap):
    plan, sa, exp_dir = synthetic_experiment
    u = units(plan)[0]
    data = prepare_unit(u, plan, sa, exp_dir / 'results/assets')
    committees, _ = build_committees(data, plan)
    cfg = plan['updates']
    fits = ActiveFits(data, cfg, clip=plan['logit_clip'])
    ix = np.arange(6)
    y = np.r_[np.ones(n_min, dtype=int), np.zeros(len(ix) - n_min, dtype=int)]
    folds = fold_out(y, np.random.default_rng(80))
    dir_res = fits.dir_anchored(ix, y, folds)
    rw_res = fits.reweight(ix, y, folds)
    _, dir_diag, dir_oof = dir_res
    _, rw_diag, rw_oof = rw_res
    pred, uni_diag = fits.unified(committees[0], ix, y, dir_res, rw_res)
    assert np.isfinite(pred.h).all()
    assert dir_diag['n_min'] == rw_diag['n_min'] == uni_diag['n_min'] == n_min
    assert dir_diag['max_mu'] == cap
    assert 0 <= dir_diag['mu'] <= cap
    assert set(map(float, dir_diag['cv'])) == {m for m in cfg['mu'] if 0 < m <= cap}
    assert uni_diag['oof_reverted'] is (n_min < 2)
    if n_min == 0:
        raw = Margins.logits(data.gnn_a, data.gnn_h)
        result, diag = dfr(data, ix, y, cfg['dfr_rho'], raw)
        assert result is raw and diag['fallback']
        np.testing.assert_array_equal(dir_res[0].h, fits.an.base_h)
        assert dir_diag['fallback'] and uni_diag['bias'] == 0
    if n_min < 2:
        assert rw_diag['beta'] == 0. and rw_diag['fallback']
        np.testing.assert_array_equal(dir_oof, np.clip(fits.an.base_a[ix], -fits.clip, fits.clip))
        np.testing.assert_array_equal(rw_oof, np.clip(fits.rw.base_a[ix], -fits.clip, fits.clip))
    else:
        assert set(map(float, rw_diag['cv'])) == {b for b in cfg['beta'] if b > 0}
        assert rw_diag['kl'] <= cfg['kl']


@pytest.mark.parametrize('name,edges,packed', [
    ('NCI1', '', [0, 0, 0]),
    ('DD', '1,3\n3,1\n1,1\n', [0, 2, 2]),
])
def test_tu_structure_only_archive(tmp_path, name, edges, packed):
    path = tmp_path / f'{name}.zip'
    with ZipFile(path, 'w') as z:
        for suffix, rows in (('graph_indicator', '1\n2\n1\n'), ('node_labels', '5\n3\n7\n'), ('A', edges)):
            z.writestr(f'{name}/{name}_{suffix}.txt', rows)
    with ZipFile(path) as z:
        graphs = _load_tu_graph_pack(name, ZipPath(z, f'{name}/'))
    assert graphs['x'][:, 0].tolist() == [5, 7, 3]
    assert graphs['sizes'].tolist() == [2, 1]
    assert graphs['edge_ptr'].tolist() == packed
    assert graphs['edge_index'].shape == (2, packed[-1])


@pytest.mark.parametrize('edges', ['0,1\n', '1,2\n'])
def test_tu_structure_rejects_out_of_roster_or_cross_graph_edges(tmp_path, edges):
    for suffix, rows in (('graph_indicator', '1\n2\n'), ('node_labels', '1\n2\n'), ('A', edges)):
        (tmp_path / f'SYN_{suffix}.txt').write_text(rows)
    with pytest.raises(ValueError, match='edge'):
        _load_tu_graph_pack('SYN', tmp_path)


def _ogb_archive(path, counts, edges, features):
    with ZipFile(path, 'w') as z:
        for member, contents in dict(
            num_node_list='1\n2\n2\n',
            num_edge_list=counts,
            node_feat='118,4,11,11,9,5,5,1,1\n' * 5,
            edge=edges,
            edge_feat=features,
        ).items():
            z.writestr(f'bbbp/raw/{member.replace("_", "-")}.csv.gz', gzip.compress(contents.encode('ascii')))
    return path


@pytest.mark.parametrize('has_edges', [False, True], ids=['empty', 'mixed-direction'])
def test_ogb_and_s6_structure_only(tmp_path, has_edges):
    path = _ogb_archive(
        tmp_path / 'bbbp.zip',
        '0\n1\n2\n' if has_edges else '0\n0\n0\n',
        '0,1\n0,1\n1,0\n' if has_edges else '',
        '4,5,1\n0,0,0\n0,0,0\n' if has_edges else '',
    )
    with ZipFile(path) as z:
        graphs = _load_ogb_csv_pack(ZipPath(z, 'bbbp/raw/'))
    assert graphs['x'].shape == (5, 9)
    assert graphs['sizes'].tolist() == [1, 2, 2]
    assert graphs['edge_ptr'].tolist() == ([0, 0, 2, 4] if has_edges else [0, 0, 0, 0])
    assert graphs['edge_attr'].shape == (4 if has_edges else 0, 3)
    if has_edges:
        assert graphs['edge_index'].tolist() == [[0, 1, 0, 1], [1, 0, 1, 0]]
        assert graphs['edge_attr'][:2].tolist() == [[4, 5, 1], [4, 5, 1]]
    s6 = save_npz(tmp_path / 'graphs.npz', {k: a for k, a in graphs.items() if k not in ('sizes', 'is_ogb')})
    from_s6 = _load_s6_graph_pack(s6)
    for key in graphs:
        np.testing.assert_array_equal(from_s6[key], graphs[key])


def test_ogb_structure_rejects_invalid_local_index(tmp_path):
    path = _ogb_archive(tmp_path / 'bbbp.zip', '0\n1\n0\n', '0,2\n', '4,5,1\n')
    with ZipFile(path) as z, pytest.raises(ValueError, match='graph-local bond endpoint'):
        _load_ogb_csv_pack(ZipPath(z, 'bbbp/raw/'))


def test_s6_preparation_uses_frozen_roles_and_global_h_veto(tmp_path, monkeypatch):
    s6 = tmp_path / 's6'
    graphs = save_npz(s6 / 'graphs.npz', dict(
        x=np.zeros((8, 9), dtype=np.int64), edge_index=np.empty((2, 0), dtype=np.int64),
        edge_attr=np.empty((0, 3), dtype=np.int64), node_ptr=np.arange(9), edge_ptr=np.zeros(9, dtype=np.int64),
    ))
    roles = save_json(s6 / 'roles.json', dict(train=[0, 1], val=[2, 3], H3_A=[4], H3_H=[5], H0_H=[6, 7]))
    source = save_json(s6 / 'source_labels.json', {'0': 0, '1': 1, '2': 0, '3': 1})
    raw = tmp_path / 'datasets/ogbg-molhiv/hiv/raw/graph-label.csv.gz'
    raw.parent.mkdir(parents=True)
    # The requested A row (ID 4) is valid; opaque H/S-test rows are never parsed in Stage A.
    raw.write_bytes(gzip.compress(b'graph_label\n0\n1\n0\n1\n1\nnot_a_label\nnot_a_label\n0\n'))
    monkeypatch.setattr(s12_datasets, 'S6_DATA', s6)
    monkeypatch.setattr(s12_datasets, 'DATASETS_DIR', tmp_path / 'datasets')
    plan = dict(
        datasets={'molhiv': dict(kind='s6_molhiv', directions=['up'])},
        dataset_pins={
            's6_graphs.npz': digest_file(graphs), 's6_roles.json': digest_file(roles),
            's6_source_labels.json': digest_file(source), 'molhiv_raw_label': digest_file(raw),
        },
    )
    assets = tmp_path / 'assets'
    manifest = s12_datasets.prepare_all_datasets(plan, assets)
    assert set(manifest['labels']) == {'molhiv_up_A'}
    assert not (assets / 'labels/molhiv_up_H.npz').exists()
    split = load_json(assets / manifest['splits']['molhiv_up']['path'])
    assert split['val_ids'] == split['cal_ids'] == [2, 3]
    assert split['a_ids'] == [4] and split['h_ids'] == [5]
    assert split['veto_h_ids'] == [6, 7, 5]
    assert 'a_y' not in split and 'h_y' not in split
    path = assets / manifest['labels']['molhiv_up_A']['path']
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with np.load(path) as archive:
        assert archive['ids'].tolist() == [4]


def test_headerless_s6_label_rows_keep_zero_based_graph_ids_and_skip_unselected(tmp_path):
    raw = tmp_path / 'labels.csv.gz'
    raw.write_bytes(gzip.compress(b'0\n1\n0\n1\n1\nnot-a-label\n'))
    assert _read_raw_label_subset('ogb', raw, np.asarray([4]), 6).tolist() == [1]
    with pytest.raises(ValueError, match='Invalid OGB label row 5'):
        _read_raw_label_subset('ogb', raw, np.asarray([5]), 6)
    carrier = gzip.compress(b'graph_label\n0\n1\n0\n1\n1\n0\n')
    assert _read_raw_label_subset('ogb', carrier, np.asarray([4]), 6).tolist() == [1]
    tu_zip = BytesIO()
    with ZipFile(tu_zip, 'w') as archive:
        archive.writestr('SYN/SYN_graph_labels.txt', '-1\n1\n-1\n1\n1\n-1\n')
    assert _read_raw_label_subset('tu', (tu_zip.getvalue(), 'SYN/SYN_graph_labels.txt'),
                                  np.asarray([4]), 6).tolist() == [1]
    ogb_zip = BytesIO()
    with ZipFile(ogb_zip, 'w') as archive:
        archive.writestr('bbbp/raw/graph-label.csv.gz', carrier)
    assert _read_raw_label_subset('ogb_zip', (ogb_zip.getvalue(), 'bbbp/raw/graph-label.csv.gz'),
                                  np.asarray([4]), 6).tolist() == [1]


def test_tu_one_two_binary_labels_and_h_validation(tmp_path, monkeypatch):
    import s12_seal

    def _write_tu_zip(zip_path: Path, labels: list[int]):
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        sizes = [2] * 6 + [4] * 12 + [6] * 6
        ind_rows, nl_rows, edge_rows = [], [], []
        nid = 1
        for gid, sz in enumerate(sizes, 1):
            for k in range(sz):
                ind_rows.append(f'{gid}\n')
                nl_rows.append(f'{k % 2}\n')
            for k in range(sz - 1):
                u, v = nid + k, nid + k + 1
                edge_rows.append(f'{u},{v}\n{v},{u}\n')
            nid += sz
        with ZipFile(zip_path, 'w') as z:
            z.writestr('DD/DD_graph_indicator.txt', ''.join(ind_rows))
            z.writestr('DD/DD_node_labels.txt', ''.join(nl_rows))
            z.writestr('DD/DD_A.txt', ''.join(edge_rows))
            z.writestr('DD/DD_graph_labels.txt', ''.join(f'{y}\n' for y in labels))
        return zip_path

    ds_dir = tmp_path / 'datasets'
    data_dir = tmp_path / 'data'
    data_dir.mkdir(parents=True)
    labels = [1 if i % 2 == 0 else 2 for i in range(24)]
    zpath = _write_tu_zip(ds_dir / 'DD/DD.zip', labels)
    dataset_pins = {'DD.zip': digest_file(zpath)}
    for d in range(4):
        dom_path = data_dir / f'node_DD_{d}.npy'
        np.save(dom_path, np.arange(d * 6, (d + 1) * 6, dtype=np.int64))
        dataset_pins[f'node_DD_{d}.npy'] = digest_file(dom_path)
    monkeypatch.setattr(s12_datasets, 'DATASETS_DIR', ds_dir)
    monkeypatch.setattr(s12_datasets, 'DATA_DIR', data_dir)
    monkeypatch.setattr(s12_seal, 'DATASETS_DIR', ds_dir)
    plan = dict(
        salt='tu-12-test',
        datasets={'DD': dict(kind='tu', directions=['up'])},
        dataset_pins=dataset_pins,
    )
    assets = tmp_path / 'assets'
    manifest = s12_datasets.prepare_all_datasets(plan, assets)
    split = load_json(assets / manifest['splits']['DD_up']['path'])
    assert split['label_classes'] == [1, 2]
    assert split['positive_label'] == 2
    with np.load(assets / manifest['labels']['DD_up_A']['path']) as arch:
        expected_a = [1 if labels[i] == 2 else 0 for i in split['a_ids']]
        assert arch['y'].tolist() == expected_a
    h_ids = np.asarray(split['h_ids'], dtype=np.int64)
    h_y = _raw_h_label(plan, SimpleNamespace(dataset='DD', name='DD-up-gcn-3405'), h_ids, split)
    assert h_y.tolist() == [1 if labels[i] == 2 else 0 for i in h_ids]

    bad_h_labels = list(labels)
    bad_h_labels[int(h_ids[0])] = 3
    _write_tu_zip(zpath, bad_h_labels)
    plan['dataset_pins']['DD.zip'] = digest_file(zpath)
    with pytest.raises(PermissionError, match='H label classes exceed'):
        _raw_h_label(plan, SimpleNamespace(dataset='DD', name='DD-up-gcn-3405'), h_ids, split)

    bad_src_labels = [1 if i % 2 == 0 else 3 for i in range(24)]
    _write_tu_zip(zpath, bad_src_labels)
    plan['dataset_pins']['DD.zip'] = digest_file(zpath)
    with pytest.raises(ValueError, match='source labels must contain both binary classes'):
        s12_datasets.prepare_all_datasets(plan, tmp_path / 'assets_bad')


def test_same_size_auc_excludes_pairs_with_different_sizes():
    y = np.array([0, 0, 1, 1])
    score = np.arange(4)
    assert np.isnan(_same_size_auc(y, score, np.array([2, 2, 3, 3]), np.arange(4)))
    assert _same_size_auc(y, score, np.array([2, 3, 2, 3]), np.arange(4)) == 1.


def test_tent_only_layernorm_updates_and_h_is_inductive(tmp_path):
    code = """
import numpy as np
import torch
from torch import nn
from unittest.mock import patch
import s12_gnn

torch.set_num_threads(1)
torch.manual_seed(45)
device = torch.device('cpu')
model = s12_gnn.GraphBackbone('gine', 8, 2, True, 1)
model.train()
initial = {name: value.clone() for name, value in model.state_dict().items()}

class IsolatedGraphs:
    def batch(self, gids, device):
        x = torch.zeros((len(gids), 9), dtype=torch.long)
        x[:, 0] = torch.tensor(gids)
        return x, torch.empty((2, 0), dtype=torch.long), torch.empty((0, 3), dtype=torch.long), torch.ones(len(gids), dtype=torch.long)

store = IsolatedGraphs()
copy_model = s12_gnn.copy.deepcopy
clones = []

def record_clone(original, memo=None):
    clone = copy_model(original, memo)
    if original is model:
        clones.append(clone)
    return clone

a = np.array([3, 0, 1, 2])
with patch.object(s12_gnn.copy, 'deepcopy', record_clone), torch.no_grad():
    a1, h1 = s12_gnn.run_inductive_tent(model, store, a, np.array([4, 5]), 2, 0.01, 1, device)
    a2, h2 = s12_gnn.run_inductive_tent(model, store, a, np.array([7, 5]), 2, 0.01, 1, device)

for name, value in model.state_dict().items():
    assert torch.equal(value, initial[name]), name
assert model.training and all(p.grad is None and p.requires_grad for p in model.parameters())
assert len(clones) == 2
for clone in clones:
    ln = {id(p) for m in clone.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters(recurse=False)}
    updated = []
    for name, p in clone.named_parameters():
        assert p.requires_grad == (id(p) in ln), name
        if id(p) in ln:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            updated.append(not torch.equal(p, initial[name]))
        else:
            assert p.grad is None and torch.equal(p, initial[name]), name
    assert any(updated)
np.testing.assert_array_equal(a1, a2)
np.testing.assert_array_equal(h1[1:], h2[1:])
assert np.isfinite(h1).all()
"""
    env = dict(os.environ, PYTHONPATH=str(EXP / 'scripts'), CUDA_VISIBLE_DEVICES='')
    subprocess.run([str(TORCH_PYTHON), '-B', '-c', code], cwd=tmp_path, env=env, check=True)
