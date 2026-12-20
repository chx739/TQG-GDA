"""Only synthetic inputs. The public CLI uses these very tests for check and smoke."""
import copy
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('DEPS', '/root/autodl-tmp/graphcpf-sota-deps')
sys.path.append(os.environ['DEPS'])
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import pytest
from scipy.special import expit
import torch

from approval import approve, validate, identities, scope, trusted_bytes
from config import (BATCH, DEPTH, DIM, DIRECTIONS, EPOCHS, FOLDS, Method, Plan,
                    SEEDS, STEPS, STUDENT_WIDTH, WIDTH, keys, students)
from data import Raw, split
from eval_metrics import H, check_blind, filename, metrics, rescore, win
from features import SourceEncoder, alternative, structure
from kernel import Basis, Kernel, tokens, view_stats, views
from landlock import denied
from models import Batch, Frozen, GINE, calibrate, deterministic, fit_fold, score_fold
from pipeline import start, wait
from roles import Job, private_classes, training_access
from storage import digest, encode, read_json, record, sha
from ledger import (anchor, check_anchor, check_classes, check_receipts, check_score,
                    inputs, jobs, match_truth, ROLES)
from v18 import (Problem, adapt, correction, fit_student, halves, objective, partial,
                 prior, shuffle_rows, solve)

deterministic(3405)


def synthetic(gid, n, rng):
    undirected = [(i, (i + 1) % n) for i in range(n)]
    if n > 4 and gid % 2:
        undirected.append((0, 2))
    edges = [list(pair) for u, v in undirected for pair in ((u, v), (v, u))]
    types = np.repeat(rng.choice([0, -3, 12], len(undirected)), 2).tolist()
    return Raw(gid, rng.choice([11, -9, 2, 0, 70], n).tolist(), edges, types,
               (rng.normal(size=n) + .1 * (gid % 5)).tolist())


def domains():
    rng = np.random.default_rng(3407)
    return [synthetic(i, int(rng.integers(3, 10)), rng) for i in range(72)]


def prepared(records):
    return [structure(g) for g in records]


def recode(records, seed):
    rng = np.random.default_rng(seed)
    result = copy.deepcopy(records)
    for name in ('nodes', 'types'):
        values = sorted(set(a for g in result for a in getattr(g, name)))
        mapping = dict(zip(values, rng.permutation(values).tolist()))
        for graph in result:
            setattr(graph, name, [mapping[a] for a in getattr(graph, name)])
    return result


@pytest.mark.parametrize('profile,count', [('quick', 5), ('main', 14), ('full', 22)])
def test_grid(profile, count):
    grid = students(profile)
    assert len(grid) == count and len(set(keys(profile))) == count + 4
    assert grid[0] == Method('v18', .2, .5, 1.)
    assert SEEDS == tuple(range(3405, 3410))
    assert (FOLDS, BATCH, EPOCHS, STEPS, WIDTH, STUDENT_WIDTH, DIM, DEPTH) == (4, 96, 90, 48, 128, 64, 32, 3)


@pytest.mark.parametrize('n', range(3, 9))
def test_cycles(n):
    g = synthetic(0, n, np.random.default_rng(1))
    result = structure(g)
    expected = np.zeros((n, 4))
    if n <= 6:
        expected[:, n - 3] = 2
    np.testing.assert_array_equal(result.rings, expected)


def test_exact_deleted_edge_bfs():
    from collections import deque
    rng = np.random.default_rng(88)
    for _ in range(50):
        a = np.triu(rng.random((26, 26)) < .12, 1)
        graph = [set(np.flatnonzero(row)) for row in a | a.T]
        for u, v in zip(*np.nonzero(a)):
            seen, todo, best = {u}, deque([(u, 0)]), None
            while todo:
                i, length = todo.popleft()
                if i == v:
                    best = length + 1
                    break
                for j in graph[i] - seen:
                    if (i, j) != (u, v):
                        todo.append((j, length + 1))
                        seen.add(j)
            assert alternative(graph, u, v) == (best if best and best <= 6 else None)


def test_first_seen_fold_oov_and_missing():
    source, target = domains()[:2]
    source.nodes[:3] = [98, -800, 12]
    source.attr = list(range(len(source.nodes)))
    target.nodes = [10**9] * len(target.nodes)
    target.types = [-10**9] * len(target.types)
    target.attr = [1.e5] * len(target.nodes)
    enc = SourceEncoder.fit(prepared([source]))
    assert list(enc.nodes)[:3] == [98, -800, 12]
    assert list(enc.edges) == list(dict.fromkeys(source.types))
    item = enc.transform(structure(target))
    assert not item.nodes.any() and not item.types.any()
    assert (item.attrs[:, :3] == [4., 1., 1.]).all()
    net = GINE(enc.sizes, WIDTH)
    assert not net.node(torch.tensor(0)).any() and not net.edge(torch.tensor(0)).any()
    known = enc.transform(structure(source))
    kernel = Kernel.fit([known])
    original = kernel.dictionary.copy()
    f, p, h = views([item], kernel.dictionary)
    assert f.nnz == p.nnz == 0 and h.shape == (1, 45) and kernel.dictionary == original
    assert sum(tokens(known, {}, True).values()) == len(source.nodes) * 5
    expected = np.array(source.attr)
    q1, med, q3 = np.quantile(expected, [.25, .5, .75])
    np.testing.assert_allclose(known.attrs[:, 0], (expected - med) / (q3 - q1))
    assert known.attrs.shape == (len(expected), 9)
    np.testing.assert_allclose(known.attrs[:, 3], np.log1p(structure(source).degree))
    np.testing.assert_allclose(known.attrs[:, 4], 1 / (1 + structure(source).degree))
    np.testing.assert_allclose(known.attrs[:, 5:], np.log1p(structure(source).rings))


def test_missing_boundaries_same_network():
    shapes = []
    for typed in (False, True):
        for cont in (False, True):
            source = domains()[:9]
            for g in source:
                g.attr = g.attr if cont else None
                g.types = g.types if typed else None
            items = prepared(source)
            enc = SourceEncoder.fit(items)
            net = GINE(enc.sizes, WIDTH)
            graphs = list(map(enc.transform, items))
            x = Batch.pack(graphs, 'cpu')
            assert (x.attrs[:, 1] == int(cont)).all() and (x.attrs[:, 2] == int(typed)).all()
            if not cont:
                assert not x.attrs[:, 0].any()
            if not typed:
                assert enc.edges == {None: 1} and (x.types == 1).all()
            assert net(x).shape == (len(source), 384)
            assert [type(m) for m in net.layers[0]] == [torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear,
                                                       torch.nn.LayerNorm, torch.nn.ReLU]
            shapes.append([tuple(t.shape) for t in net.layers.parameters()])
    assert all(shape == shapes[0] for shape in shapes)


def single_trial(records):
    s = prepared([Raw(**g) for g in split(records, range(24))])
    t = prepared([Raw(**g) for g in split(records, range(24, 48))])
    y = np.arange(len(s)) % 2
    enc = SourceEncoder.fit(s)
    graphs = list(map(enc.transform, s))
    batch = Batch.pack(graphs, 'cpu')
    ker = Kernel.fit(graphs)
    target, _ = ker.transform(list(map(enc.transform, t)))
    params, _ = fit_fold(s, y, 3405, 'cpu')
    pred = score_fold(params, s, t, 'cpu')
    prob = Problem.make(s, t, y, np.linspace(-1., 1., len(s)), pred[:, 0], 3405, 'cpu')
    delta, probe, _ = fit_student(prob, Method('v18'), 3405)
    return enc, ker.dictionary, [*vars(batch).values(), ker.K, target, *params.values(), pred, delta, probe]


def test_third_domain_independence_and_id_permutation():
    records = domains()
    enc, dictionary, ref = single_trial(records)
    modified = copy.deepcopy(records)
    for g in modified[48:]:
        g.nodes = [10**10] * len(g.nodes)
        g.types = [-10**10] * len(g.edges)
        g.attr = [-1.e12] * len(g.nodes)
    for other in (modified, modified[:48], recode(records, 45)):
        enc2, dictionary2, actual = single_trial(other)
        assert enc.sizes == enc2.sizes and dictionary == dictionary2
        if other is modified or len(other) == 48:
            assert enc == enc2
        for a, b in zip(actual, ref, strict=True):
            np.testing.assert_array_equal(a, b)


def test_kernel_and_basis():
    source = prepared(domains()[:38])
    enc = SourceEncoder.fit(source)
    k = Kernel.fit(list(map(enc.transform, source)))
    f, p, h = k.source
    assert f.shape[1] == len(k.dictionary) and h.shape == (38, 45)
    assert abs(h).max() <= 4
    dist = ((h[:, None] - h[None]) ** 2).sum(-1)
    expected = .4 * (f @ f.T).toarray() + .4 * (p @ p.T).toarray() + .2 * np.exp(-dist / 45.)
    np.testing.assert_allclose(k.K, expected, atol=1e-12)
    basis = Basis(k.K)
    x = basis.center(k.K)
    np.testing.assert_allclose(x.mean(0), 0., atol=1e-14)
    eig, vec = np.linalg.eigh(x)
    eta = eig[::-1][:32]
    B = np.sqrt(38) * (x @ vec[:, ::-1][:, :32]) / np.sqrt(eta**2 + (.005 * eta[0])**2)
    np.testing.assert_allclose(basis.transform(k.K), np.clip(B, -6, 6), atol=1e-12)
    small = Basis(k.K[:7, :7]).transform(k.K[:, :7])
    assert small.shape == (38, 32) and not small[:, 7:].any()


def test_prior_calibration_and_partial():
    rng = np.random.default_rng(9)
    a, y = rng.normal(size=(40, 2)), np.arange(40) % 2
    beta = calibrate(a, y)
    assert ((0 <= beta[:2]) & (beta[:2] <= 8)).all() and abs(beta[-1]) <= 4
    bs, bt = y * 2. - .5, a[:, 1]
    gap = expit(1.5) - expit(-.5)
    want = .5 + gap * (expit(bt).mean() - expit(-.5) - gap / 2) / (gap**2 + .0025)
    assert prior(bs, bt, y) == pytest.approx(want)
    assert prior(-bs, bt, y) == .5
    assert prior(bs, bs * 0 + 99., y) == .96 and prior(bs, bs * 0 - 99., y) == .04
    z, u = a - a.mean(0), bs - bs.mean()
    for flag in (True, False):
        r = z - np.outer(u, u @ z) / (u @ u + .004) if flag else z
        expected = r / np.sqrt((r**2).mean(0) + .04)
        actual = partial(torch.tensor(a), torch.tensor(bs), flag)
        np.testing.assert_allclose(actual, expected, atol=1.e-14)


def test_classification_path_shuffle_and_stop():
    deterministic(358)
    n = 48
    us, ut, a_s, a_t = [tuple(torch.randn(n, DIM, requires_grad=True) for _ in range(2)) for _ in range(4)]
    w = torch.randn(DIM) / 4
    b = torch.randn(2 * n)
    y = (torch.arange(2 * n) % 2).float()
    ix = halves(2 * n, np.random.default_rng(1), 'cpu')

    def compute(method, target):
        return objective(method, us, ut, a_s, target, w, b, y, torch.ones_like(y), ix)

    loss, cls, cross, maps = compute(Method('no_cross_loss', lam=0.), a_t)
    assert torch.allclose(loss, cls + .005 * (w @ w))
    grads = torch.autograd.grad(loss, (*ut, *a_t))
    assert min(g.abs().sum() for g in grads) > 1.e-6
    _, stopped, aux, wm = compute(Method('stop_task'), a_t)
    assert torch.equal(stopped, cls) and torch.equal(cross, aux)
    assert all(torch.equal(m, n) for m, n in zip(maps, wm))
    assert torch.autograd.grad(stopped, ut, allow_unused=True) == (None, None)
    assert min(g.abs().sum() for g in torch.autograd.grad(aux, ut)) > 0
    shuffled = shuffle_rows(a_t, 42)
    _, new_cls, _, new_maps = compute(Method('shuffle_T'), shuffled)
    assert not torch.isclose(new_cls, cls)
    for k in range(2):
        j = 1 - k
        assert not torch.equal(ut[j].T @ a_t[j], ut[j].T @ shuffled[j])
        assert torch.equal(a_t[j].sort(0).values, shuffled[j].sort(0).values)
        assert not torch.allclose(ut[k] @ maps[k] @ w, ut[k] @ new_maps[k] @ w)
        assert torch.equal(maps[k], solve(ut[j], a_t[j], .2))
        expected = np.linalg.solve(ut[j].detach().double().T.numpy() @ ut[j].detach().double().numpy() / n
                                   + .2 * np.eye(DIM), ut[j].detach().double().T.numpy()
                                   @ a_t[j].detach().double().numpy() / n)
        np.testing.assert_allclose(maps[k].detach(), expected, atol=1e-7)


def test_bounded_prediction():
    z0 = torch.linspace(-3., 3., 1000)
    v, w = torch.randn(1000, DIM), torch.randn(DIM) * 100
    for cap in (.5, 1., 2.):
        delta = correction(v, w, Method('v18', cap=cap))
        protected = z0.abs() > cap
        assert delta.abs().max() <= cap
        assert torch.equal((z0 + delta)[protected] >= 0, z0[protected] >= 0)
    assert torch.equal(correction(v, w, Method('free_update')), v @ w)


@pytest.fixture
def sandbox(tmp_path):
    return Plan(tmp_path / 'repo', tmp_path / 'tu', tmp_path / 'out', 'synthetic', 'quick', ('NCI1_edge',))


@pytest.mark.parametrize('change,reason', [
    ({'verdict': 'HOLD'}, 'verdict'),
    ({'author_session': 'review'}, 'self-review'),
    ({'snapshot_sha256': '0' * 64}, 'snapshot_sha256'),
    ({'data_index_sha256': '1' * 64}, 'data_index_sha256'),
    ({'primary_key': 'anchor'}, 'primary key'),
    ({'allowed_actions': ['score']}, 'action'),
    ({'user_run_auth': False}, 'user_run_auth'),
    ({'coordinator_signoff': ''}, 'coordinator_signoff'),
    ({'run_id': 'different'}, 'run_id'),
    ({'dataset_shifts': ['PROTEINS_edge']}, 'dataset_shifts'),
    ({'profile': 'full'}, 'profile'),
    ({'checklist_refs': []}, 'checklist_refs'),
])
def test_invalid_fields(sandbox, change, reason):
    # Every in-memory counterexample is invalid. No positive credential is ever issued.
    snap = dict(snapshot_sha256='a' * 64, data_index_sha256='b' * 64)
    with pytest.raises(ValueError, match=reason):
        validate(dict(approval_id='invalid-case', run_id='synthetic', author_session='author',
                      reviewer_session='review', verdict='PASS', primary_key='v18',
                      coordinator_signoff='fixture', user_run_auth='fixture', checklist_refs=['test'],
                      dataset_shifts=list(sandbox.units), allowed_actions=['formal'], **snap) | change,
                 sandbox, snap, ['formal'])


def test_missing_writable_approval(sandbox, monkeypatch, tmp_path):
    monkeypatch.delenv('APPROVAL_JSON', raising=False)
    with pytest.raises(ValueError, match='missing'):
        approve(sandbox, {}, ['formal'])
    p = tmp_path / 'invalid.json'
    record(p, {})
    monkeypatch.setenv('APPROVAL_JSON', str(p))
    with pytest.raises(ValueError, match='untrusted approval path'):
        approve(sandbox, {}, ['formal'])
    with pytest.raises(ValueError, match='mode'):
        trusted_bytes(p)
    p.chmod(0o444)
    with pytest.raises(ValueError, match='writable'):
        trusted_bytes(p)
    sandbox.repo.mkdir()
    q = sandbox.repo / 'invalid.json'
    q.write_text('{}')
    monkeypatch.setenv('APPROVAL_JSON', str(q))
    with pytest.raises(ValueError, match='external'):
        approve(sandbox, {}, ['formal'])


def access_child(job, scratch, label):
    from sklearn.linear_model import LogisticRegression
    assert training_access(job, scratch) == (14 if job.target == -1 else 13)
    assert job.graph(0).read_bytes() and job.shard(0).read_bytes()
    if job.target >= 0:
        assert job.graph(1).read_bytes()
    else:
        denied(job.graph(1))
    denied(label, job.graph(3), job.shard(2), Job(job.plan, job.unit, 'prepare-source', 2).receipt)
    LogisticRegression().fit([[0], [1]], [0, 1])
    (job.destination / 'ok').write_text('ok')


def test_landlock_eacces(sandbox, tmp_path):
    unit = sandbox.units[0]
    label = sandbox.data / 'NCI1' / 'NCI1_graph_labels.txt'
    label.parent.mkdir(parents=True)
    label.write_text('synthetic\n')
    for i in range(4):
        job = Job(sandbox, unit, 'prepare-source', i)
        for p in [job.receipt, job.graph(i), job.shard(i)]:
            p.parent.mkdir(parents=True, exist_ok=True)
            record(p, [i])
    (job.unit_dir / 'reports').mkdir()
    for i in range(1, 4):
        (job.unit_dir / 'source' / f's{i}').mkdir(parents=True)
    for role, target in [('source', -1), ('adapt', 1)]:
        job = Job(sandbox, unit, role, 0, target)
        job.destination.mkdir(parents=True)
        job.receipt.parent.mkdir(parents=True)
        if role == 'adapt':
            for seed in SEEDS:
                record(job.model / f'{seed}.npz', [seed])
        tmp = tmp_path / role
        tmp.mkdir()
        wait([start(access_child, (job, tmp, label))])
        assert (job.destination / 'ok').read_text() == 'ok'


def test_selected_class_rows(tmp_path):
    p = tmp_path / 'binary.txt'
    p.write_text('unparseable\n -1\nunused\n 1')
    with p.open('rb') as f:
        assert private_classes(f, [3, 1], 4)[0].tolist() == [1, 0]


def test_point_comparison():
    assert win(59. + 1e-8, 59.) == 0
    assert win(74., 74.) == win(74. + .99e-8, 74.) == 0 and win(74. + 1.01e-8, 74.) == 1
    y = np.array([1, 0, 1, 0])
    scores = [-1., 0., 2., 0.]
    stats = metrics(y, dict(z=scores, evidence=scores, probe=scores), .5, True)
    assert stats['ACC'] == 25. and stats['positive'] == 75. and stats['probe_AUROC'] == 50.
    assert H['PROTEINS_node'][:2] == (17, 75.68)


def test_smoke_replay_and_grid(tmp_path):
    source, target = prepared(domains()[:32]), prepared(domains()[32:56])
    y = np.arange(len(source)) % 2
    frozen, stats = Frozen.fit(source, y, 3405, 'cpu')
    from diagnostics import validate_fit
    for k, row in enumerate(stats):
        expected = f'NCI1_edge/source_s0/3405/fold{k}'
        row.update(role='source', fit_id=expected)
        validate_fit(row, 'source', expected)
        assert row['kernel_views']['n_graphs'] == 24
        assert row['held_out']['kernel_views']['n_graphs'] == 8
        assert row['backbone_shape'] == [[128, 128]] * 6
        assert row['effective_parameters'] <= row['non_padding_parameters'] < row['parameters']
        assert row['kernel_views']['h_columns'] == 45
        assert row['gating'] == 'none' and row['held_out']['graphs'] == 8
    assert len(stats) == FOLDS and all(f['capacity']['width'] == 128 for f in stats)
    held = np.zeros(len(y), dtype=int)
    for fold in frozen.folds:
        val = np.setdiff1d(np.arange(len(y)), fold['train'])
        held[val] += 1
        scores = score_fold(fold, [source[i] for i in fold['train']], [source[i] for i in val], 'cpu')
        np.testing.assert_array_equal(scores, frozen.oof[val])
    assert (held == 1).all()
    path = tmp_path / 'synthetic.npz'
    digest0 = frozen.save(path)
    restored = Frozen.load(path, digest0)
    for a, b in zip(frozen.predict(source, target, 'cpu'), restored.predict(source, target, 'cpu')):
        np.testing.assert_array_equal(a, b)
    pred = adapt(restored, source, target, y, 3405, 'full', 'cpu')
    assert tuple(pred['methods']) == keys('full')
    for name, blob in pred['methods'].items():
        assert np.isfinite(blob['z']).all() and np.isfinite(blob['probe']).all()
        diag = blob['diagnostics']
        expected = f'NCI1_edge/adapt_s0_t1/3405/{name}'
        diag.update(role='adapt', fit_id=expected)
        validate_fit(diag, name, expected)
        if name in ('gine', 'kernel', 'anchor'):
            assert diag['shared_replay'] == ['gine', 'kernel']
            assert diag['consumed_views'] == ([name] if name != 'anchor' else ['gine', 'kernel'])
            assert all(v['n_graphs'] == 24 for v in diag['kernel_views'])
        else:
            assert diag['kernel_views']['n_graphs'] == 32
            assert diag['target']['kernel_views']['n_graphs'] == 24
        with pytest.raises(ValueError, match='missing fit'):
            validate_fit({k: v for k, v in diag.items() if k != 'oov_rate'}, name, expected)
        if name in keys('full')[4:]:
            assert len(diag['map_rank']) == 2 and diag['steps'] == 48
            assert diag['backbone']['width'] == 64
            assert diag['backbone_shape'] == [[64, 64]] * 6
            assert diag['gating'] == 'none'
            assert 0 < diag['effective_parameters'] <= diag['non_padding_parameters'] < diag['parameters']
            assert diag['task_gradient_samples'][0]['norm'] == 0.
            if name in ('v18', 'no_cross_loss'):
                assert diag['task_gradient_samples'][1]['norm'] > 0 and diag['task_gradient_enabled']
            if name == 'stop_task':
                assert not diag['task_gradient_enabled'] and diag['task_gradient_samples'][1]['norm'] == 0.
            assert diag['map_source'] == ('source' if name in ('source_map', 'ordinary_aux') else 'target')
        if name == 'direct_view':
            assert diag['parameters'] == 32 and blob['probe'] == blob['evidence']
        if diag.get('bounded'):
            assert diag['protected_flips'] == 0 and 0 <= diag['bound_hit_rate'] <= 1
    assert pred['methods']['v18']['z'] != pred['methods']['shuffle_T']['z']
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='damaged'):
        Frozen.load(path, digest0)
    print('SYNTHETIC OOF replay + 22 students + direct_view + 3 frozen PASS')


def synthetic_ledger(plan, hashes, groups, truth, folds):
    snap, identity = {'scope': 'temporary synthetic arrays', 'dependencies': 'test marker'}, {'test': 'synthetic'}
    root = plan.receipts
    (root / 'freeze').mkdir(parents=True)
    (root / 'audit').mkdir()
    rows, receipts = {}, {}
    for role in ROLES:
        for job in jobs(plan, role):
            s, t = job.source, job.target
            row = dict(job=job.key, unit=job.unit, identity=identity, denials=1)
            if role == 'prepare-graphs':
                row.update(graphs=[sha(encode([i])) for i in range(4)])
            elif role == 'prepare-source':
                row.update(graph=inputs(job, rows), ids=sha(encode(groups[s])),
                           classes=sha(encode([0, 1])), shard=sha(encode(truth[s].tolist())))
            elif role == 'source':
                fits = {str(seed): dict(folds=[dict(f, role=role, fit_id=job.fit_id(seed, f'fold{k}'))
                                               for k, f in enumerate(folds)], calibrators=3, views=2)
                        for seed in SEEDS}
                row.update(inputs=inputs(job, rows), fits=fits,
                           outputs={f'{seed}.npz': sha(encode([s, seed])) for seed in SEEDS})
            else:
                fits = {}
                for seed in SEEDS:
                    pred = read_json(job.blind / f'{seed}.json')
                    fits[str(seed)] = {k: v['diagnostics'] for k, v in pred['methods'].items()}
                row.update(inputs=inputs(job, rows), fits=fits,
                           outputs={f'{seed}.json': hashes[filename(s, t, seed)] for seed in SEEDS})
            rows[job] = row
            job.receipt.parent.mkdir(parents=True)
            receipts[str(job.receipt.relative_to(root))] = record(job.receipt, row)
    manifest = dict(snapshot=record(root / 'snapshot.json', snap), identity=identity,
                    receipts=receipts, blind={plan.units[0]: hashes})
    frozen = record(root / 'freeze/blind_manifest.json', manifest)
    record(root / 'freeze/anchor.json', anchor(manifest, frozen))
    return snap, manifest, frozen, identity


def score_child(pipe, plan, frozen, verify, ticket, rejection=None):
    from unittest.mock import patch
    from data import COUNTS, PINS
    from pipeline import score_job
    assert plan.run_id == 'synthetic' and plan.repo.name == 'repo'
    if ticket is not None:
        ticket.close()
    PINS.update({p.name: digest(p) for p in (plan.repo / 'data').iterdir()})
    COUNTS['NCI1'] = 32
    auth = ({'scope': 'temporary synthetic arrays', 'dependencies': 'test marker'}, {'test': 'synthetic'}, 'all')
    with patch('roles.authorize', return_value=auth), patch('roles.verify_loaded') as checked:
        if rejection:
            from roles import scoring
            with pytest.raises(ValueError, match=rejection):
                scoring(plan, frozen, verify)
        else:
            score_job(pipe, plan, frozen, verify, None)
            checked.assert_called_once_with('test marker')


def test_smoke_independent_verify_and_tamper(sandbox, tmp_path, monkeypatch):
    import csv
    unit = sandbox.units[0]
    root = sandbox.work / unit
    blind = root / 'blind'
    reports = root / 'reports'
    reports.mkdir(parents=True)
    groups = [list(range(8 * i, 8 * i + 8)) for i in range(4)]
    truth = [np.arange(8) % 2 for _ in groups]
    for i in range(4):
        private = root / 'private' / f's{i}' / 'y.json'
        private.parent.mkdir(parents=True)
        record(private, [0])
    rng = np.random.default_rng(42)
    hashes = {}
    # Reuse nonempty observations from a real synthetic quick fit for the ledger fixture.
    a, b = prepared(domains()[:8]), prepared(domains()[8:16])
    model, folds = Frozen.fit(a, truth[0], SEEDS[0], 'cpu')
    template = adapt(model, a, b, truth[0], SEEDS[0], sandbox.profile, 'cpu')['methods']
    for s, t in DIRECTIONS:
        job = Job(sandbox, unit, 'adapt', s, t)
        for seed in SEEDS:
            methods = {}
            for name in keys(sandbox.profile):
                x = rng.normal(size=8).tolist()
                diag = dict(template[name]['diagnostics'], role=job.role, fit_id=job.fit_id(seed, name))
                methods[name] = dict(z=x, evidence=x, probe=x, diagnostics=diag)
            path = filename(s, t, seed)
            (blind / path).parent.mkdir(exist_ok=True, parents=True)
            hashes[path] = record(blind / path, dict(unit=unit, source=s, target=t, seed=seed,
                                                      ids=groups[t], methods=methods, prior=.5))
    check_blind(blind, hashes)
    indices = sandbox.repo / 'data'
    indices.mkdir(parents=True)
    for i, ids in enumerate(groups):
        np.save(indices / f'idx_NCI1_{i}.npy', ids)
    dataset = sandbox.data / 'NCI1'
    dataset.mkdir(parents=True)
    for name in ('A', 'node_labels', 'graph_indicator'):
        (dataset / f'NCI1_{name}.txt').write_text('synthetic\n')
    (dataset / 'NCI1_graph_labels.txt').write_text('0\n1\n' * 16)
    from pipeline import collect_stage
    snap, manifest, frozen, identity = synthetic_ledger(sandbox, hashes, groups, truth, folds)
    check_receipts(sandbox, manifest, snap, identity)
    with pytest.raises(ValueError, match='changed snapshot'):
        check_receipts(sandbox, manifest, {}, identity)
    with pytest.raises(ValueError, match='missing score'):
        check_score(sandbox, frozen, identity)
    with pytest.raises(ValueError, match='wrong blind digest'):
        check_anchor(sandbox, manifest, '0' * 64, 'score')
    with monkeypatch.context() as patch:
        patch.setattr('ledger.trusted_bytes', lambda _: encode({'wrong': frozen}))
        with pytest.raises(ValueError, match='wrong independent anchor'):
            check_anchor(sandbox, manifest, frozen, 'verify')
    bad = copy.deepcopy(manifest)
    a, b = filename(0, 1, 3405), filename(2, 1, 3405)
    bad['blind'][unit][a], bad['blind'][unit][b] = hashes[b], hashes[a]
    with pytest.raises(ValueError, match='blind / receipt'):
        check_receipts(sandbox, bad, snap, identity)
    receipt = Job(sandbox, unit, 'adapt', 0, 1).receipt
    original = receipt.read_bytes()
    obj = read_json(receipt)
    obj['inputs']['models']['3405.npz'] = '0' * 64
    receipt.write_bytes(encode(obj))
    bad = copy.deepcopy(manifest)
    bad['receipts'][str(receipt.relative_to(sandbox.receipts))] = digest(receipt)
    with pytest.raises(ValueError, match='broken production'):
        check_receipts(sandbox, bad, snap, identity)
    receipt.write_bytes(original)
    for job in (Job(sandbox, unit, 'source', 0), Job(sandbox, unit, 'adapt', 0, 1)):
        path = job.receipt
        raw = path.read_bytes()
        for case in ('empty', 'missing', 'duplicate', 'wrong', 'absent_id', 'wrong_role', 'bad_views',
                     'empty_row', 'gradient'):
            obj = read_json(path)
            fit = obj['fits']['3405']
            if job.role == 'source':
                row, other = fit['folds'][:2]
                if case == 'missing':
                    fit['folds'].pop()
                if case == 'gradient':
                    row['held_out']['kernel_views']['h_nnz'] = -1
            else:
                row, other = fit['v18'], fit['gine']
                if case == 'missing':
                    del fit['kernel']
                if case == 'gradient':
                    row['task_gradient_samples'].pop()
            if case == 'empty':
                fit.clear()
            elif case == 'empty_row':
                row.clear()
            elif case == 'duplicate':
                row['fit_id'] = other['fit_id']
            elif case == 'wrong':
                row['fit_id'] = row['fit_id'].replace('3405', '3409')
            elif case == 'absent_id':
                del row['fit_id']
            elif case == 'wrong_role':
                row['role'] = 'verify'
            elif case == 'bad_views':
                row['kernel_views']['n_graphs'] += 1
            path.write_bytes(encode(obj))
            bad = copy.deepcopy(manifest)
            bad['receipts'][str(path.relative_to(sandbox.receipts))] = digest(path)
            with pytest.raises(ValueError, match='fit|gradient|kernel views'):
                check_receipts(sandbox, bad, snap, identity)
            path.write_bytes(raw)
    label = dataset / 'NCI1_graph_labels.txt'
    original_labels = label.read_text()
    for changed in ('1\n0\n' + '0\n1\n' * 3, '1\n1\n' + '0\n1\n' * 3):
        # Only the final domain is changed. Earlier domains must not produce reports.
        label.write_text('0\n1\n' * 12 + changed)
        wait([start(score_child, (None, sandbox, frozen, False, None, 'changed target labels'))])
        assert not list(reports.iterdir())
    label.write_text(original_labels)
    wait([start(score_child, (None, sandbox, frozen, True, None, 'missing score receipt'))])
    assert not list(reports.iterdir())
    monkeypatch.setattr('pipeline.score_job', score_child)
    for stage in ('score', 'verify'):
        collect_stage(sandbox, frozen, stage, identity, print)
    audit = read_json(sandbox.receipts / 'audit/verify.json')
    assert audit['score_receipt'] == check_score(sandbox, frozen, identity)
    assert audit['units'][unit]['rescored'] and audit['exit_code'] == 0
    score_path = sandbox.receipts / 'audit/score.json'
    original = score_path.read_bytes()
    for key, value in [('identity', {}), ('exit_code', 1), ('exit_code', False), ('rescored', True),
                       ('rescored', 0), ('rescored', None)]:
        score = read_json(score_path)
        entry = score['units'][unit] if key == 'rescored' else score
        entry[key] = value
        score_path.write_bytes(encode(score))
        with pytest.raises(ValueError, match='score metadata'):
            check_score(sandbox, frozen, identity)
        score_path.write_bytes(original)
    with (reports / 'summary.csv').open() as f:
        summary = list(csv.DictReader(f))
    with (reports / 'directions.csv').open() as f:
        directions = list(csv.DictReader(f))
    with (reports / 'seeds.csv').open() as f:
        seeds = list(csv.DictReader(f))
    assert (len(summary), len(directions), len(seeds)) == (9, 108, 540)
    for row in summary:
        matched = [r for r in directions if r['method'] == row['method']]
        assert float(row['ACC']) == pytest.approx(np.mean([float(r['ACC']) for r in matched]))
        assert int(row['wins_H']) == sum(int(r['wins_H']) for r in matched)
        assert float(row['delta_H']) == pytest.approx(float(row['ACC']) - 69.70)
        assert float(row['delta_anchor']) == pytest.approx(float(row['ACC']) - float(summary[2]['ACC']))
    dest = reports / 'summary.csv'
    dest.write_bytes(dest.read_bytes() + b'x')
    with pytest.raises(ValueError, match='changed report'):
        rescore(root, unit, sandbox.profile, groups, truth, hashes, True)
    example = blind / filename(0, 1, SEEDS[0])
    blob = read_json(example)
    del blob['methods']['v18']
    example.write_bytes(encode(blob))
    with pytest.raises(ValueError, match='tampered'):
        check_blind(blind, hashes)
    with pytest.raises(ValueError, match='incomplete'):
        rescore(root, unit, sandbox.profile, groups, truth,
                hashes | {filename(0, 1, SEEDS[0]): digest(example)}, False)
    example.unlink()
    with pytest.raises(ValueError, match='inventory'):
        check_blind(blind, hashes)


def prepare_child(job, pins, count, expected):
    from data import COUNTS, PINS
    from roles import perform
    PINS.update(pins)
    COUNTS['NCI1'] = count
    from unittest.mock import patch
    assert job.plan.run_id == 'synthetic' and job.plan.repo.name == 'repo'
    with patch('roles.authorize', return_value=({}, {'test': 'synthetic'}, 'all')):
        perform(job, expected, None, None)


def test_synthetic_raw_split_and_receipts(sandbox):
    unit = sandbox.units[0]
    dataset = sandbox.data / 'NCI1'
    index = sandbox.repo / 'data'
    dataset.mkdir(parents=True)
    index.mkdir(parents=True)
    groups = [[i + 4, i] for i in range(4)]
    for i, group in enumerate(groups):
        np.save(index / f'idx_NCI1_{i}.npy', group)
    indicators = [i + 1 for i in range(8) for _ in range(2)]
    nodes = [777 + i for i in range(16)]
    edges = [f'{i + 1}, {1 + (i ^ 1)}' for i in range(16)]
    for name, values in [('graph_indicator', indicators), ('A', edges), ('node_labels', nodes)]:
        (dataset / f'NCI1_{name}.txt').write_text('\n'.join(map(str, values)) + '\n')
    pins = {p.name: digest(p) for p in [*index.iterdir(), *dataset.iterdir()]}
    (dataset / 'NCI1_graph_labels.txt').write_text('-1\n' * 4 + '1\n' * 4)
    prepare = Job(sandbox, unit, 'prepare-graphs')
    prepare.destination.mkdir(parents=True)
    prepare.receipt.parent.mkdir(parents=True)
    wait([start(prepare_child, (prepare, pins, 8, None))])
    receipt = read_json(prepare.receipt)
    assert receipt['denials'] == 1 and len(receipt['graphs']) == 4
    for i, ids in enumerate(groups):
        raw = read_json(prepare.graph(i), receipt['graphs'][i])
        assert raw == [dict(gid=gid, nodes=nodes[gid * 2:gid * 2 + 2], edges=[[0, 1], [1, 0]],
                            attr=None, types=None) for gid in ids]
    job = Job(sandbox, unit, 'prepare-source', 2)
    job.destination.mkdir(parents=True, mode=0o700)
    job.receipt.parent.mkdir(parents=True, mode=0o700)
    wait([start(prepare_child, (job, pins, 8, receipt['graphs'][2]))])
    result = read_json(job.receipt)
    assert result['denials'] == 3 and read_json(job.shard(2), result['shard']) == [1, 0]
    assert job.shard(2).stat().st_mode & 0o777 == 0o600
    assert job.destination.stat().st_mode & 0o777 == 0o700


def test_control_maps():
    deterministic(3407)
    n = 26
    ix = halves(n, np.random.default_rng(22), 'cpu')
    us, ut, a_s, a_t = [tuple(torch.randn(len(i), DIM, requires_grad=True) for i in ix)
                        for _ in range(4)]
    w, bs = torch.randn(DIM), torch.randn(n)
    y = (torch.arange(n) % 2).float()

    def run(method):
        return objective(Method(method), us, ut, a_s, a_t, w, bs, y, torch.ones(n), ix)

    source_loss, cls, cross, maps = run('source_map')
    assert torch.autograd.grad(source_loss, ut, allow_unused=True) == (None, None)
    for k in range(2):
        assert torch.equal(maps[k], solve(us[1-k], a_s[1-k], .2))
    _, aux_cls, aux_loss, _ = run('ordinary_aux')
    assert torch.equal(cls, aux_cls) and not torch.equal(cross, aux_loss)
    expected = .5 * sum((ut[k] @ maps[k] - a_t[k]).square().mean() for k in range(2))
    assert torch.allclose(aux_loss, expected)
    direct_loss, _, zero, maps = run('direct_view')
    assert not maps and zero == 0
    assert torch.autograd.grad(direct_loss, (*us, *ut), allow_unused=True) == (None,) * 4


def thread_rejection():
    import threading
    from landlock import restrict
    event = threading.Event()
    thread = threading.Thread(target=event.wait)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match='single-thread'):
            restrict()
    finally:
        event.set()
        thread.join()


def sandbox_defenses(root):
    import errno
    import threading
    from landlock import probe_truncate, restrict, single_thread
    sentinel, hidden, writable = root / "input", root / "hidden", root / "output"
    assert not int(single_thread(), 16) & (1 << 21)
    with hidden.open('rb'), pytest.raises(PermissionError, match='inherited descriptor'):
        restrict()
    restrict([sentinel], [writable])
    assert sentinel.read_bytes() == b'READ-ONLY'
    assert probe_truncate(sentinel, hidden) == 24
    denied(hidden)
    for p in [sentinel, hidden]:
        for op in (lambda: os.truncate(p, 0), lambda: os.open(p, os.O_TRUNC | os.O_RDONLY),
                   lambda: os.open(p, os.O_TRUNC | os.O_WRONLY), lambda: os.open(p, os.O_RDWR),
                   lambda: os.chmod(p, 0o777), lambda: p.unlink()):
            with pytest.raises(PermissionError) as exc:
                op()
            assert exc.value.errno == errno.EACCES
    record(writable / 'new', ['ok'])
    with pytest.raises(FileExistsError):
        record(writable / 'new', ['again'])
    for mode in (os.O_WRONLY, os.O_RDWR):
        fd = os.open(writable / 'new', os.O_TRUNC | mode)
        os.write(fd, b'new')
        os.close(fd)
        assert (writable / 'new').read_bytes() == b'new'
    with (writable / 'new').open('r+b') as f, pytest.raises(PermissionError):
        os.ftruncate(f.fileno(), 0)
    results = []
    thread = threading.Thread(target=lambda: results.append(denied(hidden)))
    thread.start()
    thread.join()
    assert results == [1]


def test_abi1_inherited_fds_and_threads(tmp_path):
    originals = {'input': b'READ-ONLY', 'hidden': b'FORBIDDEN'}
    for name, value in originals.items():
        (tmp_path / name).write_bytes(value)
    (tmp_path / 'output').mkdir()
    wait([start(thread_rejection, ()), start(sandbox_defenses, (tmp_path,))])
    for name, value in originals.items():
        assert (tmp_path / name).read_bytes() == value and len(value) == 9


@pytest.mark.parametrize('role,source,target', [
    ('adapt', 0, 0), ('adapt', -1, 3), ('source', 4, -1), ('source', 0, 1),
    ('score', 0, 1), ('verify', -1, 2), ('prepare-source', 0, 1),
    ('prepare-graphs', 1, -1), ('custom', -1, -1)])
def test_wrong_dispatch(sandbox, role, source, target):
    with pytest.raises(ValueError):
        scope(sandbox, role, sandbox.units[0], source, target)
    with pytest.raises(ValueError, match='unit'):
        scope(sandbox, 'source', 'PROTEINS_edge', 0, -1)


def test_no_direct_role_access(sandbox, monkeypatch):
    from roles import prepare_graphs, prepare_source, train, scoring
    u = sandbox.units[0]
    monkeypatch.setattr('roles.restrict', lambda *a, **kw: pytest.fail('granted before auth'))
    monkeypatch.setattr('roles.paths', lambda *a: pytest.fail('input path before auth'))
    monkeypatch.setattr('roles.activate', lambda *a: pytest.fail('CUDA before auth'))
    for f in (lambda: prepare_graphs(Job(sandbox, u, 'prepare-graphs')),
              lambda: prepare_source(Job(sandbox, u, 'prepare-source', 1), 'invalid'),
              lambda: train(Job(sandbox, u, 'source', 0), {}, None, None),
              lambda: train(Job(sandbox, u, 'adapt', 1, 3), {}, None, None),
              lambda: scoring(sandbox, 'invalid', False),
              lambda: scoring(sandbox, 'invalid', True)):
        with pytest.raises(ValueError, match='dispatch'):
            f()


def test_independent_runner_and_coordinator(monkeypatch):
    monkeypatch.setenv('RUNNER_SESSION', 'worker')
    fields = dict(author_session='A', reviewer_session='B', runner_session='worker',
                  coordinator_session='C', runner_uid=os.geteuid())
    for key, value in [('runner_session', 'a'), ('runner_session', 'B'),
                       ('coordinator_session', 'a'), ('coordinator_session', 'b'),
                       ('runner_session', 'other'), ('runner_uid', -1), ('author_session', 'B')]:
        with pytest.raises(ValueError):
            identities(fields | {key: value})


def test_transitive_dependency_change(sandbox, monkeypatch):
    import approval
    assert 'README.md' in approval.code_files()
    monkeypatch.setattr(approval, 'paths', lambda *a: {})
    libs = {'nvidia-cusolver-cu12': ['test', 'original']}
    monkeypatch.setattr(approval, 'dependencies', lambda: copy.deepcopy(libs))
    monkeypatch.setattr(approval, 'verify_loaded', lambda deps: None)
    old = approval.snapshot(sandbox)
    libs['nvidia-cusolver-cu12'][1] = 'changed'
    updated = approval.snapshot(sandbox)
    assert old['code_sha256'] == updated['code_sha256'] and old['snapshot_sha256'] != updated['snapshot_sha256']
    with pytest.raises(ValueError, match='snapshot_sha256'):
        validate(dict(approval_id='invalid', author_session='a', reviewer_session='b',
                      coordinator_signoff='untrusted', user_run_auth='untrusted', run_id='synthetic',
                      primary_key='v18', verdict='PASS', snapshot_sha256=old['snapshot_sha256']),
                 sandbox, updated, ['formal'])


def test_class_mapping_order_and_truth(sandbox):
    y = np.array([0, 1, 0, 1])
    ids, classes = [4, 2, 1, 3], [-1, 1]
    row = dict(ids=sha(encode(ids)), shard=sha(encode(y.tolist())), classes=sha(encode(classes)))
    match_truth(row, ids, y, classes)
    for order, truth, encoding in [(ids[::-1], y, classes), (ids, y[::-1], classes),
                                   (ids, np.array([1, 1, 0, 1]), classes), (ids, y, [1, 2])]:
        with pytest.raises(ValueError):
            match_truth(row, order, truth, encoding)
    rows = {Job(sandbox, sandbox.units[0], 'prepare-source', i): row.copy() for i in range(4)}
    check_classes(rows)
    next(iter(rows.values()))['classes'] = sha(encode([1, 2]))
    with pytest.raises(ValueError, match='inconsistent raw classes'):
        check_classes(rows)


@pytest.mark.parametrize('count', [499, 500, 511, 512, 639, 640])
@pytest.mark.parametrize('cardinality', [1, 7])
def test_capacity_and_diagnostics(count, cardinality):
    from diagnostics import Usage, architecture, inputs
    from v18 import Student
    for typed, cont in [(False, False), (True, False), (False, True), (True, True)]:
        raw = [Raw(i, [i % cardinality, (i + 1) % cardinality], [[0, 1], [1, 0]],
                   [i % cardinality] * 2 if typed else None, [0., 1.] if cont else None)
               for i in range(count)]
        s = prepared(raw)
        enc = SourceEncoder.fit(s)
        graphs = list(map(enc.transform, s))
        batch = Batch.pack(graphs, 'cpu')
        kernel = Kernel.fit(graphs)
        info = inputs(graphs, enc.sizes, view_stats(kernel.source))
        oov = enc.transform(structure(Raw(0, [-10, -10], [[0, 1], [1, 0]], [-9, -9], None)))
        novel = inputs([oov], enc.sizes, kernel.transform([oov])[1])
        assert novel['kernel_views']['f_nnz'] == novel['kernel_views']['p_nnz'] == 0
        assert novel['oov_rate'] == {'node': 1., 'edge': 1.}
        assert info['graphs'] == count and info['kernel_views']['h_columns'] == 45
        assert info['input_table_rows'] == [cardinality + 1, cardinality + 1 if typed else 2]
        assert info['missing_rate'] == {'continuous': float(not cont), 'edge_type': float(not typed)}
        assert info['oov_rate'] == {'node': 0., 'edge': 0.}
        for module, width in [(GINE(enc.sizes, 128), 128), (Student(enc.sizes), 64)]:
            net = module if width == 128 else module.net
            usage = Usage(module.parameters())
            output = module(batch)
            assert output.shape == (count, 384 if width == 128 else 32)
            output.square().mean().backward()
            usage.observe()
            diag = usage.stats(net)
            assert diag['backbone_shape'] == architecture(net) == [[width, width]] * 6
            expected = sum(int((p.grad != 0).sum()) for p in module.parameters() if p.grad is not None)
            assert diag['effective_parameters'] == expected <= diag['non_padding_parameters']
            assert diag['gating'] == 'none' and diag['non_padding_parameters'] == diag['parameters'] - 2 * width
            assert net.node.num_embeddings == info['input_table_rows'][0]
            assert net.edge.num_embeddings == info['input_table_rows'][1]
            if not typed or not cont:
                for i in ([0, 1] if not cont else []) + ([2] if not typed else []):
                    assert not net.attr.weight.grad[:, i].any()


def test_degenerate_numerics_and_fail_closed(monkeypatch):
    from diagnostics import Usage
    from models import row_scale, logistic, train_base
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    graph = structure(Raw(1, [1, 1, 1, 1], [], None, [0., 1e-18, 2e-18, 3e-18]))
    enc = SourceEncoder.fit([graph])
    assert 0. < enc.scale < 1e-17 and np.isfinite(enc.transform(graph).attrs).all()
    h = np.array([[-1e-120], [1e-120]])
    assert row_scale(h, h.mean(0)) == 1e-120 and row_scale(h * 0, h.mean(0)) == 1.
    K = np.ones((7, 7))
    assert not Basis(K).transform(K).any()
    x = torch.ones((1, DIM))
    assert not partial(x, torch.zeros(1)).any() and not solve(x * 0, x, .2).any()
    with pytest.raises(ValueError, match='nonfinite parameters'):
        Usage([torch.tensor([float('inf')])]).check()
    with monkeypatch.context() as patch:
        patch.setattr('models.F.binary_cross_entropy_with_logits', lambda *args: torch.tensor(float('nan')))
        with pytest.raises(ValueError, match='nonfinite base loss'):
            train_base([enc.transform(graph)] * 2, enc.sizes, np.array([0, 1]), 3405, 'cpu')
    monkeypatch.setattr('models.LogisticRegression.fit',
                        lambda *args: warnings.warn('not converged', ConvergenceWarning))
    with pytest.raises(ConvergenceWarning):
        logistic([[0], [1]], [0, 1], .1)


@pytest.mark.parametrize('known', [0, 1, 3])
def test_query_view_observations(known):
    from diagnostics import inputs, validate_inputs
    source = prepared(domains()[:12])
    raw = domains()[12:15]
    for g in raw[known:]:
        g.nodes = [8888] * len(g.nodes)
        g.types = [7777] * len(g.edges)
    target = prepared(raw)
    enc = SourceEncoder.fit(source)
    s, t = [list(map(enc.transform, items)) for items in (source, target)]
    ker = Kernel.fit(s)
    before = ker.dictionary.copy()
    rows, observed = ker.transform(t)
    f, p, raw_h = views(t, before)
    expected_h = np.clip((raw_h - ker.mean) / ker.scale, -4., 4.)
    assert before == ker.dictionary and rows.shape == (3, 12)
    assert observed['n_graphs'] == 3 and observed['h_nnz'] == np.count_nonzero(expected_h)
    assert observed['f_nnz'] == f.nnz == observed['p_nnz'] == p.nnz
    assert (f.nnz == 0) == (known == 0) and not f[known:].nnz
    problem = Problem.make(source, target, np.arange(12) % 2, np.zeros(12), np.zeros(3), 3405, 'cpu')
    info = inputs(t, enc.sizes, observed)
    assert problem.observations['target'] == info
    assert problem.observations['kernel_views'] == view_stats(ker.source)
    validate_inputs(info, problem.observations)
    for key, value in [('n_graphs', 12), ('h_nnz', 136), ('h_columns', 44),
                       ('p_nnz', f.nnz + 1), ('f_columns', -1)]:
        with pytest.raises(ValueError, match='kernel views'):
            validate_inputs(dict(info, kernel_views=observed | {key: value}))
    if known == 0:
        with pytest.raises(ValueError, match='kernel views'):
            validate_inputs(dict(info, kernel_views=observed | dict(f_nnz=1, p_nnz=1)))


def test_gradient_and_map_observations():
    from diagnostics import validate_fit
    s, t = prepared(domains()[:16]), prepared(domains()[16:24])
    prob = Problem.make(s, t, np.arange(16) % 2, np.zeros(16), np.zeros(8), 3405, 'cpu')
    _, _, diag = fit_student(prob, Method('v18'), 3405)
    expected = 'NCI1_edge/adapt_s0_t1/3405/v18'
    diag.update(role='adapt', fit_id=expected)
    validate_fit(diag, 'v18', expected)
    samples = diag['task_gradient_samples']
    for invalid in ([], samples[:1], samples[1:], samples * 2, [{}, samples[1]],
                    [dict(connected=True, norm=.1), samples[1]], [samples[0], dict(connected=False, norm=0.)],
                    [samples[0], dict(connected=True, norm=float('nan'))]):
        with pytest.raises(ValueError, match='gradient'):
            validate_fit(dict(diag, task_gradient_samples=invalid), 'v18', expected)
    for change in (dict(map_source='source'), dict(consumed_views=['kernel']), dict(views=1)):
        with pytest.raises(ValueError, match='map drift|wrong views'):
            validate_fit(diag | change, 'v18', expected)


def test_loaded_content_and_cache_policy():
    """A clean interpreter excludes pytest's own plugins and assertion rewriter."""
    import subprocess
    from dependencies import CACHE_PREFIX
    script = """
import sys, os, types
sys.path.insert(0, 'src')
import pipeline, numpy, scipy, sklearn
from dependencies import dependencies, verify_loaded
deps = dependencies()
loaded = verify_loaded(deps)
assert all(any(name in p for p in loaded) for name in ('libgfortran', 'libquadmath'))

def reject(text):
    try:
        verify_loaded(deps)
    except ValueError as exc:
        assert text in str(exc), exc
    else:
        raise AssertionError('expected ' + text)

prefix = sys.pycache_prefix
sys.pycache_prefix = '/tmp'
reject('cache policy')
sys.pycache_prefix = prefix
sys.dont_write_bytecode = False
reject('cache policy')
sys.dont_write_bytecode = True
os.environ['PYTHONPYCACHEPREFIX'] = '/tmp'
reject('cache policy')
os.environ['PYTHONPYCACHEPREFIX'] = prefix
m = sys.modules['unregistered'] = types.ModuleType('unregistered')
m.__file__ = pipeline.__file__ + 'c'
reject('bytecode')
m.__file__ = '/etc/ld.so.cache'
reject('unregistered module')
del sys.modules['unregistered']
origin = deps['origins']['numpy']
deps['origins']['numpy'] = pipeline.__file__
reject('changed import origin')
deps['origins']['numpy'] = origin
name = next(p for p in loaded if 'libgfortran' in p)
inode = os.stat(name).st_ino
saved = deps['native'][name]
deps['native'][name] = '0' * 64
reject('changed native digest')
assert os.stat(name).st_ino == inode
del deps['native'][name]
reject('unregistered loaded library')
deps['native'][name] = saved
"""
    env = dict(os.environ, PY=sys.executable, PYTHONPATH=os.environ['DEPS'], PYTHONPYCACHEPREFIX=CACHE_PREFIX)
    subprocess.run([sys.executable, '-B', '-s', '-c', script], check=True, cwd=ROOT, env=env)
