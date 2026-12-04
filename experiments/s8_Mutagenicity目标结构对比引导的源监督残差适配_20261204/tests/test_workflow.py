from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import access
import adapt
from access import _identity, read_evaluation, read_source
from analysis import clustered_intervals, cluster_weights, save_scores, score, weighted_metrics
from common import EXP, TORCH_PYTHON, encode_json, load, save, sha, suite_methods, units
from features import FeatureRows, model_paths
from report import fmt, render, save_report
from residual import ranking
from seal import Seal, freeze, register, verify_seal
from verify import verify

ROLES = {'train': list(range(8)), 'cal': list(range(8, 14)), 'val': list(range(14, 18))}
TRACK_A_ROLES = {
    3405: {'train': [*range(9), 31], 'val': list(range(9, 18)), 'cal': list(range(9, 18))},
    3406: {'train': list(range(1, 11)), 'val': [0, *range(11, 18), 31], 'cal': [0, *range(11, 18)]},
}
A_IDS, H_IDS = list(range(18, 24)), list(range(24, 28))


class ToyArchive:
    def __init__(self, folder):
        self.folder = folder
        self.held = set(H_IDS) | {31}
        self.s7 = folder / 'toy-s7'

    def pins(self):
        return {}

    def s7_member(self, path):
        return sha(path)

    def s7_model(self, track, split, seed):
        path = self.s7 / 'models' / f'{track}-{split}-{seed}.json'
        return path, {'roles': load(path)}

    def verify_matrix(self, plan):
        assert [unit.name for unit in units(plan)] == [
            f'node-{seed}-{track}-P0' for track in ('A', 'B') for seed in (3405, 3406)]

    def allowed_source(self, split):
        return set(range(18)).union({31}) - self.held

    def expected(self, split, case, role):
        if (split, case) != ('node', 'P0'):
            raise PermissionError('Unregistered toy direction')
        return {'A': A_IDS, 'H': H_IDS}[role]

    def raw_label_meta(self):
        path = self.folder / 'labels.txt'
        return dict(path=str(path), graph_count=32, record_bytes=2, identity=_identity(path.stat()))


def make_toy_seal(folder):
    plan = deepcopy(load(EXP / 'configs/plan.json'))
    plan['splits'] = {'node': ['P0']}
    plan['seeds'] = [3405, 3406]
    plan['bootstrap']['reps'] = 48
    plan['geometry']['block_size'] = 4
    plan['geometry']['neighbors'] = 3
    plan['sensitivity']['unseen'].update(fit_count=4, val_count=2)
    save(folder / 'configs/plan.json', plan)
    for name in ('run.sh', 'README.md', 'EXPERIMENT_DESIGN.md', '.gitignore', 'unit_tests.log'):
        (folder / name).write_text('synthetic fixture\n')
    for name in ('scripts/example.py', 'tests/example.py'):
        path = folder / name
        path.parent.mkdir()
        path.write_text('# synthetic fixture\n')
    (folder / 'labels.txt').write_bytes(b'0\n1\n' * 16)
    archive = ToyArchive(folder)
    for unit in units(plan):
        roles = TRACK_A_ROLES[unit.seed] if unit.track == 'A' else ROLES
        save(archive.s7 / 'models' / f'{unit.track}-{unit.split}-{unit.seed}.json',
             dict(**roles, targets={'P0': {'A': A_IDS, 'H': H_IDS}}))
    return Seal(folder, archive, plan)


def test_source_byte_veto_and_early_evaluation_denial(tmp_path, monkeypatch):
    seal = make_toy_seal(tmp_path)
    system_pread = os.pread
    offsets = []

    def authorized(fd, length, offset):
        offsets.append(offset)
        assert length == 2
        return system_pread(fd, length, offset)

    monkeypatch.setattr(access.os, 'pread', authorized)
    assert read_source(seal.archive, 'node', [1, 0]) == {1: 1, 0: 0}
    with pytest.raises(PermissionError, match='out-of-role'):
        read_source(seal.archive, 'node', [1, 31])
    with pytest.raises(PermissionError, match='out-of-role'):
        read_source(seal.archive, 'node', [1, H_IDS[0]])
    with pytest.raises(PermissionError, match='out-of-role'):
        read_source(seal.archive, 'node', [1, 1])
    with pytest.raises(PermissionError, match='global S8 freeze'):
        read_evaluation(seal, 'node', 'P0', H_IDS, '0' * 64)
    assert offsets == [2, 0]


class ToyInputs:
    """Fixture assets live outside the registered repository boundary."""

    def __init__(self, archive):
        self.hashes = archive.pins()

    def record(self, path, expected):
        assert sha(path) == expected

    def read(self, path, expected):
        self.record(path, expected)
        return load(path)


def test_track_b_rejects_seed_roster_drift(tmp_path, monkeypatch):
    seal = make_toy_seal(tmp_path)
    path, model = seal.archive.s7_model('B', 'node', 3406)
    roles = model['roles']
    roles['train'] = roles['train'][::-1]
    path.write_bytes(encode_json(roles))
    monkeypatch.setattr(adapt, 'Inputs', ToyInputs)
    with pytest.raises(ValueError, match='Shared structure role IDs differ across seeds'):
        adapt.geometry_stage(seal.folder, ('B', 'node', 'P0'), seal.archive, seal.plan)


def make_fixture_features(seal, monkeypatch):
    archive = seal.archive
    subprocess.run([TORCH_PYTHON, '-B', str(Path(__file__).with_name('embed_fixture.py')),
                    str(seal.folder)], check=True, cwd=seal.folder)
    rows = FeatureRows.load(seal.folder / 'features.npz')
    raw = {int(gid): (np.asarray(atom), np.asarray(edge), np.asarray(bond), attr)
           for gid, (atom, edge, bond, attr) in load(seal.folder / 'raw.json').items()}

    def raw_for_roles(archive, receipt, split, case, seed, source, target):
        assert not set(source + target).intersection(H_IDS)
        return {gid: raw[gid] for gid in source + target}

    monkeypatch.setattr(adapt, 'Inputs', ToyInputs)
    monkeypatch.setattr(adapt, 'geometry_graphs', raw_for_roles)
    monkeypatch.setattr(adapt, 'S7_RUN', archive.s7)
    reference_ids = A_IDS[::2]
    mask = rows.indices(reference_ids)
    ref = ranking.fit_reference(reference_ids, rows.gine[mask], rows.wl[mask])
    for unit in units(seal.plan):
        path, receipt_path = model_paths(seal.folder, unit.split, unit.seed, unit.track)
        rows.save(path)
        save(receipt_path, dict(track=unit.track, split=unit.split, seed=unit.seed, cases=[unit.case],
             assets={}, head_forward_equal=True, natural_actions_equal=True,
             max_abs_error={'gine': 0., 'wl': 0.}))
        save(archive.s7 / 'decisions' / f'{unit.name}.json',
             dict(H=H_IDS, reference_ids=reference_ids,
                  judge_ids=[gid for gid in A_IDS if gid not in reference_ids], reference=ref))
        mask = rows.indices(H_IDS)
        gine, wl = rows.gine[mask], rows.wl[mask]
        budget = int((gine > 0).sum())
        methods = {}
        for method, lam in (('gine', 0.), ('wl', 1.), ('mid', .5)):
            scores, natural = ranking.predict(ref, H_IDS, gine, wl, lam)
            equal = ranking.topk(H_IDS, scores, budget, secondary=gine if lam == .5 else None)
            methods[method] = dict(score=scores, natural=natural, equal=equal)
        save(archive.s7 / 'predictions' / f'{unit.name}.json', dict(ids=H_IDS, methods=methods))


def make_historical_metrics(summary):
    published = []
    for unit in summary['units']:
        metrics = dict(unit['suites']['main']['methods']['fixed_fusion']['metrics'])
        metrics['delta_tp'] = metrics['delta_tp_vs_gine']
        published.append(dict(**{key: unit[key] for key in ('track', 'split', 'case', 'seed')},
                              metrics={'mid': metrics}))
    return dict(units=published)


def assert_compact_optimizers(item, plan):
    fields = {'converged', 'status', 'nit', 'nfev', 'grad_inf_norm', 'obj_start', 'obj_end',
              'aux_start', 'aux_end', 'failed_searches', 'history_len'}
    states = []
    for suite in item['suites'].values():
        states.extend(fit['optimizer'] for fit in suite['fits'].values())
        states.extend(trial['optimizer'] for trial in suite.get('source', {}).get('rho_trials', []))
    assert states
    for state in states:
        assert set(state) == fields
        assert all(type(value) in (bool, str, int, float) for value in state.values())
        assert 0 <= state['history_len'] <= min(state['nit'], plan['optimizer']['history_size'])


def assert_sensitivity_tables(summary, aggregate, report):
    suites = ('rep_256', 'full_A_ref', 'B_unseen_source')
    expected_contrasts = {
        'target_contrast-fixed_fusion', 'target_contrast-source_residual',
        'target_contrast-uniform_pair', 'target_contrast-endpoint_brier', 'source_residual-fixed_fusion',
    }
    sensitivity = aggregate['intervals']['sensitivity']
    assert set(sensitivity) == set(suites)
    for suite in suites:
        interval = sensitivity[suite]
        assert set(interval['groups']) == {'B/node/P0'}
        assert set(interval['pooled']) == {'B'}
        assert interval['unique_graphs'] == len(H_IDS)
        assert interval['resamples'] == 48
        assert set(interval['pooled']['B']) == expected_contrasts
        assert interval['pooled']['B'] == interval['groups']['B/node/P0']
        section = report.split(f'### {suite}\n', 1)[1].split('\n### ', 1)[0]
        assert 'Track B 六方向汇总配对 95% 区间' in section
        for key, metrics in interval['pooled']['B'].items():
            assert set(metrics) == {'natural_acc', 'natural_ba', 'auc', 'equal_acc'}
            low, high = metrics['equal_acc']['ci95']
            assert any(f'[{fmt(low)}, {fmt(high)}]' in line
                       for line in section.splitlines() if line.startswith(f'| B/six | {key} |'))

    sweep = report.split('### lambda_sweep\n', 1)[1].split('\n## ', 1)[0]
    seen = dict.fromkeys(line.split('λ=')[1].split()[0]
                         for line in sweep.splitlines() if line.startswith('| B/six λ='))
    assert list(seen) == ['0.25', '1', '4', '10']
    unseen = report.split('### B_unseen_source\n', 1)[1].split('\n### ', 1)[0]
    assert '| q̄ | α | ρ | 参数变化范数 |' in unseen
    assert '| B/six | 主配置 |' in unseen
    assert '| B/six | 未见源配置 |' in unseen

    # S3 pooled and node-only entries refer to identical units.
    with_s3 = deepcopy(aggregate)
    for track in ('A', 'B'):
        bundle = {'main': aggregate['pooled'][f'{track}/six']['main']}
        with_s3['pooled'][f'{track}/S3'] = bundle
        with_s3['groups'][f'{track}/node/S3'] = bundle
    s3_report = render(summary, with_s3)
    for name in ('结构几何与源模型诊断', '附加机制对照', '自然预测翻转审计'):
        section = s3_report.split(f'## {name}\n', 1)[1].split('\n## ', 1)[0]
        for track in ('A', 'B'):
            assert f'| {track}/S3 |' in section
            assert f'| {track}/node/S3 |' not in section


def test_end_to_end_seal_scoring_and_tampering(tmp_path, monkeypatch):
    seal = make_toy_seal(tmp_path)
    archive = seal.archive
    make_fixture_features(seal, monkeypatch)
    register(seal)
    registered = units(seal.plan)
    for group in sorted({unit.group for unit in registered}):
        adapt.geometry_stage(seal.folder, group, archive, seal.plan)
    cached = {}
    for unit in registered:
        adapt.adapt_unit(seal.folder, unit, archive, seal.plan, geometry_cache=cached)
        assert_compact_optimizers(load(adapt.unit_path(seal.folder, unit)), seal.plan)
    assert {path.name for path in cached} == {'A-node-P0-3405-main.json', 'A-node-P0-3406-main.json',
                                              'B-node-P0-main.json', 'B-node-P0-B_unseen_source.json'}
    geo_a = [cached[adapt.group_path(seal.folder, adapt.geometry_key(unit, seal.plan), 'main')]
             for unit in registered if unit.track == 'A']
    assert geo_a[0].source_ids != geo_a[1].source_ids
    assert geo_a[0].target_ids == geo_a[1].target_ids
    digest = freeze(seal)
    assert verify_seal(seal, digest) == digest
    with pytest.raises(PermissionError, match='roster/order'):
        read_evaluation(seal, 'node', 'P0', H_IDS[::-1], digest)
    summary, aggregate = score(seal)
    assert summary['unit_count'] == len(registered)
    assert 'predictions' not in aggregate and 'units' not in aggregate
    for unit, actual in zip(registered, summary['units'], strict=True):
        assert set(actual['suites']) == set(suite_methods(seal.plan, unit))
        np.testing.assert_array_equal(actual['y'], [i % 2 for i in H_IDS])
        for suite, methods in suite_methods(seal.plan, unit).items():
            assert set(actual['predictions'][suite]) == set(methods)
        if unit.track == 'A':
            source = actual['suites']['main']['diagnostics']
            assert source['n_source'] == len(set(TRACK_A_ROLES[unit.seed]['train']) - archive.held)
            assert source['n_calibration'] == len(TRACK_A_ROLES[unit.seed]['cal'])
        for key, audit in actual['suites']['main']['methods']['target_contrast']['flips'].items():
            assert audit['flips'] == audit['corrected'] + audit['harmed']
            assert audit['net_corrected'] == audit['corrected'] - audit['harmed']

    save_scores(seal.folder, summary, aggregate)
    save_report(seal.folder, summary, aggregate)
    report = (seal.folder / 'REPORT.md').read_text()
    for caption in ('Track B 六方向主结果', '配对 95% 区间', '结构几何与源模型诊断', '附加机制对照',
                    'rep_256', 'full_A_ref', 'B_unseen_source', 'lambda_sweep', 'Track A 副轨',
                    'S3 开发评价', '翻转审计', '研究判定'):
        assert caption in report
    assert '`wl` 自然准确率采用原生 `log-odds > 0` 截点' in report
    assert_sensitivity_tables(summary, aggregate, report)
    historical = make_historical_metrics(summary)
    assert verify(seal, historical_run=archive.s7, historical_summary=historical)['s7_metric_units'] == 4

    # Independently spawned verifier sees the same archive fixture, plus tampering.
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(EXP / 'scripts'), str(EXP / 'tests')))}
    command = [sys.executable, '-B', '-c',
               'import sys; from pathlib import Path; from common import load; '
               'from seal import Seal, verify_seal; from test_workflow import ToyArchive; '
               'p = Path(sys.argv[1]); verify_seal(Seal(p, ToyArchive(p), load(p / "configs/plan.json")), sys.argv[2])',
               str(seal.folder), digest]
    subprocess.run(command, cwd=seal.folder, env=environment, check=True)
    for path in (adapt.unit_path(seal.folder, registered[0]), seal.folder / 'scripts/example.py'):
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        result = subprocess.run(command, cwd=seal.folder, env=environment, capture_output=True)
        assert result.returncode != 0 and b'PermissionError' in result.stderr
        path.write_bytes(original)
    path = seal.folder / 'REPORT.md'
    path.write_text(report + '\n')
    with pytest.raises(ValueError, match='Rendered output differs'):
        verify(seal, historical_run=archive.s7, historical_summary=historical)


def test_cluster_strata_budget_and_auc_ties():
    pools = {('edge', 'P0'): [0, 1, 2], ('node', 'P0'): [1, 2, 3]}
    index, w = cluster_weights(pools, 100, 19)
    assert len(index) == 4
    for ids in pools.values():
        assert_array_equal(w[:, [index[i] for i in ids]].sum(axis=1), 3)
    y = np.array([1, 0, 1])
    model = dict(natural=[1, 0, 0], score=[1., 1., .2], order=[0, 1, 2])
    counts = np.array([[2, 1, 1]])
    metric = weighted_metrics(y, model, counts, np.array([1]))
    assert metric['auc'][0] == 1 / 3
    assert metric['equal_acc'][0] == .5

    # When two seeds swap two models, pairing identical multiplicities cancels the contrast.
    base = dict(track='B', split='node', case='P0', ids=[0, 1, 2], y=y)
    reverse = dict(natural=[0, 1, 1], score=[.2, .2, .5], order=[2, 0, 1])
    obs = [dict(**base, predictions={'gine': model, 'a': left, 'b': right})
           for left, right in ((model, reverse), (reverse, model))]
    cfg = dict(reps=40, seed=42, quantiles=[.025, .975], contrasts=[['a', 'b']],
               metrics=['natural_acc', 'natural_ba', 'auc', 'equal_acc'])
    intervals = clustered_intervals(obs, cfg)
    for item in intervals['pooled']['B']['a-b'].values():
        assert item['ci95'] == [0., 0.]
