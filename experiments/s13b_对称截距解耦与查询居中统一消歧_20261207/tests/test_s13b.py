"""S13b math, frozen nonlabel registration, Oracle, and staged replay tests."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from synthetic_s13b import EXP, PLAN, SyntheticRegistry
from s11b_v2_io import tag
from s11b_v2_oracle import ActiveOracle, Grant, load_journal
from s11b_v2_update import Margins, balanced, fold_out, select_cv, simplex
from s13b_engine import save_predictions
from s13b_io import REGISTERED_PLAN_SHA256, digest, encode, private_file, publish
from s13b_oracle import OracleClient, npz_channel, receipt_channel
from s13b_update import CenteredFits, QueryCenter, calibrate_intercept


def test_all_frozen_asset_pins_and_roles_without_label_access(tmp_path):
    code = """
import os, sys
sys.path.insert(0, sys.argv[1])
def forbid_label(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if name.endswith(('graph-label.csv.gz', '_graph_labels.txt', 'results_aggregate.json', 'oracle_receipts.jsonl')) or '/assets/labels/' in name:
            raise AssertionError(f'Protected artifact read: {name}')
sys.addaudithook(forbid_label)
from s13b_io import load_registered, install_frozen_imports
plan = load_registered()
install_frozen_imports(plan)
from s13b_registry import Registry
r = Registry(plan)
oracle_only = Registry(plan, oracle_only=True)
assert all('train_y' not in split and 'cal_y' not in split for split in oracle_only.splits.values())
r.open_features()
assert len(r.units) == 94
assert len({u.scope for u in r.units}) == 30
assert len({u.dataset for u in r.units}) == 5
for u in r.units:
    roles = r.roles(u)
    assert len(roles.grant.allowed) >= 50
    assert not (roles.grant.allowed & roles.grant.held or roles.grant.allowed & roles.grant.source)
    if u.dataset == 'ogbg-molhiv':
        assert set(r.a1.base.base.mol.roles['H0_H']) <= roles.grant.held
    _, independent, schedule = oracle_only.oracle_registration(u.name)
    assert independent == roles.grant
    assert len(schedule) == 89
"""
    result = subprocess.run([sys.executable, '-B', '-c', code, str(EXP / 'scripts')],
                            cwd=tmp_path, text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert sha256((EXP / 'configs/plan.json').read_bytes()).hexdigest() == REGISTERED_PLAN_SHA256
    assert set(PLAN['modules'].values()) <= set(PLAN['pins'])


class DirectionFixture:
    def __init__(self, anchor, candidate):
        self.base_a = anchor
        self.base_h = anchor[::-1]
        self.candidate = candidate

    def solve(self, weight, ix, y, mu):
        return mu

    def held(self, fit, ix):
        return self.candidate[ix]

    def margins(self, fit):
        return Margins.logits(self.candidate, self.candidate[::-1])


def fit_fixture(anchor):
    fits = object.__new__(CenteredFits)
    fits.an = fits.rw = anchor
    fits.uniform = np.full(6, 1. / 6)
    fits.clip = 12.
    fits.cfg = dict(mu=[0., .25, 1., 4., 16., 64.], min_gain_se=1., tau_uni=.25)
    fits.data = NS(up_scale=False)
    return fits


@pytest.mark.parametrize('has_direction', [False, True])
def test_symmetric_cv_blocks_prior_only_and_releases_direction_under_prior_shift(has_direction):
    y = np.tile([0, 1], 30)
    signed = 2 * y - 1
    nuisance = np.tile([-1, -1, 1, 1], 15)
    rows = np.arange(len(y))
    anchor = -7. + .25 * signed + .8 * nuisance
    candidate = anchor - 2. + 1.35 * signed if has_direction else anchor + 6.5
    fits = fit_fixture(DirectionFixture(anchor, candidate))
    folds = fold_out(y, np.random.default_rng(23))
    result, diag, _ = fits.dir_sym(rows, y, folds)
    assert (diag['mu'] > 0.) is has_direction
    assert (diag['mu_cv'] > 0.) is has_direction
    assert set(diag['calibration']) == {'0', '0.25', '1', '4', '16', '64'}
    assert np.array_equal(result.la, candidate if has_direction else anchor)
    calibrated_zero = np.empty_like(anchor)
    for j, (tr, va) in enumerate(folds):
        calibrated_zero[va] = anchor[va] + diag['calibration']['0'][j]
        for key, score in (('0', anchor), ('0.25', candidate)):
            bias = diag['calibration'][key][j]
            assert bias == pytest.approx(calibrate_intercept(score[tr], y[tr]))
            gradient = balanced(y[tr]) @ (expit(score[tr] + bias) - y[tr]) + .01 * bias
            assert gradient == pytest.approx(0., abs=1e-10)
    if has_direction:
        assert roc_auc_score(y, candidate) > roc_auc_score(y, anchor)
        assert select_cv(y, calibrated_zero, {.25: candidate}, 1.)[0] == 0.
    else:
        assert roc_auc_score(y, candidate) == roc_auc_score(y, anchor)
        assert select_cv(y, anchor, {.25: candidate}, 1.)[0] == .25


def test_dynamic_oof_uses_only_its_outer_training_labels_and_query_center():
    a = np.array([-6., -2., -1., 0., 3., 5., 8., 17.])
    rows = np.array([0, 1, 3, 4, 5, 7])
    y = np.array([0, 0, 0, 1, 1, 1])
    folds = fold_out(y, np.random.default_rng(2))
    fits = fit_fixture(DirectionFixture(a, a))
    fits.data.up_scale = True
    calls = []

    def inner(ix, labels):
        calls.append(('split', ix.copy(), labels.copy()))
        return fold_out(labels, np.random.default_rng(12))

    def values(ix, labels, offset):
        return a * (1. + (ix @ labels) / 12.) + ix.mean() + offset

    def model(offset):
        def train(ix, labels, inner_folds):
            calls.append((offset, ix.copy(), labels.copy()))
            assert all(np.max(local) < len(ix) for pair in inner_folds for local in pair)
            scores = values(ix, labels, offset)
            return Margins.logits(scores, -scores), {}, None
        return train

    fits.dir_sym, fits.reweight, fits.dir_anchored = (model(v) for v in (0., 3., -9.))
    oof, control = fits.centered_oof(rows, y, folds, inner, include_v2=True)
    assert len(calls) == 4 * len(folds)
    for v, (tr, va) in enumerate(folds):
        for _, ix, labels in calls[4 * v:4 * (v + 1)]:
            np.testing.assert_array_equal(ix, rows[tr])
            np.testing.assert_array_equal(labels, y[tr])
        for observed, offsets in ((oof, (0., 3.)), (control, (-9., 3.))):
            for m, offset in enumerate(offsets):
                clipped = np.clip(values(rows[tr], y[tr], offset), -12, 12)
                expected = (clipped[rows[va]] - clipped[rows[tr]].mean()) / (clipped.std() + 1e-8)
                np.testing.assert_allclose(observed[va, m], expected, atol=1e-14)
        changed = y.copy()
        changed[va] = 1 - changed[va]
        new, new_control = fits.centered_oof(rows, changed, folds, inner, include_v2=True)
        np.testing.assert_array_equal(new[va], oof[va])
        np.testing.assert_array_equal(new_control[va], control[va])
    np.testing.assert_array_equal(control[:, 1], oof[:, 1])
    assert not np.allclose(control[:, 0], oof[:, 0])


def test_high_tail_query_center_recovers_dynamic_weight_and_reference_scale():
    rows = np.arange(1140, 1160)
    y = np.r_[np.ones(2, dtype=int), np.zeros(18, dtype=int)]
    signal = 2 * y - 1
    folds = fold_out(y, np.random.default_rng(3))
    bulk = np.tile([-6., -2.], 570)
    a = np.r_[bulk, .5 * signal]
    fits = fit_fixture(DirectionFixture(a, a))
    static = np.tile(np.r_[np.tile([-6., 6.], 570), np.zeros(len(y))][:, None], (1, 10))
    h = a[::-1]
    hyp = dict(logit_a=static, logit_h=static[::-1])
    direction = Margins.logits(a, h), dict(mu=1.), a[rows]
    reweight = Margins.logits(np.zeros_like(a), np.zeros_like(h)), dict(beta=0.), np.zeros_like(y)

    def fitted(qtr, ytr, parts):
        offset = 5. * next(v for v, (tr, _) in enumerate(folds) if np.array_equal(qtr, rows[tr]))
        scores = np.r_[bulk, offset + .5 * signal]
        return Margins.logits(scores, h), {}, None

    fits.dir_sym = fitted
    fits.reweight = lambda *_: reweight
    oof, _ = fits.centered_oof(rows, y, folds, lambda *_: None, include_v2=False)
    matrices = fits.centered_matrices(hyp, rows, y, direction, reweight, oof)
    ref = np.clip(static[:, 2], -12., 12.).std()
    _, centered, full = fits.centered_unified(matrices, y, direction, reweight, ref)
    _, unit, unit_full = fits.centered_unified(matrices, y, direction, reweight, 1.)
    np.testing.assert_allclose(full[0], ref * unit_full[0])
    np.testing.assert_allclose(full[1], ref * unit_full[1])
    np.testing.assert_allclose(full[0][rows].mean(axis=0), 0., atol=1e-14)
    assert np.std(full[0][:, 2]) == pytest.approx(ref)

    pool_centered_q = matrices[0].copy()
    for tr, va in folds:
        scores = fitted(rows[tr], y[tr], None)[0].la
        pool_centered_q[va, -2] = (scores[rows[va]] - scores.mean()) / (scores.std() + 1e-8)
    old_weights, _, ok = simplex(ref * pool_centered_q, y, .25, matrices[3])
    assert ok and old_weights[-2] == pytest.approx(0., abs=1e-8)
    assert centered['weights'][-2] > .4
    assert centered['weights'][-2] > unit['weights'][-2] + .3


def test_minority_fallback_uses_query_centered_frozen_anchors():
    a = np.linspace(-4., 3., 10)
    rows = np.arange(5)
    y = np.array([1, 0, 0, 0, 0])
    fits = fit_fixture(DirectionFixture(a, a + 5))
    folds = fold_out(y, np.random.default_rng(8))
    assert fits.dir_sym(rows, y, folds)[1]['max_mu'] == .25
    assert fits.centered_oof(rows, y, folds, lambda *_: None, include_v2=True) == (None, None)
    hyp = dict(logit_a=np.zeros((len(a), 10)), logit_h=np.zeros((len(a), 10)))
    shifted = Margins.logits(a + 5, a + 5), dict(mu=.25, beta=.25), np.zeros(len(y))
    q, aa, h, prior = fits.centered_matrices(hyp, rows, y, shifted, shifted, None)
    np.testing.assert_allclose(q[:, -2:], aa[rows, -2:])
    center = QueryCenter.fit(a, rows, 12.)
    np.testing.assert_allclose(aa[:, -2], center(a))
    np.testing.assert_allclose(h[:, -2], center(a[::-1]))
    np.testing.assert_array_equal(prior[[2, 3]], [1., 0.])


def oracle_setup(folder, channel_kind):
    ids, labels = [0, 1, 2, 3], [1, 0, 0, 1]
    key = 'ad_v2_query__K2__R0'
    if channel_kind == 'npz':
        p = folder / 'a.npz'
        save_predictions(p, dict(ids=np.array(ids), y=np.array(labels)))
        channel = npz_channel(p, digest(p.read_bytes()), ids)
    else:
        p = folder / 'frozen_a_receipts.jsonl'
        native = dict(query='original', round=0, ids=[0, 3])
        rows = (dict(native, state='reserved'), dict(native, state='complete', labels=[1, 1]))
        publish(p, ''.join(json.dumps(row) + '\n' for row in rows).encode())
        channel = receipt_channel(p, digest(p.read_bytes()), {key: 'original'})
    schedule = [dict(key=key, rounds=[2], first=[0, 3])]
    grant = Grant(frozenset(ids), frozenset({4}), frozenset({5}))
    journal = folder / 'oracle.jsonl'
    return p, key, schedule, grant, journal, channel


@pytest.fixture(autouse=True)
def use_isolated_test_oracle(monkeypatch, tmp_path):
    import s13b_oracle

    monkeypatch.setattr(s13b_oracle, '_command', lambda: [
        sys.executable, '-B', str(EXP / 'tests/synthetic_s13b.py'), str(tmp_path), 'unregistered-oracle-test',
    ])


@pytest.mark.parametrize('channel_kind', ['npz', 'receipts'])
def test_physical_oracle_veto_and_exact_commit_recovery(tmp_path, channel_kind):
    p, key, schedule, grant, journal, channel = oracle_setup(tmp_path, channel_kind)
    with OracleClient(channel, grant, schedule, journal, tmp_path) as client:
        assert client.child.pid != os.getpid()
        oracle = ActiveOracle(grant, client, 2, name=key)
        for invalid in ([0, 4], [0, 5], [0, 0], [0]):
            with pytest.raises(PermissionError):
                oracle.query(invalid)
        assert oracle.query([0, 3]).tolist() == [1, 1]
        with pytest.raises(PermissionError):
            oracle.query([0, 3])
    original = journal.read_bytes()
    assert journal.stat().st_mode & 0o777 == 0o600
    assert load_journal(BytesIO(original)) == [dict(query=key, round=0, ids=[0, 3], labels=[1, 1])]
    with OracleClient(channel, grant, schedule, journal, tmp_path) as client:
        assert client.query(key, 0, [0, 3]).tolist() == [1, 1]
    assert journal.read_bytes() == original

    tampered = original.replace(b'"labels":[1,1]', b'"labels":[0,1]')
    assert tampered != original
    journal.write_bytes(tampered)
    with pytest.raises(PermissionError):
        with OracleClient(channel, grant, schedule, journal, tmp_path):
            pytest.fail('Inconsistent recovered labels were accepted')
    journal.write_bytes(original.splitlines(keepends=True)[0])
    with pytest.raises(PermissionError):
        with OracleClient(channel, grant, schedule, journal, tmp_path):
            pytest.fail('An uncertain release was replayed')


def test_oracle_permissions_locks_and_direct_veto(tmp_path):
    p, key, schedule, grant, journal, channel = oracle_setup(tmp_path, 'npz')
    p.chmod(0o644)
    with pytest.raises(PermissionError):
        with OracleClient(channel, grant, schedule, journal, tmp_path):
            pytest.fail('Nonprivate A labels were accepted')
    p.chmod(0o600)
    with private_file(journal, os.O_RDWR | os.O_CREAT, lock=True):
        with pytest.raises(PermissionError):
            with OracleClient(channel, grant, schedule, journal, tmp_path):
                pytest.fail('Concurrent journal writer was accepted')
    journal.chmod(0o644)
    with pytest.raises(PermissionError):
        with OracleClient(channel, grant, schedule, journal, tmp_path):
            pytest.fail('Nonprivate journal was accepted')
    journal.unlink()
    with pytest.raises(PermissionError):
        with OracleClient(channel, grant, schedule, journal, tmp_path) as client:
            client.query(key, 0, [0, 4])
    assert journal.read_bytes() == b''
    journal.unlink()
    journal.symlink_to(p)
    with pytest.raises(PermissionError):
        with OracleClient(channel, grant, schedule, journal, tmp_path):
            pytest.fail('Symlink journal was accepted')


@pytest.mark.parametrize('veto', ['held', 'source'])
def test_isolated_channel_rejects_vetoed_id_before_opening_labels(tmp_path, veto):
    import s13b_oracle

    _, _, schedule, _, journal, _ = oracle_setup(tmp_path, 'npz')
    mix = Grant(frozenset({0, 1, 2, 3, 7}), frozenset({7}) if veto == 'held' else frozenset(),
                frozenset({7}) if veto == 'source' else frozenset())
    missing_path = tmp_path / 'reject-before-label-open.npz'
    channel = npz_channel(missing_path, 'a' * 64, sorted(mix.a))
    client = OracleClient(channel, mix, schedule, journal, tmp_path)
    proc = subprocess.run(s13b_oracle._command(),
                          input=json.dumps(client.init) + '\n', text=True, capture_output=True, timeout=10)
    assert proc.returncode != 0
    assert 'complete, unvetoed A roster' in proc.stderr and 'FileNotFoundError' not in proc.stderr
    assert proc.stdout == '' and not journal.exists()


def test_npz_roster_is_checked_before_decoding_label_member(tmp_path):
    import s13b_oracle

    p, _, schedule, grant, journal, _ = oracle_setup(tmp_path, 'npz')
    save_predictions(p, dict(ids=np.array([0, 1, 2, 7]), y=np.array([None], dtype=object)))
    channel = npz_channel(p, digest(p.read_bytes()), sorted(grant.a))
    proc = subprocess.run(s13b_oracle._command(),
                          input=json.dumps(OracleClient(channel, grant, schedule, journal, tmp_path).init) + '\n',
                          text=True, capture_output=True, timeout=10)
    assert proc.returncode != 0
    assert 'A roster differs from the grant before label decoding' in proc.stderr
    assert 'allow_pickle' not in proc.stderr and proc.stdout == ''


def test_a_oracle_refuses_duplicate_authenticated_npz_members(tmp_path):
    from zipfile import ZipFile

    import s13b_oracle

    path, _, schedule, grant, journal, _ = oracle_setup(tmp_path, 'npz')
    other = BytesIO()
    np.save(other, np.array([0, 1, 1, 0]))
    with ZipFile(path, 'a') as archive, pytest.warns(UserWarning, match='Duplicate name'):
        archive.writestr('y.npy', other.getvalue())
    channel = npz_channel(path, digest(path.read_bytes()), sorted(grant.a))
    proc = subprocess.run(s13b_oracle._command(),
                          input=json.dumps(OracleClient(channel, grant, schedule, journal, tmp_path).init) + '\n',
                          text=True, capture_output=True, timeout=10)
    assert proc.returncode != 0 and 'Unexpected isolated A label fields' in proc.stderr
    assert proc.stdout == '' and journal.read_bytes() == b''


@pytest.mark.parametrize('audit', [False, True])
def test_production_oracle_rejects_caller_invented_frozen_grant(tmp_path, audit):
    from s13b_registry import Registry

    registry = Registry(PLAN)
    unit = registry.units[0]
    channel, grant, rows = registry.oracle_registration(unit.name)
    synthetic = tmp_path / 'payload.npz'
    save_predictions(synthetic, dict(ids=np.arange(3), y=np.array([0, 1, 1])))
    journal = EXP / 'results/blind' / unit.name / 'oracle.jsonl'
    forged = npz_channel(synthetic, digest(synthetic.read_bytes()), [0, 1, 2])
    init = OracleClient(forged, grant, rows, journal, EXP, unit=unit.name).init
    assert channel != forged
    request = [init, '0' * 64] if audit else init
    cmd = [sys.executable, '-B', str(EXP / 'scripts/s13b_oracle.py')]
    if audit:
        cmd.append('--audit')
    proc = subprocess.run(cmd, input=json.dumps(request) + '\n', text=True, capture_output=True, timeout=25)
    assert proc.returncode != 0 and 'differs from the independent frozen' in proc.stderr
    assert not proc.stdout and not journal.exists()


def test_frozen_receipt_backend_rejects_h_s_and_wrong_cohort(tmp_path):
    p, key, schedule, grant, journal, _ = oracle_setup(tmp_path, 'receipts')
    for native in (dict(query='original', round=0, ids=[0, 4]),
                   dict(query='original', round=0, ids=[0, 5]),
                   dict(query='wrong', round=0, ids=[0, 3])):
        rows = (dict(native, state='reserved'), dict(native, state='complete', labels=[1, 1]))
        publish(p, ''.join(json.dumps(row) + '\n' for row in rows).encode())
        channel = receipt_channel(p, digest(p.read_bytes()), {key: 'original'})
        with pytest.raises(PermissionError):
            with OracleClient(channel, grant, schedule, journal, tmp_path):
                pytest.fail('Out-of-grant historical transaction was admitted')


def test_cli_ignores_timestamp_valid_local_bytecode(tmp_path):
    source = (EXP / 'scripts/s13b_io.py').read_bytes()
    for entrypoint in ('s13b_run.py', 's13b_oracle.py'):
        shutil.copyfile(EXP / 'scripts' / entrypoint, tmp_path / entrypoint)
    io_module = tmp_path / 's13b_io.py'
    injected = b'raise Exception("unregistered bytecode ran")\n'
    io_module.write_bytes(injected.ljust(len(source), b' '))
    timestamp = io_module.stat().st_mtime_ns
    py_compile.compile(str(io_module), doraise=True,
                       invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    io_module.write_bytes(source)
    os.utime(io_module, ns=(timestamp, timestamp))
    ambient = dict(os.environ)
    ambient.pop('PYTHONPYCACHEPREFIX', None)
    naive = subprocess.run([sys.executable, '-B', '-c', 'import s13b_io'],
                           cwd=tmp_path, env=ambient, capture_output=True, text=True)
    assert 'unregistered bytecode ran' in naive.stderr
    result = subprocess.run([sys.executable, '-B', str(tmp_path / 's13b_run.py'), '--help'],
                            cwd=tmp_path, env=ambient, capture_output=True, text=True)
    assert result.returncode == 0
    # The copied broker lacks a registered plan, so it must fail on that pin.
    broker = subprocess.run([sys.executable, '-B', str(tmp_path / 's13b_oracle.py')],
                            cwd=tmp_path, env=ambient, capture_output=True, text=True)
    assert broker.returncode != 0 and 'configs/plan.json' in broker.stderr
    assert 'unregistered bytecode ran' not in broker.stderr


def test_actual_track2_deferred_h_decoder_obeys_synthetic_grant(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from s12_io import Unit
    import s13b_score

    path = tmp_path / 'DD/DD.zip'
    path.parent.mkdir()
    with ZipFile(path, 'w') as archive:
        archive.writestr('DD/DD_graph_labels.txt', '1\n-1\n-1\n1\n')
    monkeypatch.setattr(s13b_score, 'DATASETS_DIR', tmp_path)
    native = Unit('DD', 'up', 'gin', 3405)
    pin = digest(path.read_bytes())
    unit = NS(track=2, name=native.name, native=native)
    roles = NS(h=np.array([3, 1]))
    registry = NS(units=[unit], blind={2: {'label_h_pins': {'mode': 'deferred_raw',
                                                          'pins': {'DD': {'sha256': pin}}}}},
                  upstream={2: dict(datasets={'DD': {'kind': 'tu'}},
                                   dataset_pins={'DD.zip': pin})},
                  splits={native.split_key: dict(n_graphs=4, positive_label=1, label_classes=[-1, 1])})
    with s13b_score.authenticated_h_sources(registry, {unit.name: NS(roles=roles)}) as sources:
        # The authenticated byte snapshot stays authoritative if the pathname changes.
        path.unlink()
        assert s13b_score.evaluation_labels(registry, unit, roles, sources).tolist() == [1, 0]
        with pytest.raises(PermissionError, match='differs from the sealed roster'):
            s13b_score.evaluation_labels(registry, unit, NS(h=np.array([0, 1])), sources)


def test_invalid_deferred_ogb_label_traceback_does_not_include_raw_archive():
    import gzip
    import traceback

    from s13b_score import _deferred_h_values

    raw = gzip.compress(b'graph_label\nprivate-ungranted-row\nmalformed-selected-row\n')
    with pytest.raises(PermissionError, match='Malformed deferred H label') as caught:
        _deferred_h_values('ogb', raw, None, np.array([1]), 2, [0, 1])
    trace = ''.join(traceback.format_exception(caught.value))
    assert repr(raw) not in trace and 'private-ungranted-row' not in trace
    assert 'malformed-selected-row' not in trace and caught.value.__suppress_context__


@pytest.mark.parametrize('archive_fault', ['missing', 'short', 'negative_id', 'large_id', 'bad_value'])
def test_deferred_raw_archive_is_structurally_checked_before_track1_decode(tmp_path, monkeypatch, archive_fault):
    from zipfile import ZipFile

    from s11b_v2_oracle import LabelSpec
    from s12_io import Unit
    import s13b_score

    raw = tmp_path / 'fixture-track1.txt'
    publish(raw, b'0\n1\n')
    spec = LabelSpec(raw, digest(raw.read_bytes()), 2, False)
    path = tmp_path / 'DD/DD.zip'
    path.parent.mkdir()
    member = 'DD/DD_graph_labels.txt' if archive_fault != 'missing' else 'DD/unrelated.txt'
    with ZipFile(path, 'w') as archive:
        content = {'short': '1\n-1\n', 'bad_value': '9\n-1\n1\n-1\n'}.get(archive_fault, '1\n-1\n1\n-1\n')
        archive.writestr(member, content)
    monkeypatch.setattr(s13b_score, 'DATASETS_DIR', tmp_path)
    native = Unit('DD', 'up', 'gin', 3405)
    units = [NS(track=1, name='first', native=NS(dataset='fixture')),
             NS(track=2, name=native.name, native=native)]
    registry = NS(units=units, a1=NS(label_spec=lambda _: spec),
                  blind={2: {'label_h_pins': {'mode': 'deferred_raw',
                                              'pins': {'DD': {'sha256': digest(path.read_bytes())}}}}},
                  upstream={2: dict(datasets={'DD': {'kind': 'tu'}})},
                  splits={native.split_key: dict(n_graphs=4, label_classes=[-1, 1])})
    snapshots = {unit.name: NS(roles=NS(h=np.array([0, 1]))) for unit in units}
    match = 'Deferred H'
    if archive_fault in ('negative_id', 'large_id'):
        snapshots[native.name].roles.h[1] = -1 if archive_fault == 'negative_id' else 4
        match = 'Invalid registered Track 2 H'
    with pytest.raises(PermissionError, match=match):
        with s13b_score.authenticated_h_sources(registry, snapshots):
            pytest.fail('An H decoder was granted access before deferred archive validation')


def test_later_h_digest_rejection_precedes_track1_value_scan(tmp_path, monkeypatch):
    from s11b_v2_oracle import LabelSpec
    from s12_io import Unit
    import s13b_score

    path = tmp_path / 'track1.raw'
    publish(path, b'0\n1\n')
    other = tmp_path / 'DD/DD.zip'
    publish(other, b'different-than-pin')
    native = Unit('DD', 'up', 'gin', 3405)
    units = [NS(track=1, name='first', native=NS(dataset='track1')), NS(track=2, name=native.name, native=native)]
    registry = NS(units=units, a1=NS(label_spec=lambda _: LabelSpec(path, digest(path.read_bytes()), 2, False)),
                  blind={2: {'label_h_pins': {'mode': 'deferred_raw', 'pins': {'DD': {'sha256': '0' * 64}}}}},
                  upstream={2: dict(datasets={'DD': {'kind': 'tu'}})},
                  splits={native.split_key: dict(n_graphs=2, label_classes=[0, 1])})
    snapshots = {u.name: NS(roles=NS(h=np.array([0, 1]))) for u in units}
    monkeypatch.setattr(s13b_score, 'DATASETS_DIR', tmp_path)
    monkeypatch.setattr(s13b_score, '_validate_fixed_h_values',
                        lambda *_: pytest.fail('Track 1 H values were examined before a later SHA failed'))
    with pytest.raises(PermissionError, match='SHA-256 mismatch'):
        with s13b_score.authenticated_h_sources(registry, snapshots):
            pytest.fail('H evaluation was enabled after a failed asset SHA')


def test_h_cache_does_not_mix_identical_rosters_from_distinct_splits(tmp_path):
    from s12_io import Unit
    from s13b_score import collect_evaluation_labels, registered_bootstrap

    native = [Unit('DD', direction, 'gin', 3405) for direction in ('up', 'down')]
    units = [NS(track=2, name=u.name, native=u, dataset='DD') for u in native]
    ids = np.array([0, 1])
    assets = {}
    for direction, y in zip(native, ([0, 1], [1, 0]), strict=True):
        key = f'{direction.split_key}_H'
        path = tmp_path / f'{key}.npz'
        save_predictions(path, dict(ids=ids, y=np.array(y)))
        assets[key] = path, digest(path.read_bytes())
    registry = NS(units=units, blind={2: {'label_h_pins': {'mode': 'isolated'}}},
                  splits={u.split_key: dict(n_graphs=2) for u in native},
                  stage_asset=lambda section, key: assets[key])
    snapshots = {u.name: NS(roles=NS(h=ids)) for u in units}
    labels = collect_evaluation_labels(registry, snapshots)
    assert labels[units[0].name].tolist() == [0, 1]
    assert labels[units[1].name].tolist() == [1, 0]
    with pytest.raises(PermissionError, match='shared graph'):
        registered_bootstrap(PLAN, units, snapshots, labels)


def test_later_h_roster_is_checked_before_any_track1_value(tmp_path, monkeypatch):
    from s11b_v2_oracle import LabelSpec
    from s12_io import Unit
    import s13b_score

    plain = tmp_path / 'fixed.raw'
    publish(plain, b'0\n1\n')
    packed = tmp_path / 'isolated.npz'
    save_predictions(packed, dict(ids=np.array([1, 0]), y=np.array([1, 0])))
    native = Unit('DD', 'up', 'gin', 3405)
    units = [NS(track=1, name='first', native=NS(dataset='first')), NS(track=2, name=native.name, native=native)]
    registry = NS(units=units, a1=NS(label_spec=lambda _: LabelSpec(plain, digest(plain.read_bytes()), 2, False)),
                  blind={2: {'label_h_pins': {'mode': 'isolated'}}},
                  splits={native.split_key: dict(n_graphs=2)},
                  stage_asset=lambda *_: (packed, digest(packed.read_bytes())))
    snapshots = {u.name: NS(roles=NS(h=np.array([0, 1]))) for u in units}
    monkeypatch.setattr(s13b_score, '_validate_fixed_h_values',
                        lambda *_: pytest.fail('Track 1 values were examined before the later roster check'))
    with pytest.raises(PermissionError, match='differs from the sealed roster'):
        with s13b_score.authenticated_h_sources(registry, snapshots):
            pytest.fail('H values were released with a bad roster')


def test_track1_gzip_exposes_only_authorized_two_byte_records(tmp_path, monkeypatch):
    import gzip

    from s11b_v2_oracle import LabelSpec
    from s13b_score import authenticated_h_sources, evaluation_labels

    path = tmp_path / 'fixed.gz'
    publish(path, gzip.compress(b'2\n0\n3\n1\n'))
    spec = LabelSpec(path, digest(path.read_bytes()), 4, True)
    unit = NS(track=1, name='first', native=NS(dataset='first'))
    registry = NS(units=[unit], a1=NS(label_spec=lambda _: spec))
    roles = NS(h=np.array([1, 3]))
    positions = []
    original = gzip.GzipFile.read

    def record(stream, size=-1):
        assert size == 2
        positions.append(stream.tell())
        return original(stream, size)

    monkeypatch.setattr(gzip.GzipFile, 'read', record)
    with authenticated_h_sources(registry, {unit.name: NS(roles=roles)}) as sources:
        assert evaluation_labels(registry, unit, roles, sources).tolist() == [0, 1]
    assert positions == [2, 6, 2, 6]



def test_track1_bad_gzip_crc_cannot_release_any_h_decoder(tmp_path):
    import gzip

    from s11b_v2_oracle import LabelSpec
    from s13b_score import authenticated_h_sources

    labels = b'0\n1\n'
    first = tmp_path / 'first.txt'
    last = tmp_path / 'last.gz'
    publish(first, labels)
    bad = bytearray(gzip.compress(labels))
    bad[-8] ^= 1  # CRC changes while the pinned gzip length and ISIZE still agree.
    publish(last, bad)
    specs = {'first': LabelSpec(first, digest(first.read_bytes()), 2, False),
             'last': LabelSpec(last, digest(last.read_bytes()), 2, True)}
    units = [NS(track=1, name=name, native=NS(dataset=name)) for name in specs]
    registry = NS(units=units, a1=NS(label_spec=specs.__getitem__))
    snapshots = {u.name: NS(roles=NS(h=np.array([0, 1]))) for u in units}
    with pytest.raises(gzip.BadGzipFile, match='CRC'):
        with authenticated_h_sources(registry, snapshots):
            pytest.fail('Track 1 H reads were enabled with a broken gzip channel')


@pytest.mark.parametrize('compressed', [False, True])
def test_track1_misaligned_records_cannot_release_any_h_decoder(tmp_path, compressed):
    import gzip

    from s11b_v2_oracle import LabelSpec
    from s13b_score import authenticated_h_sources

    first = tmp_path / 'first.txt'
    last = tmp_path / 'last'
    publish(first, b'0\n1\n')
    misaligned = b'01\n\n'
    publish(last, gzip.compress(misaligned) if compressed else misaligned)
    specs = {'first': LabelSpec(first, digest(first.read_bytes()), 2, False),
             'last': LabelSpec(last, digest(last.read_bytes()), 2, compressed)}
    units = [NS(track=1, name=name, native=NS(dataset=name)) for name in specs]
    registry = NS(units=units, a1=NS(label_spec=specs.__getitem__))
    snapshots = {u.name: NS(roles=NS(h=np.array([0, 1]))) for u in units}
    with pytest.raises(PermissionError, match='malformed fixed-width record'):
        with authenticated_h_sources(registry, snapshots):
            pytest.fail('H decoding began before fixed-width layout preflight')


def test_p3_full_scope_pass_and_inclusive_or_strict_boundaries():
    from s13b_engine import ACTIVE, QUERIED, VIEWS, zero_methods
    from s13b_registry import Registry
    from s13b_score import _aggregate_points, _scope_points, evaluate_p3b, scope_axes

    units = Registry(PLAN).units
    assert len(units) == 94
    scopes = {}
    thresholds = PLAN['p3b']
    for unit in units:
        if unit.scope in scopes:
            continue
        points = {}
        for view in VIEWS:
            for k, methods in ((0, zero_methods(unit)), (20, (*QUERIED, *ACTIVE))):
                for method in methods:
                    score = .62
                    if method == 'ad_v4_unified':
                        score = .82
                        if unit.scope == 'mol/full_gine/H3' and view == 'single':
                            score = thresholds['unified_full_h3']
                        elif unit.scope == 'molhiv/up/gin' and view == 'single':
                            score = thresholds['unified_hiv_gin']
                    if method == 'ad_v4_dir_sym':
                        score = {
                            'DD/up/gin': .74,
                            'mol/full_gine/H3': thresholds['direction_full_h3'],
                            'molhiv/up/gin': thresholds['direction_hiv_gin'],
                        }.get(unit.scope, score)
                    points[tag(method, k, 0, view)] = {
                        metric: score for metric in ('auc', 'ap', 'same_v_auc', 'q5_auc', 'q5_ap')
                    }
        scopes[unit.scope] = points

    def run():
        axes = {name: dict(scopes=sorted(members), points=_aggregate_points([scopes[s] for s in sorted(members)]))
                for name, members in scope_axes(units).items()}
        return evaluate_p3b(PLAN, scopes, axes, units)

    result = run()
    assert result['passed']
    assert all(row['passed'] for row in result['gates'].values())
    dd = scopes['DD/up/gin']
    hiv = scopes['molhiv/up/gcn']
    dd.update(_scope_points([(dict(metrics={
        'ad_v4_dir_sym__K20__R0__single': dict(auc=.70),
        'ad_v2_dir_anchored__K20__R0__single': dict(auc=.60),
    }),) for _ in range(3)], PLAN))
    hiv.update(_scope_points([(dict(metrics={
        'ad_v4_dir_sym__K20__R0__single': dict(auc=.715),
        'dir_source_anchor|S__K0__R0__single': dict(auc=.720),
    }),) for _ in range(3)], PLAN))
    assert run()['gates']['P3b-1']['passed']
    dd['ad_v4_dir_sym__K20__R0__single']['auc'] = np.nextafter(.70, 0.)
    assert not run()['gates']['P3b-1']['passed']
    dd['ad_v4_dir_sym__K20__R0__single']['auc'] = .70
    hiv['ad_v4_dir_sym__K20__R0__single']['auc'] = np.nextafter(.715, 0.)
    assert not run()['gates']['P3b-1']['passed']
    scopes['mol/full_gine/H3']['ad_v4_unified__K20__R0__single']['auc'] = np.nextafter(thresholds['unified_full_h3'], 0.)
    assert not run()['gates']['P3b-2']['passed']
    scopes['mol/full_gine/H3']['ad_v4_unified__K20__R0__single']['auc'] = thresholds['unified_full_h3']
    hiv['ad_v4_dir_sym__K20__R0__single']['auc'] = .715
    gin = scopes['molhiv/up/gin']['ad_v4_dir_sym__K20__R0__single']
    gin['auc'] = np.nextafter(thresholds['direction_hiv_gin'], 0.)
    assert not run()['gates']['P3b-1']['passed']
    gin['auc'] = thresholds['direction_hiv_gin']
    for scope in scope_axes(units)['backbone/gcn']:
        points = scopes[scope]
        points['ad_v2_unified__K20__R0__single']['auc'] = points['ad_v4_unified__K20__R0__single']['auc']
    result = run()
    strict = result['gates']['P3b-4']['checks']['backbone/gcn/single/vs/ad_v2_unified']
    assert strict['value'] == 0. and strict['strict'] and not strict['passed']


@pytest.fixture(scope='module')
def synthetic_blind(tmp_path_factory):
    folder = tmp_path_factory.mktemp('synthetic-reference')
    for rel in ('.gitignore', 'run.sh', 'EXPERIMENT_DESIGN.md', 'configs', 'scripts', 'tests'):
        src = EXP / rel
        if src.is_dir():
            shutil.copytree(src, folder / rel, ignore=shutil.ignore_patterns('__pycache__'))
        else:
            shutil.copyfile(src, folder / rel)
    call(folder, 'generate', check=True)
    result = call(folder, 'blind', '--jobs', '2', check=True)
    token = result.stdout.split('BLIND FREEZE ')[1].splitlines()[0]
    assert not (folder / 'h_decodes.log').exists()
    return folder, token


def call(folder, *args, check=False, env=None):
    cmd = [sys.executable, '-B', str(EXP / 'tests/synthetic_s13b.py'), str(folder), *args]
    result = subprocess.run(cmd, cwd=folder, text=True, capture_output=True, timeout=90, env=env)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.fixture
def synthetic_copy(tmp_path, synthetic_blind):
    source, sha = synthetic_blind
    folder = tmp_path / 'run'
    shutil.copytree(source, folder)
    return folder, sha


def test_synthetic_independent_cli_round_trip(synthetic_copy):
    folder, token = synthetic_copy
    score = call(folder, 'score', '--jobs', '2', '--blind-sha256', token, check=True)
    assert "'parity_passed': True" in score.stdout
    verified = call(folder, 'verify', '--jobs', '1', '--blind-sha256', token, check=True)
    assert "INDEPENDENT VERIFY" in verified.stdout and "'units': 6, 'rescored': True" in verified.stdout
    # The two S12 molhiv backbones share one registered H roster.
    assert (folder / 'h_decodes.log').read_text().count('H decode') == 10
    report = json.loads((folder / 'results_aggregate.json').read_bytes())
    assert report['n_units'] == report['n_scopes'] == 6
    assert all(row['max_auc_error'] == 0 for row in report['parity']['tracks'].values())
    assert set(report['p3b']['gates']) == {f'P3b-{i}' for i in range(1, 5)}
    assert set(report['axes']['all']['scopes']) == set(report['scopes'])
    assert any('simatta_dfr' in key and 'ad_v4_unified' in key for key in report['axes']['all']['bootstrap'])
    from s13b_score import evaluate_p3b

    scopes = {key: row['points'] for key, row in report['scopes'].items()}
    del scopes['DD/up/gin']
    units = SyntheticRegistry(folder).units
    with pytest.raises(KeyError):
        evaluate_p3b(dict(PLAN, gate_budget=4), scopes, report['axes'], units)
    scopes['DD/up/gin'] = report['scopes']['DD/up/gin']['points']
    scopes['DD/up/gin']['ad_v4_dir_sym__K4__R0__single']['auc'] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        evaluate_p3b(dict(PLAN, gate_budget=4), scopes, report['axes'], units)


@pytest.mark.parametrize('fault, expected', [
    ('unaligned', 'unlabeled A alignment'),
    ('forged-direction', 'fit diagnostics'),
])
def test_replay_rejects_internally_consistent_faults_before_h(fault, expected, synthetic_blind, tmp_path):
    source, _ = synthetic_blind
    folder = tmp_path / 'independent'
    shutil.copytree(source, folder, ignore=lambda path, _: [
        'results', 'blind_manifest.json',
    ] if Path(path) == source else [])
    env = dict(os.environ, S13B_FIXTURE_FAULT=fault)
    failure = call(folder, 'blind', '--jobs', '2', env=env)
    assert failure.returncode != 0 and expected in failure.stderr
    assert not (folder / 'blind_manifest.json').exists()
    assert not (folder / 'h_decodes.log').exists()

    # Emulate an older freeze that only checked the packet's internal consistency.
    legacy = call(folder, 'blind', '--jobs', '2', check=True, env=dict(env, S13B_FIXTURE_LEGACY_SEAL='1'))
    token = legacy.stdout.split('BLIND FREEZE ')[1].splitlines()[0]
    scored = call(folder, 'score', '--jobs', '2', '--blind-sha256', token, env=env)
    assert scored.returncode != 0 and expected in scored.stderr
    assert not (folder / 'h_decodes.log').exists()


def test_historical_parity_failure_is_hard_stop(synthetic_copy):
    folder, token = synthetic_copy
    aggregate = folder / 'history2/results_aggregate.json'
    reference = json.loads(aggregate.read_bytes())
    metric = reference['units']['DD-up-gin-3405']['metrics']['ad_v2_unified__K4__R0__single']
    metric['auc'] += -.001 if metric['auc'] > .5 else .001
    publish(aggregate, encode(reference))
    seal = folder / 'history2/diagnostic_manifest.json'
    row = json.loads(seal.read_bytes())
    row['results_aggregate_sha256'] = digest(aggregate.read_bytes())
    publish(seal, encode(row))
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0
    assert 'Track 2 parity failed' in result.stderr
    assert not (folder / 'diagnostic_manifest.json').exists()


def test_missing_track1_history_method_prevents_any_h_decode(synthetic_copy):
    folder, token = synthetic_copy
    path = folder / 'history1/results_aggregate.json'
    row = json.loads(path.read_bytes())
    del row['scopes']['mol/full_gine/H3']['all']['points']['ad_v2_unified__K4__R0__single']
    publish(path, encode(row))
    seal = folder / 'history1/diagnostic_manifest.json'
    row = json.loads(seal.read_bytes())
    row['files']['results_aggregate.json'] = digest(path.read_bytes())
    publish(seal, encode(row))
    assert call(folder, 'score', '--blind-sha256', token, '--jobs', '1').returncode != 0
    assert not (folder / 'h_decodes.log').exists()


def test_track1_historical_seed_mean_participates_in_parity(synthetic_copy):
    folder, token = synthetic_copy
    aggregate = folder / 'history1/results_aggregate.json'
    reference = json.loads(aggregate.read_bytes())
    points = reference['scopes']['mol/full_gine/H3']['all']['points']
    metric = points['ad_v2_unified__K4__R0__single']['auc']
    metric['mean'] = 0. if metric['mean'] > .5 else 1.
    publish(aggregate, encode(reference))
    seal = folder / 'history1/diagnostic_manifest.json'
    row = json.loads(seal.read_bytes())
    row['files']['results_aggregate.json'] = digest(aggregate.read_bytes())
    publish(seal, encode(row))
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0 and '/seed_mean' in result.stderr


@pytest.mark.parametrize('name', ['mol-full_gine-H3-3405', 'DD-up-gin-3405'])
def test_consistently_forged_query_labels_fail_authenticated_commitment(synthetic_copy, name):
    folder, _ = synthetic_copy
    directory = folder / 'results/blind' / name
    journal, metadata = directory / 'oracle.jsonl', directory / 'metadata.json'
    events = [json.loads(line) for line in journal.read_bytes().splitlines()]
    meta = json.loads(metadata.read_bytes())
    for event in events:
        if event['state'] == 'complete':
            event['labels'] = [1 - y for y in event['labels']]
            meta['query_audit'][event['query']]['positives'] = sum(event['labels'])
    journal.write_bytes(''.join(json.dumps(row) + '\n' for row in events).encode())
    publish(metadata, encode(meta))
    manifest = folder / 'blind_manifest.json'
    doc = json.loads(manifest.read_bytes())
    for path in (journal, metadata):
        doc['files'][path.relative_to(folder).as_posix()] = digest(path.read_bytes())
    publish(manifest, encode(doc))
    token = digest(manifest.read_bytes())
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0 and 'Committed A answers differ' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


def _replace_blind_pair(result, slots, key, score):
    i = slots[key]
    if list(slots.values()).count(i) > 1:
        slots[key] = len(result['score'])
        for field in ('score', 'logit'):
            result[field] = np.concatenate((result[field], score[None, :]), axis=0)
    else:
        for field in ('score', 'logit'):
            result[field][i] = score


def _rebind_blind_pair(folder, metadata, prediction, meta, result):
    save_predictions(prediction, result)
    publish(metadata, encode(meta))
    manifest = folder / 'blind_manifest.json'
    doc = json.loads(manifest.read_bytes())
    for path in (metadata, prediction):
        doc['files'][path.relative_to(folder).as_posix()] = digest(path.read_bytes())
    publish(manifest, encode(doc))
    return digest(manifest.read_bytes())


def test_directional_fallback_must_preserve_frozen_anchor_before_h_decode(synthetic_copy):
    from s9_math import fusion

    folder, _ = synthetic_copy
    registry = SyntheticRegistry(folder)
    unit = next(u for u in registry.units if u.name == 'DD-up-gin-3405')
    root = folder / 'results/blind' / unit.name
    metadata, prediction = root / 'metadata.json', root / 'predictions.npz'
    meta = json.loads(metadata.read_bytes())
    slots = meta['methods']
    method = 'ad_v4_dir_sym__K4__R1'
    assert meta['updates'][method]['mu'] == 0.
    with np.load(prediction, allow_pickle=False) as arrays:
        result = dict(arrays)
    single, paired = method + '__single', method + '__wl'
    inverted = -result['score'][slots[single]]
    ref = result['single_a_reference'][sorted(k for k in slots if k.endswith('__single')).index(single)]
    wl = fusion(inverted, registry.xh[:, 1], ref, registry.xa[:, 1])
    _replace_blind_pair(result, slots, single, inverted)
    _replace_blind_pair(result, slots, paired, wl)
    token = _rebind_blind_pair(folder, metadata, prediction, meta, result)
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0 and 'Directional fallback differs' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


@pytest.mark.parametrize('unit_name', ['mol-full_gine-H3-3405', 'DD-up-gin-3405'])
def test_zero_budget_a_reference_is_bound_to_frozen_scores(synthetic_copy, unit_name):
    from s9_math import fusion

    folder, _ = synthetic_copy
    registry = SyntheticRegistry(folder)
    root = folder / 'results/blind' / unit_name
    metadata, prediction = root / 'metadata.json', root / 'predictions.npz'
    meta = json.loads(metadata.read_bytes())
    slots = meta['methods']
    single, paired = (tag('wl_raw', 0, 0, view) for view in ('single', 'wl'))
    with np.load(prediction, allow_pickle=False) as arrays:
        result = dict(arrays)
    row = sorted(k for k in slots if k.endswith('__single')).index(single)
    changed_a = result['single_a_reference'][row] + 100.
    result['single_a_reference'][row] = changed_a
    changed_wl = fusion(result['score'][slots[single]], registry.xh[:, 1], changed_a, registry.xa[:, 1])
    _replace_blind_pair(result, slots, paired, changed_wl)
    token = _rebind_blind_pair(folder, metadata, prediction, meta, result)
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0 and 'Zero-budget A reference or H scores differ from the frozen wl_raw' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


@pytest.mark.parametrize('kind', ['simatta-dfr', 'v2-bias'])
def test_replay_rejects_self_consistent_frozen_comparator_changes(synthetic_copy, kind):
    from s9_math import fusion

    folder, _ = synthetic_copy
    registry = SyntheticRegistry(folder)
    unit = 'DD-up-gin-3405'
    root = folder / 'results/blind' / unit
    metadata, prediction = root / 'metadata.json', root / 'predictions.npz'
    meta = json.loads(metadata.read_bytes())
    slots = meta['methods']
    with np.load(prediction, allow_pickle=False) as arrays:
        result = dict(arrays)

    if kind == 'simatta-dfr':
        case = next(k for k, d in meta['updates'].items() if k.startswith('simatta_dfr__') and not d['fallback'])
        expected_error = f'{case} H predictions'
        h = -result['score'][slots[case + '__single']]
    else:
        case = 'ad_v2_unified__K4__R0'
        expected_error = f'{case} fold-local simplex'
        meta['updates'][case]['bias'] += .125
        meta['updates'][case]['fallback'] = False
        h = result['score'][slots[case + '__single']] + .125
    single, paired = case + '__single', case + '__wl'
    index = sorted(k for k in slots if k.endswith('__single')).index(single)
    a_ref = result['single_a_reference'][index]
    if kind == 'v2-bias':
        a_ref += .125
    paired_scores = fusion(h, registry.xh[:, 1], a_ref, registry.xa[:, 1])
    _replace_blind_pair(result, slots, single, h)
    _replace_blind_pair(result, slots, paired, paired_scores)
    token = _rebind_blind_pair(folder, metadata, prediction, meta, result)
    scored = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert scored.returncode != 0 and expected_error in scored.stderr
    assert not (folder / 'h_decodes.log').exists()


def test_single_class_dfr_receipt_cannot_waive_fallback(synthetic_copy):
    folder, _ = synthetic_copy
    manifest = folder / 'blind_manifest.json'
    doc = json.loads(manifest.read_bytes())
    output_paths = sorted((folder / 'results/blind').glob('*/metadata.json'))
    for path in output_paths:
        row = json.loads(path.read_bytes())
        candidates = [d for k, d in row['updates'].items()
                      if k.startswith(('random_dfr__', 'simatta_dfr__')) and d['single_class']]
        if candidates:
            candidates[0]['fallback'] = False
            publish(path, encode(row))
            doc['files'][path.relative_to(folder).as_posix()] = digest(path.read_bytes())
            break
    else:
        pytest.fail('Synthetic fixture has no single-class DFR cohort')
    publish(manifest, encode(doc))
    result = call(folder, 'score', '--blind-sha256', digest(manifest.read_bytes()), '--jobs', '1')
    assert result.returncode != 0 and 'Single-class DFR must use' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


def test_external_digest_hard_stop(synthetic_copy):
    folder, token = synthetic_copy
    assert call(folder, 'score').returncode != 0
    result = call(folder, 'verify', '--blind-sha256', '0' * 64, '--jobs', '1')
    assert result.returncode != 0 and 'SHA-256 mismatch' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


@pytest.mark.parametrize('role', ['A', 'H'])
def test_corrupt_later_label_asset_prevents_every_evaluation_decode(synthetic_copy, role):
    folder, token = synthetic_copy
    # Track 1's authenticated file remains intact. A damaged Track 2
    # asset must stop score before it invokes even Track 1's decoder.
    (folder / f'synthetic_{role}.npz').write_bytes(b'invalid label asset')
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0 and 'SHA-256 mismatch' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


@pytest.mark.parametrize('damage', ['roster', 'shape', 'dtype', 'truncated', 'nonbinary'])
def test_bad_isolated_h_schema_prevents_every_evaluation_decode(synthetic_copy, damage):
    folder, token = synthetic_copy
    file = folder / 'synthetic_H.npz'
    with np.load(file, allow_pickle=False) as archive:
        ids, y = archive['ids'], archive['y']
    if damage == 'roster':
        ids = ids[::-1]
    elif damage == 'shape':
        y = y.reshape(1, -1)
    elif damage == 'dtype':
        y = y.astype(object)
    elif damage == 'nonbinary':
        y[0] = 2
    if damage == 'truncated':
        from zipfile import ZipFile

        complete = BytesIO()
        np.savez(complete, ids=ids, y=y)
        broken = BytesIO()
        with ZipFile(complete) as full, ZipFile(broken, 'w') as cut:
            cut.writestr('ids.npy', full.read('ids.npy'))
            cut.writestr('y.npy', full.read('y.npy')[:-1])
        publish(file, broken.getvalue())
    else:
        save_predictions(file, dict(ids=ids, y=y))
    pins = folder / 'synthetic_label_pins.json'
    row = json.loads(pins.read_bytes())
    row['H'] = digest(file.read_bytes())
    publish(pins, encode(row))
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0
    message = {'roster': 'Isolated H asset differs from the sealed roster',
               'truncated': 'Invalid isolated H label array payload length',
               'nonbinary': 'Nonbinary isolated H label'}.get(
                   damage, 'Invalid isolated H label array header',
               )
    assert message in result.stderr
    assert 'allow_pickle' not in result.stderr and not (folder / 'h_decodes.log').exists()


@pytest.mark.parametrize('damage', ['code', 'missing', 'prediction', 'roles', 'slots', 'receipt',
                                   'round', 'wl', 'logit', 'wl_logit', 'zero_wl', 'zero_fusion',
                                   'mu', 'beta', 'fallback', 'fusion_bias', 'missing_n_min', 'committee', 'cv',
                                   'rho', 'direction', 'calibration'])
def test_tampering_halts_before_any_h_decode(damage, synthetic_copy):
    folder, token = synthetic_copy
    manifest = folder / 'blind_manifest.json'
    doc = json.loads(manifest.read_bytes())
    unit = folder / 'results/blind/molhiv-up-gcn-3405'

    def rebind(path):
        doc['files'][str(path.relative_to(folder))] = digest(path.read_bytes())
        publish(manifest, encode(doc))
        return digest(manifest.read_bytes())

    path = unit / 'predictions.npz'
    if damage == 'code':
        (folder / 'run.sh').write_text('changed')
    elif damage == 'missing':
        (folder / 'results/blind/DD-up-gin-3405/metadata.json').unlink()
    elif damage == 'prediction':
        path.write_bytes(b'bad NPZ')
    elif damage == 'roles':
        with np.load(path, allow_pickle=False) as a:
            content = dict(a)
        content['H_ids'] = np.flip(content['H_ids'])
        save_predictions(path, content)
        token = rebind(path)
    elif damage == 'slots':
        path = unit / 'metadata.json'
        row = json.loads(path.read_bytes())
        row['methods'][next(iter(row['methods']))] = 100000
        publish(path, encode(row))
        token = rebind(path)
    elif damage in ('mu', 'beta', 'fallback', 'fusion_bias', 'missing_n_min'):
        path = unit / 'metadata.json'
        row = json.loads(path.read_bytes())
        diag = row['updates']['ad_v4_unified__K4__R0']
        if damage == 'fallback':
            diag.update(fallback=True, bias=3., weights=[1.] + [0.] * 11)
        elif damage == 'fusion_bias':
            diag.update(fallback=False, bias=123.)
        elif damage == 'missing_n_min':
            del diag['n_min']
        else:
            diag[f'{damage}_star'] = 999.
        publish(path, encode(row))
        token = rebind(path)
    elif damage in ('committee', 'cv', 'calibration'):
        path = unit / 'metadata.json'
        row = json.loads(path.read_bytes())
        if damage == 'committee':
            row['committee']['seeds']['0']['unique_heads'] = 100
        elif damage == 'calibration':
            row['updates']['ad_v4_dir_sym__K4__R0']['calibration']['0'] = [.1]
        else:
            row['updates']['ad_v4_dir_sym__K4__R0']['cv']['999'] = dict(gain=10., se=-1.)
        publish(path, encode(row))
        token = rebind(path)
    elif damage in ('rho', 'direction'):
        path = unit / 'metadata.json'
        row = json.loads(path.read_bytes())
        if damage == 'rho':
            row['rho'] += 9.
        else:
            for diag in (row, row['committee']):
                diag['delta_size'] *= -1.
                diag['up_scale'] = not diag['up_scale']
        publish(path, encode(row))
        token = rebind(path)
    elif damage == 'receipt':
        path = unit / 'oracle.jsonl'
        data = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b''.join(data[:-1]))
        token = rebind(path)
    elif damage in ('wl', 'logit', 'wl_logit', 'zero_wl', 'zero_fusion'):
        meta = json.loads((unit / 'metadata.json').read_bytes())
        with np.load(path, allow_pickle=False) as a:
            content = dict(a)
        if damage == 'wl':
            content['score'][meta['methods']['ad_v4_unified__K4__R0__wl'], 0] += .1
        elif damage == 'logit':
            content['logit'][meta['methods']['ad_v4_dir_sym__K4__R0__single'], 0] += .1
        elif damage == 'wl_logit':
            content['logit'][meta['methods']['ad_v4_unified__K4__R0__wl'], 0] += .1
        else:
            method = 'wl_raw' if damage == 'zero_wl' else 'fixed_fusion'
            content['logit'][meta['methods'][tag(method, 0, 0, 'single')], 0] += 19.
        save_predictions(path, content)
        token = rebind(path)
    else:
        path = unit / 'registration.json'
        row = json.loads(path.read_bytes())
        row[0]['rounds'] = [2, 2]
        publish(path, encode(row))
        token = rebind(path)
    result = call(folder, 'score', '--blind-sha256', token, '--jobs', '1')
    assert result.returncode != 0
    if damage == 'fusion_bias':
        assert 'Unified fusion parameters disagree with the sealed predictions' in result.stderr
    assert not (folder / 'h_decodes.log').exists()


def test_bootstrap_averages_ten_seed_aucs_inside_each_draw():
    from s13b_score import shared_graph_weights, unit_bootstrap
    from s13b_engine import ACTIVE, VIEWS, zero_methods

    u = NS(track=1, dataset='test')
    plan = dict(PLAN, bootstrap=9)
    rng = np.random.default_rng(2525)
    y = np.array([0, 1] * 10)
    score = rng.normal(size=(10, len(y)))
    keys = {tag(method, k, seed, view): seed for view in VIEWS
            for methods, k, seeds in ((zero_methods(u), 0, (0,)), (ACTIVE, 20, (0,)),
                                      (('random_dfr', 'simatta_dfr'), 20, range(10)))
            for method in methods for seed in seeds}
    snap = NS(roles=NS(h=np.arange(len(y))), scores=score, metadata=dict(methods=keys))
    metrics = {key: dict(auc=roc_auc_score(y, score[s])) for key, s in keys.items()}
    weights, = shared_graph_weights([snap.roles.h], [y], 9, rng)
    _, boot = unit_bootstrap(plan, u, snap, y, metrics, weights)
    expected = [np.mean([roc_auc_score(y, v, sample_weight=w) for v in score]) for w in weights]
    wrong = [roc_auc_score(y, score.mean(axis=0), sample_weight=w) for w in weights]
    assert np.allclose(boot['random_dfr__K20__R0__single'], expected)
    assert np.allclose(boot['simatta_dfr__K20__R0__wl'], expected)
    assert not np.allclose(expected, wrong)


def test_shared_bootstrap_preserves_draws_for_partially_overlapping_h_ids():
    from s13b_score import shared_graph_weights

    first = np.array([0, 1, 2])
    second = np.array([1, 2, 3])
    third = first[::-1]
    rng = NS(integers=lambda *_args, **_kwargs: np.array([1, 1, 2, 3]))
    a, b, reverse = shared_graph_weights(
        [first, second, third], [np.array([0, 0, 1]), np.array([0, 1, 1]), np.array([1, 0, 0])], 1, rng,
    )
    assert a.tolist() == [[0, 2, 1]]
    assert b.tolist() == [[2, 1, 0]]
    assert np.array_equal(a[:, 1:], b[:, :2])
    assert np.array_equal(a[:, ::-1], reverse)
